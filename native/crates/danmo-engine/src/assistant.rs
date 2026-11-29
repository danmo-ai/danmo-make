use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, UNIX_EPOCH};

use danmo_mlx::{CacheKey, CacheRevision, DeviceType, Executor};
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::common::qwen35::{model, Qwen35Config};
use crate::contract::{CancellationToken, ExecutionContext, NoopObserver};
use crate::error::EngineError;
use crate::weights::{MlxWeights, WeightDtype};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssistantRole {
    System,
    User,
    Assistant,
}

impl AssistantRole {
    fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

#[derive(Clone)]
pub struct AssistantImage {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone)]
pub enum AssistantContent {
    Text(String),
    Image(AssistantImage),
}

#[derive(Clone)]
pub struct AssistantMessage {
    pub role: AssistantRole,
    pub content: Vec<AssistantContent>,
    pub reasoning_content: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Off,
    Low,
    Medium,
    High,
}

impl ReasoningEffort {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "off" => Some(Self::Off),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            _ => None,
        }
    }

    fn budget(self) -> usize {
        match self {
            Self::Off => 0,
            Self::Low => 256,
            Self::Medium => 1024,
            Self::High => 4096,
        }
    }
}

#[derive(Clone)]
pub struct AssistantRequest {
    pub messages: Vec<AssistantMessage>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub max_tokens: usize,
    pub seed: u64,
    pub presence_penalty: f32,
    pub reasoning_effort: ReasoningEffort,
    pub unload_each_request: bool,
    pub cache_ttl: Duration,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssistantDelta {
    Reasoning(String),
    Content(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssistantFinish {
    Stop,
    Length,
}

#[derive(Debug, Clone)]
pub struct AssistantCompletion {
    pub content: String,
    pub reasoning_content: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish: AssistantFinish,
}

#[derive(Debug, Clone)]
pub struct AssistantCacheStatus {
    pub model: Option<String>,
    pub entries: usize,
    pub used_bytes: usize,
    pub budget_bytes: usize,
}

pub struct AssistantWorker {
    executor: Executor,
    run_lock: Mutex<()>,
    state: Mutex<WorkerState>,
}

#[derive(Default)]
struct WorkerState {
    current: Option<String>,
    last_used: Option<Instant>,
}

impl AssistantWorker {
    pub fn spawn() -> Result<Self, EngineError> {
        let device = if cfg!(any(feature = "mlx-metal", feature = "mlx-cuda")) {
            DeviceType::Gpu
        } else {
            DeviceType::Cpu
        };
        let executor =
            Executor::spawn(device).map_err(|error| EngineError::message(error.to_string()))?;
        Ok(Self {
            executor,
            run_lock: Mutex::new(()),
            state: Mutex::new(WorkerState::default()),
        })
    }

    pub fn complete(
        &self,
        bundle: &Path,
        request: AssistantRequest,
        cancellation: CancellationToken,
        on_delta: impl FnMut(AssistantDelta) + Send + 'static,
    ) -> Result<AssistantCompletion, EngineError> {
        let prepared = prepare(bundle, &request)?;
        let decoder = prepared
            .decoder
            .with_callback(prepared.prompt_tokens, on_delta);
        let key = cache_key(bundle)?;
        let completed_model_id = key.id.clone();
        let _run = self
            .run_lock
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let (expired, changed) = {
            let state = self.state.lock().unwrap_or_else(|error| error.into_inner());
            (
                state
                    .last_used
                    .is_some_and(|instant| instant.elapsed() > request.cache_ttl),
                state.current.as_deref() != Some(key.id.as_str()),
            )
        };
        let model_id = key.id.clone();
        let cancel = cancellation.clone();
        let generated = self
            .executor
            .execute(
                "qwen3.5 assistant completion",
                move |_, stream, cache, _| {
                    if expired || changed {
                        cache.clear();
                    }
                    if cache.get::<MlxWeights>(&key)?.is_none() {
                        let weights = crate::weights::load_mlx_directory(
                            Path::new(&key.id),
                            WeightDtype::Native,
                            None,
                        )?
                        .materialize_embedding("model.language_model.embed_tokens.weight", stream)?
                        .materialize_embedding("model.visual.pos_embed.weight", stream)?;
                        let bytes = weights.nbytes();
                        cache.insert(key.clone(), weights, bytes)?;
                    }
                    let weights = cache.get::<MlxWeights>(&key)?.cloned().ok_or_else(|| {
                        danmo_mlx::Error::new("Qwen3.5", "resident weights missing")
                    })?;
                    let exec = ExecutionContext::new("assistant", Arc::new(NoopObserver))
                        .with_cancellation(cancel);
                    let mut decoder = decoder;
                    let generation = model::generate_with_callback(
                        &weights,
                        model::PromptInput {
                            config: prepared.config,
                            ids: prepared.ids,
                            positions: prepared.positions,
                            images: prepared.images,
                            sampling: prepared.sampling,
                        },
                        &exec,
                        stream,
                        |token| decoder.push(token),
                    )?;
                    Ok(decoder.finish(generation.finish))
                },
            )
            .map_err(|error| EngineError::message(error.to_string()))?;
        if cancellation.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        if request.unload_each_request {
            self.executor
                .execute("qwen3.5 assistant unload", move |_, _, cache, _| {
                    cache.unload(&model_id);
                    Ok(())
                })
                .map_err(|error| EngineError::message(error.to_string()))?;
        }
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        state.current = Some(completed_model_id);
        state.last_used = Some(Instant::now());
        drop(state);
        Ok(AssistantCompletion {
            content: generated.content.trim().to_string(),
            reasoning_content: generated.reasoning.trim().to_string(),
            prompt_tokens: generated.prompt_tokens,
            completion_tokens: generated.completion_tokens,
            finish: match generated.finish {
                model::Qwen35Finish::Stop => AssistantFinish::Stop,
                model::Qwen35Finish::Length => AssistantFinish::Length,
            },
        })
    }

    pub fn unload(&self) -> Result<(), EngineError> {
        let _run = self
            .run_lock
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        self.executor
            .execute("qwen3.5 assistant cache clear", |_, _, cache, _| {
                cache.clear();
                Ok(())
            })
            .map_err(|error| EngineError::message(error.to_string()))?;
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        state.current = None;
        state.last_used = None;
        Ok(())
    }

    pub fn cache_status(&self) -> Result<AssistantCacheStatus, EngineError> {
        let _run = self
            .run_lock
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let current = self
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .current
            .clone();
        self.executor
            .execute("qwen3.5 assistant cache status", move |_, _, cache, _| {
                Ok(AssistantCacheStatus {
                    model: current,
                    entries: cache.len(),
                    used_bytes: cache.used_bytes(),
                    budget_bytes: cache.budget_bytes(),
                })
            })
            .map_err(|error| EngineError::message(error.to_string()))
    }
}

struct Prepared {
    config: Qwen35Config,
    decoder: StreamDecoder,
    ids: Vec<i32>,
    positions: Vec<[i32; 3]>,
    images: Vec<model::Qwen35Image>,
    sampling: model::Qwen35Sampling,
    prompt_tokens: usize,
}

struct GeneratedText {
    content: String,
    reasoning: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    finish: model::Qwen35Finish,
}

fn prepare(bundle: &Path, request: &AssistantRequest) -> Result<Prepared, EngineError> {
    if request.messages.is_empty() {
        return Err(EngineError::bad_request("messages must not be empty"));
    }
    if !matches!(
        request.messages.last().map(|message| message.role),
        Some(AssistantRole::User)
    ) {
        return Err(EngineError::bad_request(
            "the last message must have role user",
        ));
    }
    if !request.temperature.is_finite()
        || request.temperature < 0.0
        || !request.top_p.is_finite()
        || request.top_p <= 0.0
        || request.top_p > 1.0
        || request.top_k < 0
        || request.max_tokens == 0
        || !request.presence_penalty.is_finite()
    {
        return Err(EngineError::bad_request("invalid sampling parameters"));
    }
    if request
        .messages
        .iter()
        .enumerate()
        .any(|(index, message)| message.role == AssistantRole::System && index != 0)
    {
        return Err(EngineError::bad_request(
            "system is only allowed as the first message",
        ));
    }
    let config =
        Qwen35Config::load(bundle).map_err(|error| EngineError::Resolve(error.to_string()))?;
    let tokenizer_path = bundle.join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|error| EngineError::Resolve(format!("{}: {error}", tokenizer_path.display())))?;
    let think_end = special_token_id(&tokenizer_path, "</think>")?;
    let image_count = request
        .messages
        .iter()
        .flat_map(|message| message.content.iter())
        .filter(|part| matches!(part, AssistantContent::Image(_)))
        .count();
    if image_count > 4 {
        return Err(EngineError::bad_request(
            "at most four images are accepted per request",
        ));
    }
    for message in &request.messages {
        if message.role != AssistantRole::User
            && message
                .content
                .iter()
                .any(|part| matches!(part, AssistantContent::Image(_)))
        {
            return Err(EngineError::bad_request(
                "images are only accepted in user messages",
            ));
        }
    }
    let text = chat_text(&request.messages, request.reasoning_effort);
    let encoding = tokenizer
        .encode(text, false)
        .map_err(|error| EngineError::bad_request(format!("tokenization failed: {error}")))?;
    let raw: Vec<i32> = encoding.get_ids().iter().map(|id| *id as i32).collect();
    let mut images = Vec::new();
    for message in &request.messages {
        for part in &message.content {
            if let AssistantContent::Image(image) = part {
                let (rgb, width, height) = prepare_image(image)?;
                images.push(model::Qwen35Image { rgb, width, height });
            }
        }
    }
    let (ids, positions) = expand_images(&raw, config.image_token_id, &config, &images)?;
    if ids.len() + request.max_tokens > config.max_position_embeddings {
        return Err(EngineError::bad_request(format!(
            "request has {} prompt tokens and {} output tokens, above the {} token context",
            ids.len(),
            request.max_tokens,
            config.max_position_embeddings
        )));
    }
    Ok(Prepared {
        prompt_tokens: ids.len(),
        decoder: StreamDecoder {
            tokenizer,
            think_end,
            effort: request.reasoning_effort,
            on_delta: Box::new(|_| {}),
            reasoning_ids: Vec::new(),
            content_ids: Vec::new(),
            reasoning_done: request.reasoning_effort == ReasoningEffort::Off,
            reasoning_emitted: String::new(),
            content_emitted: String::new(),
            prompt_tokens: 0,
        },
        config,
        ids,
        positions,
        images,
        sampling: model::Qwen35Sampling {
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: request.top_k,
            presence_penalty: request.presence_penalty,
            seed: request.seed,
            max_tokens: request.max_tokens,
        },
    })
}

fn chat_text(messages: &[AssistantMessage], effort: ReasoningEffort) -> String {
    let mut text = String::new();
    for message in messages {
        text.push_str("<|im_start|>");
        text.push_str(message.role.as_str());
        text.push('\n');
        for part in &message.content {
            match part {
                AssistantContent::Text(value) => text.push_str(value),
                AssistantContent::Image(_) => {
                    text.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                }
            }
        }
        text.push_str("<|im_end|>\n");
    }
    text.push_str("<|im_start|>assistant\n");
    if effort == ReasoningEffort::Off {
        text.push_str("<think>\n\n</think>\n\n");
    } else {
        text.push_str("<think>\n");
    }
    text
}

fn expand_images(
    raw: &[i32],
    image_id: i32,
    config: &Qwen35Config,
    images: &[model::Qwen35Image],
) -> Result<(Vec<i32>, Vec<[i32; 3]>), EngineError> {
    let mut ids = Vec::new();
    let mut positions = Vec::new();
    let mut current = 0i32;
    let mut image_index = 0usize;
    let merge = (config.vision.patch * config.vision.merge) as i32;
    for id in raw {
        if *id != image_id {
            ids.push(*id);
            positions.push([current; 3]);
            current += 1;
            continue;
        }
        let image = images
            .get(image_index)
            .ok_or_else(|| EngineError::bad_request("too many image placeholders"))?;
        let grid_h = image.height as i32 / merge;
        let grid_w = image.width as i32 / merge;
        for y in 0..grid_h {
            for x in 0..grid_w {
                ids.push(image_id);
                positions.push([current, current + y, current + x]);
            }
        }
        current += grid_h.max(grid_w).max(1);
        image_index += 1;
    }
    if image_index != images.len() {
        return Err(EngineError::bad_request(
            "image placeholders do not match image content parts",
        ));
    }
    Ok((ids, positions))
}

fn prepare_image(image: &AssistantImage) -> Result<(Vec<u8>, u32, u32), EngineError> {
    if image.width == 0
        || image.height == 0
        || image.rgb.len() != image.width as usize * image.height as usize * 3
    {
        return Err(EngineError::bad_request("image RGB buffer is invalid"));
    }
    let (width, height) = smart_dimensions(image.width, image.height)?;
    let rgb = if width == image.width && height == image.height {
        image.rgb.clone()
    } else {
        crate::common::image::resize_bicubic(&image.rgb, image.width, image.height, width, height)
            .map_err(|error| EngineError::bad_request(error.to_string()))?
    };
    Ok((rgb, width, height))
}

fn smart_dimensions(width: u32, height: u32) -> Result<(u32, u32), EngineError> {
    if width == 0
        || height == 0
        || width as f64 / height as f64 > 200.0
        || height as f64 / width as f64 > 200.0
    {
        return Err(EngineError::bad_request("image aspect ratio exceeds 200:1"));
    }
    const FACTOR: f64 = 32.0;
    const MIN_PIXELS: f64 = 65_536.0;
    const MAX_PIXELS: f64 = 16_777_216.0;
    let mut w = py_round(width as f64 / FACTOR) * FACTOR;
    let mut h = py_round(height as f64 / FACTOR) * FACTOR;
    if w * h > MAX_PIXELS {
        let beta = (width as f64 * height as f64 / MAX_PIXELS).sqrt();
        w = (width as f64 / beta / FACTOR).floor() * FACTOR;
        h = (height as f64 / beta / FACTOR).floor() * FACTOR;
    } else if w * h < MIN_PIXELS {
        let beta = (MIN_PIXELS / (width as f64 * height as f64)).sqrt();
        w = (width as f64 * beta / FACTOR).ceil() * FACTOR;
        h = (height as f64 * beta / FACTOR).ceil() * FACTOR;
    }
    w = w.max(FACTOR);
    h = h.max(FACTOR);
    if w * h > MAX_PIXELS {
        return Err(EngineError::bad_request(
            "image exceeds the processor pixel budget",
        ));
    }
    Ok((w as u32, h as u32))
}

fn py_round(value: f64) -> f64 {
    let floor = value.floor();
    let difference = value - floor;
    if (difference - 0.5).abs() < 1e-8 {
        if (floor as i64).rem_euclid(2) == 0 {
            floor
        } else {
            floor + 1.0
        }
    } else {
        value.round()
    }
}

fn special_token_id(path: &Path, content: &str) -> Result<i32, EngineError> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| EngineError::Resolve(format!("{}: {error}", path.display())))?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|error| EngineError::Resolve(format!("{}: {error}", path.display())))?;
    value
        .get("added_tokens")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|token| token.get("content").and_then(Value::as_str) == Some(content))
        .and_then(|token| token.get("id"))
        .and_then(Value::as_i64)
        .map(|id| id as i32)
        .ok_or_else(|| EngineError::Resolve(format!("tokenizer has no {content} token")))
}

struct StreamDecoder {
    tokenizer: Tokenizer,
    think_end: i32,
    effort: ReasoningEffort,
    on_delta: Box<dyn FnMut(AssistantDelta) + Send>,
    reasoning_ids: Vec<i32>,
    content_ids: Vec<i32>,
    reasoning_done: bool,
    reasoning_emitted: String,
    content_emitted: String,
    prompt_tokens: usize,
}

impl StreamDecoder {
    fn with_callback(
        mut self,
        prompt_tokens: usize,
        callback: impl FnMut(AssistantDelta) + Send + 'static,
    ) -> Self {
        self.prompt_tokens = prompt_tokens;
        self.on_delta = Box::new(callback);
        self
    }

    fn push(&mut self, token: i32) -> danmo_mlx::Result<bool> {
        if token == self.think_end {
            self.reasoning_done = true;
            return Ok(true);
        }
        if self.reasoning_done {
            self.content_ids.push(token);
            let decoded = decode(&self.tokenizer, &self.content_ids)?;
            emit_delta(
                &decoded,
                &mut self.content_emitted,
                &mut self.on_delta,
                false,
            );
        } else {
            self.reasoning_ids.push(token);
            let decoded = decode(&self.tokenizer, &self.reasoning_ids)?;
            emit_delta(
                &decoded,
                &mut self.reasoning_emitted,
                &mut self.on_delta,
                true,
            );
            if self.reasoning_ids.len() >= self.effort.budget() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn finish(self, finish: model::Qwen35Finish) -> GeneratedText {
        GeneratedText {
            content: decode(&self.tokenizer, &self.content_ids).unwrap_or_default(),
            reasoning: decode(&self.tokenizer, &self.reasoning_ids).unwrap_or_default(),
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.content_ids.len() + self.reasoning_ids.len(),
            finish,
        }
    }
}

fn decode(tokenizer: &Tokenizer, ids: &[i32]) -> danmo_mlx::Result<String> {
    let ids: Vec<u32> = ids.iter().map(|id| *id as u32).collect();
    tokenizer
        .decode(&ids, true)
        .map_err(|error| danmo_mlx::Error::new("Qwen3.5 tokenizer", error.to_string()))
}

fn emit_delta(
    decoded: &str,
    emitted: &mut String,
    callback: &mut dyn FnMut(AssistantDelta),
    reasoning: bool,
) {
    let Some(suffix) = decoded.strip_prefix(emitted.as_str()) else {
        return;
    };
    if suffix.is_empty() {
        return;
    }
    callback(if reasoning {
        AssistantDelta::Reasoning(suffix.to_string())
    } else {
        AssistantDelta::Content(suffix.to_string())
    });
    *emitted = decoded.to_string();
}

fn cache_key(directory: &Path) -> Result<CacheKey, EngineError> {
    let canonical = std::fs::canonicalize(directory)
        .map_err(|error| EngineError::Resolve(format!("{}: {error}", directory.display())))?;
    let mut shards = Vec::new();
    let mut length = 0u64;
    let mut modified_ns = 0u64;
    for entry in std::fs::read_dir(&canonical)
        .map_err(|error| EngineError::Resolve(format!("{}: {error}", canonical.display())))?
    {
        let path = entry
            .map_err(|error| EngineError::Resolve(error.to_string()))?
            .path();
        if path.extension().and_then(|value| value.to_str()) != Some("safetensors") {
            continue;
        }
        let metadata = std::fs::metadata(&path)
            .map_err(|error| EngineError::Resolve(format!("{}: {error}", path.display())))?;
        length = length.saturating_add(metadata.len());
        modified_ns = modified_ns.max(
            metadata
                .modified()
                .ok()
                .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
                .map(|value| value.as_nanos() as u64)
                .unwrap_or(0),
        );
        shards.push(path);
    }
    shards.sort();
    if shards.is_empty() {
        return Err(EngineError::Resolve(format!(
            "no safetensors shards in {}",
            canonical.display()
        )));
    }
    let revision = crate::weights::revision(&shards)?;
    let mix = revision
        .as_bytes()
        .iter()
        .fold(0xcbf29ce484222325u64, |mix, byte| {
            (mix ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
        });
    Ok(CacheKey {
        id: canonical.display().to_string(),
        revision: CacheRevision {
            length,
            modified_ns,
            mix,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_template_preserves_history_and_reasoning_mode() {
        let messages = vec![
            AssistantMessage {
                role: AssistantRole::System,
                content: vec![AssistantContent::Text("be concise".into())],
                reasoning_content: None,
            },
            AssistantMessage {
                role: AssistantRole::User,
                content: vec![AssistantContent::Text("hello".into())],
                reasoning_content: None,
            },
            AssistantMessage {
                role: AssistantRole::Assistant,
                content: vec![AssistantContent::Text("hi".into())],
                reasoning_content: Some("private reasoning".into()),
            },
            AssistantMessage {
                role: AssistantRole::User,
                content: vec![AssistantContent::Text("again".into())],
                reasoning_content: None,
            },
        ];
        let thinking = chat_text(&messages, ReasoningEffort::Medium);
        assert!(thinking.contains("<|im_start|>system\nbe concise<|im_end|>"));
        assert!(thinking.contains("<|im_start|>assistant\nhi<|im_end|>"));
        assert!(!thinking.contains("private reasoning"));
        assert!(thinking.ends_with("<|im_start|>assistant\n<think>\n"));
        assert!(chat_text(&messages, ReasoningEffort::Off)
            .ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn image_expansion_uses_three_axis_positions() {
        let config = crate::common::qwen35::smoke();
        let images = vec![model::Qwen35Image {
            rgb: vec![0; 64 * 32 * 3],
            width: 64,
            height: 32,
        }];
        let (ids, positions) = expand_images(
            &[1, config.image_token_id, 2],
            config.image_token_id,
            &config,
            &images,
        )
        .unwrap();
        assert_eq!(ids.len(), 4);
        assert_eq!(positions[1], [1, 1, 1]);
        assert_eq!(positions[2], [1, 1, 2]);
        assert_eq!(positions[3], [3; 3]);
    }

    #[test]
    fn processor_size_honors_grid_and_minimum_pixels() {
        assert_eq!(smart_dimensions(17, 33).unwrap(), (192, 384));
        assert_eq!(smart_dimensions(64, 64).unwrap(), (256, 256));
        let (width, height) = smart_dimensions(4096, 32).unwrap();
        assert_eq!(width % 32, 0);
        assert_eq!(height % 32, 0);
        assert!(width as u64 * height as u64 <= 16_777_216);
    }

    #[test]
    #[ignore = "loads the real Qwen3.5 bundle; set DANQING_TEST_QWEN35_BUNDLE"]
    fn real_qwen35_text_and_image_completion() {
        let bundle = std::path::PathBuf::from(
            std::env::var("DANQING_TEST_QWEN35_BUNDLE").expect("Qwen3.5 bundle"),
        );
        let worker = AssistantWorker::spawn().unwrap();
        let text = worker.complete(
            &bundle,
            AssistantRequest {
                messages: vec![AssistantMessage {
                    role: AssistantRole::User,
                    content: vec![AssistantContent::Text("Reply with exactly: hello".into())],
                    reasoning_content: None,
                }],
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                max_tokens: 8,
                seed: 1,
                presence_penalty: 0.0,
                reasoning_effort: ReasoningEffort::Off,
                unload_each_request: false,
                cache_ttl: Duration::from_secs(1800),
            },
            CancellationToken::default(),
            |_| {},
        );
        assert!(!text.unwrap().content.trim().is_empty());
        let image = worker.complete(
            &bundle,
            AssistantRequest {
                messages: vec![AssistantMessage {
                    role: AssistantRole::User,
                    content: vec![
                        AssistantContent::Image(AssistantImage {
                            rgb: vec![255; 64 * 64 * 3],
                            width: 64,
                            height: 64,
                        }),
                        AssistantContent::Text("Name the dominant color briefly.".into()),
                    ],
                    reasoning_content: None,
                }],
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                max_tokens: 12,
                seed: 1,
                presence_penalty: 0.0,
                reasoning_effort: ReasoningEffort::Off,
                unload_each_request: false,
                cache_ttl: Duration::from_secs(1800),
            },
            CancellationToken::default(),
            |_| {},
        );
        assert!(!image.unwrap().content.trim().is_empty());
    }

    #[test]
    fn unsupported_architecture_is_rejected_before_loading() {
        let directory =
            std::env::temp_dir().join(format!("danmo-assistant-config-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            directory.join("config.json"),
            r#"{"architectures":["Qwen3ForCausalLM"]}"#,
        )
        .unwrap();
        let error = Qwen35Config::load(&directory).unwrap_err();
        assert!(error
            .to_string()
            .contains("Qwen3_5ForConditionalGeneration"));
        let _ = std::fs::remove_dir_all(&directory);
    }
}
