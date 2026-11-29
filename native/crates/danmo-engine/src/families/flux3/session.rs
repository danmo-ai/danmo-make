use danmo_contracts::{ImageEditRequest, ImageGenerationRequest, ImageLayoutBox, ImagePromptMode};
#[cfg(feature = "mlx")]
use danmo_mlx::{Array, CacheKey, Dtype, Error, Result as MlxResult, Stream};
#[cfg(feature = "mlx")]
use serde_json::json;
use serde_json::Value;

use super::bbox;
#[cfg(feature = "mlx")]
use super::dit::{Flux3Spec, Mode, Packed};
#[cfg(feature = "mlx")]
use super::reference::PreparedReference;
#[cfg(feature = "mlx")]
use super::{pup, reference, resident, sampling, text, vae};
#[cfg(feature = "mlx")]
use crate::common::qwen3vl::Qwen3VlTextConfig;
#[cfg(feature = "mlx")]
use crate::contract::Artifact;
use crate::contract::{EngineOutput, EngineRequest, ExecutionContext, ResolvedRun};
use crate::error::EngineError;
use crate::families::{FacadeFamily, FacadeSession};
use crate::ports::ResolvePort;
use crate::runtime::GgmlContext;
#[cfg(feature = "mlx")]
use crate::weights::MlxWeights;
use crate::weights::{LoraFile, WeightError};

pub struct Flux3Family;

struct Job {
    model: String,
    prompt: String,
    negative_prompt: String,
    size: Option<String>,
    count: u32,
    steps: Option<u32>,
    guidance: Option<f32>,
    seed: i64,
    scheduler: Option<String>,
    preview: bool,
    boxes: Vec<ImageLayoutBox>,
    prompt_mode: ImagePromptMode,
    loras: Vec<LoraFile>,
    references: Vec<(Vec<u8>, u32, u32)>,
    reference_ids: Vec<String>,
    source_id: Option<String>,
    title: String,
    operation: String,
    metadata: Value,
}

struct Flux3Session {
    bundle: std::path::PathBuf,
    job: Job,
}

#[derive(Clone)]
struct EncodedReference {
    tokens: Vec<f32>,
    ids: Vec<[f32; 4]>,
}

impl FacadeFamily for Flux3Family {
    fn prepare(
        &self,
        _ctx: &GgmlContext,
        run: &ResolvedRun,
        request: &EngineRequest,
        resolver: &dyn ResolvePort,
        _exec: &ExecutionContext,
    ) -> Result<Box<dyn FacadeSession>, EngineError> {
        let mut job = match request {
            EngineRequest::ImageCreate(request) => create_job(request)?,
            EngineRequest::ImageEdit(request) => edit_job(request, run, resolver)?,
            _ => {
                return Err(EngineError::bad_request(
                    "flux3 facade received a non-image request",
                ))
            }
        };
        validate_job(&job)?;
        bbox::validate(&job.boxes, job.references.len())
            .map_err(|error| EngineError::bad_request(error.to_string()))?;
        job.loras = crate::pipeline::lora_files(match request {
            EngineRequest::ImageCreate(request) => &request.adapters,
            EngineRequest::ImageEdit(request) => &request.adapters,
            _ => unreachable!(),
        })?;
        Ok(Box::new(Flux3Session {
            bundle: run.bundle.clone(),
            job,
        }))
    }
}

fn create_job(request: &ImageGenerationRequest) -> Result<Job, EngineError> {
    if request.structural_guide.is_some() {
        return Err(WeightError::NotBuilt(
            "FLUX 3 does not accept ControlNet structural guides".into(),
        )
        .into());
    }
    if request.scheduler_shift.is_some() || request.use_empirical_mu {
        return Err(EngineError::bad_request(
            "FLUX 3 uses the fixed official alpha=16 schedule",
        ));
    }
    Ok(Job {
        model: request.model.clone(),
        prompt: request.prompt.clone(),
        negative_prompt: request.negative_prompt.clone(),
        size: Some(request.size.clone()),
        count: request.n,
        steps: request.steps,
        guidance: request.guidance,
        seed: request
            .seed
            .ok_or_else(|| EngineError::bad_request("FLUX 3 requires a seed"))?,
        scheduler: request.scheduler.clone(),
        preview: request.preview,
        boxes: request.layout_boxes.clone(),
        prompt_mode: request.prompt_mode,
        loras: Vec::new(),
        references: Vec::new(),
        reference_ids: Vec::new(),
        source_id: None,
        title: request.title.clone(),
        operation: "create".into(),
        metadata: request.metadata.clone(),
    })
}

fn edit_job(
    request: &ImageEditRequest,
    run: &ResolvedRun,
    resolver: &dyn ResolvePort,
) -> Result<Job, EngineError> {
    if request.operation != "rewrite" {
        return Err(WeightError::NotBuilt(format!(
            "FLUX 3 edit operation {} is not built",
            request.operation
        ))
        .into());
    }
    if request.mask_asset_id.is_some() {
        return Err(WeightError::NotBuilt(
            "FLUX 3 mask inpainting is not built; use target bounding boxes".into(),
        )
        .into());
    }
    let mut references = Vec::new();
    let mut reference_ids = vec![request.source_asset_id.clone()];
    references.push(resolver.read_source_image(run, &request.source_asset_id)?);
    for id in &request.reference_asset_ids {
        reference_ids.push(id.clone());
        references.push(resolver.read_source_image(run, id)?);
    }
    Ok(Job {
        model: request.model.clone(),
        prompt: request.prompt.clone(),
        negative_prompt: request.negative_prompt.clone(),
        size: request.size.clone(),
        count: request.n,
        steps: request.steps,
        guidance: request.guidance,
        seed: request
            .seed
            .ok_or_else(|| EngineError::bad_request("FLUX 3 edit requires a seed"))?,
        scheduler: request.scheduler.clone(),
        preview: request.preview,
        boxes: request.layout_boxes.clone(),
        prompt_mode: request.prompt_mode,
        loras: Vec::new(),
        references,
        reference_ids,
        source_id: Some(request.source_asset_id.clone()),
        title: request.title.clone(),
        operation: request.operation.clone(),
        metadata: request.metadata.clone(),
    })
}

fn validate_job(job: &Job) -> Result<(), EngineError> {
    if job.prompt.trim().is_empty() {
        return Err(EngineError::bad_request("FLUX 3 prompt is empty"));
    }
    if !job.negative_prompt.trim().is_empty() {
        return Err(EngineError::bad_request("FLUX 3 uses the official empty unconditional caption; negative prompts are not supported"));
    }
    if job.references.len() > 10 {
        return Err(EngineError::bad_request(
            "FLUX 3 accepts at most 10 reference images",
        ));
    }
    if let Some(scheduler) = job.scheduler.as_deref().filter(|value| !value.is_empty()) {
        if scheduler != "flow_match_euler" {
            return Err(EngineError::bad_request(format!(
                "FLUX 3 scheduler {scheduler} is not built"
            )));
        }
    }
    if let Some(size) = &job.size {
        let (width, height) =
            danmo_contracts::parse_size(size).map_err(EngineError::InvalidRequest)?;
        validate_size(width, height)?;
    }
    if let Some(guidance) = job.guidance {
        if !guidance.is_finite() || guidance <= 0.0 {
            return Err(EngineError::bad_request(
                "FLUX 3 guidance must be positive and finite",
            ));
        }
    }
    if job.steps == Some(0) {
        return Err(EngineError::bad_request(
            "FLUX 3 steps must be at least one",
        ));
    }
    Ok(())
}

fn validate_size(width: u32, height: u32) -> Result<(), EngineError> {
    if width % 16 != 0
        || height % 16 != 0
        || !(64..=4096).contains(&width)
        || !(64..=4096).contains(&height)
    {
        return Err(EngineError::bad_request(format!(
            "FLUX 3 size {width}x{height} must be divisible by 16 and within 64..=4096"
        )));
    }
    Ok(())
}

impl FacadeSession for Flux3Session {
    fn infer(
        &mut self,
        _ctx: &GgmlContext,
        exec: &ExecutionContext,
    ) -> Result<EngineOutput, EngineError> {
        #[cfg(not(feature = "mlx"))]
        {
            let _ = exec;
            return Err(WeightError::NotBuilt("FLUX 3 requires an MLX build".into()).into());
        }
        #[cfg(feature = "mlx")]
        {
            self.infer_mlx(exec)
        }
    }
}

#[cfg(feature = "mlx")]
impl Flux3Session {
    fn infer_mlx(&self, exec: &ExecutionContext) -> Result<EngineOutput, EngineError> {
        let finished = self.job.boxes.is_empty() && bbox::is_finished(&self.job.prompt);
        let upsampled = self.job.prompt_mode == ImagePromptMode::Upsample && !finished;
        exec.phase("prompt_upsample")?;
        let caption = if upsampled {
            pup::upsample(
                &self.bundle.join("prompt_upsampler"),
                &self.job.prompt,
                &self.job.references,
                &self.job.boxes,
                exec,
            )?
        } else {
            bbox::direct_caption(&self.job.prompt, &self.job.boxes, self.job.references.len())
                .map_err(|error| EngineError::bad_request(error.to_string()))?
        };
        let prepared = reference::prepare_all(self.job.references.clone())
            .map_err(|error| EngineError::message(error.to_string()))?;
        let (width, height, crop) = output_geometry(self.job.size.as_deref(), &prepared)
            .map_err(|error| EngineError::message(error.to_string()))?;
        resident::load_transformer(&self.bundle.join("transformer"))
            .map_err(|error| EngineError::message(error.to_string()))?;
        resident::load_text_encoder(&self.bundle.join("text_encoder"))
            .map_err(|error| EngineError::message(error.to_string()))?;
        resident::load_vae(&self.bundle.join("vae"))
            .map_err(|error| EngineError::message(error.to_string()))?;
        let dit_key = resident::cache_key(&self.bundle.join("transformer"))
            .map_err(|error| EngineError::message(error.to_string()))?;
        let text_key = resident::cache_key(&self.bundle.join("text_encoder"))
            .map_err(|error| EngineError::message(error.to_string()))?;
        let vae_key = resident::cache_key(&self.bundle.join("vae"))
            .map_err(|error| EngineError::message(error.to_string()))?;
        let config = Qwen3VlTextConfig::load(&self.bundle.join("text_encoder"))
            .map_err(EngineError::Resolve)?;
        let (text_ids, text_valid) =
            text::tokenize(&self.bundle.join("text_encoder"), &caption, config.vocab)
                .map_err(|error| EngineError::message(error.to_string()))?;
        exec.phase("reference_encode")?;
        let references = encode_references(&vae_key, &prepared)
            .map_err(|error| EngineError::message(error.to_string()))?;
        let count = self.job.count.clamp(1, 8);
        let mut output = EngineOutput {
            steps: 0,
            width: Some(width),
            height: Some(height),
            ..Default::default()
        };
        let mut items = Vec::new();
        for index in 0..count {
            exec.check_cancelled()?;
            let seed = self.job.seed + index as i64;
            let dit_key = dit_key.clone();
            let text_key = text_key.clone();
            let vae_key = vae_key.clone();
            let text_ids = text_ids.clone();
            let text_valid = text_valid.clone();
            let references = references.clone();
            let loras = self.job.loras.clone();
            let exec_job = exec.clone();
            let preview = self.job.preview;
            let requested_steps = self.job.steps;
            let requested_guidance = self.job.guidance;
            let result = crate::runtime::mlx_executor()
                .map_err(|error| EngineError::message(error.to_string()))?
                .execute("flux3 image generation", move |_, stream, cache, _| {
                    generate_one(
                        cache,
                        &dit_key,
                        &text_key,
                        &vae_key,
                        config,
                        &text_ids,
                        &text_valid,
                        references,
                        width,
                        height,
                        requested_steps,
                        requested_guidance,
                        seed,
                        &loras,
                        preview,
                        &exec_job,
                        stream,
                    )
                })
                .map_err(|error| EngineError::message(error.to_string()))?;
            let (mut rgb, steps, flow_map) = (result.rgb, result.steps, result.flow_map);
            let (mut out_w, mut out_h) = (width, height);
            if let Some(crop) = crop {
                (rgb, out_w, out_h) = reference::crop_rgb(&rgb, width, height, crop)
                    .map_err(|error| EngineError::message(error.to_string()))?;
            }
            let metadata = json!({
                "model": self.job.model, "prompt": caption, "input_prompt": self.job.prompt,
                "title": self.job.title, "boxes": self.job.boxes, "width": out_w, "height": out_h,
                "steps": steps, "guidance": if flow_map { Value::Null } else { json!(self.job.guidance.unwrap_or(4.0)) },
                "seed": seed, "upsampled": upsampled, "reference_asset_ids": self.job.reference_ids,
                "batch_index": index, "batch_count": count, "request_metadata": self.job.metadata,
            });
            items.push(metadata.clone());
            let mut artifact = Artifact::png(
                crate::common::png::encode_rgb(out_w, out_h, &rgb),
                out_w as i64,
                out_h as i64,
                metadata,
            );
            artifact.source_action = self.job.operation.clone();
            if let Some(source) = &self.job.source_id {
                artifact.parent_asset_id = Some(source.clone());
                artifact.relation_type = Some("edit".into());
            }
            output.artifacts.push(artifact);
            output.latent_len = (width / 16 * height / 16 * 128) as usize;
            output.graph_computes += steps;
            output.steps = steps;
            output.width = Some(out_w);
            output.height = Some(out_h);
        }
        let mut metadata = items.first().cloned().unwrap_or_else(|| json!({}));
        metadata["items"] = json!(items);
        output.metadata = metadata;
        Ok(output)
    }
}

#[cfg(feature = "mlx")]
fn output_geometry(
    size: Option<&str>,
    references: &[PreparedReference],
) -> MlxResult<(u32, u32, Option<(u32, u32, u32, u32)>)> {
    if let Some(size) = size {
        let (width, height) = danmo_contracts::parse_size(size)
            .map_err(|error| Error::new("FLUX 3", error.to_string()))?;
        validate_size(width, height).map_err(|error| Error::new("FLUX 3", error.to_string()))?;
        return Ok((width, height, None));
    }
    if let Some(first) = references.first() {
        return Ok((
            first.width,
            first.height,
            if references.len() == 1 {
                first.crop
            } else {
                None
            },
        ));
    }
    Ok((1024, 1024, None))
}

#[cfg(feature = "mlx")]
fn encode_references(
    vae_key: &CacheKey,
    references: &[PreparedReference],
) -> MlxResult<Vec<EncodedReference>> {
    if references.is_empty() {
        return Ok(Vec::new());
    }
    let key = vae_key.clone();
    let references = references.to_vec();
    crate::runtime::mlx_executor()?.execute("flux3 reference encode", move |_, stream, cache, _| {
        let weights = resident_weights(cache, &key, "vae")?;
        references
            .iter()
            .enumerate()
            .map(|(index, image)| {
                let planar =
                    crate::common::image::rgb_to_n11_planar(&image.rgb, image.width, image.height)
                        .map_err(|error| Error::new("FLUX 3 reference", error.to_string()))?;
                let (tokens, grid_w, grid_h) =
                    vae::encode(&weights, &planar, image.width, image.height, stream)?;
                Ok(EncodedReference {
                    tokens,
                    ids: reference::latent_ids(grid_w, grid_h, Some(index)),
                })
            })
            .collect()
    })
}

#[cfg(feature = "mlx")]
struct GeneratedImage {
    rgb: Vec<u8>,
    steps: u32,
    flow_map: bool,
}

#[cfg(feature = "mlx")]
fn generate_one(
    cache: &mut danmo_mlx::ModelCache,
    dit_key: &CacheKey,
    text_key: &CacheKey,
    vae_key: &CacheKey,
    config: Qwen3VlTextConfig,
    text_ids: &[i32],
    text_valid: &[bool],
    references: Vec<EncodedReference>,
    width: u32,
    height: u32,
    steps: Option<u32>,
    guidance: Option<f32>,
    seed: i64,
    loras: &[LoraFile],
    preview: bool,
    exec: &ExecutionContext,
    stream: &Stream,
) -> MlxResult<GeneratedImage> {
    let dit_weights = resident_weights(cache, dit_key, "transformer")?;
    let spec = Flux3Spec::from_weights(&dit_weights)?;
    let dit_weights = dit_weights
        .attach_lora_routed(loras, stream, &super::lora::route)
        .map_err(|error| Error::new("FLUX 3 LoRA", error.to_string()))?;
    let steps = steps.unwrap_or(if spec.flow_map { 16 } else { 50 });
    let guidance = if spec.flow_map {
        if guidance.is_some_and(|value| value != 1.0) {
            return Err(Error::new(
                "FLUX 3 sampler",
                "distilled FLUX 3 does not accept CFG guidance",
            ));
        }
        None
    } else {
        Some(guidance.unwrap_or(4.0))
    };
    let schedule = sampling::timesteps(steps)?;
    let text_weights = resident_weights(cache, text_key, "text encoder")?;
    let conditional = text::encode(&text_weights, config, text_ids, text_valid, stream)?;
    let unconditional = if spec.flow_map {
        None
    } else {
        let empty = text::tokenize(std::path::Path::new(&text_key.id), "", config.vocab)?;
        Some(text::encode(
            &text_weights,
            config,
            &empty.0,
            &empty.1,
            stream,
        )?)
    };
    let grid_w = width as i32 / 16;
    let grid_h = height as i32 / 16;
    let sequence = grid_w * grid_h;
    let noise = danmo_mlx::RandomKey::new(seed as u64)?
        .normal(&[sequence, 128], Dtype::Float32, stream)?
        .astype(Dtype::BFloat16, stream)?
        .astype(Dtype::Float32, stream)?;
    let image_ids = reference::latent_ids(grid_w, grid_h, None);
    let reference_data = reference_array(&references, stream)?;
    let reference_ids: Vec<[f32; 4]> = references
        .iter()
        .flat_map(|reference| reference.ids.clone())
        .collect();
    let reference_len = reference_ids.len();
    let image = Mode {
        data: noise.clone(),
        ids: image_ids.clone(),
        timesteps: vec![0.0; sequence as usize],
        bounds: vec![(0, sequence as usize)],
    };
    let image_cond = Mode {
        data: reference_data.clone(),
        ids: reference_ids.clone(),
        timesteps: vec![0.0; reference_ids.len()],
        bounds: vec![(0, reference_ids.len())],
    };
    let text_mode = Mode {
        data: conditional.tokens.clone(),
        ids: conditional.ids.clone(),
        timesteps: vec![0.0; conditional.ids.len()],
        bounds: vec![(0, conditional.ids.len())],
    };
    let mut packed = if spec.flow_map {
        Packed {
            image,
            image_cond,
            text: text_mode,
        }
    } else {
        let uncond = unconditional
            .ok_or_else(|| Error::new("FLUX 3 sampler", "base unconditional text is missing"))?;
        let uncond_len = uncond.ids.len();
        let conditional_len = conditional.ids.len();
        Packed {
            image: Mode {
                data: Array::concatenate_axis(&[noise.clone(), noise], 0, stream)?,
                ids: [image_ids.clone(), image_ids].concat(),
                timesteps: vec![0.0; sequence as usize * 2],
                bounds: vec![
                    (0, sequence as usize),
                    (sequence as usize, sequence as usize * 2),
                ],
            },
            image_cond: Mode {
                data: Array::concatenate_axis(
                    &[reference_data.clone(), reference_data],
                    0,
                    stream,
                )?,
                ids: [reference_ids.clone(), reference_ids].concat(),
                timesteps: vec![0.0; reference_len * 2],
                bounds: vec![(0, reference_len), (reference_len, reference_len * 2)],
            },
            text: Mode {
                data: Array::concatenate_axis(&[uncond.tokens, conditional.tokens], 0, stream)?,
                ids: [uncond.ids, conditional.ids].concat(),
                timesteps: vec![0.0; uncond_len + conditional_len],
                bounds: vec![(0, uncond_len), (uncond_len, uncond_len + conditional_len)],
            },
        }
    };
    let vae_weights = resident_weights(cache, vae_key, "vae")?;
    let interval = exec.observer.preview_interval_steps();
    let max_edge = exec.observer.preview_max_edge();
    let final_tokens = sampling::denoise(
        &dit_weights,
        spec,
        &mut packed,
        &schedule,
        guidance,
        exec,
        stream,
        |step, tokens| {
            if preview
                && interval
                    .is_some_and(|interval| step == 1 || step % interval == 0 || step == steps)
            {
                let decoded = vae::decode(&vae_weights, tokens, grid_w, grid_h, stream)?;
                let rgb = pixels(decoded, width, height, stream)?;
                let (preview_w, preview_h) = preview_size(width, height, max_edge);
                let rgb =
                    crate::common::image::resize_lanczos(&rgb, width, height, preview_w, preview_h)
                        .map_err(|error| Error::new("FLUX 3 preview", error.to_string()))?;
                exec.observer
                    .write_step_preview(&crate::common::png::encode_rgb(preview_w, preview_h, &rgb))
                    .map_err(|error| Error::new("FLUX 3 preview", error.to_string()))?;
            }
            Ok(())
        },
    )?;
    let decoded = vae::decode(&vae_weights, &final_tokens, grid_w, grid_h, stream)?;
    Ok(GeneratedImage {
        rgb: pixels(decoded, width, height, stream)?,
        steps,
        flow_map: spec.flow_map,
    })
}

#[cfg(feature = "mlx")]
fn reference_array(references: &[EncodedReference], stream: &Stream) -> MlxResult<Array> {
    if references.is_empty() {
        return Array::from_f32_slice(&[], &[0, 128]);
    }
    let values: Vec<f32> = references
        .iter()
        .flat_map(|reference| reference.tokens.clone())
        .collect();
    Array::from_f32_slice(&values, &[(values.len() / 128) as i32, 128])?
        .astype(Dtype::BFloat16, stream)
}

#[cfg(feature = "mlx")]
fn resident_weights(
    cache: &mut danmo_mlx::ModelCache,
    key: &CacheKey,
    role: &str,
) -> MlxResult<MlxWeights> {
    cache
        .get::<MlxWeights>(key)?
        .cloned()
        .ok_or_else(|| Error::new("FLUX 3 resident", format!("{role} is not resident")))
}

#[cfg(feature = "mlx")]
fn pixels(decoded: Array, width: u32, height: u32, stream: &Stream) -> MlxResult<Vec<u8>> {
    let shape = decoded.shape();
    if shape != vec![1, 3, height as i32, width as i32] {
        return Err(Error::new(
            "FLUX 3 VAE",
            format!("decoded shape {shape:?} does not match {width}x{height}"),
        ));
    }
    let values = decoded.to_vec_f32(stream)?;
    let plane = width as usize * height as usize;
    let mut rgb = vec![0u8; plane * 3];
    for pixel in 0..plane {
        for channel in 0..3 {
            rgb[pixel * 3 + channel] =
                ((values[pixel + channel * plane].clamp(-1.0, 1.0) + 1.0) * 127.5) as u8;
        }
    }
    Ok(rgb)
}

#[cfg(feature = "mlx")]
fn preview_size(width: u32, height: u32, max_edge: u32) -> (u32, u32) {
    let long = width.max(height);
    if max_edge == 0 || long <= max_edge {
        return (width, height);
    }
    (
        ((width as u64 * max_edge as u64) / long as u64).max(1) as u32,
        ((height as u64 * max_edge as u64) / long as u64).max(1) as u32,
    )
}
