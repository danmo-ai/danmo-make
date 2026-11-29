use base64::Engine as _;
use serde_json::{json, Value};

use super::{ChatRequest, LlmError, LlmProvider, LlmStreamDelta, Services};

pub struct BuiltinProvider {
    services: Option<Services>,
    settings: Value,
}

impl BuiltinProvider {
    pub fn new(services: Option<Services>, settings: &Value) -> Self {
        Self {
            services,
            settings: settings.clone(),
        }
    }

    #[cfg(feature = "mlx")]
    fn run(
        &self,
        request: &ChatRequest,
        mut on_delta: Box<dyn FnMut(LlmStreamDelta) + Send>,
    ) -> Result<Value, LlmError> {
        let services = self.services.as_ref().ok_or_else(|| {
            LlmError::Unavailable("local assistant worker is not initialized".into())
        })?;
        let bundle = services
            .bundle(&request.model)
            .map_err(LlmError::Unavailable)?;
        let messages = engine_messages(&request.messages)?;
        let cancellation = request.cancellation.clone().unwrap_or_default();
        let completion = services
            .worker
            .complete(
                &bundle,
                danmo_engine::AssistantRequest {
                    messages,
                    temperature: request.temperature as f32,
                    top_p: request.top_p as f32,
                    top_k: request.top_k,
                    max_tokens: request.max_tokens.unwrap_or(1024) as usize,
                    seed: request.seed,
                    presence_penalty: request.presence_penalty as f32,
                    reasoning_effort: request.effort()?,
                    unload_each_request: ChatRequest::unload_each_request(&self.settings),
                    cache_ttl: ChatRequest::cache_ttl(&self.settings),
                },
                cancellation,
                move |delta| {
                    on_delta(match delta {
                        danmo_engine::AssistantDelta::Reasoning(text) => {
                            LlmStreamDelta::Reasoning(text)
                        }
                        danmo_engine::AssistantDelta::Content(text) => {
                            LlmStreamDelta::Content(text)
                        }
                    });
                },
            )
            .map_err(|error| LlmError::Upstream(error.to_string()))?;
        Ok(completion_json(&request.model, completion))
    }

    #[cfg(not(feature = "mlx"))]
    fn run(
        &self,
        _request: &ChatRequest,
        _on_delta: Box<dyn FnMut(LlmStreamDelta) + Send>,
    ) -> Result<Value, LlmError> {
        Err(LlmError::Unavailable(
            "local LLM inference requires an MLX-enabled build".into(),
        ))
    }
}

impl LlmProvider for BuiltinProvider {
    fn block_reason(&self) -> Option<String> {
        if self.services.is_none() {
            Some("local assistant worker is not initialized".into())
        } else {
            None
        }
    }

    fn complete(&self, request: &ChatRequest) -> Result<Value, LlmError> {
        if let Some(reason) = self.block_reason() {
            return Err(LlmError::Unavailable(reason));
        }
        self.run(request, Box::new(|_| {}))
    }

    fn complete_stream(
        &self,
        request: &ChatRequest,
        on_delta: Box<dyn FnMut(LlmStreamDelta) + Send>,
    ) -> Result<Value, LlmError> {
        if let Some(reason) = self.block_reason() {
            return Err(LlmError::Unavailable(reason));
        }
        self.run(request, on_delta)
    }
}

#[cfg(feature = "mlx")]
fn completion_json(model: &str, completion: danmo_engine::AssistantCompletion) -> Value {
    let finish = match completion.finish {
        danmo_engine::AssistantFinish::Stop => "stop",
        danmo_engine::AssistantFinish::Length => "length",
    };
    json!({
        "id": super::completion_id(),
        "object": "chat.completion",
        "created": super::unix_timestamp(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": completion.content,
                "reasoning_content": completion.reasoning_content,
            },
            "finish_reason": finish,
        }],
        "usage": {
            "prompt_tokens": completion.prompt_tokens,
            "completion_tokens": completion.completion_tokens,
            "total_tokens": completion.prompt_tokens + completion.completion_tokens,
        }
    })
}

#[cfg(feature = "mlx")]
fn engine_messages(value: &Value) -> Result<Vec<danmo_engine::AssistantMessage>, LlmError> {
    let rows = value
        .as_array()
        .ok_or_else(|| LlmError::InvalidRequest("messages must be an array".into()))?;
    rows.iter()
        .map(|message| {
            let role = match message.get("role").and_then(Value::as_str) {
                Some("system") => danmo_engine::AssistantRole::System,
                Some("user") => danmo_engine::AssistantRole::User,
                Some("assistant") => danmo_engine::AssistantRole::Assistant,
                other => {
                    return Err(LlmError::InvalidRequest(format!(
                        "unsupported message role {other:?}"
                    )))
                }
            };
            let content = match message.get("content") {
                Some(Value::String(text)) => {
                    vec![danmo_engine::AssistantContent::Text(text.clone())]
                }
                Some(Value::Array(parts)) => parts
                    .iter()
                    .map(engine_content_part)
                    .collect::<Result<Vec<_>, _>>()?,
                _ => {
                    return Err(LlmError::InvalidRequest(
                        "message content must be a string or content parts".into(),
                    ))
                }
            };
            Ok(danmo_engine::AssistantMessage {
                role,
                content,
                reasoning_content: message
                    .get("reasoning_content")
                    .and_then(Value::as_str)
                    .map(str::to_string),
            })
        })
        .collect()
}

#[cfg(feature = "mlx")]
fn engine_content_part(part: &Value) -> Result<danmo_engine::AssistantContent, LlmError> {
    match part.get("type").and_then(Value::as_str) {
        Some("text") => part
            .get("text")
            .and_then(Value::as_str)
            .map(|text| danmo_engine::AssistantContent::Text(text.to_string()))
            .ok_or_else(|| LlmError::InvalidRequest("text content part needs text".into())),
        Some("image_url") => {
            let url = part
                .pointer("/image_url/url")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    LlmError::InvalidRequest("image_url content part needs image_url.url".into())
                })?;
            let (mime, encoded) = url
                .strip_prefix("data:")
                .and_then(|rest| rest.split_once(";base64,"))
                .ok_or_else(|| {
                    LlmError::InvalidRequest(
                        "only data:image/...;base64 image URLs are supported".into(),
                    )
                })?;
            if !mime.starts_with("image/") {
                return Err(LlmError::InvalidRequest(format!(
                    "unsupported image media type {mime}"
                )));
            }
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(encoded)
                .map_err(|error| {
                    LlmError::InvalidRequest(format!("invalid image base64: {error}"))
                })?;
            if bytes.len() > 12 * 1024 * 1024 {
                return Err(LlmError::InvalidRequest(
                    "one image exceeds the 12MB limit".into(),
                ));
            }
            let (rgb, width, height) =
                danmo_engine::image::decode_rgb(&bytes).map_err(LlmError::InvalidRequest)?;
            Ok(danmo_engine::AssistantContent::Image(
                danmo_engine::AssistantImage { rgb, width, height },
            ))
        }
        other => Err(LlmError::InvalidRequest(format!(
            "unsupported content part type {other:?}"
        ))),
    }
}
