mod builtin;
mod cloud;
mod enhance;
pub mod tasks;

use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub use enhance::{build_enhance_messages, content_from_completion, sanitize_enhanced_prompt};

#[derive(Clone)]
pub struct Services {
    pub registry: PathBuf,
    pub workspace: PathBuf,
    #[cfg(feature = "mlx")]
    pub worker: std::sync::Arc<danmo_engine::AssistantWorker>,
}

impl Services {
    pub fn new(registry: PathBuf, workspace: PathBuf) -> Result<Self, String> {
        #[cfg(feature = "mlx")]
        let worker = std::sync::Arc::new(
            danmo_engine::AssistantWorker::spawn().map_err(|error| error.to_string())?,
        );
        Ok(Self {
            registry,
            workspace,
            #[cfg(feature = "mlx")]
            worker,
        })
    }

    pub fn bundle(&self, model: &str) -> Result<PathBuf, String> {
        danmo_resolve::resolve_bundle(&self.workspace, &self.registry, model)
    }
}

pub fn block_reason(settings: &Value, services: &Services) -> Option<String> {
    from_settings(settings, services).block_reason()
}

pub fn provider_id(settings: &Value) -> &'static str {
    match settings
        .get("llm_inference_provider")
        .and_then(|v| v.as_str())
    {
        Some("openai_compatible") => "openai_compatible",
        _ => "builtin",
    }
}

pub fn resolve_model(settings: &Value, catalog_model_id: &str) -> String {
    let cloud_model = settings
        .get("llm_inference_cloud_model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if provider_id(settings) == "openai_compatible" && !cloud_model.is_empty() {
        return cloud_model.to_string();
    }
    catalog_model_id.to_string()
}

pub fn from_settings(settings: &Value, services: &Services) -> Box<dyn LlmProvider> {
    from_settings_optional(settings, Some(services))
}

fn from_settings_optional(settings: &Value, services: Option<&Services>) -> Box<dyn LlmProvider> {
    match provider_id(settings) {
        "openai_compatible" => Box::new(cloud::OpenAiCompatibleProvider::from_settings(settings)),
        _ => Box::new(builtin::BuiltinProvider::new(services.cloned(), settings)),
    }
}

#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Value,
    pub temperature: f64,
    pub top_p: f64,
    pub max_tokens: Option<u64>,
    pub top_k: i32,
    pub seed: u64,
    pub presence_penalty: f64,
    pub reasoning_effort: String,
    pub cancellation: Option<danmo_engine::CancellationToken>,
}

impl Default for ChatRequest {
    fn default() -> Self {
        Self {
            model: String::new(),
            messages: Value::Null,
            temperature: 0.7,
            top_p: 1.0,
            max_tokens: None,
            top_k: 0,
            seed: 0,
            presence_penalty: 0.0,
            reasoning_effort: "off".into(),
            cancellation: None,
        }
    }
}

impl ChatRequest {
    pub fn to_provider_payload(&self) -> Value {
        let mut payload = json!({
            "model": self.model,
            "messages": self.messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "seed": self.seed,
            "presence_penalty": self.presence_penalty,
            "reasoning_effort": self.reasoning_effort,
            "stream": false,
        });
        if let Some(max_tokens) = self.max_tokens {
            payload["max_tokens"] = json!(max_tokens);
        }
        payload
    }

    #[cfg(feature = "mlx")]
    pub fn effort(&self) -> Result<danmo_engine::ReasoningEffort, LlmError> {
        danmo_engine::ReasoningEffort::parse(&self.reasoning_effort).ok_or_else(|| {
            LlmError::InvalidRequest("reasoning_effort must be off, low, medium, or high".into())
        })
    }

    pub fn cache_ttl(settings: &Value) -> Duration {
        let minutes = settings
            .get("llm_cache_ttl_minutes")
            .and_then(Value::as_u64)
            .unwrap_or(30)
            .max(1);
        Duration::from_secs(minutes * 60)
    }

    pub fn unload_each_request(settings: &Value) -> bool {
        settings
            .get("llm_unload_each_request")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    }
}

#[derive(Debug)]
pub enum LlmError {
    InvalidRequest(String),
    Unavailable(String),
    Upstream(String),
}

impl LlmError {
    pub fn detail(&self) -> &str {
        match self {
            Self::InvalidRequest(msg) | Self::Unavailable(msg) | Self::Upstream(msg) => msg,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum LlmStreamDelta {
    Reasoning(String),
    Content(String),
}

pub trait LlmProvider: Send + Sync {
    fn block_reason(&self) -> Option<String>;
    fn complete(&self, request: &ChatRequest) -> Result<Value, LlmError>;

    fn complete_stream(
        &self,
        request: &ChatRequest,
        mut on_delta: Box<dyn FnMut(LlmStreamDelta) + Send>,
    ) -> Result<Value, LlmError> {
        let response = self.complete(request)?;
        if let Some(reasoning) = response
            .pointer("/choices/0/message/reasoning_content")
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
        {
            on_delta(LlmStreamDelta::Reasoning(reasoning.to_string()));
        }
        if let Some(content) = response
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
        {
            on_delta(LlmStreamDelta::Content(content.to_string()));
        }
        Ok(response)
    }
}

pub fn completion_id() -> String {
    format!("chatcmpl-{}", uuid::Uuid::new_v4().simple())
}

pub fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}
