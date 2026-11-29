pub mod model;
pub mod vision;

use danmo_mlx::{Error, Result};
use serde_json::Value;

#[derive(Debug, Clone)]
pub struct Qwen35VisionConfig {
    pub hidden: i32,
    pub heads: i32,
    pub depth: u32,
    pub output: i32,
    pub patch: u32,
    pub temporal: u32,
    pub merge: u32,
    pub position_embeddings: u32,
}

impl Qwen35VisionConfig {
    pub fn head(&self) -> i32 {
        self.hidden / self.heads
    }

    fn from_json(value: &Value, output: i32) -> Result<Self> {
        let required = |key: &str| {
            value.get(key).and_then(Value::as_i64).ok_or_else(|| {
                Error::new("Qwen3.5 vision", format!("vision config {key} is missing"))
            })
        };
        let config = Self {
            hidden: required("hidden_size")? as i32,
            heads: required("num_heads")? as i32,
            depth: required("depth")? as u32,
            output,
            patch: required("patch_size")? as u32,
            temporal: required("temporal_patch_size")? as u32,
            merge: required("spatial_merge_size")? as u32,
            position_embeddings: required("num_position_embeddings")? as u32,
        };
        if config.hidden < 1
            || config.heads < 1
            || config.hidden % config.heads != 0
            || config.head() % 4 != 0
            || config.depth == 0
            || config.patch == 0
            || config.temporal == 0
            || config.merge == 0
            || config.position_embeddings == 0
        {
            return Err(Error::new("Qwen3.5 vision", "invalid vision geometry"));
        }
        Ok(config)
    }
}

#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub vocab: i32,
    pub hidden: i32,
    pub layers: u32,
    pub heads: i32,
    pub kv_heads: i32,
    pub head: i32,
    pub rotary: i32,
    pub linear_k_heads: i32,
    pub linear_v_heads: i32,
    pub linear_head: i32,
    pub linear_key: i32,
    pub linear_value: i32,
    pub conv: i32,
    pub theta: f32,
    pub mrope: [i32; 3],
    pub full_attention_interval: u32,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub image_token_id: i32,
    pub eos: Vec<i32>,
    pub vision: Qwen35VisionConfig,
}

impl Qwen35Config {
    pub fn full_attention(&self, layer: u32) -> bool {
        self.full_attention_interval > 0 && (layer + 1) % self.full_attention_interval == 0
    }

    pub fn from_json(value: &Value) -> Result<Self> {
        let architecture = value
            .get("architectures")
            .and_then(Value::as_array)
            .and_then(|rows| rows.first())
            .and_then(Value::as_str)
            .unwrap_or("");
        if architecture != "Qwen3_5ForConditionalGeneration" {
            return Err(Error::new(
                "Qwen3.5",
                format!("architecture {architecture:?} is not Qwen3_5ForConditionalGeneration"),
            ));
        }
        let text = value
            .get("text_config")
            .ok_or_else(|| Error::new("Qwen3.5", "text_config is missing"))?;
        let required = |key: &str| {
            text.get(key)
                .and_then(Value::as_i64)
                .ok_or_else(|| Error::new("Qwen3.5", format!("text config {key} is missing")))
        };
        let hidden = required("hidden_size")? as i32;
        let heads = required("num_attention_heads")? as i32;
        let kv_heads = required("num_key_value_heads")? as i32;
        let head = required("head_dim")? as i32;
        let linear_k_heads = required("linear_num_key_heads")? as i32;
        let linear_v_heads = required("linear_num_value_heads")? as i32;
        let linear_head = required("linear_value_head_dim")? as i32;
        if required("linear_key_head_dim")? as i32 != linear_head {
            return Err(Error::new(
                "Qwen3.5",
                "different linear key/value head dimensions are not implemented",
            ));
        }
        let linear_key = linear_k_heads * linear_head;
        let linear_value = linear_v_heads * linear_head;
        let rope = text
            .get("rope_parameters")
            .or_else(|| text.get("rope_scaling"))
            .ok_or_else(|| Error::new("Qwen3.5", "rope_parameters is missing"))?;
        let theta =
            rope.get("rope_theta")
                .and_then(Value::as_f64)
                .ok_or_else(|| Error::new("Qwen3.5", "rope_theta is missing"))? as f32;
        let partial = rope
            .get("partial_rotary_factor")
            .and_then(Value::as_f64)
            .unwrap_or(0.25);
        let rotary = (head as f64 * partial).round() as i32;
        let section = rope
            .get("mrope_section")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::new("Qwen3.5", "mrope_section is missing"))?;
        if section.len() != 3 {
            return Err(Error::new(
                "Qwen3.5",
                "mrope_section must have three entries",
            ));
        }
        let mut mrope = [0i32; 3];
        for (index, item) in section.iter().enumerate() {
            mrope[index] = item
                .as_i64()
                .ok_or_else(|| Error::new("Qwen3.5", "mrope_section is not numeric"))?
                as i32;
        }
        let layer_types = text
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::new("Qwen3.5", "layer_types is missing"))?;
        let layers = required("num_hidden_layers")? as u32;
        if layer_types.len() != layers as usize
            || layer_types
                .iter()
                .any(|item| !matches!(item.as_str(), Some("linear_attention" | "full_attention")))
        {
            return Err(Error::new(
                "Qwen3.5",
                "layer_types does not match the tower",
            ));
        }
        let full_attention_interval = required("full_attention_interval")? as u32;
        if full_attention_interval == 0 {
            return Err(Error::new(
                "Qwen3.5",
                "full_attention_interval must be positive",
            ));
        }
        for (index, item) in layer_types.iter().enumerate() {
            let expected = (index + 1) % full_attention_interval as usize == 0;
            if (item.as_str() == Some("full_attention")) != expected {
                return Err(Error::new(
                    "Qwen3.5",
                    "non-uniform full-attention placement is not implemented",
                ));
            }
        }
        let eos = match text.get("eos_token_id") {
            Some(Value::Number(number)) => vec![number.as_i64().unwrap_or(0) as i32],
            Some(Value::Array(rows)) => rows
                .iter()
                .map(|item| {
                    item.as_i64()
                        .map(|value| value as i32)
                        .ok_or_else(|| Error::new("Qwen3.5", "eos_token_id is not numeric"))
                })
                .collect::<Result<Vec<_>>>()?,
            _ => return Err(Error::new("Qwen3.5", "eos_token_id is missing")),
        };
        let output = hidden;
        let config = Self {
            vocab: required("vocab_size")? as i32,
            hidden,
            layers,
            heads,
            kv_heads,
            head,
            rotary,
            linear_k_heads,
            linear_v_heads,
            linear_head,
            linear_key,
            linear_value,
            conv: linear_key * 2 + linear_value,
            theta,
            mrope,
            full_attention_interval,
            max_position_embeddings: required("max_position_embeddings")? as usize,
            tie_word_embeddings: text
                .get("tie_word_embeddings")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            image_token_id: value
                .get("image_token_id")
                .and_then(Value::as_i64)
                .ok_or_else(|| Error::new("Qwen3.5", "image_token_id is missing"))?
                as i32,
            eos,
            vision: Qwen35VisionConfig::from_json(
                value
                    .get("vision_config")
                    .ok_or_else(|| Error::new("Qwen3.5", "vision_config is missing"))?,
                output,
            )?,
        };
        config.validate()?;
        Ok(config)
    }

    pub fn load(directory: &std::path::Path) -> Result<Self> {
        let path = directory.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|error| {
            Error::new("Qwen3.5 config", format!("{}: {error}", path.display()))
        })?;
        let value: Value = serde_json::from_str(&text).map_err(|error| {
            Error::new("Qwen3.5 config", format!("{}: {error}", path.display()))
        })?;
        Self::from_json(&value)
    }

    pub fn validate(&self) -> Result<()> {
        if self.vocab < 1
            || self.hidden < 1
            || self.heads < 1
            || self.head < 1
            || self.kv_heads < 1
            || self.heads % self.kv_heads != 0
            || self.layers == 0
            || self.head < 2
            || self.rotary < 2
            || self.rotary > self.head
            || self.rotary % 2 != 0
            || self.linear_k_heads < 1
            || self.linear_v_heads < 1
            || self.linear_v_heads % self.linear_k_heads != 0
            || self.linear_head < 1
            || self.mrope.iter().sum::<i32>() * 2 != self.rotary
            || self.eos.is_empty()
        {
            return Err(Error::new("Qwen3.5", "invalid text or MRoPE geometry"));
        }
        Ok(())
    }
}

#[cfg(test)]
pub fn smoke() -> Qwen35Config {
    Qwen35Config {
        vocab: 248320,
        hidden: 2560,
        layers: 32,
        heads: 16,
        kv_heads: 4,
        head: 256,
        rotary: 64,
        linear_k_heads: 16,
        linear_v_heads: 32,
        linear_head: 128,
        linear_key: 2048,
        linear_value: 4096,
        conv: 8192,
        theta: 10000000.0,
        mrope: [11, 11, 10],
        full_attention_interval: 4,
        max_position_embeddings: 262144,
        tie_word_embeddings: true,
        image_token_id: 248056,
        eos: vec![248044],
        vision: Qwen35VisionConfig {
            hidden: 1024,
            heads: 16,
            depth: 24,
            output: 2560,
            patch: 16,
            temporal: 2,
            merge: 2,
            position_embeddings: 2304,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen35_4b_real_config_is_accepted() {
        let value = serde_json::json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "image_token_id": 248056,
            "text_config": {
                "head_dim": 256,
                "hidden_size": 2560,
                "intermediate_size": 9216,
                "full_attention_interval": 4,
                "layer_types": (0..32).map(|index| if (index + 1) % 4 == 0 {
                    "full_attention"
                } else {
                    "linear_attention"
                }).collect::<Vec<_>>(),
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "max_position_embeddings": 262144,
                "num_attention_heads": 16,
                "num_hidden_layers": 32,
                "num_key_value_heads": 4,
                "eos_token_id": 248044,
                "tie_word_embeddings": true,
                "vocab_size": 248320,
                "rope_parameters": {
                    "mrope_section": [11, 11, 10],
                    "rope_theta": 10000000,
                    "partial_rotary_factor": 0.25
                }
            },
            "vision_config": {
                "depth": 24,
                "hidden_size": 1024,
                "num_heads": 16,
                "num_position_embeddings": 2304,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2
            }
        });
        let config = Qwen35Config::from_json(&value).unwrap();
        assert_eq!(config.hidden, 2560);
        assert_eq!(config.rotary, 64);
        assert_eq!(config.linear_value, 4096);
        assert!(config.full_attention(3));
        assert!(!config.full_attention(2));
        assert_eq!(config.vision.output, 2560);
    }
}
