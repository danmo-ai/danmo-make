use danmo_mlx::{Array, Dtype, Error, LinearWeight, Result, Stream};
use serde_json::Value;

use crate::weights::MlxWeights;

#[derive(Debug, Clone, Copy)]
pub struct Qwen3VlTextConfig {
    pub vocab: i64,
    pub hidden: i32,
    pub layers: u32,
    pub heads: i32,
    pub kv_heads: i32,
    pub head: i32,
    pub intermediate: i32,
    pub theta: f32,
    pub mrope: [i32; 3],
}

impl Qwen3VlTextConfig {
    pub fn from_json(value: &Value) -> std::result::Result<Self, String> {
        let text = value.get("text_config").unwrap_or(value);
        let get = |key: &str| {
            text.get(key)
                .and_then(Value::as_i64)
                .ok_or_else(|| format!("text config {key} is missing"))
        };
        let rope = text
            .get("rope_parameters")
            .or_else(|| text.get("rope_scaling"));
        let theta =
            text.get("rope_theta")
                .and_then(Value::as_f64)
                .or_else(|| {
                    rope.and_then(|v| v.get("rope_theta"))
                        .and_then(Value::as_f64)
                })
                .ok_or_else(|| "text config rope_theta is missing".to_string())? as f32;
        let section = rope
            .and_then(|v| v.get("mrope_section"))
            .and_then(Value::as_array)
            .ok_or_else(|| "text config mrope_section is missing".to_string())?;
        if section.len() != 3 {
            return Err("mrope_section must have three entries".into());
        }
        let mut mrope = [0; 3];
        for (index, value) in section.iter().enumerate() {
            mrope[index] = value
                .as_i64()
                .ok_or_else(|| "mrope_section is not numeric".to_string())?
                as i32;
        }
        Ok(Self {
            vocab: get("vocab_size")?,
            hidden: get("hidden_size")? as i32,
            layers: get("num_hidden_layers")? as u32,
            heads: get("num_attention_heads")? as i32,
            kv_heads: get("num_key_value_heads")? as i32,
            head: get("head_dim")? as i32,
            intermediate: get("intermediate_size")? as i32,
            theta,
            mrope,
        })
    }

    pub fn load(directory: &std::path::Path) -> std::result::Result<Self, String> {
        let path = directory.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        let value: Value =
            serde_json::from_str(&text).map_err(|error| format!("{}: {error}", path.display()))?;
        Self::from_json(&value)
    }

    pub fn validate(self) -> Result<Self> {
        // `hidden` is the residual width; the attention width is
        // `heads * head`, which is wider on Qwen3 (5120 residual vs 8192 on a
        // 64-head/128-dim tower) and on MiniMax H3 Image. The q/k/v/o shapes are
        // checked by their reshapes and linears at run time, so they are not
        // re-derived here.
        if self.hidden < 1
            || self.heads % self.kv_heads != 0
            || self.intermediate < 1
            || self.head < 2
            || self.head % 2 != 0
            || self.layers == 0
            || self.mrope.iter().any(|v| *v < 0)
            || self.mrope.iter().sum::<i32>() * 2 != self.head
        {
            return Err(Error::new(
                "Qwen3-VL",
                "invalid text tower geometry or MRoPE sections",
            ));
        }
        Ok(self)
    }
}

pub fn encode_ids_full(
    weights: &MlxWeights,
    config: Qwen3VlTextConfig,
    ids: &[i32],
    valid: &[bool],
    selected: &[u32],
    stream: &Stream,
) -> Result<Array> {
    config.validate()?;
    if ids.is_empty() || ids.len() != valid.len() || selected.is_empty() {
        return Err(Error::new("Qwen3-VL", "empty or mismatched text input"));
    }
    if selected
        .iter()
        .any(|layer| *layer == 0 || *layer > config.layers)
    {
        return Err(Error::new(
            "Qwen3-VL",
            "selected hidden state is outside the tower",
        ));
    }
    let prefix = text_prefix(weights)?;
    let sequence = ids.len() as i32;
    let indices = Array::from_i32_slice(ids, &[sequence])?;
    let embedding = weights.embedding(&format!("{prefix}embed_tokens.weight"), stream)?;
    let mut hidden = embedding
        .take_axis(&indices, 0, stream)?
        .reshape(&[1, sequence, config.hidden], stream)?;
    let mask = causal_padding_mask(valid)?;
    let (cos, sin) = position_embeddings(config, valid, hidden.dtype(), stream)?;
    let mut captured = Vec::new();
    for layer in 0..config.layers {
        hidden = layer_forward(
            weights, config, &prefix, layer, &hidden, &mask, &cos, &sin, stream,
        )?;
        if selected.contains(&(layer + 1)) {
            captured.push(hidden.clone());
        }
        if selected.iter().max() == Some(&(layer + 1)) {
            break;
        }
    }
    Array::concatenate_axis(&captured, 2, stream)?.astype(Dtype::BFloat16, stream)
}

pub fn text_prefix(weights: &MlxWeights) -> Result<String> {
    for prefix in ["model.language_model.", "language_model.", "model.", ""] {
        if weights.has(&format!("{prefix}embed_tokens.weight")) {
            return Ok(prefix.into());
        }
    }
    Err(Error::new("Qwen3-VL", "text embedding tensor is missing"))
}

fn layer_forward(
    weights: &MlxWeights,
    config: Qwen3VlTextConfig,
    prefix: &str,
    layer: u32,
    hidden: &Array,
    mask: &Array,
    cos: &Array,
    sin: &Array,
    stream: &Stream,
) -> Result<Array> {
    let path = format!("{prefix}layers.{layer}");
    let norm = weight(
        weights,
        &path,
        "input_layernorm.weight",
        hidden.dtype(),
        stream,
    )?;
    let attended = attention(
        weights,
        config,
        &path,
        &hidden.rms_norm(Some(&norm), 1e-6, stream)?,
        mask,
        cos,
        sin,
        stream,
    )?;
    let hidden = Array::add(hidden, &attended, stream)?;
    let norm = weight(
        weights,
        &path,
        "post_attention_layernorm.weight",
        hidden.dtype(),
        stream,
    )?;
    let normed = hidden.rms_norm(Some(&norm), 1e-6, stream)?;
    let gate = linear(weights, &path, "mlp.gate_proj.weight")?
        .apply(&normed, None, stream)?
        .silu(stream)?;
    let up = linear(weights, &path, "mlp.up_proj.weight")?.apply(&normed, None, stream)?;
    let mlp = linear(weights, &path, "mlp.down_proj.weight")?.apply(
        &Array::multiply(&gate, &up, stream)?,
        None,
        stream,
    )?;
    Array::add(&hidden, &mlp, stream)
}

fn attention(
    weights: &MlxWeights,
    config: Qwen3VlTextConfig,
    prefix: &str,
    hidden: &Array,
    mask: &Array,
    cos: &Array,
    sin: &Array,
    stream: &Stream,
) -> Result<Array> {
    let shape = hidden.shape();
    let (batch, sequence) = (shape[0], shape[1]);
    let mut q = linear(weights, prefix, "self_attn.q_proj.weight")?
        .apply(hidden, None, stream)?
        .reshape(&[batch, sequence, config.heads, config.head], stream)?;
    let mut k = linear(weights, prefix, "self_attn.k_proj.weight")?
        .apply(hidden, None, stream)?
        .reshape(&[batch, sequence, config.kv_heads, config.head], stream)?;
    let mut v = linear(weights, prefix, "self_attn.v_proj.weight")?
        .apply(hidden, None, stream)?
        .reshape(&[batch, sequence, config.kv_heads, config.head], stream)?;
    let q_norm = weight(
        weights,
        prefix,
        "self_attn.q_norm.weight",
        q.dtype(),
        stream,
    )?;
    let k_norm = weight(
        weights,
        prefix,
        "self_attn.k_norm.weight",
        k.dtype(),
        stream,
    )?;
    q = apply_rope(&q.rms_norm(Some(&q_norm), 1e-6, stream)?, cos, sin, stream)?;
    k = apply_rope(&k.rms_norm(Some(&k_norm), 1e-6, stream)?, cos, sin, stream)?;
    let groups = config.heads / config.kv_heads;
    if groups > 1 {
        k = k.repeat_axis(groups, 2, stream)?;
        v = v.repeat_axis(groups, 2, stream)?;
    }
    q = q.transpose_axes(&[0, 2, 1, 3], stream)?;
    k = k.transpose_axes(&[0, 2, 1, 3], stream)?;
    v = v.transpose_axes(&[0, 2, 1, 3], stream)?;
    let output = Array::scaled_dot_product_attention(
        &q.astype(Dtype::Float32, stream)?,
        &k.astype(Dtype::Float32, stream)?,
        &v.astype(Dtype::Float32, stream)?,
        1.0 / (config.head as f32).sqrt(),
        "",
        Some(mask),
        stream,
    )?
    .astype(q.dtype(), stream)?
    .transpose_axes(&[0, 2, 1, 3], stream)?
    .reshape(&[batch, sequence, config.heads * config.head], stream)?;
    linear(weights, prefix, "self_attn.o_proj.weight")?.apply(&output, None, stream)
}

/// Standard Qwen3-VL decoder layer with caller-provided MRoPE tables.
/// HF RMSNorm rounds the normalized activation before applying its weight.
pub fn text_layer_forward_standard(
    weights: &MlxWeights,
    config: Qwen3VlTextConfig,
    prefix: &str,
    layer: u32,
    hidden: &Array,
    mask: &Array,
    cos: &Array,
    sin: &Array,
    stream: &Stream,
) -> Result<Array> {
    config.validate()?;
    let path = format!("{prefix}layers.{layer}");
    let norm = weight(
        weights,
        &path,
        "input_layernorm.weight",
        hidden.dtype(),
        stream,
    )?;
    let normed = hf_rms_norm(hidden, &norm, stream)?;
    let attended = attention_standard(weights, config, &path, &normed, mask, cos, sin, stream)?;
    let hidden = Array::add(hidden, &attended, stream)?;
    let norm = weight(
        weights,
        &path,
        "post_attention_layernorm.weight",
        hidden.dtype(),
        stream,
    )?;
    let normed = hf_rms_norm(&hidden, &norm, stream)?;
    let gate = linear(weights, &path, "mlp.gate_proj.weight")?
        .apply(&normed, None, stream)?
        .silu(stream)?;
    let up = linear(weights, &path, "mlp.up_proj.weight")?.apply(&normed, None, stream)?;
    let mlp = linear(weights, &path, "mlp.down_proj.weight")?.apply(
        &Array::multiply(&gate, &up, stream)?,
        None,
        stream,
    )?;
    Array::add(&hidden, &mlp, stream)
}

fn hf_rms_norm(input: &Array, weight: &Array, stream: &Stream) -> Result<Array> {
    let normalized = input.rms_norm(None, 1e-6, stream)?;
    Array::multiply(&normalized, weight, stream)
}

fn attention_standard(
    weights: &MlxWeights,
    config: Qwen3VlTextConfig,
    prefix: &str,
    hidden: &Array,
    mask: &Array,
    cos: &Array,
    sin: &Array,
    stream: &Stream,
) -> Result<Array> {
    let shape = hidden.shape();
    let (batch, sequence) = (shape[0], shape[1]);
    let q = linear(weights, prefix, "self_attn.q_proj.weight")?
        .apply(hidden, None, stream)?
        .reshape(&[batch, sequence, config.heads, config.head], stream)?;
    let k = linear(weights, prefix, "self_attn.k_proj.weight")?
        .apply(hidden, None, stream)?
        .reshape(&[batch, sequence, config.kv_heads, config.head], stream)?;
    let mut v = linear(weights, prefix, "self_attn.v_proj.weight")?
        .apply(hidden, None, stream)?
        .reshape(&[batch, sequence, config.kv_heads, config.head], stream)?;
    let q_norm = weight(
        weights,
        prefix,
        "self_attn.q_norm.weight",
        q.dtype(),
        stream,
    )?;
    let k_norm = weight(
        weights,
        prefix,
        "self_attn.k_norm.weight",
        k.dtype(),
        stream,
    )?;
    let mut q = hf_rms_norm(&q, &q_norm, stream)?;
    let mut k = hf_rms_norm(&k, &k_norm, stream)?;
    // The RoPE tables are `[1, 1, sequence, head]`, so the heads axis is moved
    // ahead of the sequence before rotating. Applying them to `[B, S, heads,
    // head]` would try to broadcast `sequence` against `heads`.
    q = q.transpose_axes(&[0, 2, 1, 3], stream)?;
    k = k.transpose_axes(&[0, 2, 1, 3], stream)?;
    let mut v = v.transpose_axes(&[0, 2, 1, 3], stream)?;
    q = apply_rope(&q, cos, sin, stream)?;
    k = apply_rope(&k, cos, sin, stream)?;
    let groups = config.heads / config.kv_heads;
    if groups > 1 {
        k = k.repeat_axis(groups, 1, stream)?;
        v = v.repeat_axis(groups, 1, stream)?;
    }
    // MLX requires the additive mask to promote to the attention dtype.
    let mask = mask.astype(q.dtype(), stream)?;
    let output = Array::scaled_dot_product_attention(
        &q,
        &k,
        &v,
        1.0 / (config.head as f32).sqrt(),
        "",
        Some(&mask),
        stream,
    )?
    .transpose_axes(&[0, 2, 1, 3], stream)?
    .reshape(&[batch, sequence, config.heads * config.head], stream)?;
    linear(weights, prefix, "self_attn.o_proj.weight")?.apply(&output, None, stream)
}

/// Interleaved three-axis MRoPE tables in the checkpoint's activation dtype.
pub fn position_embeddings_mrope(
    config: Qwen3VlTextConfig,
    positions: &[[f32; 3]],
    dtype: Dtype,
    stream: &Stream,
) -> Result<(Array, Array)> {
    config.validate()?;
    let half = (config.head / 2) as usize;
    let sequence = positions.len();
    let mut cos = vec![0.0f32; sequence * config.head as usize];
    let mut sin = vec![0.0f32; sequence * config.head as usize];
    for (row, position) in positions.iter().enumerate() {
        for pair in 0..half {
            let axis = if pair < config.mrope[1] as usize * 3 && pair % 3 == 1 {
                1
            } else if pair < config.mrope[2] as usize * 3 && pair % 3 == 2 {
                2
            } else {
                0
            };
            let exponent = (2 * pair) as f32 / config.head as f32;
            let frequency = position[axis] * config.theta.powf(-exponent);
            let angle = frequency as f64;
            for duplicate in 0..2 {
                let column = duplicate * half + pair;
                cos[row * config.head as usize + column] = angle.cos() as f32;
                sin[row * config.head as usize + column] = angle.sin() as f32;
            }
        }
    }
    let shape = [1, 1, sequence as i32, config.head];
    Ok((
        Array::from_f32_slice(&cos, &shape)?.astype(dtype, stream)?,
        Array::from_f32_slice(&sin, &shape)?.astype(dtype, stream)?,
    ))
}

fn apply_rope(input: &Array, cos: &Array, sin: &Array, stream: &Stream) -> Result<Array> {
    let dim = input.shape()[3];
    let parts = input.split_sections(&[dim / 2], -1, stream)?;
    let rotated =
        Array::concatenate_axis(&[parts[1].negative(stream)?, parts[0].clone()], -1, stream)?;
    Array::add(
        &Array::multiply(input, cos, stream)?,
        &Array::multiply(&rotated, sin, stream)?,
        stream,
    )
}

fn position_embeddings(
    config: Qwen3VlTextConfig,
    valid: &[bool],
    dtype: Dtype,
    stream: &Stream,
) -> Result<(Array, Array)> {
    let sequence = valid.len();
    let half = (config.head / 2) as usize;
    let mut positions = vec![0f32; sequence * half];
    let mut position = 0i32;
    for (row, is_valid) in valid.iter().enumerate() {
        if *is_valid {
            position += 1;
        }
        let current = if *is_valid { position - 1 } else { 1 };
        for pair in 0..half {
            positions[row * half + pair] = current as f32;
        }
    }
    let positions = Array::from_f32_slice(&positions, &[sequence as i32, half as i32])?;
    let arange = Array::arange(0.0, config.head as f64, 2.0, Dtype::Float32, stream)?;
    let exponent = Array::divide(&arange, &Array::scalar_f32(config.head as f32)?, stream)?;
    let inv = Array::divide(
        &Array::scalar_f32(1.0)?,
        &Array::power(&Array::scalar_f32(config.theta)?, &exponent, stream)?,
        stream,
    )?;
    let freqs = Array::multiply(&positions, &inv, stream)?;
    let emb = Array::concatenate_axis(&[freqs.clone(), freqs], -1, stream)?;
    let cos = emb
        .cos(stream)?
        .expand_dims(0, stream)?
        .expand_dims(2, stream)?;
    let sin = emb
        .sin(stream)?
        .expand_dims(0, stream)?
        .expand_dims(2, stream)?;
    Ok((cos.astype(dtype, stream)?, sin.astype(dtype, stream)?))
}

pub fn causal_padding_mask(valid: &[bool]) -> Result<Array> {
    let sequence = valid.len();
    let mut mask = vec![f32::NEG_INFINITY; sequence * sequence];
    for query in 0..sequence {
        for key in 0..sequence {
            if key <= query && valid[key] {
                mask[query * sequence + key] = 0.0;
            }
        }
    }
    Array::from_f32_slice(&mask, &[1, 1, sequence as i32, sequence as i32])
}

fn qualified(prefix: &str, name: &str) -> String {
    format!("{prefix}.{name}")
}

fn weight<'a>(
    weights: &'a MlxWeights,
    prefix: &str,
    name: &str,
    dtype: Dtype,
    stream: &Stream,
) -> Result<Array> {
    let value = weights.tensor(&qualified(prefix, name))?;
    if value.dtype() == dtype {
        Ok(value.clone())
    } else {
        value.astype(dtype, stream)
    }
}

fn linear<'a>(weights: &'a MlxWeights, prefix: &str, name: &str) -> Result<&'a LinearWeight> {
    weights.linear(&qualified(prefix, name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_qwen3_vl_config_is_accepted() {
        let value: Value = serde_json::from_str(
            r#"{
          "text_config": {"hidden_size":2560,"num_hidden_layers":36,"num_attention_heads":32,
            "num_key_value_heads":8,"head_dim":128,"intermediate_size":9728,"vocab_size":151936,
            "rope_theta":5000000,"rope_scaling":{"mrope_section":[24,20,20]}}
        }"#,
        )
        .unwrap();
        let config = Qwen3VlTextConfig::from_json(&value).unwrap();
        assert_eq!(config.layers, 36);
        assert_eq!(config.mrope, [24, 20, 20]);
        // The published tower has a 2560 residual width with 32 x 128 attention;
        // validation must not require the two to match.
        config.validate().unwrap();
    }

    #[test]
    fn mrope_zero_position_has_unit_cosine_and_zero_sine() {
        let config = Qwen3VlTextConfig {
            vocab: 100,
            hidden: 256,
            layers: 1,
            heads: 2,
            kv_heads: 1,
            head: 128,
            intermediate: 512,
            theta: 5_000_000.0,
            mrope: [24, 20, 20],
        };
        let stream = Stream::cpu().unwrap();
        let (cos, sin) =
            position_embeddings_mrope(config, &[[0.0; 3]], Dtype::Float32, &stream).unwrap();
        assert!(cos
            .to_vec_f32(&stream)
            .unwrap()
            .iter()
            .all(|value| (*value - 1.0).abs() < 1e-6));
        assert!(sin
            .to_vec_f32(&stream)
            .unwrap()
            .iter()
            .all(|value| value.abs() < 1e-6));
    }

    #[test]
    fn text_mask_is_causal_and_drops_padded_keys() {
        let mask = causal_padding_mask(&[true, false, true]).unwrap();
        let values = mask.to_vec_f32(&Stream::cpu().unwrap()).unwrap();
        assert_eq!(values[0], 0.0);
        assert!(values[1].is_infinite());
        assert_eq!(values[2 * 3 + 2], 0.0);
        assert!(values[2 * 3 + 1].is_infinite());
    }
}
