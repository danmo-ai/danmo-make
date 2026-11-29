use std::collections::HashSet;

use super::{vision, Qwen35Config};
use crate::common::lm_sample::{sample_top_k_p, XorShift64};
use crate::contract::ExecutionContext;
use crate::weights::MlxWeights;
use danmo_mlx::{Array, Dtype, Error, Result, Stream};

pub use super::vision::Qwen35Image;

pub struct PromptInput {
    pub config: Qwen35Config,
    pub ids: Vec<i32>,
    pub positions: Vec<[i32; 3]>,
    pub images: Vec<Qwen35Image>,
    pub sampling: Qwen35Sampling,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen35Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub presence_penalty: f32,
    pub seed: u64,
    pub max_tokens: usize,
}

struct FullCache {
    key: Array,
    value: Array,
}

struct LinearCache {
    conv: Array,
    state: Array,
}

#[derive(Default)]
struct Cache {
    full: std::collections::HashMap<u32, FullCache>,
    linear: std::collections::HashMap<u32, LinearCache>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen35Finish {
    Stop,
    Length,
}

pub struct Qwen35Generation {
    pub ids: Vec<i32>,
    pub finish: Qwen35Finish,
}

pub fn generate(
    weights: &MlxWeights,
    input: PromptInput,
    exec: &ExecutionContext,
    stream: &Stream,
) -> Result<Vec<i32>> {
    Ok(generate_with_callback(weights, input, exec, stream, |_| Ok(true))?.ids)
}

pub fn generate_with_callback(
    weights: &MlxWeights,
    input: PromptInput,
    exec: &ExecutionContext,
    stream: &Stream,
    mut on_token: impl FnMut(i32) -> Result<bool>,
) -> Result<Qwen35Generation> {
    let config = &input.config;
    config.validate()?;
    validate_config(weights, config)?;
    if input.ids.is_empty() || input.ids.len() != input.positions.len() {
        return Err(Error::new(
            "Qwen3.5",
            "prompt tokens and positions do not match",
        ));
    }
    if input.ids.len() + input.sampling.max_tokens > config.max_position_embeddings {
        return Err(Error::new("Qwen3.5", "request exceeds the model context"));
    }
    let eos: HashSet<i32> = config.eos.iter().copied().collect();
    let mut hidden = if input.images.is_empty() {
        embed(weights, config, &input.ids, stream)?
    } else {
        let features = vision::encode(weights, &config.vision, &input.images, stream)?;
        embed_with_images(weights, config, &input.ids, &features, stream)?
    };
    let mut cache = Cache::default();
    hidden = forward(
        weights,
        config,
        &hidden,
        &input.positions,
        &mut cache,
        stream,
    )?;
    let mut generated = Vec::new();
    let mut seen: HashSet<i32> = input.ids.iter().copied().collect();
    let mut next_position = input.positions.iter().map(|row| row[0]).max().unwrap_or(0) + 1;
    let mut rng = XorShift64::new(input.sampling.seed);
    let mut finish = Qwen35Finish::Length;
    for token_index in 0..input.sampling.max_tokens {
        exec.check_cancelled()
            .map_err(|error| Error::new("Qwen3.5", error.to_string()))?;
        let logits = next_token(
            weights,
            config,
            &hidden,
            input.sampling.presence_penalty,
            &seen,
            stream,
        )?;
        let token = sample_top_k_p(
            &logits,
            input.sampling.temperature,
            input.sampling.top_p,
            input.sampling.top_k,
            &mut rng,
        )
        .map_err(|error| Error::new("Qwen3.5", error.to_string()))?;
        if eos.contains(&token) {
            finish = Qwen35Finish::Stop;
            break;
        }
        generated.push(token);
        seen.insert(token);
        if !on_token(token)? {
            break;
        }
        exec.progress(
            "assistant",
            (token_index + 1) as u32,
            input.sampling.max_tokens as u32,
        )
        .map_err(|error| Error::new("Qwen3.5", error.to_string()))?;
        hidden = embed(weights, config, &[token], stream)?;
        hidden = forward(
            weights,
            config,
            &hidden,
            &[[next_position; 3]],
            &mut cache,
            stream,
        )?;
        next_position += 1;
    }
    Ok(Qwen35Generation {
        ids: generated,
        finish,
    })
}

fn validate_config(weights: &MlxWeights, config: &Qwen35Config) -> Result<()> {
    let embedding = weights.tensor("model.language_model.embed_tokens.weight")?;
    if embedding.shape() != vec![config.vocab, config.hidden] {
        return Err(Error::new(
            "Qwen3.5",
            "checkpoint vocabulary or hidden width does not match config.json",
        ));
    }
    for layer in 0..config.layers {
        let prefix = format!("model.language_model.layers.{layer}");
        if config.full_attention(layer) {
            weights.linear(&format!("{prefix}.self_attn.q_proj.weight"))?;
        } else {
            weights.linear(&format!("{prefix}.linear_attn.in_proj_qkv.weight"))?;
        }
    }
    Ok(())
}

fn embed(
    weights: &MlxWeights,
    config: &Qwen35Config,
    ids: &[i32],
    stream: &Stream,
) -> Result<Array> {
    let indices = Array::from_i32_slice(ids, &[ids.len() as i32])?;
    weights
        .embedding("model.language_model.embed_tokens.weight", stream)?
        .take_axis(&indices, 0, stream)?
        .reshape(&[1, ids.len() as i32, config.hidden], stream)
}

fn embed_with_images(
    weights: &MlxWeights,
    config: &Qwen35Config,
    ids: &[i32],
    features: &vision::VisionFeatures,
    stream: &Stream,
) -> Result<Array> {
    let hidden = embed(weights, config, ids, stream)?;
    let image_id = config.image_token_id;
    let expected: usize = features
        .grids
        .iter()
        .map(|(t, h, w)| (t * h * w / (config.vision.merge * config.vision.merge) as i32) as usize)
        .sum();
    if features.embeds.shape()[0] as usize != expected {
        return Err(Error::new("Qwen3.5", "vision placeholder count mismatch"));
    }
    let mut parts = Vec::new();
    let mut cursor = 0i32;
    let mut image_row = 0i32;
    while cursor < ids.len() as i32 {
        if ids[cursor as usize] == image_id {
            let start = cursor;
            while cursor < ids.len() as i32 && ids[cursor as usize] == image_id {
                cursor += 1;
            }
            let count = cursor - start;
            let visual = features.embeds.expand_dims(0, stream)?;
            parts.push(visual.slice(
                &[0, image_row, 0],
                &[1, image_row + count, config.hidden],
                &[1, 1, 1],
                stream,
            )?);
            image_row += count;
        } else {
            let start = cursor;
            while cursor < ids.len() as i32 && ids[cursor as usize] != image_id {
                cursor += 1;
            }
            parts.push(hidden.slice(
                &[0, start, 0],
                &[1, cursor, config.hidden],
                &[1, 1, 1],
                stream,
            )?);
        }
    }
    Array::concatenate_axis(&parts, 1, stream)
}

fn forward(
    weights: &MlxWeights,
    config: &Qwen35Config,
    input: &Array,
    positions: &[[i32; 3]],
    cache: &mut Cache,
    stream: &Stream,
) -> Result<Array> {
    let (cos, sin) = rope(config, positions, input.dtype(), stream)?;
    let sequence = input.shape()[1];
    let mask = if sequence > 1 {
        Some(causal_mask(sequence)?)
    } else {
        None
    };
    let mut hidden = input.clone();
    for layer in 0..config.layers {
        let prefix = format!("model.language_model.layers.{layer}");
        let norm = zero_centered_norm(
            weights.tensor(&format!("{prefix}.input_layernorm.weight"))?,
            hidden.dtype(),
            stream,
        )?;
        let normed = hidden.rms_norm(Some(&norm), 1e-6, stream)?;
        let mixed = if config.full_attention(layer) {
            full_attention(
                weights,
                config,
                &prefix,
                &normed,
                &cos,
                &sin,
                mask.as_ref(),
                cache,
                layer,
                stream,
            )?
        } else {
            linear_attention(weights, config, &prefix, &normed, cache, layer, stream)?
        };
        hidden = Array::add(&hidden, &mixed, stream)?;
        let norm = zero_centered_norm(
            weights.tensor(&format!("{prefix}.post_attention_layernorm.weight"))?,
            hidden.dtype(),
            stream,
        )?;
        let normed = hidden.rms_norm(Some(&norm), 1e-6, stream)?;
        let gate = linear(
            weights,
            &format!("{prefix}.mlp.gate_proj.weight"),
            &normed,
            stream,
        )?
        .silu(stream)?;
        let up = linear(
            weights,
            &format!("{prefix}.mlp.up_proj.weight"),
            &normed,
            stream,
        )?;
        let mlp = linear(
            weights,
            &format!("{prefix}.mlp.down_proj.weight"),
            &Array::multiply(&gate, &up, stream)?,
            stream,
        )?;
        hidden = Array::add(&hidden, &mlp, stream)?;
    }
    let norm = zero_centered_norm(
        weights.tensor("model.language_model.norm.weight")?,
        hidden.dtype(),
        stream,
    )?;
    hidden.rms_norm(Some(&norm), 1e-6, stream)
}

fn zero_centered_norm(weight: &Array, dtype: Dtype, stream: &Stream) -> Result<Array> {
    Array::add(&Array::scalar_f32(1.0)?, weight, stream)?.astype(dtype, stream)
}

fn full_attention(
    weights: &MlxWeights,
    config: &Qwen35Config,
    prefix: &str,
    hidden: &Array,
    cos: &Array,
    sin: &Array,
    mask: Option<&Array>,
    cache: &mut Cache,
    layer: u32,
    stream: &Stream,
) -> Result<Array> {
    let (batch, sequence) = (hidden.shape()[0], hidden.shape()[1]);
    let q = linear(
        weights,
        &format!("{prefix}.self_attn.q_proj.weight"),
        hidden,
        stream,
    )?
    .reshape(&[batch, sequence, config.heads, config.head * 2], stream)?;
    let parts = q.split_sections(&[config.head], -1, stream)?;
    let mut q = parts[0].clone();
    let gate = parts[1].reshape(&[batch, sequence, config.heads * config.head], stream)?;
    let mut k = linear(
        weights,
        &format!("{prefix}.self_attn.k_proj.weight"),
        hidden,
        stream,
    )?
    .reshape(&[batch, sequence, config.kv_heads, config.head], stream)?;
    let mut v = linear(
        weights,
        &format!("{prefix}.self_attn.v_proj.weight"),
        hidden,
        stream,
    )?
    .reshape(&[batch, sequence, config.kv_heads, config.head], stream)?;
    let q_norm = zero_centered_norm(
        weights.tensor(&format!("{prefix}.self_attn.q_norm.weight"))?,
        q.dtype(),
        stream,
    )?;
    let k_norm = zero_centered_norm(
        weights.tensor(&format!("{prefix}.self_attn.k_norm.weight"))?,
        k.dtype(),
        stream,
    )?;
    q = q
        .rms_norm(Some(&q_norm), 1e-6, stream)?
        .transpose_axes(&[0, 2, 1, 3], stream)?;
    k = k
        .rms_norm(Some(&k_norm), 1e-6, stream)?
        .transpose_axes(&[0, 2, 1, 3], stream)?;
    v = v.transpose_axes(&[0, 2, 1, 3], stream)?;
    q = apply_partial_rope(config, &q, cos, sin, stream)?;
    k = apply_partial_rope(config, &k, cos, sin, stream)?;
    if let Some(previous) = cache.full.remove(&layer) {
        k = Array::concatenate_axis(&[previous.key, k], 2, stream)?;
        v = Array::concatenate_axis(&[previous.value, v], 2, stream)?;
    }
    cache.full.insert(
        layer,
        FullCache {
            key: k.clone(),
            value: v.clone(),
        },
    );
    k = k.repeat_axis(config.heads / config.kv_heads, 1, stream)?;
    v = v.repeat_axis(config.heads / config.kv_heads, 1, stream)?;
    let output_dtype = q.dtype();
    let attended = Array::scaled_dot_product_attention(
        &q.astype(Dtype::Float32, stream)?,
        &k.astype(Dtype::Float32, stream)?,
        &v.astype(Dtype::Float32, stream)?,
        1.0 / (config.head as f32).sqrt(),
        "",
        mask,
        stream,
    )?
    .astype(output_dtype, stream)?
    .transpose_axes(&[0, 2, 1, 3], stream)?
    .reshape(&[batch, sequence, config.heads * config.head], stream)?;
    let attended = Array::multiply(&attended, &gate.sigmoid(stream)?, stream)?;
    linear(
        weights,
        &format!("{prefix}.self_attn.o_proj.weight"),
        &attended,
        stream,
    )
}

fn apply_partial_rope(
    config: &Qwen35Config,
    input: &Array,
    cos: &Array,
    sin: &Array,
    stream: &Stream,
) -> Result<Array> {
    let parts = input.split_sections(&[config.rotary], -1, stream)?;
    let half = parts[0].split_sections(&[config.rotary / 2], -1, stream)?;
    let rotated =
        Array::concatenate_axis(&[half[1].negative(stream)?, half[0].clone()], -1, stream)?;
    let first = Array::add(
        &Array::multiply(&parts[0], cos, stream)?,
        &Array::multiply(&rotated, sin, stream)?,
        stream,
    )?;
    Array::concatenate_axis(&[first, parts[1].clone()], -1, stream)
}

fn linear_attention(
    weights: &MlxWeights,
    config: &Qwen35Config,
    prefix: &str,
    hidden: &Array,
    cache: &mut Cache,
    layer: u32,
    stream: &Stream,
) -> Result<Array> {
    let (batch, sequence) = (hidden.shape()[0], hidden.shape()[1]);
    let qkv = linear(
        weights,
        &format!("{prefix}.linear_attn.in_proj_qkv.weight"),
        hidden,
        stream,
    )?;
    let z = linear(
        weights,
        &format!("{prefix}.linear_attn.in_proj_z.weight"),
        hidden,
        stream,
    )?
    .reshape(
        &[batch, sequence, config.linear_v_heads, config.linear_head],
        stream,
    )?;
    let b = linear(
        weights,
        &format!("{prefix}.linear_attn.in_proj_b.weight"),
        hidden,
        stream,
    )?;
    let a = linear(
        weights,
        &format!("{prefix}.linear_attn.in_proj_a.weight"),
        hidden,
        stream,
    )?;
    let previous = cache.linear.remove(&layer);
    let (conv_input, kernel) = if let Some(previous) = &previous {
        (
            Array::concatenate_axis(&[previous.conv.clone(), qkv.clone()], 1, stream)?,
            0,
        )
    } else {
        (qkv.clone(), 3)
    };
    let conv_weight = weights
        .tensor(&format!("{prefix}.linear_attn.conv1d.weight"))?
        .transpose_axes(&[0, 2, 1], stream)?;
    let mut convolved =
        Array::conv1d(&conv_input, &conv_weight, 1, kernel, 1, config.conv, stream)?;
    if previous.is_some() {
        convolved = convolved.slice(
            &[0, 0, 0],
            &[batch, sequence, config.conv],
            &[1, 1, 1],
            stream,
        )?;
    } else {
        convolved = convolved.slice(
            &[0, 0, 0],
            &[batch, sequence, config.conv],
            &[1, 1, 1],
            stream,
        )?;
    }
    let convolved = convolved.silu(stream)?;
    let conv_state = qkv.slice(
        &[0, sequence.saturating_sub(3), 0],
        &[batch, sequence, config.conv],
        &[1, 1, 1],
        stream,
    )?;
    let conv_state = if sequence < 3 {
        conv_state.pad(&[1], &[3 - sequence], &[0], 0.0, "constant", stream)?
    } else {
        conv_state
    };
    let parts =
        convolved.split_sections(&[config.linear_key, config.linear_key * 2], -1, stream)?;
    let query = parts[0].reshape(
        &[batch, sequence, config.linear_k_heads, config.linear_head],
        stream,
    )?;
    let key = parts[1].reshape(
        &[batch, sequence, config.linear_k_heads, config.linear_head],
        stream,
    )?;
    let value = parts[2].reshape(
        &[batch, sequence, config.linear_v_heads, config.linear_head],
        stream,
    )?;
    let beta = b.sigmoid(stream)?;
    let a = Array::add(
        &a.astype(Dtype::Float32, stream)?,
        &weights
            .tensor(&format!("{prefix}.linear_attn.dt_bias"))?
            .astype(Dtype::Float32, stream)?,
        stream,
    )?;
    let decay = softplus(&a, stream)?;
    let decay = Array::multiply(
        &decay,
        &weights
            .tensor(&format!("{prefix}.linear_attn.A_log"))?
            .astype(Dtype::Float32, stream)?
            .exp(stream)?
            .negative(stream)?,
        stream,
    )?;
    let (output, state) = recurrent(
        config,
        &query,
        &key,
        &value,
        &decay,
        &beta,
        previous.map(|value| value.state),
        stream,
    )?;
    cache.linear.insert(
        layer,
        LinearCache {
            conv: conv_state,
            state,
        },
    );
    let output = output.reshape(
        &[batch * sequence, config.linear_v_heads, config.linear_head],
        stream,
    )?;
    let gate = z.reshape(
        &[batch * sequence, config.linear_v_heads, config.linear_head],
        stream,
    )?;
    let output_f32 = output.astype(Dtype::Float32, stream)?;
    let norm = weights
        .tensor(&format!("{prefix}.linear_attn.norm.weight"))?
        .astype(Dtype::Float32, stream)?;
    let output = Array::multiply(
        &output_f32
            .rms_norm(Some(&norm), 1e-6, stream)?
            .astype(output.dtype(), stream)?,
        &gate.astype(Dtype::Float32, stream)?.silu(stream)?,
        stream,
    )?;
    let output = output
        .astype(hidden.dtype(), stream)?
        .reshape(&[batch, sequence, config.linear_value], stream)?;
    linear(
        weights,
        &format!("{prefix}.linear_attn.out_proj.weight"),
        &output,
        stream,
    )
}

fn recurrent(
    config: &Qwen35Config,
    query: &Array,
    key: &Array,
    value: &Array,
    decay: &Array,
    beta: &Array,
    initial: Option<Array>,
    stream: &Stream,
) -> Result<(Array, Array)> {
    let (batch, sequence) = (query.shape()[0], query.shape()[1]);
    let query = l2norm(query, stream)?;
    let key = l2norm(key, stream)?;
    let query = Array::multiply(
        &query,
        &Array::scalar_f32(1.0 / (config.linear_head as f32).sqrt())?,
        stream,
    )?;
    let query = repeat_linear_heads(config, &query, stream)?;
    let key = repeat_linear_heads(config, &key, stream)?;
    let mut state = match initial {
        Some(state) => state.astype(Dtype::Float32, stream)?,
        None => Array::from_f32_slice(
            &vec![
                0.0;
                (batch * config.linear_v_heads * config.linear_head * config.linear_head) as usize
            ],
            &[
                batch,
                config.linear_v_heads,
                config.linear_head,
                config.linear_head,
            ],
        )?,
    };
    let mut outputs = Vec::new();
    for index in 0..sequence {
        let q = query
            .slice(
                &[0, index, 0, 0],
                &[batch, index + 1, config.linear_v_heads, config.linear_head],
                &[1, 1, 1, 1],
                stream,
            )?
            .squeeze_axis(1, stream)?;
        let k = key
            .slice(
                &[0, index, 0, 0],
                &[batch, index + 1, config.linear_v_heads, config.linear_head],
                &[1, 1, 1, 1],
                stream,
            )?
            .squeeze_axis(1, stream)?;
        let v = value
            .slice(
                &[0, index, 0, 0],
                &[batch, index + 1, config.linear_v_heads, config.linear_head],
                &[1, 1, 1, 1],
                stream,
            )?
            .squeeze_axis(1, stream)?
            .astype(Dtype::Float32, stream)?;
        let g = decay
            .slice(
                &[0, index, 0],
                &[batch, index + 1, config.linear_v_heads],
                &[1, 1, 1],
                stream,
            )?
            .squeeze_axis(1, stream)?
            .exp(stream)?
            .expand_dims(2, stream)?
            .expand_dims(3, stream)?;
        let beta_t = beta
            .slice(
                &[0, index, 0],
                &[batch, index + 1, config.linear_v_heads],
                &[1, 1, 1],
                stream,
            )?
            .squeeze_axis(1, stream)?
            .astype(Dtype::Float32, stream)?
            .expand_dims(2, stream)?;
        state = Array::multiply(&state, &g, stream)?;
        let memory = Array::multiply(&state, &k.expand_dims(3, stream)?, stream)?.sum_axes(
            &[2],
            false,
            stream,
        )?;
        let delta = Array::multiply(&Array::subtract(&v, &memory, stream)?, &beta_t, stream)?;
        state = Array::add(
            &state,
            &Array::multiply(
                &k.expand_dims(3, stream)?,
                &delta.expand_dims(2, stream)?,
                stream,
            )?,
            stream,
        )?;
        outputs.push(
            Array::multiply(&state, &q.expand_dims(3, stream)?, stream)?.sum_axes(
                &[2],
                false,
                stream,
            )?,
        );
    }
    Ok((Array::stack(&outputs, 1, stream)?, state))
}

fn repeat_linear_heads(config: &Qwen35Config, input: &Array, stream: &Stream) -> Result<Array> {
    input
        .expand_dims(3, stream)?
        .repeat_axis(2, 3, stream)?
        .reshape(
            &[
                input.shape()[0],
                input.shape()[1],
                config.linear_v_heads,
                config.linear_head,
            ],
            stream,
        )
}

fn l2norm(input: &Array, stream: &Stream) -> Result<Array> {
    let input = input.astype(Dtype::Float32, stream)?;
    let square = input.square(stream)?.sum_axes(&[3], true, stream)?;
    let scale = Array::add(&square, &Array::scalar_f32(1e-6)?, stream)?.sqrt(stream)?;
    Array::divide(&input, &scale, stream)
}

fn softplus(input: &Array, stream: &Stream) -> Result<Array> {
    let abs = input.abs(stream)?.negative(stream)?.exp(stream)?;
    let log = Array::add(&Array::scalar_f32(1.0)?, &abs, stream)?.log(stream)?;
    Array::add(
        &Array::maximum(input, &Array::scalar_f32(0.0)?, stream)?,
        &log,
        stream,
    )
}

fn next_token(
    weights: &MlxWeights,
    config: &Qwen35Config,
    hidden: &Array,
    presence: f32,
    seen: &HashSet<i32>,
    stream: &Stream,
) -> Result<Vec<f32>> {
    let sequence = hidden.shape()[1];
    let last = hidden.slice(
        &[0, sequence - 1, 0],
        &[1, sequence, config.hidden],
        &[1, 1, 1],
        stream,
    )?;
    let projected = if weights.has("lm_head.weight") {
        linear(weights, "lm_head.weight", &last, stream)?
    } else if config.tie_word_embeddings {
        let embedding = weights.embedding("model.language_model.embed_tokens.weight", stream)?;
        Array::matmul(&last, &embedding.matrix_transpose(stream)?, stream)?
    } else {
        return Err(Error::new("Qwen3.5", "untied lm_head.weight is missing"));
    };
    let mut logits = projected.to_vec_f32(stream)?;
    if logits.iter().any(|value| !value.is_finite()) {
        return Err(Error::new(
            "Qwen3.5",
            "language model produced non-finite logits",
        ));
    }
    if presence != 0.0 {
        for id in seen {
            if let Some(value) = logits.get_mut(*id as usize) {
                *value -= presence;
            }
        }
    }
    Ok(logits)
}

fn rope(
    config: &Qwen35Config,
    positions: &[[i32; 3]],
    dtype: Dtype,
    stream: &Stream,
) -> Result<(Array, Array)> {
    let half = (config.rotary / 2) as usize;
    let mut angles = vec![0f32; positions.len() * half];
    for (row, position) in positions.iter().enumerate() {
        for pair in 0..half {
            let mut axis = 0usize;
            for dimension in [1usize, 2] {
                let length = (config.mrope[dimension] * 3) as usize;
                if pair >= dimension && pair < length && (pair - dimension) % 3 == 0 {
                    axis = dimension;
                }
            }
            angles[row * half + pair] =
                position[axis] as f32 / config.theta.powf(pair as f32 / half as f32);
        }
    }
    let values = Array::from_f32_slice(&angles, &[positions.len() as i32, half as i32])?;
    let values = Array::concatenate_axis(&[values.clone(), values], -1, stream)?;
    let cos = values
        .cos(stream)?
        .expand_dims(0, stream)?
        .expand_dims(1, stream)?;
    let sin = values
        .sin(stream)?
        .expand_dims(0, stream)?
        .expand_dims(1, stream)?;
    Ok((cos.astype(dtype, stream)?, sin.astype(dtype, stream)?))
}

fn causal_mask(sequence: i32) -> Result<Array> {
    let mut mask = vec![f32::NEG_INFINITY; (sequence * sequence) as usize];
    for query in 0..sequence {
        for key in 0..=query {
            mask[(query * sequence + key) as usize] = 0.0;
        }
    }
    Array::from_f32_slice(&mask, &[1, 1, sequence, sequence])
}

fn linear(weights: &MlxWeights, name: &str, input: &Array, stream: &Stream) -> Result<Array> {
    weights.linear(name)?.apply(input, None, stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recurrent_delta_rule_preserves_shapes_and_finite_state() {
        let stream = Stream::cpu().unwrap();
        let config = crate::common::qwen35::smoke();
        let make = |shape: &[i32], value| {
            Array::from_f32_slice(&vec![value; shape.iter().product::<i32>() as usize], shape)
                .unwrap()
        };
        let query = make(&[1, 1, config.linear_k_heads, config.linear_head], 0.01);
        let key = make(&[1, 1, config.linear_k_heads, config.linear_head], 0.02);
        let value = make(&[1, 1, config.linear_v_heads, config.linear_head], 0.5);
        let decay = make(&[1, 1, config.linear_v_heads], -0.1);
        let beta = make(&[1, 1, config.linear_v_heads], 0.25);
        let (output, state) =
            recurrent(&config, &query, &key, &value, &decay, &beta, None, &stream).unwrap();
        assert_eq!(
            output.shape(),
            vec![1, 1, config.linear_v_heads, config.linear_head]
        );
        assert_eq!(
            state.shape(),
            vec![
                1,
                config.linear_v_heads,
                config.linear_head,
                config.linear_head
            ]
        );
        assert!(output
            .to_vec_f32(&stream)
            .unwrap()
            .iter()
            .all(|value| value.is_finite()));
        assert!(state
            .to_vec_f32(&stream)
            .unwrap()
            .iter()
            .any(|value| value.abs() > 0.0));
    }
}
