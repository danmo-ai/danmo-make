use danmo_mlx::{Array, Dtype, Error, Result, Stream};

use crate::weights::MlxWeights;

pub const IMAGE_CHANNELS: i32 = 128;
pub const TEXT_CHANNELS: i32 = 20480;
pub const EARLY_DEPTH: u32 = 5;
pub const SINGLE_DEPTH: u32 = 28;
const THETA: f32 = 10000.0;

#[derive(Debug, Clone, Copy)]
pub struct Flux3Spec {
    pub hidden: i32,
    pub heads: i32,
    pub head: i32,
    pub mlp_hidden: i32,
    pub flow_map: bool,
}

impl Flux3Spec {
    pub fn from_weights(weights: &MlxWeights) -> Result<Self> {
        let (hidden, channels) = out_in(weights, "emb_in.image.weight")?;
        if channels != IMAGE_CHANNELS {
            return Err(Error::new(
                "FLUX 3 DiT",
                format!("image input has {channels} channels"),
            ));
        }
        let (text_out, text_in) = out_in(weights, "txt_in.weight")?;
        if text_out != hidden || text_in != TEXT_CHANNELS {
            return Err(Error::new(
                "FLUX 3 DiT",
                "text projection does not match the published 20480-wide conditioner",
            ));
        }
        let (q_out, q_in) = out_in(weights, "single_blocks.0.q_proj.weight")?;
        if q_in != hidden || q_out != hidden {
            return Err(Error::new(
                "FLUX 3 DiT",
                "single-block Q projection has an invalid shape",
            ));
        }
        let head = weights
            .tensor("single_blocks.0.norm.query_norm.scale")?
            .shape()[0];
        if head != 128 || hidden % head != 0 {
            return Err(Error::new(
                "FLUX 3 DiT",
                "published head dimension must be 128",
            ));
        }
        let (mlp_out, mlp_in) = out_in(weights, "single_blocks.0.mlp_in.weight")?;
        if mlp_in != hidden || mlp_out != hidden * 6 {
            return Err(Error::new(
                "FLUX 3 DiT",
                "published MLP ratio must be 3 with a doubled SwiGLU projection",
            ));
        }
        for name in [
            "emb_in.image_cond.weight",
            "time_in.in_layer.weight",
            "time_in.out_layer.weight",
            "early_stream_modulations.image.lin.weight",
            "early_stream_modulations.image_cond.lin.weight",
            "early_stream_modulations.txt.lin.weight",
            "single_stream_modulations.image.lin.weight",
            "single_stream_modulations.image_cond.lin.weight",
            "single_stream_modulations.txt.lin.weight",
            "final_layer.image.linear.weight",
            "final_layer.image.adaLN_modulation.1.weight",
        ] {
            let _ = weights.linear(name)?;
        }
        let flow_map = weights.has("ref_time_in.in_layer.weight")
            || weights.has("ref_time_in.in_layer.scales");
        Ok(Self {
            hidden,
            heads: hidden / head,
            head,
            mlp_hidden: mlp_out / 2,
            flow_map,
        })
    }
}

fn out_in(weights: &MlxWeights, name: &str) -> Result<(i32, i32)> {
    let Some((out, input)) = weights.linear(name)?.out_in()? else {
        return Err(Error::new(
            "FLUX 3 DiT",
            format!("{name} is not a linear weight"),
        ));
    };
    Ok((out as i32, input as i32))
}

#[derive(Clone)]
pub struct Mode {
    pub data: Array,
    pub ids: Vec<[f32; 4]>,
    pub timesteps: Vec<f32>,
    pub bounds: Vec<(usize, usize)>,
}

pub struct Packed {
    pub image: Mode,
    pub image_cond: Mode,
    pub text: Mode,
}

pub fn forward(
    weights: &MlxWeights,
    spec: Flux3Spec,
    packed: &Packed,
    timesteps_ref: Option<&[f32]>,
    stream: &Stream,
) -> Result<Array> {
    if timesteps_ref.is_some() != spec.flow_map {
        return Err(Error::new(
            "FLUX 3 DiT",
            "flow-map and CFG checkpoints require different timestep arguments",
        ));
    }
    let samples = packed.image.bounds.len();
    if samples == 0
        || packed.text.bounds.len() != samples
        || packed.image_cond.bounds.len() != samples
    {
        return Err(Error::new(
            "FLUX 3 DiT",
            "packed sample bounds do not match",
        ));
    }
    let mut data = vec![
        packed.image.data.clone(),
        packed.image_cond.data.clone(),
        packed.text.data.clone(),
    ];
    let ids = vec![&packed.image.ids, &packed.image_cond.ids, &packed.text.ids];
    let steps = vec![
        &packed.image.timesteps,
        &packed.image_cond.timesteps,
        &packed.text.timesteps,
    ];
    let mut vecs = Vec::new();
    for mode in 0..3 {
        if steps[mode].len() != data[mode].shape()[0] as usize
            || ids[mode].len() != steps[mode].len()
        {
            return Err(Error::new(
                "FLUX 3 DiT",
                format!("mode {mode} token metadata length mismatch"),
            ));
        }
        vecs.push(time_embedding(weights, &steps[mode], spec.hidden, stream)?);
    }
    if let Some(targets) = timesteps_ref {
        if targets.len() != samples {
            return Err(Error::new(
                "FLUX 3 DiT",
                "flow-map target timestep count mismatch",
            ));
        }
        let reference =
            time_embedding_with_prefix(weights, targets, spec.hidden, "ref_time_in", stream)?;
        let bounds = [
            &packed.image.bounds,
            &packed.image_cond.bounds,
            &packed.text.bounds,
        ];
        for mode in 0..3 {
            let mut parts = Vec::new();
            for sample in 0..samples {
                let (start, end) = bounds[mode][sample];
                if end > start {
                    let row = reference.slice(
                        &[sample as i32, 0],
                        &[sample as i32 + 1, spec.hidden],
                        &[1, 1],
                        stream,
                    )?;
                    parts.push(row.broadcast_to(&[(end - start) as i32, spec.hidden], stream)?);
                }
            }
            if !parts.is_empty() {
                vecs[mode] = Array::add(
                    &vecs[mode],
                    &Array::concatenate_axis(&parts, 0, stream)?,
                    stream,
                )?;
            }
        }
    }
    let early_names = ["image", "image_cond", "txt"];
    let early: Vec<Array> = (0..3)
        .map(|mode| {
            modulation(
                weights,
                "early_stream_modulations",
                early_names[mode],
                &vecs[mode],
                stream,
            )
        })
        .collect::<Result<_>>()?;
    let single: Vec<Array> = (0..3)
        .map(|mode| {
            modulation(
                weights,
                "single_stream_modulations",
                early_names[mode],
                &vecs[mode],
                stream,
            )
        })
        .collect::<Result<_>>()?;
    data[0] = linear(weights, "emb_in.image.weight", &data[0], stream)?;
    data[1] = linear(weights, "emb_in.image_cond.weight", &data[1], stream)?;
    data[2] = linear(weights, "txt_in.weight", &data[2], stream)?;
    let modes = [&packed.image, &packed.image_cond, &packed.text];
    let mut freqs = Vec::new();
    for mode in 0..3 {
        freqs.push(rope(ids[mode], spec.head, stream)?);
    }
    for depth in 0..EARLY_DEPTH {
        for mode in 0..3 {
            if data[mode].shape()[0] == 0 {
                continue;
            }
            let block = if mode == 2 {
                format!("txt_mode_blocks.{depth}")
            } else {
                format!("content_mode_blocks.{}.{depth}", early_names[mode])
            };
            data[mode] = block_forward(
                weights,
                spec,
                &block,
                &data[mode],
                &freqs[mode],
                &modes[mode].bounds,
                &early[mode],
                stream,
            )?;
        }
    }
    let mut chunks = Vec::new();
    let mut joint_ids = Vec::new();
    let mut mod_chunks = Vec::new();
    let mut bounds = Vec::new();
    let mut image_ranges = Vec::new();
    let mut offset = 0usize;
    for sample in 0..samples {
        let start = offset;
        for mode in 0..3 {
            let (a, b) = modes[mode].bounds[sample];
            if a > b || b > data[mode].shape()[0] as usize {
                return Err(Error::new("FLUX 3 DiT", "mode sample range is invalid"));
            }
            if a == b {
                continue;
            }
            chunks.push(data[mode].slice(
                &[a as i32, 0],
                &[b as i32, spec.hidden],
                &[1, 1],
                stream,
            )?);
            joint_ids.extend_from_slice(&ids[mode][a..b]);
            mod_chunks.push(single[mode].slice(
                &[a as i32, 0],
                &[b as i32, spec.hidden * 3],
                &[1, 1],
                stream,
            )?);
            if mode == 0 {
                image_ranges.push((a, b, offset));
            }
            offset += b - a;
        }
        bounds.push((start, offset));
    }
    let mut hidden = Array::concatenate_axis(&chunks, 0, stream)?;
    let joint_freqs = rope(&joint_ids, spec.head, stream)?;
    let modulation_data = Array::concatenate_axis(&mod_chunks, 0, stream)?;
    for depth in 0..SINGLE_DEPTH {
        hidden = block_forward(
            weights,
            spec,
            &format!("single_blocks.{depth}"),
            &hidden,
            &joint_freqs,
            &bounds,
            &modulation_data,
            stream,
        )?;
    }
    let mut image_parts = Vec::new();
    for (_, _, start) in image_ranges {
        let length = modes[0].bounds[image_parts.len()].1 - modes[0].bounds[image_parts.len()].0;
        image_parts.push(hidden.slice(
            &[start as i32, 0],
            &[(start + length) as i32, spec.hidden],
            &[1, 1],
            stream,
        )?);
    }
    let image = Array::concatenate_axis(&image_parts, 0, stream)?;
    let conditioned = vecs[0].silu(stream)?;
    let out_mod = linear(
        weights,
        "final_layer.image.adaLN_modulation.1.weight",
        &conditioned,
        stream,
    )?;
    let parts = out_mod.split_sections(&[spec.hidden], -1, stream)?;
    let normed = hidden_norm(&image, stream)?;
    let modulated = Array::add(
        &Array::multiply(
            &normed,
            &Array::add(&parts[1], &Array::ones_like(&parts[1], stream)?, stream)?,
            stream,
        )?,
        &parts[0],
        stream,
    )?;
    linear(
        weights,
        "final_layer.image.linear.weight",
        &modulated,
        stream,
    )
}

fn time_embedding(
    weights: &MlxWeights,
    timesteps: &[f32],
    hidden: i32,
    stream: &Stream,
) -> Result<Array> {
    time_embedding_with_prefix(weights, timesteps, hidden, "time_in", stream)
}

fn time_embedding_with_prefix(
    weights: &MlxWeights,
    timesteps: &[f32],
    _hidden: i32,
    prefix: &str,
    stream: &Stream,
) -> Result<Array> {
    let mut values = Vec::with_capacity(timesteps.len() * 256);
    for timestep in timesteps {
        for index in 0..128 {
            let frequency = (-(10000f32.ln()) * index as f32 / 128.0).exp();
            let angle = timestep * 1000.0 * frequency;
            values.push(angle.cos());
        }
        for index in 0..128 {
            let frequency = (-(10000f32.ln()) * index as f32 / 128.0).exp();
            values.push((timestep * 1000.0 * frequency).sin());
        }
    }
    let input = Array::from_f32_slice(&values, &[timesteps.len() as i32, 256])?;
    let hidden_value = linear(
        weights,
        &format!("{prefix}.in_layer.weight"),
        &input,
        stream,
    )?
    .silu(stream)?;
    linear(
        weights,
        &format!("{prefix}.out_layer.weight"),
        &hidden_value,
        stream,
    )
}

fn modulation(
    weights: &MlxWeights,
    prefix: &str,
    mode: &str,
    vec: &Array,
    stream: &Stream,
) -> Result<Array> {
    linear(
        weights,
        &format!("{prefix}.{mode}.lin.weight"),
        &vec.silu(stream)?,
        stream,
    )
}

fn block_forward(
    weights: &MlxWeights,
    spec: Flux3Spec,
    prefix: &str,
    input: &Array,
    freqs: &(Array, Array),
    bounds: &[(usize, usize)],
    modulation: &Array,
    stream: &Stream,
) -> Result<Array> {
    let mods = modulation.split_sections(&[spec.hidden, spec.hidden * 2], -1, stream)?;
    let normed = hidden_norm(input, stream)?;
    let modulated = Array::add(
        &Array::multiply(
            &normed,
            &Array::add(&mods[1], &Array::ones_like(&mods[1], stream)?, stream)?,
            stream,
        )?,
        &mods[0],
        stream,
    )?;
    let mut q = linear(
        weights,
        &format!("{prefix}.q_proj.weight"),
        &modulated,
        stream,
    )?
    .reshape(&[1, input.shape()[0], spec.heads, spec.head], stream)?
    .transpose_axes(&[0, 2, 1, 3], stream)?;
    let mut k = linear(
        weights,
        &format!("{prefix}.k_proj.weight"),
        &modulated,
        stream,
    )?
    .reshape(&[1, input.shape()[0], spec.heads, spec.head], stream)?
    .transpose_axes(&[0, 2, 1, 3], stream)?;
    let v = linear(
        weights,
        &format!("{prefix}.v_proj.weight"),
        &modulated,
        stream,
    )?
    .reshape(&[1, input.shape()[0], spec.heads, spec.head], stream)?
    .transpose_axes(&[0, 2, 1, 3], stream)?;
    q = rms_rope(
        &q,
        weights.tensor(&format!("{prefix}.norm.query_norm.scale"))?,
        freqs,
        stream,
    )?;
    k = rms_rope(
        &k,
        weights.tensor(&format!("{prefix}.norm.key_norm.scale"))?,
        freqs,
        stream,
    )?;
    let attended = packed_attention(&q, &k, &v, bounds, stream)?;
    let attention = linear(
        weights,
        &format!("{prefix}.attn_out.weight"),
        &attended,
        stream,
    )?;
    let mlp = linear(
        weights,
        &format!("{prefix}.mlp_in.weight"),
        &modulated,
        stream,
    )?;
    let mlp_parts = mlp.split_sections(&[spec.mlp_hidden], -1, stream)?;
    let feed = linear(
        weights,
        &format!("{prefix}.mlp_out.weight"),
        &Array::multiply(&mlp_parts[0].silu(stream)?, &mlp_parts[1], stream)?,
        stream,
    )?;
    Array::add(
        input,
        &Array::multiply(&mods[2], &Array::add(&attention, &feed, stream)?, stream)?,
        stream,
    )
}

fn hidden_norm(input: &Array, stream: &Stream) -> Result<Array> {
    input.layer_norm(1e-6, stream)
}

fn rms_rope(
    input: &Array,
    scale: &Array,
    freqs: &(Array, Array),
    stream: &Stream,
) -> Result<Array> {
    let normalized = input.astype(Dtype::Float32, stream)?.rms_norm(
        Some(&scale.astype(Dtype::Float32, stream)?),
        1e-6,
        stream,
    )?;
    let shape = normalized.shape();
    let paired = normalized.reshape(&[shape[0], shape[1], shape[2], shape[3] / 2, 2], stream)?;
    let parts = paired.split_sections(&[1], -1, stream)?;
    let first = parts[0].squeeze_axis(-1, stream)?;
    let second = parts[1].squeeze_axis(-1, stream)?;
    let out_first = Array::subtract(
        &Array::multiply(&first, &freqs.0, stream)?,
        &Array::multiply(&second, &freqs.1, stream)?,
        stream,
    )?;
    let out_second = Array::add(
        &Array::multiply(&first, &freqs.1, stream)?,
        &Array::multiply(&second, &freqs.0, stream)?,
        stream,
    )?;
    Array::stack(&[out_first, out_second], -1, stream)?
        .reshape(&shape, stream)?
        .astype(input.dtype(), stream)
}

fn packed_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    bounds: &[(usize, usize)],
    stream: &Stream,
) -> Result<Array> {
    let mut parts = Vec::new();
    for (start, end) in bounds {
        if start == end {
            continue;
        }
        let query = q.slice(
            &[0, 0, *start as i32, 0],
            &[1, q.shape()[1], *end as i32, q.shape()[3]],
            &[1, 1, 1, 1],
            stream,
        )?;
        let key = k.slice(
            &[0, 0, *start as i32, 0],
            &[1, k.shape()[1], *end as i32, k.shape()[3]],
            &[1, 1, 1, 1],
            stream,
        )?;
        let value = v.slice(
            &[0, 0, *start as i32, 0],
            &[1, v.shape()[1], *end as i32, v.shape()[3]],
            &[1, 1, 1, 1],
            stream,
        )?;
        let output = Array::scaled_dot_product_attention(
            &query,
            &key,
            &value,
            1.0 / (q.shape()[3] as f32).sqrt(),
            "",
            None,
            stream,
        )?;
        parts.push(
            output
                .transpose_axes(&[0, 2, 1, 3], stream)?
                .reshape(&[(end - start) as i32, q.shape()[1] * q.shape()[3]], stream)?,
        );
    }
    Array::concatenate_axis(&parts, 0, stream)
}

fn rope(ids: &[[f32; 4]], head: i32, stream: &Stream) -> Result<(Array, Array)> {
    let half = head as usize / 2;
    let axes = [32, 32, 32, 32];
    let mut angles = vec![0f32; ids.len() * half];
    for (row, id) in ids.iter().enumerate() {
        for axis in 0..4 {
            for pair in 0..16 {
                let index = axis * 16 + pair;
                angles[row * half + index] = (id[axis] as f64
                    / (THETA as f64).powf(pair as f64 * 2.0 / axes[axis] as f64))
                    as f32;
            }
        }
    }
    let values = Array::from_f32_slice(&angles, &[ids.len() as i32, half as i32])?;
    let cos = values
        .cos(stream)?
        .expand_dims(0, stream)?
        .expand_dims(1, stream)?;
    let sin = values
        .sin(stream)?
        .expand_dims(0, stream)?
        .expand_dims(1, stream)?;
    Ok((cos, sin))
}

fn linear<'a>(
    weights: &'a MlxWeights,
    name: &str,
    input: &Array,
    stream: &Stream,
) -> Result<Array> {
    weights.linear(name)?.apply(input, None, stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_positions_use_four_equal_axes_and_pair_rope() {
        let ids = [[0.0, 2.0, 3.0, -1.0]];
        let (cos, sin) = rope(&ids, 128, &Stream::cpu().unwrap()).unwrap();
        assert_eq!(cos.shape(), vec![1, 1, 1, 64]);
        let cos = cos.to_vec_f32(&Stream::cpu().unwrap()).unwrap();
        let sin = sin.to_vec_f32(&Stream::cpu().unwrap()).unwrap();
        assert_eq!(cos[0], 1.0);
        assert_eq!(sin[0], 0.0);
        assert!(cos[16] != cos[0]);
    }
}
