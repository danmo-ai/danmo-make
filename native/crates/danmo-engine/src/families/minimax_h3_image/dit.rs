use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use danmo_mlx::{AffineQuantization, Array, Dtype, Error, LinearWeight, Result, Stream};

use super::bundle::LAYERS;
use super::layout::Run;
use crate::weights::{load_mlx_file, MlxWeights, WeightDtype};

const HIDDEN: i32 = 5376;
const HEADS: i32 = 56;
const HEAD_DIM: i32 = 128;
const ROPE_FREQ: usize = 16;
const ROPE_THETA: f32 = 10_000.0;
const EPS: f32 = 1e-5;
const LINEARS: [&str; 6] = [
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
];

pub fn rope_tables(
    positions: &[[f32; 3]],
    dtype: Dtype,
    stream: &Stream,
) -> Result<(Array, Array)> {
    let mut cos = Vec::with_capacity(positions.len() * ROPE_FREQ * 6);
    let mut sin = Vec::with_capacity(cos.capacity());
    for position in positions {
        for axis in 0..3 {
            for pair in 0..ROPE_FREQ {
                let exponent = (2 * pair) as f32 / (2 * ROPE_FREQ) as f32;
                let frequency = position[axis] * ROPE_THETA.powf(-exponent);
                let angle = frequency as f64;
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        let start = cos.len() - ROPE_FREQ * 3;
        let (c, s) = (cos[start..].to_vec(), sin[start..].to_vec());
        cos.extend_from_slice(&c);
        sin.extend_from_slice(&s);
    }
    let shape = [positions.len() as i32, (ROPE_FREQ * 6) as i32];
    Ok((
        Array::from_f32_slice(&cos, &shape)?.astype(dtype, stream)?,
        Array::from_f32_slice(&sin, &shape)?.astype(dtype, stream)?,
    ))
}

pub struct Dit {
    root: PathBuf,
    quantization: Option<AffineQuantization>,
    core: MlxWeights,
    refiner: MlxWeights,
    tables: Vec<MlxWeights>,
    timesteps: Vec<f32>,
    norm_out_table: Array,
}

impl Dit {
    pub fn load(root: &Path, quantization: Option<AffineQuantization>) -> Result<Self> {
        let core = load_mlx_file(&root.join("core.safetensors"), WeightDtype::Native, None)?;
        let refiner = load_mlx_file(&root.join("refiner.safetensors"), WeightDtype::Native, None)?;
        for name in [
            "proj_in.weight",
            "context_embedder.weight",
            "norm_out.norm.weight",
        ] {
            if !core.has(name) {
                return Err(Error::new(
                    "MiniMax H3 Image DiT",
                    format!("missing {name}"),
                ));
            }
        }
        for step in 0..6 {
            if !core.has(&format!("pdd_proj_out.{step}.weight")) {
                return Err(Error::new(
                    "MiniMax H3 Image DiT",
                    format!("missing PDD head {step}"),
                ));
            }
        }
        let mut tables = Vec::with_capacity(LAYERS);
        for layer in 0..LAYERS {
            tables.push(load_mlx_file(
                &root.join(format!("modulation/{layer:02}.safetensors")),
                WeightDtype::Native,
                None,
            )?);
        }
        let norm_out = load_mlx_file(
            &root.join("modulation/norm_out.safetensors"),
            WeightDtype::Native,
            None,
        )?;
        let timesteps = norm_out.tensor("timesteps")?.to_vec_f32(&Stream::cpu()?)?;
        if timesteps.is_empty() {
            return Err(Error::new(
                "MiniMax H3 Image DiT",
                "precomputed modulation has no timesteps",
            ));
        }
        let norm_out_table = norm_out.tensor("table")?.clone();
        Ok(Self {
            root: root.to_path_buf(),
            quantization,
            core,
            refiner,
            tables,
            timesteps,
            norm_out_table,
        })
    }

    pub fn t_index(&self, timestep: f32) -> Result<usize> {
        self.timesteps
            .iter()
            .position(|candidate| *candidate == timestep)
            .ok_or_else(|| {
                Error::new(
                    "MiniMax H3 Image DiT",
                    format!("timestep {timestep} has no precomputed modulation"),
                )
            })
    }

    pub fn embed_text(&self, prompt: &Array, stream: &Stream) -> Result<Array> {
        // The conditioner encodes a `[1, sequence, hidden]` batch; the DiT
        // block stack and the row runs work on `[rows, hidden]`.
        let prompt = match prompt.shape().as_slice() {
            [1, _, _] => prompt.squeeze_axis(0, stream)?,
            [_, _] => prompt.clone(),
            other => {
                return Err(Error::new(
                    "MiniMax H3 Image DiT",
                    format!("text embedding shape {other:?} is not [sequence, hidden]"),
                ))
            }
        };
        let mut hidden = self.linear(&self.core, "", "context_embedder", &prompt, stream)?;
        for layer in 0..2 {
            let prefix = format!("token_refiner.refiner_blocks.{layer}");
            hidden = refiner_block(&self.refiner, &prefix, &hidden, stream)?;
            hidden.eval()?;
        }
        let weight = self
            .refiner
            .tensor("token_refiner.final_norm.weight")?
            .clone();
        hidden.rms_norm(Some(&weight), EPS, stream)
    }

    pub fn forward(
        &self,
        image_rows: &Array,
        text: &Array,
        runs: &[Run],
        rope: &(Array, Array),
        step: usize,
        target_start: usize,
        target_end: usize,
        cancel: &dyn Fn() -> bool,
        stream: &Stream,
    ) -> Result<Array> {
        let total_rows = image_rows.shape()[0] as usize + text.shape()[0] as usize;
        if step >= 6 || target_start >= target_end || target_end > total_rows {
            return Err(Error::new(
                "MiniMax H3 Image DiT",
                "invalid PDD step or target row range",
            ));
        }
        let projected = self.linear(&self.core, "", "proj_in", &image_rows, stream)?;
        let mut hidden = Array::concatenate_axis(&[text.clone(), projected], 0, stream)?;
        let combos: BTreeSet<(usize, usize)> =
            runs.iter().map(|run| (run.timestep, run.tag)).collect();
        let combos: Vec<(usize, usize)> = combos.into_iter().collect();
        let block_runs: Vec<(usize, usize, usize)> = runs
            .iter()
            .map(|run| {
                let combo = combos
                    .iter()
                    .position(|candidate| *candidate == (run.timestep, run.tag))
                    .expect("run combo was inserted");
                (run.start, run.end, combo)
            })
            .collect();
        let mut current = self.load_block(0)?;
        for layer in 0..LAYERS {
            if cancel() {
                return Err(Error::new("MiniMax H3 Image DiT", "cancelled"));
            }
            let tables: Vec<Array> = combos
                .iter()
                .map(|(timestep, tag)| {
                    self.tables[layer]
                        .tensor("table")?
                        .slice(
                            &[*timestep as i32, *tag as i32, 0, 0],
                            &[*timestep as i32 + 1, *tag as i32 + 1, 6, HIDDEN],
                            &[1, 1, 1, 1],
                            stream,
                        )?
                        .reshape(&[6, HIDDEN], stream)
                })
                .collect::<Result<_>>()?;
            hidden = transformer_block(
                &current,
                layer,
                &hidden,
                &block_runs,
                &tables,
                &rope.0,
                &rope.1,
                stream,
            )?;
            if layer + 1 == LAYERS {
                hidden.eval()?;
                drop(current);
                break;
            }
            let next = self.load_block(layer + 1)?;
            next.async_eval()?;
            hidden.eval()?;
            drop(current);
            current = next;
        }
        let weight = self.core.tensor("norm_out.norm.weight")?.clone();
        let target = hidden.slice(
            &[target_start as i32, 0],
            &[target_end as i32, HIDDEN],
            &[1, 1],
            stream,
        )?;
        let mut target = target.rms_norm(Some(&weight), EPS, stream)?;
        let target_timestep = runs
            .iter()
            .find(|run| run.end == target_end)
            .map(|run| run.timestep)
            .ok_or_else(|| Error::new("MiniMax H3 Image DiT", "target run is missing"))?;
        // `norm_out.table` is `[timesteps, 2, hidden]`; slice the timestep axis
        // first, then index the `[shift, scale]` rows of the `[2, hidden]` table.
        let table = self
            .norm_out_table
            .slice(
                &[target_timestep as i32, 0, 0],
                &[target_timestep as i32 + 1, 2, HIDDEN],
                &[1, 1, 1],
                stream,
            )?
            .squeeze_axis(0, stream)?;
        let shift = table.slice(&[0, 0], &[1, HIDDEN], &[1, 1], stream)?;
        let scale = table.slice(&[1, 0], &[2, HIDDEN], &[1, 1], stream)?;
        target = Array::add(
            &Array::multiply(
                &target,
                &Array::add(&Array::scalar_f32(1.0)?, &scale, stream)?,
                stream,
            )?,
            &shift,
            stream,
        )?
        .astype(Dtype::Float32, stream)?;
        self.linear(
            &self.core,
            "",
            &format!("pdd_proj_out.{step}"),
            &target,
            stream,
        )
    }

    fn load_block(&self, layer: usize) -> Result<MlxWeights> {
        let weights = load_mlx_file(
            &self.root.join(format!("blocks/{layer:02}.safetensors")),
            WeightDtype::Native,
            self.quantization,
        )?;
        for name in LINEARS {
            let full = format!("transformer_blocks.{layer}.{name}.weight");
            if weights.linear(&full).is_err() {
                return Err(Error::new(
                    "MiniMax H3 Image DiT",
                    format!("block {layer} is missing {full}"),
                ));
            }
        }
        Ok(weights)
    }

    fn linear(
        &self,
        weights: &MlxWeights,
        prefix: &str,
        name: &str,
        input: &Array,
        stream: &Stream,
    ) -> Result<Array> {
        linear_with_bias(weights, prefix, name, input, stream)
    }
}

fn qualified(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

fn linear<'a>(weights: &'a MlxWeights, prefix: &str, name: &str) -> Result<&'a LinearWeight> {
    weights.linear(&qualified(prefix, name))
}

fn linear_with_bias(
    weights: &MlxWeights,
    prefix: &str,
    name: &str,
    input: &Array,
    stream: &Stream,
) -> Result<Array> {
    let bias_name = format!("{name}.bias");
    let bias_name = qualified(prefix, &bias_name);
    let bias = if weights.has(&bias_name) {
        Some(weights.tensor(&bias_name)?)
    } else {
        None
    };
    linear(weights, prefix, &format!("{name}.weight"))?.apply(input, bias, stream)
}

fn attention(
    weights: &MlxWeights,
    prefix: &str,
    hidden: &Array,
    cos: Option<&Array>,
    sin: Option<&Array>,
    stream: &Stream,
) -> Result<Array> {
    let rows = hidden.shape()[0];
    let q = linear_with_bias(weights, prefix, "attn.to_q", hidden, stream)?
        .reshape(&[rows, HEADS, HEAD_DIM], stream)?;
    let k = linear_with_bias(weights, prefix, "attn.to_k", hidden, stream)?
        .reshape(&[rows, HEADS, HEAD_DIM], stream)?;
    let v = linear_with_bias(weights, prefix, "attn.to_v", hidden, stream)?
        .reshape(&[rows, HEADS, HEAD_DIM], stream)?;
    let q_norm = weights
        .tensor(&qualified(prefix, "attn.norm_q.weight"))?
        .clone();
    let k_norm = weights
        .tensor(&qualified(prefix, "attn.norm_k.weight"))?
        .clone();
    let mut q = q.rms_norm(Some(&q_norm), EPS, stream)?;
    let mut k = k.rms_norm(Some(&k_norm), EPS, stream)?;
    if let (Some(cos), Some(sin)) = (cos, sin) {
        q = apply_rope(&q, cos, sin, stream)?;
        k = apply_rope(&k, cos, sin, stream)?;
    }
    let q = q
        .transpose_axes(&[1, 0, 2], stream)?
        .expand_dims(0, stream)?;
    let k = k
        .transpose_axes(&[1, 0, 2], stream)?
        .expand_dims(0, stream)?;
    let v = v
        .transpose_axes(&[1, 0, 2], stream)?
        .expand_dims(0, stream)?;
    let output = Array::scaled_dot_product_attention(
        &q,
        &k,
        &v,
        1.0 / (HEAD_DIM as f32).sqrt(),
        "",
        None,
        stream,
    )?
    .squeeze_axis(0, stream)?
    .transpose_axes(&[1, 0, 2], stream)?
    .reshape(&[rows, HEADS * HEAD_DIM], stream)?;
    linear_with_bias(weights, prefix, "attn.to_out.0", &output, stream)
}

fn apply_rope(input: &Array, cos: &Array, sin: &Array, stream: &Stream) -> Result<Array> {
    let rotated_dims = cos.shape()[1];
    let parts = input.split_sections(&[rotated_dims], -1, stream)?;
    let halves = parts[0].split_sections(&[rotated_dims / 2], -1, stream)?;
    let rotated = Array::concatenate_axis(
        &[halves[1].negative(stream)?, halves[0].clone()],
        -1,
        stream,
    )?;
    let cos = cos.expand_dims(1, stream)?;
    let sin = sin.expand_dims(1, stream)?;
    let rotated = Array::add(
        &Array::multiply(&parts[0], &cos, stream)?,
        &Array::multiply(&rotated, &sin, stream)?,
        stream,
    )?;
    Array::concatenate_axis(&[rotated, parts[1].clone()], -1, stream)
}

fn feed_forward(
    weights: &MlxWeights,
    prefix: &str,
    hidden: &Array,
    stream: &Stream,
) -> Result<Array> {
    let projected = linear_with_bias(weights, prefix, "ff.net.0.proj", hidden, stream)?;
    let parts = projected.split_sections(&[projected.shape()[1] / 2], -1, stream)?;
    let gated = Array::multiply(&parts[0], &parts[1].silu(stream)?, stream)?;
    linear_with_bias(weights, prefix, "ff.net.2", &gated, stream)
}

fn modulate(
    hidden: &Array,
    runs: &[(usize, usize, usize)],
    tables: &[Array],
    shift: i32,
    scale: i32,
    stream: &Stream,
) -> Result<Array> {
    let mut outputs = Vec::new();
    for (start, end, combo) in runs {
        let table = &tables[*combo];
        let shift_values = table.slice(&[shift, 0], &[shift + 1, HIDDEN], &[1, 1], stream)?;
        let scale_values = table.slice(&[scale, 0], &[scale + 1, HIDDEN], &[1, 1], stream)?;
        let part = hidden.slice(&[*start as i32, 0], &[*end as i32, HIDDEN], &[1, 1], stream)?;
        let scaled = Array::multiply(
            &part,
            &Array::add(&Array::scalar_f32(1.0)?, &scale_values, stream)?,
            stream,
        )?;
        outputs.push(Array::add(&scaled, &shift_values, stream)?);
    }
    Array::concatenate_axis(&outputs, 0, stream)
}

fn gate(
    hidden: &Array,
    runs: &[(usize, usize, usize)],
    tables: &[Array],
    index: i32,
    stream: &Stream,
) -> Result<Array> {
    let mut outputs = Vec::new();
    for (start, end, combo) in runs {
        let gate = tables[*combo].slice(&[index, 0], &[index + 1, HIDDEN], &[1, 1], stream)?;
        let part = hidden.slice(&[*start as i32, 0], &[*end as i32, HIDDEN], &[1, 1], stream)?;
        outputs.push(Array::multiply(&gate, &part, stream)?);
    }
    Array::concatenate_axis(&outputs, 0, stream)
}

fn transformer_block(
    weights: &MlxWeights,
    layer: usize,
    hidden: &Array,
    runs: &[(usize, usize, usize)],
    tables: &[Array],
    cos: &Array,
    sin: &Array,
    stream: &Stream,
) -> Result<Array> {
    let prefix = format!("transformer_blocks.{layer}");
    let norm = weights.tensor(&format!("{prefix}.norm1.weight"))?.clone();
    let normalized = hidden.rms_norm(Some(&norm), EPS, stream)?;
    let normalized = modulate(&normalized, runs, tables, 0, 1, stream)?;
    let attended = attention(weights, &prefix, &normalized, Some(cos), Some(sin), stream)?;
    let hidden = Array::add(hidden, &gate(&attended, runs, tables, 2, stream)?, stream)?;
    let norm = weights.tensor(&format!("{prefix}.norm2.weight"))?.clone();
    let normalized = hidden.rms_norm(Some(&norm), EPS, stream)?;
    let normalized = modulate(&normalized, runs, tables, 3, 4, stream)?;
    let mlp = feed_forward(weights, &prefix, &normalized, stream)?;
    Array::add(&hidden, &gate(&mlp, runs, tables, 5, stream)?, stream)
}

fn refiner_block(
    weights: &MlxWeights,
    prefix: &str,
    hidden: &Array,
    stream: &Stream,
) -> Result<Array> {
    let norm = weights.tensor(&qualified(prefix, "norm1.weight"))?.clone();
    let normalized = hidden.rms_norm(Some(&norm), EPS, stream)?;
    let attended = attention(weights, prefix, &normalized, None, None, stream)?;
    let hidden = Array::add(hidden, &attended, stream)?;
    let norm = weights.tensor(&qualified(prefix, "norm2.weight"))?.clone();
    let normalized = hidden.rms_norm(Some(&norm), EPS, stream)?;
    let mlp = feed_forward(weights, prefix, &normalized, stream)?;
    Array::add(&hidden, &mlp, stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_position_rope_preserves_queries() {
        let stream = Stream::cpu().unwrap();
        let input = Array::from_f32_slice(&[1.0; 56 * 128], &[1, 56, 128]).unwrap();
        let (cos, sin) = rope_tables(&[[0.0; 3]], Dtype::BFloat16, &stream).unwrap();
        let output = apply_rope(&input, &cos, &sin, &stream)
            .unwrap()
            .to_vec_f32(&stream)
            .unwrap();
        assert!(output.iter().all(|value| (*value - 1.0).abs() < 1e-6));
    }

    #[test]
    fn rope_has_three_axes_then_duplicate_channels() {
        let stream = Stream::cpu().unwrap();
        let (cos, sin) = rope_tables(&[[2.0, 3.0, 5.0]], Dtype::Float32, &stream).unwrap();
        assert_eq!(cos.shape(), [1, 96]);
        let cos = cos.to_vec_f32(&stream).unwrap();
        let sin = sin.to_vec_f32(&stream).unwrap();
        assert_eq!(&cos[..48], &cos[48..]);
        assert_eq!(&sin[..48], &sin[48..]);
        assert!(cos.iter().all(|value| value.abs() <= 1.0));
    }
}
