use danmo_mlx::{Array, Dtype, Error, Result, Stream};

use crate::weights::MlxWeights;

#[derive(Debug, Clone, Copy)]
pub struct VisionConfig {
    pub hidden: i32,
    pub heads: i32,
    pub layers: usize,
    pub output: i32,
    pub patch: usize,
    pub temporal: usize,
    pub merge: usize,
    pub position_side: usize,
    pub deepstack: [usize; 3],
}

pub struct VisionOutput {
    pub embeds: Array,
    pub deepstack: [Array; 3],
}

pub struct VisionInput {
    pub patches: Vec<f32>,
    pub grid: [usize; 3],
}

pub fn preprocess(
    rgb: &[u8],
    width: usize,
    height: usize,
    config: VisionConfig,
) -> Result<VisionInput> {
    let factor = config.patch * config.merge;
    if width == 0
        || height == 0
        || width % factor != 0
        || height % factor != 0
        || rgb.len() != width * height * 3
    {
        return Err(Error::new(
            "Qwen3-VL vision preprocess",
            "RGB input must be non-empty and aligned to the patch merge grid",
        ));
    }
    let gh = height / config.patch;
    let gw = width / config.patch;
    let patch_values = 3 * config.temporal * config.patch * config.patch;
    let mut patches = vec![0.0; gh * gw * patch_values];
    let mut patch = 0;
    for _by in 0..gh / config.merge {
        for _bx in 0..gw / config.merge {
            for my in 0..config.merge {
                for mx in 0..config.merge {
                    for channel in 0..3 {
                        for temporal in 0..config.temporal {
                            let _ = temporal;
                            for py in 0..config.patch {
                                for px in 0..config.patch {
                                    let gy = (_by * config.merge + my) * config.patch + py;
                                    let gx = (_bx * config.merge + mx) * config.patch + px;
                                    let source = (gy * width + gx) * 3 + channel;
                                    let normalized = (rgb[source] as f32 / 255.0 - 0.5) / 0.5;
                                    let destination = patch * patch_values
                                        + ((channel * config.temporal + temporal) * config.patch
                                            + py)
                                            * config.patch
                                        + px;
                                    patches[destination] = normalized;
                                }
                            }
                        }
                    }
                    patch += 1;
                }
            }
        }
    }
    Ok(VisionInput {
        patches,
        grid: [1, gh, gw],
    })
}

pub struct VisionTower {
    weights: MlxWeights,
    config: VisionConfig,
}

impl VisionTower {
    pub fn new(weights: MlxWeights, config: VisionConfig) -> Result<Self> {
        if config.hidden != config.heads * 72
            || config.output < 1
            || config.patch == 0
            || config.temporal == 0
            || config.merge == 0
            || config.position_side == 0
            || config.deepstack.iter().any(|layer| *layer >= config.layers)
        {
            return Err(Error::new("Qwen3-VL vision", "invalid vision geometry"));
        }
        for name in [
            "patch_embed.proj.weight",
            "pos_embed.weight",
            "merger.norm.weight",
        ] {
            if !weights.has(&format!("model.visual.{name}")) {
                return Err(Error::new(
                    "Qwen3-VL vision",
                    format!("model.visual.{name} is missing"),
                ));
            }
        }
        Ok(Self { weights, config })
    }

    pub fn encode(&self, input: &VisionInput, stream: &Stream) -> Result<VisionOutput> {
        let config = self.config;
        let [one, gh, gw] = input.grid;
        if one != 1
            || gh * gw * 3 * config.temporal * config.patch * config.patch != input.patches.len()
        {
            return Err(Error::new(
                "Qwen3-VL vision",
                "patch count does not match its grid",
            ));
        }
        let rows = (gh * gw) as i32;
        let width = 3 * config.temporal * config.patch * config.patch;
        let mut hidden = Array::from_f32_slice(&input.patches, &[rows, width as i32])?
            .astype(Dtype::BFloat16, stream)?;
        let patch_weight = self.tensor("patch_embed.proj.weight")?;
        let patch_weight = patch_weight.reshape(&[self.config.hidden, width as i32], stream)?;
        let patch_bias = self.tensor("patch_embed.proj.bias")?;
        hidden = Array::addmm(
            patch_bias,
            &hidden,
            &patch_weight.matrix_transpose(stream)?,
            1.0,
            1.0,
            stream,
        )?;
        let position = self.position_embed(gh, gw, stream)?;
        hidden = Array::add(&hidden, &position.astype(hidden.dtype(), stream)?, stream)?;
        let (cos, sin) = self.rope(gh, gw, stream)?;
        let mut deepstack = Vec::new();
        for layer in 0..config.layers {
            hidden = self.block(&hidden, layer, &cos, &sin, stream)?;
            if let Some(index) = config
                .deepstack
                .iter()
                .position(|candidate| *candidate == layer)
            {
                let _ = index;
                deepstack.push(self.merger(
                    &hidden,
                    &format!(
                            "deepstack_merger_list.{}",
                            config
                                .deepstack
                                .iter()
                                .position(|candidate| *candidate == layer)
                                .unwrap()
                        ),
                    true,
                    stream,
                )?);
            }
            hidden.eval()?;
        }
        let embeds = self.merger(&hidden, "merger", false, stream)?;
        let deepstack: [Array; 3] = deepstack.try_into().map_err(|_| {
            Error::new("Qwen3-VL vision", "DeepStack did not produce three outputs")
        })?;
        Ok(VisionOutput { embeds, deepstack })
    }

    fn block(
        &self,
        input: &Array,
        layer: usize,
        cos: &Array,
        sin: &Array,
        stream: &Stream,
    ) -> Result<Array> {
        let prefix = format!("blocks.{layer}");
        let normalized = self.layer_norm(input, &format!("{prefix}.norm1"), stream)?;
        let rows = input.shape()[0];
        let qkv = self
            .linear(&normalized, &format!("{prefix}.attn.qkv"), stream)?
            .reshape(&[rows, 3, self.config.heads, -1], stream)?;
        let parts = qkv.split_sections(&[1, 2], 1, stream)?;
        let q = self.vision_rope(&parts[0], cos, sin, stream)?;
        let k = self.vision_rope(&parts[1], cos, sin, stream)?;
        let v = &parts[2];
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
            1.0 / 72.0f32.sqrt(),
            "",
            None,
            stream,
        )?
        .squeeze_axis(0, stream)?
        .transpose_axes(&[1, 0, 2], stream)?
        .reshape(&[rows, self.config.hidden], stream)?;
        let projected = self.linear(&output, &format!("{prefix}.attn.proj"), stream)?;
        let input = Array::add(input, &projected, stream)?;
        let normalized = self.layer_norm(&input, &format!("{prefix}.norm2"), stream)?;
        let mlp = self.linear(&normalized, &format!("{prefix}.mlp.linear_fc1"), stream)?;
        let mlp = gelu_tanh(&mlp, stream)?;
        let mlp = self.linear(&mlp, &format!("{prefix}.mlp.linear_fc2"), stream)?;
        Array::add(&input, &mlp, stream)
    }

    fn merger(
        &self,
        input: &Array,
        prefix: &str,
        postshuffle: bool,
        stream: &Stream,
    ) -> Result<Array> {
        let rows = input.shape()[0] / (self.config.merge * self.config.merge) as i32;
        let (normalized, rows) = if postshuffle {
            let folded = input.reshape(&[rows, self.config.hidden * 4], stream)?;
            (
                self.layer_norm(&folded, &format!("{prefix}.norm"), stream)?,
                rows,
            )
        } else {
            let normalized = self.layer_norm(input, &format!("{prefix}.norm"), stream)?;
            (normalized, rows)
        };
        let folded = normalized.reshape(&[rows, self.config.hidden * 4], stream)?;
        let hidden = self.linear(&folded, &format!("{prefix}.linear_fc1"), stream)?;
        let hidden = gelu_erf(&hidden, stream)?;
        self.linear(&hidden, &format!("{prefix}.linear_fc2"), stream)
    }

    fn layer_norm(&self, input: &Array, prefix: &str, stream: &Stream) -> Result<Array> {
        let input = input.astype(Dtype::Float32, stream)?;
        let mean = input.mean_axes(&[-1], true, stream)?;
        let centered = Array::subtract(&input, &mean, stream)?;
        let variance = centered.square(stream)?.mean_axes(&[-1], true, stream)?;
        let variance = Array::add(&variance, &Array::scalar_f32(1e-6)?, stream)?;
        let normalized = Array::divide(&centered, &variance.sqrt(stream)?, stream)?;
        let weight = self
            .tensor(&format!("{prefix}.weight"))?
            .astype(Dtype::Float32, stream)?;
        let bias = self
            .tensor(&format!("{prefix}.bias"))?
            .astype(Dtype::Float32, stream)?;
        let output = Array::add(
            &Array::multiply(&normalized, &weight, stream)?,
            &bias,
            stream,
        )?;
        output.astype(Dtype::BFloat16, stream)
    }

    fn linear(&self, input: &Array, prefix: &str, stream: &Stream) -> Result<Array> {
        let weight = self
            .weights
            .linear(&format!("model.visual.{prefix}.weight"))?;
        let bias = self
            .weights
            .tensor(&format!("model.visual.{prefix}.bias"))
            .ok();
        weight.apply(input, bias, stream)
    }

    fn tensor(&self, name: &str) -> Result<&Array> {
        self.weights.tensor(&format!("model.visual.{name}"))
    }

    fn position_embed(&self, height: usize, width: usize, stream: &Stream) -> Result<Array> {
        let (rows, cols) = block_order(height, width, self.config.merge);
        let (ht, hw) = interpolation_taps(&rows, height, self.config.position_side);
        let (wt, ww) = interpolation_taps(&cols, width, self.config.position_side);
        let side = self.config.position_side;
        let mut indices = Vec::with_capacity(rows.len() * 4);
        let mut weights = Vec::with_capacity(rows.len() * 4);
        for index in 0..rows.len() {
            for y in 0..2 {
                for x in 0..2 {
                    indices.push((ht[index * 2 + y] * side + wt[index * 2 + x]) as i32);
                    weights.push(hw[index * 2 + y] * ww[index * 2 + x]);
                }
            }
        }
        let table = self.tensor("pos_embed.weight")?;
        let indices = Array::from_i32_slice(&indices, &[indices.len() as i32])?;
        let gathered = table
            .take_axis(&indices, 0, stream)?
            .reshape(&[rows.len() as i32, 4, self.config.hidden], stream)?;
        let weights = Array::from_f32_slice(&weights, &[rows.len() as i32, 4, 1])?;
        Array::multiply(&gathered.astype(Dtype::Float32, stream)?, &weights, stream)?.sum_axes(
            &[1],
            false,
            stream,
        )
    }

    fn rope(&self, height: usize, width: usize, stream: &Stream) -> Result<(Array, Array)> {
        let (rows, cols) = block_order(height, width, self.config.merge);
        let spatial = (self.config.hidden / self.config.heads / 2) as usize;
        let half = spatial / 2;
        let mut cos = Vec::with_capacity(rows.len() * spatial * 2);
        let mut sin = Vec::with_capacity(cos.capacity());
        for (row, col) in rows.iter().zip(&cols) {
            for axis in 0..2 {
                let position = if axis == 0 { *row } else { *col };
                for pair in 0..half {
                    let frequency =
                        position as f32 * 10_000.0f32.powf(-((2 * pair) as f32) / spatial as f32);
                    let angle = frequency as f64;
                    cos.push(angle.cos() as f32);
                    sin.push(angle.sin() as f32);
                }
            }
            let start = cos.len() - spatial;
            let (cosine, sine) = (cos[start..].to_vec(), sin[start..].to_vec());
            cos.extend_from_slice(&cosine);
            sin.extend_from_slice(&sine);
        }
        let shape = [rows.len() as i32, (spatial * 2) as i32];
        Ok((
            Array::from_f32_slice(&cos, &shape)?,
            Array::from_f32_slice(&sin, &shape)?,
        ))
    }

    fn vision_rope(
        &self,
        input: &Array,
        cos: &Array,
        sin: &Array,
        stream: &Stream,
    ) -> Result<Array> {
        let input = input.astype(Dtype::Float32, stream)?;
        let half = input.shape()[2] / 2;
        let parts = input.split_sections(&[half], -1, stream)?;
        let rotated =
            Array::concatenate_axis(&[parts[1].negative(stream)?, parts[0].clone()], -1, stream)?;
        let cos = cos.expand_dims(1, stream)?;
        let sin = sin.expand_dims(1, stream)?;
        Array::add(
            &Array::multiply(&input, &cos, stream)?,
            &Array::multiply(&rotated, &sin, stream)?,
            stream,
        )?
        .astype(Dtype::BFloat16, stream)
    }
}

fn block_order(height: usize, width: usize, merge: usize) -> (Vec<usize>, Vec<usize>) {
    let mut rows = Vec::with_capacity(height * width);
    let mut cols = Vec::with_capacity(height * width);
    for by in 0..height / merge {
        for bx in 0..width / merge {
            for my in 0..merge {
                for mx in 0..merge {
                    rows.push(by * merge + my);
                    cols.push(bx * merge + mx);
                }
            }
        }
    }
    (rows, cols)
}

fn interpolation_taps(indices: &[usize], size: usize, side: usize) -> (Vec<usize>, Vec<f32>) {
    let mut taps = Vec::with_capacity(indices.len() * 2);
    let mut weights = Vec::with_capacity(indices.len() * 2);
    for index in indices {
        let source = *index as f32 * (side - 1) as f32 / size.saturating_sub(1).max(1) as f32;
        let floor = source.floor();
        for offset in 0..2 {
            let position = floor + offset as f32;
            taps.push((position as usize).min(side - 1));
            weights.push((1.0 - (source - position).abs()).max(0.0));
        }
    }
    (taps, weights)
}

fn gelu_tanh(input: &Array, stream: &Stream) -> Result<Array> {
    let input = input.astype(Dtype::Float32, stream)?;
    let square = input.square(stream)?;
    let cube = Array::multiply(&square, &input, stream)?;
    let correction = Array::multiply(&cube, &Array::scalar_f32(0.044715)?, stream)?;
    let inner = Array::add(&input, &correction, stream)?;
    let scaled = Array::multiply(
        &inner,
        &Array::scalar_f32((2.0 / std::f32::consts::PI).sqrt())?,
        stream,
    )?;
    let output = Array::multiply(
        &Array::scalar_f32(0.5)?,
        &Array::multiply(
            &input,
            &Array::add(&Array::scalar_f32(1.0)?, &scaled.tanh(stream)?, stream)?,
            stream,
        )?,
        stream,
    )?;
    output.astype(Dtype::BFloat16, stream)
}

fn gelu_erf(input: &Array, stream: &Stream) -> Result<Array> {
    let input = input.astype(Dtype::Float32, stream)?;
    let scaled = Array::divide(
        &input,
        &Array::scalar_f32(std::f32::consts::SQRT_2)?,
        stream,
    )?;
    let cdf = Array::add(&Array::scalar_f32(1.0)?, &scaled.erf(stream)?, stream)?;
    let output = Array::multiply(
        &Array::scalar_f32(0.5)?,
        &Array::multiply(&input, &cdf, stream)?,
        stream,
    )?;
    output.astype(Dtype::BFloat16, stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocess_uses_spatial_merge_order() {
        let config = VisionConfig {
            hidden: 1152,
            heads: 16,
            layers: 27,
            output: 5120,
            patch: 1,
            temporal: 2,
            merge: 2,
            position_side: 48,
            deepstack: [8, 16, 24],
        };
        let rgb: Vec<u8> = (0..4 * 4 * 3).map(|value| value as u8).collect();
        let input = preprocess(&rgb, 4, 4, config).unwrap();
        assert_eq!(input.grid, [1, 4, 4]);
        assert_eq!(input.patches.len(), 16 * 6);
        assert_eq!(input.patches[0], -1.0);
    }

    #[test]
    fn interpolation_is_align_corners() {
        let (taps, weights) = interpolation_taps(&[0, 2], 3, 48);
        assert_eq!(taps, [0, 1, 47, 47]);
        for pair in weights.chunks_exact(2) {
            assert!((pair.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        }
    }
}
