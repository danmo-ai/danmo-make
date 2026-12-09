use std::collections::BTreeMap;
use std::path::Path;

use danmo_mlx::{Array, Dtype, Error, Result, Stream};
use serde_json::Value;

use crate::weights::{load_mlx_file, MlxWeights, WeightDtype};

const RATIO: i32 = 16;
const TILE: i32 = 256;
const MIN_OVERLAP: i32 = 64;
pub const PIXEL_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const PIXEL_STD: [f32; 3] = [0.229, 0.224, 0.225];

#[derive(Debug, Clone, Copy)]
struct Crop {
    i: usize,
    j: usize,
    y: i32,
    x: i32,
    height: i32,
    width: i32,
}

pub fn split_tiles(length: i32) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    if TILE >= length {
        return (vec![0], vec![length], Vec::new());
    }
    let mut count = (length + TILE - 1) / TILE;
    while TILE * count - MIN_OVERLAP * (count - 1) - length < 0 {
        count += 1;
    }
    let mut overlaps = vec![MIN_OVERLAP; (count - 1) as usize];
    let remaining = TILE * count - overlaps.iter().sum::<i32>() - length;
    for index in 0..remaining / RATIO {
        overlaps[(index % (count - 1)) as usize] += RATIO;
    }
    let mut starts = vec![0];
    for index in 0..count - 1 {
        starts.push(starts[index as usize] + TILE - overlaps[index as usize]);
    }
    (starts, vec![TILE; count as usize], overlaps)
}

fn slice_axis(input: &Array, axis: usize, start: i32, end: i32, stream: &Stream) -> Result<Array> {
    let mut starts = vec![0; input.shape().len()];
    let mut stops = input.shape();
    let strides = vec![1; starts.len()];
    starts[axis] = start;
    stops[axis] = end;
    input.slice(&starts, &stops, &strides, stream)
}

fn blend(a: &Array, b: &Array, extent: i32, axis: usize, stream: &Stream) -> Result<Array> {
    let extent = extent.min(a.shape()[axis]).min(b.shape()[axis]);
    // Linear crossfade across the overlap, normalized by the overlap width.
    // An unnormalized ramp (`0..extent-1` instead of `x / extent`) sums to one
    // but reaches `1 - extent` and `extent - 1` at the far edge, so a 64 px
    // overlap overshoots by ~60x and paints hard, clipped tile borders.
    let positions = Array::arange(0.0, extent as f64, 1.0, Dtype::Float32, stream)?;
    let mut shape = vec![1; a.shape().len()];
    shape[axis] = extent;
    let positions = positions.reshape(&shape, stream)?;
    let wb = Array::divide(&positions, &Array::scalar_f32(extent as f32)?, stream)?;
    let wa = Array::subtract(&Array::scalar_f32(1.0)?, &wb, stream)?;
    let aa = slice_axis(a, axis, a.shape()[axis] - extent, a.shape()[axis], stream)?;
    let bb = slice_axis(b, axis, 0, extent, stream)?;
    let blended = Array::add(
        &Array::multiply(&aa, &wa, stream)?,
        &Array::multiply(&bb, &wb, stream)?,
        stream,
    )?;
    if extent == b.shape()[axis] {
        return Ok(blended);
    }
    let remainder = slice_axis(b, axis, extent, b.shape()[axis], stream)?;
    Array::concatenate_axis(&[blended, remainder], axis as i32, stream)
}

fn stitch(
    tiles: &[Vec<Option<Array>>],
    h_overlaps: &[i32],
    w_overlaps: &[i32],
    h_axis: usize,
    w_axis: usize,
    stream: &Stream,
) -> Result<Array> {
    // Mirrors the released `AutoencoderKLMiniMaxH3Image._stitch`: every tile is
    // blended against the *unblended* neighbour tiles (so the overlap always
    // reads the neighbour's own last rows/columns), first across rows, then
    // across columns, and only then trimmed. Trimming or stitching first shifts
    // the sampled overlap and smears the tile contents.
    let mut rows = Vec::new();
    for i in 0..tiles.len() {
        let mut out_row: Vec<Array> = Vec::new();
        for j in 0..tiles[i].len() {
            let mut tile = tiles[i][j]
                .as_ref()
                .ok_or_else(|| Error::new("MiniMax H3 Image VAE", "missing decoded tile"))?
                .clone();
            if i > 0 {
                let previous = tiles[i - 1][j].as_ref().expect("previous tile");
                tile = blend(previous, &tile, h_overlaps[i - 1], h_axis, stream)?;
            }
            if j > 0 {
                let previous = tiles[i][j - 1].as_ref().expect("previous tile");
                tile = blend(previous, &tile, w_overlaps[j - 1], w_axis, stream)?;
            }
            if i + 1 < tiles.len() {
                tile = slice_axis(
                    &tile,
                    h_axis,
                    0,
                    tile.shape()[h_axis] - h_overlaps[i],
                    stream,
                )?;
            }
            if j + 1 < tiles[i].len() {
                tile = slice_axis(
                    &tile,
                    w_axis,
                    0,
                    tile.shape()[w_axis] - w_overlaps[j],
                    stream,
                )?;
            }
            out_row.push(tile);
        }
        rows.push(Array::concatenate_axis(&out_row, w_axis as i32, stream)?);
    }
    Array::concatenate_axis(&rows, h_axis as i32, stream)
}

pub struct Vae {
    weights: MlxWeights,
    mean: Array,
    std: Array,
}

impl Vae {
    pub fn load(path: &Path, config_path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(config_path).map_err(|error| {
            Error::new(
                "MiniMax H3 Image VAE",
                format!("{}: {error}", config_path.display()),
            )
        })?;
        let config: Value = serde_json::from_str(&text).map_err(|error| {
            Error::new(
                "MiniMax H3 Image VAE",
                format!("{}: {error}", config_path.display()),
            )
        })?;
        let values = |name: &str| -> Result<Vec<f32>> {
            config
                .get(name)
                .and_then(Value::as_array)
                .ok_or_else(|| Error::new("MiniMax H3 Image VAE", format!("missing {name}")))?
                .iter()
                .map(|value| {
                    value.as_f64().map(|number| number as f32).ok_or_else(|| {
                        Error::new("MiniMax H3 Image VAE", format!("{name} is not numeric"))
                    })
                })
                .collect()
        };
        let mean = values("latents_mean")?;
        let std = values("latents_std")?;
        if mean.len() != 24 || std.len() != 24 {
            return Err(Error::new(
                "MiniMax H3 Image VAE",
                "latent normalization must have 24 channels",
            ));
        }
        let weights = load_mlx_file(path, WeightDtype::Native, None)?;
        Ok(Self {
            weights,
            mean: Array::from_f32_slice(&mean, &[1, 24, 1, 1])?,
            std: Array::from_f32_slice(&std, &[1, 24, 1, 1])?,
        })
    }

    pub fn normalization(&self) -> Result<(Vec<f32>, Vec<f32>)> {
        let io = Stream::cpu()?;
        Ok((self.mean.to_vec_f32(&io)?, self.std.to_vec_f32(&io)?))
    }

    fn normalized_latents(&self, latents: &Array, stream: &Stream) -> Result<Array> {
        if latents.shape().len() != 4 || latents.shape()[0] != 1 || latents.shape()[1] != 24 {
            return Err(Error::new(
                "MiniMax H3 Image VAE",
                "decode expects [1, 24, H, W] normalized latents",
            ));
        }
        let scaled = Array::add(
            &Array::multiply(&latents.astype(Dtype::Float32, stream)?, &self.std, stream)?,
            &self.mean,
            stream,
        )?;
        let z = scaled.transpose_axes(&[0, 2, 3, 1], stream)?;
        self.post_quant_conv(&z, stream)
    }

    /// Decode the whole latent grid in one pass. The released pipeline always
    /// decodes through `decode`'s blended tiles, so this is a diagnostic only:
    /// it shows how much of the output is tile blending versus model latents.
    #[cfg(test)]
    fn decode_whole(&self, latents: &Array, stream: &Stream) -> Result<Array> {
        let z = self.normalized_latents(latents, stream)?;
        self.decode_tiles(&z, stream)
    }

    pub fn decode(&self, latents: &Array, stream: &Stream) -> Result<Array> {
        let z = self.normalized_latents(latents, stream)?;
        let (height, width) = (z.shape()[1] * RATIO, z.shape()[2] * RATIO);
        let (ys, _, y_overlaps) = split_tiles(height);
        let (xs, _, x_overlaps) = split_tiles(width);
        let mut crops = Vec::new();
        for (i, y) in ys.iter().enumerate() {
            for (j, x) in xs.iter().enumerate() {
                crops.push(Crop {
                    i,
                    j,
                    y: *y / RATIO,
                    x: *x / RATIO,
                    height: TILE / RATIO,
                    width: TILE / RATIO,
                });
            }
        }
        let mut by_shape: BTreeMap<(i32, i32), Vec<Crop>> = BTreeMap::new();
        for crop in crops {
            by_shape
                .entry((crop.height, crop.width))
                .or_default()
                .push(crop);
        }
        let mut tiles = vec![vec![None::<Array>; xs.len()]; ys.len()];
        for ((tile_h, tile_w), group) in by_shape {
            for chunk in group.chunks(32) {
                // Drop the batch axis: the batch of this pass is the tile
                // stack below, so each crop must be `[tile_h, tile_w, 24]`.
                let inputs = chunk
                    .iter()
                    .map(|crop| {
                        z.slice(
                            &[0, crop.y, crop.x, 0],
                            &[1, crop.y + tile_h, crop.x + tile_w, 24],
                            &[1, 1, 1, 1],
                            stream,
                        )?
                        .squeeze_axis(0, stream)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let input = Array::stack(&inputs, 0, stream)?;
                let output = self.decode_tiles(&input, stream)?;
                output.eval()?;
                for (index, crop) in chunk.iter().enumerate() {
                    tiles[crop.i][crop.j] = Some(output.slice(
                        &[index as i32, 0, 0, 0],
                        &[index as i32 + 1, 3, tile_h * RATIO, tile_w * RATIO],
                        &[1, 1, 1, 1],
                        stream,
                    )?);
                }
            }
        }
        stitch(&tiles, &y_overlaps, &x_overlaps, 2, 3, stream)
    }

    fn post_quant_conv(&self, input: &Array, stream: &Stream) -> Result<Array> {
        let weight = self.weights.tensor("post_quant_conv.weight")?;
        let shape = weight.shape();
        let weight = weight.reshape(&[shape[0], shape[1]], stream)?;
        let bias = self.weights.tensor("post_quant_conv.bias")?;
        Array::add(
            &Array::matmul(input, &weight.matrix_transpose(stream)?, stream)?,
            bias,
            stream,
        )
    }

    fn decode_tiles(&self, input: &Array, stream: &Stream) -> Result<Array> {
        let (batch, height, width) = (input.shape()[0], input.shape()[1], input.shape()[2]);
        let mut hidden = self.linear(
            input.reshape(&[batch, height * width, 24], stream)?,
            "decoder.proj_in",
            stream,
        )?;
        let latent_rows = hidden.shape()[1];
        let registers = self
            .weights
            .tensor("decoder.register_tokens")?
            .broadcast_to(&[batch, 4, hidden.shape()[2]], stream)?;
        let final_token = Array::from_f32_slice(&[0.0], &[1])?
            .broadcast_to(&[batch, 1, hidden.shape()[2]], stream)?;
        hidden = Array::concatenate_axis(&[hidden, registers, final_token], 1, stream)?;
        let (cos, sin) = self.decoder_rope(height, width, stream)?;
        for layer in 0..24 {
            hidden = self.decoder_block(&hidden, layer, &cos, &sin, stream)?;
            hidden.eval()?;
        }
        hidden = self.layer_norm(&hidden, "decoder.norm_out", stream)?;
        hidden = self.linear(hidden, "decoder.proj_out", stream)?;
        hidden = hidden.slice(
            &[0, 0, 0],
            &[batch, latent_rows, hidden.shape()[2]],
            &[1, 1, 1],
            stream,
        )?;
        hidden
            .reshape(&[batch, height, width, 3, RATIO, RATIO], stream)?
            .transpose_axes(&[0, 3, 1, 4, 2, 5], stream)?
            .reshape(&[batch, 3, height * RATIO, width * RATIO], stream)
    }

    fn decoder_block(
        &self,
        input: &Array,
        layer: usize,
        cos: &Array,
        sin: &Array,
        stream: &Stream,
    ) -> Result<Array> {
        let prefix = format!("decoder.transformer_blocks.{layer}");
        let normalized = self.rms_norm(input, Some(&format!("{prefix}.norm1.weight")), stream)?;
        let attended = self.decoder_attention(&normalized, &prefix, cos, sin, stream)?;
        let scale = self.weights.tensor(&format!("{prefix}.scale1"))?;
        let input = Array::add(input, &Array::multiply(&attended, scale, stream)?, stream)?;
        let normalized = self.rms_norm(&input, Some(&format!("{prefix}.norm2.weight")), stream)?;
        let projected = self.linear(normalized, &format!("{prefix}.ff.net.0.proj"), stream)?;
        let parts = projected.split_sections(&[projected.shape()[2] / 2], -1, stream)?;
        let gated = Array::multiply(&parts[0], &parts[1].silu(stream)?, stream)?;
        let mlp = self.linear(gated, &format!("{prefix}.ff.net.2"), stream)?;
        let scale = self.weights.tensor(&format!("{prefix}.scale2"))?;
        Array::add(&input, &Array::multiply(&mlp, scale, stream)?, stream)
    }

    fn decoder_attention(
        &self,
        input: &Array,
        prefix: &str,
        cos: &Array,
        sin: &Array,
        stream: &Stream,
    ) -> Result<Array> {
        let (batch, rows) = (input.shape()[0], input.shape()[1]);
        let q = self
            .linear(input.clone(), &format!("{prefix}.attn.to_q"), stream)?
            .reshape(&[batch, rows, 16, 64], stream)?;
        let k = self
            .linear(input.clone(), &format!("{prefix}.attn.to_k"), stream)?
            .reshape(&[batch, rows, 16, 64], stream)?;
        let v = self
            .linear(input.clone(), &format!("{prefix}.attn.to_v"), stream)?
            .reshape(&[batch, rows, 16, 64], stream)?;
        let q = self.rms_norm(&q, None, stream)?;
        let k = self.rms_norm(&k, None, stream)?;
        let q = self.decoder_apply_rope(&q, cos, sin, stream)?;
        let k = self.decoder_apply_rope(&k, cos, sin, stream)?;
        let q = q.transpose_axes(&[0, 2, 1, 3], stream)?;
        let k = k.transpose_axes(&[0, 2, 1, 3], stream)?;
        let v = v.transpose_axes(&[0, 2, 1, 3], stream)?;
        let output = Array::scaled_dot_product_attention(&q, &k, &v, 0.125, "", None, stream)?
            .transpose_axes(&[0, 2, 1, 3], stream)?
            .reshape(&[batch, rows, 1024], stream)?;
        self.linear(output, &format!("{prefix}.attn.to_out.0"), stream)
    }

    fn decoder_apply_rope(
        &self,
        input: &Array,
        cos: &Array,
        sin: &Array,
        stream: &Stream,
    ) -> Result<Array> {
        let parts = input.split_sections(&[32], -1, stream)?;
        let halves = parts[0].split_sections(&[16], -1, stream)?;
        let rotated = Array::concatenate_axis(
            &[halves[1].negative(stream)?, halves[0].clone()],
            -1,
            stream,
        )?;
        let rotated = Array::add(
            &Array::multiply(&parts[0], cos, stream)?,
            &Array::multiply(&rotated, sin, stream)?,
            stream,
        )?;
        Array::concatenate_axis(&[rotated, parts[1].clone()], -1, stream)
    }

    fn decoder_rope(&self, height: i32, width: i32, stream: &Stream) -> Result<(Array, Array)> {
        let count = (height * width + 5) as usize;
        let mut cos = vec![0.0; count * 32];
        let mut sin = vec![0.0; count * 32];
        for row in 0..count {
            let (y, x) = if row < (height * width) as usize {
                let index = row as i32;
                let gy = index / width;
                let gx = index % width;
                (
                    2.0 * (gy as f32 + 0.5) / height as f32 - 1.0,
                    2.0 * (gx as f32 + 0.5) / width as f32 - 1.0,
                )
            } else {
                (0.0, 0.0)
            };
            for pair in 0..8 {
                let frequency = 100.0f32.powf(-((2 * pair) as f32) / 16.0);
                for (axis, position) in [y, x].into_iter().enumerate() {
                    let angle = 2.0 * std::f64::consts::PI * position as f64 * frequency as f64;
                    let column = axis * 8 + pair;
                    cos[row * 32 + column] = angle.cos() as f32;
                    sin[row * 32 + column] = angle.sin() as f32;
                }
            }
            let start = row * 32;
            let (c, s) = (
                cos[start..start + 16].to_vec(),
                sin[start..start + 16].to_vec(),
            );
            cos[start + 16..start + 32].copy_from_slice(&c);
            sin[start + 16..start + 32].copy_from_slice(&s);
        }
        let shape = [1, count as i32, 1, 32];
        Ok((
            Array::from_f32_slice(&cos, &shape)?,
            Array::from_f32_slice(&sin, &shape)?,
        ))
    }

    pub fn encode_moments(&self, pixels: &Array, stream: &Stream) -> Result<Array> {
        if pixels.shape().len() != 4 || pixels.shape()[0] != 1 || pixels.shape()[1] != 3 {
            return Err(Error::new(
                "MiniMax H3 Image VAE",
                "encode expects [1, 3, H, W] ImageNet-normalized pixels",
            ));
        }
        let input = pixels
            .astype(Dtype::Float32, stream)?
            .transpose_axes(&[0, 2, 3, 1], stream)?;
        let (height, width) = (input.shape()[1], input.shape()[2]);
        let (ys, _, y_overlaps) = split_tiles(height);
        let (xs, _, x_overlaps) = split_tiles(width);
        let mut tiles = vec![vec![None::<Array>; xs.len()]; ys.len()];
        for (i, y) in ys.iter().enumerate() {
            for (j, x) in xs.iter().enumerate() {
                let tile = input.slice(
                    &[0, *y, *x, 0],
                    &[1, *y + TILE, *x + TILE, 3],
                    &[1, 1, 1, 1],
                    stream,
                )?;
                let moments = self.encode_tile(&tile, stream)?;
                moments.eval()?;
                tiles[i][j] = Some(moments.transpose_axes(&[0, 3, 1, 2], stream)?);
            }
        }
        let y_overlaps: Vec<i32> = y_overlaps.iter().map(|value| value / RATIO).collect();
        let x_overlaps: Vec<i32> = x_overlaps.iter().map(|value| value / RATIO).collect();
        stitch(&tiles, &y_overlaps, &x_overlaps, 2, 3, stream)
    }

    fn encode_tile(&self, input: &Array, stream: &Stream) -> Result<Array> {
        let mut hidden = self.conv(input, "encoder.conv_in", true, 1, stream)?;
        let channels = [128, 256, 256, 512, 512, 1024];
        let spatial = [2, 2, 2, 2, 1, 1];
        let temporal = [1, 2, 2, 1, 1, 1];
        for block in 0..channels.len() {
            let _ = channels[block];
            for residual in 0..2 {
                hidden = self.resnet(
                    &hidden,
                    &format!("encoder.down_blocks.{block}.resnets.{residual}"),
                    stream,
                )?;
            }
            if spatial[block] * temporal[block] > 1 {
                if spatial[block] == 2 {
                    hidden = reflect_pad(&hidden, 0, 1, 0, 1, stream)?;
                }
                hidden = self.conv(
                    &hidden,
                    &format!("encoder.down_blocks.{block}.downsamplers.0.conv"),
                    false,
                    spatial[block],
                    stream,
                )?;
            }
            hidden.eval()?;
        }
        hidden = self.group_norm(&hidden, "encoder.norm_out", stream)?;
        hidden = self.conv(&hidden.silu(stream)?, "encoder.conv_out", true, 1, stream)?;
        let weight = self
            .weights
            .tensor("quant_conv.weight")?
            .reshape(&[48, 48], stream)?;
        let bias = self.weights.tensor("quant_conv.bias")?;
        Array::add(
            &Array::matmul(&hidden, &weight.matrix_transpose(stream)?, stream)?,
            bias,
            stream,
        )
    }

    fn resnet(&self, input: &Array, prefix: &str, stream: &Stream) -> Result<Array> {
        let mut hidden = self.group_norm(input, &format!("{prefix}.norm1"), stream)?;
        hidden = self.conv(
            &hidden.silu(stream)?,
            &format!("{prefix}.conv1"),
            true,
            1,
            stream,
        )?;
        hidden = self.group_norm(&hidden, &format!("{prefix}.norm2"), stream)?;
        hidden = self.conv(
            &hidden.silu(stream)?,
            &format!("{prefix}.conv2"),
            true,
            1,
            stream,
        )?;
        let shortcut = if self.weights.has(&format!("{prefix}.conv_shortcut.weight")) {
            self.conv(input, &format!("{prefix}.conv_shortcut"), false, 1, stream)?
        } else {
            input.clone()
        };
        Array::add(&shortcut, &hidden, stream)
    }

    fn conv(
        &self,
        input: &Array,
        name: &str,
        pad: bool,
        stride: i32,
        stream: &Stream,
    ) -> Result<Array> {
        let input = if pad {
            reflect_pad(input, 1, 1, 1, 1, stream)?
        } else {
            input.clone()
        };
        let weight = self.weights.tensor(&format!("{name}.weight"))?;
        let shape = weight.shape();
        if shape.len() != 5 {
            return Err(Error::new(
                "MiniMax H3 Image VAE",
                format!("{name} is not a 3D convolution"),
            ));
        }
        let weight = weight.slice(
            &[0, 0, shape[2] - 1, 0, 0],
            &[shape[0], shape[1], shape[2], shape[3], shape[4]],
            &[1, 1, 1, 1, 1],
            stream,
        )?;
        let weight = weight
            .squeeze_axis(2, stream)?
            .transpose_axes(&[0, 2, 3, 1], stream)?;
        let bias = self.weights.tensor(&format!("{name}.bias"))?;
        Array::add(
            &Array::conv2d(&input, &weight, [stride, stride], [0, 0], [1, 1], 1, stream)?,
            bias,
            stream,
        )
    }

    fn group_norm(&self, input: &Array, name: &str, stream: &Stream) -> Result<Array> {
        let (n, h, w, c) = (
            input.shape()[0],
            input.shape()[1],
            input.shape()[2],
            input.shape()[3],
        );
        let grouped = input.reshape(&[n, h, w, 32, c / 32], stream)?;
        let mean = grouped.mean_axes(&[1, 2, 4], true, stream)?;
        let centered = Array::subtract(&grouped, &mean, stream)?;
        let variance = centered
            .square(stream)?
            .mean_axes(&[1, 2, 4], true, stream)?;
        let variance = Array::add(&variance, &Array::scalar_f32(1e-6)?, stream)?;
        let normalized = Array::divide(&centered, &variance.sqrt(stream)?, stream)?
            .reshape(&[n, h, w, c], stream)?;
        let weight = self.weights.tensor(&format!("{name}.weight"))?;
        let bias = self.weights.tensor(&format!("{name}.bias"))?;
        Array::add(&Array::multiply(&normalized, weight, stream)?, bias, stream)
    }

    fn rms_norm(&self, input: &Array, weight: Option<&str>, stream: &Stream) -> Result<Array> {
        let weight = match weight {
            Some(name) => Some(self.weights.tensor(name)?),
            None => None,
        };
        input.rms_norm(weight, 1e-5, stream)
    }

    fn layer_norm(&self, input: &Array, prefix: &str, stream: &Stream) -> Result<Array> {
        let mean = input.mean_axes(&[-1], true, stream)?;
        let centered = Array::subtract(input, &mean, stream)?;
        let variance = centered.square(stream)?.mean_axes(&[-1], true, stream)?;
        let variance = Array::add(&variance, &Array::scalar_f32(1e-5)?, stream)?;
        let normalized = Array::divide(&centered, &variance.sqrt(stream)?, stream)?;
        let weight = self.weights.tensor(&format!("{prefix}.weight"))?;
        let bias = self.weights.tensor(&format!("{prefix}.bias"))?;
        Array::add(&Array::multiply(&normalized, weight, stream)?, bias, stream)
    }

    fn linear(&self, input: Array, name: &str, stream: &Stream) -> Result<Array> {
        let bias = self.weights.tensor(&format!("{name}.bias")).ok();
        self.weights
            .linear(&format!("{name}.weight"))?
            .apply(&input, bias, stream)
    }
}

fn reflect_pad(
    input: &Array,
    top: i32,
    bottom: i32,
    left: i32,
    right: i32,
    stream: &Stream,
) -> Result<Array> {
    let mut output = input.clone();
    let (height, width) = (output.shape()[1], output.shape()[2]);
    if top != 0 {
        let edge = output.slice(
            &[0, 1, 0, 0],
            &[output.shape()[0], 2, width, output.shape()[3]],
            &[1, 1, 1, 1],
            stream,
        )?;
        output = Array::concatenate_axis(&[edge, output], 1, stream)?;
    }
    if bottom != 0 {
        let edge = output.slice(
            &[0, output.shape()[1] - 2, 0, 0],
            &[
                output.shape()[0],
                output.shape()[1] - 1,
                width,
                output.shape()[3],
            ],
            &[1, 1, 1, 1],
            stream,
        )?;
        output = Array::concatenate_axis(&[output, edge], 1, stream)?;
    }
    if left != 0 {
        let edge = output.slice(
            &[0, 0, 1, 0],
            &[output.shape()[0], output.shape()[1], 2, output.shape()[3]],
            &[1, 1, 1, 1],
            stream,
        )?;
        output = Array::concatenate_axis(&[edge, output], 2, stream)?;
    }
    if right != 0 {
        let edge = output.slice(
            &[0, 0, output.shape()[2] - 2, 0],
            &[
                output.shape()[0],
                output.shape()[1],
                output.shape()[2] - 1,
                output.shape()[3],
            ],
            &[1, 1, 1, 1],
            stream,
        )?;
        output = Array::concatenate_axis(&[output, edge], 2, stream)?;
    }
    let _ = (height, width);
    Ok(output)
}

pub fn to_rgb(pixels: &Array, stream: &Stream) -> Result<(Vec<u8>, u32, u32)> {
    if pixels.shape().len() != 4 || pixels.shape()[0] != 1 || pixels.shape()[1] != 3 {
        return Err(Error::new(
            "MiniMax H3 Image VAE",
            "output is not [1, 3, H, W]",
        ));
    }
    let (height, width) = (pixels.shape()[2], pixels.shape()[3]);
    let values = pixels.to_vec_f32(stream)?;
    let plane = (height * width) as usize;
    let mut rgb = vec![0u8; plane * 3];
    for y in 0..height as usize {
        for x in 0..width as usize {
            for channel in 0..3 {
                let value = values[channel * plane + y * width as usize + x] * PIXEL_STD[channel]
                    + PIXEL_MEAN[channel];
                rgb[(y * width as usize + x) * 3 + channel] = (value.clamp(0.0, 1.0) * 255.0) as u8;
            }
        }
    }
    Ok((rgb, width as u32, height as u32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_expand_overlap_until_they_cover() {
        let (starts, lengths, overlaps) = split_tiles(1024);
        assert_eq!(starts, [0, 192, 384, 576, 768]);
        assert_eq!(lengths, [256; 5]);
        assert_eq!(overlaps, [64; 4]);
        assert_eq!(split_tiles(256).0, [0]);
        assert!(split_tiles(256).2.is_empty());
    }

    #[test]
    fn blend_weights_stay_inside_the_overlap() {
        let stream = Stream::cpu().unwrap();
        let a = Array::from_f32_slice(&[1.0; 16], &[8, 2]).unwrap();
        let b = Array::from_f32_slice(&[0.0; 8], &[4, 2]).unwrap();
        let blended = blend(&a, &b, 4, 0, &stream)
            .unwrap()
            .to_vec_f32(&stream)
            .unwrap();
        let column: Vec<f32> = blended.chunks_exact(2).map(|row| row[0]).collect();
        // A normalized crossfade ramps from "all previous" to "all next"; the
        // overlap never overshoots past the two inputs.
        assert_eq!(column, vec![1.0, 0.75, 0.5, 0.25]);
        assert!(column.iter().all(|weight| (0.0..=1.0).contains(weight)));
    }

    fn load_vae_fixture() -> (Vae, Array, std::path::PathBuf) {
        let bundle = std::path::PathBuf::from(
            std::env::var("DANQING_TEST_H3_BUNDLE").expect("DANQING_TEST_H3_BUNDLE"),
        );
        let source = std::path::PathBuf::from(
            std::env::var("DANQING_TEST_H3_PNG").expect("DANQING_TEST_H3_PNG"),
        );
        let out_dir = std::path::PathBuf::from(
            std::env::var("DANQING_TEST_H3_OUT_DIR").unwrap_or_else(|_| "out".into()),
        );
        let png = std::fs::read(&source).unwrap();
        let (rgb, width, height) =
            crate::common::png::decode_rgb(&png).expect("source PNG must be 8-bit RGB stored");
        let stream = Stream::cpu().unwrap();
        // ImageNet-normalized `[1, 3, H, W]`, the tensor `encode_moments` takes.
        let mut pixels = vec![0.0f32; 3 * (width as usize) * (height as usize)];
        for (index, chunk) in rgb.chunks_exact(3).enumerate() {
            for channel in 0..3 {
                let value = chunk[channel] as f32 / 255.0;
                pixels[channel * (width as usize) * (height as usize) + index] =
                    (value - PIXEL_MEAN[channel]) / PIXEL_STD[channel];
            }
        }
        let pixels = Array::from_f32_slice(&pixels, &[1, 3, height as i32, width as i32]).unwrap();
        let vae = Vae::load(
            &bundle.join("vae/diffusion_pytorch_model.safetensors"),
            &bundle.join("vae/config.json"),
        )
        .unwrap();
        let moments = vae.encode_moments(&pixels, &stream).unwrap();
        let mean = moments
            .slice(
                &[0, 0, 0, 0],
                &[1, 24, moments.shape()[2], moments.shape()[3]],
                &[1, 1, 1, 1],
                &stream,
            )
            .unwrap();
        (vae, mean.astype(Dtype::Float32, &stream).unwrap(), out_dir)
    }

    /// Encode a real PNG through the real VAE and decode it back. A recognizable
    /// round trip is the only cheap check that the encoder, the tiled stitch and
    /// the decoder agree; otherwise a broken VAE is indistinguishable from a
    /// broken DiT.
    #[test]
    #[ignore]
    fn real_vae_round_trip_keeps_the_image() {
        let (vae, latents, out_dir) = load_vae_fixture();
        let output = std::path::PathBuf::from(
            std::env::var("DANQING_TEST_H3_ROUND_TRIP")
                .unwrap_or_else(|_| "out/h3-vae-round-trip.png".into()),
        );
        let stream = Stream::cpu().unwrap();
        let pixels = vae.decode(&latents, &stream).unwrap();
        let (rgb, width, height) = to_rgb(&pixels, &stream).unwrap();
        std::fs::create_dir_all(&out_dir).unwrap();
        std::fs::write(&output, crate::common::png::encode_rgb(width, height, &rgb)).unwrap();
    }

    /// Decode the same latents through the released tiled path and through one
    /// global pass, to show how much of the result is tile blending.
    #[test]
    #[ignore]
    fn real_vae_decode_paths_write_both_results() {
        let stream = Stream::cpu().unwrap();
        let (vae, latents, out_dir) = load_vae_fixture();
        std::fs::create_dir_all(&out_dir).unwrap();
        for (path, whole) in [("tiled", false), ("whole", true)] {
            let pixels = if whole {
                vae.decode_whole(&latents, &stream)
            } else {
                vae.decode(&latents, &stream)
            }
            .unwrap();
            let (rgb, width, height) = to_rgb(&pixels, &stream).unwrap();
            std::fs::write(
                out_dir.join(format!("h3-vae-{path}.png")),
                crate::common::png::encode_rgb(width, height, &rgb),
            )
            .unwrap();
        }
    }
}
