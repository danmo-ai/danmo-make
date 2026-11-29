use danmo_mlx::{Array, Dtype, Error, Result, Stream};

use super::Qwen35VisionConfig;
use crate::weights::MlxWeights;

#[derive(Debug, Clone)]
pub struct Qwen35Image {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

pub struct VisionFeatures {
    pub embeds: Array,
    pub grids: Vec<(i32, i32, i32)>,
}

pub fn encode(
    weights: &MlxWeights,
    config: &Qwen35VisionConfig,
    images: &[Qwen35Image],
    stream: &Stream,
) -> Result<VisionFeatures> {
    if images.is_empty() {
        return Err(Error::new("Qwen3.5 vision", "no images supplied"));
    }
    let mut patches = Vec::new();
    let mut positions = Vec::new();
    let mut bounds = Vec::new();
    let mut grids = Vec::new();
    for image in images {
        let (grid_h, grid_w) = (
            image.height as i32 / config.patch as i32,
            image.width as i32 / config.patch as i32,
        );
        if image.width % config.patch != 0
            || image.height % config.patch != 0
            || grid_h % config.merge as i32 != 0
            || grid_w % config.merge as i32 != 0
        {
            return Err(Error::new(
                "Qwen3.5 vision",
                "image dimensions do not fit the patch/merge grid",
            ));
        }
        let start = bounds.last().map(|(_, end)| *end).unwrap_or(0);
        patches.extend(patch_image(config, image));
        positions.extend(position_embeddings(grid_h, grid_w));
        bounds.push((start, start + (grid_h * grid_w) as usize));
        grids.push((1, grid_h, grid_w));
    }
    let patch_dim = (3 * config.temporal * config.patch * config.patch) as usize;
    let patch_count = patches.len() / patch_dim;
    let input = Array::from_f32_slice(&patches, &[patch_count as i32, patch_dim as i32])?;
    let weight = weights
        .tensor("model.visual.patch_embed.proj.weight")?
        .reshape(&[config.hidden, patch_dim as i32], stream)?;
    let mut hidden = Array::matmul(&input, &weight.matrix_transpose(stream)?, stream)?;
    let bias = weights.tensor("model.visual.patch_embed.proj.bias")?;
    hidden = Array::add(&hidden, bias, stream)?;
    let pos = learned_positions(weights, config, &grids, stream)?;
    hidden = Array::add(&hidden, &pos.astype(hidden.dtype(), stream)?, stream)?;
    let (cos, sin) = rotary(config, &grids, stream)?;
    for layer in 0..config.depth {
        hidden = block(weights, config, layer, &hidden, &bounds, &cos, &sin, stream)?;
    }
    let mut merged = Vec::new();
    let mut offset = 0usize;
    for (_, grid_h, grid_w) in &grids {
        let count = (grid_h * grid_w) as usize;
        let part = hidden.slice(
            &[offset as i32, 0],
            &[(offset + count) as i32, config.hidden],
            &[1, 1],
            stream,
        )?;
        merged.push(merge(weights, config, &part, *grid_h, *grid_w, stream)?);
        offset += count;
    }
    Ok(VisionFeatures {
        embeds: Array::concatenate_axis(&merged, 0, stream)?,
        grids,
    })
}

fn patch_image(config: &Qwen35VisionConfig, image: &Qwen35Image) -> Vec<f32> {
    let patch_dim = (3 * config.temporal * config.patch * config.patch) as usize;
    let tokens = (image.width * image.height / (config.patch * config.patch)) as usize;
    let mut output = Vec::with_capacity(tokens * patch_dim);
    let merge_pixels = config.patch * config.merge;
    for block_y in (0..image.height).step_by(merge_pixels as usize) {
        for block_x in (0..image.width).step_by(merge_pixels as usize) {
            for offset_y in (0..config.merge).map(|index| index * config.patch) {
                for offset_x in (0..config.merge).map(|index| index * config.patch) {
                    let (y, x) = (block_y + offset_y, block_x + offset_x);
                    for channel in 0..3usize {
                        for _ in 0..config.temporal {
                            for py in 0..config.patch {
                                for px in 0..config.patch {
                                    let byte = image.rgb
                                        [((y + py) * image.width + x + px) as usize * 3 + channel];
                                    output.push((byte as f32 / 255.0 - 0.5) / 0.5);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    output
}

fn position_embeddings(grid_h: i32, grid_w: i32) -> Vec<(f32, f32)> {
    let mut positions = Vec::new();
    for y in 0..grid_h {
        for x in 0..grid_w {
            positions.push((y as f32, x as f32));
        }
    }
    positions
}

fn learned_positions(
    weights: &MlxWeights,
    config: &Qwen35VisionConfig,
    grids: &[(i32, i32, i32)],
    stream: &Stream,
) -> Result<Array> {
    let table = weights.tensor("model.visual.pos_embed.weight")?;
    let side = (config.position_embeddings as f64).sqrt() as usize;
    if side * side != config.position_embeddings as usize
        || table.shape() != vec![config.position_embeddings as i32, config.hidden]
    {
        return Err(Error::new(
            "Qwen3.5 vision",
            "learned position table does not match config.json",
        ));
    }
    let table = table.to_vec_f32(stream)?;
    let mut output = Vec::new();
    for (_, grid_h, grid_w) in grids {
        for block_y in (0..*grid_h).step_by(config.merge as usize) {
            for block_x in (0..*grid_w).step_by(config.merge as usize) {
                for offset_y in 0..config.merge {
                    for offset_x in 0..config.merge {
                        let (y, x) = (block_y + offset_y as i32, block_x + offset_x as i32);
                        let sy = if *grid_h == 1 {
                            0.0
                        } else {
                            y as f32 * (side - 1) as f32 / (*grid_h - 1) as f32
                        };
                        let sx = if *grid_w == 1 {
                            0.0
                        } else {
                            x as f32 * (side - 1) as f32 / (*grid_w - 1) as f32
                        };
                        let y0 = sy.floor() as usize;
                        let x0 = sx.floor() as usize;
                        let y1 = (y0 + 1).min(side - 1);
                        let x1 = (x0 + 1).min(side - 1);
                        let dy = sy - y0 as f32;
                        let dx = sx - x0 as f32;
                        for channel in 0..config.hidden as usize {
                            let top = table[(y0 * side + x0) * config.hidden as usize + channel]
                                * (1.0 - dx)
                                + table[(y0 * side + x1) * config.hidden as usize + channel] * dx;
                            let bottom = table[(y1 * side + x0) * config.hidden as usize + channel]
                                * (1.0 - dx)
                                + table[(y1 * side + x1) * config.hidden as usize + channel] * dx;
                            output.push(top * (1.0 - dy) + bottom * dy);
                        }
                    }
                }
            }
        }
    }
    Array::from_f32_slice(
        &output,
        &[
            (output.len() / config.hidden as usize) as i32,
            config.hidden,
        ],
    )
}

fn rotary(
    config: &Qwen35VisionConfig,
    grids: &[(i32, i32, i32)],
    stream: &Stream,
) -> Result<(Array, Array)> {
    let head = config.head();
    let frequencies = (head / 4) as usize;
    let mut angles = Vec::new();
    for (_, grid_h, grid_w) in grids {
        for block_y in (0..*grid_h).step_by(config.merge as usize) {
            for block_x in (0..*grid_w).step_by(config.merge as usize) {
                for offset_y in 0..config.merge {
                    for offset_x in 0..config.merge {
                        let (y, x) = (block_y + offset_y as i32, block_x + offset_x as i32);
                        for axis in [y as f32, x as f32] {
                            for index in 0..frequencies {
                                angles
                                    .push(axis / 10000f32.powf(index as f32 / frequencies as f32));
                            }
                        }
                    }
                }
            }
        }
    }
    let count = angles.len() / (head / 2) as usize;
    let values = Array::from_f32_slice(&angles, &[count as i32, head / 2])?;
    let values = Array::concatenate_axis(&[values.clone(), values], -1, stream)?;
    Ok((values.cos(stream)?, values.sin(stream)?))
}

fn block(
    weights: &MlxWeights,
    config: &Qwen35VisionConfig,
    layer: u32,
    input: &Array,
    bounds: &[(usize, usize)],
    cos: &Array,
    sin: &Array,
    stream: &Stream,
) -> Result<Array> {
    let prefix = format!("model.visual.blocks.{layer}");
    let normed = layer_norm(weights, &format!("{prefix}.norm1"), input, stream)?;
    let qkv = linear(weights, &format!("{prefix}.attn.qkv"), &normed, stream)?
        .reshape(&[input.shape()[0], 3, config.heads, config.head()], stream)?
        .transpose_axes(&[1, 0, 2, 3], stream)?;
    let qkv = qkv.split_sections(&[1, 2], 0, stream)?;
    let q = apply_rope(config, &qkv[0].squeeze_axis(0, stream)?, cos, sin, stream)?;
    let k = apply_rope(config, &qkv[1].squeeze_axis(0, stream)?, cos, sin, stream)?;
    let v = qkv[2].squeeze_axis(0, stream)?;
    let mut attended = Vec::new();
    for (start, end) in bounds {
        let slice = |value: &Array| {
            value
                .slice(
                    &[*start as i32, 0, 0],
                    &[*end as i32, config.heads, config.head()],
                    &[1, 1, 1],
                    stream,
                )?
                .transpose_axes(&[1, 0, 2], stream)?
                .expand_dims(0, stream)
        };
        let (q, k, v) = (slice(&q)?, slice(&k)?, slice(&v)?);
        attended.push(
            Array::scaled_dot_product_attention(
                &q,
                &k,
                &v,
                1.0 / (config.head() as f32).sqrt(),
                "",
                None,
                stream,
            )?
            .squeeze_axis(0, stream)?
            .transpose_axes(&[1, 0, 2], stream)?
            .reshape(&[(end - start) as i32, config.hidden], stream)?,
        );
    }
    let attended = Array::concatenate_axis(&attended, 0, stream)?;
    let attended = linear(weights, &format!("{prefix}.attn.proj"), &attended, stream)?;
    let hidden = Array::add(input, &attended, stream)?;
    let normed = layer_norm(weights, &format!("{prefix}.norm2"), &hidden, stream)?;
    let mlp = linear(
        weights,
        &format!("{prefix}.mlp.linear_fc1"),
        &normed,
        stream,
    )?;
    let mlp = linear(
        weights,
        &format!("{prefix}.mlp.linear_fc2"),
        &gelu_tanh(&mlp, stream)?,
        stream,
    )?;
    Array::add(&hidden, &mlp, stream)
}

fn apply_rope(
    config: &Qwen35VisionConfig,
    input: &Array,
    cos: &Array,
    sin: &Array,
    stream: &Stream,
) -> Result<Array> {
    let cos = cos.expand_dims(1, stream)?;
    let sin = sin.expand_dims(1, stream)?;
    let parts = input.split_sections(&[config.head() / 2], -1, stream)?;
    let rotated =
        Array::concatenate_axis(&[parts[1].negative(stream)?, parts[0].clone()], -1, stream)?;
    Array::add(
        &Array::multiply(input, &cos, stream)?,
        &Array::multiply(&rotated, &sin, stream)?,
        stream,
    )
}

fn merge(
    weights: &MlxWeights,
    config: &Qwen35VisionConfig,
    input: &Array,
    grid_h: i32,
    grid_w: i32,
    stream: &Stream,
) -> Result<Array> {
    if grid_h % config.merge as i32 != 0 || grid_w % config.merge as i32 != 0 {
        return Err(Error::new(
            "Qwen3.5 vision",
            "spatial merge grid must be even",
        ));
    }
    let norm = layer_norm(weights, "model.visual.merger.norm", input, stream)?;
    let mut parts = Vec::new();
    for y in (0..grid_h).step_by(config.merge as usize) {
        for x in (0..grid_w).step_by(config.merge as usize) {
            let mut group = Vec::new();
            for dy in 0..config.merge {
                for dx in 0..config.merge {
                    let index = (y + dy as i32) * grid_w + x + dx as i32;
                    group.push(norm.slice(
                        &[index, 0],
                        &[index + 1, config.hidden],
                        &[1, 1],
                        stream,
                    )?);
                }
            }
            parts.push(Array::concatenate_axis(&group, 1, stream)?);
        }
    }
    let merged = Array::concatenate_axis(&parts, 0, stream)?;
    let hidden = linear(weights, "model.visual.merger.linear_fc1", &merged, stream)?;
    let hidden = gelu_exact(&hidden, stream)?;
    let output = linear(weights, "model.visual.merger.linear_fc2", &hidden, stream)?;
    if output.shape()[1] != config.output {
        return Err(Error::new(
            "Qwen3.5 vision",
            "vision merger output width mismatch",
        ));
    }
    Ok(output)
}

fn layer_norm(weights: &MlxWeights, prefix: &str, input: &Array, stream: &Stream) -> Result<Array> {
    let output = input
        .astype(Dtype::Float32, stream)?
        .layer_norm(1e-6, stream)?;
    let output = Array::multiply(
        &output,
        &weights
            .tensor(&format!("{prefix}.weight"))?
            .astype(Dtype::Float32, stream)?,
        stream,
    )?;
    Array::add(
        &output,
        &weights
            .tensor(&format!("{prefix}.bias"))?
            .astype(Dtype::Float32, stream)?,
        stream,
    )?
    .astype(input.dtype(), stream)
}

fn linear(weights: &MlxWeights, prefix: &str, input: &Array, stream: &Stream) -> Result<Array> {
    let bias = weights.tensor(&format!("{prefix}.bias")).ok();
    weights
        .linear(&format!("{prefix}.weight"))?
        .apply(input, bias, stream)
}

fn gelu_tanh(input: &Array, stream: &Stream) -> Result<Array> {
    let cube = Array::power(input, &Array::scalar_f32(3.0)?, stream)?;
    let inner = Array::multiply(
        &Array::add(
            input,
            &Array::multiply(&cube, &Array::scalar_f32(0.044715)?, stream)?,
            stream,
        )?,
        &Array::scalar_f32((2.0 / std::f32::consts::PI).sqrt())?,
        stream,
    )?;
    let factor = Array::multiply(
        &Array::add(&Array::scalar_f32(1.0)?, &inner.tanh(stream)?, stream)?,
        &Array::scalar_f32(0.5)?,
        stream,
    )?;
    Array::multiply(input, &factor, stream)
}

fn gelu_exact(input: &Array, stream: &Stream) -> Result<Array> {
    let erf =
        Array::divide(input, &Array::scalar_f32(std::f32::consts::SQRT_2)?, stream)?.erf(stream)?;
    Array::multiply(
        input,
        &Array::multiply(
            &Array::add(&Array::scalar_f32(1.0)?, &erf, stream)?,
            &Array::scalar_f32(0.5)?,
            stream,
        )?,
        stream,
    )
}
