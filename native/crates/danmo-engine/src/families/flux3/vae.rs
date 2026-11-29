use std::collections::BTreeMap;

use danmo_mlx::{Array, Dtype, Error, Result, Stream};

use crate::common::vae::VaeSpec;
use crate::weights::{MlxWeights, WeightDtype};

const BN_EPS: f32 = 1e-4;

pub fn load(directory: &std::path::Path) -> Result<MlxWeights> {
    let weights = crate::weights::load_mlx_directory(directory, WeightDtype::Native, None)?;
    let mut names = BTreeMap::new();
    for name in weights.names() {
        names.insert(name.to_string(), normalize_key(name));
    }
    crate::common::vae::mlx::load_from_weights(weights.rename(&names)?)
}

fn normalize_key(name: &str) -> String {
    name.replace("encoder.down.", "encoder.down_blocks.")
        .replace("decoder.up.", "decoder.up_blocks.")
        .replace(".block.", ".resnets.")
        .replace(".downsample.", ".downsamplers.0.")
        .replace(".upsample.", ".upsamplers.0.")
        .replace("mid.block_1", "mid_block.resnets.0")
        .replace("mid.block_2", "mid_block.resnets.1")
        .replace("mid.attn_1", "mid_block.attentions.0")
        .replace("encoder.norm_out", "encoder.conv_norm_out")
        .replace("decoder.norm_out", "decoder.conv_norm_out")
}

fn encoder_spec() -> VaeSpec {
    VaeSpec {
        latent_channels: 32,
        block_out: vec![128, 256, 512, 512],
        resnets: 2,
        groups: 32,
        scaling: 1.0,
        shift: 0.0,
        attention: true,
    }
}

fn decoder_spec() -> VaeSpec {
    VaeSpec {
        resnets: 3,
        ..encoder_spec()
    }
}

pub fn encode(
    weights: &MlxWeights,
    planar: &[f32],
    width: u32,
    height: u32,
    stream: &Stream,
) -> Result<(Vec<f32>, i32, i32)> {
    if width % 16 != 0 || height % 16 != 0 {
        return Err(Error::new(
            "FLUX 3 VAE",
            "reference dimensions must be divisible by 16",
        ));
    }
    let image = Array::from_f32_slice(planar, &[1, 3, height as i32, width as i32])?
        .astype(Dtype::BFloat16, stream)?;
    let encoded = crate::common::vae::mlx::conv_out(weights, &encoder_spec(), &image, stream)?;
    let conv = encoded.to_vec_f32(stream)?;
    let shape = encoded.shape();
    let (latent_h, latent_w) = (shape[2], shape[3]);
    let quant = weights.tensor("quant_conv.weight")?;
    let quant = if quant.shape().len() == 4 {
        quant.reshape(&[64, 64], stream)?
    } else {
        quant.clone()
    };
    let quant = quant.to_vec_f32(stream)?;
    let bias = weights.tensor("quant_conv.bias")?.to_vec_f32(stream)?;
    let mean = weights.tensor("bn.running_mean")?.to_vec_f32(stream)?;
    let var = weights.tensor("bn.running_var")?.to_vec_f32(stream)?;
    let packed = pack(&conv, latent_w, latent_h, &quant, &bias, &mean, &var)?;
    Ok((packed, latent_w / 2, latent_h / 2))
}

fn pack(
    conv: &[f32],
    width: i32,
    height: i32,
    quant: &[f32],
    bias: &[f32],
    mean: &[f32],
    var: &[f32],
) -> Result<Vec<f32>> {
    let plane = (width * height) as usize;
    if conv.len() != plane * 64
        || quant.len() != 4096
        || bias.len() != 64
        || mean.len() != 128
        || var.len() != 128
    {
        return Err(Error::new(
            "FLUX 3 VAE",
            "encoder or batch-norm tensor shape mismatch",
        ));
    }
    let (grid_w, grid_h) = (width / 2, height / 2);
    let mut out = vec![0f32; (grid_w * grid_h * 128) as usize];
    for y in 0..height {
        for x in 0..width {
            for channel in 0..32usize {
                let mut value = bias[channel];
                for input in 0..64usize {
                    value += conv[(y * width + x) as usize + input * plane]
                        * quant[channel * 64 + input];
                }
                let packed_channel = channel * 4 + (y % 2) as usize * 2 + (x % 2) as usize;
                let index = ((y / 2 * grid_w + x / 2) * 128) as usize + packed_channel;
                let normalized =
                    (value - mean[packed_channel]) / (var[packed_channel] + BN_EPS).sqrt();
                if !normalized.is_finite() {
                    return Err(Error::new(
                        "FLUX 3 VAE",
                        "reference encode produced a non-finite latent",
                    ));
                }
                out[index] = normalized;
            }
        }
    }
    Ok(out)
}

pub fn decode(
    weights: &MlxWeights,
    tokens: &Array,
    grid_w: i32,
    grid_h: i32,
    stream: &Stream,
) -> Result<Array> {
    let values = tokens.to_vec_f32(stream)?;
    let mean = weights.tensor("bn.running_mean")?.to_vec_f32(stream)?;
    let var = weights.tensor("bn.running_var")?.to_vec_f32(stream)?;
    let weight = weights.tensor("post_quant_conv.weight")?;
    let weight = if weight.shape().len() == 4 {
        weight.reshape(&[32, 32], stream)?
    } else {
        weight.clone()
    };
    let weight = weight.to_vec_f32(stream)?;
    let bias = weights.tensor("post_quant_conv.bias")?.to_vec_f32(stream)?;
    let unpacked = unpack(&values, grid_w, grid_h, &mean, &var, &weight, &bias)?;
    let latent = Array::from_f32_slice(&unpacked, &[1, 32, grid_h * 2, grid_w * 2])?
        .astype(Dtype::BFloat16, stream)?;
    crate::common::vae::mlx::decode(weights, &decoder_spec(), &latent, stream)
}

fn unpack(
    tokens: &[f32],
    width: i32,
    height: i32,
    mean: &[f32],
    var: &[f32],
    weight: &[f32],
    bias: &[f32],
) -> Result<Vec<f32>> {
    if tokens.len() != (width * height * 128) as usize || weight.len() != 1024 || bias.len() != 32 {
        return Err(Error::new("FLUX 3 VAE", "decoder latent shape mismatch"));
    }
    let (out_w, out_h) = (width * 2, height * 2);
    let plane = (out_w * out_h) as usize;
    let mut out = vec![0f32; plane * 32];
    for y in 0..height {
        for x in 0..width {
            for channel in 0..32usize {
                for phase_y in 0..2i32 {
                    for phase_x in 0..2i32 {
                        let packed_channel = channel * 4 + phase_y as usize * 2 + phase_x as usize;
                        let token = (y * width + x) as usize;
                        let value = tokens[token * 128 + packed_channel];
                        let value =
                            value * (var[packed_channel] + BN_EPS).sqrt() + mean[packed_channel];
                        let index = ((y * 2 + phase_y) * out_w + x * 2 + phase_x) as usize;
                        out[index + channel * plane] = value;
                    }
                }
            }
        }
    }
    let mut projected = vec![0f32; out.len()];
    for index in 0..plane {
        for output in 0..32usize {
            let mut value = bias[output];
            for input in 0..32usize {
                value += out[index + input * plane] * weight[input + output * 32];
            }
            projected[index + output * plane] = value;
        }
    }
    Ok(projected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bfl_autoencoder_names_match_the_shared_vae_contract() {
        assert_eq!(
            normalize_key("encoder.down.0.block.1.norm1.weight"),
            "encoder.down_blocks.0.resnets.1.norm1.weight"
        );
        assert_eq!(
            normalize_key("decoder.up.2.upsample.conv.weight"),
            "decoder.up_blocks.2.upsamplers.0.conv.weight"
        );
        assert_eq!(
            normalize_key("encoder.mid.attn_1.q.weight"),
            "encoder.mid_block.attentions.0.q.weight"
        );
    }
}
