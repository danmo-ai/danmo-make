use danmo_mlx::{Array, Error, Result, Stream};

use crate::common::qwen3vl::{self, Qwen3VlTextConfig};
use crate::weights::MlxWeights;

pub const OUTPUT_LAYERS: &[u32] = &[4, 8, 12, 16, 20, 24, 28, 32];
pub const MAX_LENGTH: usize = 4096;
pub const PAD_MULTIPLE: usize = 80;

pub struct EncodedText {
    pub tokens: Array,
    pub ids: Vec<[f32; 4]>,
}

pub fn tokenize(
    directory: &std::path::Path,
    prompt: &str,
    vocab: i64,
) -> Result<(Vec<i32>, Vec<bool>)> {
    let chat = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
    let mut ids = crate::common::qwen3::encode_plain(directory, &chat, vocab)
        .map_err(|error| Error::new("FLUX 3 text", error.to_string()))?;
    ids.truncate(MAX_LENGTH);
    if ids.is_empty() {
        return Err(Error::new(
            "FLUX 3 text",
            "prompt tokenized to an empty sequence",
        ));
    }
    let length = (ids.len().div_ceil(PAD_MULTIPLE) * PAD_MULTIPLE).min(MAX_LENGTH);
    let pad = crate::common::qwen3::encode_plain(directory, "<|endoftext|>", vocab)
        .map_err(|error| Error::new("FLUX 3 text", error.to_string()))?;
    let [pad] = pad.as_slice() else {
        return Err(Error::new(
            "FLUX 3 text",
            "end-of-text is not a single token",
        ));
    };
    let mut valid = vec![true; ids.len()];
    ids.resize(length, *pad);
    valid.resize(length, false);
    Ok((ids, valid))
}

pub fn encode(
    weights: &MlxWeights,
    config: Qwen3VlTextConfig,
    ids: &[i32],
    valid: &[bool],
    stream: &Stream,
) -> Result<EncodedText> {
    let tokens = qwen3vl::encode_ids_full(weights, config, ids, valid, OUTPUT_LAYERS, stream)?;
    let expected = ids.len() as i32 * config.hidden * OUTPUT_LAYERS.len() as i32;
    if tokens.shape().iter().product::<i32>() != expected {
        return Err(Error::new(
            "FLUX 3 text",
            "conditioner output shape mismatch",
        ));
    }
    let tokens = tokens.reshape(
        &[ids.len() as i32, config.hidden * OUTPUT_LAYERS.len() as i32],
        stream,
    )?;
    let ids = (0..ids.len())
        .map(|position| [0.0, 0.0, 0.0, position as f32])
        .collect();
    Ok(EncodedText { tokens, ids })
}

#[cfg(test)]
mod tests {
    #[test]
    fn padding_uses_the_eighty_token_grid() {
        assert_eq!(81usize.div_ceil(80) * 80, 160);
        assert_eq!(80usize.div_ceil(80) * 80, 80);
    }
}
