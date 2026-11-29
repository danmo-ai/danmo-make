use std::path::{Path, PathBuf};

use danmo_mlx::{AffineQuantization, Array, Dtype, Error, Result, Stream};
use serde_json::Value;

use super::bundle::LAYERS;
use super::layout::{IMAGE_TAG, TEXT_TAG};
use crate::common::qwen3vl::{
    causal_padding_mask, position_embeddings_mrope, text_layer_forward_standard, Qwen3VlTextConfig,
};
use crate::common::qwen3vl_vision::{VisionConfig, VisionInput, VisionTower};
use crate::weights::{load_mlx_file, MlxWeights, WeightDtype};

pub const IMAGE_PAD: i32 = 151655;
pub const VISION_START: i32 = 151652;
pub const VISION_END: i32 = 151653;
const MAX_TOKENS: usize = 4096;
const TEXT_CONFIG: Qwen3VlTextConfig = Qwen3VlTextConfig {
    vocab: 151_936,
    hidden: 5120,
    layers: 50,
    heads: 64,
    kv_heads: 8,
    head: 128,
    intermediate: 25_600,
    theta: 5_000_000.0,
    mrope: [24, 20, 20],
};
const VISION_CONFIG: VisionConfig = VisionConfig {
    hidden: 1152,
    heads: 16,
    layers: 27,
    output: 5120,
    patch: 16,
    temporal: 2,
    merge: 2,
    position_side: 48,
    deepstack: [8, 16, 24],
};

pub struct Conditioning {
    pub ids: Vec<i32>,
    pub tags: Vec<usize>,
    pub hidden: Array,
}

pub struct Conditioner {
    root: PathBuf,
    quantization: Option<AffineQuantization>,
    tokenizer: Value,
}

impl Conditioner {
    pub fn load(
        root: &Path,
        tokenizer_path: &Path,
        quantization: Option<AffineQuantization>,
    ) -> Result<Self> {
        let text = std::fs::read_to_string(tokenizer_path).map_err(|error| {
            Error::new(
                "MiniMax H3 Image tokenizer",
                format!("{}: {error}", tokenizer_path.display()),
            )
        })?;
        let tokenizer = crate::common::qwen3::parse_tokenizer_json(&text)
            .map_err(|error| Error::new("MiniMax H3 Image tokenizer", error.to_string()))?;
        Ok(Self {
            root: root.to_path_buf(),
            quantization,
            tokenizer,
        })
    }

    pub fn tokenize(&self, prompt: &str) -> Result<Vec<i32>> {
        if prompt.is_empty() {
            return Err(Error::new("MiniMax H3 Image tokenizer", "prompt is empty"));
        }
        let mut ids = crate::common::qwen3::tokenize_plain_parsed_with_limit(
            &self.tokenizer,
            prompt,
            TEXT_CONFIG.vocab,
            usize::MAX,
        )
        .map_err(|error| Error::new("MiniMax H3 Image tokenizer", error.to_string()))?;
        ids.truncate(MAX_TOKENS);
        if ids.is_empty() {
            return Err(Error::new(
                "MiniMax H3 Image tokenizer",
                "prompt has no tokens",
            ));
        }
        Ok(ids)
    }

    pub fn encode_create(
        &self,
        prompt: &str,
        cancel: &dyn Fn() -> bool,
        stream: &Stream,
    ) -> Result<Conditioning> {
        let ids = self.tokenize(prompt)?;
        let positions: Vec<[f32; 3]> = (0..ids.len()).map(|index| [index as f32; 3]).collect();
        let hidden = self.encode_layers(&ids, &positions, None, &[], cancel, stream)?;
        Ok(Conditioning {
            tags: vec![TEXT_TAG; ids.len()],
            ids,
            hidden,
        })
    }

    pub fn encode_edit(
        &self,
        prompt: &str,
        images: &[VisionInput],
        cancel: &dyn Fn() -> bool,
        stream: &Stream,
    ) -> Result<Conditioning> {
        if images.is_empty() || images.len() > 16 {
            return Err(Error::new(
                "MiniMax H3 Image conditioner",
                format!(
                    "editing requires 1 to 16 reference images, got {}",
                    images.len()
                ),
            ));
        }
        let visual = load_mlx_file(
            &self.root.join("visual.safetensors"),
            WeightDtype::Native,
            None,
        )?;
        let tower = VisionTower::new(visual, VISION_CONFIG)?;
        let mut ids = Vec::new();
        let mut tags = Vec::new();
        let mut grids = Vec::new();
        let mut embeds = Vec::new();
        let mut deepstack = Vec::new();
        for (index, image) in images.iter().enumerate() {
            if cancel() {
                return Err(Error::new("MiniMax H3 Image conditioner", "cancelled"));
            }
            let output = tower.encode(image, stream)?;
            let label = self.tokenize(&format!("Picture {}: ", index + 1))?;
            let count = image.grid[1] * image.grid[2] / 4;
            ids.extend(label.iter());
            tags.extend(std::iter::repeat_n(TEXT_TAG, label.len()));
            ids.push(VISION_START);
            ids.extend(std::iter::repeat_n(IMAGE_PAD, count));
            ids.push(VISION_END);
            tags.extend(std::iter::repeat_n(IMAGE_TAG, count + 2));
            grids.push(image.grid);
            embeds.push(output.embeds);
            deepstack.push(output.deepstack);
        }
        let prompt_ids = self.tokenize(prompt)?;
        ids.extend(prompt_ids.iter());
        tags.extend(std::iter::repeat_n(TEXT_TAG, prompt_ids.len()));
        let positions = edit_positions(&ids, &grids)?;
        let image_embeds = Array::concatenate_axis(&embeds, 0, stream)?;
        let deepstack: [Array; 3] = std::array::from_fn(|index| {
            let rows: Vec<Array> = deepstack.iter().map(|entry| entry[index].clone()).collect();
            Array::concatenate_axis(&rows, 0, stream).expect("concatenate DeepStack")
        });
        let hidden = self.encode_layers(
            &ids,
            &positions,
            Some((image_embeds, deepstack)),
            &ids,
            cancel,
            stream,
        )?;
        Ok(Conditioning { ids, tags, hidden })
    }

    fn encode_layers(
        &self,
        ids: &[i32],
        positions: &[[f32; 3]],
        vision: Option<(Array, [Array; 3])>,
        image_ids: &[i32],
        cancel: &dyn Fn() -> bool,
        stream: &Stream,
    ) -> Result<Array> {
        let indices = Array::from_i32_slice(ids, &[ids.len() as i32])?;
        let embedding = load_mlx_file(
            &self.root.join("embed.safetensors"),
            WeightDtype::Native,
            None,
        )?;
        let table = embedding.embedding("model.language_model.embed_tokens.weight", stream)?;
        let mut hidden = table
            .take_axis(&indices, 0, stream)?
            .reshape(&[1, ids.len() as i32, TEXT_CONFIG.hidden], stream)?
            .astype(Dtype::BFloat16, stream)?;
        let image_rows: Vec<i32> = image_ids
            .iter()
            .enumerate()
            .filter_map(|(index, id)| (*id == IMAGE_PAD).then_some(index as i32))
            .collect();
        if let Some((image_embeds, _)) = &vision {
            let scattered = scatter_rows(&hidden, &image_rows, image_embeds, stream)?;
            let mask = Array::from_f32_slice(
                &ids.iter()
                    .map(|id| if *id == IMAGE_PAD { 1.0 } else { 0.0 })
                    .collect::<Vec<f32>>(),
                &[1, ids.len() as i32, 1],
            )?;
            let inverse = Array::subtract(&Array::scalar_f32(1.0)?, &mask, stream)?;
            hidden = Array::add(
                &Array::multiply(&hidden, &inverse, stream)?,
                &Array::multiply(&scattered, &mask, stream)?,
                stream,
            )?;
        }
        let (cos, sin) = position_embeddings_mrope(TEXT_CONFIG, positions, hidden.dtype(), stream)?;
        let mask = causal_padding_mask(&vec![true; ids.len()])?;
        let prefix = "model.language_model.";
        let mut current = self.load_layer(0)?;
        for layer in 0..LAYERS {
            if cancel() {
                return Err(Error::new("MiniMax H3 Image conditioner", "cancelled"));
            }
            hidden = text_layer_forward_standard(
                &current,
                TEXT_CONFIG,
                prefix,
                layer as u32,
                &hidden,
                &mask,
                &cos,
                &sin,
                stream,
            )?;
            if let Some((_, deepstack)) = &vision {
                if layer < deepstack.len() {
                    let scattered = scatter_rows(&hidden, &image_rows, &deepstack[layer], stream)?;
                    hidden = Array::add(&hidden, &scattered, stream)?;
                }
            }
            if layer + 1 == LAYERS {
                hidden.eval()?;
                drop(current);
                break;
            }
            let next = self.load_layer(layer + 1)?;
            next.async_eval()?;
            hidden.eval()?;
            drop(current);
            current = next;
        }
        Ok(hidden)
    }

    fn load_layer(&self, layer: usize) -> Result<MlxWeights> {
        load_mlx_file(
            &self.root.join(format!("layers/{layer:02}.safetensors")),
            WeightDtype::Native,
            self.quantization,
        )
    }
}

fn scatter_rows(hidden: &Array, rows: &[i32], values: &Array, stream: &Stream) -> Result<Array> {
    let shape = hidden.shape();
    let width = shape[2];
    let indices: Vec<i32> = rows
        .iter()
        .flat_map(|row| (0..width).map(move |column| row * width + column))
        .collect();
    let indices = Array::from_i32_slice(&indices, &[indices.len() as i32])?;
    let base = hidden
        .zeros_like(stream)?
        .reshape(&[shape[0] * shape[1] * width], stream)?;
    let values = values.reshape(&[indices.shape()[0]], stream)?;
    base.scatter_add_axis(&indices, &values, 0, stream)?
        .reshape(&shape, stream)
}

fn edit_positions(ids: &[i32], grids: &[[usize; 3]]) -> Result<Vec<[f32; 3]>> {
    let mut positions = Vec::with_capacity(ids.len());
    let mut cursor = 0usize;
    let mut current = 0usize;
    let mut grid_index = 0usize;
    while cursor < ids.len() {
        let image = ids[cursor] == IMAGE_PAD;
        let mut end = cursor + 1;
        while end < ids.len() && (ids[end] == IMAGE_PAD) == image {
            end += 1;
        }
        if !image {
            for offset in 0..end - cursor {
                positions.push([(current + offset) as f32; 3]);
            }
            current += end - cursor;
        } else {
            let [_, gh, gw] = *grids.get(grid_index).ok_or_else(|| {
                Error::new("MiniMax H3 Image conditioner", "image grid is missing")
            })?;
            grid_index += 1;
            let (lh, lw) = (gh / 2, gw / 2);
            if lh * lw != end - cursor {
                return Err(Error::new(
                    "MiniMax H3 Image conditioner",
                    "image token count does not match its grid",
                ));
            }
            for y in 0..lh {
                for x in 0..lw {
                    positions.push([current as f32, (current + y) as f32, (current + x) as f32]);
                }
            }
            current += gh.max(gw) / 2;
        }
        cursor = end;
    }
    Ok(positions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scatter_writes_only_selected_rows() {
        let stream = Stream::cpu().unwrap();
        let hidden = Array::from_f32_slice(&[1.0; 6], &[1, 3, 2]).unwrap();
        let values = Array::from_f32_slice(&[8.0, 9.0], &[1, 2]).unwrap();
        let output = scatter_rows(&hidden, &[1], &values, &stream)
            .unwrap()
            .to_vec_f32(&stream)
            .unwrap();
        assert_eq!(output, [0.0, 0.0, 8.0, 9.0, 0.0, 0.0]);
    }

    #[test]
    fn edit_positions_advance_by_merged_image_extent() {
        let ids = vec![
            10,
            VISION_START,
            IMAGE_PAD,
            IMAGE_PAD,
            IMAGE_PAD,
            IMAGE_PAD,
            VISION_END,
            20,
        ];
        let positions = edit_positions(&ids, &[[1, 4, 4]]).unwrap();
        assert_eq!(positions.len(), ids.len());
        assert_eq!(positions[0], [0.0; 3]);
        assert_eq!(positions[2], [2.0, 2.0, 2.0]);
        assert_eq!(positions[3], [2.0, 2.0, 3.0]);
        assert_eq!(positions[4], [2.0, 3.0, 2.0]);
        assert_eq!(positions[5], [2.0, 3.0, 3.0]);
        assert_eq!(positions[7], [5.0; 3]);
    }
}
