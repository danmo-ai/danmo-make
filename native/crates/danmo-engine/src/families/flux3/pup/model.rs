use std::collections::HashSet;

use super::PolicyImage;
use crate::common::qwen35::{model, Qwen35Config};
use crate::contract::ExecutionContext;
use crate::weights::MlxWeights;
use danmo_mlx::{Result, Stream};

pub struct PromptInput {
    pub config: Qwen35Config,
    pub ids: Vec<i32>,
    pub positions: Vec<[i32; 3]>,
    pub images: Vec<PolicyImage>,
    pub presence_penalty: f32,
}

pub fn generate(
    weights: &MlxWeights,
    input: PromptInput,
    _eos: &HashSet<i32>,
    exec: &ExecutionContext,
    stream: &Stream,
) -> Result<Vec<i32>> {
    model::generate(
        weights,
        model::PromptInput {
            config: input.config,
            ids: input.ids,
            positions: input.positions,
            images: input
                .images
                .into_iter()
                .map(|image| model::Qwen35Image {
                    rgb: image.rgb,
                    width: image.width,
                    height: image.height,
                })
                .collect(),
            sampling: model::Qwen35Sampling {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                presence_penalty: input.presence_penalty,
                seed: 0,
                max_tokens: 3584,
            },
        },
        exec,
        stream,
    )
}
