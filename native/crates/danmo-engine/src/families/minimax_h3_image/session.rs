use std::time::Instant;

use danmo_contracts::{ImageEditRequest, ImageGenerationRequest};
use danmo_mlx::{Array, Error, Result, Stream};
use serde_json::Value;

use super::bundle::Bundle;
use super::conditioner::Conditioner;
use super::dit::{rope_tables, Dit};
use super::layout::{
    canvas_size, patchify, sampling_grid, unpatchify, Layout, CHANNELS, DEFAULT_MIN_AREA,
    REFERENCE_T,
};
use super::noise::TorchGenerator;
use super::vae::{to_rgb, Vae, PIXEL_MEAN, PIXEL_STD};
use crate::common::qwen3vl_vision::{preprocess, VisionConfig};
use crate::contract::{Artifact, EngineOutput, ExecutionContext};
use crate::error::EngineError;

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

#[derive(Debug, Clone)]
pub struct CreatePrepared {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub count: u32,
    pub seed: i64,
}

#[derive(Debug, Clone)]
pub struct ReferenceImage {
    pub vae_rgb: Vec<u8>,
    pub vae_width: u32,
    pub vae_height: u32,
    pub vision_rgb: Vec<u8>,
    pub vision_width: u32,
    pub vision_height: u32,
}

#[derive(Debug, Clone)]
pub struct EditPrepared {
    pub prompt: String,
    pub source_asset_id: String,
    pub width: u32,
    pub height: u32,
    pub count: u32,
    pub seed: i64,
    pub references: Vec<ReferenceImage>,
}

#[derive(Debug, Clone)]
pub enum Prepared {
    Create(CreatePrepared),
    Edit(EditPrepared),
}

pub fn prepare_create(
    request: &ImageGenerationRequest,
) -> std::result::Result<CreatePrepared, EngineError> {
    validate_common(
        &request.prompt,
        &request.negative_prompt,
        request.steps,
        request.guidance,
        request.seed,
        request.scheduler.as_deref(),
    )?;
    if !request.adapters.is_empty() {
        return Err(EngineError::bad_request(
            "MiniMax H3 Image does not accept LoRA adapters",
        ));
    }
    if request.structural_guide.is_some() {
        return Err(EngineError::bad_request(
            "MiniMax H3 Image does not accept structural guides",
        ));
    }
    if request.use_pe == Some(true) {
        return Err(EngineError::bad_request(
            "MiniMax H3 Image prompt expansion is not built",
        ));
    }
    if !request.layout_boxes.is_empty() {
        return Err(EngineError::bad_request(
            "MiniMax H3 Image does not accept layout boxes",
        ));
    }
    let (width, height) =
        danmo_contracts::parse_size(&request.size).map_err(EngineError::InvalidRequest)?;
    Ok(CreatePrepared {
        prompt: request.prompt.clone(),
        width,
        height,
        count: request.n.clamp(1, 8),
        seed: request.seed.expect("seed was validated"),
    })
}

pub fn prepare_edit(
    request: &ImageEditRequest,
    mut references: Vec<(Vec<u8>, u32, u32)>,
    exec: &ExecutionContext,
) -> std::result::Result<EditPrepared, EngineError> {
    validate_common(
        &request.prompt,
        &request.negative_prompt,
        request.steps,
        request.guidance,
        request.seed,
        request.scheduler.as_deref(),
    )?;
    if request.operation != "rewrite" {
        return Err(EngineError::bad_request(format!(
            "MiniMax H3 Image edit operation {} is not built",
            request.operation
        )));
    }
    if request.source_asset_id.trim().is_empty() {
        return Err(EngineError::bad_request(
            "MiniMax H3 Image edit source is empty",
        ));
    }
    if request
        .mask_asset_id
        .as_deref()
        .is_some_and(|id| !id.trim().is_empty())
    {
        return Err(EngineError::bad_request(
            "MiniMax H3 Image does not support mask inpainting",
        ));
    }
    if !request.adapters.is_empty() {
        return Err(EngineError::bad_request(
            "MiniMax H3 Image does not accept LoRA adapters",
        ));
    }
    if !request.layout_boxes.is_empty() {
        return Err(EngineError::bad_request(
            "MiniMax H3 Image does not accept layout boxes",
        ));
    }
    if references.is_empty() || references.len() > 16 {
        return Err(EngineError::bad_request(format!(
            "MiniMax H3 Image accepts 1 to 16 reference images, got {}",
            references.len()
        )));
    }
    if let Some(fidelity) = request.source_fidelity {
        exec.log(
            "info",
            &format!("minimax_h3_image source_fidelity={fidelity} is ignored; edit uses reference conditioning"),
        )?;
    }
    let (source_width, source_height) = (references[0].1, references[0].2);
    let (width, height) = match request.size.as_deref() {
        Some(size) => danmo_contracts::parse_size(size).map_err(EngineError::InvalidRequest)?,
        None => (source_width, source_height),
    };
    let references = references
        .drain(..)
        .map(|(rgb, width, height)| {
            let (vae_rgb, vae_width, vae_height) =
                resize_short_edge(&rgb, width, height, 1024, 2048)?;
            let (vision_rgb, vision_width, vision_height) =
                resize_short_edge(&rgb, width, height, 1024, 1024)?;
            Ok(ReferenceImage {
                vae_rgb,
                vae_width,
                vae_height,
                vision_rgb,
                vision_width,
                vision_height,
            })
        })
        .collect::<std::result::Result<Vec<_>, EngineError>>()?;
    Ok(EditPrepared {
        prompt: request.prompt.clone(),
        source_asset_id: request.source_asset_id.clone(),
        width,
        height,
        count: request.n.clamp(1, 8),
        seed: request.seed.expect("seed was validated"),
        references,
    })
}

fn validate_common(
    prompt: &str,
    negative: &str,
    steps: Option<u32>,
    guidance: Option<f32>,
    seed: Option<i64>,
    scheduler: Option<&str>,
) -> std::result::Result<(), EngineError> {
    if prompt.trim().is_empty() {
        return Err(EngineError::bad_request("MiniMax H3 Image prompt is empty"));
    }
    if !negative.trim().is_empty() {
        return Err(EngineError::bad_request(
            "MiniMax H3 Image does not use a negative prompt",
        ));
    }
    if steps.unwrap_or(6) != 6 {
        return Err(EngineError::bad_request(
            "MiniMax H3 Image uses exactly 6 PDD steps",
        ));
    }
    if guidance.unwrap_or(1.0) != 1.0 {
        return Err(EngineError::bad_request(
            "MiniMax H3 Image fixes guidance at 1.0",
        ));
    }
    if seed.is_none() || seed.is_some_and(|value| value < 0) {
        return Err(EngineError::bad_request(
            "MiniMax H3 Image requires a non-negative seed",
        ));
    }
    if scheduler.is_some_and(|value| !value.trim().is_empty()) {
        return Err(EngineError::bad_request(
            "MiniMax H3 Image uses its published PDD schedule, not a selectable scheduler",
        ));
    }
    Ok(())
}

fn canvas(width: u32, height: u32) -> std::result::Result<super::layout::Canvas, EngineError> {
    canvas_size(width, height, DEFAULT_MIN_AREA).map_err(|error| from_mlx(error))
}

fn resize_short_edge(
    rgb: &[u8],
    width: u32,
    height: u32,
    low: u32,
    high: u32,
) -> std::result::Result<(Vec<u8>, u32, u32), EngineError> {
    let short = width.min(height);
    let scale = if short < low {
        low as f64 / short as f64
    } else if short > high {
        high as f64 / short as f64
    } else {
        1.0
    };
    let aligned = |value: u32| (((value as f64 * scale / 32.0).round() as u32) * 32).max(32);
    let (out_w, out_h) = if scale == 1.0 {
        (width, height)
    } else {
        (aligned(width), aligned(height))
    };
    if out_w == width && out_h == height {
        return Ok((rgb.to_vec(), width, height));
    }
    let resized = crate::common::image::resize_lanczos(rgb, width, height, out_w, out_h)?;
    Ok((resized, out_w, out_h))
}

pub struct PlainImage {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub canvas_width: u32,
    pub canvas_height: u32,
    pub seed: i64,
    pub latent_len: usize,
    pub conditioning_seconds: f64,
    pub denoise_seconds: f64,
    pub vae_seconds: f64,
}

pub fn execute(
    prepared: &Prepared,
    bundle: &Bundle,
    exec: &ExecutionContext,
    stream: &Stream,
) -> std::result::Result<Vec<PlainImage>, EngineError> {
    let start = Instant::now();
    exec.phase("encode")?;
    let (conditioning, layout, count, seed) = match prepared {
        Prepared::Create(request) => {
            let conditioner = Conditioner::load(
                &bundle.text(),
                &bundle.tokenizer(),
                bundle.text_quantization,
            )
            .map_err(|error| from_mlx(error))?;
            let canvas = canvas(request.width, request.height)?;
            let layout = Layout::new(
                0,
                (canvas.height / 16) as usize,
                (canvas.width / 16) as usize,
            )
            .map_err(|error| from_mlx(error))?;
            let conditioning = conditioner
                .encode_create(&request.prompt, &cancel(exec), stream)
                .map_err(|error| from_mlx(error))?;
            (conditioning, layout, request.count, request.seed)
        }
        Prepared::Edit(request) => {
            let conditioner = Conditioner::load(
                &bundle.text(),
                &bundle.tokenizer(),
                bundle.text_quantization,
            )
            .map_err(|error| from_mlx(error))?;
            let canvas = canvas(request.width, request.height)?;
            let inputs = request
                .references
                .iter()
                .map(|image| {
                    preprocess(
                        &image.vision_rgb,
                        image.vision_width as usize,
                        image.vision_height as usize,
                        VISION_CONFIG,
                    )
                })
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|error| from_mlx(error))?;
            let conditioning = conditioner
                .encode_edit(&request.prompt, &inputs, &cancel(exec), stream)
                .map_err(|error| from_mlx(error))?;
            (
                conditioning,
                Layout::new(
                    0,
                    (canvas.height / 16) as usize,
                    (canvas.width / 16) as usize,
                )
                .map_err(|error| from_mlx(error))?,
                request.count,
                request.seed,
            )
        }
    };
    let mut layout = layout;
    layout.n_text = conditioning.ids.len();
    layout.text_tags = conditioning.tags.clone();
    if layout.text_tags.len() != layout.n_text {
        return Err(EngineError::message(
            "MiniMax H3 Image text tag length mismatch",
        ));
    }
    danmo_mlx::clear_cache().map_err(|error| from_mlx(error))?;
    let conditioning_seconds = start.elapsed().as_secs_f64();
    let dit = Dit::load(&bundle.dit(), bundle.dit_quantization).map_err(|error| from_mlx(error))?;
    let text = dit
        .embed_text(&conditioning.hidden, stream)
        .map_err(|error| from_mlx(error))?;
    drop(conditioning);
    danmo_mlx::clear_cache().map_err(|error| from_mlx(error))?;
    let reference_timestep = dit.t_index(REFERENCE_T).map_err(|error| from_mlx(error))?;
    let (_, sigmas) = sampling_grid();
    let mut images = Vec::with_capacity(count as usize);
    for index in 0..count {
        exec.check_cancelled()?;
        let item_seed = seed + index as i64;
        let mut generator = TorchGenerator::new(item_seed);
        let canvas = match prepared {
            Prepared::Create(request) => canvas(request.width, request.height)?,
            Prepared::Edit(request) => canvas(request.width, request.height)?,
        };
        layout.reference_grids.clear();
        let mut rows = match prepared {
            Prepared::Create(_) => {
                let noise = generator
                    .randn(CHANNELS * layout.latent_h * layout.latent_w)
                    .map_err(|error| from_mlx(error))?;
                patchify(&noise, CHANNELS, layout.latent_h, layout.latent_w)
                    .map_err(|error| from_mlx(error))?
            }
            Prepared::Edit(request) => {
                let vae = Vae::load(&bundle.vae(), &bundle.vae_config())
                    .map_err(|error| from_mlx(error))?;
                let (mean, std) = vae.normalization().map_err(|error| from_mlx(error))?;
                let mut normalized_references = Vec::new();
                for reference in &request.references {
                    let moments =
                        image_moments(&vae, reference, stream).map_err(|error| from_mlx(error))?;
                    let values = moments
                        .to_vec_f32(stream)
                        .map_err(|error| from_mlx(error))?;
                    let (latent_h, latent_w) = (
                        (reference.vae_height / 16) as usize,
                        (reference.vae_width / 16) as usize,
                    );
                    let count = CHANNELS * latent_h * latent_w;
                    let posterior = generator.randn(count).map_err(|error| from_mlx(error))?;
                    let sampled: Vec<f32> = (0..count)
                        .map(|position| {
                            let mean_value = values[position];
                            let logvar = values[count + position].clamp(-30.0, 20.0);
                            mean_value + (0.5 * logvar).exp() * posterior[position]
                        })
                        .collect();
                    let sampled = Array::from_f32_slice(&sampled, &[count as i32])
                        .map_err(|error| from_mlx(error))?
                        .astype(danmo_mlx::Dtype::Float16, stream)
                        .map_err(|error| from_mlx(error))?
                        .astype(danmo_mlx::Dtype::Float32, stream)
                        .map_err(|error| from_mlx(error))?
                        .to_vec_f32(stream)
                        .map_err(|error| from_mlx(error))?;
                    let normalized: Vec<f32> = sampled
                        .into_iter()
                        .enumerate()
                        .map(|(position, sample)| {
                            let channel = position / (latent_h * latent_w);
                            (sample - mean[channel]) / std[channel]
                        })
                        .collect();
                    normalized_references.push((normalized, latent_h, latent_w));
                    layout.reference_grids.push((latent_h, latent_w));
                }
                drop(vae);
                danmo_mlx::clear_cache().map_err(|error| from_mlx(error))?;
                let target = generator
                    .randn(CHANNELS * layout.latent_h * layout.latent_w)
                    .map_err(|error| from_mlx(error))?;
                let mut reference_rows = Vec::new();
                for (normalized, latent_h, latent_w) in normalized_references {
                    let noise = generator
                        .randn(normalized.len())
                        .map_err(|error| from_mlx(error))?;
                    let noised: Vec<f32> = normalized
                        .iter()
                        .zip(&noise)
                        .map(|(clean, noise)| REFERENCE_T * clean + (1.0 - REFERENCE_T) * noise)
                        .collect();
                    reference_rows.extend(
                        patchify(&noised, CHANNELS, latent_h, latent_w)
                            .map_err(|error| from_mlx(error))?,
                    );
                }
                reference_rows.extend(
                    patchify(&target, CHANNELS, layout.latent_h, layout.latent_w)
                        .map_err(|error| from_mlx(error))?,
                );
                reference_rows
            }
        };
        let n_reference_rows = layout.n_reference_rows();
        let rope = rope_tables(&layout.position_ids(), danmo_mlx::Dtype::BFloat16, stream)
            .map_err(|error| from_mlx(error))?;
        let denoise_start = Instant::now();
        for step in 0..6 {
            let timestep = 1.0 - sigmas[step];
            let step_timestep = dit.t_index(timestep).map_err(|error| from_mlx(error))?;
            let runs = layout.runs(step_timestep, reference_timestep);
            let mut latent = Array::from_f32_slice(&rows, &[rows.len() as i32 / 96, 96])
                .map_err(|error| from_mlx(error))?;
            let velocity = dit
                .forward(
                    &latent,
                    &text,
                    &runs,
                    &rope,
                    step,
                    layout.target_start(),
                    layout.len(),
                    &cancel(exec),
                    stream,
                )
                .map_err(|error| from_mlx(error))?;
            let target = latent
                .slice(
                    &[n_reference_rows as i32, 0],
                    &[latent.shape()[0], 96],
                    &[1, 1],
                    stream,
                )
                .map_err(|error| from_mlx(error))?;
            let dsigma = sigmas[step] - sigmas[step + 1];
            let scale = Array::scalar_f32(dsigma).map_err(|error| from_mlx(error))?;
            let updated = Array::add(
                &target,
                &Array::multiply(&velocity, &scale, stream).map_err(|error| from_mlx(error))?,
                stream,
            )
            .map_err(|error| from_mlx(error))?;
            let prefix = if n_reference_rows == 0 {
                Vec::new()
            } else {
                vec![latent
                    .slice(&[0, 0], &[n_reference_rows as i32, 96], &[1, 1], stream)
                    .map_err(|error| from_mlx(error))?]
            };
            latent = Array::concatenate_axis(&[prefix, vec![updated]].concat(), 0, stream)
                .map_err(|error| from_mlx(error))?;
            latent.eval().map_err(|error| from_mlx(error))?;
            rows = latent.to_vec_f32(stream).map_err(|error| from_mlx(error))?;
            exec.progress("denoise", (step + 1) as u32, 6)?;
        }
        let denoise_seconds = denoise_start.elapsed().as_secs_f64();
        exec.phase("decode")?;
        let vae_start = Instant::now();
        let target_rows = rows[n_reference_rows * 96..].to_vec();
        let latents = unpatchify(&target_rows, CHANNELS, layout.latent_h, layout.latent_w)
            .map_err(|error| from_mlx(error))?;
        log_latent_stats(exec, &latents, layout.latent_h, layout.latent_w)?;
        let latents = Array::from_f32_slice(
            &latents,
            &[
                1,
                CHANNELS as i32,
                layout.latent_h as i32,
                layout.latent_w as i32,
            ],
        )
        .map_err(|error| from_mlx(error))?;
        let vae =
            Vae::load(&bundle.vae(), &bundle.vae_config()).map_err(|error| from_mlx(error))?;
        let pixels = vae
            .decode(&latents, stream)
            .map_err(|error| from_mlx(error))?;
        let (mut rgb, mut width, mut height) =
            to_rgb(&pixels, stream).map_err(|error| from_mlx(error))?;
        drop(vae);
        danmo_mlx::clear_cache().map_err(|error| from_mlx(error))?;
        if width != canvas.requested_width || height != canvas.requested_height {
            rgb = crate::common::image::resize_lanczos(
                &rgb,
                width,
                height,
                canvas.requested_width,
                canvas.requested_height,
            )?;
            width = canvas.requested_width;
            height = canvas.requested_height;
        }
        images.push(PlainImage {
            rgb,
            width,
            height,
            canvas_width: canvas.width,
            canvas_height: canvas.height,
            seed: item_seed,
            latent_len: target_rows.len(),
            conditioning_seconds,
            denoise_seconds,
            vae_seconds: vae_start.elapsed().as_secs_f64(),
        });
    }
    Ok(images)
}

/// Log the decoded latent's per-channel scale. The VAE multiplies by
/// `latents_std` before decoding, so a sampler that produces a much flatter
/// latent than the encoder does shows up here as a washed-out image.
fn log_latent_stats(
    exec: &ExecutionContext,
    latents: &[f32],
    latent_h: usize,
    latent_w: usize,
) -> std::result::Result<(), EngineError> {
    let plane = latent_h * latent_w;
    if plane == 0 {
        return Ok(());
    }
    let mut means = Vec::new();
    let mut stds = Vec::new();
    for channel in 0..CHANNELS {
        let slice = &latents[channel * plane..(channel + 1) * plane];
        let mean = slice.iter().sum::<f32>() / plane as f32;
        let variance = slice
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f32>()
            / plane as f32;
        means.push(mean);
        stds.push(variance.sqrt());
    }
    let average = |values: &[f32]| values.iter().sum::<f32>() / values.len() as f32;
    exec.log(
        "info",
        &format!(
            "minimax_h3_image latent {latent_w}x{latent_h}: per-channel std mean={:.3} min={:.3} max={:.3}, |mean| average={:.3}",
            average(&stds),
            stds.iter().cloned().fold(f32::INFINITY, f32::min),
            stds.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
            average(&means.iter().map(|value| value.abs()).collect::<Vec<_>>()),
        ),
    )
}

fn image_moments(vae: &Vae, reference: &ReferenceImage, stream: &Stream) -> Result<Array> {
    let (width, height) = (reference.vae_width as usize, reference.vae_height as usize);
    let plane = width * height;
    let mut pixels = vec![0.0; plane * 3];
    for y in 0..height {
        for x in 0..width {
            for channel in 0..3 {
                pixels[channel * plane + y * width + x] =
                    (reference.vae_rgb[(y * width + x) * 3 + channel] as f32 / 255.0
                        - PIXEL_MEAN[channel])
                        / PIXEL_STD[channel];
            }
        }
    }
    let pixels = Array::from_f32_slice(&pixels, &[1, 3, height as i32, width as i32])?;
    vae.encode_moments(&pixels, stream)
}

fn cancel(exec: &ExecutionContext) -> impl Fn() -> bool + '_ {
    move || exec.cancellation.is_cancelled()
}

fn from_mlx(error: Error) -> EngineError {
    let message = error.to_string();
    if message.contains("cancelled") {
        EngineError::Cancelled
    } else {
        EngineError::message(message)
    }
}

pub fn output(prepared: &Prepared, images: Vec<PlainImage>, metadata: Value) -> EngineOutput {
    let mut output = EngineOutput {
        steps: 6,
        graph_computes: 6 * images.len() as u32,
        ..EngineOutput::default()
    };
    let mut items = Vec::new();
    for image in images {
        output.width = Some(image.width);
        output.height = Some(image.height);
        output.latent_len = image.latent_len;
        let item = serde_json::json!({
            "seed": image.seed,
            "width": image.width,
            "height": image.height,
            "canvas_width": image.canvas_width,
            "canvas_height": image.canvas_height,
            "conditioning_seconds": image.conditioning_seconds,
            "denoise_seconds": image.denoise_seconds,
            "vae_seconds": image.vae_seconds,
        });
        items.push(item.clone());
        let mut artifact = Artifact::png(
            crate::common::png::encode_rgb(image.width, image.height, &image.rgb),
            image.width as i64,
            image.height as i64,
            item,
        );
        if let Prepared::Edit(request) = prepared {
            artifact.source_action = "edit".into();
            artifact.parent_asset_id = Some(request.source_asset_id.clone());
            artifact.relation_type = Some("edit".into());
        }
        output.artifacts.push(artifact);
    }
    output.metadata = serde_json::json!({
        "sampler": "minimax_h3_image_pdd",
        "steps": 6,
        "guidance": 1.0,
        "items": items,
        "request_metadata": metadata,
    });
    output
}
