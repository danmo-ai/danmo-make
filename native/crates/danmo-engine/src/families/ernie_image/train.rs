use std::path::{Path, PathBuf};

use danmo_contracts::{
    effective_lora_train_preset, merge_lora_train_request, resolve_lora_train_preset,
    LoraTrainingRequest, LoraTrainingResult,
};

use super::mlx::{self, config::ErnieConfig, config::MistralConfig, tokenizer::ErnieTokenizer};
use crate::error::EngineError;
use crate::train::{TrainEvent, TrainProgress};

pub fn run_ernie_image_full_training(
    request: &LoraTrainingRequest,
    bundle: &Path,
    pairs: &[(PathBuf, String)],
    resume_adapter: Option<&Path>,
    work_dir: &Path,
    progress: TrainProgress,
) -> Result<LoraTrainingResult, EngineError> {
    let mid = request
        .base_model
        .split(':')
        .next()
        .unwrap_or(&request.base_model)
        .trim();
    if mid != "ernie-image" {
        return Err(EngineError::message(format!(
            "ERNIE LoRA training follows DiffSynth and supports only ernie-image SFT, got {mid:?}; ERNIE-Image-Turbo has no official LoRA training recipe"
        )));
    }
    if pairs.is_empty() {
        return Err(EngineError::message("training dataset is empty"));
    }
    if request.seed.is_some_and(|seed| seed < 0) {
        return Err(EngineError::message("training seed must be non-negative"));
    }
    let preset = resolve_lora_train_preset(&request.preset, &request.base_model)
        .map_err(EngineError::message)?;
    let mut preset = merge_lora_train_request(request, preset).map_err(EngineError::message)?;
    if preset.grad_accumulate != 1 {
        return Err(EngineError::message(format!(
            "grad_accumulate {} is not wired; set the recipe to 1",
            preset.grad_accumulate
        )));
    }
    match request.face_crop.as_deref().map(str::trim) {
        None | Some("") | Some("off") => {}
        Some("auto") => progress(TrainEvent::Phase(
            "face_crop=auto: face detection is not wired; using center crop".into(),
        )),
        Some("on") => {
            return Err(EngineError::message(
                "face_crop=on needs face detection, which is not wired; recrop the dataset or set face_crop=off",
            ))
        }
        Some(other) => {
            return Err(EngineError::message(format!(
                "unknown face_crop value {other:?}"
            )))
        }
    }

    let count = pairs.len();
    preset = effective_lora_train_preset(request, preset, count).map_err(EngineError::message)?;
    progress(TrainEvent::Phase(format!(
        "DiffSynth recipe: dataset_repeat=50, epochs=5, {count} source images, {} total iterations",
        preset.iterations
    )));
    for key in ["iterations", "checkpoint_every", "progress_every"] {
        if let Some(value) = request.metadata.get(key).and_then(|value| value.as_u64()) {
            progress(TrainEvent::Phase(format!(
                "metadata override: {key} -> {value}"
            )));
        }
    }
    let mut preview_steps = preset.inference.steps;
    override_u32(request, &mut preview_steps, "preview_steps", 100, &progress)?;
    if let Some(resolution) = request.metadata.get("resolution") {
        let values = resolution
            .as_array()
            .ok_or_else(|| EngineError::message("metadata.resolution must be [width, height]"))?;
        if values.len() != 2 {
            return Err(EngineError::message(
                "metadata.resolution must be [width, height]",
            ));
        }
        let mut parsed = [0u32; 2];
        for (index, value) in values.iter().enumerate() {
            let value = value.as_u64().ok_or_else(|| {
                EngineError::message("metadata.resolution entries must be positive integers")
            })?;
            parsed[index] = u32::try_from(value)
                .map_err(|_| EngineError::message("metadata.resolution entry exceeds u32"))?;
        }
        if parsed.iter().any(|value| *value < 32 || *value > 4096) {
            return Err(EngineError::message(
                "metadata.resolution entries must be within 32..=4096",
            ));
        }
        progress(TrainEvent::Phase(format!(
            "metadata override: resolution {}x{} -> {}x{}",
            preset.resolution[0], preset.resolution[1], parsed[0], parsed[1]
        )));
        preset.resolution = parsed;
    }

    let [width, height] = preset.resolution;
    if width % 16 != 0 || height % 16 != 0 {
        return Err(EngineError::message(format!(
            "resolution {width}x{height} is not divisible by 16"
        )));
    }
    let config =
        ErnieConfig::load(&bundle.join("transformer")).map_err(EngineError::bad_request)?;
    if config.patch != 1 || config.in_channels != 128 || config.out_channels != 128 {
        return Err(EngineError::bad_request(
            "ERNIE training requires patch_size 1 and 128 input/output channels",
        ));
    }
    let text_config = MistralConfig::load_text_encoder(&bundle.join("text_encoder"))
        .map_err(EngineError::bad_request)?;
    if text_config.hidden != config.text_dim {
        return Err(EngineError::bad_request(
            "ERNIE text encoder width does not match the DiT",
        ));
    }
    for (directory, role) in [
        (bundle.join("transformer"), "transformer"),
        (bundle.join("text_encoder"), "text encoder"),
        (bundle.join("vae"), "vae"),
        (bundle.join("tokenizer"), "tokenizer"),
    ] {
        if !directory.is_dir() {
            return Err(EngineError::message(format!(
                "bundle {} is missing the {role} component",
                bundle.display()
            )));
        }
    }

    progress(TrainEvent::Phase(format!(
        "preprocessing {} images at {width}x{height}",
        pairs.len()
    )));
    let tokenizer = ErnieTokenizer::load(&bundle.join("tokenizer"), text_config.vocab)
        .map_err(EngineError::bad_request)?;
    let mut images = Vec::with_capacity(pairs.len());
    let mut caption_ids = Vec::with_capacity(pairs.len());
    for (path, caption) in pairs {
        images.push(preprocess_image(path, width, height)?);
        caption_ids.push(
            tokenizer
                .encode_text(caption)
                .map_err(EngineError::bad_request)?,
        );
    }
    let empty_ids = tokenizer
        .encode_text("")
        .map_err(EngineError::bad_request)?;
    let (scheduler_shift, train_timesteps) = mlx::session::read_scheduler(bundle)?;
    let job = mlx::train::TrainJob {
        request: request.clone(),
        preset,
        caption_ids,
        empty_ids,
        images,
        width,
        height,
        preview_steps,
        scheduler_shift,
        train_timesteps,
        resume_adapter: resume_adapter.map(Path::to_path_buf),
        work_dir: work_dir.to_path_buf(),
        dit_key: mlx::resident::cache_key(&bundle.join("transformer"))
            .map_err(|error| EngineError::message(error.to_string()))?,
        text_key: mlx::resident::cache_key(&bundle.join("text_encoder"))
            .map_err(|error| EngineError::message(error.to_string()))?,
        vae_key: mlx::resident::cache_key(&bundle.join("vae"))
            .map_err(|error| EngineError::message(error.to_string()))?,
    };
    crate::runtime::mlx_executor()
        .map_err(|error| EngineError::message(error.to_string()))?
        .execute("ernie_image lora train", move |_, stream, cache, _| {
            Ok(mlx::train::train_on_executor(job, stream, cache, progress))
        })
        .map_err(|error| EngineError::message(error.to_string()))?
}

fn override_u32(
    request: &LoraTrainingRequest,
    target: &mut u32,
    key: &str,
    maximum: u32,
    progress: &TrainProgress,
) -> Result<(), EngineError> {
    let Some(value) = request.metadata.get(key) else {
        return Ok(());
    };
    let value = value
        .as_u64()
        .ok_or_else(|| EngineError::message(format!("metadata.{key} must be an integer")))?;
    if value == 0 || value > u64::from(maximum) {
        return Err(EngineError::message(format!(
            "metadata.{key} {value} is outside 1..={maximum}"
        )));
    }
    progress(TrainEvent::Phase(format!(
        "metadata override: {key} {} -> {value}",
        *target
    )));
    *target = value as u32;
    Ok(())
}

fn preprocess_image(path: &Path, width: u32, height: u32) -> Result<Vec<f32>, EngineError> {
    let (rgb, w, h) = crate::common::image::decode_file_rgb(path).map_err(EngineError::message)?;
    let scale = (width as f64 / w as f64).max(height as f64 / h as f64);
    let nw = ((w as f64 * scale).ceil() as u32).max(width);
    let nh = ((h as f64 * scale).ceil() as u32).max(height);
    let rgb = if nw == w && nh == h {
        rgb
    } else {
        crate::common::image::resize_lanczos(&rgb, w, h, nw, nh)
            .map_err(|error| EngineError::message(error.to_string()))?
    };
    let (dx, dy) = ((nw - width) / 2, (nh - height) / 2);
    let (nwu, wu) = (nw as usize, width as usize);
    let mut cropped = vec![0u8; wu * height as usize * 3];
    for row in 0..height as usize {
        let src = ((row + dy as usize) * nwu + dx as usize) * 3;
        let dst = row * wu * 3;
        cropped[dst..dst + wu * 3].copy_from_slice(&rgb[src..src + wu * 3]);
    }
    crate::common::image::rgb_to_n11_planar(&cropped, width, height)
        .map_err(|error| EngineError::message(error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn request() -> LoraTrainingRequest {
        LoraTrainingRequest {
            base_model: "ernie-image".into(),
            dataset_id: "dataset".into(),
            preset: "ernie-sft".into(),
            output_name: String::new(),
            auto_register: false,
            priority: "normal".into(),
            seed: Some(42),
            face_crop: Some("off".into()),
            resume_task_id: String::new(),
            resume_checkpoint: String::new(),
            metadata: json!({}),
        }
    }

    #[test]
    fn turbo_and_invalid_overrides_fail_before_loading_weights() {
        let mut turbo_request = request();
        turbo_request.base_model = "ernie-image-turbo".into();
        let error = run_ernie_image_full_training(
            &turbo_request,
            Path::new("missing"),
            &[(PathBuf::from("missing.png"), "caption".into())],
            None,
            Path::new("missing"),
            Box::new(|_| {}),
        )
        .unwrap_err();
        assert!(error.to_string().contains("only ernie-image SFT"));

        let mut invalid_request = request();
        invalid_request.metadata = json!({ "iterations": 0 });
        let error = run_ernie_image_full_training(
            &invalid_request,
            Path::new("missing"),
            &[(PathBuf::from("missing.png"), "caption".into())],
            None,
            Path::new("missing"),
            Box::new(|_| {}),
        )
        .unwrap_err();
        assert!(error.to_string().contains("metadata.iterations"));
    }
}
