mod model;

use std::collections::HashSet;
use std::io::Write;
use std::process::{Command, Stdio};

use danmo_contracts::ImageLayoutBox;
use danmo_mlx::{Error, Result};
use serde_json::Value;

use super::{bbox, resident};
use crate::contract::ExecutionContext;
use crate::weights::{MlxWeights, WeightDtype};

#[derive(Debug, Clone)]
pub struct PolicyImage {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

pub fn upsample(
    directory: &std::path::Path,
    prompt: &str,
    references: &[(Vec<u8>, u32, u32)],
    boxes: &[ImageLayoutBox],
    exec: &ExecutionContext,
) -> std::result::Result<String, crate::error::EngineError> {
    let plan = bbox::plan(prompt, boxes, references.len())
        .map_err(|error| crate::error::EngineError::bad_request(error.to_string()))?;
    let prompts_text =
        std::fs::read_to_string(directory.join("system_prompts.json")).map_err(|error| {
            crate::error::EngineError::Resolve(format!("PUP system_prompts.json: {error}"))
        })?;
    let prompts: Value = serde_json::from_str(&prompts_text).map_err(|error| {
        crate::error::EngineError::Resolve(format!("PUP system_prompts.json: {error}"))
    })?;
    let system = prompts
        .get(&plan.system_key)
        .and_then(Value::as_str)
        .ok_or_else(|| {
            crate::error::EngineError::Resolve(format!(
                "PUP system prompt {} is missing",
                plan.system_key
            ))
        })?;
    let images = references
        .iter()
        .map(|(rgb, width, height)| policy_image(rgb, *width, *height, references.len()))
        .collect::<Result<Vec<_>>>()
        .map_err(|error| crate::error::EngineError::InvalidRequest(error.to_string()))?;
    let scaffold = if references.is_empty() {
        plan.prompt.clone()
    } else if plan.locked.is_some() {
        format!("Reference images follow in attachment order: ref_image_0, ref_image_1, ...\nUser editing instruction: {}\nDecide the edit, imagine the target image, and output the annotation record.", plan.prompt)
    } else {
        format!("Reference images follow in order (the first image, the second image, ...).\nUser request: {}\nOutput the caption.", plan.prompt)
    };
    let mut user = String::new();
    for _ in &images {
        user.push_str("<|vision_start|><|image_pad|><|vision_end|>");
    }
    user.push_str(scaffold.trim());
    let chat = format!("<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", system.trim(), user);
    let tokenizer = crate::common::qwen3::load_tokenizer(directory)
        .map_err(|error| crate::error::EngineError::Resolve(error.to_string()))?;
    let parsed = crate::common::qwen3::parse_tokenizer_json(&tokenizer)
        .map_err(|error| crate::error::EngineError::Resolve(error.to_string()))?;
    let raw = crate::common::qwen3::tokenize_plain_parsed(&parsed, &chat, 248320)
        .map_err(|error| crate::error::EngineError::InvalidRequest(error.to_string()))?;
    let image_ids =
        crate::common::qwen3::tokenize_plain_parsed(&parsed, "<|image_pad|>", 248320)
            .map_err(|error| crate::error::EngineError::InvalidRequest(error.to_string()))?;
    let [image_id] = image_ids.as_slice() else {
        return Err(crate::error::EngineError::bad_request(
            "PUP image placeholder is not one token",
        ));
    };
    let (ids, positions) = expand_images(&raw, *image_id, &images)
        .map_err(|error| crate::error::EngineError::bad_request(error.to_string()))?;
    if ids.len() > 8192 {
        return Err(crate::error::EngineError::bad_request(
            "PUP input exceeds the official 8192-token context",
        ));
    }
    let key = resident::cache_key(directory)
        .map_err(|error| crate::error::EngineError::message(error.to_string()))?;
    let input = model::PromptInput {
        config: crate::common::qwen35::Qwen35Config::load(directory)
            .map_err(|error| crate::error::EngineError::Resolve(error.to_string()))?,
        ids,
        positions,
        images,
        presence_penalty: if references.is_empty() { 1.5 } else { 0.0 },
    };
    let exec_job = exec.clone();
    let generated = crate::runtime::mlx_executor()
        .map_err(|error| crate::error::EngineError::message(error.to_string()))?
        .execute("flux3 prompt upsample", move |_, stream, cache, _| {
            if cache.get::<MlxWeights>(&key)?.is_none() {
                let weights = crate::weights::load_mlx_directory(
                    std::path::Path::new(&key.id),
                    WeightDtype::Native,
                    None,
                )?;
                let bytes = weights.nbytes();
                cache.insert(key.clone(), weights, bytes)?;
            }
            let weights = cache
                .get::<MlxWeights>(&key)?
                .cloned()
                .ok_or_else(|| Error::new("FLUX 3 PUP", "weights are not resident"))?;
            let eos = HashSet::from([248046, 248044]);
            let output = model::generate(&weights, input, &eos, &exec_job, stream);
            cache.unload(&key.id);
            output
        })
        .map_err(|error| crate::error::EngineError::message(error.to_string()))?;
    let caption = crate::common::qwen3::decode_plain(&tokenizer, &generated)
        .map_err(|error| crate::error::EngineError::message(error.to_string()))?
        .trim()
        .to_string();
    if caption.is_empty() {
        return Err(crate::error::EngineError::message(
            "PUP returned an empty caption",
        ));
    }
    if let Some(locked) = plan.locked {
        bbox::reconcile(&caption, &locked)
            .map_err(|error| crate::error::EngineError::message(error.to_string()))
    } else {
        Ok(caption)
    }
}

fn expand_images(
    raw: &[i32],
    image_id: i32,
    images: &[PolicyImage],
) -> Result<(Vec<i32>, Vec<[i32; 3]>)> {
    let mut ids = Vec::new();
    let mut positions = Vec::new();
    let mut current = 0i32;
    let mut image_index = 0usize;
    for id in raw {
        if *id != image_id {
            ids.push(*id);
            positions.push([current; 3]);
            current += 1;
            continue;
        }
        let image = images
            .get(image_index)
            .ok_or_else(|| Error::new("FLUX 3 PUP", "too many image placeholders"))?;
        let grid_h = image.height as i32 / 32;
        let grid_w = image.width as i32 / 32;
        for y in 0..grid_h {
            for x in 0..grid_w {
                ids.push(image_id);
                positions.push([current, current + y, current + x]);
            }
        }
        current += grid_h.max(grid_w).max(1);
        image_index += 1;
    }
    if image_index != images.len() {
        return Err(Error::new(
            "FLUX 3 PUP",
            "image placeholders do not match references",
        ));
    }
    Ok((ids, positions))
}

fn policy_image(rgb: &[u8], width: u32, height: u32, references: usize) -> Result<PolicyImage> {
    if width == 0
        || height == 0
        || width as f64 / height as f64 > 200.0
        || height as f64 / width as f64 > 200.0
    {
        return Err(Error::new(
            "FLUX 3 PUP",
            "reference aspect ratio exceeds 200:1",
        ));
    }
    let (out_w, out_h) = reference_size(width, height, references)?;
    let resized = crate::common::image::resize_lanczos(rgb, width, height, out_w, out_h)
        .map_err(|error| Error::new("FLUX 3 PUP", error.to_string()))?;
    let rgb = jpeg_roundtrip(&resized, out_w, out_h)?;
    Ok(PolicyImage {
        rgb,
        width: out_w,
        height: out_h,
    })
}

fn reference_size(width: u32, height: u32, references: usize) -> Result<(u32, u32)> {
    let cap = match references {
        1 => 1024 * 1024,
        2 => 724 * 724,
        3..=10 => 512 * 512,
        _ => {
            return Err(Error::new(
                "FLUX 3 PUP",
                "PUP accepts one through ten references",
            ))
        }
    } as f64;
    let mut w = ((width as f64 / 32.0).round() as u32 * 32).max(32);
    let mut h = ((height as f64 / 32.0).round() as u32 * 32).max(32);
    if w as f64 * h as f64 > cap {
        let beta = (width as f64 * height as f64 / cap).sqrt();
        w = ((width as f64 / beta / 32.0).floor() as u32 * 32).max(32);
        h = ((height as f64 / beta / 32.0).floor() as u32 * 32).max(32);
    }
    if w as f64 * h as f64 > cap {
        if w == 32 {
            h = (cap / w as f64 / 32.0).floor() as u32 * 32;
        } else {
            w = (cap / h as f64 / 32.0).floor() as u32 * 32;
        }
    }
    Ok((w.max(32), h.max(32)))
}

fn jpeg_roundtrip(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let encoded = ffmpeg_pipe(
        rgb,
        width,
        height,
        &[
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            "2",
            "pipe:1",
        ],
    )?;
    let mut child =
        Command::new(std::env::var_os("DANQING_FFMPEG").unwrap_or_else(|| "ffmpeg".into()))
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "-i",
                "pipe:0",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| Error::new("FLUX 3 PUP", error.to_string()))?;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&encoded)
        .map_err(|error| Error::new("FLUX 3 PUP", error.to_string()))?;
    let output = child
        .wait_with_output()
        .map_err(|error| Error::new("FLUX 3 PUP", error.to_string()))?;
    if !output.status.success() {
        return Err(Error::new(
            "FLUX 3 PUP",
            String::from_utf8_lossy(&output.stderr).trim().to_string(),
        ));
    }
    if output.stdout.len() != width as usize * height as usize * 3 {
        return Err(Error::new(
            "FLUX 3 PUP",
            "JPEG reference decode returned the wrong size",
        ));
    }
    Ok(output.stdout)
}

fn ffmpeg_pipe(input: &[u8], width: u32, height: u32, output: &[&str]) -> Result<Vec<u8>> {
    let mut child =
        Command::new(std::env::var_os("DANQING_FFMPEG").unwrap_or_else(|| "ffmpeg".into()))
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
            ])
            .arg(format!("{width}x{height}"))
            .args(["-i", "pipe:0"])
            .args(output)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| {
                Error::new(
                    "FLUX 3 PUP",
                    format!("ffmpeg is required for reference preprocessing: {error}"),
                )
            })?;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input)
        .map_err(|error| Error::new("FLUX 3 PUP", error.to_string()))?;
    let output = child
        .wait_with_output()
        .map_err(|error| Error::new("FLUX 3 PUP", error.to_string()))?;
    if !output.status.success() {
        return Err(Error::new(
            "FLUX 3 PUP",
            String::from_utf8_lossy(&output.stderr).trim().to_string(),
        ));
    }
    Ok(output.stdout)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn official_reference_budgets_and_grid_are_preserved() {
        assert_eq!(reference_size(1024, 1024, 1).unwrap(), (1024, 1024));
        assert!(reference_size(4096, 4096, 2).unwrap().0 <= 736);
        assert_eq!(reference_size(17, 33, 3).unwrap(), (32, 32));
    }

    #[test]
    fn image_tokens_receive_three_axis_positions() {
        let image = PolicyImage {
            rgb: vec![0; 64 * 32 * 3],
            width: 64,
            height: 32,
        };
        let (ids, positions) = expand_images(&[1, 248056, 2], 248056, &[image]).unwrap();
        assert_eq!(ids.len(), 4);
        assert_eq!(positions[1], [1, 1, 1]);
        assert_eq!(positions[2], [1, 1, 2]);
        assert_eq!(positions[3], [3; 3]);
    }
}
