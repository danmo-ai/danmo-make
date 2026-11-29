use danmo_mlx::{Error, Result};

const MAX_REFERENCES: usize = 10;
const MATCH_MAX_PIXELS: f64 = 4.0 * 1024.0 * 1024.0;
const MULTI_REFERENCE_MAX_PIXELS: f64 = 1024.0 * 1024.0;
const MIN_SIDE: u32 = 64;
const MAX_SIDE: u32 = 4096;

#[derive(Debug, Clone)]
pub struct PreparedReference {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub crop: Option<(u32, u32, u32, u32)>,
}

pub fn prepare_all(images: Vec<(Vec<u8>, u32, u32)>) -> Result<Vec<PreparedReference>> {
    if images.len() > MAX_REFERENCES {
        return Err(Error::new(
            "FLUX 3 references",
            format!("at most {MAX_REFERENCES} references are supported"),
        ));
    }
    if images.len() > 1 {
        return images
            .into_iter()
            .map(|(rgb, width, height)| prepare_multi(rgb, width, height))
            .collect();
    }
    images
        .into_iter()
        .map(|(rgb, width, height)| prepare_single(rgb, width, height))
        .collect()
}

fn prepare_single(rgb: Vec<u8>, width: u32, height: u32) -> Result<PreparedReference> {
    validate_rgb(&rgb, width, height)?;
    let mut scale = 1.0f64
        .min((MATCH_MAX_PIXELS / (width as f64 * height as f64)).sqrt())
        .min(MAX_SIDE as f64 / width.max(height) as f64);
    let (fit_w, fit_h, canvas_w, canvas_h) = loop {
        let fit_w = ((width as f64 * scale).round() as u32).max(1);
        let fit_h = ((height as f64 * scale).round() as u32).max(1);
        let canvas_w = ceil16(fit_w).clamp(MIN_SIDE, MAX_SIDE);
        let canvas_h = ceil16(fit_h).clamp(MIN_SIDE, MAX_SIDE);
        if canvas_w as u64 * canvas_h as u64 <= MATCH_MAX_PIXELS as u64 {
            break (fit_w, fit_h, canvas_w, canvas_h);
        }
        scale *= 0.995;
    };
    let fitted = crate::common::image::resize_lanczos(&rgb, width, height, fit_w, fit_h)
        .map_err(|error| Error::new("FLUX 3 references", error.to_string()))?;
    if (fit_w, fit_h) == (canvas_w, canvas_h) {
        return Ok(PreparedReference {
            rgb: fitted,
            width: fit_w,
            height: fit_h,
            crop: None,
        });
    }
    let left = (canvas_w - fit_w) / 2;
    let top = (canvas_h - fit_h) / 2;
    let padded = pad(&fitted, fit_w, fit_h, canvas_w, canvas_h, left, top);
    Ok(PreparedReference {
        rgb: padded,
        width: canvas_w,
        height: canvas_h,
        crop: Some((left, top, left + fit_w, top + fit_h)),
    })
}

fn prepare_multi(rgb: Vec<u8>, width: u32, height: u32) -> Result<PreparedReference> {
    validate_rgb(&rgb, width, height)?;
    let scale = if width as u64 * height as u64 > MULTI_REFERENCE_MAX_PIXELS as u64 {
        (MULTI_REFERENCE_MAX_PIXELS / (width as f64 * height as f64)).sqrt()
    } else {
        1.0
    };
    let fit_w = (width as f64 * scale) as u32;
    let fit_h = (height as f64 * scale) as u32;
    let fitted =
        crate::common::image::resize_lanczos(&rgb, width, height, fit_w.max(1), fit_h.max(1))
            .map_err(|error| Error::new("FLUX 3 references", error.to_string()))?;
    let (cropped, out_w, out_h) =
        crate::common::image::center_crop_align(&fitted, fit_w.max(1), fit_h.max(1), 16)
            .map_err(|error| Error::new("FLUX 3 references", error.to_string()))?;
    Ok(PreparedReference {
        rgb: cropped,
        width: out_w,
        height: out_h,
        crop: None,
    })
}

fn validate_rgb(rgb: &[u8], width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 || rgb.len() != width as usize * height as usize * 3 {
        return Err(Error::new(
            "FLUX 3 references",
            "reference RGB buffer does not match its dimensions",
        ));
    }
    Ok(())
}

fn ceil16(value: u32) -> u32 {
    value.div_ceil(16) * 16
}

fn pad(
    rgb: &[u8],
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
    left: u32,
    top: u32,
) -> Vec<u8> {
    let reflect = width.min(height) > 16;
    let mut out = vec![0u8; out_w as usize * out_h as usize * 3];
    for y in 0..out_h {
        for x in 0..out_w {
            let sx = map_edge(x as i64 - left as i64, width, reflect);
            let sy = map_edge(y as i64 - top as i64, height, reflect);
            let src = (sy * width + sx) as usize * 3;
            let dst = (y * out_w + x) as usize * 3;
            out[dst..dst + 3].copy_from_slice(&rgb[src..src + 3]);
        }
    }
    out
}

fn map_edge(value: i64, size: u32, reflect: bool) -> u32 {
    let size = size as i64;
    if value >= 0 && value < size {
        return value as u32;
    }
    if reflect {
        if value < 0 {
            (-value).min(size - 1) as u32
        } else {
            (2 * size - value - 2).max(0).min(size - 1) as u32
        }
    } else if value < 0 {
        (-value - 1).min(size - 1) as u32
    } else {
        (2 * size - value - 1).max(0).min(size - 1) as u32
    }
}

pub fn crop_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    crop: (u32, u32, u32, u32),
) -> Result<(Vec<u8>, u32, u32)> {
    let (left, top, right, bottom) = crop;
    if right <= left || bottom <= top || right > width || bottom > height {
        return Err(Error::new(
            "FLUX 3 references",
            "output crop is outside the generated image",
        ));
    }
    let (out_w, out_h) = (right - left, bottom - top);
    let mut out = vec![0u8; out_w as usize * out_h as usize * 3];
    for y in 0..out_h {
        let src = (((top + y) * width + left) * 3) as usize;
        let dst = (y * out_w * 3) as usize;
        out[dst..dst + out_w as usize * 3].copy_from_slice(&rgb[src..src + out_w as usize * 3]);
    }
    Ok((out, out_w, out_h))
}

pub fn latent_ids(grid_w: i32, grid_h: i32, reference: Option<usize>) -> Vec<[f32; 4]> {
    let mut ids = Vec::with_capacity((grid_w * grid_h) as usize);
    for row in 0..grid_h {
        for col in 0..grid_w {
            ids.push([
                0.0,
                row as f32 * 0.5,
                col as f32 * 0.5,
                reference.map(|index| -(index as f32 + 1.0)).unwrap_or(0.0),
            ]);
        }
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_reference_uses_a_padded_aligned_canvas() {
        let prepared = prepare_all(vec![(vec![10; 33 * 17 * 3], 33, 17)])
            .unwrap()
            .remove(0);
        assert_eq!((prepared.width, prepared.height), (64, 64));
        assert_eq!(prepared.crop, Some((15, 23, 48, 40)));
    }

    #[test]
    fn multi_reference_is_cropped_not_padded() {
        let prepared = prepare_all(vec![
            (vec![0; 33 * 17 * 3], 33, 17),
            (vec![0; 16 * 16 * 3], 16, 16),
        ])
        .unwrap();
        assert_eq!((prepared[0].width, prepared[0].height), (32, 16));
        assert_eq!(prepared[0].crop, None);
    }
}
