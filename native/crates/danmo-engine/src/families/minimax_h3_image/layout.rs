use danmo_mlx::{Error, Result};

pub const RATIO: u32 = 16;
pub const PATCH: u32 = 2;
pub const MULTIPLE: u32 = RATIO * PATCH;
pub const CHANNELS: usize = 24;
pub const IMAGE_TAG: usize = 0;
pub const TEXT_TAG: usize = 1;
pub const REFERENCE_T: f32 = 0.999;
pub const DEFAULT_MIN_AREA: u32 = 4_194_304;
pub const SAMPLE_SIGMAS: [f32; 7] = [
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Canvas {
    pub requested_width: u32,
    pub requested_height: u32,
    pub width: u32,
    pub height: u32,
}

pub fn canvas_size(width: u32, height: u32, min_area: u32) -> Result<Canvas> {
    if width == 0 || height == 0 {
        return Err(Error::new(
            "MiniMax H3 Image layout",
            format!("width and height must be positive, got {width}x{height}"),
        ));
    }
    if !(1024..=16_777_216).contains(&min_area) {
        return Err(Error::new(
            "MiniMax H3 Image layout",
            format!("min_generation_area must be within [1024, 16777216], got {min_area}"),
        ));
    }
    let scale = (min_area as f64 / (width as f64 * height as f64))
        .sqrt()
        .max(1.0);
    let round = |value: u32| {
        (((value as f64 * scale / MULTIPLE as f64).round() as u32) * MULTIPLE).max(MULTIPLE)
    };
    Ok(Canvas {
        requested_width: width,
        requested_height: height,
        width: round(width),
        height: round(height),
    })
}

pub fn sampling_grid() -> ([f32; 6], [f32; 7]) {
    let mut timesteps = [0.0; 6];
    let mut sigmas = [0.0; 7];
    for index in 0..6 {
        timesteps[index] = 1.0 - SAMPLE_SIGMAS[index];
        sigmas[index] = 1.0 - timesteps[index];
    }
    (timesteps, sigmas)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Run {
    pub start: usize,
    pub end: usize,
    pub timestep: usize,
    pub tag: usize,
}

#[derive(Debug, Clone)]
pub struct Layout {
    pub n_text: usize,
    pub text_tags: Vec<usize>,
    pub reference_grids: Vec<(usize, usize)>,
    pub latent_h: usize,
    pub latent_w: usize,
}

impl Layout {
    pub fn new(n_text: usize, latent_h: usize, latent_w: usize) -> Result<Self> {
        if latent_h < 2 || latent_w < 2 || latent_h % 2 != 0 || latent_w % 2 != 0 {
            return Err(Error::new(
                "MiniMax H3 Image layout",
                "text and even latent dimensions are required",
            ));
        }
        Ok(Self {
            n_text,
            text_tags: vec![TEXT_TAG; n_text],
            reference_grids: Vec::new(),
            latent_h,
            latent_w,
        })
    }

    pub fn n_reference_rows(&self) -> usize {
        self.reference_grids
            .iter()
            .map(|(height, width)| (height / 2) * (width / 2))
            .sum()
    }

    pub fn n_target_rows(&self) -> usize {
        (self.latent_h / 2) * (self.latent_w / 2)
    }

    pub fn target_start(&self) -> usize {
        self.n_text + self.n_reference_rows()
    }

    pub fn len(&self) -> usize {
        self.target_start() + self.n_target_rows()
    }

    pub fn position_ids(&self) -> Vec<[f32; 3]> {
        let mut positions = vec![[0.0; 3]; self.len()];
        for (index, position) in positions.iter_mut().take(self.n_text).enumerate() {
            position[0] = index as f32;
        }
        let mut cursor = self.n_text;
        let mut rotary_time = self.n_text as f64;
        for (height, width) in &self.reference_grids {
            let grid = frame_grid(*height, *width);
            for point in grid {
                positions[cursor] = [rotary_time as f32, point[0] as f32, point[1] as f32];
                cursor += 1;
            }
            rotary_time += 1.0;
        }
        for point in frame_grid(self.latent_h, self.latent_w) {
            positions[cursor] = [rotary_time as f32, point[0] as f32, point[1] as f32];
            cursor += 1;
        }
        positions
    }

    pub fn runs(&self, step_timestep: usize, reference_timestep: usize) -> Vec<Run> {
        let mut runs = Vec::new();
        let mut start = 0;
        let mut current = (step_timestep, self.text_tags[0]);
        for index in 1..=self.len() {
            let next = if index == self.len() {
                None
            } else if index < self.n_text {
                Some((step_timestep, self.text_tags[index]))
            } else if index < self.target_start() {
                Some((reference_timestep, IMAGE_TAG))
            } else {
                Some((step_timestep, IMAGE_TAG))
            };
            if next != Some(current) {
                runs.push(Run {
                    start,
                    end: index,
                    timestep: current.0,
                    tag: current.1,
                });
                start = index;
                if let Some(value) = next {
                    current = value;
                }
            }
        }
        runs
    }
}

fn spatial_grid(dim: usize, sqrt_area: f64) -> Vec<f64> {
    let ratio = dim as f64 / sqrt_area;
    let left = (1.0 - ratio) / 2.0;
    let count = dim / 2;
    (0..count)
        .map(|index| (left + ratio * index as f64 / count as f64) * 32.0)
        .collect()
}

fn frame_grid(latent_h: usize, latent_w: usize) -> Vec<[f64; 2]> {
    let sqrt_area = (latent_h * latent_w) as f64;
    let sqrt_area = sqrt_area.sqrt();
    let heights = spatial_grid(latent_h, sqrt_area);
    let widths = spatial_grid(latent_w, sqrt_area);
    let mut out = Vec::with_capacity(heights.len() * widths.len());
    for height in heights {
        for width in &widths {
            out.push([height, *width]);
        }
    }
    out
}

pub fn patchify(latents: &[f32], channels: usize, height: usize, width: usize) -> Result<Vec<f32>> {
    if channels == 0
        || height < 2
        || width < 2
        || height % 2 != 0
        || width % 2 != 0
        || latents.len() != channels * height * width
    {
        return Err(Error::new(
            "MiniMax H3 Image patchify",
            "latent shape is not [C, even H, even W]",
        ));
    }
    let mut rows = vec![0.0; (height / 2) * (width / 2) * channels * 4];
    let mut row = 0;
    for y in 0..height / 2 {
        for x in 0..width / 2 {
            for channel in 0..channels {
                for py in 0..2 {
                    for px in 0..2 {
                        let source = channel * height * width + (2 * y + py) * width + 2 * x + px;
                        let destination = row * channels * 4 + channel * 4 + py * 2 + px;
                        rows[destination] = latents[source];
                    }
                }
            }
            row += 1;
        }
    }
    Ok(rows)
}

pub fn unpatchify(rows: &[f32], channels: usize, height: usize, width: usize) -> Result<Vec<f32>> {
    let expected = (height / 2) * (width / 2) * channels * 4;
    if rows.len() != expected {
        return Err(Error::new(
            "MiniMax H3 Image unpatchify",
            format!("got {} values, expected {expected}", rows.len()),
        ));
    }
    let mut latents = vec![0.0; channels * height * width];
    let mut row = 0;
    for y in 0..height / 2 {
        for x in 0..width / 2 {
            for channel in 0..channels {
                for py in 0..2 {
                    for px in 0..2 {
                        let source = row * channels * 4 + channel * 4 + py * 2 + px;
                        let destination =
                            channel * height * width + (2 * y + py) * width + 2 * x + px;
                        latents[destination] = rows[source];
                    }
                }
            }
            row += 1;
        }
    }
    Ok(latents)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canvas_uses_the_published_minimum_area_rule() {
        let canvas = canvas_size(512, 384, DEFAULT_MIN_AREA).unwrap();
        assert_eq!((canvas.width, canvas.height), (2368, 1760));
        assert_eq!(
            (canvas.requested_width, canvas.requested_height),
            (512, 384)
        );
        assert_eq!(
            canvas_size(4096, 4096, DEFAULT_MIN_AREA).unwrap().width,
            4096
        );
        assert!(canvas_size(0, 512, DEFAULT_MIN_AREA).is_err());
    }

    #[test]
    fn sigma_round_trip_matches_f32_schedule() {
        let (timesteps, sigmas) = sampling_grid();
        for index in 0..6 {
            assert_eq!(sigmas[index], 1.0 - (1.0 - SAMPLE_SIGMAS[index]));
            assert_eq!(timesteps[index], 1.0 - SAMPLE_SIGMAS[index]);
        }
        assert_eq!(sigmas[6], 0.0);
    }

    #[test]
    fn patchify_round_trip_preserves_feature_order() {
        let input: Vec<f32> = (0..2 * 4 * 6).map(|value| value as f32).collect();
        let rows = patchify(&input, 2, 4, 6).unwrap();
        assert_eq!(&rows[..8], &[0.0, 1.0, 6.0, 7.0, 24.0, 25.0, 30.0, 31.0]);
        assert_eq!(unpatchify(&rows, 2, 4, 6).unwrap(), input);
    }

    #[test]
    fn packed_runs_keep_reference_timestep() {
        let mut layout = Layout::new(3, 4, 4).unwrap();
        layout.reference_grids.push((4, 4));
        layout.text_tags[1] = IMAGE_TAG;
        assert_eq!(layout.len(), 11);
        assert_eq!(layout.target_start(), 7);
        let runs = layout.runs(2, 5);
        assert_eq!(runs.len(), 5);
        assert_eq!(
            runs[3],
            Run {
                start: 3,
                end: 7,
                timestep: 5,
                tag: IMAGE_TAG
            }
        );
        assert_eq!(
            runs[4],
            Run {
                start: 7,
                end: 11,
                timestep: 2,
                tag: IMAGE_TAG
            }
        );
        assert_eq!(layout.position_ids().len(), 11);
    }
}
