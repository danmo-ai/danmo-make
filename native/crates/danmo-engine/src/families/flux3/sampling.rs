use danmo_mlx::{Array, Dtype, Error, Result, Stream};

use super::dit::{self, Flux3Spec, Packed};
use crate::contract::ExecutionContext;
use crate::weights::MlxWeights;

pub const SCHEDULE_ALPHA: f32 = 16.0;

pub fn timesteps(steps: u32) -> Result<Vec<f32>> {
    if steps == 0 || steps > 1000 {
        return Err(Error::new("FLUX 3 sampler", "steps must be in 1..=1000"));
    }
    Ok((0..=steps)
        .map(|index| {
            let t = 1.0 - index as f32 / steps as f32;
            SCHEDULE_ALPHA * t / (1.0 + (SCHEDULE_ALPHA - 1.0) * t)
        })
        .collect())
}

pub fn denoise(
    weights: &MlxWeights,
    spec: Flux3Spec,
    packed: &mut Packed,
    schedule: &[f32],
    guidance: Option<f32>,
    exec: &ExecutionContext,
    stream: &Stream,
    mut on_step: impl FnMut(u32, &Array) -> Result<()>,
) -> Result<Array> {
    if schedule.len() < 2 {
        return Err(Error::new("FLUX 3 sampler", "schedule is empty"));
    }
    if spec.flow_map == guidance.is_some() {
        return Err(Error::new(
            "FLUX 3 sampler",
            "CFG guidance is only valid for the base checkpoint",
        ));
    }
    let samples = packed.image.bounds.len();
    if !spec.flow_map && samples != 2 {
        return Err(Error::new(
            "FLUX 3 sampler",
            "base CFG requires unconditional and conditional samples",
        ));
    }
    if spec.flow_map && samples != 1 {
        return Err(Error::new("FLUX 3 sampler", "flow-map requires one sample"));
    }
    let total = (schedule.len() - 1) as u32;
    for index in 0..total as usize {
        exec.check_cancelled()
            .map_err(|error| Error::new("FLUX 3 sampler", error.to_string()))?;
        let t = schedule[index];
        packed.image.timesteps.fill(t);
        let target = if spec.flow_map {
            Some(&schedule[index + 1..index + 2])
        } else {
            None
        };
        let velocity = dit::forward(weights, spec, packed, target, stream)?;
        velocity.eval()?;
        let finite = velocity
            .isfinite_all(stream)?
            .astype(Dtype::Float32, stream)?
            .to_vec_f32(stream)?;
        if finite.first().copied() != Some(1.0) {
            return Err(Error::new(
                "FLUX 3 sampler",
                format!("non-finite velocity at step {}", index + 1),
            ));
        }
        let dt = schedule[index + 1] - schedule[index];
        let velocity = velocity.astype(Dtype::Float32, stream)?;
        let next = if let Some(guidance) = guidance {
            let midpoint = packed.image.bounds[0].1;
            let uncond = velocity.slice(
                &[0, 0],
                &[midpoint as i32, velocity.shape()[1]],
                &[1, 1],
                stream,
            )?;
            let cond = velocity.slice(
                &[midpoint as i32, 0],
                &[velocity.shape()[0], velocity.shape()[1]],
                &[1, 1],
                stream,
            )?;
            let delta = Array::subtract(&cond, &uncond, stream)?;
            let combined = Array::add(
                &uncond,
                &Array::multiply(&delta, &Array::scalar_f32(guidance)?, stream)?,
                stream,
            )?;
            let current = packed.image.data.slice(
                &[0, 0],
                &[midpoint as i32, packed.image.data.shape()[1]],
                &[1, 1],
                stream,
            )?;
            Array::add(
                &current,
                &Array::multiply(&combined, &Array::scalar_f32(dt)?, stream)?,
                stream,
            )?
        } else {
            Array::add(
                &packed.image.data,
                &Array::multiply(&velocity, &Array::scalar_f32(dt)?, stream)?,
                stream,
            )?
        };
        packed.image.data = if spec.flow_map {
            next
        } else {
            Array::concatenate_axis(&[next.clone(), next], 0, stream)?
        };
        packed.image.data.eval()?;
        exec.progress("denoise", index as u32 + 1, total)
            .map_err(|error| Error::new("FLUX 3 sampler", error.to_string()))?;
        on_step(index as u32 + 1, &packed.image.data)?;
    }
    if spec.flow_map {
        Ok(packed.image.data.clone())
    } else {
        let midpoint = packed.image.bounds[0].1;
        packed.image.data.slice(
            &[0, 0],
            &[midpoint as i32, packed.image.data.shape()[1]],
            &[1, 1],
            stream,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_schedule_is_shifted_and_descends_to_zero() {
        let values = timesteps(16).unwrap();
        assert_eq!(values.len(), 17);
        assert_eq!(values[0], 1.0);
        assert_eq!(values[16], 0.0);
        assert!(values.windows(2).all(|pair| pair[0] > pair[1]));
        assert!((values[8] - 16.0 / 15.0).abs() > 0.1);
    }
}
