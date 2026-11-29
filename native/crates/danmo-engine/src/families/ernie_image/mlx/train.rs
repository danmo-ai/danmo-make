use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use danmo_contracts::{LoraTrainPreset, LoraTrainingRequest, LoraTrainingResult};
use danmo_mlx::{
    adamw_update_all, AdamWConfig, AdamWState, Array, CacheKey, Closure, Dtype, Error,
    LoraResidual, ModelCache, RandomKey, Result, Stream, ValueAndGrad,
};
use serde_json::json;

use super::config::ErnieConfig;
use super::dit::{self, BlockLinears, Prepared};
use super::{mistral, resident, session, vae};
use crate::error::EngineError;
use crate::train::{
    export_adamw_states, export_lora_adapters, flow_match_mse, init_lora_params, load_adamw_states,
    sample_discrete_sigma, FlowMatchTrainSchedule, LoraTrainParam, TrainEvent, TrainProgress,
};
use crate::weights::MlxWeights;

const DATASET_REPEAT: usize = 50;
const SLOTS: [(&str, &str); 4] = [
    ("self_attention.to_q", "to_q"),
    ("self_attention.to_k", "to_k"),
    ("self_attention.to_v", "to_v"),
    ("self_attention.to_out.0", "to_out.0"),
];

pub struct TrainJob {
    pub request: LoraTrainingRequest,
    pub preset: LoraTrainPreset,
    pub caption_ids: Vec<Vec<i32>>,
    pub empty_ids: Vec<i32>,
    pub images: Vec<Vec<f32>>,
    pub width: u32,
    pub height: u32,
    pub preview_steps: u32,
    pub scheduler_shift: f32,
    pub train_timesteps: f32,
    pub resume_adapter: Option<PathBuf>,
    pub work_dir: PathBuf,
    pub dit_key: CacheKey,
    pub text_key: CacheKey,
    pub vae_key: CacheKey,
}

fn mlx(error: Error) -> EngineError {
    EngineError::message(error.to_string())
}

struct TrainVariant {
    text: Array,
    prepared: Prepared,
}

struct TrainSample {
    latent: Array,
    captioned: TrainVariant,
}

struct TargetModule {
    name: String,
}

fn target_modules(
    config: &ErnieConfig,
    preset: &LoraTrainPreset,
) -> Result<(Vec<TargetModule>, Vec<[Option<usize>; 4]>)> {
    let layers = if preset.lora_blocks == -1 {
        config.layers
    } else if preset.lora_blocks >= 1 && preset.lora_blocks <= config.layers {
        preset.lora_blocks
    } else {
        return Err(Error::new(
            "ERNIE train",
            format!(
                "lora_blocks {} is outside -1 or 1..={}",
                preset.lora_blocks, config.layers
            ),
        ));
    };
    let mut modules = Vec::new();
    let mut slots = vec![[None; 4]; config.layers as usize];
    for layer in 0..layers {
        for (slot, (suffix, key)) in SLOTS.iter().enumerate() {
            if !preset.lora_module_keys.iter().any(|item| item == key) {
                continue;
            }
            slots[layer as usize][slot] = Some(modules.len());
            modules.push(TargetModule {
                name: format!("layers.{layer}.{suffix}"),
            });
        }
    }
    if modules.is_empty() {
        return Err(Error::new(
            "ERNIE train",
            "lora_module_keys selected no target modules",
        ));
    }
    Ok((modules, slots))
}

struct HostRng(u64);

impl HostRng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
struct TrainerState {
    step: u32,
    iterations: u32,
    preset: String,
    dataset: String,
    seed: u64,
    rank: u32,
    images: usize,
}

fn trainer_state_path(checkpoint: &Path) -> PathBuf {
    checkpoint.with_file_name(format!(
        "{}.state.json",
        checkpoint
            .file_stem()
            .map(|stem| stem.to_string_lossy())
            .unwrap_or_else(|| "trainer".into())
    ))
}

fn optimizer_path(checkpoint: &Path) -> PathBuf {
    checkpoint.with_file_name(format!(
        "{}.optim.safetensors",
        checkpoint
            .file_stem()
            .map(|stem| stem.to_string_lossy())
            .unwrap_or_else(|| "trainer".into())
    ))
}

fn write_trainer_state(checkpoint: &Path, state: &TrainerState) -> Result<()> {
    let text = serde_json::to_string_pretty(state)
        .map_err(|error| Error::new("ERNIE trainer state", error.to_string()))?;
    std::fs::write(trainer_state_path(checkpoint), text)
        .map_err(|error| Error::new("ERNIE trainer state", error.to_string()))
}

fn read_trainer_state(checkpoint: &Path) -> Result<Option<TrainerState>> {
    let path = trainer_state_path(checkpoint);
    if !path.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&path)
        .map_err(|error| Error::new("ERNIE trainer state", error.to_string()))?;
    let state = serde_json::from_str(&text).map_err(|error| {
        Error::new(
            "ERNIE trainer state",
            format!("{}: {error}", path.display()),
        )
    })?;
    Ok(Some(state))
}

fn resolve_start_step(state: Option<TrainerState>, job: &TrainJob) -> Result<u32> {
    let Some(state) = state else {
        return Ok(0);
    };
    let seed = job.request.seed.unwrap_or(42) as u64;
    let valid = state.preset == job.preset.id
        && state.dataset == job.request.dataset_id
        && state.seed == seed
        && state.rank == job.preset.lora_rank
        && state.images == job.images.len();
    if !valid {
        return Err(Error::new(
            "ERNIE train resume",
            "checkpoint preset, dataset, seed, rank, or image count does not match this run",
        ));
    }
    if state.iterations != job.preset.iterations {
        return Err(Error::new(
            "ERNIE train resume",
            format!(
                "checkpoint targets {} iterations but this run targets {}; match the recipe or start a fresh run",
                state.iterations, job.preset.iterations
            ),
        ));
    }
    if state.step >= job.preset.iterations {
        return Err(Error::new(
            "ERNIE train resume",
            format!(
                "checkpoint already completed {}/{} steps; nothing left to train",
                state.step, state.iterations
            ),
        ));
    }
    Ok(state.step)
}

fn epoch_order(seed: u64, epoch: u32, len: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..len * DATASET_REPEAT).map(|index| index % len).collect();
    let mut rng = HostRng(seed ^ 0xE0C4_A11C_5AA5_E55u64.wrapping_add(epoch as u64));
    for index in (1..order.len()).rev() {
        let other = (rng.next() % (index as u64 + 1)) as usize;
        order.swap(index, other);
    }
    order
}

fn step_rng(seed: u64, step: u32) -> HostRng {
    HostRng(
        seed ^ 0xD1B5_4A32_D192_ED03u64
            .wrapping_add((step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
    )
}

fn step_noise_key(seed: u64, step: u32) -> Result<RandomKey> {
    RandomKey::new(
        seed.wrapping_add(1)
            .wrapping_add((step as u64).wrapping_mul(0x85EB_CA6B)),
    )
}

fn prepare_variant(
    text_weights: &MlxWeights,
    text_config: super::config::MistralConfig,
    config: ErnieConfig,
    ids: &[i32],
    grid_h: i32,
    grid_w: i32,
    stream: &Stream,
) -> Result<TrainVariant> {
    let text =
        mistral::encode(text_weights, text_config, ids, stream)?.astype(Dtype::BFloat16, stream)?;
    text.eval()?;
    let prepared = Prepared::new(config, 1, grid_h, grid_w, &[ids.len() as i32], stream)?;
    Ok(TrainVariant { text, prepared })
}

fn prepare_samples(
    job: &TrainJob,
    text_weights: &MlxWeights,
    text_config: super::config::MistralConfig,
    vae_weights: &MlxWeights,
    config: ErnieConfig,
    stream: &Stream,
    progress: &TrainProgress,
) -> Result<(Vec<TrainSample>, TrainVariant)> {
    let grid_h = (job.height / 16) as i32;
    let grid_w = (job.width / 16) as i32;
    let empty = prepare_variant(
        text_weights,
        text_config,
        config,
        &job.empty_ids,
        grid_h,
        grid_w,
        stream,
    )?;
    let mut samples = Vec::with_capacity(job.images.len());
    for (index, pixels) in job.images.iter().enumerate() {
        let image = Array::from_f32_slice(pixels, &[1, 3, job.height as i32, job.width as i32])?;
        let latent = vae::encode(vae_weights, &image, stream)?;
        if latent.shape() != vec![1, 128, grid_h, grid_w] || latent.dtype() != Dtype::Float32 {
            return Err(Error::new(
                "ERNIE train encode",
                format!(
                    "VAE returned shape {:?} / {:?}, expected [1, 128, {grid_h}, {grid_w}] / Float32",
                    latent.shape(),
                    latent.dtype()
                ),
            ));
        }
        latent.eval()?;
        let captioned = prepare_variant(
            text_weights,
            text_config,
            config,
            &job.caption_ids[index],
            grid_h,
            grid_w,
            stream,
        )?;
        samples.push(TrainSample { latent, captioned });
        progress(TrainEvent::Phase(format!(
            "encode cache {}/{} images",
            index + 1,
            job.images.len()
        )));
    }
    Ok((samples, empty))
}

struct VariantClosures {
    n_train: usize,
    vag: ValueAndGrad,
}

fn checkpointed_block(
    weights: &MlxWeights,
    config: ErnieConfig,
    layer: i32,
    slot_params: [Option<usize>; 4],
    param_scales: &[f32],
    prepared: Prepared,
    stream: &Stream,
) -> Result<Closure> {
    let weights = weights.clone();
    let prefix = format!("layers.{layer}");
    let names: Vec<String> = SLOTS
        .iter()
        .map(|(suffix, _)| format!("{prefix}.{suffix}.weight"))
        .collect();
    let local: Vec<Option<usize>> = {
        let mut next = 0usize;
        slot_params
            .iter()
            .map(|slot| {
                slot.map(|_| {
                    let index = next;
                    next += 1;
                    index
                })
            })
            .collect()
    };
    let scales: Vec<f32> = slot_params
        .iter()
        .filter_map(|slot| slot.map(|global| param_scales[global]))
        .collect();
    Closure::new(stream.clone(), move |inputs, call_stream| {
        let result = (|| -> Result<Array> {
            let mut linears: BlockLinears = [None, None, None, None];
            for slot in 0..4 {
                if let Some(index) = local[slot] {
                    linears[slot] =
                        Some(weights.linear(&names[slot])?.with_loras(vec![LoraResidual {
                            a: inputs[7 + index * 2].clone(),
                            b: inputs[7 + index * 2 + 1].clone(),
                            scale: scales[index],
                        }]));
                }
            }
            let mods: [Array; 6] = inputs[1..7]
                .iter()
                .cloned()
                .collect::<Vec<_>>()
                .try_into()
                .map_err(|_| Error::new("ERNIE train block", "expected six modulation inputs"))?;
            dit::block(
                &weights,
                config,
                layer,
                &inputs[0],
                &mods,
                &prepared,
                Some(&linears),
                call_stream,
            )
        })();
        if let Err(error) = &result {
            eprintln!("ERNIE checkpoint block {layer} failed: {error}");
        }
        result
    })?
    .checkpoint()
}

fn variant_closures(
    cache: &mut HashMap<i32, Rc<VariantClosures>>,
    variant: &TrainVariant,
    weights: &MlxWeights,
    config: ErnieConfig,
    layer_slots: &[[Option<usize>; 4]],
    param_scales: &[f32],
    n_train: usize,
    train_timesteps: f32,
    stream: &Stream,
) -> Result<Rc<VariantClosures>> {
    let key = variant.text.shape()[1];
    if let Some(existing) = cache.get(&key) {
        return Ok(existing.clone());
    }
    let mut blocks = Vec::with_capacity(config.layers as usize);
    for layer in 0..config.layers {
        blocks.push(checkpointed_block(
            weights,
            config,
            layer,
            layer_slots[layer as usize],
            param_scales,
            variant.prepared.clone(),
            stream,
        )?);
    }
    let weights = weights.clone();
    let model_dtype = weights.tensor("x_embedder.proj.weight")?.dtype();
    let prepared = variant.prepared.clone();
    let grid_h = prepared.image_grid().0;
    let grid_w = prepared.image_grid().1;
    let blocks = Rc::new(blocks);
    let slots = Rc::new(layer_slots.to_vec());
    let closure = Closure::new(stream.clone(), move |inputs, call_stream| {
        let result = (|| -> Result<Array> {
            let x0 = &inputs[n_train];
            let eps = &inputs[n_train + 1];
            let timestep = &inputs[n_train + 2];
            let train_weight = &inputs[n_train + 3];
            let text = &inputs[n_train + 4];
            let sigma = Array::divide(
                timestep,
                &Array::from_f32_slice(&[train_timesteps], &[])?
                    .astype(timestep.dtype(), call_stream)?,
                call_stream,
            )?;
            let one = Array::from_f32_slice(&[1.0], &[])?.astype(sigma.dtype(), call_stream)?;
            let clean = Array::multiply(
                x0,
                &Array::subtract(&one, &sigma, call_stream)?,
                call_stream,
            )?;
            let noise = Array::multiply(eps, &sigma, call_stream)?;
            let x_t = Array::add(&clean, &noise, call_stream)?.astype(model_dtype, call_stream)?;
            let text = text.astype(model_dtype, call_stream)?;
            let mut hidden =
                dit::input_tokens(&weights, config, &x_t, &text, &prepared, call_stream)?;
            let (conditioning, mods) =
                dit::timestep_conditioning(&weights, config, timestep, x_t.dtype(), call_stream)?;
            for (layer, block) in blocks.iter().enumerate() {
                let mut block_inputs = vec![hidden.clone()];
                block_inputs.extend(mods.iter().cloned());
                for slot in slots[layer] {
                    if let Some(global) = slot {
                        block_inputs.push(inputs[global * 2].clone());
                        block_inputs.push(inputs[global * 2 + 1].clone());
                    }
                }
                hidden = block.apply(&block_inputs)?;
            }
            let prediction = dit::final_velocity(
                &weights,
                config,
                &hidden,
                &conditioning,
                &prepared,
                grid_h,
                grid_w,
                call_stream,
            )?
            .astype(Dtype::Float32, call_stream)?;
            let loss = flow_match_mse(&prediction, x0, eps, call_stream)?;
            Array::multiply(&loss, train_weight, call_stream)
        })();
        if let Err(error) = &result {
            eprintln!("ERNIE training closure failed: {error}");
        }
        result
    })?;
    let argnums: Vec<i32> = (0..n_train as i32).collect();
    let vag = ValueAndGrad::new(closure, &argnums)?;
    let built = Rc::new(VariantClosures { n_train, vag });
    cache.insert(key, built.clone());
    Ok(built)
}

fn loss_gradients(
    shared: &VariantClosures,
    variant: &TrainVariant,
    params: &[LoraTrainParam],
    x0: &Array,
    eps: &Array,
    sigma: f32,
    train_timesteps: f32,
    train_weight: f32,
    stream: &Stream,
) -> Result<(f32, Vec<Array>)> {
    let n_train = shared.n_train;
    let mut inputs = Vec::with_capacity(n_train + 5);
    for param in params {
        inputs.push(param.a.clone());
        inputs.push(param.b.clone());
    }
    inputs.push(x0.clone());
    inputs.push(eps.clone());
    inputs.push(Array::from_f32_slice(&[sigma * train_timesteps], &[1])?);
    inputs.push(Array::scalar_f32(train_weight)?);
    inputs.push(variant.text.clone());
    let (values, grads) = shared.vag.apply(&inputs)?;
    if values.len() != 1 || grads.len() != n_train {
        return Err(Error::new(
            "ERNIE train gradients",
            format!(
                "value_and_grad returned {} values / {} grads (expected 1 / {n_train})",
                values.len(),
                grads.len()
            ),
        ));
    }
    let loss = values[0].to_vec_f32(stream)?[0];
    if !loss.is_finite() {
        return Err(Error::new(
            "ERNIE train",
            format!("non-finite loss: {loss}"),
        ));
    }
    Ok((loss, grads))
}

fn validate_gradients(grads: &[Array], include_a: bool, stream: &Stream) -> Result<()> {
    for (index, grad) in grads.iter().enumerate() {
        let values = grad.to_vec_f32(stream)?;
        if values.iter().any(|value| !value.is_finite()) {
            return Err(Error::new(
                "ERNIE train gradients",
                format!("non-finite gradient on LoRA factor {index}"),
            ));
        }
        if (include_a || index % 2 == 1) && !values.iter().any(|value| *value != 0.0) {
            return Err(Error::new(
                "ERNIE train gradients",
                format!("zero gradient on LoRA factor {index}"),
            ));
        }
    }
    Ok(())
}

fn update_params(
    params: &mut [LoraTrainParam],
    grads: &[Array],
    states: &mut [AdamWState],
    adam: &AdamWConfig,
    stream: &Stream,
) -> Result<()> {
    let mut flat = Vec::with_capacity(params.len() * 2);
    for param in params.iter() {
        flat.push(param.a.clone());
        flat.push(param.b.clone());
    }
    adamw_update_all(&mut flat, grads, states, adam, stream)?;
    for (index, param) in params.iter_mut().enumerate() {
        param.a = flat[index * 2].clone();
        param.b = flat[index * 2 + 1].clone();
    }
    Ok(())
}

fn resume_params(path: &Path, params: &mut [LoraTrainParam]) -> Result<()> {
    let layout: Vec<(String, i64, i64)> = params
        .iter()
        .map(|param| {
            (
                format!("{}.weight", param.module),
                param.in_dim as i64,
                param.out_dim as i64,
            )
        })
        .collect();
    let file = crate::weights::LoraFile {
        id: "resume".into(),
        path: path.to_path_buf(),
        weight: 1.0,
    };
    let factors = crate::weights::load_lora_factors(&[file], &layout)
        .map_err(|error| Error::new("ERNIE train resume", error.to_string()))?;
    let mut covered = vec![false; params.len()];
    for factor in factors {
        let target = factor.target.trim_end_matches(".weight");
        let index = params
            .iter()
            .position(|param| param.module == target)
            .ok_or_else(|| {
                Error::new(
                    "ERNIE train resume",
                    format!("{} is not a selected module", factor.target),
                )
            })?;
        let param = &mut params[index];
        if factor.rank != param.rank as i64
            || factor.in_dim != param.in_dim as i64
            || factor.out_dim != param.out_dim as i64
        {
            return Err(Error::new(
                "ERNIE train resume",
                format!(
                    "{} shape does not match the selected rank and dimensions",
                    param.module
                ),
            ));
        }
        param.a = Array::from_f32_slice(&factor.a, &[param.rank, param.in_dim])?;
        param.b = Array::from_f32_slice(&factor.b, &[param.out_dim, param.rank])?;
        param.scale = factor.scale;
        covered[index] = true;
    }
    if covered.iter().any(|covered| !covered) {
        return Err(Error::new(
            "ERNIE train resume",
            "adapter does not contain every selected target module",
        ));
    }
    Ok(())
}

fn write_optimizer(
    checkpoint: &Path,
    params: &[LoraTrainParam],
    states: &[AdamWState],
    stream: &Stream,
) -> std::result::Result<(), EngineError> {
    export_adamw_states(&optimizer_path(checkpoint), params, states, stream)
}

fn resume_optimizer(
    checkpoint: &Path,
    params: &[LoraTrainParam],
    states: &mut [AdamWState],
    step: u32,
    stream: &Stream,
) -> Result<()> {
    let path = optimizer_path(checkpoint);
    if !path.is_file() {
        return Err(Error::new(
            "ERNIE train resume",
            format!("optimizer state {} is missing", path.display()),
        ));
    }
    load_adamw_states(&path, params, states, step, stream)
}

fn trainer_state(job: &TrainJob, step: u32) -> TrainerState {
    TrainerState {
        step,
        iterations: job.preset.iterations,
        preset: job.preset.id.clone(),
        dataset: job.request.dataset_id.clone(),
        seed: job.request.seed.unwrap_or(42) as u64,
        rank: job.preset.lora_rank,
        images: job.images.len(),
    }
}

fn write_checkpoint(
    job: &TrainJob,
    path: &Path,
    params: &[LoraTrainParam],
    states: &[AdamWState],
    step: u32,
    stream: &Stream,
) -> std::result::Result<(), EngineError> {
    export_lora_adapters(path, params, stream)?;
    write_optimizer(path, params, states, stream)?;
    write_trainer_state(path, &trainer_state(job, step)).map_err(mlx)
}

fn append_loss_history_line(path: &Path, point: &serde_json::Value) -> Result<()> {
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|error| Error::new("ERNIE train loss history", error.to_string()))?;
    writeln!(file, "{point}")
        .map_err(|error| Error::new("ERNIE train loss history", error.to_string()))
}

fn write_progress_preview(
    cache: &mut ModelCache,
    job: &TrainJob,
    sample: &TrainSample,
    empty: &TrainVariant,
    adapter: &Path,
    step: u32,
    stream: &Stream,
) -> std::result::Result<String, EngineError> {
    use crate::contract::{ExecutionContext, NoopObserver};
    use crate::weights::LoraFile;
    use std::sync::Arc;

    let positive_len = sample.captioned.text.shape()[1];
    let negative_len = empty.text.shape()[1];
    let text = session::pad_text(
        sample.captioned.text.to_vec_f32(stream).map_err(mlx)?,
        positive_len,
        Some(empty.text.to_vec_f32(stream).map_err(mlx)?),
        negative_len,
        sample.captioned.text.shape()[2],
    );
    let config = ErnieConfig::load(Path::new(&job.dit_key.id)).map_err(EngineError::message)?;
    let sigmas = super::super::schedule(job.preview_steps, job.scheduler_shift)
        .map_err(EngineError::message)?;
    let loras = vec![LoraFile {
        id: format!("train-progress-{step}"),
        path: adapter.to_path_buf(),
        weight: job.preset.inference.lora_weight,
    }];
    let exec = ExecutionContext::new(format!("train-progress-{step}"), Arc::new(NoopObserver));
    let latents = session::denoise(
        cache,
        &job.dit_key,
        &job.vae_key,
        config,
        &text,
        &sigmas,
        (job.height / 16) as i32,
        (job.width / 16) as i32,
        job.request.seed.unwrap_or(42) as u64,
        job.preset.inference.guidance,
        job.train_timesteps,
        &loras,
        &exec,
        stream,
    )
    .map_err(mlx)?;
    let pixels = vae::decode(
        &resident::resident(cache, &job.vae_key, resident::Component::Vae, stream).map_err(mlx)?,
        &latents,
        (job.height / 16) as i32,
        (job.width / 16) as i32,
        job.width,
        job.height,
        stream,
    )
    .map_err(mlx)?;
    let out = job
        .work_dir
        .join("progress")
        .join(format!("step-{step:05}.png"));
    std::fs::write(
        &out,
        crate::common::png::encode_rgb(job.width, job.height, &pixels),
    )
    .map_err(|error| EngineError::message(error.to_string()))?;
    Ok(out.display().to_string())
}

pub fn train_on_executor(
    job: TrainJob,
    stream: &Stream,
    cache: &mut ModelCache,
    progress: TrainProgress,
) -> std::result::Result<LoraTrainingResult, EngineError> {
    let _ = danmo_mlx::reset_peak_memory();
    let config = ErnieConfig::load(Path::new(&job.dit_key.id)).map_err(EngineError::message)?;
    let text_config = super::config::MistralConfig::load_text_encoder(Path::new(&job.text_key.id))
        .map_err(EngineError::message)?;
    let weights = resident::resident(
        cache,
        &job.dit_key,
        resident::Component::Transformer,
        stream,
    )
    .map_err(mlx)?;
    let text = resident::resident(
        cache,
        &job.text_key,
        resident::Component::TextEncoder,
        stream,
    )
    .map_err(mlx)?;
    let vae_weights =
        resident::resident(cache, &job.vae_key, resident::Component::Vae, stream).map_err(mlx)?;
    for (component, weights) in [
        ("transformer", &weights),
        ("text encoder", &text),
        ("vae", &vae_weights),
    ] {
        if weights.packed_names().next().is_some() {
            return Err(EngineError::message(format!(
                "ERNIE LoRA training needs a dense bundle; the {component} contains quantized tensors"
            )));
        }
    }

    progress(TrainEvent::Phase(
        "encoding dataset latents and Mistral penultimate-layer captions (PE disabled)".into(),
    ));
    let (samples, empty) = prepare_samples(
        &job,
        &text,
        text_config,
        &vae_weights,
        config,
        stream,
        &progress,
    )
    .map_err(mlx)?;
    resident::unload(cache, &job.text_key);
    drop(text);

    let (modules, layer_slots) = target_modules(&config, &job.preset).map_err(mlx)?;
    let rank = job.preset.lora_rank as i32;
    let seed = job.request.seed.unwrap_or(42) as u64;
    let init_key = RandomKey::new(seed).map_err(mlx)?;
    let mut params = Vec::with_capacity(modules.len());
    for module in &modules {
        params.push(
            init_lora_params(
                &module.name,
                config.hidden,
                config.hidden,
                rank,
                rank as f32,
                &init_key,
                stream,
            )
            .map_err(mlx)?,
        );
    }
    let mut start_step = 0;
    let mut states = Vec::with_capacity(params.len() * 2);
    for param in &params {
        states.push(AdamWState::zeros_like(&param.a, stream).map_err(mlx)?);
        states.push(AdamWState::zeros_like(&param.b, stream).map_err(mlx)?);
    }
    if let Some(path) = &job.resume_adapter {
        resume_params(path, &mut params).map_err(mlx)?;
        let state = read_trainer_state(path).map_err(mlx)?;
        start_step = resolve_start_step(state.clone(), &job).map_err(mlx)?;
        if state.is_some() {
            resume_optimizer(path, &params, &mut states, start_step, stream).map_err(mlx)?;
            progress(TrainEvent::Phase(format!(
                "resumed LoRA and AdamW state from {} at step {}/{}",
                path.display(),
                start_step,
                job.preset.iterations
            )));
        } else {
            progress(TrainEvent::Phase(format!(
                "warm-started LoRA factors from {} (no trainer state)",
                path.display()
            )));
        }
    }
    let param_scales: Vec<f32> = params.iter().map(|param| param.scale).collect();
    let schedule = FlowMatchTrainSchedule::shifted(1000, job.preset.train_sigma_shift);
    if job.preset.sigma_bias != "discrete" {
        return Err(EngineError::message(format!(
            "ERNIE SFT requires the discrete DiffSynth schedule, got {:?}",
            job.preset.sigma_bias
        )));
    }
    let adam = AdamWConfig {
        learning_rate: job.preset.learning_rate,
        ..AdamWConfig::default()
    };
    let iterations = job.preset.iterations;
    let adapter_dir = job.work_dir.join("adapters");
    std::fs::create_dir_all(&adapter_dir)
        .map_err(|error| EngineError::message(error.to_string()))?;
    std::fs::create_dir_all(job.work_dir.join("progress"))
        .map_err(|error| EngineError::message(error.to_string()))?;
    let loss_path = job.work_dir.join("loss_history.jsonl");
    if start_step == 0 {
        let _ = std::fs::remove_file(&loss_path);
    }
    let mut loss_history = Vec::new();
    let mut checkpoints = Vec::new();
    let mut closure_cache = HashMap::new();
    let epoch_len = samples.len() * DATASET_REPEAT;
    let mut order_cache: (u32, Vec<usize>) = (u32::MAX, Vec::new());
    progress(TrainEvent::Phase(format!(
        "training: {iterations} iterations, rank {rank}, {} target modules, {} images, shift {}, gradient checkpointing on",
        params.len(),
        samples.len(),
        job.preset.train_sigma_shift
    )));

    for step in start_step..iterations {
        let epoch = step as usize / epoch_len;
        if order_cache.0 != epoch as u32 {
            order_cache = (epoch as u32, epoch_order(seed, epoch as u32, samples.len()));
        }
        let sample = &samples[order_cache.1[step as usize % epoch_len]];
        let mut rng = step_rng(seed, step);
        let variant = if rng.unit() < job.preset.caption_dropout {
            &empty
        } else {
            &sample.captioned
        };
        let (sigma, train_weight, _) = sample_discrete_sigma(&schedule, rng.unit());
        let eps = step_noise_key(seed, step)
            .map_err(mlx)?
            .normal(&sample.latent.shape(), Dtype::Float32, stream)
            .map_err(mlx)?;
        let shared = variant_closures(
            &mut closure_cache,
            variant,
            &weights,
            config,
            &layer_slots,
            &param_scales,
            params.len() * 2,
            job.train_timesteps,
            stream,
        )
        .map_err(mlx)?;
        let (loss, grads) = loss_gradients(
            &shared,
            variant,
            &params,
            &sample.latent,
            &eps,
            sigma,
            job.train_timesteps,
            train_weight,
            stream,
        )
        .map_err(mlx)?;
        if step < 2 {
            validate_gradients(&grads, step == 1, stream).map_err(mlx)?;
            if step == 1 {
                progress(TrainEvent::Phase(format!(
                    "gradient check passed for all {} LoRA A/B factors; frozen base weights are not gradient inputs",
                    grads.len()
                )));
            }
        }
        update_params(&mut params, &grads, &mut states, &adam, stream).map_err(mlx)?;
        let point = json!({ "step": step + 1, "loss": loss, "sigma": sigma, "timestep": sigma * job.train_timesteps });
        loss_history.push(point.clone());
        append_loss_history_line(&loss_path, &point).map_err(mlx)?;
        progress(TrainEvent::Step {
            step: step + 1,
            total: iterations,
            loss,
        });

        let done = step + 1;
        let checkpoint_hit = done % job.preset.checkpoint_every.max(1) == 0 && done < iterations;
        let progress_hit = done % job.preset.progress_every.max(1) == 0;
        let mut preview_adapter = None;
        if checkpoint_hit {
            let path = adapter_dir.join(format!("checkpoint-{done}.safetensors"));
            write_checkpoint(&job, &path, &params, &states, done, stream)?;
            checkpoints.push(path.display().to_string());
            progress(TrainEvent::Checkpoint(path.display().to_string()));
            preview_adapter = Some(path);
        }
        if progress_hit {
            let adapter = match preview_adapter {
                Some(path) => path,
                None => {
                    let path = adapter_dir.join(format!("progress-{done}.safetensors"));
                    export_lora_adapters(&path, &params, stream)?;
                    path
                }
            };
            match write_progress_preview(cache, &job, sample, &empty, &adapter, done, stream) {
                Ok(png) => progress(TrainEvent::Phase(format!(
                    "progress preview written to {png}"
                ))),
                Err(error) => progress(TrainEvent::Phase(format!(
                    "progress preview failed (non-fatal): {error}"
                ))),
            }
        }
    }

    let final_path = adapter_dir.join("final_adapters.safetensors");
    write_checkpoint(&job, &final_path, &params, &states, iterations, stream)?;
    checkpoints.push(final_path.display().to_string());
    let preview_sample = samples
        .first()
        .ok_or_else(|| EngineError::message("training dataset is empty"))?;
    match write_progress_preview(
        cache,
        &job,
        preview_sample,
        &empty,
        &final_path,
        iterations,
        stream,
    ) {
        Ok(png) => progress(TrainEvent::Phase(format!(
            "progress preview written to {png}"
        ))),
        Err(error) => progress(TrainEvent::Phase(format!(
            "progress preview failed (non-fatal): {error}"
        ))),
    }
    let peak_gib = danmo_mlx::peak_memory()
        .map(|bytes| bytes as f64 / (1u64 << 30) as f64)
        .unwrap_or(f64::NAN);
    progress(TrainEvent::Phase(format!(
        "peak MLX memory {peak_gib:.1} GiB"
    )));

    let config_path = adapter_dir.join("lora_config.json");
    let config_json = json!({
        "base_model": "ernie-image",
        "preset": job.preset.id,
        "source_recipe": "DiffSynth-Studio/examples/ernie_image/model_training/lora/ERNIE-Image.sh",
        "dataset_repeat": DATASET_REPEAT,
        "num_epochs": 5,
        "lora_rank": job.preset.lora_rank,
        "lora_blocks": job.preset.lora_blocks,
        "lora_module_keys": job.preset.lora_module_keys,
        "learning_rate": job.preset.learning_rate,
        "gradient_checkpointing": true,
        "use_pe": false,
        "inference": job.preset.inference,
        "train_sigma_shift": job.preset.train_sigma_shift,
        "sigma_bias": job.preset.sigma_bias,
        "caption_dropout": job.preset.caption_dropout,
        "resolution": job.preset.resolution,
        "iterations": iterations,
        "preview_steps": job.preview_steps,
    });
    std::fs::write(
        &config_path,
        serde_json::to_string_pretty(&config_json)
            .map_err(|error| EngineError::message(error.to_string()))?,
    )
    .map_err(|error| EngineError::message(error.to_string()))?;
    let output_name = if job.request.output_name.trim().is_empty() {
        format!("ernie-image-{}", job.request.dataset_id)
    } else {
        job.request.output_name.clone()
    };
    Ok(LoraTrainingResult {
        adapter_path: final_path.display().to_string(),
        user_lora_id: String::new(),
        output_name,
        loss_history,
        needs_candidate_evaluation: true,
        checkpoints,
        inference: Some(job.preset.inference.clone()),
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::weights::LoraFile;
    use serde_json::json;

    fn tiny_config() -> ErnieConfig {
        ErnieConfig {
            layers: 1,
            ..ErnieConfig::smoke()
        }
    }

    fn matrix(tensors: &mut BTreeMap<String, Array>, name: String, rows: i32, cols: i32) {
        let values: Vec<f32> = (0..rows * cols)
            .map(|index| ((index % 13) as f32 - 6.0) * 0.005)
            .collect();
        tensors.insert(name, Array::from_f32_slice(&values, &[rows, cols]).unwrap());
    }

    fn vector(tensors: &mut BTreeMap<String, Array>, name: String, len: i32, value: f32) {
        tensors.insert(
            name,
            Array::from_f32_slice(&vec![value; len as usize], &[len]).unwrap(),
        );
    }

    fn tiny_weights(config: ErnieConfig) -> MlxWeights {
        let mut tensors = BTreeMap::new();
        let conv: Vec<f32> = (0..config.hidden * config.in_channels)
            .map(|index| ((index % 7) as f32 - 3.0) * 0.01)
            .collect();
        tensors.insert(
            "x_embedder.proj.weight".into(),
            Array::from_f32_slice(&conv, &[config.hidden, config.in_channels, 1, 1]).unwrap(),
        );
        vector(
            &mut tensors,
            "x_embedder.proj.bias".into(),
            config.hidden,
            0.0,
        );
        matrix(
            &mut tensors,
            "text_proj.weight".into(),
            config.hidden,
            config.text_dim,
        );
        for name in ["time_embedding.linear_1", "time_embedding.linear_2"] {
            matrix(
                &mut tensors,
                format!("{name}.weight"),
                config.hidden,
                config.hidden,
            );
            vector(&mut tensors, format!("{name}.bias"), config.hidden, 0.0);
        }
        matrix(
            &mut tensors,
            "adaLN_modulation.1.weight".into(),
            config.hidden * 6,
            config.hidden,
        );
        vector(
            &mut tensors,
            "adaLN_modulation.1.bias".into(),
            config.hidden * 6,
            0.0,
        );
        for layer in 0..config.layers {
            let prefix = format!("layers.{layer}");
            for norm in ["adaLN_sa_ln.weight", "adaLN_mlp_ln.weight"] {
                vector(&mut tensors, format!("{prefix}.{norm}"), config.hidden, 1.0);
            }
            for name in ["to_q", "to_k", "to_v"] {
                matrix(
                    &mut tensors,
                    format!("{prefix}.self_attention.{name}.weight"),
                    config.hidden,
                    config.hidden,
                );
            }
            for norm in ["norm_q.weight", "norm_k.weight"] {
                vector(
                    &mut tensors,
                    format!("{prefix}.self_attention.{norm}"),
                    config.head_dim,
                    1.0,
                );
            }
            matrix(
                &mut tensors,
                format!("{prefix}.self_attention.to_out.0.weight"),
                config.hidden,
                config.hidden,
            );
            matrix(
                &mut tensors,
                format!("{prefix}.mlp.gate_proj.weight"),
                config.intermediate,
                config.hidden,
            );
            matrix(
                &mut tensors,
                format!("{prefix}.mlp.up_proj.weight"),
                config.intermediate,
                config.hidden,
            );
            matrix(
                &mut tensors,
                format!("{prefix}.mlp.linear_fc2.weight"),
                config.hidden,
                config.intermediate,
            );
        }
        matrix(
            &mut tensors,
            "final_norm.linear.weight".into(),
            config.hidden * 2,
            config.hidden,
        );
        vector(
            &mut tensors,
            "final_norm.linear.bias".into(),
            config.hidden * 2,
            0.0,
        );
        matrix(
            &mut tensors,
            "final_linear.weight".into(),
            config.out_channels,
            config.hidden,
        );
        vector(
            &mut tensors,
            "final_linear.bias".into(),
            config.out_channels,
            0.0,
        );
        MlxWeights::from_dense(tensors)
    }

    fn tiny_preset() -> LoraTrainPreset {
        let mut preset =
            danmo_contracts::resolve_lora_train_preset("ernie-sft", "ernie-image").unwrap();
        preset.lora_rank = 2;
        preset.iterations = 6;
        preset.checkpoint_every = 3;
        preset.progress_every = 100;
        preset
    }

    fn tiny_job(preset: LoraTrainPreset) -> TrainJob {
        TrainJob {
            request: LoraTrainingRequest {
                base_model: "ernie-image".into(),
                dataset_id: "tiny".into(),
                preset: "ernie-sft".into(),
                output_name: "tiny".into(),
                auto_register: false,
                priority: "normal".into(),
                seed: Some(7),
                face_crop: Some("off".into()),
                resume_task_id: String::new(),
                resume_checkpoint: String::new(),
                metadata: json!({}),
            },
            preset,
            caption_ids: vec![vec![1, 2, 3]],
            empty_ids: vec![1, 2],
            images: vec![Vec::new()],
            width: 32,
            height: 32,
            preview_steps: 1,
            scheduler_shift: 4.0,
            train_timesteps: 1000.0,
            resume_adapter: None,
            work_dir: PathBuf::new(),
            dit_key: CacheKey {
                id: String::new(),
                revision: danmo_mlx::CacheRevision {
                    length: 0,
                    modified_ns: 0,
                    mix: 0,
                },
            },
            text_key: CacheKey {
                id: String::new(),
                revision: danmo_mlx::CacheRevision {
                    length: 0,
                    modified_ns: 0,
                    mix: 0,
                },
            },
            vae_key: CacheKey {
                id: String::new(),
                revision: danmo_mlx::CacheRevision {
                    length: 0,
                    modified_ns: 0,
                    mix: 0,
                },
            },
        }
    }

    fn tiny_variant(config: ErnieConfig, stream: &Stream) -> TrainVariant {
        let text = Array::from_f32_slice(&vec![0.1; 18], &[1, 3, config.text_dim])
            .unwrap()
            .astype(Dtype::BFloat16, stream)
            .unwrap();
        let prepared = Prepared::new(config, 1, 2, 2, &[3], stream).unwrap();
        TrainVariant { text, prepared }
    }

    fn tiny_x0(stream: &Stream) -> Array {
        let values: Vec<f32> = (0..16).map(|value| value as f32 * 0.02 - 0.1).collect();
        Array::from_f32_slice(&values, &[1, 4, 2, 2])
            .unwrap()
            .astype(Dtype::Float32, stream)
            .unwrap()
    }

    fn tiny_params(
        config: &ErnieConfig,
        preset: &LoraTrainPreset,
        stream: &Stream,
    ) -> (Vec<LoraTrainParam>, Vec<[Option<usize>; 4]>) {
        let (modules, slots) = target_modules(config, preset).unwrap();
        let key = RandomKey::new(7).unwrap();
        let params = modules
            .iter()
            .map(|module| {
                init_lora_params(
                    &module.name,
                    config.hidden,
                    config.hidden,
                    2,
                    2.0,
                    &key,
                    stream,
                )
                .unwrap()
            })
            .collect();
        (params, slots)
    }

    fn tiny_shared(
        weights: &MlxWeights,
        config: ErnieConfig,
        variant: &TrainVariant,
        slots: &[[Option<usize>; 4]],
        params: &[LoraTrainParam],
        stream: &Stream,
    ) -> Rc<VariantClosures> {
        let scales: Vec<f32> = params.iter().map(|param| param.scale).collect();
        variant_closures(
            &mut HashMap::new(),
            variant,
            weights,
            config,
            slots,
            &scales,
            params.len() * 2,
            1000.0,
            stream,
        )
        .unwrap()
    }

    fn tiny_states(params: &[LoraTrainParam], stream: &Stream) -> Vec<AdamWState> {
        let mut states = Vec::new();
        for param in params {
            states.push(AdamWState::zeros_like(&param.a, stream).unwrap());
            states.push(AdamWState::zeros_like(&param.b, stream).unwrap());
        }
        states
    }

    fn tiny_loss(
        shared: &VariantClosures,
        variant: &TrainVariant,
        params: &[LoraTrainParam],
        x0: &Array,
        step: u32,
        stream: &Stream,
    ) -> (f32, Vec<Array>) {
        let eps = step_noise_key(7, step)
            .unwrap()
            .normal(&x0.shape(), Dtype::Float32, stream)
            .unwrap();
        loss_gradients(shared, variant, params, x0, &eps, 0.5, 1000.0, 1.0, stream).unwrap()
    }

    fn gradient_probe(stream: Stream) {
        let config = tiny_config();
        let weights = tiny_weights(config);
        let preset = tiny_preset();
        let variant = tiny_variant(config, &stream);
        let x0 = tiny_x0(&stream);
        let (mut params, slots) = tiny_params(&config, &preset, &stream);
        let shared = tiny_shared(&weights, config, &variant, &slots, &params, &stream);
        let mut states = tiny_states(&params, &stream);
        let timestep = Array::from_f32_slice(&[500.0], &[1]).unwrap();
        let before = dit::forward(
            &weights,
            config,
            &x0,
            &timestep,
            &variant.text,
            &variant.prepared,
            &stream,
        )
        .unwrap()
        .to_vec_f32(&stream)
        .unwrap();

        let (_, grads) = tiny_loss(&shared, &variant, &params, &x0, 0, &stream);
        assert_eq!(grads.len(), 8);
        validate_gradients(&grads, false, &stream).unwrap();
        let adam = AdamWConfig {
            learning_rate: 1e-3,
            ..AdamWConfig::default()
        };
        update_params(&mut params, &grads, &mut states, &adam, &stream).unwrap();
        let (_, grads) = tiny_loss(&shared, &variant, &params, &x0, 1, &stream);
        validate_gradients(&grads, true, &stream).unwrap();
        for (index, grad) in grads.iter().enumerate() {
            let expected = if index % 2 == 0 {
                params[index / 2].a.shape()
            } else {
                params[index / 2].b.shape()
            };
            assert_eq!(grad.shape(), expected);
        }
        update_params(&mut params, &grads, &mut states, &adam, &stream).unwrap();
        let after = dit::forward(
            &weights,
            config,
            &x0,
            &timestep,
            &variant.text,
            &variant.prepared,
            &stream,
        )
        .unwrap()
        .to_vec_f32(&stream)
        .unwrap();
        assert_eq!(before, after, "frozen DiT weights changed during training");
    }

    #[test]
    fn cpu_every_selected_lora_factor_has_gradient_and_base_is_frozen() {
        gradient_probe(Stream::cpu().unwrap());
    }

    #[cfg(feature = "mlx-metal")]
    #[test]
    fn metal_every_selected_lora_factor_has_gradient_and_base_is_frozen() {
        gradient_probe(Stream::gpu().unwrap());
    }

    fn checkpoint_resume_probe(stream: Stream) {
        let config = tiny_config();
        let weights = tiny_weights(config);
        let preset = tiny_preset();
        let job = tiny_job(preset.clone());
        let variant = tiny_variant(config, &stream);
        let x0 = tiny_x0(&stream);
        let (mut full_params, slots) = tiny_params(&config, &preset, &stream);
        let shared = tiny_shared(&weights, config, &variant, &slots, &full_params, &stream);
        let mut full_states = tiny_states(&full_params, &stream);
        let adam = AdamWConfig {
            learning_rate: 1e-3,
            ..AdamWConfig::default()
        };
        let dir = std::env::temp_dir().join(format!(
            "ernie-resume-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let checkpoint = dir.join("checkpoint-3.safetensors");
        let mut full_losses = Vec::new();
        for step in 0..6 {
            let (loss, grads) = tiny_loss(&shared, &variant, &full_params, &x0, step, &stream);
            full_losses.push(loss);
            update_params(&mut full_params, &grads, &mut full_states, &adam, &stream).unwrap();
            if step == 2 {
                write_checkpoint(&job, &checkpoint, &full_params, &full_states, 3, &stream)
                    .unwrap();
            }
        }
        assert!(optimizer_path(&checkpoint).is_file());
        assert!(trainer_state_path(&checkpoint).is_file());

        let (mut resumed_params, _) = tiny_params(&config, &preset, &stream);
        let mut resumed_states = tiny_states(&resumed_params, &stream);
        resume_params(&checkpoint, &mut resumed_params).unwrap();
        let state = read_trainer_state(&checkpoint).unwrap();
        let start = resolve_start_step(state, &job).unwrap();
        assert_eq!(start, 3);
        resume_optimizer(
            &checkpoint,
            &resumed_params,
            &mut resumed_states,
            start,
            &stream,
        )
        .unwrap();
        for step in start..6 {
            let (loss, grads) = tiny_loss(&shared, &variant, &resumed_params, &x0, step, &stream);
            assert!(
                (loss - full_losses[step as usize]).abs() < 1e-7,
                "step {} loss {loss} != {}",
                step + 1,
                full_losses[step as usize]
            );
            update_params(
                &mut resumed_params,
                &grads,
                &mut resumed_states,
                &adam,
                &stream,
            )
            .unwrap();
        }
        for (full, resumed) in full_params.iter().zip(resumed_params.iter()) {
            for (full, resumed) in [(&full.a, &resumed.a), (&full.b, &resumed.b)] {
                let full = full.to_vec_f32(&stream).unwrap();
                let resumed = resumed.to_vec_f32(&stream).unwrap();
                for (full, resumed) in full.iter().zip(resumed.iter()) {
                    assert!((full - resumed).abs() < 1e-7);
                }
            }
        }

        let adapted = weights
            .clone()
            .attach_lora_routed(
                &[LoraFile {
                    id: "resume-test".into(),
                    path: checkpoint.clone(),
                    weight: 1.0,
                }],
                &stream,
                &super::super::lora::route_ernie_image,
            )
            .unwrap();
        let timestep = Array::from_f32_slice(&[500.0], &[1]).unwrap();
        let base = dit::forward(
            &weights,
            config,
            &x0,
            &timestep,
            &variant.text,
            &variant.prepared,
            &stream,
        )
        .unwrap()
        .to_vec_f32(&stream)
        .unwrap();
        let output = dit::forward(
            &adapted,
            config,
            &x0,
            &timestep,
            &variant.text,
            &variant.prepared,
            &stream,
        )
        .unwrap()
        .to_vec_f32(&stream)
        .unwrap();
        let max_b = full_params
            .iter()
            .flat_map(|param| param.b.to_vec_f32(&stream).unwrap())
            .fold(0.0f32, |acc, value| acc.max(value.abs()));
        let max_diff = output
            .iter()
            .zip(base.iter())
            .fold(0.0f32, |acc, (output, base)| acc.max((output - base).abs()));
        println!("checkpoint max B={max_b}, inference max diff={max_diff}");
        assert!(max_b > 0.0);
        assert!(max_diff > 1e-8);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cpu_checkpoint_resume_matches_uninterrupted_training_and_exports_for_inference() {
        checkpoint_resume_probe(Stream::cpu().unwrap());
    }

    #[cfg(feature = "mlx-metal")]
    #[test]
    fn metal_checkpoint_resume_matches_uninterrupted_training_and_exports_for_inference() {
        checkpoint_resume_probe(Stream::gpu().unwrap());
    }

    #[test]
    fn official_dataset_repeat_has_fifty_copies_per_epoch() {
        let order = epoch_order(42, 0, 3);
        assert_eq!(order.len(), 150);
        for index in 0..3 {
            assert_eq!(order.iter().filter(|item| **item == index).count(), 50);
        }
        assert_ne!(order, epoch_order(42, 1, 3));
        assert_eq!(order, epoch_order(42, 0, 3));
    }
}
