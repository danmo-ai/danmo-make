use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use danmo_mlx::{CacheKey, CacheRevision, Error, Result};

use crate::weights::{MlxWeights, WeightDtype};

pub fn load_transformer(directory: &Path) -> Result<()> {
    admit(directory, "flux3 resident transformer", |path, _| {
        let weights = crate::weights::load_mlx_directory(path, WeightDtype::Native, None)?;
        super::dit::Flux3Spec::from_weights(&weights)?;
        Ok(weights)
    })
}

pub fn load_text_encoder(directory: &Path) -> Result<()> {
    admit(directory, "flux3 resident text encoder", |path, stream| {
        let weights = crate::weights::load_mlx_directory(path, WeightDtype::Native, None)?;
        let prefix = if weights.has("model.language_model.embed_tokens.weight") {
            "model.language_model.embed_tokens.weight"
        } else {
            "model.embed_tokens.weight"
        };
        weights.materialize_embedding(prefix, stream)
    })
}

pub fn load_vae(directory: &Path) -> Result<()> {
    admit(directory, "flux3 resident vae", |path, _| {
        super::vae::load(path)
    })
}

pub fn cache_key(directory: &Path) -> Result<CacheKey> {
    Ok(CacheKey {
        id: cache_id(directory)?,
        revision: directory_revision(directory)?,
    })
}

fn admit(
    directory: &Path,
    operation: &'static str,
    load: impl FnOnce(&Path, &danmo_mlx::Stream) -> Result<MlxWeights> + Send + 'static,
) -> Result<()> {
    let key = cache_key(directory)?;
    crate::runtime::mlx_executor()?.execute(operation, move |_, stream, cache, _| {
        if cache.get::<MlxWeights>(&key)?.is_some() {
            return Ok(());
        }
        let weights = load(Path::new(&key.id), stream)?;
        let bytes = weights.nbytes();
        cache.insert(key, weights, bytes)
    })
}

fn cache_id(directory: &Path) -> Result<String> {
    Ok(std::fs::canonicalize(directory)
        .map_err(|error| {
            Error::new(
                "FLUX 3 resident",
                format!("{}: {error}", directory.display()),
            )
        })?
        .display()
        .to_string())
}

fn directory_revision(directory: &Path) -> Result<CacheRevision> {
    let mut paths = Vec::new();
    collect_files(directory, &mut paths)?;
    paths.sort();
    let shards: Vec<PathBuf> = paths
        .iter()
        .filter(|path| path.extension().and_then(|v| v.to_str()) == Some("safetensors"))
        .cloned()
        .collect();
    if shards.is_empty() {
        return Err(Error::new(
            "FLUX 3 resident",
            format!("no safetensors shards in {}", directory.display()),
        ));
    }
    let stamp = crate::weights::revision(&shards)
        .map_err(|error| Error::new("FLUX 3 resident", error.to_string()))?;
    let mut length = 0u64;
    let mut modified_ns = 0u64;
    for path in paths {
        let metadata = std::fs::metadata(&path).map_err(|error| {
            Error::new("FLUX 3 resident", format!("{}: {error}", path.display()))
        })?;
        length = length.saturating_add(metadata.len());
        modified_ns = modified_ns.max(
            metadata
                .modified()
                .ok()
                .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
                .map(|value| value.as_nanos() as u64)
                .unwrap_or(0),
        );
    }
    Ok(CacheRevision {
        length,
        modified_ns,
        mix: mix_stamp(&stamp),
    })
}

fn collect_files(directory: &Path, output: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(directory).map_err(|error| {
        Error::new(
            "FLUX 3 resident",
            format!("{}: {error}", directory.display()),
        )
    })? {
        let path = entry
            .map_err(|error| Error::new("FLUX 3 resident", error.to_string()))?
            .path();
        if path.is_dir() {
            collect_files(&path, output)?;
        } else {
            output.push(path);
        }
    }
    Ok(())
}

fn mix_stamp(stamp: &str) -> u64 {
    stamp
        .as_bytes()
        .iter()
        .fold(0xcbf29ce484222325u64, |mix, byte| {
            (mix ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
        })
}
