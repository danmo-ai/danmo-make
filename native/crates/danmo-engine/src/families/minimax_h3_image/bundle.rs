use std::path::{Path, PathBuf};

use danmo_mlx::{AffineQuantization, Error, Result};

pub const LAYERS: usize = 50;

#[derive(Debug, Clone)]
pub struct Bundle {
    pub root: PathBuf,
    pub dit_quantization: Option<AffineQuantization>,
    pub text_quantization: Option<AffineQuantization>,
}

impl Bundle {
    pub fn open(root: &Path, version: Option<&str>) -> Result<Self> {
        let version = version.unwrap_or("bf16");
        if !matches!(version, "bf16" | "q4-mixed") {
            return Err(Error::new(
                "MiniMax H3 Image bundle",
                format!("version {version} is not a supported BF16/q4-mixed bundle"),
            ));
        }
        let required = [
            "config.json",
            "dit/core.safetensors",
            "dit/refiner.safetensors",
            "dit/modulation/norm_out.safetensors",
            "te/embed.safetensors",
            "te/visual.safetensors",
            "tokenizer/tokenizer.json",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
        ];
        for relative in required {
            require_file(root, relative)?;
        }
        for layer in 0..LAYERS {
            require_file(root, &format!("dit/blocks/{layer:02}.safetensors"))?;
            require_file(root, &format!("dit/modulation/{layer:02}.safetensors"))?;
            require_file(root, &format!("te/layers/{layer:02}.safetensors"))?;
        }
        // The derived `q4-mixed` bundle comes from the generic recipe
        // converter, so the level is the registry version and the shards
        // themselves carry `quantization_level`. `load_mlx_file` receives the
        // expectation below and fails loud on a dense shard.
        let dit_quantization = match version {
            "q4-mixed" => Some(AffineQuantization::new(4, 64)?),
            _ => None,
        };
        let text_quantization = dit_quantization;
        Ok(Self {
            root: root.to_path_buf(),
            dit_quantization,
            text_quantization,
        })
    }

    pub fn dit(&self) -> PathBuf {
        self.root.join("dit")
    }

    pub fn text(&self) -> PathBuf {
        self.root.join("te")
    }

    pub fn tokenizer(&self) -> PathBuf {
        self.root.join("tokenizer/tokenizer.json")
    }

    pub fn vae(&self) -> PathBuf {
        self.root.join("vae/diffusion_pytorch_model.safetensors")
    }

    pub fn vae_config(&self) -> PathBuf {
        self.root.join("vae/config.json")
    }
}

fn require_file(root: &Path, relative: &str) -> Result<()> {
    let path = root.join(relative);
    if !path.is_file() {
        return Err(Error::new(
            "MiniMax H3 Image bundle",
            format!("required file {} is missing", path.display()),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incomplete_bundle_names_the_missing_layer() {
        let root = std::env::temp_dir().join(format!("danmo-h3-bundle-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let error = Bundle::open(&root, Some("bf16")).unwrap_err();
        assert!(error.to_string().contains("config.json"), "{error}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn unsupported_version_fails_before_reading_weights() {
        let error = Bundle::open(Path::new("unused"), Some("mlx-q8")).unwrap_err();
        assert!(error.to_string().contains("mlx-q8"), "{error}");
    }

    /// Every file `Bundle::open` requires, with no tensors: the open path only
    /// checks the layout, the loader checks the shard contents.
    fn write_layout(root: &Path) {
        let mut entries = vec![
            "config.json".to_string(),
            "dit/core.safetensors".to_string(),
            "dit/refiner.safetensors".to_string(),
            "dit/modulation/norm_out.safetensors".to_string(),
            "te/embed.safetensors".to_string(),
            "te/visual.safetensors".to_string(),
            "tokenizer/tokenizer.json".to_string(),
            "vae/config.json".to_string(),
            "vae/diffusion_pytorch_model.safetensors".to_string(),
        ];
        for layer in 0..LAYERS {
            entries.push(format!("dit/blocks/{layer:02}.safetensors"));
            entries.push(format!("dit/modulation/{layer:02}.safetensors"));
            entries.push(format!("te/layers/{layer:02}.safetensors"));
        }
        for relative in entries {
            let path = root.join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b"").unwrap();
        }
    }

    #[test]
    fn q4_version_expects_affine_4bit_without_a_marker_file() {
        let root = std::env::temp_dir().join(format!("danmo-h3-q4-bundle-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        write_layout(&root);
        let expected = Some(AffineQuantization::new(4, 64).unwrap());
        let q4 = Bundle::open(&root, Some("q4-mixed")).unwrap();
        assert_eq!(q4.dit_quantization, expected);
        assert_eq!(q4.text_quantization, expected);
        let dense = Bundle::open(&root, Some("bf16")).unwrap();
        assert_eq!(dense.dit_quantization, None);
        assert_eq!(dense.text_quantization, None);
        let _ = std::fs::remove_dir_all(&root);
    }
}
