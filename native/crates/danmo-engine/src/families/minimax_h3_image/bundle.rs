use std::path::{Path, PathBuf};

use danmo_mlx::{AffineQuantization, Error, Result};
use serde_json::Value;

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
        let dit_quantization = component_quantization(root, "dit")?;
        let text_quantization = component_quantization(root, "te")?;
        match version {
            "q4-mixed" => {
                let expected = AffineQuantization::new(4, 64)?;
                if dit_quantization != Some(expected) || text_quantization != Some(expected) {
                    return Err(Error::new(
                        "MiniMax H3 Image bundle",
                        format!(
                            "q4-mixed requires 4-bit/group-64 DiT and text layers, got dit={dit_quantization:?}, te={text_quantization:?}"
                        ),
                    ));
                }
            }
            _ => {
                if dit_quantization.is_some() || text_quantization.is_some() {
                    return Err(Error::new(
                        "MiniMax H3 Image bundle",
                        "the bf16 version contains quantized DiT or text layers",
                    ));
                }
            }
        }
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

fn component_quantization(root: &Path, component: &str) -> Result<Option<AffineQuantization>> {
    let path = root.join(component).join(format!("{component}.json"));
    if !path.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&path).map_err(|error| {
        Error::new(
            "MiniMax H3 Image bundle",
            format!("{}: {error}", path.display()),
        )
    })?;
    let value: Value = serde_json::from_str(&text).map_err(|error| {
        Error::new(
            "MiniMax H3 Image bundle",
            format!("{}: {error}", path.display()),
        )
    })?;
    if !value
        .get("quantized")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return Ok(None);
    }
    if value.get("mode").and_then(Value::as_str) != Some("affine") {
        return Err(Error::new(
            "MiniMax H3 Image bundle",
            format!(
                "{} does not declare MLX affine quantization",
                path.display()
            ),
        ));
    }
    let integer = |name: &str| -> Result<i32> {
        value
            .get(name)
            .and_then(Value::as_i64)
            .and_then(|number| i32::try_from(number).ok())
            .ok_or_else(|| {
                Error::new(
                    "MiniMax H3 Image bundle",
                    format!("{} is missing integer {name}", path.display()),
                )
            })
    };
    Ok(Some(AffineQuantization::new(
        integer("bits")?,
        integer("group_size")?,
    )?))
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
}
