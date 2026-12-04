use std::path::{Path, PathBuf};

fn rust_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            files.extend(rust_files(&path));
        } else if path.extension().and_then(|value| value.to_str()) == Some("rs") {
            files.push(path);
        }
    }
    files
}

#[test]
fn engine_never_depends_on_raw_mlx_bindings() {
    let crates = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    for path in rust_files(&crates.join("danmo-engine/src")) {
        let source = std::fs::read_to_string(&path).unwrap();
        let production = source.split("#[cfg(test)]").next().unwrap();
        for forbidden in ["danmo_mlx_sys", "danmo-mlx-sys", "mlx_sys::"] {
            assert!(
                !production.contains(forbidden),
                "{} contains raw MLX binding reference `{forbidden}`",
                path.display()
            );
        }
    }
}

#[test]
fn safe_wrapper_is_the_only_mlx_sys_consumer() {
    // Raw `danmo-mlx-sys` bindings stay inside `danmo-mlx`. Binary crates may
    // still take an optional dependency on the sys crate so their build.rs
    // receives the `DEP_MLXC_*` rpath metadata that `links` exposes only to
    // direct dependents; no other crate may import the bindings.
    let crates = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    for entry in std::fs::read_dir(&crates).unwrap() {
        let path = entry.unwrap().path();
        let manifest = path.join("Cargo.toml");
        if !manifest.is_file() {
            continue;
        }
        if path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name == "danmo-mlx" || name == "danmo-mlx-sys")
        {
            continue;
        }
        let source = std::fs::read_to_string(&manifest).unwrap();
        for line in source.lines() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("danmo-mlx-sys") && line.contains("path") {
                assert!(
                    line.contains("optional = true"),
                    "{} takes a non-optional raw MLX binding dependency",
                    manifest.display()
                );
            }
        }
        for file in rust_files(&path.join("src")) {
            let source = std::fs::read_to_string(&file).unwrap();
            let production = source.split("#[cfg(test)]").next().unwrap();
            for forbidden in ["danmo_mlx_sys", "mlx_sys::"] {
                assert!(
                    !production.contains(forbidden),
                    "{} uses raw MLX bindings outside danmo-mlx",
                    file.display()
                );
            }
        }
    }
    for entry in std::fs::read_dir(&crates).unwrap() {
        let path = entry.unwrap().path().join("Cargo.toml");
        if !path.is_file() {
            continue;
        }
        let source = std::fs::read_to_string(&path).unwrap();
        assert!(
            !(source.contains("name = \"danmo-mlx-sys\"") && source.contains("danmo-mlx =")),
            "{} makes the raw binding crate depend on the safe wrapper",
            path.display()
        );
    }
}
