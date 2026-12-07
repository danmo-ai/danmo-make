//! Host CUDA / cuDNN discovery for the Windows build.
//!
//! Windows has no Metal, so the sidecar ships MLX's CUDA backend (like the Linux
//! desktop build). The toolkit and cuDNN are not bundled: they come from the
//! user's NVIDIA install. MLX delay-loads those DLLs, so the process must expose
//! their directories on `PATH` before the first CUDA symbol resolves; we prepend
//! them here and fail loud with install instructions when they are missing.

use std::path::{Path, PathBuf};

/// Directories that hold the CUDA runtime and cuDNN DLLs, most specific first.
pub fn dll_dirs() -> Result<Vec<PathBuf>, String> {
    let cuda = cuda_dll_dirs();
    let mut cudnn = cudnn_dll_dirs();
    if cudnn.is_empty() {
        // Common manual install: the cuDNN DLLs are copied next to the CUDA
        // runtime DLLs.
        cudnn = cuda
            .iter()
            .filter(|dir| contains_dll(dir, "cudnn", ".dll"))
            .cloned()
            .collect();
    }
    if cuda.is_empty() || cudnn.is_empty() {
        let missing = match (cuda.is_empty(), cudnn.is_empty()) {
            (true, true) => "cudart64_*.dll and cudnn*.dll",
            (true, false) => "cudart64_*.dll",
            (false, true) => "cudnn*.dll",
            (false, false) => unreachable!(),
        };
        return Err(format!(
            "this Windows build runs MLX on CUDA, but {missing} was not found. \
             Install the NVIDIA driver, the CUDA toolkit (12.x) and cuDNN 9 from NVIDIA. \
             Default locations are used automatically; otherwise set CUDA_PATH and \
             CUDNN_PATH to the install roots."
        ));
    }
    let mut dirs = cuda;
    dirs.extend(cudnn);
    dirs.sort();
    dirs.dedup();
    Ok(dirs)
}

fn cuda_dll_dirs() -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    for key in ["CUDA_PATH", "CUDA_HOME"] {
        if let Some(value) = std::env::var_os(key) {
            roots.push(PathBuf::from(value));
        }
    }
    roots.extend(version_dirs(
        &program_files()
            .join("NVIDIA GPU Computing Toolkit")
            .join("CUDA"),
    ));
    let mut dirs = Vec::new();
    for root in roots {
        for relative in ["bin/x64", "bin"] {
            let dir = root.join(relative);
            if contains_dll(&dir, "cudart64_", ".dll") {
                dirs.push(dir);
            }
        }
    }
    dirs
}

fn cudnn_dll_dirs() -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    for key in ["CUDNN_PATH", "CUDNN_HOME", "CUDNN_ROOT"] {
        if let Some(value) = std::env::var_os(key) {
            roots.push(PathBuf::from(value));
        }
    }
    let base = program_files().join("NVIDIA").join("CUDNN");
    for version in version_dirs(&base) {
        roots.push(version);
    }
    let mut dirs = Vec::new();
    for root in roots {
        // A plain cuDNN archive root, or the installer layout
        // `v9.x/bin/<cuda-version>/x64`.
        for relative in ["bin/x64", "bin"] {
            let dir = root.join(relative);
            if contains_dll(&dir, "cudnn", ".dll") {
                dirs.push(dir);
            }
        }
        collect_cudnn_dirs(&root, 0, &mut dirs);
    }
    dirs
}

fn collect_cudnn_dirs(root: &Path, depth: usize, dirs: &mut Vec<PathBuf>) {
    if depth > 2 {
        return;
    }
    if contains_dll(root, "cudnn", ".dll") {
        dirs.push(root.to_path_buf());
    }
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_cudnn_dirs(&path, depth + 1, dirs);
        }
    }
}

fn contains_dll(dir: &Path, prefix: &str, suffix: &str) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        entry.path().is_file() && name.starts_with(prefix) && name.ends_with(suffix)
    })
}

fn program_files() -> PathBuf {
    std::env::var_os("ProgramFiles")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Program Files"))
}

/// Version directories (`v12.9`), newest first.
fn version_dirs(root: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    dirs.sort_by_key(|path| std::cmp::Reverse(version_key(path)));
    dirs
}

fn version_key(path: &Path) -> Vec<u32> {
    path.file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default()
        .trim_start_matches('v')
        .split(['.', '-', '_'])
        .map(|part| {
            part.chars()
                .take_while(|c| c.is_ascii_digit())
                .collect::<String>()
                .parse()
                .unwrap_or(0)
        })
        .collect()
}
