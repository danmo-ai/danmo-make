//! Re-emit MLX library directories as LC_RPATH for `danqing-api`.
//!
//! `cargo:rustc-link-arg` from `danmo-mlx-sys` only covers that package's own
//! targets, so the bin crate must add the rpath itself. Absolute build-dir
//! rpaths keep `cargo run` working; `@loader_path` keeps the packaged sidecar
//! working once dylibs are colocated next to the binary.

fn main() {
    // Windows has no rpath: `mlx.dll` / `mlxc.dll` are staged next to the
    // `.exe`, and the loader searches there first.
    if std::env::var("CARGO_CFG_TARGET_OS").ok().as_deref() == Some("windows") {
        return;
    }
    for key in ["DEP_MLXC_LIB_DIR", "DEP_MLXC_PREBUILT_LIB_DIR"] {
        if let Ok(dir) = std::env::var(key) {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
        }
    }
    if std::env::var("CARGO_CFG_TARGET_OS").ok().as_deref() == Some("macos") {
        // Packaged layout: libmlxc / libmlx / libjaccl sit beside danqing-api.
        println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path");
    }
}
