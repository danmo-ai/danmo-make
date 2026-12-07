//! Axum entry. Binary name stays `danqing-api` so the desktop sidecar path is unchanged.

mod app;
#[cfg(all(windows, feature = "mlx-cuda"))]
mod cuda_runtime;
mod download;
mod engine_host;
mod llm;
mod product;
mod production;
mod setup;

/// Make the host CUDA / cuDNN DLLs visible to MLX's delay-loaded imports.
///
/// Windows has no Metal; the sidecar runs MLX CUDA and expects the NVIDIA
/// toolkit on the host (same policy as the Linux desktop package). Fail loud
/// with install instructions instead of dying later inside a CUDA kernel.
fn prepare_host_cuda() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(all(windows, feature = "mlx-cuda"))]
    {
        let dirs = cuda_runtime::dll_dirs()
            .map_err(|error| -> Box<dyn std::error::Error> { error.into() })?;
        let mut search = dirs.clone();
        search.extend(std::env::split_paths(
            &std::env::var_os("PATH").unwrap_or_default(),
        ));
        let joined = std::env::join_paths(search)
            .map_err(|error| format!("CUDA PATH setup failed: {error}"))?;
        std::env::set_var("PATH", joined);
        eprintln!(
            "[backend] CUDA DLL dirs: {}",
            dirs.iter()
                .map(|dir| dir.display().to_string())
                .collect::<Vec<_>>()
                .join("; ")
        );
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    prepare_host_cuda()?;
    let port: u16 = match std::env::var("DANQING_HTTP_PORT") {
        Ok(value) => value.parse()?,
        Err(_) => 7800,
    };
    let host = std::env::var("DANQING_HTTP_HOST").unwrap_or_else(|_| "127.0.0.1".into());
    let db = std::env::var("DANQING_DB").unwrap_or_else(|_| "db/studio.db".into());
    let registry = std::env::var("DANQING_REGISTRY")
        .unwrap_or_else(|_| "default_config/models_registry.json".into());
    let listener = tokio::net::TcpListener::bind(format!("{host}:{port}")).await?;
    let app = app::try_router(std::path::Path::new(&db), std::path::Path::new(&registry))
        .map_err(|error| format!("API initialization failed: {error}"))?;
    tracing::info!("danqing-api ggml backend on {host}:{port}");
    axum::serve(listener, app).await?;
    Ok(())
}
