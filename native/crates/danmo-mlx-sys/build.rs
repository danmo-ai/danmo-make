use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

// Shared with `cargo test`, which compiles it under `#[cfg(test)]` in `src/lib.rs`.
#[path = "src/bindings_repair.rs"]
mod bindings_repair;

fn feature(name: &str) -> bool {
    env::var(format!("CARGO_FEATURE_{}", name.to_uppercase())).is_ok()
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let mlx_c_src = manifest.join("../../third_party/mlx-c");
    let mlx_src = manifest.join("../../third_party/mlx");
    let fmt_src = manifest.join("../../third_party/fmt");
    let json_src = manifest.join("../../third_party/json");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let build_dir = out.join("mlx-c-build");
    let lib_dir = out.join("lib");
    let metal_dir = out.join("metal");

    for path in [
        mlx_c_src.join("CMakeLists.txt"),
        mlx_c_src.join("mlx/c/mlx.h"),
        manifest.join("wrapper.h"),
        manifest.join("src/bindings_repair.rs"),
    ] {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    for source in [&mlx_src, &fmt_src, &json_src] {
        println!("cargo:rerun-if-changed={}", source.display());
        if !source.join("CMakeLists.txt").is_file() {
            panic!(
                "vendored MLX dependency is incomplete: {}",
                source.display()
            );
        }
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let metal = feature("metal");
    let cuda = feature("cuda");
    println!("cargo:rerun-if-env-changed=DANQING_MLX_PREBUILT");
    // The SASS list changes the compiled kernels, so a cached build must be
    // rebuilt when it changes; otherwise a stale binary silently keeps the old
    // architectures and the new GPU fails with "no kernel image".
    println!("cargo:rerun-if-env-changed=MLX_CUDA_ARCHITECTURES");
    println!("cargo:rerun-if-env-changed=CMAKE_CUDA_ARCHITECTURES");
    for key in ["CUDNN_PATH", "CUDNN_INCLUDE_PATH", "CUDNN_LIBRARY_PATH"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let prebuilt = env::var_os("DANQING_MLX_PREBUILT").map(PathBuf::from);
    if metal && cuda {
        panic!("danmo-mlx-sys builds one GPU backend per artifact; disable metal or cuda");
    }
    if metal && target_os != "macos" {
        panic!("MLX Metal is only supported on macOS");
    }
    if cuda && target_os != "linux" && target_os != "windows" {
        panic!("MLX CUDA is only supported on Linux and Windows");
    }
    if !mlx_c_src.join("CMakeLists.txt").is_file() {
        panic!("mlx-c sources are missing; initialize native/third_party/mlx-c at v0.8.0");
    }
    if let Some(prefix) = &prebuilt {
        if !metal {
            panic!("DANQING_MLX_PREBUILT currently requires the metal feature");
        }
        for relative in [
            "lib/libmlx.dylib",
            "share/cmake/MLX/MLXConfig.cmake",
            "include/mlx/version.h",
        ] {
            if !prefix.join(relative).is_file() {
                panic!(
                    "prebuilt MLX prefix is missing {relative}: {}",
                    prefix.display()
                );
            }
        }
        let version = std::fs::read_to_string(prefix.join("include/mlx/version.h"))
            .expect("read prebuilt MLX version");
        for declaration in [
            "#define MLX_VERSION_MAJOR 0",
            "#define MLX_VERSION_MINOR 32",
            "#define MLX_VERSION_PATCH 4",
        ] {
            assert!(
                version.contains(declaration),
                "prebuilt MLX must be 0.32.4: {}",
                prefix.display()
            );
        }
    }

    std::fs::create_dir_all(&lib_dir).expect("create MLX library directory");
    std::fs::create_dir_all(&metal_dir).expect("create MLX Metal directory");

    let mut configure = Command::new("cmake");
    configure
        .arg("-S")
        .arg(&mlx_c_src)
        .arg("-B")
        .arg(&build_dir)
        .arg("-DCMAKE_BUILD_TYPE=Release")
        .arg("-DBUILD_SHARED_LIBS=ON")
        .arg("-DMLX_C_BUILD_EXAMPLES=OFF")
        .arg("-DMLX_BUILD_TESTS=OFF")
        .arg("-DMLX_BUILD_EXAMPLES=OFF")
        .arg("-DMLX_BUILD_BENCHMARKS=OFF")
        .arg("-DMLX_BUILD_PYTHON_BINDINGS=OFF")
        .arg("-DMLX_BUILD_GGUF=OFF")
        .arg("-DMLX_BUILD_SAFETENSORS=ON")
        .arg("-DMLX_USE_CCACHE=OFF")
        .arg(format!("-DMLX_BUILD_METAL={}", on(metal)))
        .arg(format!("-DMLX_BUILD_CUDA={}", on(cuda)))
        .arg(format!(
            "-DCMAKE_ARCHIVE_OUTPUT_DIRECTORY={}",
            lib_dir.display()
        ))
        .arg(format!(
            "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={}",
            lib_dir.display()
        ))
        .arg(format!(
            "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={}",
            lib_dir.display()
        ));
    if target_os == "windows" {
        // A single-config Ninja build keeps Release artifacts in lib_dir without
        // the `/Release` subdirectory a Visual Studio multi-config build adds.
        // Ninja has no default toolchain: pin MSVC like MLX's own Windows CI.
        configure
            .arg("-G")
            .arg("Ninja")
            .arg("-DCMAKE_C_COMPILER=cl")
            .arg("-DCMAKE_CXX_COMPILER=cl")
            .arg("-DCMAKE_RC_COMPILER=rc");
        if cuda {
            // CUDA and cuDNN come from the host install at run time. Pointing
            // MLX's delay-load hook at the directory that holds `mlx.dll`
            // avoids baking the CI machine's absolute toolkit path into the
            // shipped DLL; `danqing-api` adds the discovered host dirs to the
            // process DLL search path before MLX resolves any symbol.
            configure.arg("-DMLX_CUDA_BIN_DIR=.");
            configure.arg("-DMLX_CUDNN_BIN_DIR=.");
            // cuDNN is not where find_package looks on a plain redistributable
            // archive: pass the extracted root explicitly (include/ + lib/x64).
            for (env_key, cmake_key) in [
                ("CUDNN_INCLUDE_PATH", "CUDNN_INCLUDE_PATH"),
                ("CUDNN_LIBRARY_PATH", "CUDNN_LIBRARY_PATH"),
            ] {
                if let Ok(value) = env::var(env_key) {
                    configure.arg(format!("-D{cmake_key}={}", value.trim().replace('\\', "/")));
                }
            }
            if let Ok(root) = env::var("CUDNN_PATH") {
                let root = root.trim().replace('\\', "/");
                configure.arg(format!("-DCUDNN_INCLUDE_PATH={root}/include"));
                configure.arg(format!("-DCUDNN_LIBRARY_PATH={root}"));
            }
        }
    }
    if metal {
        let target = deployment_target();
        // MLX compiles its M5 tensor-unit (NAX) kernels only when the
        // deployment target is >= 26.2. Left unset, MLX falls back to the host
        // OS version, so the same source tree produces a NAX binary on a new
        // build host and a NAX-less binary on an old one. Pin it explicitly.
        configure.arg(format!("-DCMAKE_OSX_DEPLOYMENT_TARGET={target}"));
        // Consumed by danmo-mlx's build script, which forwards them as
        // `DANMO_MLX_*` rustc-env for the capability self-check (`DEP_MLXC_*`
        // metadata is only visible inside dependents' build scripts).
        println!("cargo:deployment_target={target}");
        println!(
            "cargo:nax_built={}",
            if version_at_least(&target, NAX_DEPLOYMENT_TARGET) {
                "ON"
            } else {
                "OFF"
            }
        );
    }
    if let Some(prefix) = &prebuilt {
        configure
            .arg("-DMLX_C_USE_SYSTEM_MLX=ON")
            .arg(format!("-DCMAKE_PREFIX_PATH={}", prefix.display()));
    } else {
        if metal {
            configure.arg(format!("-DMLX_METAL_PATH={}", metal_dir.display()));
        }
        for (name, source) in [("MLX", &mlx_src), ("FMT", &fmt_src), ("JSON", &json_src)] {
            configure.arg(format!(
                "-DFETCHCONTENT_SOURCE_DIR_{name}={}",
                source.display()
            ));
        }
        if cuda {
            // MLX links NCCL whenever it is installed on the build host. NCCL is
            // only used by MLX's distributed (multi-node) launch, which this
            // product never uses, and the link turns into a hard DT_NEEDED on
            // libnccl.so.2 — a library that is not part of a CUDA install, so
            // every packaged libmlx.so would fail to load on a normal host.
            // Force MLX's no_nccl path.
            configure.arg("-DCMAKE_DISABLE_FIND_PACKAGE_NCCL=ON");
            let archs = env::var("MLX_CUDA_ARCHITECTURES")
                .or_else(|_| env::var("CMAKE_CUDA_ARCHITECTURES"))
                .unwrap_or_else(|_| "75;80;86;89;90".into());
            configure.arg(format!("-DMLX_CUDA_ARCHITECTURES={archs}"));
        }
    }

    run(&mut configure, "configure mlx-c");
    let jobs = std::thread::available_parallelism()
        .map(|n| n.get().to_string())
        .unwrap_or_else(|_| "1".into());
    let mut build = Command::new("cmake");
    build
        .arg("--build")
        .arg(&build_dir)
        .arg("--target")
        .arg("mlxc")
        .arg("-j")
        .arg(jobs);
    run(&mut build, "build mlx-c");
    if let Some(prefix) = &prebuilt {
        stage_prebuilt(&prefix.join("lib"), &lib_dir);
    }

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    // Downstream bin crates (danmo-cli) re-emit this as their own LC_RPATH;
    // `cargo:rustc-link-arg` above only covers this package's own targets.
    println!("cargo:lib_dir={}", lib_dir.display());
    if let Some(prefix) = &prebuilt {
        let prefix_lib = prefix.join("lib");
        println!("cargo:rustc-link-search=native={}", prefix_lib.display());
        if target_os != "windows" {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", prefix_lib.display());
        }
        println!("cargo:prebuilt_lib_dir={}", prefix_lib.display());
    }
    println!("cargo:rustc-link-lib=dylib=mlxc");
    println!("cargo:rustc-link-lib=dylib=mlx");
    if target_os != "windows" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    }
    if cuda && target_os != "windows" {
        // MLX's CMake build resolves CUDA itself, but the final `danqing-api`
        // link re-emits `-lcudart` / `-lcublas` and only sees the search paths
        // its build scripts declare.
        let cuda_lib = cuda_library_dir();
        println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    }
    if target_os == "macos" {
        println!("cargo:rustc-link-lib=c++");
    } else if target_os != "windows" {
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=pthread");
        println!("cargo:rustc-link-lib=dl");
        println!("cargo:rustc-link-lib=m");
    }

    let bindings = bindgen::Builder::default()
        .header(manifest.join("wrapper.h").to_string_lossy())
        .clang_arg(format!("-I{}", mlx_c_src.display()))
        .allowlist_function("mlx_.*")
        .allowlist_function("_mlx_.*")
        .allowlist_type("mlx_.*")
        .allowlist_var("MLX_.*")
        .layout_tests(false)
        .derive_debug(false)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("generate mlx-c bindings");
    std::fs::write(
        out.join("bindings.rs"),
        bindings_repair::repair_forward_declared_handles(&bindings.to_string()),
    )
    .expect("write mlx-c bindings");

    if prebuilt.is_none() {
        copy_metal_library(&build_dir, &metal_dir);
    }
}

/// The Metal 4 / macOS 26.2 floor under which MLX omits its M5 tensor-unit
/// (NAX) kernels. `mlx/backend/metal/kernels/CMakeLists.txt` gates the NAX
/// kernel builds on exactly these three conditions.
const NAX_DEPLOYMENT_TARGET: &str = "26.2";
/// MLX's own minimum deployment target. Used when the SDK cannot build NAX.
const FALLBACK_DEPLOYMENT_TARGET: &str = "14.0";

/// The macOS deployment target passed to MLX's CMake configure.
///
/// Left unset, MLX substitutes the *build host* OS version, so the same source
/// tree produces a NAX binary on a new machine and a NAX-less binary on an older
/// CI runner. Pin it here instead. Override with `DANQING_MLX_DEPLOYMENT_TARGET`.
fn deployment_target() -> String {
    println!("cargo:rerun-if-env-changed=DANQING_MLX_DEPLOYMENT_TARGET");
    if let Ok(explicit) = env::var("DANQING_MLX_DEPLOYMENT_TARGET") {
        let explicit = explicit.trim().to_string();
        if !explicit.is_empty() {
            return explicit;
        }
    }
    // Prefer the NAX floor. Older SDKs reject the flag outright, so fall back
    // and say so: a silent drop here is exactly the failure this guards.
    let sdk = Command::new("xcrun")
        .args(["--sdk", "macosx", "--show-sdk-version"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string());
    match sdk {
        Some(version) if version_at_least(&version, NAX_DEPLOYMENT_TARGET) => {
            NAX_DEPLOYMENT_TARGET.into()
        }
        Some(version) => {
            println!(
                "cargo:warning=macOS SDK {version} is older than {NAX_DEPLOYMENT_TARGET}; \
                 building MLX without M5 tensor-unit (NAX) kernels. \
                 Set DANQING_MLX_DEPLOYMENT_TARGET to override."
            );
            FALLBACK_DEPLOYMENT_TARGET.into()
        }
        None => {
            println!(
                "cargo:warning=could not query the macOS SDK version; \
                 building MLX for {FALLBACK_DEPLOYMENT_TARGET} without NAX kernels"
            );
            FALLBACK_DEPLOYMENT_TARGET.into()
        }
    }
}

fn version_at_least(actual: &str, minimum: &str) -> bool {
    let parse = |value: &str| -> Vec<u32> {
        value
            .split('.')
            .map(|part| part.parse::<u32>().unwrap_or(0))
            .collect()
    };
    let actual = parse(actual);
    let minimum = parse(minimum);
    for index in 0..minimum.len().max(actual.len()) {
        let left = actual.get(index).copied().unwrap_or(0);
        let right = minimum.get(index).copied().unwrap_or(0);
        if left != right {
            return left > right;
        }
    }
    true
}

fn stage_prebuilt(source: &Path, destination: &Path) {
    for entry in std::fs::read_dir(source).expect("read prebuilt MLX libraries") {
        let entry = entry.expect("read prebuilt MLX library entry");
        let source = entry.path();
        if !source.is_file() {
            continue;
        }
        let target = destination.join(entry.file_name());
        std::fs::copy(&source, &target)
            .unwrap_or_else(|error| panic!("failed to stage {}: {error}", source.display()));
    }
}

fn copy_metal_library(build_dir: &Path, metal_dir: &Path) {
    if !feature("metal") {
        return;
    }
    let candidate = build_dir
        .join("_deps")
        .join("mlx-build")
        .join("mlx")
        .join("backend")
        .join("metal")
        .join("kernels")
        .join("mlx.metallib");
    if candidate.is_file() {
        std::fs::copy(&candidate, metal_dir.join("mlx.metallib")).expect("copy MLX Metal library");
    }
}

fn run(command: &mut Command, description: &str) {
    let status = command.status().unwrap_or_else(|error| {
        panic!("failed to {description}: {error}");
    });
    if !status.success() {
        panic!("failed to {description}: process exited with {status}");
    }
}

/// CUDA runtime library directory for the final binary link.
///
/// MLX's CMake build finds the toolkit through CMake, but `danqing-api`'s own
/// link re-emits `-lcudart` / `-lcublas`, so the linker needs an explicit
/// search path. Fail loud when the toolkit is missing instead of surfacing a
/// bare `cannot find -lcudart` at the very end of the build.
fn cuda_library_dir() -> PathBuf {
    let mut roots: Vec<PathBuf> = Vec::new();
    for key in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(value) = env::var_os(key) {
            roots.push(PathBuf::from(value));
        }
    }
    roots.push(PathBuf::from("/usr/local/cuda"));
    for root in &roots {
        for relative in ["lib64", "lib"] {
            let candidate = root.join(relative);
            if candidate.join("libcudart.so").is_file() {
                return candidate;
            }
        }
    }
    panic!(
        "mlx-cuda build cannot find the CUDA toolkit libraries; set CUDA_HOME to a \
         toolkit with lib64/libcudart.so"
    );
}

fn on(enabled: bool) -> &'static str {
    if enabled {
        "ON"
    } else {
        "OFF"
    }
}
