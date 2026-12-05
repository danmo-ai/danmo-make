use std::env;
use std::path::PathBuf;
use std::process::Command;

fn feature(name: &str) -> bool {
    env::var(format!("CARGO_FEATURE_{}", name.to_uppercase())).is_ok()
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let ggml_src = manifest.join("../../third_party/ggml");
    println!(
        "cargo:rerun-if-changed={}",
        ggml_src.join("CMakeLists.txt").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        manifest.join("wrapper.h").display()
    );

    let cuda = feature("cuda");
    let vulkan = feature("vulkan");
    let metal = feature("metal");
    if metal && env::var("CARGO_CFG_TARGET_OS").unwrap_or_default() != "macos" {
        panic!("ggml Metal backend is only built on macOS");
    }

    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let build_dir = out.join("ggml-build");
    std::fs::create_dir_all(&build_dir).expect("create ggml build dir");

    let jobs = std::thread::available_parallelism()
        .map(|n| n.get().to_string())
        .unwrap_or_else(|_| "1".to_string());

    let mut configure = Command::new("cmake");
    configure
        .arg("-S")
        .arg(&ggml_src)
        .arg("-B")
        .arg(&build_dir)
        .arg("-DGGML_NATIVE=OFF")
        .arg("-DGGML_CCACHE=OFF")
        .arg("-DBUILD_SHARED_LIBS=OFF")
        .arg("-DGGML_BUILD_TESTS=OFF")
        .arg("-DGGML_BUILD_EXAMPLES=OFF")
        .arg("-DGGML_BLAS=OFF")
        .arg("-DGGML_OPENMP=OFF")
        .arg("-DGGML_BACKEND_DL=OFF")
        // Graph parameter names are the GGUF tensor names. 64 truncates Flux block names.
        .arg("-DCMAKE_C_FLAGS=-DGGML_MAX_NAME=256")
        .arg("-DCMAKE_CXX_FLAGS=-DGGML_MAX_NAME=256")
        .arg(format!("-DGGML_CUDA={}", on(cuda)))
        .arg(format!("-DGGML_VULKAN={}", on(vulkan)))
        .arg(format!("-DGGML_METAL={}", on(metal)));
    if cuda {
        // ggml's NCCL allreduce is a multi-GPU path that the product never takes
        // (GPU inference runs on MLX), and linking it would add a libnccl
        // DT_NEEDED to the sidecar bundle that it does not ship.
        configure.arg("-DGGML_CUDA_NCCL=OFF");
    }
    let status = configure.status().expect("cmake configure");
    if !status.success() {
        panic!("cmake configure of ggml failed");
    }

    let status = Command::new("cmake")
        .arg("--build")
        .arg(&build_dir)
        .arg("--target")
        .arg("ggml")
        .arg("-j")
        .arg(&jobs)
        .status()
        .expect("cmake build");
    if !status.success() {
        panic!("cmake build of ggml failed");
    }

    let lib_dir = build_dir.join("src");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    // Backend static libs land in src/<backend>/ (ggml cmake layout).
    println!(
        "cargo:rustc-link-search=native={}",
        lib_dir.join("ggml-cpu").display()
    );
    println!("cargo:rustc-link-lib=static=ggml");
    println!("cargo:rustc-link-lib=static=ggml-cpu");
    println!("cargo:rustc-link-lib=static=ggml-base");
    if cuda {
        println!(
            "cargo:rustc-link-search=native={}",
            lib_dir.join("ggml-cuda").display()
        );
        println!("cargo:rustc-link-lib=static=ggml-cuda");
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=cublas");
        // ggml-cuda also calls the driver API directly (device queries, VMM), so
        // the final binary link needs libcuda next to libcudart.
        let driver_dir = cuda_driver_library_dir();
        println!("cargo:rustc-link-search=native={}", driver_dir.display());
        println!("cargo:rustc-link-lib=cuda");
    }
    if vulkan {
        println!(
            "cargo:rustc-link-search=native={}",
            lib_dir.join("ggml-vulkan").display()
        );
        println!("cargo:rustc-link-lib=static=ggml-vulkan");
        println!("cargo:rustc-link-lib=vulkan");
    }
    if metal {
        println!(
            "cargo:rustc-link-search=native={}",
            lib_dir.join("ggml-metal").display()
        );
        println!("cargo:rustc-link-lib=static=ggml-metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=MetalKit");
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    // Apple Clang has libc++; GNU/Linux toolchains use libstdc++.
    if target_os == "macos" || target_os == "ios" {
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-link-lib=c++");
    } else {
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=pthread");
        println!("cargo:rustc-link-lib=dl");
        println!("cargo:rustc-link-lib=m");
    }

    let mut clang_args = vec![
        format!("-I{}", ggml_src.join("include").display()),
        "-DGGML_MAX_NAME=256".into(),
    ];
    if cuda {
        clang_args.push("-DDANMO_GGML_CUDA".into());
    }
    if vulkan {
        clang_args.push("-DDANMO_GGML_VULKAN".into());
    }
    if metal {
        clang_args.push("-DDANMO_GGML_METAL".into());
    }

    let mut builder = bindgen::Builder::default()
        .header(manifest.join("wrapper.h").to_string_lossy())
        .allowlist_function("ggml_.*")
        .allowlist_function("gguf_.*")
        .allowlist_type("ggml_.*")
        .allowlist_type("gguf_.*")
        .allowlist_var("GGML_.*")
        .allowlist_var("GGUF_.*")
        .layout_tests(false)
        .derive_debug(false)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()));
    for arg in &clang_args {
        builder = builder.clang_arg(arg);
    }
    let bindings = builder.generate().expect("bindgen ggml headers");
    bindings
        .write_to_file(out.join("bindings.rs"))
        .expect("write bindings");
}

/// Directory holding the link-time CUDA driver library (`libcuda.so`).
///
/// The driver is not part of the toolkit's `lib64` on a build host without a
/// GPU, so the build links against the driver stub the toolkit ships. Fail loud
/// here instead of surfacing a bare `cannot find -lcuda` at the end of a long
/// `danqing-api` link.
fn cuda_driver_library_dir() -> PathBuf {
    let mut roots: Vec<PathBuf> = Vec::new();
    for key in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(value) = env::var_os(key) {
            roots.push(PathBuf::from(value));
        }
    }
    roots.push(PathBuf::from("/usr/local/cuda"));
    let mut candidates: Vec<PathBuf> = Vec::new();
    for root in &roots {
        for relative in ["lib64/stubs", "lib/stubs", "lib64", "lib"] {
            candidates.push(root.join(relative));
        }
    }
    candidates.push(PathBuf::from("/usr/lib/x86_64-linux-gnu"));
    for candidate in &candidates {
        if candidate.join("libcuda.so").is_file() {
            return candidate.clone();
        }
    }
    panic!(
        "ggml CUDA build cannot find libcuda.so; set CUDA_HOME to a toolkit that \
         ships lib64/stubs/libcuda.so"
    );
}

fn on(enabled: bool) -> &'static str {
    if enabled {
        "ON"
    } else {
        "OFF"
    }
}
