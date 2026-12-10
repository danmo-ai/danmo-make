<div align="center">

# Danmo Make

**A local AI studio for images, video, and music — without the workflow wiring.**

Open-source desktop and web creative suite powered by a native **Rust + MLX** engine. Generate and edit images, create videos with sound, compose music, train LoRAs, and manage every result in one local workspace.

[Latest release](https://github.com/danmo-ai/danmo-make/releases/latest) · [Quick start](#quick-start) · [Dependencies](#runtime-dependencies) · [Features](#one-studio-for-the-whole-creative-flow) · [CLI & API](#cli-rest-api-and-coding-agents) · [Architecture](#architecture) · [中文](README_zh.md)

[![Release](https://img.shields.io/github/v/release/danmo-ai/danmo-make?label=release)](https://github.com/danmo-ai/danmo-make/releases/latest)
[![Engine tests](https://github.com/danmo-ai/danmo-make/actions/workflows/engine-governance.yml/badge.svg)](https://github.com/danmo-ai/danmo-make/actions/workflows/engine-governance.yml)
![Platforms](https://img.shields.io/badge/macOS_Metal_%7C_Linux_%7C_Windows_CUDA-native-blue)

<img src="docs/media/readme/danmo-make-studio-carousel.gif" alt="Danmo Make image composer, gallery, infinite canvas, video, model registry, and audio studio" width="100%">

</div>

## Why Danmo Make?

Danmo Make is for creators who want a **finished local studio**, not another collection of scripts or a graph they have to assemble before creating.

- **Image, video, and audio in one workspace.** Move from a prompt to an edit, an animation, or a soundtrack without switching tools.
- **Native AI runtime, no Python serving stack.** Rust owns the API, task queue, model lifecycle, and MLX execution on Apple Silicon Metal, or on NVIDIA CUDA under Linux and Windows.
- **A real asset workflow, not an output folder.** Gallery, infinite canvas, generation lineage, reusable references, task logs, and persistent workspaces are built in.
- **UI, REST API, and CLI share one engine.** Create interactively, automate a production job, or let a Coding Agent run the same typed requests without maintaining a second integration.
- **Predictable model management.** Registry cards drive installation and expose supported actions. Dense safetensors keep checkpoint dtype; `q4-mixed` bundles are reproducible local derivatives. Missing capabilities fail loudly instead of silently falling back.

> **The short version:** open the app, choose a model card, and create. Keep your media local. Automate the same engine when you need to scale beyond the canvas.

## Quick start

### macOS desktop — Apple Silicon

1. Download the latest arm64 `.dmg` from [GitHub Releases](https://github.com/danmo-ai/danmo-make/releases/latest).
2. Open it and drag **Danmo Make.app** to Applications.
3. Launch the app, open **Models**, install a model, and start creating.

Release builds use Developer ID signing; notarization runs when Apple credentials are configured in CI. If Gatekeeper still shows a one-time prompt, choose **System Settings → Privacy & Security → Open Anyway**. See the [desktop guide](desktop/README.md).

### Linux — NVIDIA CUDA

Linux packages (server `.tar.gz`, desktop AppImage / `.deb`) run MLX on CUDA and need the [NVIDIA driver, CUDA 12.x and cuDNN 9](#linux--nvidia-cuda-install) on the host. They are not bundled: the AppImage carries the app, WebKit and the MLX runtime (`libmlx.so` / `libmlxc.so`), not the ~2.4 GB CUDA SDK.

Download a `danmo-make-linux-mlx-cuda-x86_64-*.tar.gz` server package from [GitHub Releases](https://github.com/danmo-ai/danmo-make/releases/latest), then run:

```bash
tar -xzf danmo-make-linux-mlx-cuda-x86_64-*.tar.gz
cd danmo-make-linux-mlx-cuda-x86_64-*
./run.sh
```

Open **http://127.0.0.1:7800**. The package contains the native `danqing-api` server and built web UI. Desktop packages can also be built locally; see [build targets](#build-test-and-contribute).

### Windows — NVIDIA CUDA

Windows has no Metal, so the desktop package runs MLX on CUDA. Install the prerequisites below first (they are **not** bundled, same policy as Linux), then run the installer:

1. Install the [NVIDIA driver, CUDA 12.x toolkit and cuDNN 9](#windows--nvidia-cuda-install). The MSVC runtime is bundled, so no separate VC++ install is needed.
2. Download `Danmo.Make_<version>_x64-setup.exe` from [GitHub Releases](https://github.com/danmo-ai/danmo-make/releases/latest) and run it.
3. Launch **Danmo Make**, open **Models**, install a model, and start creating.

The installer ships the app, WebView2, the MSVC runtime and the MLX runtime (`mlxc.dll` / `mlx.dll` / `libopenblas.dll`). `danqing-api` locates CUDA through `CUDA_PATH` / `CUDNN_PATH` or the default `C:\Program Files\NVIDIA\...` locations and exits with the missing file named when something is absent — it never falls back to CPU.

### Run from source

| Tool | Why | Notes |
|---|---|---|
| **Rust** (stable) | engine, server, CLI | On Windows add `x86_64-pc-windows-msvc` (the default host target) |
| **Node.js 20+ / npm** | Vue studio and the Tauri CLI | |
| **CMake 3.25+** | configures MLX / mlx-c | |
| **Ninja** | MLX build generator | Visual Studio "C++ CMake tools" on Windows |
| **MSVC C++ build tools** | compiling MLX and linking Rust | "Desktop development with C++" on Windows |
| **Git submodules** | `mlx`, `mlx-c`, `ggml` under `native/third_party/` | `git clone --recurse-submodules`, or `git submodule update --init --recursive` |
| **CUDA 12.x + cuDNN 9** | MLX CUDA backend | Linux / Windows only; see [runtime dependencies](#runtime-dependencies) |

**32 GB+ RAM is recommended for large models.** macOS builds need Apple Silicon; there is no Intel Mac or CPU-only package.

```bash
git clone --recurse-submodules https://github.com/danmo-ai/danmo-make.git
cd danmo-make
make dev
```

- Studio UI: **http://localhost:5800**
- REST server: **http://127.0.0.1:7800**
- Health check: **http://127.0.0.1:7800/api/system/health**
- Interactive API docs: **http://127.0.0.1:7800/docs**

`make dev` selects `metal,mlx-metal` on macOS and `mlx-cuda` on Linux and Windows. Use `make stop` to stop both development processes.

To build for GPUs outside the shipped architecture list, set the SASS targets before compiling (see [NVIDIA requirements](#nvidia-requirements-linux--windows)):

```bash
export MLX_CUDA_ARCHITECTURES="80;86;89;90"   # e.g. add A100
make pack-linux-desktop
```

### Generate from the terminal

After installing `z-image-turbo` in the workspace:

```bash
cargo run --manifest-path native/Cargo.toml -p danmo-cli \
  --features mlx-metal --bin danmo-generate -- \
  --model z-image-turbo --prompt "a red apple on a white table" \
  --size 512x512 --steps 4 --seed 1 --output out/apple.png
```

On Linux and Windows, replace `mlx-metal` with `mlx-cuda`. Every CLI supports `--help`.

## Runtime dependencies

Danmo Make does not install a Python stack at run time, but it does not ship the GPU stack either: the packages carry the app, the MLX runtime and the web UI, while the CUDA toolkit and cuDNN come from the host. That policy is identical on Linux and Windows so the installer stays ~65 MB instead of ~2.5 GB, and the app always uses the driver already installed on the machine.

| Platform | Backend | Shipped in the package | You install |
|---|---|---|---|
| macOS on Apple Silicon (arm64) | Metal | `libmlx.dylib`, `libmlxc.dylib` | Nothing |
| Linux x86_64 | CUDA | `libmlx.so`, `libmlxc.so`, web UI | NVIDIA driver, CUDA 12.x, cuDNN 9 |
| Windows x86_64 | CUDA | `mlxc.dll`, `mlx.dll`, `libopenblas.dll`, MSVC runtime, WebView2, web UI | NVIDIA driver, CUDA 12.x, cuDNN 9 |

`danqing-api` resolves the CUDA and cuDNN directories before MLX loads any symbol, and exits with install instructions naming the missing file when something is absent. There is no CPU fallback and no "try anyway" path.

### NVIDIA requirements (Linux & Windows)

- An NVIDIA GPU and a driver recent enough for **CUDA 12.9**.
- **CUDA Toolkit 12.x** — the MLX CUDA backend delay-loads `cublasLt64_12`, `cufft64_12`, `cusolver64_12`, `nvrtc64_120_0`, and the cuDNN frontend libraries.
- **cuDNN 9** for CUDA 12.
- Kernel SASS is compiled ahead of time for a fixed architecture list with **no PTX**, so the GPU has to be one of them:

| Package | Compiled for | Covers |
|---|---|---|
| Linux / Linux server | `sm_75`, `80`, `86`, `89`, `90` | T4, A100, A10/A40, L4/L40, H100 |
| Windows | `sm_80`, `86`, `89`, `90`, `120` | A100, RTX 30-series, A10/A40, RTX 40-series, L4/L40, H100/H200, RTX 50-series |

A card outside the list fails with a CUDA *no kernel image* error rather than running slowly. Rebuild with `MLX_CUDA_ARCHITECTURES` to add an architecture.

### Linux — NVIDIA CUDA install

```bash
# 1. Driver
sudo ubuntu-drivers autoinstall            # or install NVIDIA's own driver package

# 2. CUDA toolkit 12.x (NVIDIA repo or the .run installer), then:
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}

# 3. cuDNN 9 (NVIDIA repo .deb)
sudo dpkg -i cudnn-local-repo-*.deb && sudo apt update && sudo apt install libcudnn9-cuda-12
```

`danqing-api` and the desktop shell preflight the sidecar with `ldd` and report the exact missing library. The AppImage does not bundle CUDA or cuDNN.

### Windows — NVIDIA CUDA install

1. **Driver** — [nvidia.com/download](https://www.nvidia.com/Download/index.aspx).
2. **CUDA Toolkit 12.9** — [developer.nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads). The default `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9` is found automatically.
3. **cuDNN 9 for CUDA 12** — [developer.nvidia.com/cudnn](https://developer.nvidia.com/cudnn). Use the installer, or unzip the archive and point `CUDNN_PATH` at its root (`include\cudnn.h` + `lib\x64\cudnn.lib`).
4. **WebView2** — built into Windows 11 and current Windows 10; the NSIS installer bootstraps it otherwise, which needs internet once.

The **Visual C++ 2015–2022 runtime is bundled** and needs no separate install. The installer is per-user and does not elevate, so it ships the MSVC CRT DLLs (`vcruntime140.dll`, `msvcp140.dll`, …) next to `danqing-api.exe` instead of running `vc_redist.x64.exe`, and the desktop shell links the static CRT. Nothing is registered machine-wide and no admin prompt appears.

If the toolkit or cuDNN is somewhere else, set the roots before launching:

```powershell
setx CUDA_PATH  "D:\CUDA\v12.9"
setx CUDNN_PATH "D:\cuDNN\9.23"
```

Reopen the app afterwards so the shell picks up the new environment. A missing import DLL makes the sidecar exit with `0xC0000135`, and the desktop shell turns that into the same install hint.

## One studio for the whole creative flow

| Area | What you can do |
|---|---|
| **Image creation** | Text-to-image, instruction/reference editing, inpainting, outpainting, upscaling, LoRA adapters, and Z-Image ControlNet structural guides |
| **Video creation** | Text-to-video and image-to-video with LTX 2.5, including its two-stage audio-video pipeline |
| **Music & audio** | ACE-Step text-to-music, cover, repaint, lego, extract, and complete workflows with lyrics and musical controls |
| **LoRA workflows** | Use downloaded or user LoRAs; Rust MLX trainers for Z-Image and ERNIE-Image SFT include datasets, checkpoints, deterministic resume, export, and registration, while full-length and CUDA gates continue |
| **Infinite canvas** | Arrange references and results, branch ideas, preserve lineage, and send canvas assets back into creation |
| **Asset library** | Persistent SQLite gallery and workspace, shared by grid and canvas views |
| **Task control** | A global generation queue, priorities, cancellation, SSE progress, persistent logs, and diagnostics |
| **Image production** | Full generation recipes, explicit multi-prompt batches with seed policies, persistent cancel/retry, favorites, comparison, batch upscale, and ZIP export with a complete JSON manifest |
| **Model registry** | Bilingual model cards, curated actions, dense downloads, and local `q4-mixed` conversion |
| **Desktop & web** | Tauri 2 desktop shell plus a Vue 3 web studio over the same local service |

<div align="center">
<table>
  <tr>
    <td><img src="docs/media/readme/readme-01-image-composer.png" alt="Image creation and composer"></td>
    <td><img src="docs/media/readme/readme-02-image-gallery.png" alt="Persistent image gallery"></td>
  </tr>
  <tr>
    <td><img src="docs/media/readme/readme-03-infinite-canvas.png" alt="Infinite canvas with generation lineage"></td>
    <td><img src="docs/media/readme/readme-04-video-gallery.png" alt="LTX video creation and gallery"></td>
  </tr>
  <tr>
    <td><img src="docs/media/readme/readme-05-model-registry.png" alt="Model registry and local installation"></td>
    <td><img src="docs/media/readme/readme-06-audio-gallery.png" alt="ACE-Step audio creation and gallery"></td>
  </tr>
</table>
</div>

## CLI, REST API, and Coding Agents

The UI, HTTP routes, and `danmo-*` commands converge on `danmo_engine::engine_request` and `Engine::execute`. CLI execution is synchronous and writes files directly; it does not create gallery assets or enter the HTTP queue.

| Creation CLI | REST route |
|---|---|
| `danmo-generate` | `POST /api/images/generations` |
| `danmo-edit` | `POST /api/images/edits` |
| `danmo-video-generate` | `POST /api/videos/generations` |
| `danmo-video-edit` | `POST /api/videos/edits` |
| `danmo-audio-generate` | `POST /api/audios/generations` |
| `danmo-audio-edit` | `POST /api/audios/edits` |

Each creation CLI accepts the corresponding REST JSON body and emits automation-friendly output:

```bash
native/target/debug/danmo-generate \
  --request-json '{"model":"z-image-turbo","prompt":"a red apple","size":"512x512","steps":4,"seed":1,"n":1}' \
  --output out/agent-apple.png --json

# Validate request mapping without loading model weights:
native/target/debug/danmo-generate \
  --request-file request.json --output out/dry-run.png --dry-run
```

Use `--request-file -` for stdin. Explicit flags override JSON fields. Sources are absolute or workspace-relative paths rather than gallery asset IDs. The [Coding Agent functional-test guide](docs/cli_agent_testing.md) includes contract checks, failure cases, and real-generation acceptance steps for all six commands.

Remote HTTP clients authenticate with `Authorization: Bearer` using `DANQING_HTTP_API_KEY`; loopback clients skip authentication. The `/mcp/` route and `danqing-mcp` binary are **not** part of this build.

### REST surface

| Area | Endpoints |
|---|---|
| Images | `POST /api/images/generations`, `/edits`, `/upscales`; `GET/POST /api/images/batches`, `GET /api/images/batches/{id}`, `/cancel`, `/retry` |
| Videos | `POST /api/videos/generations`, `/edits`, `/upscales` |
| Audio | `POST /api/audios/generations`, `/edits`, `/lm` |
| Tasks | `GET/PATCH/DELETE /api/tasks/{id}`, SSE `/stream`, `/diagnose` |
| Assets & canvas | `/api/assets`, `PATCH /api/assets/{id}`, `POST /api/assets/export`, `/api/canvas/sessions` |
| Models | `/api/models`, `/api/registry` |
| LoRA training | `/api/loras/training/*`, `/api/datasets/*` |
| System | `/api/system/health`, `/api/settings/*` |

## Model support, with explicit status

Danmo Make does not treat a registry card as proof that an action is implemented. Availability is checked per model family and action; unsupported paths return an error.

| Family | Current MLX path |
|---|---|
| **Z-Image / Z-Image-Turbo** | Image create/edit, ControlNet union, LoRA inference, and Rust MLX LoRA training |
| **ERNIE-Image / Turbo** | SFT 50-step and Turbo 8-step generation, prompt enhancement, streamed previews, and LoRA inference; SFT also trains LoRAs through the native DiffSynth-aligned recipe, while Turbo is inference-only |
| **Flux2 Klein 4B / 9B** | Image create and rewrite on Metal, with dense and locally derived quantized bundles |
| **FLUX 3 Image Klein / Base** | 16-step distilled and 50-step CFG generation, local prompt upsampling, up to 10 references, visual bounding-box layout/editing, native 4K, and LoRA inference; real-weight acceptance is still pending |
| **ACE-Step 1.5** | Music generation, cover, repaint, lego, extract, and complete |
| **LTX 2.5** | Two-stage audio-video create and image-to-video animate |
| **Other registry families** | Qwen Image, Wan, MiniMax, LongCat Avatar, and others remain subject to their individual migration status |

See the [migration and acceptance ledger](docs/rust_mlx_migration_todo.md) and [parity evidence](tests/parity/evidence/) for exact gates. Metal and CUDA are separate acceptance targets; quantized tiers are not marked as performance-gated without evidence.

## Why Rust + MLX?

The native stack is more than a packaging choice:

- **One long-lived MLX executor** owns arrays, streams, compiled functions, and model caches; HTTP and Tokio threads exchange plain data rather than thread-affine MLX values.
- **Production safetensors preserve checkpoint dtype.** Packed affine weights remain packed inside `LinearWeight`; LoRA uses the shared residual path for dense and quantized linears.
- **Reproducible local quantization.** A derived bundle records its recipe, recipe hash, and dense-source layout digest so stale conversions fail with a rebuild instruction.
- **Shared, family-neutral engine layers.** Registry resolution, typed requests, pipelines, weight loading, persistence, CLI, and HTTP adapters do not fork model behavior by host.

### Observed comparisons

Same-model Apple Silicon Metal observations against the previous Python MLX path:

| Workload | Danmo Make — Rust MLX | Python MLX baseline | Observed ratio |
|---|---:|---:|---:|
| Z-Image Turbo `mlx-q4`, 768×1280 — steady active memory | **5.5 GiB** | 7.0 GiB | **80%** |
| Z-Image `mlx-q8` — steady active memory | **10.2 GiB** | 11.5 GiB | **89%** |
| Flux2 Klein 4B `mlx-q4` create — warm p50 | **1.54 s** | 2.24 s | **69%** |
| LTX 2.5 `mlx-q4` create — warm p50 | **15.4 s** | 17.7 s | **87%** |

These are local observations, not universal performance promises. Hardware, model version, action, and warm/cold state matter. Methodology and raw results live in [parity evidence](tests/parity/evidence/), including Z-Image [q4](tests/parity/evidence/zimage-q4-warm-gate-2026-11-18.json) / [q8](tests/parity/evidence/zimage-q8-warm-gate-2026-11-18.json) gates, [Flux2 warm measurements](tests/parity/evidence/flux2-installed-e2e-warm-2026-11-19.json), and [LTX 2.5 acceptance](tests/parity/evidence/ltx25-acceptance-2026-11-19.json).

### Danmo Make or ComfyUI?

ComfyUI is an excellent choice for arbitrary node graphs, experimental workflows, and its broad custom-node ecosystem. Danmo Make optimizes for a different starting point: a curated, local production studio with model installation, media assets, queueing, canvas, API, and CLI already connected.

| Choose | When you want |
|---|---|
| **Danmo Make** | A finished multimodal app, native MLX execution, local asset lineage, and automation without building a workflow graph |
| **ComfyUI** | Maximum graph-level control and access to community nodes or experimental pipelines not registered in Danmo Make |

## Architecture

```text
Vue 3 studio / Tauri 2 desktop / danmo-* CLI
                    │
          HTTP adapters or direct CLI host
                    │
       ResolvePort / ArtifactSink / RunObserver
                    │
       Engine → Session → DiT / Facade pipeline
                    │
          Family driver + shared components
                    │
       MLX executor → mlx-c → MLX C++ runtime
                    │
             Metal or CUDA
```

The server is the Rust `danqing-api` binary; there is no Python API server or Python trainer. Standard DiT phases are `resolve → load → encode → schedule → infer → decode → persist`. Families do not import each other, and shared pipeline/session/runtime/weight code stays family-neutral.

Read the [engine architecture](docs/engine_architecture.md) for execution contracts, cache identity, quantization layout, and runtime invariants.

## Workspace and configuration

| Path | Purpose |
|---|---|
| `~/.danmo-make/` | Control plane: workspace pointer, app configuration, logs, API port |
| `{workspace}/config/` | Runtime registry, presets, and user LoRAs |
| `{workspace}/models/` | Dense and locally derived safetensors bundles |
| `{workspace}/outputs/` | Generated media |
| `{workspace}/db/studio.db` | Tasks and assets in SQLite WAL mode |

Useful overrides:

```bash
DANQING_WORKSPACE=/path/to/workspace
DANQING_USER_DATA_DIR=~/.danmo-make
DANQING_REGISTRY=default_config/models_registry.json
DANQING_DB=db/studio.db
DANQING_HTTP_HOST=127.0.0.1
DANQING_HTTP_PORT=7800
```

The frontend development port defaults to `5800`; override product ports with `DQ_FRONTEND_PORT` and `DQ_BACKEND_PORT`.

## Build, test, and contribute

```bash
make test                # Rust workspace tests
make lint                # rustfmt check
make frontend-typecheck
make frontend-build
make frontend-canvas-unit

make pack-macos-desktop  # macOS arm64 .app / .dmg
make pack-linux-desktop  # Linux x86_64 AppImage / .deb
make pack-windows-desktop # Windows x86_64 NSIS installer (run in a vcvars shell)
make pack-linux-server   # Headless server + web UI tar.gz
make pack-mlx-sidecar    # Release danqing-api binary
```

Packaging runs on the target OS. `make pack-windows-desktop` needs `nvcc`, `cmake`, `ninja` and the MSVC `cl`/`link.exe` on `PATH` — a Developer Command Prompt / `vcvars64.bat` shell, not a plain terminal. CI (`release.yml` on `v*` tags) builds all four artifacts with CUDA 12.9 and cuDNN 9.

Start with [AGENTS.md](AGENTS.md) for repository conventions, backend features, verification commands, and CLI rules. Issues and pull requests are welcome; please keep unsupported-capability errors explicit and include evidence when changing model acceptance status.

### Documentation map

| Resource | Contents |
|---|---|
| [Desktop guide](desktop/README.md) | Tauri development, packaging, signing, and notarization |
| [Engine architecture](docs/engine_architecture.md) | Runtime, engine ports, weights, LoRA, and server integration |
| [CLI agent testing](docs/cli_agent_testing.md) | REST-shaped CLI requests and functional acceptance recipes |
| [Migration ledger](docs/rust_mlx_migration_todo.md) | Remaining model/runtime gates and dated implementation evidence |
| [Releases](https://github.com/danmo-ai/danmo-make/releases) | Desktop/server artifacts and release history |

## License

MIT
