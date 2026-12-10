<div align="center">

# Danmo Make

**本地图像、视频与音乐创作工作室——无需先搭工作流。**

由原生 **Rust + MLX** 引擎驱动的开源桌面与 Web 创作套件。在一个本地工作区里生成与编辑图像、创作含声音的视频、生成音乐、训练 LoRA，并管理所有创作结果。

[最新发布](https://github.com/danmo-ai/danmo-make/releases/latest) · [快速开始](#快速开始) · [运行环境依赖](#运行环境依赖) · [功能特性](#一个工作室覆盖完整创作流程) · [CLI 与 API](#cli-rest-api-与-coding-agents) · [架构](#架构) · [English](README.md)

[![发布版本](https://img.shields.io/github/v/release/danmo-ai/danmo-make?label=release)](https://github.com/danmo-ai/danmo-make/releases/latest)
[![引擎测试](https://github.com/danmo-ai/danmo-make/actions/workflows/engine-governance.yml/badge.svg)](https://github.com/danmo-ai/danmo-make/actions/workflows/engine-governance.yml)
![支持平台](https://img.shields.io/badge/macOS_Metal_%7C_Linux_%7C_Windows_CUDA-native-blue)

<img src="docs/media/readme/danmo-make-studio-carousel.gif" alt="Danmo Make 图像创作、画廊、无限画布、视频、模型库与音频工作室" width="100%">

</div>

## 为什么选择 Danmo Make？

Danmo Make 面向希望直接获得**完整本地创作工作室**的用户，而不是再维护一组脚本，或先拼好节点图才能开始创作。

- **图像、视频、音频共处一个工作区。** 从提示词到改图、动画和配乐，不必在多个工具之间来回搬运文件。
- **原生 AI 运行时，无 Python 服务栈。** Rust 统一管理 API、任务队列、模型生命周期与 MLX 执行，支持 Apple Silicon Metal，以及 Linux / Windows 上的 NVIDIA CUDA。
- **真正的资产工作流，不只是一个输出目录。** 内置画廊、无限画布、生成谱系、参考图复用、任务日志和持久化工作区。
- **UI、REST API、CLI 共用同一引擎。** 既可交互创作，也可自动执行生产任务，或让 Coding Agent 运行相同的强类型请求，无需维护第二套集成。
- **可预期的模型管理。** 注册表卡片驱动安装并声明可用 action；dense safetensors 保持 checkpoint dtype，`q4-mixed` 在本机按配方生成。缺失能力显式失败，不做静默降级。

> **一句话：** 打开应用，选择模型卡片，开始创作。媒体留在本地；需要自动化时，仍然调用同一个引擎。

## 快速开始

### macOS 桌面版 — Apple Silicon

1. 从 [GitHub Releases](https://github.com/danmo-ai/danmo-make/releases/latest) 下载最新 arm64 `.dmg`。
2. 打开安装镜像，将 **Danmo Make.app** 拖入「应用程序」。
3. 启动应用，进入「模型」安装模型，然后开始创作。

发布构建使用 Developer ID 签名；CI 配置 Apple 凭据后会执行公证。如果 Gatekeeper 仍出现一次提示，可前往 **系统设置 → 隐私与安全性 → 仍要打开**。详见[桌面版指南](desktop/README.md)。

### Linux — NVIDIA CUDA

Linux 包（服务端 `.tar.gz`、桌面 AppImage / `.deb`）的 MLX 走 CUDA，宿主机需要先装好 [NVIDIA 驱动、CUDA 12.x 与 cuDNN 9](#linux--安装-nvidia-cuda)。这些库不打包：AppImage 只包含应用、WebKit 和 MLX 运行时（`libmlx.so` / `libmlxc.so`），不含约 2.4 GB 的 CUDA SDK。

从 [GitHub Releases](https://github.com/danmo-ai/danmo-make/releases/latest) 下载 `danmo-make-linux-mlx-cuda-x86_64-*.tar.gz`，然后运行：

```bash
tar -xzf danmo-make-linux-mlx-cuda-x86_64-*.tar.gz
cd danmo-make-linux-mlx-cuda-x86_64-*
./run.sh
```

打开 **http://127.0.0.1:7800**。包内包含原生 `danqing-api` 服务和已构建的 Web 界面。各平台安装包也可在本地构建，见[构建与测试](#构建测试与贡献)。

### Windows — NVIDIA CUDA

Windows 没有 Metal，桌面版的 MLX 走 CUDA。请先按下面的步骤装好依赖（同样不打包，策略与 Linux 一致），再运行安装程序：

1. 安装 [NVIDIA 驱动、CUDA 12.x 与 cuDNN 9](#windows--安装-nvidia-cuda)。MSVC 运行库已随安装包提供，无需单独安装 VC++。
2. 从 [GitHub Releases](https://github.com/danmo-ai/danmo-make/releases/latest) 下载 `Danmo.Make_<version>_x64-setup.exe` 并运行。
3. 启动 **Danmo Make**，进入「模型」安装模型，然后开始创作。

安装包内包含应用、WebView2、MSVC 运行库和 MLX 运行时（`mlxc.dll` / `mlx.dll` / `libopenblas.dll`）。`danqing-api` 通过 `CUDA_PATH` / `CUDNN_PATH` 或默认的 `C:\Program Files\NVIDIA\...` 定位 CUDA，缺失时会指出具体文件名并退出，**不会**降级到 CPU。

### 从源码运行

| 工具 | 作用 | 说明 |
|---|---|---|
| **Rust**（stable） | 引擎、服务端、CLI | Windows 需 `x86_64-pc-windows-msvc`（即默认宿主目标） |
| **Node.js 20+ / npm** | Vue 界面与 Tauri CLI | |
| **CMake 3.25+** | 配置 MLX / mlx-c | |
| **Ninja** | MLX 构建生成器 | Windows 上由 VS 的「C++ CMake 工具」提供 |
| **MSVC C++ 生成工具** | 编译 MLX 并为 Rust 链接 | Windows 上选「使用 C++ 的桌面开发」 |
| **Git 子模块** | `native/third_party/` 下的 `mlx`、`mlx-c`、`ggml` | `git clone --recurse-submodules`，或 `git submodule update --init --recursive` |
| **CUDA 12.x + cuDNN 9** | MLX CUDA 后端 | 仅 Linux / Windows，见[运行环境依赖](#运行环境依赖) |

运行大模型建议 **32 GB+ 内存**。macOS 构建需要 Apple Silicon，没有 Intel Mac 也没有纯 CPU 版本。

```bash
git clone --recurse-submodules https://github.com/danmo-ai/danmo-make.git
cd danmo-make
make dev
```

- 创作界面：**http://localhost:5800**
- REST 服务：**http://127.0.0.1:7800**
- 健康检查：**http://127.0.0.1:7800/api/system/health**
- 交互式 API 文档：**http://127.0.0.1:7800/docs**

`make dev` 在 macOS 选择 `metal,mlx-metal`，在 Linux / Windows 选择 `mlx-cuda`。使用 `make stop` 停止两个开发进程。

如需支持安装包架构列表之外的显卡，编译前指定 SASS 目标（见 [NVIDIA 要求](#nvidia-要求linux-与-windows)）：

```bash
export MLX_CUDA_ARCHITECTURES="80;86;89;90"   # 例如加入 A100
make pack-linux-desktop
```

### 从终端生成

在工作区安装 `z-image-turbo` 后：

```bash
cargo run --manifest-path native/Cargo.toml -p danmo-cli \
  --features mlx-metal --bin danmo-generate -- \
  --model z-image-turbo --prompt "a red apple on a white table" \
  --size 512x512 --steps 4 --seed 1 --output out/apple.png
```

Linux / Windows 下将 `mlx-metal` 替换为 `mlx-cuda`。每个 CLI 都支持 `--help`。

## 运行环境依赖

运行时不需要 Python，但 GPU 栈也不随包分发：安装包只带应用、MLX 运行时和 Web 界面，CUDA 工具包与 cuDNN 来自宿主机。Linux 与 Windows 采用同一策略，安装包因此保持在约 65 MB 而不是 2.5 GB，同时始终复用机器上已装好的驱动。

| 平台 | 后端 | 包内自带 | 需要自行安装 |
|---|---|---|---|
| macOS / Apple Silicon（arm64） | Metal | `libmlx.dylib`、`libmlxc.dylib` | 无 |
| Linux x86_64 | CUDA | `libmlx.so`、`libmlxc.so`、Web 界面 | NVIDIA 驱动、CUDA 12.x、cuDNN 9 |
| Windows x86_64 | CUDA | `mlxc.dll`、`mlx.dll`、`libopenblas.dll`、MSVC 运行库、WebView2、Web 界面 | NVIDIA 驱动、CUDA 12.x、cuDNN 9 |

在 MLX 解析任何 CUDA 符号之前，`danqing-api` 会先定位 CUDA 与 cuDNN 目录；缺失时明确指出缺哪个文件并给出安装说明。这里没有 CPU 兜底，也没有「先试试看」的路径。

### NVIDIA 要求（Linux 与 Windows）

- NVIDIA 显卡，以及版本足够新、支持 **CUDA 12.9** 的驱动。
- **CUDA Toolkit 12.x**：MLX 的 CUDA 后端以 delay-load 方式加载 `cublasLt64_12`、`cufft64_12`、`cusolver64_12`、`nvrtc64_120_0` 和 cuDNN 前端库。
- **cuDNN 9**（CUDA 12 版本）。
- 内核 SASS 在编译期按固定架构列表生成，**不含 PTX**，因此显卡必须落在列表中：

| 安装包 | 编译架构 | 覆盖显卡 |
|---|---|---|
| Linux / Linux 服务端 | `sm_75`、`80`、`86`、`89`、`90` | T4、A100、A10/A40、L4/L40、H100 |
| Windows | `sm_80`、`86`、`89`、`90`、`120` | A100、RTX 30 系、A10/A40、RTX 40 系、L4/L40、H100/H200、RTX 50 系 |

列表之外的显卡会直接报 CUDA *no kernel image*，而不是降速运行。需要支持新架构时用 `MLX_CUDA_ARCHITECTURES` 重新编译。

### Linux — 安装 NVIDIA CUDA

```bash
# 1. 驱动
sudo ubuntu-drivers autoinstall            # 或安装 NVIDIA 官方驱动包

# 2. CUDA 工具包 12.x（NVIDIA 源或 .run 安装器），然后：
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}

# 3. cuDNN 9（NVIDIA 源的 .deb）
sudo dpkg -i cudnn-local-repo-*.deb && sudo apt update && sudo apt install libcudnn9-cuda-12
```

`danqing-api` 与桌面壳会用 `ldd` 预检 sidecar，并报出具体缺失的库名。AppImage 不打包 CUDA 或 cuDNN。

### Windows — 安装 NVIDIA CUDA

1. **驱动** — [nvidia.com/download](https://www.nvidia.com/Download/index.aspx)。
2. **CUDA Toolkit 12.9** — [developer.nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads)。默认安装路径 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9` 会被自动发现。
3. **cuDNN 9（CUDA 12）** — [developer.nvidia.com/cudnn](https://developer.nvidia.com/cudnn)。用安装器安装，或解压压缩包后把 `CUDNN_PATH` 指向其根目录（需含 `include\cudnn.h` 与 `lib\x64\cudnn.lib`）。
4. **WebView2** — Windows 11 和较新的 Windows 10 已内置；否则 NSIS 安装程序会自动引导安装，需要联网一次。

**Visual C++ 2015–2022 运行库已随安装包提供**，无需单独安装。安装程序按当前用户安装、不做提权，因此不会运行 `vc_redist.x64.exe`，而是把 MSVC CRT DLL（`vcruntime140.dll`、`msvcp140.dll` 等）放在 `danqing-api.exe` 旁边，桌面外壳则静态链接 CRT。不会向系统注册任何东西，也不会弹出管理员授权。

如果工具包或 cuDNN 装在别处，启动前设置根目录：

```powershell
setx CUDA_PATH  "D:\CUDA\v12.9"
setx CUDNN_PATH "D:\cuDNN\9.23"
```

设置后需重新打开应用，让桌面壳读到新的环境变量。缺少导入 DLL 时 sidecar 会以 `0xC0000135` 退出，桌面壳会把退出码转成同样的安装提示。

## 一个工作室覆盖完整创作流程

| 领域 | 能力 |
|---|---|
| **图像创作** | 文生图、指令/参考改图、局部重绘、扩图、放大、LoRA 适配器，以及 Z-Image ControlNet 结构引导 |
| **视频创作** | 基于 LTX 2.5 的文生视频和图生视频，包含两阶段音视频管线 |
| **音乐与音频** | ACE-Step 文生音乐、翻唱、局部重绘、lego、extract、complete，支持歌词与音乐参数 |
| **LoRA 工作流** | 使用下载或用户 LoRA；Rust MLX Z-Image 与 ERNIE-Image SFT 训练器已包含数据集、checkpoint、续训、导出和注册流程，完整训练与 CUDA 门禁仍在推进 |
| **无限画布** | 排列参考与结果、分支创意、保留生成谱系，并将画布资产送回创作流程 |
| **资产库** | SQLite 持久化画廊与工作区，网格和画布共用同一资产 |
| **任务控制** | 全局生成队列、优先级、取消、SSE 进度、持久日志与诊断 |
| **图像量产** | 完整生成配方、显式多提示词批次与种子策略、持久化取消/重试、收藏、对比、批量放大，以及带完整 JSON 清单的 ZIP 导出 |
| **模型注册表** | 双语模型卡片、明确的 action、dense 下载和本机 `q4-mixed` 转换 |
| **桌面与 Web** | Tauri 2 桌面壳和 Vue 3 Web 工作室，共用本地服务 |

<div align="center">
<table>
  <tr>
    <td><img src="docs/media/readme/readme-01-image-composer.png" alt="图像创作与创作器"></td>
    <td><img src="docs/media/readme/readme-02-image-gallery.png" alt="持久化图像画廊"></td>
  </tr>
  <tr>
    <td><img src="docs/media/readme/readme-03-infinite-canvas.png" alt="带生成谱系的无限画布"></td>
    <td><img src="docs/media/readme/readme-04-video-gallery.png" alt="LTX 视频创作与画廊"></td>
  </tr>
  <tr>
    <td><img src="docs/media/readme/readme-05-model-registry.png" alt="模型注册表与本地安装"></td>
    <td><img src="docs/media/readme/readme-06-audio-gallery.png" alt="ACE-Step 音频创作与画廊"></td>
  </tr>
</table>
</div>

## CLI、REST API 与 Coding Agents

界面、HTTP 路由和 `danmo-*` 命令统一经过 `danmo_engine::engine_request` 与 `Engine::execute`。CLI 同步执行并直接写文件，不创建图库资产，也不进入 HTTP 队列。

| 创作 CLI | REST 路由 |
|---|---|
| `danmo-generate` | `POST /api/images/generations` |
| `danmo-edit` | `POST /api/images/edits` |
| `danmo-video-generate` | `POST /api/videos/generations` |
| `danmo-video-edit` | `POST /api/videos/edits` |
| `danmo-audio-generate` | `POST /api/audios/generations` |
| `danmo-audio-edit` | `POST /api/audios/edits` |

每个创作 CLI 都能接收对应 REST JSON 请求体，并输出适合自动化的结果：

```bash
native/target/debug/danmo-generate \
  --request-json '{"model":"z-image-turbo","prompt":"a red apple","size":"512x512","steps":4,"seed":1,"n":1}' \
  --output out/agent-apple.png --json

# 不加载模型权重，仅验证请求映射：
native/target/debug/danmo-generate \
  --request-file request.json --output out/dry-run.png --dry-run
```

`--request-file -` 可从 stdin 读取。显式命令行参数覆盖 JSON 同名字段。源媒体使用绝对路径或工作区相对路径，而不是图库资产 ID。[Coding Agent 功能测试手册](docs/cli_agent_testing.md)提供六个命令的契约检查、失败用例和真实生成验收步骤。

远程 HTTP 客户端使用 `DANQING_HTTP_API_KEY` 携带 `Authorization: Bearer`；loopback 客户端免密。本构建**不包含** `/mcp/` 路由和 `danqing-mcp` 二进制。

### REST 接口一览

| 领域 | 端点 |
|---|---|
| 图像 | `POST /api/images/generations`、`/edits`、`/upscales`；`GET/POST /api/images/batches`、`GET /api/images/batches/{id}`、`/cancel`、`/retry` |
| 视频 | `POST /api/videos/generations`、`/edits`、`/upscales` |
| 音频 | `POST /api/audios/generations`、`/edits`、`/lm` |
| 任务 | `GET/PATCH/DELETE /api/tasks/{id}`，SSE `/stream`、`/diagnose` |
| 资产与画布 | `/api/assets`、`PATCH /api/assets/{id}`、`POST /api/assets/export`、`/api/canvas/sessions` |
| 模型 | `/api/models`、`/api/registry` |
| LoRA 训练 | `/api/loras/training/*`、`/api/datasets/*` |
| 系统 | `/api/system/health`、`/api/settings/*` |

## 模型支持与明确状态

Danmo Make 不会把注册表卡片当成 action 已实现的证明。系统按模型族和 action 检查可用性；未支持的路径会返回错误。

| 模型族 | 当前 MLX 路径 |
|---|---|
| **Z-Image / Z-Image-Turbo** | 图像生成/编辑、ControlNet union、LoRA 推理和 Rust MLX LoRA 训练 |
| **ERNIE-Image / Turbo** | SFT 50 步与 Turbo 8 步生成、提示词增强、流式预览、LoRA 推理；SFT 支持 DiffSynth 配方的 Rust MLX LoRA 训练，Turbo 不开放训练 |
| **Flux2 Klein 4B / 9B** | Metal 图像 create 与 rewrite，支持 dense 和本机派生量化包 |
| **FLUX 3 Image Klein / Base** | 蒸馏 16 步与 Base 50 步 CFG、本地提示词扩写、最多 10 图参考、可视化边界框布局/编辑、原生 4K、LoRA 推理；真权重验收仍待完成 |
| **ACE-Step 1.5** | 音乐生成、cover、repaint、lego、extract、complete |
| **LTX 2.5** | 两阶段音视频 create 和图生视频 animate |
| **其他注册表模型族** | Qwen Image、Wan、MiniMax、LongCat Avatar 等以各自迁移状态为准 |

具体门禁见[迁移与验收台账](docs/rust_mlx_migration_todo.md)及 [parity 证据](tests/parity/evidence/)。Metal 与 CUDA 是独立验收目标；没有证据时不会把量化档标成性能验收通过。

## 为什么是 Rust + MLX？

原生栈带来的不只是更小的安装包：

- **单一长生命周期 MLX 执行器**持有数组、流、编译函数与模型缓存；HTTP/Tokio 线程只传递普通数据，不跨线程传递 MLX 线程亲和值。
- **生产 safetensors 保持 checkpoint dtype。** packed 仿射权重在 `LinearWeight` 中保持 packed；dense 与量化 linear 共用 LoRA 残差路径。
- **可复现的本机量化。** 派生包记录配方、配方哈希和 dense 源布局摘要；过期转换会明确要求重新构建。
- **共享层不感知模型族。** 注册表解析、强类型请求、管线、权重加载、持久化、CLI 和 HTTP 适配器不会按宿主分叉模型行为。

### 实测对比

以下为同模型 Apple Silicon Metal 上，相对此前 Python MLX 路径的观测值：

| 工作负载 | Danmo Make — Rust MLX | Python MLX 基线 | 观测比例 |
|---|---:|---:|---:|
| Z-Image Turbo `mlx-q4`，768×1280，稳态 active 显存 | **5.5 GiB** | 7.0 GiB | **80%** |
| Z-Image `mlx-q8`，稳态 active 显存 | **10.2 GiB** | 11.5 GiB | **89%** |
| Flux2 Klein 4B `mlx-q4` create，热机 p50 | **1.54 秒** | 2.24 秒 | **69%** |
| LTX 2.5 `mlx-q4` create，热机 p50 | **15.4 秒** | 17.7 秒 | **87%** |

这些是本机观测，不是对所有环境的性能承诺。硬件、模型版本、action 和冷热状态都会影响结果。方法与原始结果见 [parity 证据](tests/parity/evidence/)，包括 Z-Image [q4](tests/parity/evidence/zimage-q4-warm-gate-2026-11-18.json) / [q8](tests/parity/evidence/zimage-q8-warm-gate-2026-11-18.json) 门禁、[Flux2 热机测量](tests/parity/evidence/flux2-installed-e2e-warm-2026-11-19.json)和 [LTX 2.5 验收](tests/parity/evidence/ltx25-acceptance-2026-11-19.json)。

### 选择 Danmo Make 还是 ComfyUI？

ComfyUI 非常适合任意节点图、实验工作流和丰富的 custom-node 生态。Danmo Make 选择的是另一种起点：把模型安装、媒体资产、队列、画布、API 和 CLI 已连接好的本地创作工作室。

| 选择 | 适合场景 |
|---|---|
| **Danmo Make** | 需要完整多模态应用、原生 MLX 执行、本地资产谱系，以及无需搭建节点图的自动化 |
| **ComfyUI** | 需要最大图级控制，或 Danmo Make 尚未收录的社区节点和实验管线 |

## 架构

```text
Vue 3 工作室 / Tauri 2 桌面 / danmo-* CLI
                    │
          HTTP 适配器或 CLI 直连宿主
                    │
       ResolvePort / ArtifactSink / RunObserver
                    │
       Engine → Session → DiT / Facade pipeline
                    │
          模型族驱动 + 共享组件
                    │
       MLX executor → mlx-c → MLX C++ runtime
                    │
               Metal 或 CUDA
```

服务端是 Rust `danqing-api` 二进制，没有 Python API 服务或 Python 训练器。标准 DiT 阶段为 `resolve → load → encode → schedule → infer → decode → persist`。模型族之间不相互 import，共享 pipeline/session/runtime/weights 代码不感知 family id。

执行契约、缓存标识、量化布局和运行时约束详见[引擎架构](docs/engine_architecture.md)。

## 工作区与配置

| 路径 | 用途 |
|---|---|
| `~/.danmo-make/` | 控制面：工作区指针、应用配置、日志、API 端口 |
| `{workspace}/config/` | 运行时注册表、预设和用户 LoRA |
| `{workspace}/models/` | dense 与本机派生 safetensors 包 |
| `{workspace}/outputs/` | 生成媒体 |
| `{workspace}/db/studio.db` | SQLite WAL 任务与资产数据 |

常用覆盖项：

```bash
DANQING_WORKSPACE=/path/to/workspace
DANQING_USER_DATA_DIR=~/.danmo-make
DANQING_REGISTRY=default_config/models_registry.json
DANQING_DB=db/studio.db
DANQING_HTTP_HOST=127.0.0.1
DANQING_HTTP_PORT=7800
```

前端开发端口默认 `5800`；可通过 `DQ_FRONTEND_PORT` 和 `DQ_BACKEND_PORT` 覆盖产品端口。

## 构建、测试与贡献

```bash
make test                # Rust workspace 测试
make lint                # rustfmt 检查
make frontend-typecheck
make frontend-build
make frontend-canvas-unit

make pack-macos-desktop  # macOS arm64 .app / .dmg
make pack-linux-desktop  # Linux x86_64 AppImage / .deb
make pack-windows-desktop # Windows x86_64 NSIS 安装包（需在 vcvars 环境运行）
make pack-linux-server   # 无头服务端 + Web UI tar.gz
make pack-mlx-sidecar    # 发布用 danqing-api 二进制
```

打包必须在目标系统上运行。`make pack-windows-desktop` 要求 `nvcc`、`cmake`、`ninja` 以及 MSVC 的 `cl` / `link.exe` 都在 `PATH` 上——即 Developer Command Prompt / `vcvars64.bat` 环境，普通终端不行。CI（`release.yml`，`v*` 标签触发）会用 CUDA 12.9 与 cuDNN 9 构建全部四个产物。

仓库规范、后端 feature、验证命令和 CLI 规则请先阅读 [AGENTS.md](AGENTS.md)。欢迎 Issue 和 Pull Request；未支持能力必须保持显式报错，更新模型验收状态时请附带证据。

### 文档导航

| 文档 | 内容 |
|---|---|
| [桌面版指南](desktop/README.md) | Tauri 开发、打包、签名与公证 |
| [引擎架构](docs/engine_architecture.md) | 运行时、引擎端口、权重、LoRA 与服务集成 |
| [CLI Agent 测试](docs/cli_agent_testing.md) | REST-shaped CLI 请求与功能验收步骤 |
| [迁移台账](docs/rust_mlx_migration_todo.md) | 剩余模型/运行时门禁与实现证据 |
| [发布页](https://github.com/danmo-ai/danmo-make/releases) | 桌面/服务端产物与发布历史 |

## 许可证

MIT
