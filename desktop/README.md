# Danmo Make — Tauri 2 desktop shell

Language: 中文 below · English summary first.

Native **Tauri 2** window. The API is the Rust binary `danqing-api` built with **MLX** (`mlx-metal` on macOS, `mlx-cuda` on Linux and Windows). Engine rules: [docs/engine_architecture.md](../docs/engine_architecture.md).

| Platform | Runtime | Artifact |
|----------|---------|----------|
| **macOS** (Apple Silicon) | MLX Metal | `.app` / `.dmg` |
| **Linux x64 desktop** | MLX CUDA sidecar | AppImage / `.deb` (local pack; CI may omit) |
| **Linux server** | MLX `danqing-api` + built UI | `danmo-make-linux-mlx-cuda-*.tar.gz` |
| **Windows desktop** | MLX CUDA sidecar | NSIS `.exe` (`make pack-windows-desktop`) |

Product name: Danmo Make. Technical ids remain `danqing-*` ([AGENTS.md](../AGENTS.md)).

---

# Danmo Make — Tauri 2 桌面壳

本目录是 **Tauri 2** 窗口。API 为 Rust 二进制 `danqing-api`（**MLX**：macOS `mlx-metal`，Linux / Windows `mlx-cuda`）。引擎原则见 [docs/engine_architecture.md](../docs/engine_architecture.md)。

- **macOS**：MLX Metal sidecar
- **Linux 桌面**：MLX CUDA sidecar（AppImage / `.deb`，本地打包）
- **Linux 服务端**：`danqing-api` + 已构建界面，`./run.sh` 直接启动二进制
- **Windows 桌面**：MLX CUDA sidecar，NSIS 安装包（`make pack-windows-desktop`）

产品名为 Danmo Make；技术 id 仍为 `danqing-*`（见仓库根 [AGENTS.md](../AGENTS.md)）。

## 构建产物目录

打包产物在仓库根 **`out/`** 下（`scripts/out_paths.sh`）：

| 路径 | 内容 |
|------|------|
| `out/frontend/dist/` | Vite 生产构建 |
| `out/sidecar/danqing-api/` | 发布用 `danqing-api`（MLX features） |
| `out/desktop/bundle/` | `.dmg` / AppImage / `.deb` / NSIS `nsis/*-setup.exe` |
| `out/desktop/cargo/` | Cargo 中间产物 |

## 前置

- **Rust**（`cargo` 在 PATH）
- **Node.js**（`npm`）
- Linux 桌面另需 WebKitGTK 等（本地 `make pack-linux-desktop`；CI 视 workflow 而定）
- Windows 打包需 VS「使用 C++ 的桌面开发」（`cl` / `link.exe`）、CMake、Ninja、CUDA 12.x（`nvcc`），并在 Developer Command Prompt / `vcvars64.bat` 环境中运行

### Linux 运行时依赖（CUDA 不自带）

Linux 的 AppImage / `.deb` / server `.tar.gz` **不打包 CUDA 与 cuDNN**：这些属于用户的驱动与 CUDA 安装（AppImage 原本因此膨胀到约 2 GiB，其中 cublasLt 749 MB、cusparse 485 MB、nccl 411 MB、cusolver 301 MB、cufft 290 MB）。运行前需在本机安装 **NVIDIA 驱动 + CUDA 12.x + cuDNN 9**，并让库进入动态链接器搜索路径（例如 `/usr/local/cuda/lib64` 加入 `LD_LIBRARY_PATH`）。

缺库时不会静默降级：桌面壳在启动 sidecar 前用 `ldd` 解析 `danqing-api`，把缺失的库列在启动错误页上；server 包的 `run.sh` 直接由动态链接器报错。MLX 的 NCCL 分布式后端在构建期关闭，因此 `libmlx.so` 不依赖 `libnccl.so.2`。

### Windows 运行时依赖（CUDA 不自带）

Windows 包同样 **不打包 CUDA 与 cuDNN**，只带 sidecar、MLX 运行时（`mlxc.dll` / `mlx.dll` / `libopenblas.dll`）、MSVC 运行库、WebView2 和 Web 界面。宿主机需要 **NVIDIA 驱动 + CUDA 12.x + cuDNN 9**；VC++ 运行库不用另装（见下），安装步骤见仓库根 [README_zh.md → 运行环境依赖](../README_zh.md#运行环境依赖)。

**MSVC 运行库的打包方式**：NSIS 安装程序按当前用户安装、不弹 UAC，因此无法运行 `vc_redist.x64.exe`。改为

- `scripts/stage_windows_vc_runtime.sh` 从 `VCToolsRedistDir` / `VCToolsInstallDir` / `Program Files` 找到 `Microsoft.VC14x.CRT`，把 `vcruntime140.dll`、`msvcp140.dll` 等复制到 sidecar 目录，随 `danqing-api` 资源一起进包，加载时从进程自己的目录命中——覆盖 `danqing-api.exe`、`mlx.dll`、`mlxc.dll`；
- 桌面壳 `danqing-desktop.exe` 通过 `desktop/.cargo/config.toml` 的 `+crt-static` 静态链接 CRT，自身不再依赖任何 CRT DLL。

这样在从未装过 VC++ 的干净机器上也不会出现 `0xC0000135`（`STATUS_DLL_NOT_FOUND`）。

`danqing-api` 启动前会把发现的 CUDA / cuDNN 目录（`CUDA_PATH`、`CUDNN_PATH` 或 `C:\Program Files\NVIDIA\...`）插到进程 `PATH` 最前面；一个都找不到时直接退出并给出安装说明。缺导入 DLL 时 sidecar 以 `0xC0000135` 退出，桌面壳会把它转成同样的提示。

## 开发（`make dev-desktop`）

```bash
make dev-desktop
# 已有 API 时：SKIP_BACKEND=1 make dev-desktop
```

- `cargo run -p danmo-server` 启动 `danqing-api`（`:7800`，需 `mlx-metal` / `mlx-cuda` feature）
- Tauri `beforeDevCommand` 启动 Vite HMR（`:5800`）
- 原生窗口加载 Vite；`Ctrl+C` / `make stop` 清理

## 发布构建

```bash
make pack-macos-desktop      # Darwin arm64 · mlx-metal · .app/.dmg
make pack-linux-desktop      # Linux x86_64 · mlx-cuda · AppImage/.deb（本地）
make pack-linux-server       # 无头 mlx-cuda API + 界面
make pack-windows-desktop    # Windows x86_64 · mlx-cuda · NSIS .exe（vcvars 环境）
make pack-windows-sidecar    # 仅 sidecar（不打包界面）
```

| 脚本 | Make 目标 |
|------|-----------|
| `scripts/pack_desktop_macos.sh` | `pack-macos-desktop` |
| `scripts/pack_desktop_linux.sh` | `pack-linux-desktop` |
| `scripts/package_mlx_server.sh` | `pack-linux-server` |
| `scripts/pack_desktop_windows.sh` | `pack-windows-desktop` |

顺序：`out/frontend/dist` → `scripts/build_mlx_sidecar.sh` → Tauri → `out/desktop/bundle/`。服务端包不走 Tauri，`./run.sh` 执行 `danqing-api`。

### macOS Developer ID 签名与公证

与 [danmo-novel](https://github.com/danmo-ai/danmo-novel) 相同：`scripts/tauri_build_macos.sh` 在 **Tauri 打包前**对 `desktop/src-tauri/danqing-api` 内 Mach-O 做 Developer ID 签名；设齐公证变量后对自制 DMG 走 `notarytool`。

**本机有证书时：**

```bash
export APPLE_SIGNING_IDENTITY='Developer ID Application: …'
export APPLE_ID=…
export APPLE_PASSWORD=…   # App 专用密码
export APPLE_TEAM_ID=…
make pack-macos-desktop
```

**写入 GitHub Actions secrets（从钥匙串导出 p12，无需手搓 base64）：**

```bash
make set-release-secrets
# 或 scripts/gh_set_release_secrets.sh
```

| Secret | 用途 |
|--------|------|
| `APPLE_CERTIFICATE` | Developer ID Application `.p12`（单行 base64） |
| `APPLE_CERTIFICATE_PASSWORD` | 导出/导入 p12 的密码 |
| `APPLE_SIGNING_IDENTITY` | 与证书 CN 完全一致 |
| `APPLE_ID` / `APPLE_PASSWORD` / `APPLE_TEAM_ID` | 公证（可选；缺则只签名不公证） |

CI：`.github/workflows/release.yml` 在 macOS job 中调用 `scripts/ci_import_apple_cert.sh`；未配置 secrets 时仍 ad-hoc 打包。

后端在 **编译期** 由 Cargo feature 决定（`mlx-metal` / `mlx-cuda`）。`GET /api/system/health` 返回当前 backend 与探针摘要。

## 运行时环境变量

| 变量 | 说明 |
|------|------|
| `DANQING_HTTP_HOST` | 服务端包默认 `127.0.0.1` |
| `DANQING_HTTP_PORT` | 默认 `7800`；Tauri 开发时注入空闲端口 |
| `DANQING_REGISTRY` | 注册表路径 |
| `DANQING_DB` | SQLite 路径 |
| `DANQING_WORKSPACE` | 工作区根（模型 / 输出） |
| `DANQING_USER_DATA_DIR` | 控制面根目录，默认 `~/.danmo-make` |

## 安装后打开

正式 Release（CI 已配置 `APPLE_*` secrets）为 **Developer ID 签名**；配齐公证凭据时还会 **notarize + staple**。拖入「应用程序」后一般可 **双击直接打开**。

若本机未配证书（ad-hoc 包）或 Gatekeeper 仍拦截一次：

1. **系统设置 → 隐私与安全性 → 仍要打开**（仅签名未公证时较常见）。
2. 或去掉隔离属性（把路径换成你的 `.app` 实际位置）：

```bash
xattr -dr com.apple.quarantine "/Applications/Danmo Make.app"
```