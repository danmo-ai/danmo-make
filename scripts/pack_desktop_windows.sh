#!/usr/bin/env bash
# Windows x86_64 Tauri desktop (MLX CUDA sidecar) — NSIS installer.
#
# CUDA and cuDNN stay on the host (same policy as the Linux AppImage/.deb):
# danqing-api discovers them at startup and fails loud with install
# instructions when they are missing. The installer only bundles the sidecar,
# the MLX runtime (mlxc.dll / mlx.dll / libopenblas.dll) and the web frontend.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=out_paths.sh
source "$SCRIPT_DIR/out_paths.sh"

OS_NAME="$(uname -s 2>/dev/null || echo unknown)"
case "$OS_NAME" in
  MINGW*|MSYS*|CYGWIN*) ;;
  *)
    echo "pack-windows-desktop must run on Windows (Git Bash / MSYS2). Got $OS_NAME." >&2
    exit 1
    ;;
esac
if [[ "$(uname -m)" != x86_64 ]]; then
  echo "pack-windows-desktop currently supports x86_64 only (got $(uname -m))" >&2
  exit 1
fi
if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: Windows build needs the CUDA toolkit (nvcc on PATH)." >&2
  echo "       Install CUDA 12.x and run inside a Developer Command Prompt / vcvars shell." >&2
  exit 1
fi
for tool in cmake ninja cl; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: $tool not found on PATH (install VS 'Desktop development with C++' + CMake tools)." >&2
    exit 1
  fi
done

# Git Bash puts `/usr/bin` first, and its coreutils `link.exe` shadows the MSVC
# linker: every rustc link then fails with "link.exe returned an unexpected
# error". Re-prepend the VC tools directory so `link.exe` resolves to MSVC.
VC_BIN=""
if [[ -n "${VCToolsInstallDir:-}" ]]; then
  VC_BIN="$(cygpath -u "${VCToolsInstallDir%/}")/bin/HostX64/x64"
elif CL_EXE="$(command -v cl 2>/dev/null)"; then
  VC_BIN="$(dirname "$CL_EXE")"
fi
if [[ -n "$VC_BIN" && -d "$VC_BIN" ]]; then
  export PATH="$VC_BIN:$PATH"
fi
LINK_EXE="$(command -v link.exe 2>/dev/null || true)"
case "$LINK_EXE" in
  ""|/usr/bin/*|/bin/*)
    echo "ERROR: MSVC link.exe is not on PATH (bash resolved '${LINK_EXE:-none}')." >&2
    echo "       Run inside a Developer Command Prompt / vcvars64 shell." >&2
    exit 1
    ;;
esac
echo "==> MSVC linker: $LINK_EXE"

# Match the architectures the release workflow ships (80: A100, 86: RTX
# 30-series / A10 / A40, 89: RTX 40-series / L4 / L40, 90: H100 / H200, 120:
# RTX 50-series). The crate default is the Linux list, which would leave Ampere
# datacenter, Hopper and RTX 50-series cards without a kernel image.
export MLX_CUDA_ARCHITECTURES="${MLX_CUDA_ARCHITECTURES:-80;86;89;90;120}"
echo "==> MLX CUDA architectures: $MLX_CUDA_ARCHITECTURES"

dq_ensure_out_layout
cd "$DQ_ROOT"
export RELEASE_VERSION="${RELEASE_VERSION:-$(git describe --tags --always --dirty 2>/dev/null || echo dev)}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$DQ_DESKTOP_CARGO}"
mkdir -p "$CARGO_TARGET_DIR"

echo "==> Frontend -> $DQ_FRONTEND_DIST"
(cd "$DQ_ROOT/frontend" && npm install && npm run build)

echo "==> MLX sidecar (CUDA)"
bash "$SCRIPT_DIR/build_mlx_sidecar.sh"

# The redistributable is installed per-user without elevation, so it cannot run
# vc_redist.x64.exe. Ship the MSVC CRT next to danqing-api.exe instead: that is
# the directory the loader searches first for the sidecar process, which covers
# danqing-api.exe, mlx.dll, mlxc.dll and libopenblas.dll.
bash "$SCRIPT_DIR/stage_windows_vc_runtime.sh" "$DQ_SIDECAR_DIR"

if [[ -n "${DANQING_DESKTOP_VERSION:-}" ]]; then
  bash "$SCRIPT_DIR/set_desktop_version.sh" "$DANQING_DESKTOP_VERSION"
elif git -C "$DQ_ROOT" describe --exact-match --tags HEAD >/dev/null 2>&1; then
  bash "$SCRIPT_DIR/set_desktop_version.sh"
fi
bash "$SCRIPT_DIR/prepare_tauri_resources.sh"
bash "$SCRIPT_DIR/ensure_tauri_resource_stub.sh"

# The MSVC target is the host default on Windows; adding it is a no-op there and
# keeps a cross-target shell from surprise-building for GNU.
rustup target add x86_64-pc-windows-msvc >/dev/null 2>&1 || true
export CI="${CI:-true}"

echo "==> Tauri build (x86_64-pc-windows-msvc, NSIS)"
(cd "$DQ_ROOT/desktop" && npm install && npm exec tauri build -- --target x86_64-pc-windows-msvc -b nsis)
bash "$SCRIPT_DIR/stage_desktop_bundle.sh"

echo "==> Desktop bundle -> $DQ_DESKTOP_BUNDLE"
find "$DQ_DESKTOP_BUNDLE" -type f \( -name '*.exe' -o -name '*.msi' \) 2>/dev/null | head -20 || true
