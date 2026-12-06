#!/usr/bin/env bash
# Linux Tauri desktop (MLX CUDA sidecar) — AppImage + .deb
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=out_paths.sh
source "$SCRIPT_DIR/out_paths.sh"

if [[ "$(uname -s)" != Linux ]]; then
  echo "pack-linux-desktop must run on Linux" >&2
  exit 1
fi
if [[ "$(uname -m)" != x86_64 ]]; then
  echo "pack-linux-desktop currently supports x86_64 only (got $(uname -m))" >&2
  exit 1
fi

dq_ensure_out_layout
cd "$DQ_ROOT"
export RELEASE_VERSION="${RELEASE_VERSION:-$(git describe --tags --always --dirty 2>/dev/null || echo dev)}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$DQ_DESKTOP_CARGO}"
mkdir -p "$CARGO_TARGET_DIR"

echo "==> Frontend -> $DQ_FRONTEND_DIST"
(cd "$DQ_ROOT/frontend" && npm install && npm run build)

echo "==> MLX sidecar"
bash "$SCRIPT_DIR/build_mlx_sidecar.sh"

if [[ -n "${DANQING_DESKTOP_VERSION:-}" ]]; then
  bash "$SCRIPT_DIR/set_desktop_version.sh" "$DANQING_DESKTOP_VERSION"
elif git -C "$DQ_ROOT" describe --exact-match --tags HEAD >/dev/null 2>&1; then
  bash "$SCRIPT_DIR/set_desktop_version.sh"
fi
bash "$SCRIPT_DIR/prepare_tauri_resources.sh"
bash "$SCRIPT_DIR/ensure_tauri_resource_stub.sh"
rustup target add x86_64-unknown-linux-gnu
export CI="${CI:-true}"
# linuxdeploy copies every DT_NEEDED library it can resolve into the AppImage.
# For an MLX CUDA sidecar that means the whole host CUDA toolkit — cublasLt,
# cusolver, cusparse, cufft, nvrtc, nvJitLink, cuDNN and NCCL — about 2.4 GB,
# which is why the AppImage used to be ~2 GiB. Those libraries are part of the
# user's CUDA install (the .deb never bundled them either), so keep them on the
# host and fail at startup with a clear message instead of shipping them.
# The GPU driver itself (libcuda / nvidia-ml) is likewise driver-owned: it is
# absent on GPU-less build machines, and a build-time stub inside the AppImage
# would shadow the real driver.
# linuxdeploy reads this list itself (semicolon separated, fnmatch patterns), so
# every hit becomes a warning instead of "Could not find dependency".
CUDA_HOST_LIBS=(
  'libcuda.so*' 'libnvidia-*'
  'libcudart.so*' 'libcublas.so*' 'libcublasLt.so*' 'libcusolver.so*'
  'libcusparse.so*' 'libcufft.so*' 'libcurand.so*' 'libnvrtc.so*'
  'libnvJitLink.so*' 'libnccl.so*' 'libcudnn*.so*'
)
CUDA_EXCLUDES="$(IFS=';'; printf '%s' "${CUDA_HOST_LIBS[*]}")"
export LINUXDEPLOY_EXCLUDED_LIBRARIES="${LINUXDEPLOY_EXCLUDED_LIBRARIES:-$CUDA_EXCLUDES}"
# `-v` matters: at the default verbosity the AppImage bundler swallows the
# output of linuxdeploy and only reports "failed to run linuxdeploy". With
# info verbosity the bundler keeps stderr and puts it in the error.
(cd "$DQ_ROOT/desktop" && npm install && npm exec tauri build -- --target x86_64-unknown-linux-gnu -v -b appimage -b deb)
bash "$SCRIPT_DIR/stage_desktop_bundle.sh"

echo "==> Desktop bundle -> $DQ_DESKTOP_BUNDLE"
find "$DQ_DESKTOP_BUNDLE" -type f \( -name '*.AppImage' -o -name '*.deb' \) 2>/dev/null | head -20 || true
