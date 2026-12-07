#!/usr/bin/env bash
# Build the danqing-api sidecar for desktop / server packs.
# Desktop launcher expects the binary under out/sidecar/danqing-api/.
#
# Features:
#   macOS  → metal,mlx-metal
#   Linux  → mlx-cuda when nvcc is on PATH (toolkit only; no GPU needed to compile)
#   Windows → mlx-cuda (toolkit only; CUDA/cuDNN DLLs stay on the host)
#
# Override: DANQING_SIDECAR_FEATURES=mlx-cuda,metal,... (comma-separated).
#
# macOS layout (required for dyld):
#   danqing-api, libmlxc.dylib, libmlx.dylib, mlx.metallib
#   libjaccl.dylib is staged when MLX built it (macOS 26+ Thunderbolt RDMA).
#   LC_RPATH=@loader_path on the binary and staged dylibs.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FEATURES=()
OS_NAME="$(uname -s 2>/dev/null || echo unknown)"

if [[ -n "${DANQING_SIDECAR_FEATURES:-}" ]]; then
  IFS=',' read -r -a FEATURES <<< "${DANQING_SIDECAR_FEATURES}"
else
  case "$OS_NAME" in
    MINGW*|MSYS*|CYGWIN*)
      # Windows has no Metal. The product runtime is MLX, and MLX's only GPU
      # backend on Windows is CUDA; a Vulkan/ggml fallback is not a product path.
      FEATURES+=(mlx-cuda)
      if ! command -v nvcc >/dev/null 2>&1; then
        echo "ERROR: Windows sidecar requires the CUDA toolkit (nvcc on PATH)." >&2
        echo "       Install CUDA 12.x, then run inside a Developer Command Prompt." >&2
        exit 1
      fi
      ;;
    Darwin)
      FEATURES+=(metal mlx-metal)
      ;;
    Linux)
      if command -v nvcc >/dev/null 2>&1; then
        FEATURES+=(mlx-cuda)
      else
        echo "WARNING: nvcc not found — building danqing-api without mlx-cuda (no MLX GPU backend)" >&2
      fi
      ;;
  esac
fi

ARGS=()
if [[ ${#FEATURES[@]} -gt 0 ]]; then
  IFS=,
  ARGS+=(--features "${FEATURES[*]}")
  unset IFS
  echo "sidecar features: ${FEATURES[*]}"
else
  echo "sidecar features: (default / none)"
fi

if [[ "$OS_NAME" == Linux && "${CI:-}" == "true" ]]; then
  if [[ " ${FEATURES[*]} " != *mlx-cuda* ]]; then
    echo "ERROR: CI Linux release must build danqing-api with mlx-cuda (set DANQING_SIDECAR_FEATURES=mlx-cuda)" >&2
    exit 1
  fi
  if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: mlx-cuda sidecar build requires nvcc on PATH" >&2
    exit 1
  fi
fi

cargo build --release --manifest-path "$ROOT/native/Cargo.toml" -p danmo-server "${ARGS[@]}"
# Honor CARGO_TARGET_DIR: the Linux desktop pack script builds the sidecar into
# out/desktop/cargo, so the binary and MLX runtime must be read from the same
# target directory cargo actually used.
TARGET_ROOT="${CARGO_TARGET_DIR:-$ROOT/native/target}"
case "$TARGET_ROOT" in
  /*) ;;
  *) TARGET_ROOT="$PWD/$TARGET_ROOT" ;;
esac
PROFILE_DIR="$TARGET_ROOT/release"
DST="$ROOT/out/sidecar/danqing-api"
mkdir -p "$DST"
# Fresh stage so stale absolute-rpath dylibs cannot linger.
rm -rf "${DST:?}/"*
SRC="$PROFILE_DIR/danqing-api"
if [[ "$OS_NAME" == MINGW* || "$OS_NAME" == MSYS* || "$OS_NAME" == CYGWIN* ]]; then
  cp "${SRC}.exe" "$DST/danqing-api.exe"
else
  cp "$SRC" "$DST/danqing-api"
  chmod +x "$DST/danqing-api"
fi

needs_mlx_runtime=0
for f in "${FEATURES[@]:-}"; do
  case "$f" in
    mlx|mlx-metal|mlx-cuda) needs_mlx_runtime=1 ;;
  esac
done

find_newest() {
  # $1 = find path root, $2 = MLX runtime file name.
  # Matches both Cargo build-script layouts: build/danmo-mlx-sys-<hash>/out and
  # build/danmo-mlx-sys/<hash>/out (newer Cargo).
  # `-type l` matters: CMake names the Linux library libmlxc.so.0.8.0 and leaves
  # libmlxc.so as a symlink.
  local root="$1"
  local name="$2"
  local best="" best_mtime=-1 mtime path
  while IFS= read -r path; do
    # GNU stat first: BSD `stat -f %m <file>` is GNU's filesystem stat, which
    # prints filesystem info *and* fails, so the swapped order silently yields
    # a garbage path on Linux.
    mtime="$(stat -c %Y "$path" 2>/dev/null || stat -f %m "$path" 2>/dev/null || echo 0)"
    if [[ "$mtime" =~ ^[0-9]+$ ]] && (( mtime > best_mtime )); then
      best_mtime=$mtime
      best=$path
    fi
  done < <(find "$root" \( -type f -o -type l \) -name "$name" -path '*danmo-mlx-sys*' 2>/dev/null)
  printf '%s' "$best"
}

stage_macos_mlx_runtime() {
  local bin="$DST/danqing-api"
  local lib_file metal_file lib_dir metal_dir
  lib_file="$(find_newest "$PROFILE_DIR/build" 'libmlxc.dylib')"
  if [[ -z "$lib_file" || ! -f "$lib_file" ]]; then
    echo "ERROR: libmlxc.dylib not found under $PROFILE_DIR/build (*danmo-mlx-sys*/out/lib)" >&2
    echo "       Rebuild with metal,mlx-metal (got features: ${FEATURES[*]:-none})" >&2
    exit 1
  fi
  lib_dir="$(dirname "$lib_file")"
  metal_file="$(find_newest "$PROFILE_DIR/build" 'mlx.metallib')"
  if [[ -z "$metal_file" || ! -f "$metal_file" ]]; then
    echo "ERROR: mlx.metallib not found under $PROFILE_DIR/build (*danmo-mlx-sys*/out/metal)" >&2
    exit 1
  fi
  metal_dir="$(dirname "$metal_file")"

  local required=(libmlxc.dylib libmlx.dylib)
  # JACCL is MLX's Thunderbolt RDMA backend: it is only built on hosts whose SDK
  # supports it (macOS 26+), so a runner with an older Xcode produces neither
  # the library nor a load command for it. Stage it when present instead of
  # failing a release that does not need it.
  local optional=(libjaccl.dylib)
  local name
  for name in "${required[@]}"; do
    if [[ ! -f "$lib_dir/$name" ]]; then
      echo "ERROR: missing MLX runtime library: $lib_dir/$name" >&2
      exit 1
    fi
    cp "$lib_dir/$name" "$DST/$name"
    chmod 755 "$DST/$name"
  done
  for name in "${optional[@]}"; do
    if [[ -f "$lib_dir/$name" ]]; then
      cp "$lib_dir/$name" "$DST/$name"
      chmod 755 "$DST/$name"
    fi
  done
  cp "$metal_file" "$DST/mlx.metallib"

  # Rewrite absolute build-dir rpaths to @loader_path so the bundle is relocatable.
  local mach
  for mach in "$bin" "$DST"/*.dylib; do
    [[ -f "$mach" ]] || continue
    while IFS= read -r old; do
      [[ -n "$old" ]] || continue
      install_name_tool -delete_rpath "$old" "$mach" 2>/dev/null || true
    done < <(otool -l "$mach" 2>/dev/null | awk '/cmd LC_RPATH/{c=1} c&&/path /{print $2; c=0}')
    install_name_tool -add_rpath "@loader_path" "$mach" 2>/dev/null || true
  done

  # Fail loud if the binary still cannot resolve libmlxc via @rpath.
  if ! otool -L "$bin" | grep -q '@rpath/libmlxc.dylib'; then
    echo "ERROR: $bin does not link @rpath/libmlxc.dylib (unexpected linkage)" >&2
    otool -L "$bin" >&2 || true
    exit 1
  fi
  if ! otool -l "$bin" | grep -A2 'LC_RPATH' | grep -q '@loader_path'; then
    echo "ERROR: $bin missing LC_RPATH @loader_path after install_name_tool" >&2
    otool -l "$bin" | grep -A2 'LC_RPATH' >&2 || true
    exit 1
  fi

  # Ad-hoc sign after Mach-O header edits (required on Apple Silicon).
  for mach in "$bin" "$DST"/*.dylib; do
    [[ -f "$mach" ]] || continue
    codesign -s - --force "$mach" >/dev/null 2>&1 || true
  done

  echo "MLX runtime staged from:"
  echo "  lib:   $lib_dir"
  echo "  metal: $metal_dir"
  echo "  files: $(ls "$DST"/*.dylib "$DST/mlx.metallib" 2>/dev/null | xargs -n1 basename | tr '\n' ' ')(+ @loader_path rpath)"
}

stage_linux_mlx_runtime() {
  local bin="$DST/danqing-api"
  local lib_file lib_dir name
  lib_file="$(find_newest "$PROFILE_DIR/build" 'libmlxc.so')"
  if [[ -z "$lib_file" || ! -f "$lib_file" ]]; then
    # Some builds may use libmlxc.so.0 naming — accept any libmlxc*.
    lib_file="$(find_newest "$PROFILE_DIR/build" 'libmlxc.so*')"
  fi
  if [[ -z "$lib_file" || ! -f "$lib_file" ]]; then
    echo "ERROR: libmlxc.so not found under $PROFILE_DIR/build (*danmo-mlx-sys*/out/lib)" >&2
    exit 1
  fi
  lib_dir="$(dirname "$lib_file")"
  shopt -s nullglob
  local libs=("$lib_dir"/libmlx*.so* "$lib_dir"/libjaccl*.so*)
  shopt -u nullglob
  if [[ ${#libs[@]} -eq 0 ]]; then
    echo "ERROR: no MLX shared libraries in $lib_dir" >&2
    exit 1
  fi
  for name in "${libs[@]}"; do
    # -L dereferences: CMake leaves libmlxc.so as a symlink to the versioned
    # file, and the bundle must ship the real library, not a dangling link.
    cp -aL "$name" "$DST/"
  done
  if command -v patchelf >/dev/null 2>&1; then
    patchelf --set-rpath '$ORIGIN' "$bin"
    for name in "$DST"/libmlx*.so* "$DST"/libjaccl*.so*; do
      [[ -e "$name" ]] || continue
      patchelf --set-rpath '$ORIGIN' "$name" 2>/dev/null || true
    done
  else
    echo "WARNING: patchelf not found — ensure DT_RUNPATH includes \$ORIGIN for packaged libs" >&2
  fi
  echo "MLX runtime staged from $lib_dir ($(ls "$DST"/libmlx* "$DST"/libjaccl* 2>/dev/null | wc -l | tr -d ' ') libs)"
}

stage_windows_mlx_runtime() {
  local lib_file lib_dir name
  lib_file="$(find_newest "$PROFILE_DIR/build" 'mlxc.dll')"
  if [[ -z "$lib_file" || ! -f "$lib_file" ]]; then
    echo "ERROR: mlxc.dll not found under $PROFILE_DIR/build (*danmo-mlx-sys*/out/lib)" >&2
    echo "       Rebuild with mlx-cuda (got features: ${FEATURES[*]:-none})" >&2
    exit 1
  fi
  lib_dir="$(dirname "$lib_file")"
  for name in mlxc.dll mlx.dll; do
    if [[ ! -f "$lib_dir/$name" ]]; then
      echo "ERROR: missing MLX runtime library: $lib_dir/$name" >&2
      exit 1
    fi
    cp -a "$lib_dir/$name" "$DST/$name"
  done
  # MLX's Windows CPU path links the prebuilt OpenBLAS DLL from FetchContent.
  local openblas
  openblas="$(find_newest "$PROFILE_DIR/build" 'libopenblas.dll')"
  if [[ -z "$openblas" || ! -f "$openblas" ]]; then
    echo "ERROR: libopenblas.dll not found under $PROFILE_DIR/build (*openblas*)" >&2
    exit 1
  fi
  cp -a "$openblas" "$DST/libopenblas.dll"
  # CUDA and cuDNN DLLs stay on the host (same policy as the Linux package):
  # danqing-api discovers them and adds their directories to its DLL search path.
  echo "MLX runtime staged from $lib_dir (mlxc.dll, mlx.dll, libopenblas.dll)"
}

if [[ "$needs_mlx_runtime" -eq 1 ]]; then
  case "$OS_NAME" in
    Darwin)
      stage_macos_mlx_runtime
      ;;
    Linux)
      stage_linux_mlx_runtime
      ;;
    MINGW*|MSYS*|CYGWIN*)
      stage_windows_mlx_runtime
      ;;
  esac
fi

echo "sidecar: $DST/ (${FEATURES[*]:-none})"
