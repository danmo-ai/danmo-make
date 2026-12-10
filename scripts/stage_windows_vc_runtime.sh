#!/usr/bin/env bash
# Stage the MSVC 2015-2022 x64 CRT next to danqing-api (app-local deployment).
#
# Rust's MSVC target and MLX's C++ DLLs link the CRT dynamically, so a machine
# without the Visual C++ redistributable cannot start the sidecar: Windows exits
# with 0xC0000135 (STATUS_DLL_NOT_FOUND) inside the loader, before main() runs,
# which no in-process check can turn into a message. The official
# vc_redist.x64.exe is not an option for this installer: Tauri's NSIS installs
# per-user without elevation, and the redist requires an elevated install.
#
# The loader searches the application directory first, so shipping the
# redistributable CRT files next to danqing-api.exe makes the app
# self-contained with no UAC prompt and no machine-wide change. Microsoft
# documents this as "local deployment" and publishes the file set under
# VC\Redist\MSVC\<version>\x64\Microsoft.VC14x.CRT.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

DST="${1:-}"
if [[ -z "$DST" ]]; then
  # shellcheck source=out_paths.sh
  source "$SCRIPT_DIR/out_paths.sh"
  DST="$DQ_SIDECAR_DIR"
fi

# The two DLLs the sidecar and MLX cannot start without. The rest of the CRT
# folder is copied too (msvcp140_1/_2/atomic_wait, concrt140) because MLX's
# C++17 code paths use them.
REQUIRED=(vcruntime140.dll msvcp140.dll)

win_to_unix() {
  # vcvars exports Windows paths ("C:\Program Files\...\VC\Redist\MSVC\14.44",
  # trailing backslash and all).
  local path="${1%/}"
  if command -v cygpath >/dev/null 2>&1; then
    cygpath -u "$path" 2>/dev/null || printf '%s' "$path"
  else
    printf '%s' "$path"
  fi
}

# Every directory that could hold the app-local CRT, in candidate order.
crt_dirs() {
  local redist tools pf
  if [[ -n "${VCToolsRedistDir:-}" ]]; then
    redist="$(win_to_unix "$VCToolsRedistDir")"
    printf '%s\n' "$redist"/x64/Microsoft.VC14*.CRT
  fi
  if [[ -n "${VCToolsInstallDir:-}" ]]; then
    # VCToolsInstallDir is ...\VC\Tools\MSVC\<version>\; the redist sits in
    # ...\VC\Redist\MSVC\<version>\, three levels up.
    tools="$(win_to_unix "$VCToolsInstallDir")"
    printf '%s\n' "$tools"/../../../Redist/MSVC/*/x64/Microsoft.VC14*.CRT
  fi
  for pf in "${PROGRAMFILES:-}" "${ProgramFiles:-}" "/c/Program Files" "/c/Program Files (x86)"; do
    [[ -n "$pf" ]] || continue
    case "$pf" in
      /*) ;;
      *) pf="$(win_to_unix "$pf")" ;;
    esac
    printf '%s\n' \
      "$pf"/Microsoft\ Visual\ Studio/*/*/VC/Redist/MSVC/*/x64/Microsoft.VC14*.CRT \
      "$pf"/Microsoft\ Visual\ Studio/*/VC/Redist/MSVC/*/x64/Microsoft.VC14*.CRT
  done
}

# Newest redist directory first: the sidecar is linked by the newest linker on
# the build machine, and an older private copy of the CRT would be a downgrade.
# Version-aware sort (not plain `sort -r`, which would put 14.9 above 14.10) and
# portable (BSD `sort` has no -V, so the key is computed in awk).
CANDIDATES=()
while IFS=$'\t' read -r _key dir; do
  [[ -n "$dir" ]] && CANDIDATES+=("$dir")
done < <(
  crt_dirs 2>/dev/null | while IFS= read -r dir; do
    [[ -d "$dir" ]] || continue
    ver="$(printf '%s\n' "$dir" | sed -n 's|.*/MSVC/\([0-9][0-9.]*\)/.*|\1|p')"
    key="$(printf '%s\n' "${ver:-0}" | awk -F. '{printf "%04d%04d%04d", $1, $2, $3}')"
    printf '%s\t%s\n' "$key" "$dir"
  done | sort -r -k1,1
)

if [[ ${#CANDIDATES[@]} -eq 0 ]]; then
  echo "ERROR: no Microsoft.VC14x.CRT redistributable found." >&2
  echo "       Run inside a Developer Command Prompt / vcvars64.bat shell with the" >&2
  echo "       'MSVC v143 - VS 2022 C++ x64/x86 build tools' component installed." >&2
  echo "       The installer must ship vcruntime140.dll and msvcp140.dll next to danqing-api.exe." >&2
  exit 1
fi

SRC=""
for dir in "${CANDIDATES[@]}"; do
  complete=1
  for name in "${REQUIRED[@]}"; do
    [[ -f "$dir/$name" ]] || complete=0
  done
  if [[ "$complete" -eq 1 ]]; then
    SRC="$dir"
    break
  fi
done

if [[ -z "$SRC" ]]; then
  echo "ERROR: no complete MSVC CRT directory among:" >&2
  printf '       %s\n' "${CANDIDATES[@]}" >&2
  echo "       Each must contain: ${REQUIRED[*]}" >&2
  exit 1
fi

mkdir -p "$DST"
copied=0
shopt -s nullglob
for dll in "$SRC"/*.dll; do
  cp -a "$dll" "$DST/"
  copied=$((copied + 1))
done
shopt -u nullglob

for name in "${REQUIRED[@]}"; do
  if [[ ! -f "$DST/$name" ]]; then
    echo "ERROR: $name missing from $DST after staging the VC runtime" >&2
    exit 1
  fi
done

echo "==> VC++ runtime staged into $(basename "$DST")/ from $SRC ($copied dlls)"
