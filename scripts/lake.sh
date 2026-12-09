#!/usr/bin/env bash
# Run Lake with isolated local build profiles outside the source checkout.
set -euo pipefail

# Physical paths, so that every spelling of a checkout through symlinks selects the same build
# directory and locks.
default_repo_root="$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
repo_root="$(cd -P "${TORCHLEAN_PACKAGE_ROOT:-$default_repo_root}" && pwd -P)"
# Resolve elan shims against this package's pinned toolchain, even when invoked elsewhere.
cd "$repo_root"
lake_bin="${TORCHLEAN_LAKE:-lake}"
lean_bin="${TORCHLEAN_LEAN:-lean}"

cuda=false
rocm=false
libtorch_home=""
print_build_dir=false
declare -a forwarded=()
declare -a arguments=("$@")

set_config_flag() {
  local config="$1"
  local key="${config%%=*}"
  local value=""
  if [[ "$config" == *=* ]]; then
    value="${config#*=}"
  fi
  case "$key" in
    cuda)
      case "$value" in
        true|1) cuda=true ;;
        *) cuda=false ;;
      esac
      ;;
    rocm)
      case "$value" in
        true|1) rocm=true ;;
        *) rocm=false ;;
      esac
      ;;
    libtorch_home)
      # Trim surrounding whitespace as Lake does. An empty override falls back to the
      # environment or the default.
      value="${value#"${value%%[![:space:]]*}"}"
      value="${value%"${value##*[![:space:]]}"}"
      libtorch_home="$value"
      ;;
  esac
}

i=0
while [[ $i -lt ${#arguments[@]} ]]; do
  argument="${arguments[$i]}"
  case "$argument" in
    --torchlean-build-dir)
      print_build_dir=true
      ;;
    --)
      forwarded+=("$argument")
      i=$((i + 1))
      while [[ $i -lt ${#arguments[@]} ]]; do
        forwarded+=("${arguments[$i]}")
        i=$((i + 1))
      done
      break
      ;;
    -K)
      forwarded+=("$argument")
      i=$((i + 1))
      if [[ $i -ge ${#arguments[@]} ]]; then
        echo "error: -K requires a key=value argument" >&2
        exit 2
      fi
      config="${arguments[$i]}"
      forwarded+=("$config")
      set_config_flag "$config"
      ;;
    -K*)
      forwarded+=("$argument")
      config="${argument#-K}"
      config="${config#=}"
      set_config_flag "$config"
      ;;
    *)
      forwarded+=("$argument")
      ;;
  esac
  i=$((i + 1))
done

if [[ -n "${TORCHLEAN_BUILD_PROFILE:-}" ]]; then
  profile="$TORCHLEAN_BUILD_PROFILE"
elif [[ "$rocm" == true ]]; then
  profile="rocm-libtorch"
elif [[ "$cuda" == true ]]; then
  profile="cuda-libtorch"
else
  profile="cpu"
fi

if [[ -n "${TORCHLEAN_BUILD_ROOT:-}" ]]; then
  build_root="$TORCHLEAN_BUILD_ROOT"
else
  build_root="${XDG_CACHE_HOME:-$HOME/.cache}/torchlean/build"
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "error: scripts/lake.sh requires python3 for build paths and locking" >&2
  exit 127
fi

build_dir_for() {
  # Resolve missing paths without GNU realpath, including on macOS.
  python3 - "$build_root" "$1" "$2" <<'PY'
import hashlib
import os
from pathlib import Path
import sys

build_root, package_root, profile = sys.argv[1:]
toolchain = (Path(package_root) / "lean-toolchain").read_text().strip()
workspace_hash = hashlib.sha256(os.fsencode(package_root + "\0" + toolchain)).hexdigest()[:12]
workspace_id = os.path.basename(package_root) + "-" + workspace_hash
print(os.path.realpath(os.path.join(build_root, workspace_id, profile)))
PY
}

build_dir="$(build_dir_for "$repo_root" "$profile")"

if [[ "$print_build_dir" == true ]]; then
  printf '%s\n' "$build_dir"
  exit 0
fi

if [[ ! -f "$repo_root/lakefile.lean" && ! -f "$repo_root/lakefile.toml" ]]; then
  echo "error: Lake package file not found under: $repo_root" >&2
  exit 2
fi
if ! command -v "$lake_bin" >/dev/null 2>&1; then
  echo "error: Lake executable not found: $lake_bin" >&2
  exit 127
fi
if [[ ${#forwarded[@]} -eq 1 && "${forwarded[0]}" == "--version" ]]; then
  exec "$lake_bin" --version
fi
if ! command -v "$lean_bin" >/dev/null 2>&1; then
  echo "error: Lean executable not found: $lean_bin" >&2
  exit 127
fi
if [[ "$cuda" == true || "$rocm" == true ]]; then
  # CMake owns CUDA SDK discovery. TorchLean builds only C++ sources, so the wrapper does not
  # require nvcc. The selected LibTorch package may itself require a CUDA toolkit.
  declare -a sdk_args=(--package-dir "$repo_root" --resolve-home)
  if [[ -n "$libtorch_home" ]]; then
    sdk_args+=("--libtorch-home=$libtorch_home")
  fi
  TORCHLEAN_LIBTORCH_HOME="$(
    python3 -I "$default_repo_root/scripts/libtorch_build.py" "${sdk_args[@]}")"
  export TORCHLEAN_LIBTORCH_HOME
fi

# The guide and the Python bindings are path dependencies of this checkout: they build the parent
# package through its `.lake/build-cpu` link and share its `.lake/packages` (their `packagesDir`).
path_dependency=false
if [[ "$repo_root" == "$default_repo_root/home_page/blueprint" ||
      "$repo_root" == "$default_repo_root/bindings/python" ]]; then
  path_dependency=true
  checkout_root="$default_repo_root"
else
  checkout_root="$repo_root"
fi

mkdir -p "$repo_root/.lake" "$checkout_root/.lake" "$build_dir"

# Every invocation of a checkout, of the package or of a path dependency, holds the checkout lock:
# it guards the `.lake/build` and `.lake/build-cpu` links, and the dependencies' builds in
# `.lake/packages`, which any of them can write. Each build directory has a lock of its own, taken
# after the checkout lock. All are held for Lake's lifetime.
exec 9>"$checkout_root/.lake/profile.lock"
python3 -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX)'
exec 8>"$build_dir.lock"
python3 -c 'import fcntl; fcntl.flock(8, fcntl.LOCK_EX)'

# Point `.lake/<name>` of a package (default `build`) at a build directory.
use_build_dir() {
  local package_root="$1"
  local target="$2"
  local build_link="$package_root/.lake/${3:-build}"
  if [[ -e "$build_link" && ! -L "$build_link" ]]; then
    cat >&2 <<EOF
error: $build_link is a real directory

scripts/lake.sh will not delete build artifacts. Move or remove that directory once, then rerun;
the wrapper will replace it with a symlink into:
  $target
EOF
    exit 1
  fi

  mkdir -p "$target"
  if [[ -L "$build_link" ]]; then
    local current_target
    current_target="$(readlink "$build_link")"
    if [[ "$current_target" != "$target" ]]; then
      rm "$build_link"
      ln -s "$target" "$build_link"
    fi
  else
    ln -s "$target" "$build_link"
  fi
}

use_build_dir "$repo_root" "$build_dir"
if [[ "$path_dependency" == true ]]; then
  # These path dependencies request cuda=false, and the parent package's `.lake/build-cpu` link
  # (their lakefiles' torchleanBuildDir) points at its cpu directory. The parent's `.lake/build`
  # link stays with its own invocations.
  parent_build_dir="$(build_dir_for "$default_repo_root" cpu)"
  mkdir -p "$parent_build_dir"
  exec 7>"$parent_build_dir.lock"
  python3 -c 'import fcntl; fcntl.flock(7, fcntl.LOCK_EX)'
  use_build_dir "$default_repo_root" "$parent_build_dir" build-cpu
fi

lean_prefix="$("$lean_bin" --print-prefix)"
lean_system_lib="$lean_prefix/lib"
lean_library_lib="$lean_prefix/lib/lean"
export LD_LIBRARY_PATH="$lean_system_lib:$lean_library_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ "$repo_root" == "$default_repo_root" ]]; then
  exec "$lake_bin" -R "-KtorchleanBuildDir=$build_dir" "${forwarded[@]}"
fi
exec "$lake_bin" -R "${forwarded[@]}"
