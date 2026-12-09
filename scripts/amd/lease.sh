#!/usr/bin/env bash
# The GPU checks of TorchLean on a fresh GPU node, from a tarball of `scripts/amd/pack.sh`, with
# nothing interactive. The stages: unpack the tarball, install elan and the pinned toolchain,
# install the pinned ROCm torch (and a CMake of at least 3.25 if the node's is older), check the
# device's runtime compiler and kernel launches (`device_check.py`), fetch Mathlib's build cache,
# build the LibTorch bridge, build `gpu_checks` (`TorchLeanTest.GPU.Main`) and the modules it
# imports with the examples' `torchlean`, run each check of `gpu_checks list` in its own process,
# run each example of TL_MODELS on the device, and write the summary. Each stage prints its time
# and leaves a marker in <work>/stages when it ends; a rerun, for example after the container
# stopped, starts at the first stage without one, so it loses at most the stage it interrupted
# (Lake resumes an interrupted build at the modules it had not finished). The checks and
# the examples run again on every run and skip each name with a result. A new work directory has no
# <work>/stages: with the results directory of an earlier run on the same GPUs copied to
# <work>/results, it builds again and runs only the checks that results/checks.tsv does not list. A
# run resumes only with the tarball, the settings, the torch and the devices of the run that made
# the markers and results (each GPU's name and identity, the driver and the variables that choose
# the GPUs the runtime sees), which results/run.txt and stages/run.txt record; with others it
# refuses to start, so a node with other GPUs, even of the same model, starts with new results and
# stages directories.
#
# Usage: scripts/amd/lease.sh <torchlean.tar.gz> [work directory, by default $HOME/tl-amd], with
# `packages.py` beside it, or beside the file a link to it names (`node.sh` copies both), which
# checks the packages the tarball holds.
#
# The results go to <work>/results and <work>/results.tar.gz: lease.log, one log per stage and per
# check and per model, stages.tsv, checks.tsv and models.tsv (name, result, seconds), device.log,
# versions.txt (node, devices, ROCm or CUDA, torch, Lean) and SUMMARY.md, which also counts the
# logs' "(null): No such file or directory" lines (see AMDGPU_ASIC_ID_TABLE_PATHS below).
#
# Environment:
#   TL_GPU             rocm (the default, `-Krocm=true`) or cuda (`-Kcuda=true`, a rehearsal on an
#                      NVIDIA GPU, which needs TL_TORCH_HOME)
#   TL_TORCH_HOME      a torch package directory to build against instead of the pinned wheel
#   TL_TORCH_SPEC      the pinned wheel, `name==version` (default torch==2.13.0+rocm7.2, the ROCm
#                      release of the stock container's 7.2.4), and TL_TORCH_INDEX its index
#                      (default https://download.pytorch.org/whl/rocm7.2)
#   TL_CHECKS          the checks to run, separated by spaces (default: all of `gpu_checks list`);
#                      a name that `gpu_checks list` does not print is refused before any check runs
#   TL_CHECK_TIMEOUT   seconds each check may take (default 2400)
#   TL_MODELS          the examples to run with `torchlean <name> --device cuda`, separated by
#                      spaces (default gat, which trains with its leaky ReLU on the generated
#                      kernel, and quickstart_custom_ops, whose `gate` runs on its generated
#                      kernel); each passes when it exits 0; a name that `torchlean --list` does
#                      not print is refused before any check runs
#   ROCM_PATH          the ROCm installation (default /opt/rocm), PYTORCH_ROCM_ARCH (default gfx950)
#   TORCHLEAN_BUILD_ROOT  where Lake builds (default <work>/build)
#   ELAN_HOME          where elan and the toolchain go (default <work>/elan, which a new container
#                      on the same work directory finds again)
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: scripts/amd/lease.sh <torchlean.tar.gz> [work directory]" >&2
  exit 2
fi
tarball="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
work="${2:-$HOME/tl-amd}"
mkdir -p "$work"
work="$(cd "$work" && pwd)"
tree="$work/torchlean"
# The check of the unpacked packages is the `packages.py` beside this script, beside the file
# itself when it is run through a link, not the tarball's copy, which is that of the tree it
# packed: a tarball packed before `packages.py` existed has none. It is read now, on every run,
# since this script may lie in the tree that the unpack stage deletes and unpacks again.
checker="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/packages.py"
if [[ ! -f "$checker" ]]; then
  echo "lease.sh: missing $checker, which checks the packages of the tarball" >&2
  exit 2
fi
checker_source="$(< "$checker")"
results="$work/results"
marks="$work/stages"
mkdir -p "$results/checks" "$results/models" "$marks"
exec > >(tee -a "$results/lease.log") 2>&1

gpu="${TL_GPU:-rocm}"
case "$gpu" in
  rocm)
    export ROCM_PATH="${ROCM_PATH:-/opt/rocm}" HIP_PLATFORM=amd
    export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx950}"
    ;;
  cuda)
    if [[ -z "${TL_TORCH_HOME:-}" ]]; then
      echo "lease.sh: TL_GPU=cuda needs TL_TORCH_HOME, a CUDA torch package" >&2
      exit 2
    fi
    ;;
  *)
    echo "lease.sh: TL_GPU must be rocm or cuda, not $gpu" >&2
    exit 2
    ;;
esac
export ELAN_HOME="${ELAN_HOME:-$work/elan}"
export PATH="$ELAN_HOME/bin:$work/python/bin:$PATH"
export TORCHLEAN_BUILD_ROOT="${TORCHLEAN_BUILD_ROOT:-$work/build}"
torch_home="${TL_TORCH_HOME:-$work/python/torch}"
# The torch that the bridge is built against is the one Python imports.
export PYTHONPATH="$(dirname "$torch_home"):$work/python${PYTHONPATH:+:$PYTHONPATH}"
lake=("$tree/scripts/lake.sh" "-K$gpu=true" "-Klibtorch_home=$torch_home")
torch_spec="${TL_TORCH_SPEC:-torch==2.13.0+rocm7.2}"
if [[ -z "${TL_TORCH_HOME:-}" && ! "$torch_spec" =~ ^[A-Za-z0-9._-]+==[A-Za-z0-9.+!_-]+$ ]]; then
  echo "lease.sh: TL_TORCH_SPEC must pin one version, name==version, not $torch_spec" >&2
  exit 2
fi
torch_index="${TL_TORCH_INDEX:-https://download.pytorch.org/whl/rocm7.2}"
check_timeout="${TL_CHECK_TIMEOUT:-2400}"
begin=$(date +%s)

# A stage marker or a result holds for the tarball, the settings, the torch and the devices it was
# made with. They are recorded in results/run.txt and stages/run.txt, and a run with others, or
# markers and results with no record, would credit one tree's checks to another: refuse to resume
# over them. A torch package directory is known by its version.py, which names its release and
# commit; a wheel by its pin. The devices are each GPU's name and identity, the driver, and the
# variables that choose which GPUs the runtime sees, which the listings need not honor.
if [[ -n "${TL_TORCH_HOME:-}" ]]; then
  torch_identity="$TL_TORCH_HOME: $(grep -E "^(__version__|git_version|cuda|hip)\b" \
    "$TL_TORCH_HOME/version.py" 2>/dev/null | tr '\n' ' ' || true)"
else
  torch_identity="$torch_spec from $torch_index"
fi
if [[ "$gpu" == rocm ]]; then
  devices="$({ "$ROCM_PATH/bin/rocminfo" | grep -E "Marketing Name|Name: +gfx|Uuid: +GPU-" |
    sort | uniq -c; "$ROCM_PATH/bin/rocm-smi" --showdriverversion | grep -i "driver version"; } \
    2>/dev/null || true)"
else
  devices="$(nvidia-smi --query-gpu=index,uuid,name,driver_version --format=csv,noheader \
    2>/dev/null || true)"
fi
for variable in CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
  if [[ -v $variable ]]; then devices+=$'\n'"$variable=${!variable}"; fi
done
run_key="pack sha256 $(sha256sum "$tarball" | cut -d' ' -f1)
gpu $gpu, arch ${PYTORCH_ROCM_ARCH:-none}
torch $torch_identity
devices ${devices:-none found}
check timeout $check_timeout s"
for record in "$results/run.txt" "$marks/run.txt"; do
  directory="$(dirname "$record")"
  if [[ -f "$record" && "$(cat "$record")" == "$run_key" ]]; then continue; fi
  if [[ -f "$record" ]] || find "$directory" -mindepth 1 -maxdepth 1 -type f \
      ! -name lease.log | grep -q .; then
    echo "lease.sh: $directory holds the markers or results of another tarball, settings, torch" \
      "or devices:" >&2
    diff <(cat "$record" 2>/dev/null) <(echo "$run_key") >&2 || true
    echo "lease.sh: move $results and $marks away to start a new run" >&2
    exit 1
  fi
done
echo "$run_key" | tee "$results/run.txt" > "$marks/run.txt"
# A container's LD_LIBRARY_PATH can name the ROCm installation's libraries, which the loader would
# then take before the ones that torch and the bridge find beside torch's (their runpath), so that
# two HIP runtimes of two releases would meet in one process. Nothing here needs it.
echo "LD_LIBRARY_PATH was ${LD_LIBRARY_PATH:-unset}" > "$results/environment.txt"
unset LD_LIBRARY_PATH
# The libdrm_amdgpu of a ROCm torch wheel looks for its GPU name table, amdgpu.ids, under this
# variable, then under /opt/amdgpu, then two directories above the executable. A python process
# finds the wheel's copy that last way, an executable under the build's bin/ finds none and prints
# "(null): No such file or directory" once per GPU. Name the wheel's copy for every process.
if [[ "$gpu" == rocm ]]; then
  export AMDGPU_ASIC_ID_TABLE_PATHS="$torch_home/share/libdrm"
fi

# Run stage `$1`, the function `stage_$1`, unless its marker says it ended, and print its time.
stage() {
  local name="$1"
  if [[ -f "$marks/$name" ]]; then
    echo "== $name: done in an earlier run ($(cat "$marks/$name"))"
    return
  fi
  echo "== $name: start $(date -u +%FT%TZ)"
  local start
  start=$(date +%s)
  # A stage that goes on after a failure says so here.
  stage_result=""
  "stage_$name"
  local seconds=$(( $(date +%s) - start ))
  echo "${seconds} s${stage_result:+, $stage_result}" > "$marks/$name"
  printf '%s\t%s\t%s\n' "$name" "${stage_result:-done}" "$seconds" >> "$results/stages.tsv"
  echo "== $name: ${seconds} s (total $(( $(date +%s) - begin )) s)"
}

# Run a command up to three times, for downloads.
retry() {
  local attempt
  for attempt in 1 2 3; do
    if "$@"; then return 0; fi
    echo "lease.sh: attempt $attempt of $* failed" >&2
    sleep $(( attempt * 20 ))
  done
  return 1
}

stage_prerequisites() {
  local missing=()
  for tool in python3 git curl tar gzip c++ readelf; do
    command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
  done
  if [[ "$gpu" == rocm && ! -d "$ROCM_PATH" ]]; then missing+=("ROCM_PATH=$ROCM_PATH"); fi
  if [[ ${#missing[@]} -gt 0 ]]; then
    echo "lease.sh: missing ${missing[*]}" >&2
    exit 1
  fi
  # The tree with FloatLib's build, elan, torch, Mathlib's build and TorchLean's take about 40 GB.
  local free
  free=$(df -Pk "$work" | awk 'NR == 2 {print int($4 / 1048576)}')
  echo "$free GB free in $work, $(nproc) processors"
  if [[ $free -lt 60 ]]; then
    echo "lease.sh: $work needs 60 GB free" >&2
    exit 1
  fi
}

stage_unpack() {
  rm -rf "$tree"
  tar -xzf "$tarball" -C "$work"
  cat "$tree/PACKED.txt"
  # Check that each unpacked package has its repository at the revision the manifest pins, wholly
  # under its own `.git`, as `pack.sh` checked before packing: otherwise Lake would fetch it, and a
  # repository read from elsewhere on the node is not the one packed.
  python3 - "$tree" <<< "$checker_source"
}

stage_toolchain() {
  if ! command -v elan >/dev/null 2>&1; then
    retry curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
      -o "$work/elan-init.sh"
    sh "$work/elan-init.sh" -y --no-modify-path --default-toolchain none
  fi
  retry elan toolchain install "$(cat "$tree/lean-toolchain")"
  (cd "$tree" && lean --version && lake --version)
}

# Whether the `cmake` on PATH runs and is at least 3.25.
cmake_recent() {
  python3 - <<'PY'
import re, subprocess, sys
try:
    text = subprocess.run(["cmake", "--version"], capture_output=True, text=True).stdout
except OSError:
    sys.exit(1)
found = re.search(r"(\d+)\.(\d+)", text)
sys.exit(0 if found and (int(found[1]), int(found[2])) >= (3, 25) else 1)
PY
}

# Each install passes --upgrade, which replaces what an interrupted install left; pip would keep it.
stage_python() {
  if [[ -z "${TL_TORCH_HOME:-}" ]]; then
    retry python3 -m pip install --no-input --upgrade --target "$work/python" \
      --index-url "$torch_index" "$torch_spec"
  fi
  # device_check.py computes its references with numpy, which torch does not require.
  if ! python3 -c "import numpy" 2>/dev/null; then
    retry python3 -m pip install --no-input --upgrade --target "$work/python" numpy
  fi
  # A ROCm torch's CMake configuration reads hipBLASLt's, which needs CMake 3.25.
  if [[ "$gpu" == rocm ]] && ! cmake_recent; then
    retry python3 -m pip install --no-input --upgrade --target "$work/cmake" "cmake>=3.25,<4"
    if ! cmake_recent; then
      echo "lease.sh: \`cmake\` is older than 3.25 or fails after installing $work/cmake" >&2
      exit 1
    fi
  fi
  cmake --version | head -1
  ls "$torch_home/share/cmake/Torch/TorchConfig.cmake"
}

# The runtime compiler and kernel launches of the device, on their own. A failure is recorded and
# the run goes on: the checks show what else works, and their logs say more.
stage_device() {
  if python3 "$tree/scripts/amd/device_check.py" "$tree" "$gpu" > "$results/device.log" 2>&1
  then
    stage_result=passed
  else
    stage_result=failed
    echo "lease.sh: THE DEVICE CHECK FAILED; the checks will likely fail too"
  fi
  cat "$results/device.log"
}

stage_cache() {
  (cd "$tree" && retry "${lake[@]}" exe cache get) > "$results/cache.log" 2>&1 ||
    { tail -40 "$results/cache.log"; exit 1; }
  tail -3 "$results/cache.log"
}

stage_bridge() {
  (cd "$tree" && "${lake[@]}" build torchlean_libtorch) > "$results/bridge.log" 2>&1 ||
    { tail -60 "$results/bridge.log"; exit 1; }
  local library
  library="$("${lake[@]}" --torchlean-build-dir)/libtorch/libtorchlean_libtorch.so"
  readelf -d "$library" | grep -E "NEEDED|RUNPATH|RPATH" | tee -a "$results/bridge.log"
  # Where the loader finds each library the bridge needs, directly or not.
  ldd "$library" > "$results/bridge-ldd.txt"
  if grep "not found" "$results/bridge-ldd.txt"; then exit 1; fi
  local backend=()
  if [[ "$gpu" == rocm ]]; then backend=(--rocm); fi
  python3 "$tree/scripts/checks/libtorch_abi.py" --torch "$torch_home" --library "$library" \
    "${backend[@]}" 2>&1 | tee -a "$results/bridge.log"
}

stage_build() {
  (cd "$tree" && "${lake[@]}" build gpu_checks torchlean) > "$results/build.log" 2>&1 ||
    { tail -60 "$results/build.log"; exit 1; }
  grep -c "Built\|Replayed" "$results/build.log" || true
  tail -2 "$results/build.log"
}

# Print the words of `$2`, each a line of the list `$3`, or fail naming the others: a word such as
# `list` or `--help` makes the executable print and exit 0 with no check or example run. A word
# given twice is refused too, since the summary would count its one run twice.
known() {
  local word unknown=() repeated
  for word in $2; do
    if grep -qxF -- "$word" <<< "$3"; then echo "$word"; else unknown+=("$word"); fi
  done
  if [[ ${#unknown[@]} -gt 0 ]]; then
    echo "lease.sh: no $1 ${unknown[*]}; the executable lists:" $3 >&2
    exit 1
  fi
  repeated="$(printf '%s\n' $2 | sort | uniq -d)"
  if [[ -n "$repeated" ]]; then
    echo "lease.sh: the ${1}s" $repeated "are asked for more than once" >&2
    exit 1
  fi
}

stage_checks() {
  # The loop variable is `check`: stage() reads its own `name` after this returns.
  local check
  touch "$results/checks.tsv"
  mkdir -p "$results/kernels"
  for check in $check_names; do
    if cut -f1 "$results/checks.tsv" | grep -qxF "$check"; then
      echo "  $check: $(grep -P "^\Q$check\E\t" "$results/checks.tsv" | cut -f2-) (earlier run)"
      continue
    fi
    local start status=0
    start=$(date +%s)
    (cd "$tree" && TORCHLEAN_REQUIRE_CUDA=1 TORCHLEAN_KERNEL_SOURCES="$results/kernels" \
      timeout "$check_timeout" "$checks" "$check") \
      > "$results/checks/$check.log" 2>&1 || status=$?
    local seconds=$(( $(date +%s) - start ))
    local verdict=passed
    if [[ $status -eq 124 ]]; then verdict="timed out"; elif [[ $status -ne 0 ]]; then
      verdict="failed ($status)"; fi
    printf '%s\t%s\t%s\n' "$check" "$verdict" "$seconds" >> "$results/checks.tsv"
    echo "  $check: $verdict, ${seconds} s"
  done
}

stage_models() {
  local model
  touch "$results/models.tsv"
  for model in $model_names; do
    if cut -f1 "$results/models.tsv" | grep -qxF "$model"; then
      echo "  $model: $(grep -P "^\Q$model\E\t" "$results/models.tsv" | cut -f2-) (earlier run)"
      continue
    fi
    local start status=0
    start=$(date +%s)
    (cd "$tree" && TORCHLEAN_KERNEL_SOURCES="$results/kernels" \
      timeout "$check_timeout" "$runner" "$model" --device cuda) \
      > "$results/models/$model.log" 2>&1 || status=$?
    local seconds=$(( $(date +%s) - start ))
    local verdict=passed
    if [[ $status -eq 124 ]]; then verdict="timed out"; elif [[ $status -ne 0 ]]; then
      verdict="failed ($status)"; fi
    printf '%s\t%s\t%s\n' "$model" "$verdict" "$seconds" >> "$results/models.tsv"
    echo "  $model: $verdict, ${seconds} s"
  done
}

# The rows of the result table `$1` for the names `$2`, in that order, "not run" for a name with
# none: the summary reports the checks and models this run asked for, not other rows of the table.
selected() {
  local name
  for name in $2; do
    grep -P "^\Q$name\E\t" "$1" | tail -1 || printf '%s\tnot run\t\n' "$name"
  done
}

stage_summary() {
  {
    echo "date $(date -u +%FT%TZ)"
    echo "node $(uname -a)"
    echo "processors $(nproc), memory $(free -g | awk '/^Mem/ {print $2}') GB"
    cat "$results/environment.txt"
    if [[ "$gpu" == rocm ]]; then
      cat "$ROCM_PATH/.info/version" 2>/dev/null || true
      { "$ROCM_PATH/bin/rocminfo" | grep -E "Marketing Name|Name: +gfx" | sort | uniq -c; } \
        2>/dev/null || true
      "$ROCM_PATH/bin/rocm-smi" --showproductname --showdriverversion 2>/dev/null || true
    else
      nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv 2>/dev/null || true
    fi
    python3 - "$torch_home" <<'PY' 2>&1 || true
import sys
sys.path.insert(0, __import__("os").path.dirname(sys.argv[1]))
import torch
print("torch", torch.__version__, "hip", torch.version.hip, "cuda", torch.version.cuda)
print("devices", torch.cuda.device_count(),
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
PY
    (cd "$tree" && lean --version)
    c++ --version | head -1
    cmake --version | head -1
  } > "$results/versions.txt" 2>&1
  local check_rows model_rows passed total
  check_rows="$(selected "$results/checks.tsv" "$check_names")"
  model_rows="$(selected "$results/models.tsv" "$model_names")"
  total=$(grep -c . <<< "$check_rows" || true)
  passed=$(awk -F'\t' '$2 == "passed"' <<< "$check_rows" | wc -l)
  {
    echo "# TorchLean GPU checks ($gpu): $passed of $total passed"
    echo
    echo "Tree: $(head -1 "$tree/PACKED.txt"). Stages:"
    echo
    for mark in prerequisites unpack toolchain python device cache bridge build checks; do
      echo "- $mark: $(cat "$marks/$mark" 2>/dev/null || echo "not run")"
    done
    echo
    echo '```'
    cat "$results/versions.txt"
    echo '```'
    echo
    echo 'The device check (`device_check.py`):'
    echo
    echo '```'
    cat "$results/device.log" 2>/dev/null || echo "not run"
    echo '```'
    echo
    echo "| check | result | seconds |"
    echo "|---|---|---|"
    awk -F'\t' 'NF {print "| " $1 " | " $2 " | " $3 " |"}' <<< "$check_rows"
    echo
    echo "| example | result | seconds |"
    echo "|---|---|---|"
    awk -F'\t' 'NF {print "| " $1 " | " $2 " | " $3 " |"}' <<< "$model_rows"
    echo
    echo "Logs with \"(null): No such file or directory\" lines:" \
      "$(grep -lxF "(null): No such file or directory" "$results"/checks/*.log \
        "$results"/models/*.log 2>/dev/null | wc -l)"
    awk -F'\t' 'NF && $2 != "passed" {print $1}' <<< "$check_rows" | while read -r check; do
      echo
      echo "## $check"
      echo
      echo '```'
      tail -25 "$results/checks/$check.log" 2>/dev/null || echo "no log"
      echo '```'
    done
    awk -F'\t' 'NF && $2 != "passed" {print $1}' <<< "$model_rows" | while read -r model; do
      echo
      echo "## $model"
      echo
      echo '```'
      tail -25 "$results/models/$model.log" 2>/dev/null || echo "no log"
      echo '```'
    done
  } > "$results/SUMMARY.md"
  cat "$results/SUMMARY.md"
  tar -czf "$work/results.tar.gz" -C "$work" results
  echo "lease.sh: results in $work/results.tar.gz"
}

# The container runs as root while the unpacked tree belongs to the node's user; without this, git
# refuses the packages ("dubious ownership") and Lake's cache fetch fails.
git config --global --add safe.directory '*'
# Mathlib's cache decompresses with one thread per processor; on a 236-processor node the default
# open-file limit runs out ("No file descriptors available").
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
# CMake from pip lives in its own target directory, on PATH for every stage. Its bin/ holds Python
# entry points that import the package, which is not on Python's path; the wheel's own programs in
# cmake/data/bin need no Python.
export PATH="$work/cmake/cmake/data/bin:$PATH"
stage prerequisites
stage unpack
stage toolchain
stage python
stage device
stage cache
stage bridge
stage build
# The executables that `build` linked, run without `lake exe`, which would check every job of the
# build again for each check. The checks and models asked for are checked against their lists here,
# before any of them runs.
bin="$(cd "$tree" && "${lake[@]}" --torchlean-build-dir)/bin"
checks="$bin/gpu_checks"
runner="$bin/torchlean"
all_checks="$(cd "$tree" && "$checks" list)"
check_names="$(known check "${TL_CHECKS:-$all_checks}" "$all_checks")"
model_names="$(known model "${TL_MODELS:-gat quickstart_custom_ops}" "$(cd "$tree" && "$runner" --list)")"
# The checks and the examples asked for can differ from run to run: their stages run every time,
# and each skips the names with a result.
rm -f "$marks/checks" "$marks/models"
stage checks
stage models
# The summary is rewritten on every run.
rm -f "$marks/summary"
stage summary
