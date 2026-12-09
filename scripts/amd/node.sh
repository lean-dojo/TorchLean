#!/usr/bin/env bash
# On a GPU node's host, outside any container: run `lease.sh` in the stock PyTorch ROCm container,
# detached, so that it outlives the SSH session, with its work directory on the host. Rerunning
# this after the container stopped starts a new container on the same work directory, where
# `lease.sh` resumes at the first stage it had not finished.
#
# Usage: bash node.sh <torchlean-gpu.tar.gz> [work directory, by default $HOME/tl-amd]
#
# Then `docker logs -f torchlean-gpu` follows the run; the results are in <work>/results and, when
# it ends, <work>/results.tar.gz. TL_IMAGE overrides the image, and TL_CHECKS, TL_CHECK_TIMEOUT,
# TL_MODELS, TL_TORCH_SPEC, TL_TORCH_INDEX and PYTORCH_ROCM_ARCH pass through to lease.sh. Its
# other settings name paths in the container, or the platform (TL_GPU), which the image fixes.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: bash node.sh <torchlean-gpu.tar.gz> [work directory]" >&2
  exit 2
fi
tarball="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
work="${2:-$HOME/tl-amd}"
mkdir -p "$work"
work="$(cd "$work" && pwd)"
# The directory of this file, through any link to it: the `lease.sh` and `packages.py` copied below
# are the ones beside the file itself.
here="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
image="${TL_IMAGE:-rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0}"
cp "$here/lease.sh" "$here/packages.py" "$work/"
cp "$tarball" "$work/torchlean-gpu.tar.gz.partial"
mv "$work/torchlean-gpu.tar.gz.partial" "$work/torchlean-gpu.tar.gz"

settings=()
for name in TL_CHECKS TL_CHECK_TIMEOUT TL_MODELS TL_TORCH_SPEC TL_TORCH_INDEX PYTORCH_ROCM_ARCH; do
  if [[ -n "${!name:-}" ]]; then settings+=(-e "$name=${!name}"); fi
done
docker rm torchlean-gpu >/dev/null 2>&1 || true
# The device flags of the platform's own PyTorch starter.
docker run -d --name torchlean-gpu \
  --device=/dev/kfd --device=/dev/dri --group-add video --security-opt seccomp=unconfined \
  --ulimit nofile=1048576:1048576 --ipc=host -e PYTHONUNBUFFERED=1 "${settings[@]}" -v "$work:/work" -w /work "$image" \
  bash /work/lease.sh /work/torchlean-gpu.tar.gz /work
echo "node.sh: started; follow it with: docker logs -f torchlean-gpu"
