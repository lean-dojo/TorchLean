# The GPU checks on an AMD node

Run `pack.sh` on a machine where you've built TorchLean. It packs the source, Lake dependencies
with their Git repositories and the compiled FloatLib modules the checks need.

On a fresh MI355X node (gfx950), `lease.sh` uses that archive to run the GPU checks in the stock
PyTorch ROCm container. It runs unattended and doesn't need a separate clone.

```bash
# On the build machine, from a checkout whose packages are fetched and FloatLib built:
scripts/amd/pack.sh /tmp/torchlean-gpu.tar.gz
# Copy the tarball to the node; then on the node's host, outside any container:
tar -xzf torchlean-gpu.tar.gz torchlean/scripts/amd
bash torchlean/scripts/amd/node.sh torchlean-gpu.tar.gz "$HOME/tl-amd"
docker logs -f torchlean-gpu
```

`node.sh` copies `lease.sh` and the `packages.py` it reads, the two beside `node.sh` (beside the
file itself when it is run through a link), into the work directory and starts `lease.sh` detached
in the image of the platform's PyTorch starter,
`rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0`, with its device flags and the
work directory mounted at `/work`. `lease.sh` installs its own torch 2.13 into the work directory
(the `python` stage below). By hand, that is:

```bash
cp torchlean/scripts/amd/lease.sh torchlean/scripts/amd/packages.py torchlean-gpu.tar.gz \
  "$HOME/tl-amd/"
docker run -d --name torchlean-gpu --device=/dev/kfd --device=/dev/dri --group-add video \
  --security-opt seccomp=unconfined --ipc=host -v "$HOME/tl-amd:/work" -w /work \
  rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0 \
  bash /work/lease.sh /work/torchlean-gpu.tar.gz /work
```

`lease.sh` refuses to start without `packages.py` beside it, or beside the file a link to it names,
and reads it when it starts, before any stage: the `unpack` stage replaces `<work>/torchlean`, which
may hold the `lease.sh` that runs.

The work directory needs 60 GB. The stages, each timed and checkpointed in `<work>/stages`, so
that a rerun on the same work directory starts where the last run stopped:

| stage | what it does |
|---|---|
| `prerequisites` | checks for python3, git, curl, tar, gzip, a C++ compiler, readelf, `ROCM_PATH` and the free space |
| `unpack` | unpacks the tarball into `<work>/torchlean` and checks, with the `packages.py` beside `lease.sh` as `pack.sh` does before packing, that each package's repository is there at the revision `lake-manifest.json` pins, wholly under the package's `.git`; the check drops git's variables that lend objects or another repository, such as `GIT_ALTERNATE_OBJECT_DIRECTORIES` |
| `toolchain` | installs elan into `<work>/elan`, then the toolchain of `lean-toolchain` |
| `python` | installs `torch==2.13.0+rocm7.2` into `<work>/python`, and CMake 3.25 or later if the node's is older (hipBLASLt's CMake configuration uses `block()`) |
| `device` | `device_check.py`: compiles a few kernels with hipRTC and the bridge's options, launches them and compares them bit for bit with the CPU (no contraction, subnormals, division, square root, binary16 and bfloat16 through the bundled header); a failure is recorded and the run goes on |
| `cache` | `lake exe cache get`: Mathlib's build |
| `bridge` | builds the LibTorch bridge with `-Krocm=true` and checks its imports (`scripts/checks/libtorch_abi.py`) and where the loader finds them (`bridge-ldd.txt`) |
| `build` | builds `gpu_checks` (`TorchLeanTest/GPU/Main.lean`) and the modules it imports, not `TorchLean.Verify.Coverage`, and the examples' `torchlean` |
| `checks` | runs each check of `gpu_checks list` in its own process, with its own log and time limit, dumping every kernel source to `results/kernels` |
| `models` | runs each example of `TL_MODELS` (by default `gat`, which trains with its leaky ReLU on the generated kernel, and `quickstart_custom_ops`, whose `gate` runs on its generated kernel) with `--device cuda`, one log each in `results/models`; an example passes when it exits 0 |
| `summary` | writes `versions.txt` and `SUMMARY.md`, with the checks, the models and how many logs still start with libdrm's `(null): No such file or directory`, and packs `<work>/results.tar.gz` |

The checks compare the device's kernels with the CPU semantics (`CUDA.Suite`'s parts, the
derivative kernels, the mixtures of experts, the scheduler, the tree kernels), run the formats of
the steps and elementwise kernels in binary16 and bfloat16, and check a GPT-2-small block in
float32 against the proved bound on its rounding (`block-rounding`). `TORCHLEAN_REQUIRE_CUDA=1` and
the `cuda` device keep their names on ROCm: a ROCm torch runs HIP under torch's CUDA device type.

## Preemption and results

`results/` holds everything to bring back, and is complete up to the check running: `checks.tsv`
gains a line as each check ends. On the platform's 10-minute notice, copy it off the node:

```bash
tar -czf results-partial.tar.gz -C "$HOME/tl-amd" results   # then scp it back
```

A run resumes only with the same tarball and settings (`TL_GPU`, `PYTORCH_ROCM_ARCH`,
`TL_CHECK_TIMEOUT`), the same torch (the pin of `TL_TORCH_SPEC`, or the release and commit in the
`version.py` of `TL_TORCH_HOME`) and the same devices: each GPU's name and identity, the driver and
the variables that choose the GPUs the runtime sees (`CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`,
`ROCR_VISIBLE_DEVICES`, `GPU_DEVICE_ORDINAL`), which `results/run.txt` and `stages/run.txt` record;
with others `lease.sh` refuses to start until `results` and `stages` are moved away. So the copy
resumes only on the same GPUs, as on the node once it is back: unpacked into a new work directory
before `node.sh`, the stages up to the build run again and the checks skip those that
`results/checks.tsv` lists. A node with other GPUs, even of the same model, starts with new
`results` and `stages` directories, and the copy stays apart as the results of the earlier run. The
`checks` and `models` stages run on every run, so that names added to `TL_CHECKS` or `TL_MODELS` run
too. `SUMMARY.md` lists only the checks and examples the run asks for.

## Time

One rehearsal on NVIDIA A100s, with `TL_GPU=cuda TL_TORCH_HOME=<a CUDA torch>` (`-Kcuda=true`),
from the tarball in a new work directory. It ran on 8 cores of a shared machine, beside another
TorchLean build:

| stage | seconds |
|---|---|
| prerequisites | 0 |
| unpack | 90 |
| toolchain | 34 |
| python | 1 (torch given; the ROCm wheel is 6.2 GB, about 7 minutes to fetch and install here) |
| device | 16 |
| cache | 247 |
| bridge | 151 |
| build | 5986 |
| checks | 2869: tree 1457, block-rounding 603, Matmul 266, Elementwise 224, the others 4-34 |
| summary | 7 |

That is 9401 s in all, 2 h 37 min. The build is most of it: it compiles the C of the Mathlib
modules that the executable links (Mathlib's cache has no object files), then TorchLean's modules.

## Documentation

The header of `lease.sh` lists its settings (`TL_GPU`, `TL_CHECKS`, `TL_MODELS` and the others), and
`device_check.py` its kernels. [`scripts/README.md`](../README.md#libtorch-cuda-build) describes the
`-Krocm=true` build, and [`csrc/libtorch/README.md`](../../csrc/libtorch/README.md) the bridge.
