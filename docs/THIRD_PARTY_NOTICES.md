# Third-Party Notices

TorchLean is MIT-licensed (see [LICENSE](../LICENSE)). This file records external datasets,
tokenizer assets, bundled generated artifacts, and the main external projects TorchLean builds
on. Paths and commands below are relative to the repository root.

The repository builds from source without downloading real datasets. When an example needs public
data, the helper scripts below place it under the ignored `data/` directory.

## Lean Ecosystem and Build Dependencies

The main Lean dependencies are pinned in `lake-manifest.json`, in the guide's
`home_page/blueprint/lake-manifest.json` and in the Python binding's
`bindings/python/lake-manifest.json`. The packages share `.lake/packages/`, where Lake fetches
their source and license files.

| Component | Role in TorchLean | Notice |
| --- | --- | --- |
| Lean 4, Lake, and Std | Compiler, package manager, and standard library, selected by `lean-toolchain`. | Source project: `leanprover/lean4`. |
| mimalloc 3.4.5 | Private allocator object for TorchLean's Linux native executables and shared libraries, with one patch to the wakeup of its arena purge (`ARENA_PATCHES`). TorchLean does not modify the allocator of the installed Lean toolchain. | Source project: `microsoft/mimalloc`, MIT licensed. `scripts/lean_allocator.py` pins and checks the source archive, which includes `LICENSE`, and the toolchain's `lean/mimalloc.h`. |
| Mathlib | Formal mathematics used by specifications, proofs, probability, real analysis, tensors, and optimization files. | Source project: `leanprover-community/mathlib4`, pinned to the Lean 4.36 line here. Mathlib is Apache-2.0 licensed. |
| FloatLib | Configurable executable scalars, reference semantics, generic rounding theory, and arithmetic refinement proofs. | Source project: `lean-dojo/FloatLib`, required at its `main` branch in `lakefile.lean` and locked in `lake-manifest.json` to the commit of FloatLib 4.3.0. MIT licensed; its license and third-party notices are included with the dependency. |
| Batteries, Aesop, Qq, ProofWidgets, LeanSearchClient, importGraph, plausible, Cli, leansqlite, MD4Lean, BibtexQuery, UnicodeBasic, lean_vir, nerodia | Lean ecosystem packages pulled directly or transitively for proofs, tactics, widgets, documentation, dependency analysis, command-line tooling, and the optional Python binding (nerodia). | Their license files are fetched with the Lake package cache. |
| doc-gen4 | Generates the API documentation built by `scripts/docs/build_site.sh`. | Source project: `leanprover/doc-gen4`, Apache-2.0 licensed. |
| Verso, VersoBlueprint, verso-slides, SubVerso, Illuminate | Build the TorchLean guide, including its Formalization Map. | Upstream Lean documentation tooling. `scripts/docs/build_site.sh` applies a Lean 4.36 compatibility [patch](../home_page/blueprint/verso-blueprint-4.36.patch), Apache-2.0 licensed, to the pinned VersoBlueprint commit. |
| CUDA toolkit and NVIDIA runtime libraries | Dependencies of the selected CUDA-enabled LibTorch SDK when building with `scripts/lake.sh -Kcuda=true build`. | Users provide a compatible SDK and toolkit installation. |
| ROCm, the HIP runtime and hipRTC | The GPU runtime and the compiler of generated kernels when building with `scripts/lake.sh -Krocm=true build`. The bridge links the HIP runtime and hipRTC that the ROCm torch wheel bundles, and torch's CMake package reads the HIP packages and headers of the ROCm installation. | Users provide the ROCm installation and the ROCm build of torch, which carry their own license notices. |
| LibTorch and ATen | GPU tensor evaluation, CUDA or ROCm, and local gradient operations, called by TorchLean's differentiation tape through the LibTorch Stable ABI of torch 2.13 or later. | External C++ SDK; its bundled dependencies and license notices accompany the selected distribution. |
| PyTorch, JAX, ONNX and StableHLO tooling | Checkpoint exchange, graph capture, and IR import/export. The StableHLO import parses modules from JAX, TensorFlow, torch_xla or another producer with JAX's MLIR bindings. | External systems. TorchLean checks imported JSON/IR artifacts and documents their trust boundaries separately. |
| Jekyll and Ruby gems | Website build tooling for `home_page/`. | `home_page/Gemfile.lock` pins them. |

`csrc/runtime/allocator.cpp` adapts the allocation entry points and thread-local layout from
Lean 4.35's `src/runtime/mimalloc.cpp` and `src/runtime/alloc_tls.h` (Julia M. Himmel,
Lean FRO, LLC). This file keeps their Apache-2.0 license and attribution. The rest of the
allocator is the pinned MIT-licensed mimalloc source.

## Local Data Policy

The root `data/` directory is a local workspace for downloaded datasets, Hugging Face caches,
tokenizer files, training logs, plots, and other generated artifacts. Preparation commands are
listed with their sources below. Install `numpy scipy pyarrow` for the dataset helpers: SciPy reads
the `.mat` files and PyArrow the WikiText parquet files.
`scripts/datasets/download_example_data.py --all` prepares five of its six datasets (CIFAR-10,
household power, Auto MPG, Tiny Shakespeare and TinyStories). WikiText is prepared separately with
`--wikitext`.

The CIFAR-10 default is 200 train images and 100 test images. Add
`--cifar10-limit-train -1 --cifar10-limit-test -1` for the full 50,000/10,000 split.
WikiText also supports `--config wikitext-103-raw-v1` and a corpus byte cap with `--max-bytes`.

GPT-2 tokenizer files are downloaded separately:

```bash
mkdir -p data/real/gpt2
curl -L https://huggingface.co/openai-community/gpt2/resolve/main/vocab.json \
  -o data/real/gpt2/vocab.json
curl -L https://huggingface.co/openai-community/gpt2/resolve/main/merges.txt \
  -o data/real/gpt2/merges.txt
```

## Downloaded Dataset and Asset Sources

These are the public data sources used by the runnable examples when a user chooses to populate
`data/`.

| Asset | Source | Local path | Preparation command | License / provenance note |
| --- | --- | --- | --- | --- |
| CIFAR-10 | `https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz` | `data/real/cifar10/*.npy`, archive cache under `data/real/raw/` | `python3 scripts/datasets/download_example_data.py --cifar10` | CIFAR-10 is the Krizhevsky/Nair/Hinton image dataset. The downloader checks MD5 `c58f30108f718f92721af3b95e74349a`. |
| MNIST | `https://ossci-datasets.s3.amazonaws.com/mnist/` | `data/real/mnist/*-ubyte.gz` | `uv run TorchLeanExamples/Interop/JAX/mnist.py OUTPUT` | LeCun/Cortes/Burges handwritten digits, derived from NIST data. Uses the HTTPS mirror and four published archive checksums recorded in [torchvision's MNIST loader](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py). No dataset is bundled, and the example downloads it only when run. |
| Household electric power consumption | `https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip` | `data/real/household_power/household_power_{X,Y}.npy`, archive cache under `data/real/raw/` | `python3 scripts/datasets/download_example_data.py --household-power` | Hebrail and Berard, UCI Machine Learning Repository, `https://doi.org/10.24432/C58K54`, CC BY 4.0. The script averages the valid minute readings of each hour, scales them to `[0, 1]` and exports 24-hour forecasting windows. |
| Auto MPG | `https://archive.ics.uci.edu/static/public/9/auto+mpg.zip` | `data/real/auto_mpg/auto_mpg.csv`, archive cache under `data/real/raw/` | `python3 scripts/datasets/download_example_data.py --auto-mpg` | Quinlan, UCI Machine Learning Repository, `https://doi.org/10.24432/C5859H`, CC BY 4.0. The script writes the seven numeric predictors and the target, scaled to `[0, 1]`. |
| Tiny Shakespeare | `https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt` | `data/real/text/tiny_shakespeare.txt` | `python3 scripts/datasets/download_example_data.py --tiny-shakespeare` | Public text corpus popularized by the `char-rnn` examples. |
| TinyStories validation split | `https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt` | `data/real/text/tinystories_valid.txt` | `python3 scripts/datasets/download_example_data.py --tinystories-valid` | TinyStories is the Eldan/Li synthetic stories corpus on Hugging Face. |
| WikiText | Hugging Face dataset `Salesforce/wikitext` via the Dataset Viewer API | `data/real/text/wikitext2_train.txt`, optional cache under `data/real/hf_cache/wikitext/` | `python3 scripts/datasets/download_example_data.py --wikitext --config wikitext-2-raw-v1 --split train --output data/real/text/wikitext2_train.txt` | The script records the upstream license note: WikiText is CC BY-SA 3.0 / GFDL (see the Hugging Face dataset card). |
| GPT-2 tokenizer files | Hugging Face repository `openai-community/gpt2` | `data/real/gpt2/vocab.json`, `data/real/gpt2/merges.txt` | Use the `curl` commands in the Local Data Policy section. | Read by `TorchLean.NN.Text.GPT2BPE` and `torchlean text_gpt2` for standard GPT-2 byte-pair encoding. |
| 1D Burgers FNO dataset | `https://huggingface.co/datasets/kks32/sciml-dataset/resolve/main/fno/burgers_data_R10.mat` | `data/real/fno/burgers_*.npy`, `data/real/fno/burgers_meta.json` | `python3 TorchLeanExamples/Data/prepare_fno1d_burgers.py --download --out-dir data/real/fno` | Public SciML/FNO Burgers operator-learning data. The script converts the `.mat` file to native NPY arrays used by `torchlean fno1d_burgers`. |
| Viscous Burgers PINN reference data | `https://github.com/AdrianDario10/Burgers_Equation1D` (`burgers_shock.mat`) | User-selected path, for example `/tmp/burgers_dataset.json` after conversion | `git clone --depth 1 https://github.com/AdrianDario10/Burgers_Equation1D.git /tmp/Burgers_Equation1D` then `python3 TorchLeanExamples/Verification/PINN/import_burgers_shock_mat.py --mat /tmp/Burgers_Equation1D/burgers_shock.mat --out /tmp/burgers_dataset.json` | Classic Raissi et al. viscous Burgers PINN reference dataset as published by the external repository. |

## Example Artifacts

`TorchLeanExamples/Data/generate_small_data.py` generates the small synthetic regression and image
inputs locally under the repository MIT license. These CSV and NPY outputs are not checked in. The
artifacts below are included for offline examples and checks:

| Artifact | Path | Origin / notice |
| --- | --- | --- |
| IBP fixture | `TorchLeanExamples/Verification/IBPCert/mlp_cert.json` | From `export_cert.py`. |
| PyTorch weights | `TorchLeanExamples/Interop/PyTorch/{CNN,MLP,Transformer}/*.json` | Written by `train_cnn.py`, `train_mlp.py` and `export_transformer.py` beside them. |
| Recorded IR captures | `TorchLeanTest/IR/*.json` | PyTorch and JAX programs with their inputs and the framework's outputs, captured by `torchlean`'s PyTorch and JAX imports. The docstrings of `PrimitiveImport.lean`, `TupleImport.lean` and `MoEImport.lean` describe each one. |
| Recorded StableHLO modules | `scripts/checks/stablehlo/` | Small test functions written as StableHLO by JAX 0.12.1, TensorFlow 2.22.0 and PyTorch 2.8.0 with torch_xla 2.8.0. `records.json` gives the source, the arguments and the producer's outputs of each. |
| Revealed summation orders | `TorchLeanExamples/Reveal/orders.tsv` | Records of `torchlean reveal_order` on the example kernels of `Order.lean` and `kernel.py`, on an NVIDIA A100 and an Intel Xeon CPU, at the counts 1 to 64 and 1024. |
| Alpha-beta-CROWN-style leaf artifacts | `TorchLeanExamples/Verification/AbCROWN/*.json` | Compact raw/converted terminal-leaf artifacts for the TorchLean consistency checker. The external verifier and its search are producers outside the checks. |
| ODE/PINN/spline/camera certificate fixtures | `TorchLeanExamples/Verification/{Geometry3D,ODE,PINN,Splines}/` | Small curated artifacts produced by local scripts or hand-written fixtures so verification commands run offline. Larger trained checkpoints stay outside git. |

The outputs of large models, datasets, solver runs and training stay under `data/`, `_external/`,
`/tmp` or another ignored directory, and the repository keeps the command that regenerates them.

If a source or license note here is wrong, please open an issue or a pull request.
