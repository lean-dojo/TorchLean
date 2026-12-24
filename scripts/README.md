# Scripts

Run these scripts from the repository root. We use them to build TorchLean, prepare datasets,
produce certificates and publish the website. Pass `--help` to a command to see its options.

| Path | Purpose |
| --- | --- |
| `lake.sh` | Run Lake with separate build caches for each toolchain and CPU/LibTorch profile. |
| `libtorch_build.py` | Build and cache the complete LibTorch C++ backend through SDK CMake. |
| `checks/repo_lint.py` | Check source hygiene, public interfaces, and documentation references. |
| `checks/dependency_audit.py` | Inspect imports and check library dependency boundaries. |
| `checks/libtorch_abi.py` | Check the ATen operator schemas and torch C functions the LibTorch bridge calls against `docs/TRUST_BOUNDARIES.md`, and regenerate `csrc/libtorch/schemas.h`. `lake.sh lint` runs the source checks, and `libtorch_build.py` checks the LibTorch SDK and the built library. |
| `checks/Library.lean` | Run the environment linters of Batteries and Mathlib (`#lint`) on `TorchLean/`, check that every theorem of the libraries depends on at most `propext`, `Classical.choice` and `Quot.sound` and that the operators have their `#roundoff_coverage` registrations, equation lemmas and routes. `lake.sh lint` runs it. |
| `checks/TorchLeanLint.lean` | The driver of `lake.sh lint`: it runs `checks/repo_lint.py`, `checks/dependency_audit.py`, `checks/libtorch_abi.py` and `checks/Library.lean` in that order and stops at the first that fails. |
| `checks/cuda.sh` | Run GPU `parity` (binary32 vs ATen/C ABI) or `sanitize` (Compute Sanitizer). |
| `checks/classical_reference.py` | Print the NumPy, scikit-learn and PyTorch values that the classical-model tests under `TorchLeanTest/Models` embed. |
| `checks/t5_reference.py` | Print the T5 reference values of `TorchLeanTest/Models/T5.lean` from `transformers`. |
| `checks/test_python_boundary.py` | Test the Python package: its report checker and op tables with stand-in transports, a few live captures when PyTorch or JAX and the built `verify` are available, and the import of the recorded StableHLO modules when JAX and `verify` are available. `lake test` runs it. |
| `checks/frontends.py` | Name the PyTorch and JAX releases that the live interop checks need and check the installed ones against them in PEP 440 order. `checks/test_python_boundary.py` and `TorchLeanTest/Interop/IRPyTorch.lean` read it. |
| `checks/stablehlo/` | Small StableHLO modules recorded from JAX 0.12.1, TensorFlow 2.22.0 and PyTorch 2.8.0 with torch_xla 2.8.0, with their arguments and the producer's outputs (`records.json`). `checks/test_python_boundary.py` imports each, runs it in Lean and compares its outputs bit for bit. |
| `lean_allocator.py`, `checks/allocator.py` | Build the private Linux allocator and check its memory-release behavior. |
| `docs/build_site.sh` | Build the API reference, Lean guide, import graph, and Jekyll website. |
| `amd/` | Run the GPU checks of a ROCm build on an AMD node. |
| `bench/` | Measure runtime and elaboration times, compare them between two checkouts, or measure the profiler's overhead on a training step against `torch.profiler` (`profiler_torch.py`, `profiler_compare.py`). |
| `datasets/` | Download example data and convert tensor files. |
| `rl/gymnasium_server.py` | Run a Gymnasium environment for a Lean process over standard input and output, or export a seeded rollout with `--out`. |
| `verification/` | Produce the artifacts that the Lean checkers read. |
| `generate_unicode_table.py` | Regenerate the lexer table with pinned CPython/Unicode versions. |

```bash
python3 scripts/datasets/download_example_data.py --help
python3 scripts/datasets/download_example_data.py --wikitext --config wikitext-2-raw-v1
python3 scripts/datasets/torchlean_data_convert.py --help
python3 scripts/rl/gymnasium_server.py --help
scripts/docs/build_site.sh
```

For library build targets and contribution checks, see
[Contributing](../docs/CONTRIBUTING.md#build-and-check).

## CPU checks

The default build provides the CPU runtime and needs no LibTorch SDK or CUDA toolkit. Its GPU
buffer symbols fail with a message to rebuild with `-K cuda=true`. The commands below check CPU
behavior only.

Install the pinned Python dependencies for CPU interoperability checks:

```bash
python3 -m pip install -e python -r scripts/checks/requirements-interop.txt torch==2.13.0 \
  torchvision==0.28.0 jax==0.12.1 'gymnasium>=1.0' transformers==4.57.6
python3 -c 'import numpy, onnx; print(numpy.__version__, onnx.__version__)'
scripts/lake.sh -Kcuda=false build TorchLean.Tensor TorchLean.CUDA TorchLean.NN TorchLean.Verify \
  TorchLeanExamples TorchLeanTest verify
TORCHLEAN_REQUIRE_INTEROP=1 scripts/lake.sh -Kcuda=false test
scripts/lake.sh -Kcuda=false lint
```

`-e python` installs the Python package with PyYAML, which its PyTorch pullback reads. That
requirements file pins NumPy (which both checks read), ONNX for the ONNX bridge check and
`safetensors` for the safetensors check. The PyTorch and JAX cases of
`checks/test_python_boundary.py` need the releases that the command pins or later ones
(`checks/frontends.py`), and its live captures the built `verify`. `lake test` also runs PyTorch on
the modules that `PyTorch.emit` writes (`TorchLeanTest/Interop/IRPyTorch.lean`), with the same
release rule, and otherwise reads recorded captures. Without `TORCHLEAN_REQUIRE_INTEROP=1` a test
whose package is missing or older than that skips itself, and so does a case without `verify`. With
it they fail, while the other cases run. The CartPole test needs `gymnasium`, the safetensors
test's Hugging Face models `torch` and `transformers`, and the MobileNetV3 capture of
`checks/test_python_boundary.py` `torchvision` (0.28.0 is its release for torch 2.13.0). CI runs
`build`, `test` and `lint` on this profile without those packages, so the tests that need them skip
themselves there.

On Linux, the build links a private allocator object and leaves the installed Lean runtime
unmodified. It downloads the pinned mimalloc source archive once and checks its SHA-256 digest.
For offline builds, set `TORCHLEAN_MIMALLOC_ARCHIVE` to a local copy of that archive. If you
change the allocator patch or update Lean, check the built object with:

```bash
torchlean_build_dir="$(scripts/lake.sh --torchlean-build-dir)"
scripts/lake.sh build torchlean_allocator
python3 scripts/checks/allocator.py --lean-prefix "$(lean --print-prefix)" \
  --object "$torchlean_build_dir/torchlean_allocator.o" --output _out/allocator
```

The harness compares the installed and private allocators, including delayed arena purging and
concurrent allocations. See [Trust boundaries](../docs/TRUST_BOUNDARIES.md#native-host-allocation)
for the scope of these checks.

## LibTorch CUDA build

`-Kcuda=true` builds the complete LibTorch backend and needs a Linux host with a CUDA-capable GPU
and a full LibTorch SDK of torch 2.13 or later, whose root contains `include/`, `lib/` and
`share/cmake/Torch/TorchConfig.cmake`. A CUDA-enabled Python PyTorch installation can provide this
root, but partial header snapshots cannot. The backend calls torch through the LibTorch Stable ABI,
so the built library also runs with the runtime of a later release, apart from the CUDA caching
allocator's statistics and controls, which fail unless the runtime is torch 2.13, 2.14 or 2.15. The
[backend's notes on torch versions](../csrc/libtorch/README.md#torch-versions) list the tested
releases. Attention and its local VJP are composed in Lean from LibTorch numerical primitives. There
is no fused attention selector.

The SDK root is `-Klibtorch_home=PATH` if given, then `TORCHLEAN_LIBTORCH_HOME`, then `libtorch/`
under the package root, and relative paths resolve against the package. The build requires Linux,
Python 3.12 or newer, CMake 3.22 or newer, Make, the pinned Lean headers and a C++20 compiler
compatible with the SDK, whose CMake package supplies the ABI flags, any stricter C++ standard
requirement, the libraries and the runtime library paths. The build includes a compiler/ABI/link
check and checks the operators and torch functions the built library uses against
`docs/TRUST_BOUNDARIES.md`. Numerical compatibility still requires the GPU regressions, so rerun
them after a change of the SDK or of the torch runtime.

```bash
export TORCHLEAN_LIBTORCH_HOME=/path/to/torch
scripts/lake.sh -Kcuda=true build TorchLean.Tensor TorchLean.CUDA TorchLean.NN TorchLean.Verify \
  TorchLeanExamples TorchLeanTest torchlean verify nn_tests_suite
TORCHLEAN_REQUIRE_CUDA=1 scripts/lake.sh -Kcuda=true test
scripts/lake.sh -Kcuda=true lint
```

`TORCHLEAN_REQUIRE_CUDA=1` makes the test suite and `tree_tests`, with any selector, fail on a build
without LibTorch, and the sanitizer wrapper sets it; a CUDA build fails on a host with no usable
CUDA device either way. GPU execution needs a supported visible device, and SDK configuration may
probe the visible devices too. TorchLean builds one shared C++ adapter and needs no `nvcc` itself,
though the SDK's CMake package may require a matching CUDA development toolkit and run its compiler
during discovery.

Build controls:

| Setting | Meaning |
| --- | --- |
| `TORCHLEAN_CXX`, otherwise `CXX` | C++ compiler executable (default `c++`). |
| `TORCHLEAN_CMAKE` | CMake executable (default `cmake`). |
| `TORCHLEAN_LIBTORCH_JOBS` | Parallel build jobs, a positive integer (default `2`). |
| `TORCHLEAN_LIBTORCH_CMAKE_ARGS` | JSON array of individual `-Dkey=value` SDK discovery options. |
| `CXXFLAGS`, `LDFLAGS` | Compiler and linker flags read by CMake. |
| `-Kcuda_home=PATH` | Optional development toolkit root for SDK discovery. |
| `TORCH_CUDA_ARCH_LIST` | Architecture list for the SDK's configure probes, for example `8.0`. |

`TORCHLEAN_LIBTORCH_CMAKE_ARGS` cannot override the helper's SDK, compiler, output or rpath
settings. Rerun the GPU checks after a change to `CXXFLAGS` or `LDFLAGS` that affects the ABI or
arithmetic.

TorchLean sets no architecture override, and the SDK's architecture controls leave the
architectures and arithmetic of its packaged GPU kernels unchanged. Repeat the SDK and toolkit
settings on every later `build`, `exe` and `env` invocation.

`-Krocm=true`, in place of `-Kcuda=true`, builds the same backend for a ROCm torch on AMD GPUs: the
bridge's own device calls go to the HIP runtime and generated kernels compile with hipRTC
(`csrc/libtorch/gpu.h`, `csrc/libtorch/compiler.h`), with the options of NVRTC's. A ROCm wheel's
CMake package needs a ROCm installation, `ROCM_PATH` (default `/opt/rocm`), for its HIP packages and
headers, and `PYTORCH_ROCM_ARCH`, for example `gfx950`. The bridge links the HIP runtime and hipRTC
that the wheel bundles, so torch and the bridge share one HIP runtime. `TORCHLEAN_REQUIRE_CUDA` and
the `cuda` device names keep their meaning, since a ROCm torch names its devices `cuda`. A ROCm
build needs CMake 3.25 or newer: the hipBLASLt configuration that the wheel's CMake package reads
uses `block()`. [`scripts/amd/README.md`](amd/README.md) shows how `lease.sh` runs the GPU checks
on an AMD Instinct MI355X node.

The wrapper keeps separate `cpu`, `cuda-libtorch` and `rocm-libtorch` build directories for each
checkout and toolchain under `${XDG_CACHE_HOME:-$HOME/.cache}/torchlean/build`, selects one through
the `.lake/build` symlink, and holds a checkout lock and the build directory's lock
(`<directory>.lock` beside it). It names a checkout by its physical path, so every spelling of the
path through symlinks selects the same directory and locks. The guide (`home_page/blueprint`) and
the Python bindings build the parent package in its `cpu` directory through the parent's
`.lake/build-cpu` link and share its `.lake/packages`, so they hold the parent's checkout lock and
that directory's lock too, and wait for the parent's builds. Run `lake update` while no other build
runs. `TORCHLEAN_BUILD_ROOT` sets another location, and `TORCHLEAN_BUILD_PROFILE` supplies a custom
profile name. Use distinct custom names for different backends. `--torchlean-build-dir` prints the
selected path without building. The wrapper does not delete a real `.lake/build` directory: move it
aside once before using the wrapper.

For an early C++ build before the full Lean build, run the helper directly:

```bash
export TORCHLEAN_LEAN_PREFIX="$(lean --print-prefix)"
torchlean_build_dir="$(scripts/lake.sh -Kcuda=true --torchlean-build-dir)"
python3 -I scripts/libtorch_build.py --package-dir "$PWD" \
  --build-dir "$torchlean_build_dir" \
  --lean-include "$TORCHLEAN_LEAN_PREFIX/include"
export TORCHLEAN_BACKEND_LIBRARY="$torchlean_build_dir/libtorch/libtorchlean_libtorch.so"
```

The helper builds the backend's sources in `csrc/libtorch` (`CMakeLists.txt` lists them) with
`TORCHLEAN_LIBTORCH` defined, runs `scripts/checks/libtorch_abi.py` on the library, prints a cache
fingerprint on stdout and sends CMake's output to stderr. `libtorch/build.json` tracks the SDK's
headers, version and ABI, the compiler identity, flags, sources and discovered build dependencies,
with SDK libraries tracked by file metadata and the backend output by hash. `PATH` is an input,
since CMake selects tools and SDK packages through it. Any changed input triggers a clean private
CMake build, and `libtorch/cmake/sdk.txt` records the discovered SDK and compiler
settings. The build links `libtorch/cmake/output/libtorchlean_libtorch.so`, which then replaces
`libtorch/libtorchlean_libtorch.so`, so a process that loads the backend during a rebuild gets the
previous one. The link-check executable is built in the same CMake project as the
backend, so the SDK's alias targets remain available. It is never executed.

Lake links the executables with one shared backend, which finds the SDK's libraries through the
runpath the SDK supplies. A runpath serves only the backend's own dependencies, so each SDK library
must find its own, `libc10` among them, through its own search path, as pip torch's libraries do
with `$ORIGIN`, or through `LD_LIBRARY_PATH` or `ldconfig`. Keep the backend at its resolved
absolute build path and the selected SDK in place while running linked executables.
`LD_LIBRARY_PATH` naming another release's `torch/lib` and NVIDIA libraries runs them with that
release's runtime. Run the executables directly then: the build environment includes
`LD_LIBRARY_PATH`, so a Lake command with another value rebuilds the backend. The package's CPU
dynamic library for native `#eval` calls is the only automatically loaded evaluation library.
CUDA validation uses compiled executables.

## GPU regression tools

After building the production backend, `cuda.sh parity` builds an ordinary C++ regression
executable against that library, the same SDK, and the Lean runtime:

```bash
scripts/checks/cuda.sh parity \
  --libtorch-home "$TORCHLEAN_LIBTORCH_HOME" \
  --backend-library "$TORCHLEAN_BACKEND_LIBRARY" \
  --lean-prefix "$TORCHLEAN_LEAN_PREFIX" --sweep 200000 --keep
scripts/checks/cuda.sh sanitize --libtorch-home "$TORCHLEAN_LIBTORCH_HOME"
scripts/checks/cuda.sh sanitize --libtorch-home "$TORCHLEAN_LIBTORCH_HOME" --all-tools
```

The C++ regression runs separately from `lake test`, in a temporary build directory so that
generating the CPU Lean reference can switch profiles. Keep manual CMake test builds outside the
`.lake/build` symlink and pass an absolute backend path.
See [the harness README](../csrc/libtorch/tests/elementwise/README.md) for its coverage, or use
`cuda.sh parity --help` and `cuda.sh sanitize --help` for options. The
[downstream replay check](../csrc/libtorch/tests/downstream/README.md), which marks another
library's exports replayable, is built with CMake directly, as its README shows.
These checks cover the paths a run executes. They do not cover every input or every native memory
operation.

## Documentation and data

Build the full site with `scripts/docs/build_site.sh`. It builds the library, API reference, guide,
dependency graph and Jekyll pages, then checks local links. Named steps run parts of it: `lean`,
`api`, `guide`, `graphs`, `bundle`, `timings`, `website` and `links`. `api` and `guide` build what
they need, so `scripts/docs/build_site.sh guide` rebuilds the guide on a fresh checkout. `graphs`
reads the modules that `lean` builds, so it needs `lean` first:
`scripts/docs/build_site.sh lean graphs`. `website` assembles the output of `api`, `guide` and
`graphs` with the gems that `bundle` installs, and names the step to run for an input it lacks.
`links` checks the site that `website` assembled. After a full build,
`scripts/docs/build_site.sh guide website links` refreshes the guide and checks the site again. With
`JEKYLL_ENV=production` it builds and checks the site for the published base URL `/TorchLean`
instead of a local preview. The API post-processor removes local dependency pages and points their
links upstream, and a second run with `--importgraph PAGE` styles the import viewer. The guide
post-processor polishes the generated HTML and checks the KaTeX runtime, section anchors and page
layout.

On every push to `main` the documentation workflow (`.github/workflows/blueprint.yml`) builds the
Jekyll pages, refreshes the timing data and checks links before deployment. It reuses the last
generated API reference, guide and import graphs from the cache, or from the published site's
archive if the cache has expired. On regular pushes it does not install Lean or run Lake; the
library checks run in `.github/workflows/ci.yml`.

After changing the API or guide, open **Actions → Publish documentation → Run workflow** and
select **Rebuild Lean documentation**. That run regenerates the API reference, checks the guide,
rebuilds the graphs and saves them for later publishes. The API step compiles the Lean modules it
documents. The equivalent command is
`gh workflow run blueprint.yml -f rebuild_lean_docs=true`.

The performance page reads `home_page/assets/ci-timings.json`, which the `timings` step
refreshes. It shows the API documentation, guide, website and link-check times of the CI job
`Build project`, found by step name, so the CI step names must match the names that
`home_page/performance/index.md` reads. For a Markdown-only preview, refresh it with
`python3 scripts/docs/ci_timings.py` before running Jekyll. The updater uses `GITHUB_TOKEN` or
`GH_TOKEN` when set and keeps the saved snapshot if GitHub is unreachable. Tokens stay in the
build environment, and visitors make no GitHub API calls.

The runtime section of the same page shows `home_page/assets/runtime-bench.json`, the results
of one `scripts/bench/bench.py` run. `python3 scripts/docs/runtime_bench.py --from SUMMARY.json`
saves a run's results there, and the `timings` step renders the section from the saved file.

| Page | Source to edit |
| --- | --- |
| Home, installation and getting started | `home_page/index.md`, `home_page/installation/index.md`, `home_page/start/index.md`, shared CSS/JS/assets |
| Examples | `home_page/examples/**/index.md` and matching `TorchLeanExamples/**` sources |
| Guide and formalization map | `home_page/blueprint/TorchLeanBlueprint/{Guide,FormalizationMap}/` |
| API reference | `TorchLean/**/*.lean` and `TorchLeanExamples/**/*.lean` module and declaration docstrings |
| Graphs and import explorer | `home_page/graphs/index.md`, `checks/dependency_audit.py` |
| Performance and updates | `home_page/performance/index.md`, `home_page/updates/index.md` |
| GPUs and trust boundaries | `home_page/cuda/index.md`, `docs/TRUST_BOUNDARIES.md` |

Edit the sources. The HTML under `home_page/docs`, `home_page/importgraph` and `home_page/_site` is
generated. Jekyll excludes the guide package, and the full builder copies the guide's
generated pages to `home_page/_site/blueprint` after Jekyll finishes.

For local preview, use Ruby 3.2 or newer (below 4.0) and Bundler 2.3.14
(`gem install bundler:2.3.14` if needed). Native gem extensions need Ruby headers and build tools,
typically `ruby-dev` and `build-essential` on Ubuntu.

```bash
cd home_page
bundle config set path vendor/bundle
bundle _2.3.14_ install
bundle _2.3.14_ exec jekyll serve --config _config.yml,_config_dev.yml --port 4001
```

Open `http://127.0.0.1:4001/`, the address `home_page/_config_dev.yml` sets. A Markdown-only build
uses `bundle _2.3.14_ exec jekyll build --config _config.yml,_config_dev.yml`, which does not
regenerate the Lean guide or the API reference. For a guide-only edit, run
`scripts/docs/build_site.sh guide website`.

The full builder runs DocGen with `DISABLE_EQUATIONS=1`, which stops it rendering every imported
equation lemma but keeps declaration types, docstrings and source links. It clears DocGen's cached
database and doc data first, because the cache does not track that setting. Native source notes
come from `TorchLean.CUDA.LibTorch.Trusted`.

DocGen and Jekyll use `$...$` for inline math and `$$...$$` for display math through MathJax.
Verso uses its bundled KaTeX: write math as a code literal with a `$` or `$$` prefix, and ordinary
backticks stay code. Before publishing, rebuild the affected output and check the example commands,
artifact paths and producer and native trust boundaries. The formalization map shows selected
declarations and proofs, the import explorer shows source dependencies, and the runtime IR
represents model computations.

`verification/abcrown/export_leaf_artifact.py` converts a raw leaf dump from an external
alpha-beta-CROWN-style verifier into the JSON that `verify -- abcrown-leaf` checks.
`verification/interval.py` holds the outward-rounded binary64 interval helpers that the PINN and
IBP certificate producers import. The other producers live beside their examples under
`TorchLeanExamples/Verification/`.

Example dataset downloads need Python 3.12 or newer and NumPy, and WikiText also needs PyArrow.
The basic build wrapper needs only Bash and Python 3.12 or newer, and a CPU installation downloads
no datasets.

Keep downloaded data and generated artifacts under `data/`, `_out/`, or a temporary directory.
