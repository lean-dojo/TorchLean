# Downstream replay check

This directory builds a library of native exports over TorchLean buffers the way a downstream
package builds one: from the bridge's public header `torchlean_libtorch.h` alone, marked
replayable with its macros, and linked against the production backend. The check then replays
regions of the library's calls as CUDA graphs and compares them bit for bit with the same calls
run one by one.

## An example

It needs a Linux host and a CUDA device. From the source root, after building the production
LibTorch backend:

```bash
# The torch package or SDK the backend was built with, its Lean toolchain, the built backend and
# the compiler it was built with (CXX_COMPILER in the backend build's libtorch/cmake/sdk.txt).
export TORCHLEAN_LIBTORCH_HOME=/path/to/torch
export TORCHLEAN_LEAN_PREFIX=/path/to/lean
export TORCHLEAN_BACKEND_LIBRARY=/absolute/path/to/libtorchlean_libtorch.so
export CXX=/path/to/c++

build=$(mktemp -d)
cmake -S csrc/libtorch/tests/downstream -B "$build" \
  -DTORCHLEAN_LIBTORCH_HOME="$TORCHLEAN_LIBTORCH_HOME" \
  -DTORCHLEAN_LEAN_PREFIX="$TORCHLEAN_LEAN_PREFIX" \
  -DTORCHLEAN_BACKEND_LIBRARY="$TORCHLEAN_BACKEND_LIBRARY"
cmake --build "$build" -j2
"$build/torchlean_downstream_replay"
```

```text
replay: records 1, captures 1, replays 9, divergences 0, calls 3, outside 2, misses 1, checked 1; 9 launches
the regions that stand have the bits and the flag of the calls run one by one: ok
...
PASS
```

The executable prints one line for each check, the replay's counts and `PASS`, or `FAIL` with the
number of checks that failed. Keep the build directory outside the `.lake/build` symlink.

## Building and using it

The library has to be compiled with the backend's C++ ABI: a compiler of the same ABI, the same
C++ standard library and the same `_GLIBCXX_USE_CXX11_ABI`. The functions the macros call,
`replay::call` and `replay::guard`, take and give C++ types such as `std::function` thunks, which
torch's Stable ABI does not cover and a successful link does not check. A replay keeps a thunk of
each call it records, so the library stays loaded until every replay that recorded one of its calls
is freed. The comments of `torchlean_libtorch.h` state these conditions and the others an export
must meet to be marked replayable.

- `downstream.cpp` is the library `torchlean_downstream`, built against the Stable ABI of torch
  2.13 as the bridge's sources are, and linked with `--no-undefined`, so that a name the backend
  does not export fails the link. Its exports are `scale x w + tanh x` of two buffers, marked
  replayable and again unmarked; whether a buffer has an entry that is not finite, marked
  replayable and read by one guard; the text of a product kernel that the bridge's cache keeps
  under the library's owner; and `x + k` of a binary32 buffer by a generated kernel whose source
  holds `k`, marked replayable, with a hook that the check sets and the export calls first.
- `replay.cpp` is the executable `torchlean_downstream_replay`. It drives those exports through the
  backend's replay ABI (`TorchLean.CUDA.LibTorch.Replay`), with checking on (`Replay.setCheck`):
  - ten regions of two gates and the guard, on a different input each time: the regions after the
    first replay their calls with the bits and the flag of the same calls run one by one, and the
    first replay is checked;
  - the seventh input has an infinite entry, so that region's guard comes out otherwise than
    recorded and `Replay.finish` says its results do not stand, which no other region's does;
  - an export that is not marked replayable runs eagerly in a region, and the replay gives its
    reason;
  - the product kernel is generated once under the library's owner, `downstream`, and once under
    the bridge's, `torchlean`, for the same key, an owner and a key split at another space
    (`a b` and `c`, `a` and `b c`) are two entries, and so are two keys that differ after a U+0000,
    whose kernel texts keep their bytes after one;
  - three regions of a chain of 1100 offsets, more kernels than the bridge's module cache keeps
    (1024), so the capture evicts modules on the capturing thread, then three regions of one
    offset whose hook compiles eight kernels on another thread during the capture: each set is
    captured once, replays twice and has the bits computed on the host.

## Documentation

The comments at the top of `torchlean_libtorch.h` and above its replay macros give the ABI and
replay conditions, and [`../../README.md`](../../README.md#cuda-tests) describes the other CUDA
tests.
