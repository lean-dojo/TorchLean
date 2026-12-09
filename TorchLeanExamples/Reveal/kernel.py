#!/usr/bin/env python3
"""A kernel program for `torchlean reveal_order --exec`, which reveals the order of its additions.

The program follows the process protocol of `TorchLean.Reveal.Run`. It writes one line of
tab-separated `key=value` fields that describe the kernel, then answers requests: a request is
two little-endian 64-bit counts `k` and `n` and `k * n` little-endian binary64 entries, and the
answer is `k` little-endian binary64 results. A request with `k = n = 0` ends the program.

The kernels here are examples from NumPy and PyTorch:

- `sum`: the sum of one vector, one call per vector.
- `dot`: the dot product of the vector with a vector of ones.
- `matmul`: the product of a `--rows` by `n` matrix, the vector in row `--row` and zeros in the
  others, with a matrix of ones of `--cols` columns (`torch.bmm` with one batch for PyTorch); the
  result is the first entry of that row. Every vector is read at the same entry of a product of
  the same shape, so the record is that of one entry.

`--dtype` is `float64`, `float32`, `float16` or `bfloat16` (not in NumPy), and the first line
records it under that name. `--deterministic on` turns on PyTorch's deterministic algorithms; on
CUDA its matrix products then need `CUBLAS_WORKSPACE_CONFIG`, which the first line also records.

To reveal another kernel, change `kernel` below, or write the same loop in any language.

    torchlean reveal_order --counts 1-64,100 --exec python3 TorchLeanExamples/Reveal/kernel.py \\
      --library numpy --op sum --dtype float32
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
from typing import Callable

import numpy as np


def read_exact(stream, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        more = stream.read(size - len(data))
        if not more:
            raise SystemExit(f"the input ended after {len(data)} of {size} bytes")
        data += more
    return bytes(data)


def cpu_name() -> str:
    """The model name of the CPU, or `cpu`."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "cpu"


def numpy_kernel(args) -> tuple[dict[str, str], Callable[[np.ndarray], np.ndarray]]:
    if args.dtype == "bfloat16":
        raise SystemExit("NumPy has no bfloat16")
    dtype = np.dtype(args.dtype)
    info = {"library": "numpy", "version": np.__version__, "device": cpu_name()}
    try:
        info["blas"] = np.__config__.CONFIG["Build Dependencies"]["blas"]["name"]
    except (AttributeError, KeyError):
        pass

    def kernel(probes: np.ndarray) -> np.ndarray:
        xs = probes.astype(dtype)
        n = xs.shape[1]
        if args.op == "sum":
            return np.array([np.sum(x) for x in xs], dtype=np.float64)
        if args.op == "dot":
            ones = np.ones(n, dtype=dtype)
            return np.array([np.dot(x, ones) for x in xs], dtype=np.float64)
        ones = np.ones((n, args.cols), dtype=dtype)
        out = []
        for x in xs:
            block = np.zeros((args.rows, n), dtype=dtype)
            block[args.row] = x
            out.append((block @ ones)[args.row, 0])
        return np.array(out, dtype=np.float64)

    return info, kernel


def torch_kernel(args) -> tuple[dict[str, str], Callable[[np.ndarray], np.ndarray]]:
    import torch

    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    torch.use_deterministic_algorithms(args.deterministic == "on")
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
        torch.backends.cuda.matmul.allow_tf32 = False
    else:
        name = cpu_name()
    info = {
        "library": "torch",
        "version": torch.__version__,
        "device": name,
        "threads": str(torch.get_num_threads()),
        "deterministic": "on" if torch.are_deterministic_algorithms_enabled() else "off",
    }
    if device.type == "cuda":
        info["tf32"] = "on" if torch.backends.cuda.matmul.allow_tf32 else "off"
        info["workspace"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "-")

    def kernel(probes: np.ndarray) -> np.ndarray:
        xs = torch.from_numpy(probes.copy()).to(device=device, dtype=dtype)
        n = xs.shape[1]
        if args.op == "sum":
            out = [torch.sum(x) for x in xs]
        elif args.op == "dot":
            ones = torch.ones(n, dtype=dtype, device=device)
            out = [torch.dot(x, ones) for x in xs]
        else:
            ones = torch.ones((1, n, args.cols), dtype=dtype, device=device)
            out = []
            for x in xs:
                block = torch.zeros((1, args.rows, n), dtype=dtype, device=device)
                block[0, args.row] = x
                out.append(torch.bmm(block, ones)[0, args.row, 0])
        return np.array([float(v) for v in out], dtype=np.float64)

    return info, kernel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--library", choices=["numpy", "torch"], default="numpy")
    parser.add_argument("--op", choices=["sum", "dot", "matmul"], default="sum")
    parser.add_argument(
        "--dtype", choices=["float64", "float32", "float16", "bfloat16"], default="float32"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--deterministic", choices=["on", "off"], default="off")
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--cols", type=int, default=64)
    args = parser.parse_args()
    if not 0 <= args.row < args.rows:
        raise SystemExit(f"the row {args.row} is not one of the {args.rows} rows")
    if args.op == "matmul" and args.cols < 1:
        raise SystemExit(f"the column 0 is not one of the {args.cols} columns")

    make = numpy_kernel if args.library == "numpy" else torch_kernel
    info, kernel = make(args)
    fields = {"implementation": args.op, **info, "dtype": args.dtype}
    if args.op == "matmul":
        fields["rows"] = str(args.rows)
        fields["row"] = str(args.row)
        fields["cols"] = str(args.cols)
        fields["column"] = "0"

    out = sys.stdout.buffer
    inp = sys.stdin.buffer
    out.write(("\t".join(f"{k}={v}" for k, v in fields.items()) + "\n").encode())
    out.flush()
    while True:
        k, n = struct.unpack("<QQ", read_exact(inp, 16))
        if k == 0 and n == 0:
            return
        probes = np.frombuffer(read_exact(inp, 8 * k * n), dtype="<f8").reshape(k, n)
        out.write(kernel(probes).astype("<f8").tobytes())
        out.flush()


if __name__ == "__main__":
    main()
