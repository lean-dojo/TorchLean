#!/usr/bin/env python3
"""Write the minibatch orders, augmentation codes and matrix operands the `bench_*` commands read.

  order N BATCH EPOCHS SEED OUT     for `--batch-order`: for each epoch a permutation of the N
                                    samples drawn by NumPy's PCG64 from SEED * 1000003 + epoch,
                                    cut into full minibatches (the remainder dropped), as
                                    little-endian uint32 sample indices.
  augment STEPS BATCH SEED OUT      for `--augment` (bench_resnet20, bench_vgg11, bench_vit): one
                                    byte per sample of every minibatch (STEPS = the order's
                                    minibatch count, its size / 4 / BATCH), bits 0-6 the crop offset
                                    9 dy + dx (dy, dx in 0..8) in the image zero-padded by 4, bit 7
                                    a horizontal flip, from PCG64 at SEED * 1000003 + 777777.
  gpt SEED DIR                      bench_gpt's order.u32 (1,003,598 window starts of tiny
                                    Shakespeare's first 90%, batch 64, one epoch) and
                                    eval_order.u32 (200 x 64 of the 111,284 validation starts,
                                    from PCG64 at SEED * 1000003 + 999983).
  gemm DTYPE N SEED DIR             bench_gemm's operands: A_N.bin, A_T.bin, B_N.bin, B_T.bin, the
                                    logical N x N matrices A and B of standard normal draws of PCG64
                                    from SEED rounded to DTYPE (f32 or f64), stored row-major (N)
                                    and transposed (T). The paper used N = 2048, SEED = 0.

These are the files of the TorchLean paper's runs, so a twin in another framework that reads them
sees the same minibatches. Requires NumPy. Run with `python3 -I`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def order(n: int, batch: int, epochs: int, seed: int, out: Path) -> None:
    rows = []
    for e in range(epochs):
        perm = np.random.default_rng(seed * 1_000_003 + e).permutation(n)
        k = n // batch
        rows.append(perm[: k * batch].reshape(k, batch))
    np.concatenate(rows).astype("<u4").tofile(out)


def augment(steps: int, batch: int, seed: int, out: Path) -> None:
    rng = np.random.default_rng(seed * 1_000_003 + 777_777)
    dy = rng.integers(0, 9, size=steps * batch)
    dx = rng.integers(0, 9, size=steps * batch)
    flip = rng.integers(0, 2, size=steps * batch)
    (dy * 9 + dx + 128 * flip).astype(np.uint8).tofile(out)


def gpt(seed: int, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    order(1_003_598, 64, 1, seed, out / "order.u32")
    rng = np.random.default_rng(seed * 1_000_003 + 999_983)
    rng.permutation(111_284)[: 200 * 64].astype("<u4").tofile(out / "eval_order.u32")


def gemm(dtype: str, n: int, seed: int, out: Path) -> None:
    rng = np.random.default_rng(seed)
    t = {"f32": np.float32, "f64": np.float64}[dtype]
    a = rng.standard_normal((n, n)).astype(t)
    b = rng.standard_normal((n, n)).astype(t)
    out.mkdir(parents=True, exist_ok=True)
    a.tofile(out / "A_N.bin")
    np.ascontiguousarray(a.T).tofile(out / "A_T.bin")
    b.tofile(out / "B_N.bin")
    np.ascontiguousarray(b.T).tofile(out / "B_T.bin")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("order")
    for name in ("n", "batch", "epochs", "seed"):
        p.add_argument(name, type=int)
    p.add_argument("out", type=Path)
    p = sub.add_parser("augment")
    for name in ("steps", "batch", "seed"):
        p.add_argument(name, type=int)
    p.add_argument("out", type=Path)
    p = sub.add_parser("gpt")
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    p = sub.add_parser("gemm")
    p.add_argument("dtype", choices=["f32", "f64"])
    p.add_argument("n", type=int)
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    a = ap.parse_args()
    if a.cmd == "order":
        order(a.n, a.batch, a.epochs, a.seed, a.out)
    elif a.cmd == "augment":
        augment(a.steps, a.batch, a.seed, a.out)
    elif a.cmd == "gpt":
        gpt(a.seed, a.out)
    else:
        gemm(a.dtype, a.n, a.seed, a.out)


if __name__ == "__main__":
    main()
