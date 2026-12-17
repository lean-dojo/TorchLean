#!/usr/bin/env python3
"""Download and prepare the data of the `bench_*` commands (Benchmarks in TorchLeanExamples/README.md).

Every file is written under `--root` (default `data/bench`) in the NumPy layout the commands read
with `--data-dir`: images float32 NCHW in [0, 1], labels float32 class ids, as
`download_example_data.py` writes CIFAR-10. Steps (the ones named, or all but cifar10_centered):

  fetch          the raw archives over HTTPS into <root>/raw
  mnist, fashion-mnist, ag_news, cora, toy2d, burgers_pinn, frozenlake
                 the converted arrays
  pinn_points    the Burgers PINN's point sets for --seeds (burgers_pinn/points-s<seed>)
  cifar10_centered
                 cifar10_{train,test}_X_centered.npy for ResNet-20 and the He et al. VGG-11 recipe
                 (needs cifar10 from download_example_data.py --cifar10 --root <root>)
  checksums      <root>/SHA256SUMS

CIFAR-10 and tiny Shakespeare come from `download_example_data.py --root <root> --cifar10
--cifar10-limit-train -1 --cifar10-limit-test -1 --tiny-shakespeare`, the FNO arrays from
`TorchLeanExamples/Data/prepare_fno1d_burgers.py --mat <root>/raw/burgers_fno/burgers_data_R10.mat
--out-dir <root>/fno --grid 1024 --ntrain 1000 --ntest 200 --seed 0`.

Requires NumPy; ag_news also PyArrow, cora and burgers_pinn SciPy, frozenlake Gymnasium. Run with
`python3 -I`. Downloaded pickles (Cora) are read by an unpickler that refuses every global outside
a short list of NumPy and SciPy constructors.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import pickle
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

root = Path("data/bench")
raw = root / "raw"

FILES = (
    [("mnist", f"https://ossci-datasets.s3.amazonaws.com/mnist/{f}.gz")
     for f in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
               "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")]
    + [("fashion-mnist",
        f"https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/{f}.gz")
       for f in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
                 "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")]
    + [("ag_news", "https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/"
        f"{s}-00000-of-00001.parquet") for s in ("train", "test")]
    + [("cora", f"https://raw.githubusercontent.com/kimiyoung/planetoid/master/data/ind.cora.{s}")
       for s in ("x", "y", "tx", "ty", "allx", "ally", "graph", "test.index")]
    + [("burgers_pinn",
        "https://raw.githubusercontent.com/maziarraissi/PINNs/master/appendix/Data/burgers_shock.mat"),
       ("burgers_fno",
        "https://huggingface.co/datasets/kks32/sciml-dataset/resolve/main/fno/burgers_data_R10.mat")]
)


def require_https(url: str) -> None:
    if urlparse(url).scheme != "https":
        raise SystemExit(f"refusing non-https URL: {url}")


class HTTPSRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        require_https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch() -> None:
    """Download every raw file that is not already present and nonempty."""
    opener = urllib.request.build_opener(HTTPSRedirectHandler())
    for directory, url in FILES:
        require_https(url)
        out = raw / directory / url.rsplit("/", 1)[1]
        if out.is_file() and out.stat().st_size > 0:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with opener.open(url, timeout=600) as response, tempfile.NamedTemporaryFile(
                dir=out.parent, prefix=out.name + ".", delete=False) as part:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                part.write(chunk)
        Path(part.name).replace(out)
        print("fetched", out)


def idx(path: Path) -> np.ndarray:
    data = gzip.decompress(path.read_bytes())
    magic = int.from_bytes(data[:4], "big")
    ndim = magic & 0xFF
    if magic >> 8 != 0x08:
        raise SystemExit(f"{path}: not an unsigned-byte IDX file")
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    body = np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim)
    return body.reshape(dims)


def mnist_like(name: str) -> None:
    src = raw / name
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    for split, prefix in (("train", "train"), ("test", "t10k")):
        x = idx(src / f"{prefix}-images-idx3-ubyte.gz").astype(np.float32) / 255.0
        y = idx(src / f"{prefix}-labels-idx1-ubyte.gz").astype(np.float32)
        x = x[:, None, :, :]
        np.save(out / f"{name}_{split}_X.npy", x)
        np.save(out / f"{name}_{split}_y.npy", y)
        print(name, split, x.shape, y.shape)


# Zhang, Zhao and LeCun (2015), Section 2.2: the printed alphabet of 70 entries (letters, digits,
# 33 other characters and the newline; '-' appears twice, so 69 are distinct), input length 1014.
CHARCNN_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789-,;.!?:'\"/\\|_@#$%^&*~`+-=<>()[]{}\n"
CHARCNN_LENGTH = 1014


def ag_news() -> None:
    import pyarrow.parquet as pq

    out = root / "ag_news"
    out.mkdir(parents=True, exist_ok=True)
    # Index 0 is "no character" (outside the alphabet or past the end), the 69 characters 1..69.
    table = {}
    for c in CHARCNN_ALPHABET:
        table.setdefault(c, len(table) + 1)
    meta = {"alphabet": CHARCNN_ALPHABET, "distinct": len(table), "length": CHARCNN_LENGTH}
    for split in ("train", "test"):
        t = pq.read_table(raw / "ag_news" / f"{split}-00000-of-00001.parquet").to_pydict()
        texts, labels = t["text"], t["label"]
        x = np.zeros((len(texts), CHARCNN_LENGTH), dtype=np.int32)
        for i, s in enumerate(texts):
            # Zhang et al. quantize the text backward, so the latest characters come first.
            s = s.lower()[::-1][:CHARCNN_LENGTH]
            x[i, : len(s)] = [table.get(c, 0) for c in s]
        np.save(out / f"ag_news_{split}_X.npy", x)
        np.save(out / f"ag_news_{split}_y.npy", np.asarray(labels, dtype=np.float32))
        meta[split] = len(texts)
        print("ag_news", split, x.shape)
    (out / "ag_news_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


class _Restricted(pickle.Unpickler):
    """Load the Planetoid pickles while refusing every global outside a short list of numpy and
    scipy constructors, so a downloaded file cannot run code."""

    ALLOWED = {
        ("numpy", "ndarray"), ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
        ("scipy.sparse.csr", "csr_matrix"), ("scipy.sparse._csr", "csr_matrix"),
        ("collections", "defaultdict"), ("builtins", "list"), ("__builtin__", "list"),
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refused global {module}.{name}")
        import importlib

        if module == "__builtin__":
            module = "builtins"
        if module == "scipy.sparse.csr":
            module = "scipy.sparse"
        if module == "numpy.core.multiarray":
            module = "numpy._core.multiarray"
        return getattr(importlib.import_module(module), name)


def cora() -> None:
    import scipy.sparse as sp

    src = raw / "cora"
    out = root / "cora"
    out.mkdir(parents=True, exist_ok=True)
    obj = {}
    for k in ("x", "y", "tx", "ty", "allx", "ally", "graph"):
        obj[k] = _Restricted(io.BytesIO((src / f"ind.cora.{k}").read_bytes()), encoding="latin1").load()
    test_idx = [int(l) for l in (src / "ind.cora.test.index").read_text().split()]
    test_sorted = np.sort(test_idx)
    features = sp.vstack((obj["allx"], obj["tx"])).tolil()
    features[test_idx, :] = features[test_sorted, :]
    labels = np.vstack((obj["ally"], obj["ty"]))
    labels[test_idx, :] = labels[test_sorted, :]
    n = features.shape[0]
    x = np.asarray(features.todense(), dtype=np.float32)
    y = labels.argmax(1).astype(np.float32)
    edges = sorted({(int(i), int(j)) for i, nbrs in obj["graph"].items() for j in nbrs if i != j}
                   | {(int(j), int(i)) for i, nbrs in obj["graph"].items() for j in nbrs if i != j})
    np.save(out / "cora_X.npy", x)
    np.save(out / "cora_y.npy", y)
    np.save(out / "cora_edges.npy", np.asarray(edges, dtype=np.int64))
    # The Planetoid split of Kipf and Welling and of Velickovic et al.: 140 / 500 / 1000.
    split = {"train": list(range(140)), "val": list(range(140, 640)), "test": [int(i) for i in test_sorted[:1000]]}
    (out / "cora_split.json").write_text(json.dumps(split) + "\n")
    print("cora", x.shape, len(edges), "directed edges without self loops", n)


def toy2d() -> None:
    """The three 2-D densities of the RealNVP benchmark, after FFJORD's `toy_data.py`
    (Grathwohl et al. 2019), drawn once with a fixed seed so both frameworks see the same points."""
    out = root / "toy2d"
    out.mkdir(parents=True, exist_ok=True)
    def moons(n, rng):
        # scikit-learn's `make_moons(n, noise=0.1)`, which FFJORD calls: two interleaved half
        # circles of n // 2 and n - n // 2 points, Gaussian noise of 0.1, shuffled; then FFJORD's
        # affine map.
        a = np.linspace(0, np.pi, n // 2)
        b = np.linspace(0, np.pi, n - n // 2)
        x = np.concatenate([np.stack([np.cos(a), np.sin(a)], 1),
                            np.stack([1 - np.cos(b), 1 - np.sin(b) - 0.5], 1)])
        x = x[rng.permutation(n)] + rng.normal(scale=0.1, size=(n, 2))
        return (x * 2 + np.array([-1, -0.2])).astype(np.float32)

    def gaussians8(n, rng):
        scale = 4.0
        c = [(1, 0), (-1, 0), (0, 1), (0, -1), (1 / math.sqrt(2), 1 / math.sqrt(2)),
             (1 / math.sqrt(2), -1 / math.sqrt(2)), (-1 / math.sqrt(2), 1 / math.sqrt(2)),
             (-1 / math.sqrt(2), -1 / math.sqrt(2))]
        c = np.array(c) * scale
        pts = rng.standard_normal((n, 2)) * 0.5 + c[rng.integers(8, size=n)]
        return (pts / 1.414).astype(np.float32)

    def checkerboard(n, rng):
        x1 = rng.random(n) * 4 - 2
        x2_ = rng.random(n) - rng.integers(0, 2, n) * 2
        x2 = x2_ + (np.floor(x1) % 2)
        return (np.stack([x1, x2], 1) * 2).astype(np.float32)

    meta = {}
    for name, f in (("two_moons", moons), ("eight_gaussians", gaussians8), ("checkerboard", checkerboard)):
        rng = np.random.default_rng(20261214)
        for split, n in (("train", 50000), ("test", 10000)):
            np.save(out / f"{name}_{split}_X.npy", f(n, rng))
        meta[name] = {"train": 50000, "test": 10000, "seed": 20261214}
        print("toy2d", name)
    (out / "toy2d_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def burgers_pinn() -> None:
    """Raissi et al.'s Burgers data (`burgers_shock.mat`): the exact solution on 256 x 100 points,
    nu = 0.01/pi, read with SciPy's MATLAB 5 reader, which runs no code."""
    import scipy.io

    out = root / "burgers_pinn"
    out.mkdir(parents=True, exist_ok=True)
    d = scipy.io.loadmat(raw / "burgers_pinn" / "burgers_shock.mat")
    t = d["t"].astype(np.float64).ravel()
    x = d["x"].astype(np.float64).ravel()
    u = np.real(d["usol"]).astype(np.float64)
    np.save(out / "burgers_t.npy", t)
    np.save(out / "burgers_x.npy", x)
    np.save(out / "burgers_usol.npy", u)
    print("burgers_pinn", t.shape, x.shape, u.shape)


def frozenlake() -> None:
    """Gymnasium's FrozenLake-v1 4 x 4 map, slippery, as its transition table."""
    import gymnasium as gym

    out = root / "frozenlake"
    out.mkdir(parents=True, exist_ok=True)
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True)
    P = env.unwrapped.P
    rows = []
    for s in sorted(P):
        for a in sorted(P[s]):
            for prob, s2, r, done in P[s][a]:
                rows.append([s, a, s2, prob, r, int(done)])
    (out / "frozenlake_4x4.json").write_text(json.dumps(
        {"gymnasium": gym.__version__, "map": env.unwrapped.desc.astype(str).tolist(),
         "columns": ["state", "action", "next", "prob", "reward", "terminal"], "rows": rows}) + "\n")
    print("frozenlake", len(rows))


def pinn_points(seed: int) -> None:
    """The PINN's point sets for `seed` under burgers_pinn/points-s<seed>: Raissi, Perdikaris and
    Karniadakis's sampling (their `Burgers.py`): the 456 initial and boundary points of the
    256 x 100 grid, N_f = 10,000 Latin hypercube points in [-1, 1] x [0, 0.99] stacked with the 456
    (so the residual sees 10,456 points) and N_u = 100 of the 456 drawn without replacement. NumPy's
    PCG64 from the seed stands in for their `np.random.seed(1234)` and pyDOE's `lhs`. Inputs are
    written scaled to [-1, 1] as their network scales them."""
    d = root / "burgers_pinn"
    t = np.load(d / "burgers_t.npy")
    x = np.load(d / "burgers_x.npy")
    exact = np.load(d / "burgers_usol.npy").T            # (100, 256), rows are times
    X, T = np.meshgrid(x, t)
    lb = np.array([x.min(), t.min()])
    ub = np.array([x.max(), t.max()])
    xx1, uu1 = np.hstack((X[0:1, :].T, T[0:1, :].T)), exact[0:1, :].T
    xx2, uu2 = np.hstack((X[:, 0:1], T[:, 0:1])), exact[:, 0:1]
    xx3, uu3 = np.hstack((X[:, -1:], T[:, -1:])), exact[:, -1:]
    x_u_all = np.vstack([xx1, xx2, xx3])
    u_all = np.vstack([uu1, uu2, uu3])
    rng = np.random.default_rng(seed * 1_000_003 + 15)
    n_f = 10_000
    cut = np.empty((n_f, 2))
    for j in range(2):
        cut[:, j] = rng.permutation(n_f)
    lhs = (cut + rng.random((n_f, 2))) / n_f
    x_f = np.vstack((lb + (ub - lb) * lhs, x_u_all))
    idx = rng.choice(x_u_all.shape[0], 100, replace=False)
    x_u, u_u = x_u_all[idx], u_all[idx]

    def scale(p):
        p = p.copy()
        p[:, 1] = 2.0 * (p[:, 1] - lb[1]) / (ub[1] - lb[1]) - 1.0
        p[:, 0] = 2.0 * (p[:, 0] - lb[0]) / (ub[0] - lb[0]) - 1.0
        return np.ascontiguousarray(p, dtype="<f8")

    out = d / f"points-s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    grid = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))
    np.save(out / "x_f.npy", scale(x_f))
    np.save(out / "x_u.npy", scale(x_u))
    np.save(out / "u_u.npy", np.ascontiguousarray(u_u, dtype="<f8"))
    np.save(out / "x_grid.npy", scale(grid))
    np.save(out / "u_grid.npy", np.ascontiguousarray(exact.flatten()[:, None], dtype="<f8"))
    print(json.dumps({"x_f": x_f.shape, "x_u": x_u.shape, "grid": grid.shape}))


def cifar10_centered(train_rows: int = 45000) -> None:
    """cifar10_{train,test}_X_centered.npy: the images minus the per-pixel mean of the first
    `train_rows` training images (He et al. 2016), the mean taken in binary64 and rounded to
    binary32, the difference in binary32."""
    d = root / "cifar10"
    xtr = np.load(d / "cifar10_train_X.npy")
    mean = xtr[:train_rows].astype(np.float64).mean(0).astype(np.float32)
    for split in ("train", "test"):
        x = np.load(d / f"cifar10_{split}_X.npy")
        np.save(d / f"cifar10_{split}_X_centered.npy", (x - mean[None]).astype(np.float32))
    print("cifar10_centered", train_rows)


def sha256(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checksums() -> None:
    lines = [f"{sha256(p)}  {p.relative_to(root)}" for p in sorted(root.rglob("*"))
             if p.is_file() and p.name != "SHA256SUMS" and raw not in p.parents]
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print("checksums", len(lines))


def main() -> None:
    global root, raw
    steps = {"fetch": fetch, "mnist": lambda: mnist_like("mnist"),
             "fashion-mnist": lambda: mnist_like("fashion-mnist"), "ag_news": ag_news, "cora": cora,
             "toy2d": toy2d, "burgers_pinn": burgers_pinn, "pinn_points": None,
             "frozenlake": frozenlake, "cifar10_centered": cifar10_centered, "checksums": checksums}
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=root)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                    help="the seeds of pinn_points (default 0 1 2)")
    # No `choices` here: argparse checks the empty default of `nargs="*"` against them and refuses
    # a run with no steps, so the names are checked below.
    ap.add_argument("steps", nargs="*", metavar="STEP", help=f"one of {', '.join(steps)}")
    a = ap.parse_args()
    unknown = [name for name in a.steps if name not in steps]
    if unknown:
        ap.error(f"unknown steps {', '.join(unknown)} (choose from {', '.join(steps)})")
    root, raw = a.root, a.root / "raw"
    for name in a.steps or [s for s in steps if s != "cifar10_centered"]:
        if name == "pinn_points":
            for seed in a.seeds:
                pinn_points(seed)
        else:
            steps[name]()


if __name__ == "__main__":
    main()
