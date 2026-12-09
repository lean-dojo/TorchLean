"""The importer's factorizations: the linear-algebra primitives ``qr``, ``geqrf``, ``geqp3``,
``lu``, ``svd``, ``eigh``, ``schur``, ``hessenberg``, ``tridiagonal`` and ``eig`` of
``jax.lax.linalg``.

XLA has no instruction for them: on a CPU or GPU, JAX lowers each to a LAPACK, cuSOLVER or MAGMA
call, whose results are unique only up to signs, phases and the order of equal values, and differ
between those libraries. The importer reads each as a function of ``jax.numpy`` and ``lax``
operations at the operand's shapes, traced and imported in the primitive's place by
``torchlean.jaxpr``'s ``_Builder.lowered``, so its loops are IR loops and each of its steps an IR
operation, with that operation's rounding. ``lowering`` gives the function of an equation:

- ``qr``: JAX's own lowering (``_qr_lowering``), ``geqrf`` or ``geqp3`` then
  ``householder_product``; ``lu``: ``dgetf2``'s partial pivoting by the first entry of largest
  magnitude, a column at a time, the algorithm of JAX's own ``_lu_unblocked``;
- ``geqrf``: Householder reflectors by LAPACK's ``dlarfg``, a column at a time (``dgeqr2``);
- ``geqp3``: the columns whose ``jpvt`` entry is not zero first, then column pivoting by the
  largest partial norm with ``dlaqp2``'s downdating; ``jpvt`` one-based on output;
- ``hessenberg``: ``dgehd2``'s reflectors; ``tridiagonal``: ``dsytd2``'s, from the first column
  for the lower triangle and from the last for the upper;
- ``eigh``: cyclic Jacobi rotations (Golub and Van Loan, Algorithm 8.5.3) until the norm of the
  off-diagonal part is below ``eps`` times the norm, sorted ascending as the primitive asks or
  where ``subset_by_index`` picks the eigenvalues of its ascending ranks;
- ``svd``: one-sided Jacobi (Hestenes) on the columns of the taller side until their cosines are
  below ``eps``, sorted descending, and the left vectors from the Householder QR of the rotated
  columns, which completes them to a square factor for ``full_matrices``, which JAX takes only
  with ``subset_by_index`` absent or ``(0, min(m, n))``, so that subset keeps the square factors;
- ``schur``: ``dgees``: the matrix scaled into ``[smlnum, bignum]`` as ``dgees`` scales it, then
  ``dgehd2`` and ``dlahqr``'s Francis double-shift iteration with its scaled shifts, its deflation
  test with Ahues and Tisseur's criterion and its exceptional shifts, each 2x2 block standardized
  by ``dlanv2``, and the form scaled back;
- ``eig``: ``dgeev``: the real Schur form of the matrix scaled as for ``schur`` made complex
  triangular, its eigenvectors by ``ztrevc``'s back substitution, each divisor at least its
  eigenvalue's ``smin`` and the solution scaled as ``zlatrs`` scales it, mapped by the Schur
  vectors, each at 2-norm 1 with its largest component real, as ``dgeev`` normalizes them, and the
  eigenvalues scaled back.

Each reads real operands of binary32 or binary64, with batch axes. The iterations stop at a
convergence test or at a bound on their count, as LAPACK's do.

Overflow and underflow are guarded against as LAPACK guards against them, and further in the
reflectors:

- norms are scaled, as ``dnrm2`` and ``dlapy2`` scale them;
- a reflector's ``tau`` and ``v`` are formed from ratios of magnitude at most one, not from
  ``dlarfg``'s ``beta - alpha``, which overflows where ``|alpha| + |beta|`` is above the largest
  finite number;
- a reflector is applied as ``dlarf`` applies it. From the left (in ``geqrf``, ``geqp3`` and
  ``hessenberg``), each column whose largest magnitude is above the largest finite number divided
  by twice its length is scaled by a power of two and back, so that only an entry of the product
  can overflow. From the right (in ``hessenberg``) and in ``tridiagonal``'s rank-2 update it is
  applied unscaled, which overflows only where a row's or column's norm is above half the largest
  finite number;
- the Jacobi iterations form no square of an entry: their convergence tests compare norms of the
  matrix divided by its largest magnitude, or cosines, and their rotations are taken from ratios
  of entries;
- the Schur iteration runs on the matrix scaled when its largest magnitude is outside
  ``[smlnum, bignum]``, as ``dgees`` and ``dgeev`` scale it, with ``dlahqr``'s shifts and first
  columns divided by sums of magnitudes, as it divides them.

As in LAPACK, that scaling takes an entry below ``safmin * smlnum`` times the largest magnitude
(``2^-166`` in binary32, ``2^-1481`` in binary64) to a subnormal number or zero when it divides the
matrix, and the Schur forms and eigenvalues, like LAPACK's, are accurate relative to the matrix's
norm, not entry by entry.

The relations that the results satisfy are those of ``TorchLean.Tensor.Factorization.Decomposition``
(``IsQR``, ``IsGeqrf``, ``IsGeqp3``, ``IsLU``, ``IsSVD``, ``IsEigh``, ``IsRealSchur``, ``IsGehrd``,
``IsSytrd``, ``IsEig``) up to rounding; no theorem connects an imported program with them, and the
tests check them numerically, against JAX's results.

The importer's errors are read from ``torchlean.jaxpr`` when a primitive is imported, since that
module imports this one.
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

# The primitives that this module imports.
PRIMITIVES = ("qr", "geqrf", "geqp3", "lu", "svd", "eigh", "schur", "hessenberg", "tridiagonal",
              "eig")


# The bound on the sweeps of the Jacobi iterations; each converges quadratically, in about ten
# sweeps at the sizes of binary64.
_SWEEPS = 60


def _iterations(n: int) -> int:
    """The bound on the steps of the Francis iteration of an n x n matrix: dlahqr's 30 max(10, n)
    for each of its n eigenvalues."""
    return 30 * max(10, n) * max(n, 1)


def _batched(function, rank=2):
    """``function`` of matrices mapped over the leading axes of its operands."""
    def mapped(*operands):
        lead = operands[0].ndim - rank
        f = function
        for _ in range(lead):
            f = jax.vmap(f)
        return f(*operands)
    return mapped


def _grid(m, n):
    """The row and the column indices of an m x n matrix, as NumPy arrays that broadcast to it."""
    return np.arange(m)[:, None], np.arange(n)[None, :]


def _window(a, i, size):
    """The size x size block of the square a from row and column i on, for an i that may be
    traced, by one-hot selections from both sides (zero past the last row and column)."""
    select = (np.arange(size)[:, None] + i == np.arange(a.shape[0])).astype(a.dtype)
    return select @ a @ select.T


def _block(n, p, q, a, b, c, d):
    """The identity of order n with [a b; c d] at rows and columns p and q, which may be
    traced."""
    rows, columns = _grid(n, n)
    at = lambda i, j: (rows == i) & (columns == j)
    eye = np.eye(n, dtype=jnp.result_type(a, b, c, d))
    return jnp.where(at(p, p), a, jnp.where(at(p, q), b, jnp.where(at(q, p), c,
                                                                     jnp.where(at(q, q), d, eye))))


def _plane(n, p, q, c, s):
    """The identity of order n with [c s; -s c] at rows and columns p and q."""
    return _block(n, p, q, c, s, -s, c)


def _bounded(a):
    """a scaled as dgees and dgeev scale their operand when its largest magnitude anrm is
    positive and below smlnum = sqrt(safmin) / ulp, or above bignum = 1 / smlnum: a times
    smlnum / anrm or bignum / anrm, and the factor anrm / smlnum or anrm / bignum that scales
    their results back (one where a is not scaled)."""
    finfo = jnp.finfo(a.dtype)
    smlnum = np.sqrt(finfo.tiny) / finfo.eps
    bignum = 1 / smlnum
    anrm = jnp.max(jnp.abs(a), initial=0)
    small, large = (anrm > 0) & (anrm < smlnum), anrm > bignum
    target = jnp.where(small, smlnum, bignum)
    scaled = small | large
    return jnp.where(scaled, a * (target / anrm), a), jnp.where(scaled, anrm / target, 1)


def _norm(x, axis=None):
    """The 2-norm of x, or of each of its slices along axis, the entries divided by their largest
    magnitude before they are squared, as LAPACK's dnrm2 scales them."""
    big = jnp.max(jnp.abs(x), axis=axis, keepdims=True, initial=0)
    big = jnp.where(big != 0, big, 1)
    scaled = x / big
    return jnp.squeeze(big, axis) * jnp.sqrt(jnp.sum(scaled * scaled, axis=axis))


def _rescaled(*xs):
    """xs times the power of two 1 / safmin, safmin = tiny / eps, where their largest magnitude
    is below safmin, as dlarfg rescales a beta below safmin, and the factor (one otherwise): the
    products are exact, and every nonzero one is normal."""
    finfo = jnp.finfo(xs[0].dtype)
    safmin = finfo.tiny / finfo.eps
    big = jnp.max(jnp.stack([jnp.max(jnp.abs(x), initial=0) for x in xs]))
    scale = jnp.where(big < safmin, 1 / safmin, 1)
    return tuple(x * scale for x in xs), scale


def _reflector(alpha, x):
    """LAPACK's dlarfg: beta, tau and v with H [alpha; x] = [beta; 0] for
    H = I - tau [1; v] [1; v]^T. A zero x gives tau = 0 and v = x. The norms are scaled, x's by
    _norm and [alpha; x]'s by hypot (dnrm2 and dlapy2). dlarfg's tau = (beta - alpha) / beta and
    v = x / (alpha - beta) are formed as 1 - alpha / beta and -(x / beta) / tau, from ratios of
    magnitude at most one, since alpha and beta have opposite signs and beta - alpha overflows
    where |alpha| + |beta| is above the largest finite number. alpha and x are _rescaled first,
    and only beta is scaled back: a beta rounded to a subnormal number gives a tau and v whose
    reflector is not orthogonal."""
    (alpha, x), scale = _rescaled(alpha, x)
    xnorm = _norm(x)
    zero = xnorm == 0
    norm = jnp.hypot(alpha, xnorm)
    beta = jnp.where(zero, alpha, jnp.where(alpha >= 0, -norm, norm))
    divisor = jnp.where(zero, 1, beta)
    tau = jnp.where(zero, 0, 1 - alpha / divisor)
    return beta / scale, tau, jnp.where(zero, x, -(x / divisor) / jnp.where(zero, 1, tau))


def _applied(a, tau, w):
    """H a for the reflector H = I - tau w w^T, formed as dlarf forms it, a - tau w (w^T a), but
    with each column of a whose largest magnitude is above shrink times the largest finite number,
    shrink the largest power of two at most 1 / 2m, multiplied by shrink first and divided by it
    after: tau |w_i| |w^T c| is at most 2 ||c||, since tau w^T w = 2, so only an entry of H a
    itself overflows."""
    shrink = 2.0 ** -int(np.ceil(np.log2(2 * a.shape[0])))
    large = jnp.max(jnp.abs(a), axis=0, initial=0) > jnp.finfo(a.dtype).max * shrink
    scale = jnp.where(large, shrink, 1).astype(a.dtype)
    a = a * scale
    return (a - tau * jnp.outer(w, w @ a)) / scale


def _reflect(a, j, i):
    """The reflector of column j of a that zeroes it below row i (dlarfg on a[i:, j]): a with
    the reflector applied from the left to the columns after j, beta at a[i, j] and v below it,
    and tau."""
    m, n = a.shape
    rows, columns = _grid(m, n)
    rows = rows[:, 0]
    column = a[:, j]
    beta, tau, v = _reflector(column[i], jnp.where(rows > i, column, 0))
    w = v + (rows == i)
    a = jnp.where(columns > j, _applied(a, tau, w), a)
    stored = jnp.where(rows == i, beta, jnp.where(rows > i, v, column))
    return jnp.where(columns == j, stored[:, None], a), tau, w


def _geqrf(a):
    m, n = a.shape
    taus = []
    for j in range(min(m, n)):
        a, tau, _ = _reflect(a, j, j)
        taus.append(tau)
    return a, jnp.stack(taus) if taus else jnp.zeros((0,), a.dtype)


def _reflectors(packed, taus, shift, columns):
    """The first ``columns`` columns of the product of the reflectors that ``packed`` stores below
    its diagonal shifted down by ``shift`` rows, with factors ``taus``: JAX's
    ``householder_product`` of them, which the importer reads as ``householderProduct``."""
    m = packed.shape[0]
    if shift:
        packed = jnp.concatenate([jnp.zeros((m, shift), packed.dtype), packed[:, :-shift]], 1)
        taus = jnp.concatenate([jnp.zeros((shift,), taus.dtype), taus])
    width = packed.shape[1]
    packed = packed[:, :columns] if width >= columns else jnp.concatenate(
        [packed, jnp.zeros((m, columns - width), packed.dtype)], 1)
    return lax.linalg.householder_product(packed, taus)


def _hessenberg(a):
    n = a.shape[0]
    taus = []
    for j in range(n - 1):
        # dgehd2: the reflector from the left on the columns after j, then from the right on
        # every row.
        a, tau, w = _reflect(a, j, j + 1)
        a = a - tau * jnp.outer(a @ w, w)
        taus.append(tau)
    return a, jnp.stack(taus) if taus else jnp.zeros((0,), a.dtype)


def _tridiagonal(a, lower):
    n = a.shape[0]
    if not lower:
        # The upper triangle of a reversed in both axes is a lower triangle, reflected from the
        # last column, as dsytd2 does: reversing rows and columns maps one onto the other.
        packed, _, _, taus = _tridiagonal(a[::-1, ::-1], True)
        packed = jnp.where(np.triu(np.ones((n, n), bool)), packed[::-1, ::-1], a)
        return packed, jnp.diagonal(packed), jnp.diagonal(packed, 1), taus[::-1]
    rows, columns = _grid(n, n)
    rows = rows[:, 0]
    full = jnp.where(rows[:, None] >= columns, a, a.T)
    taus = []
    for i in range(n - 1):
        # dsytd2: the symmetric rank-2 update of the trailing block by the reflector of
        # column i below its subdiagonal.
        column = full[:, i]
        beta, tau, v = _reflector(column[i + 1], jnp.where(rows > i + 1, column, 0))
        w = v + (rows == i + 1)
        x = jnp.where(rows > i, tau * (full @ w), 0)
        y = x - (0.5 * tau * (x @ w)) * w
        full = full - jnp.outer(w, y) - jnp.outer(y, w)
        stored = jnp.where(rows == i + 1, beta, jnp.where(rows > i + 1, v, column))
        full = jnp.where(columns == i, stored[:, None], full)
        taus.append(tau)
    packed = jnp.where(rows[:, None] >= columns, full, a)
    return (packed, jnp.diagonal(packed), jnp.diagonal(packed, -1),
            jnp.stack(taus) if taus else jnp.zeros((0,), a.dtype))


def _swap(x, i, p):
    """x with its entries i and p along its last axis swapped, for p that may be traced."""
    index = np.arange(x.shape[-1])
    at_p = jnp.sum(jnp.where(index == p, x, 0), axis=-1, keepdims=True, dtype=x.dtype)
    return jnp.where(index == i, at_p, jnp.where(index == p, x[..., i:i + 1], x))


def _norms(a, i):
    """The 2-norms of the columns of a from row i on."""
    rows = np.arange(a.shape[0])[:, None] >= i
    return _norm(jnp.where(rows, a, 0), axis=0)


def _geqp3(a, jpvt):
    m, n = a.shape
    # dgeqp3: the columns whose jpvt entry is not zero are moved to the front in turn, each
    # swapped with the first column not yet fixed.
    order = jnp.arange(n, dtype=jnp.int32)
    fixed = jnp.zeros((), jnp.int32)
    for j in range(n):
        keep = jpvt[j] != 0
        target = jnp.where(keep, fixed, j)
        a, order = _swap(a, j, target), _swap(order, j, target)
        fixed = fixed + keep.astype(jnp.int32)
    taus = []
    vn1 = vn2 = _norms(a, 0)
    tol3z = jnp.sqrt(jnp.finfo(a.dtype).eps)
    columns = np.arange(n)
    for i in range(min(m, n)):
        # dlaqp2 on the free columns: norms computed afresh where the free columns start.
        fresh = _norms(a, i)
        vn1 = jnp.where(i == fixed, fresh, vn1)
        vn2 = jnp.where(i == fixed, fresh, vn2)
        free = i >= fixed
        p = jnp.where(free, jnp.argmax(jnp.where(columns >= i, vn1, -jnp.inf)), i)
        a, order, vn1, vn2 = (_swap(x, i, p) for x in (a, order, vn1, vn2))
        a, tau, _ = _reflect(a, i, i)
        # dlaqp2's downdating of the partial norms of the later free columns.
        later = (columns > i) & free & (vn1 != 0)
        ratio = jnp.abs(a[i]) / jnp.where(vn1 != 0, vn1, 1)
        temp = jnp.maximum(1 - ratio * ratio, 0)
        recompute = temp * (vn1 / jnp.where(vn2 != 0, vn2, 1)) ** 2 <= tol3z
        again = _norms(a, i + 1)
        vn1 = jnp.where(later, jnp.where(recompute, again, vn1 * jnp.sqrt(temp)), vn1)
        vn2 = jnp.where(later & recompute, again, vn2)
        taus.append(tau)
    taus = jnp.stack(taus) if taus else jnp.zeros((0,), a.dtype)
    return a, (order + 1).astype(jpvt.dtype), taus


def _lu(a):
    m, n = a.shape
    rows, columns = _grid(m, n)
    perm = jnp.arange(m, dtype=jnp.int32)
    pivots = []
    for k in range(min(m, n)):
        magnitude = jnp.where(rows[:, 0] >= k, jnp.abs(a[:, k]), -jnp.inf)
        i = jnp.argmax(magnitude).astype(jnp.int32)
        a, perm = _swap(a.T, k, i).T, _swap(perm, k, i)
        # The column below the pivot divided by it where it is not zero, then the trailing
        # rank-one update.
        x = a[k, k]
        column = jnp.where((rows[:, 0] > k) & (x != 0), a[:, k] / x, a[:, k])
        a = jnp.where(columns == k, column[:, None], a)
        a = a - jnp.where((rows > k) & (columns > k), column[:, None] * a[k], 0)
        pivots.append(i)
    pivots = jnp.stack(pivots) if pivots else jnp.zeros((0,), jnp.int32)
    return a, pivots, perm


def _rotation(app, aqq, apq):
    """Golub and Van Loan's sym.schur2: c and s with J^T [app apq; apq aqq] J diagonal for
    J = [c s; -s c]. tau = (aqq - app) / (2 apq) is formed from the halved diagonal entries, whose
    difference does not overflow where they are finite, and sqrt(1 + tau^2) by hypot; a tau that
    overflows, of an apq negligible beside the diagonal entries, gives t = 0 and the identity.
    The three entries are _rescaled first, since halving an odd multiple of the smallest
    subnormal number rounds it."""
    (app, aqq, apq), _ = _rescaled(app, aqq, apq)
    nonzero = apq != 0
    tau = (0.5 * aqq - 0.5 * app) / jnp.where(nonzero, apq, 1)
    t = jnp.where(tau >= 0, 1, -1) / (jnp.abs(tau) + jnp.hypot(1, tau))
    c = 1 / jnp.sqrt(1 + t * t)
    return jnp.where(nonzero, c, 1), jnp.where(nonzero, t * c, 0)


def _pairs(n):
    return [(p, q) for p in range(n - 1) for q in range(p + 1, n)]


def _jacobi(a, sweeps):
    """Cyclic Jacobi by rows on the symmetric a until the 2-norm of its off-diagonal part is below
    eps times a's, or after `sweeps` sweeps: the eigenvalues (unsorted) and eigenvectors. Both
    sides of the test are norms of entries divided by a's largest magnitude, at most n, so
    neither overflows where a's own norm does (the binary32 [[2^127, 2^127], [2^127, -2^127]],
    of norm 2^128); the norms are scaled (_norm) and the rotations taken from ratios of entries
    (_rotation), so the iteration runs on a itself and forms no square of an entry."""
    n = a.shape[0]
    eps = jnp.finfo(a.dtype).eps
    big = jnp.max(jnp.abs(a), initial=0)
    big = jnp.where(big != 0, big, 1)
    bound = eps * _norm(a / big)
    off = ~np.eye(n, dtype=bool)

    def sweep(state):
        a, v, count = state
        for p, q in _pairs(n):
            # a <- J^T a J with its entries at (p, q) and (q, p) zero, v <- v J.
            j = _plane(n, p, q, *_rotation(a[p, p], a[q, q], a[p, q]))
            zero = np.zeros((n, n), bool)
            zero[[p, q], [q, p]] = True
            a, v = jnp.where(zero, 0, j.T @ a @ j), v @ j
        return a, v, count + 1

    def going(state):
        a, _, count = state
        return (_norm(jnp.where(off, a, 0) / big) > bound) & (count < sweeps)

    a, v, _ = lax.while_loop(going, sweep, (a, jnp.eye(n, dtype=a.dtype), jnp.int32(0)))
    return jnp.diagonal(a), v


def _eigh(a, lower, sort_eigenvalues, subset_by_index, sweeps):
    n = a.shape[0]
    rows, columns = _grid(n, n)
    full = jnp.where(rows >= columns, a, a.T) if lower else jnp.where(rows <= columns, a, a.T)
    w, v = _jacobi(full, sweeps) if n > 1 else (jnp.diagonal(full), jnp.eye(n, dtype=a.dtype))
    # subset_by_index counts the eigenvalues in ascending order, sorted or not.
    if sort_eigenvalues or subset_by_index is not None:
        order = jnp.argsort(w)
        w, v = w[order], v[:, order]
    if subset_by_index is not None:
        lo, hi = subset_by_index
        w, v = w[lo:hi], v[:, lo:hi]
    return v, w


def _hestenes(b, sweeps):
    """One-sided Jacobi (Hestenes) on the columns of the tall b: b v and an orthogonal v with the
    cosines of the angles between the columns of b v below eps, or after `sweeps` sweeps. Each
    rotation diagonalizes the Gram matrix of a pair of columns divided by the product of their
    norms, [|bp| / |bq|, cos; cos, |bq| / |bp|], taken from the columns divided by their (scaled)
    norms, so no square or product of two entries of b is formed."""
    n = b.shape[1]
    eps = jnp.finfo(b.dtype).eps
    off = ~np.eye(n, dtype=bool)

    def units(b):
        # The columns of b divided by their norms, and those norms, one for a zero column.
        norms = _norm(b, axis=0)
        norms = jnp.where(norms != 0, norms, 1)
        return b / norms, norms

    def sweep(state):
        b, v, count = state
        for p, q in _pairs(n):
            u, norms = units(jnp.stack([b[:, p], b[:, q]], axis=1))
            ratios = norms[0] / norms[1], norms[1] / norms[0]
            j = _plane(n, p, q, *_rotation(*ratios, u[:, 0] @ u[:, 1]))
            b, v = b @ j, v @ j
        return b, v, count + 1

    def going(state):
        b, _, count = state
        u, _ = units(b)
        return jnp.any(off & (jnp.abs(u.T @ u) > eps)) & (count < sweeps)

    b, v, _ = lax.while_loop(going, sweep, (b, jnp.eye(n, dtype=b.dtype), jnp.int32(0)))
    return b, v


def _svd_tall(a, full_matrices, sweeps):
    m, n = a.shape
    b, v = _hestenes(a, sweeps) if n > 1 else (a, jnp.eye(n, dtype=a.dtype))
    order = jnp.argsort(-_norm(b, axis=0))
    b, v = b[:, order], v[:, order]
    # The Householder QR of b, whose columns are orthogonal: R is diagonal to roundoff, |R_jj|
    # the singular values, and Q an orthonormal basis that completes the left vectors.
    packed, taus = _geqrf(b)
    q = _reflectors(packed, taus, 0, m if full_matrices else n)
    diagonal = jnp.diagonal(packed)
    signs = jnp.where(diagonal < 0, -1, 1).astype(a.dtype)
    q = q * jnp.concatenate([signs, jnp.ones((q.shape[1] - n,), a.dtype)])
    return jnp.abs(diagonal), q, v.T


def _svd(a, full_matrices, compute_uv, subset_by_index, sweeps):
    m, n = a.shape
    if m >= n:
        s, u, vt = _svd_tall(a, full_matrices, sweeps)
    else:
        s, v, ut = _svd_tall(a.T, full_matrices, sweeps)
        u, vt = ut.T, v.T
    # JAX takes full_matrices only with the subset (0, min(m, n)), which keeps the full factors.
    if subset_by_index is not None and not full_matrices:
        lo, hi = subset_by_index
        s, u, vt = s[lo:hi], u[:, lo:hi], vt[lo:hi]
    return (s, u, vt) if compute_uv else (s,)


def _sign(x, y):
    """Fortran's SIGN(x, y): |x| with the sign of y (a zero y counts as positive)."""
    return jnp.where(y >= 0, jnp.abs(x), -jnp.abs(x))


def _lanv2(a, b, c, d):
    """LAPACK 3.12's dlanv2 without its rescaling loop, its norms by hypot (dlapy2): (cs, sn)
    with [a b; c d] = [cs -sn; sn cs] [aa bb; cc dd] [cs sn; -sn cs], cc = 0 or aa = dd and
    bb cc < 0, and whether dlanv2 finds the eigenvalues complex, the case in which it keeps
    cc."""
    one, zero = jnp.ones_like(a), jnp.zeros_like(a)
    eps = jnp.finfo(a.dtype).eps
    temp = a - d
    p = 0.5 * temp
    bcmax = jnp.maximum(jnp.abs(b), jnp.abs(c))
    bcmis = jnp.minimum(jnp.abs(b), jnp.abs(c)) * _sign(one, b) * _sign(one, c)
    scale = jnp.maximum(jnp.abs(p), bcmax)
    safe = jnp.where(scale != 0, scale, 1)
    z = (p / safe) * p + (bcmax / safe) * bcmis
    real = z >= 4 * eps
    # Real eigenvalues.
    zr = p + _sign(jnp.sqrt(scale) * jnp.sqrt(jnp.maximum(z, 0)), p)
    tau_r = jnp.hypot(c, zr)
    tau_r = jnp.where(tau_r != 0, tau_r, 1)
    cs_r, sn_r = zr / tau_r, c / tau_r
    # Complex or nearly equal real eigenvalues: equal diagonal entries.
    sigma = b + c
    tau = jnp.hypot(sigma, temp)
    tau = jnp.where(tau != 0, tau, 1)
    cs = jnp.sqrt(0.5 * (1 + jnp.abs(sigma) / tau))
    sn = -(p / (tau * cs)) * _sign(one, sigma)
    aa, bb = a * cs + b * sn, -a * sn + b * cs
    cc, dd = c * cs + d * sn, -c * sn + d * cs
    b2, c2 = bb * cs + dd * sn, -aa * sn + cc * cs
    swap_back = (c2 != 0) & (b2 == 0)
    same = (c2 != 0) & (b2 != 0) & (_sign(one, b2) == _sign(one, c2))
    sab, sac = jnp.sqrt(jnp.abs(b2)), jnp.sqrt(jnp.abs(c2))
    tau1 = 1 / jnp.sqrt(jnp.where(same, jnp.abs(b2 + c2), 1))
    cs1, sn1 = sab * tau1, sac * tau1
    cs_c = jnp.where(same, cs * cs1 - sn * sn1, jnp.where(swap_back, -sn, cs))
    sn_c = jnp.where(same, cs * sn1 + sn * cs1, jnp.where(swap_back, cs, sn))
    cs_g = jnp.where(real, cs_r, cs_c)
    sn_g = jnp.where(real, sn_r, sn_c)
    # The cases dlanv2 settles first.
    split = (temp == 0) & (_sign(one, b) != _sign(one, c))
    cs_g = jnp.where(split, one, cs_g)
    sn_g = jnp.where(split, zero, sn_g)
    cs_g = jnp.where(b == 0, zero, cs_g)
    sn_g = jnp.where(b == 0, one, sn_g)
    cs_g = jnp.where(c == 0, one, cs_g)
    sn_g = jnp.where(c == 0, zero, sn_g)
    opposite = (c2 != 0) & (b2 != 0) & (_sign(one, b2) != _sign(one, c2))
    complex_ = (b != 0) & (c != 0) & (split | (~real & opposite))
    return cs_g, sn_g, complex_


def _standardize(h, q, hi):
    """dlanv2's rotation of the block at rows and columns hi - 1 and hi, applied to h and q: the
    block's subdiagonal entry zero where dlanv2 finds its eigenvalues real, and its diagonal
    entries their mean where it finds them complex, as dlanv2 sets them. The Schur iteration runs
    on a matrix of largest magnitude at most bignum (_bounded), so the mean does not overflow."""
    n = h.shape[0]
    block = _window(h, hi - 1, 2)
    cs, sn, complex_ = _lanv2(block[0, 0], block[0, 1], block[1, 0], block[1, 1])
    r = _plane(n, hi - 1, hi, cs, -sn)
    h, q = r.T @ h @ r, q @ r
    block = _window(h, hi - 1, 2)
    rows, columns = _grid(n, n)
    diagonal = (rows == columns) & ((rows == hi - 1) | (rows == hi))
    h = jnp.where(complex_ & diagonal, 0.5 * (block[0, 0] + block[1, 1]), h)
    return jnp.where(~complex_ & (rows == hi) & (columns == hi - 1), 0, h), q


def _francis(h, q, lo, hi, its):
    """One Francis double-shift sweep on the window [lo, hi] of the Hessenberg h, a window of at
    least three rows, with dlahqr's shifts, exceptional at its 10 and 20. The shifts and the
    first column of (h - s1) (h - s2) are computed as dlahqr scales them, so that no product of
    two entries of h is formed."""
    n = h.shape[0]
    # The rows and columns lo to lo + 2 and hi - 2 to hi.
    low, high = _window(h, lo, 3), _window(h, hi - 2, 3)
    h11, h21, h12, h22 = high[1, 1], high[2, 1], high[1, 2], high[2, 2]
    s10 = jnp.abs(low[1, 0]) + jnp.abs(low[2, 1])
    s20 = jnp.abs(h21) + jnp.abs(high[1, 0])
    ex10, ex20 = its == 10, its == 20
    s_ex = jnp.where(ex10, s10, s20)
    base = jnp.where(ex10, low[0, 0], h22)
    exceptional = ex10 | ex20
    h11 = jnp.where(exceptional, 0.75 * s_ex + base, h11)
    h12 = jnp.where(exceptional, -0.4375 * s_ex, h12)
    h21 = jnp.where(exceptional, s_ex, h21)
    h22 = jnp.where(exceptional, h11, h22)
    # The shifts, the eigenvalues of [h11 h12; h21 h22] divided by s and scaled back: a
    # conjugate pair re +- i im, or twice the real one nearer h22.
    s = jnp.abs(h11) + jnp.abs(h12) + jnp.abs(h21) + jnp.abs(h22)
    safe = jnp.where(s != 0, s, 1)
    h11, h12, h21, h22 = h11 / safe, h12 / safe, h21 / safe, h22 / safe
    middle = 0.5 * (h11 + h22)
    det = (h11 - middle) * (h22 - middle) - h12 * h21
    root = jnp.sqrt(jnp.abs(det))
    nearer = jnp.where(jnp.abs(middle + root - h22) <= jnp.abs(middle - root - h22),
                       middle + root, middle - root)
    re = jnp.where(det >= 0, middle, nearer) * s
    im = jnp.where(det >= 0, root, 0) * s
    # The first column of (h - s1) (h - s2) for those shifts s1 and s2, divided by
    # |h00 - re| + |im| + |h10|.
    h00, h10 = low[0, 0], low[1, 0]
    s = jnp.abs(h00 - re) + jnp.abs(im) + jnp.abs(h10)
    safe = jnp.where(s != 0, s, 1)
    h10s = h10 / safe
    x0 = h10s * low[0, 1] + (h00 - re) * ((h00 - re) / safe) + im * (im / safe)
    y0 = h10s * (h00 + low[1, 1] - 2 * re)
    z0 = h10s * low[2, 1]
    index = np.arange(n)
    rows, columns = _grid(n, n)
    for k in range(n - 1):
        active = (k >= lo) & (k <= hi - 1)
        first = k == lo
        x, y, z = x0, y0, z0
        if k > 0:
            x = jnp.where(first, x0, h[k, k - 1])
            y = jnp.where(first, y0, h[k + 1, k - 1])
            z = jnp.where(first, z0, h[k + 2, k - 1] if k + 2 < n else 0)
        beta, tau, v = _reflector(x, jnp.stack([y, jnp.where(k == hi - 1, 0, z)]))
        tau = jnp.where(active, tau, 0)
        w = jnp.where(index == k, 1, jnp.where(index == k + 1, v[0],
                                               jnp.where(index == k + 2, v[1], 0)))
        h = h - tau * jnp.outer(w, w @ h)
        h = h - tau * jnp.outer(h @ w, w)
        q = q - tau * jnp.outer(q @ w, w)
        if k > 0:
            chased = active & ~first
            h = jnp.where(chased & (columns == k - 1) & (rows >= k) & (rows <= k + 2),
                          jnp.where(rows == k, beta, 0), h)
    return h, q


def _scaled_schur(a, iterations):
    """dgees's real Schur form t and Schur vectors q of a scaled by _bounded, and the factor that
    scales t back: q t q^T is a times the reciprocal of that factor."""
    n = a.shape[0]
    a, back = _bounded(a)
    packed, taus = _hessenberg(a)
    h = jnp.triu(packed, -1)
    q = _reflectors(packed, taus, 1, n)
    if n < 2:
        return h, q, back
    eps, tiny = jnp.finfo(a.dtype).eps, jnp.finfo(a.dtype).tiny
    smlnum = tiny * (n / eps)
    rows, columns = _grid(n, n)

    def window(h, hi):
        # The last row k from hi back whose subdiagonal entry h[k, k - 1] dlahqr's test finds
        # negligible, or 0: below smlnum, or below eps times the diagonal entries beside it
        # (their neighbours where both are zero) and, by Ahues and Tisseur's criterion, with
        # its product with h[k - 1, k] negligible against the block's diagonal ones.
        sub, above = jnp.abs(jnp.diagonal(h, -1)), jnp.abs(jnp.diagonal(h, 1))
        diagonal = jnp.diagonal(h)
        before, after = diagonal[:-1], diagonal[1:]
        tst = jnp.abs(before) + jnp.abs(after)
        zero = jnp.zeros((1,), h.dtype)
        neighbours = jnp.concatenate([zero, sub[:-1]]) + jnp.concatenate([sub[1:], zero])
        tst = jnp.where(tst == 0, neighbours, tst)
        ab, ba = jnp.maximum(sub, above), jnp.minimum(sub, above)
        aa = jnp.maximum(jnp.abs(after), jnp.abs(before - after))
        bb = jnp.minimum(jnp.abs(after), jnp.abs(before - after))
        s = aa + ab
        product = ba * (ab / s) <= jnp.maximum(smlnum, eps * (bb * (aa / s)))
        small = (sub <= smlnum) | ((sub <= eps * tst) & product)
        index = np.arange(1, n)
        return jnp.max(jnp.where(small & (index <= hi), index, 0))

    def step(state):
        h, q, hi, its, count = state
        lo = window(h, hi)
        h = jnp.where((rows == lo) & (columns == lo - 1), 0, h)
        one, two = lo == hi, lo == hi - 1
        hs, qs = _standardize(h, q, jnp.maximum(hi, 1))
        hf, qf = _francis(h, q, lo, hi, its) if n > 2 else (h, q)
        h = jnp.where(one, h, jnp.where(two, hs, hf))
        q = jnp.where(one, q, jnp.where(two, qs, qf))
        hi = jnp.where(one, hi - 1, jnp.where(two, hi - 2, hi))
        its = jnp.where(one | two, 0, its + 1)
        return h, q, hi, its, count + 1

    def going(state):
        _, _, hi, _, count = state
        return (hi >= 0) & (count < iterations)

    h, q, _, _, _ = lax.while_loop(going, step, (h, q, jnp.int32(n - 1), jnp.int32(0),
                                                 jnp.int32(0)))
    return jnp.triu(h, -1), q, back


def _schur(a, compute_schur_vectors, iterations):
    """dgees: the Schur form of _scaled_schur scaled back, and where that takes the entry above
    the diagonal of a 2x2 block to zero but not the one below, the block's rows and columns and
    its Schur vectors swapped, which makes it upper triangular, as dgees swaps them."""
    n = a.shape[0]
    if n == 0:
        # An order-zero matrix is its own Schur form and Schur vectors.
        return (a, a) if compute_schur_vectors else (a,)
    t, q, back = _scaled_schur(a, iterations)
    unscaled = t * back
    for i in range(n - 1):
        order = np.arange(n)
        order[[i, i + 1]] = i + 1, i
        swap = (t[i + 1, i] != 0) & (unscaled[i, i + 1] == 0) & (unscaled[i + 1, i] != 0)
        unscaled = jnp.where(swap, unscaled[order][:, order], unscaled)
        q = jnp.where(swap, q[:, order], q)
    return (unscaled, q) if compute_schur_vectors else (unscaled,)


def _product(a, b):
    """The product of complex matrices held as pairs of real ones, their real and imaginary
    parts."""
    (ar, ai), (br, bi) = a, b
    return ar @ br - ai @ bi, ar @ bi + ai @ br


def _complex_triangular(t, q):
    """The real Schur form t, its 2x2 blocks standardized, and q made complex upper triangular
    and unitary, as pairs of real matrices: each block [a b; c a] with c != 0 rotated by the
    unitary G = [g0 i g1; i g1 g0] whose first column [sqrt|b| sgn(b), i sqrt|c|] /
    sqrt(|b| + |c|) is an eigenvector of it, t <- G^H t G and q <- q G."""
    n = t.shape[0]
    zero = jnp.zeros_like(t)
    tc, qc = (t, zero), (q, zero)
    rows, columns = _grid(n, n)
    for i in range(1, n):
        b, c = t[i - 1, i], t[i, i - 1]
        block = c != 0
        norm = jnp.sqrt(jnp.where(block, jnp.abs(b) + jnp.abs(c), 1))
        g0 = jnp.where(block, _sign(jnp.sqrt(jnp.abs(b)), b) / norm, 1)
        g1 = jnp.where(block, jnp.sqrt(jnp.abs(c)) / norm, 0)
        g = (_plane(n, i - 1, i, g0, jnp.zeros_like(g0)),
             jnp.where(((rows == i - 1) & (columns == i)) | ((rows == i) & (columns == i - 1)),
                       g1, 0))
        tc = _product((g[0], -g[1]), _product(tc, g))
        qc = _product(qc, g)
        below = block & (rows == i) & (columns == i - 1)
        tc = tuple(jnp.where(below, 0, part) for part in tc)
    return tc, qc


def _normalized(v):
    """The columns of the complex v, a pair of real matrices, at 2-norm 1 with their
    largest-modulus component real and positive."""
    vr, vi = v
    norms = _norm(jnp.hypot(vr, vi), axis=0)
    norms = jnp.where(norms != 0, norms, 1)
    vr, vi = vr / norms, vi / norms
    top = np.arange(vr.shape[0])[:, None] == jnp.argmax(jnp.hypot(vr, vi), axis=0)
    tr, ti = jnp.sum(jnp.where(top, vr, 0), axis=0), jnp.sum(jnp.where(top, vi, 0), axis=0)
    size = jnp.hypot(tr, ti)
    pr, pi = jnp.where(size != 0, tr / size, 1), jnp.where(size != 0, -ti / size, 0)
    return lax.complex(vr * pr - vi * pi, vr * pi + vi * pr)


def _triangular_vectors(t):
    """Eigenvectors x of the complex upper triangular t, both pairs of real matrices, each
    column a positive multiple of the one with x[k, k] = 1 for eigenvalue t[k, k], by back
    substitution a row at a time: x[j, k] = -(t[j, j+1:] x[j+1:, k]) / d for k > j, the divisor
    d = t[j, j] - t[k, k] replaced by smin = max(eps (|re t[k, k]| + |im t[k, k]|), tiny n / eps)
    where |re d| + |im d| is below it, as ztrevc takes it, and column k scaled before row j, as
    zlatrs scales its solution, where its largest magnitude m of a real or imaginary part is above
    bound = max / 8 min(1, |d|) / (2 n max(1, |t[j, j+1:]|)), |d| and |t[j, j+1:]| the largest
    such magnitudes too, down to that bound, so that neither the sum nor the quotient overflows,
    and at the end where m is above max / (16 n), so that the eigenvectors' products with a
    unitary matrix do not overflow."""
    tr, ti = t
    n = tr.shape[0]
    finfo = jnp.finfo(tr.dtype)
    eps, tiny, top = finfo.eps, finfo.tiny, finfo.max / 8
    smin = jnp.maximum(eps * jnp.abs(jnp.diagonal(tr)) + eps * jnp.abs(jnp.diagonal(ti)),
                       tiny * (n / eps))
    index = np.arange(n)

    def scaled(x, bound, active):
        # The columns in active whose largest magnitude m is above bound, times bound / m.
        m = jnp.max(jnp.maximum(jnp.abs(x[0]), jnp.abs(x[1])), axis=0)
        large = active & (m > bound)
        m = jnp.where(large, m, 1)
        return tuple(jnp.where(large, part / m * bound, part) for part in x)

    xr, xi = jnp.eye(n, dtype=tr.dtype), jnp.zeros_like(tr)
    for j in reversed(range(n - 1)):
        dr, di = tr[j, j] - jnp.diagonal(tr), ti[j, j] - jnp.diagonal(ti)
        small = jnp.abs(dr) + jnp.abs(di) < smin
        dr, di = jnp.where(small, smin, dr), jnp.where(small, 0, di)
        big = jnp.maximum(jnp.abs(dr), jnp.abs(di))
        row = tuple(jnp.where(index > j, part[j], 0)[None] for part in (tr, ti))
        largest = jnp.maximum(jnp.max(jnp.maximum(jnp.abs(row[0]), jnp.abs(row[1]))), 1)
        xr, xi = scaled((xr, xi), top / largest * jnp.minimum(big, 1) / (2 * n), index > j)
        nr, ni = _product(row, (xr, xi))
        # The quotient by d divided by max(|re d|, |im d|), so that its squared modulus neither
        # overflows nor underflows.
        dr, di = dr / big, di / big
        scale = (dr * dr + di * di) * big
        write = (index == j)[:, None] & (index > j)
        xr = jnp.where(write, -(nr * dr + ni * di) / scale, xr)
        xi = jnp.where(write, -(ni * dr - nr * di) / scale, xi)
    return scaled((xr, xi), top / (2 * n), True)


def _eig(a, left, right, iterations):
    if a.shape[0] == 0:
        # An order-zero matrix has no eigenvalues and no eigenvectors.
        empty = lax.complex(a, a)
        return (jnp.diagonal(empty),) + (empty,) * (left + right)
    # The eigenvectors of the scaled Schur form, which are a's, and its eigenvalues scaled back,
    # as dgeev takes them.
    t, q, back = _scaled_schur(a, iterations)
    tc, qc = _complex_triangular(t, q)
    outputs = [lax.complex(jnp.diagonal(tc[0]) * back, jnp.diagonal(tc[1]) * back)]
    if left:
        # u^H a = w u^H: tc^H y = conj(w) y for the lower triangular tc^H, whose reversal in
        # both axes is upper triangular.
        yr, yi = _triangular_vectors((tc[0].T[::-1, ::-1], -tc[1].T[::-1, ::-1]))
        outputs.append(_normalized(_product(qc, (yr[::-1, ::-1], yi[::-1, ::-1]))))
    if right:
        outputs.append(_normalized(_product(qc, _triangular_vectors(tc))))
    return tuple(outputs)


def lowering(equation: Any) -> Callable[..., Any]:
    """The function of the factorization ``equation``'s operands that the importer reads it as,
    giving its results in order."""
    from jax._src.lax import linalg

    from .jaxpr import Unsupported

    name, params = equation.primitive.name, equation.params
    for atom in equation.invars[:1]:
        if jnp.dtype(atom.aval.dtype).name not in ("float32", "float64"):
            raise Unsupported(f"{name}: only binary32 and binary64 matrices are factorized")
    if name == "qr":
        return lambda a: tuple(linalg._qr_lowering(
            a, pivoting=params["pivoting"], full_matrices=params["full_matrices"],
            use_magma=params["use_magma"]))
    if name == "lu":
        return _batched(_lu)
    if name == "geqrf":
        return _batched(_geqrf)
    if name == "geqp3":
        return _batched(_geqp3)
    if name == "hessenberg":
        return _batched(_hessenberg)
    if name == "tridiagonal":
        return _batched(lambda a: _tridiagonal(a, params["lower"]))
    if name == "eigh":
        return _batched(lambda a: _eigh(a, params["lower"], params["sort_eigenvalues"],
                                        params["subset_by_index"], _SWEEPS))
    if name == "svd":
        return _batched(lambda a: _svd(a, params["full_matrices"], params["compute_uv"],
                                       params["subset_by_index"], _SWEEPS))
    if name == "schur":
        if params["sort_eig_vals"] or params["select_callable"] is not None:
            raise Unsupported("schur: a sorted Schur form is not imported")
        return _batched(lambda a: _schur(a, params["compute_schur_vectors"],
                                         _iterations(a.shape[-1])))
    if name == "eig":
        return _batched(lambda a: _eig(a, params["compute_left_eigenvectors"],
                                       params["compute_right_eigenvectors"],
                                       _iterations(a.shape[-1])))
    raise Unsupported(f"{name}: not a factorization")
