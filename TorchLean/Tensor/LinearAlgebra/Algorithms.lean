/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Logic.Function.Iterate
public import TorchLean.Tensor.AdjacentSwap
public import TorchLean.Tensor.Contract
public import TorchLean.Tensor.Factorization
public import TorchLean.Tensor.Layers.Normalization.RMSNorm

/-!
# Tensor Numerical Algorithms

Reference implementations for the classical model specifications and for runtime code such as PPO
advantage normalization: determinants and inverses (`Tensor.det`, `inv?`), power iteration
(`powerIteration`), the Euclidean norm and distance (`l2Norm`, `dist`) and two
normalizations (`normalizeL2`, `normalizeZscore`) of a tensor of any shape, which read its entries
in row-major order as one vector.

The cofactor determinant and inverse, Gaussian elimination without pivoting and back substitution
are written once, as programs on the entries of a matrix over the scalar operations of a monad
(`Factorization.ScalarOps`). `Tensor.det` and `Tensor.inv?` run them with the scalar's own
arithmetic (`ScalarOps.pure`), and `GMM.scores` records them on a tape (`GMM.entryOps`), where
their gradients come from the registered operators.

The definitions put mathematical clarity and shape safety (through `TorchLean.Tensor`) ahead of
speed. `Tensor.det` uses Laplace expansion, which costs exponential time, so it is meant for
small matrices (for example, 2 x 2 or 3 x 3) and for reference code in proofs. For large-scale
linear algebra, use the runtime layer and its array-backed kernels.
-/

@[expose] public section


open FloatLib.Numerics (MathFunctions)

namespace TorchLean.Factorization

/-- The scalar operations of a program on the entries of a matrix, in the monad `m` on the
scalars `R`. `ScalarOps.pure` is the scalar's own arithmetic; `GMM.entryOps` records each one on
a tape as a registered operator. -/
structure ScalarOps (m : Type → Type) (R : Type) where
  /-- The constant zero. -/
  zero : m R
  /-- The constant one. -/
  one : m R
  /-- Addition. -/
  add : R → R → m R
  /-- Subtraction. -/
  sub : R → R → m R
  /-- Multiplication. -/
  mul : R → R → m R
  /-- Division. -/
  div : R → R → m R
  /-- Negation. -/
  neg : R → m R

/-- The scalar's own arithmetic. -/
def ScalarOps.pure {α : Type} [Context α] : ScalarOps Id α :=
  ⟨Pure.pure 0, Pure.pure 1, fun x y => Pure.pure (x + y), fun x y => Pure.pure (x - y),
    fun x y => Pure.pure (x * y), fun x y => Pure.pure (x / y), fun x => Pure.pure (-x)⟩

variable {m : Type → Type} [Monad m] {R : Type} (ops : ScalarOps m R)

/-- The determinant of the `n × n` matrix with entries `a i j`, by cofactor (Laplace) expansion
along the first row, with the cases `n = 0, 1, 2` written out: from zero, entry `a 0 j` times the
determinant of its minor is added where `j` is even and subtracted where it is odd, `j` from `0`.
-/
def determinant : (n : Nat) → (Fin n → Fin n → R) → m R
  | 0, _ => ops.one
  | 1, a => pure (a 0 0)
  | 2, a => do
    let diagonal ← ops.mul (a 0 0) (a 1 1)
    let antidiagonal ← ops.mul (a 0 1) (a 1 0)
    ops.sub diagonal antidiagonal
  | n + 3, a => do
    (List.finRange (n + 3)).foldlM (init := ← ops.zero) fun total j => do
      let minor ← determinant (n + 2) fun r c => a r.succ (j.succAbove c)
      let term ← ops.mul (a 0 j) minor
      if j.val % 2 = 0 then ops.add total term else ops.sub total term

/-- Entry `(i, j)` of the inverse of the square matrix with entries `a`, given its determinant
`det`, by the adjugate: the `determinant` of the minor without row `j` and column `i`, negated
(`neg`) where `i + j` is odd, divided by `det`. The reciprocal of `det`, which can leave the range
where the inverse does not, is not formed. -/
def inverseEntry : {n : Nat} → (Fin n → Fin n → R) → R → Fin n → Fin n → m R
  | 0, _, _, i, _ => i.elim0
  | n + 1, a, det, i, j => do
    let minor ← determinant ops n fun r c => a (j.succAbove r) (i.succAbove c)
    let cofactor ← if (i.val + j.val) % 2 = 0 then pure minor else ops.neg minor
    ops.div cofactor det

/-- The rows of the inverse of the `n × n` matrix with entries `a`, given its determinant `det`:
`inverseEntry` at each row and column, in row-major order. -/
def inverseEntries (n : Nat) (a : Fin n → Fin n → R) (det : R) : m (Array (Array R)) :=
  (List.finRange n).toArray.mapM fun i =>
    (List.finRange n).toArray.mapM fun j => inverseEntry ops a det i j

/-- Gaussian elimination without pivoting on the first `n` columns of `rows`, a matrix given as an
array of rows of entries, with `zero` read for a missing entry. Step `k`, for `k` from `0` to
`n - 1`, divides entry `k` of each row `i > k` by the pivot, entry `k` of row `k` (`div`), keeps
that multiplier as entry `k` of row `i`, and subtracts the multiplier times row `k` from the
entries of row `i` after column `k` (`mul`, `sub`), the columns after `n` included.

For an `n × n` matrix `A = L U` the result holds `U` on and above the diagonal, the pivots on the
diagonal, and below it the multipliers, the entries of `L` under its unit diagonal, as LAPACK's
`getrf` stores them without its row interchanges. Columns after `n` come out multiplied by `L⁻¹`.
The pivots keep the scale of the entries where the determinant, their product, can leave the
range of a floating-point backend. -/
def eliminate (n : Nat) (zero : R) (rows : Array (Array R)) : m (Array (Array R)) :=
  (List.range n).foldlM (init := rows) fun rows k => do
    let pivotRow := rows.getD k #[]
    rows.mapIdxM fun i row => do
      if k < i then
        let multiplier ← ops.div (row.getD k zero) (pivotRow.getD k zero)
        row.mapIdxM fun j entry => do
          if j = k then pure multiplier
          else if k < j then ops.sub entry (← ops.mul multiplier (pivotRow.getD j zero))
          else pure entry
      else pure row

/-- Back substitution on the result of `eliminate`: the solution `u` of `U u = y`, with `U` the
upper triangle of the first `n` columns of `rows` and `y` column `n`, with `zero` read for a missing
entry. From the last row up, `u_i` is `y_i` minus `U_ij u_j` for `j` from `i + 1` to `n - 1` in
that order (`mul`, `sub`), divided by the pivot `U_ii` (`div`). Over exact reals it solves every
system whose pivots are nonzero, of either sign. -/
def backSubstitute (n : Nat) (zero : R) (rows : Array (Array R)) : m (Array R) :=
  List.toArray <$> (List.range n).reverse.foldlM (init := ([] : List R)) fun later i => do
    let row := rows.getD i #[]
    let residual ← ((row.extract (i + 1) n).toList.zip later).foldlM (init := row.getD n zero)
      fun residual (entry, value) => do ops.sub residual (← ops.mul entry value)
    pure ((← ops.div residual (row.getD i zero)) :: later)

end TorchLean.Factorization

namespace TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/--
The determinant of a square matrix, `Factorization.determinant` on its entries with the scalar's
own arithmetic: cofactor (Laplace) expansion along the first row, with the cases `n = 0, 1, 2`
written out. The expansion takes exponential time, so it is meant for very small `n` and for
reference code in proofs.
-/
protected def det {n : Nat} (A : Tensor α [n, n]) : Tensor α .scalar :=
  Tensor.scalar (Id.run (Factorization.determinant .pure n (get2 A)))

/--
Matrix inverse by the adjugate formula, or `none` when the backend comparison `det == 0` succeeds.
Entry `(i, j)` is `Factorization.inverseEntry` with the scalar's own arithmetic: the cofactor of
`(j, i)` divided by the determinant. The reciprocal of the determinant is not formed, since it can
leave the range where the inverse does not: in binary64 `2^-530 I₂` has the determinant `2^-1060`,
whose reciprocal is `+∞`, and the inverse `2^530 I₂`.

No conditioning or finiteness check is made, so on a floating-point backend a near-zero or NaN
determinant, or a cofactor out of range, can give nonfinite entries. PyTorch analogue:
`torch.linalg.inv`, with failure returned as `none`.
-/
def inv? {n : Nat}
  (matrix : Tensor α [n, n]) :
  Option (Tensor α [n, n]) :=
  let det := Tensor.item (Tensor.det matrix)
  if det == 0 then
    none
  else
    some (Tensor.ofCoordFn fun (i, j, _) =>
      Id.run (Factorization.inverseEntry .pure (get2 matrix) det i j))

/--
Approximate the leading eigenpair with `iterations` steps of power iteration from `initial`,
returning the dot product `v · (matrix v)` and the final iterate `v`.

Each step divides `matrix v` by its largest magnitude (`Tensor.maxAbs`), so in floating point no
square overflows, and then by the norm of the result (`Factorization.normFn`). It keeps the last
iterate when `matrix v` is zero or has a NaN or infinite entry, and in finite precision the
normalized vector need not have unit norm. The scalar is the Rayleigh quotient when `v` does have
unit norm. Convergence to a dominant eigenvector needs spectral assumptions on `matrix` and a
suitable initial vector.

The default `initial` is the normalized all-ones vector, every entry `√(1/n)` with `1/n` rounded
once (`Algebraic.divNat`), so it is in range where `√n` is not: in the configured format with
exponent width 3 and fraction width 8, whose largest finite value is `15.96875`, its entries are
`1/16` at `n = 256`. From `n = 2048` on that format rounds `1/n` to zero, and the default is the
zero vector, which every step keeps. A supplied tensor is used as is, so callers keep their own
initialization and normalization convention.
-/
def powerIteration {n : Nat}
    (matrix : Tensor α [n, n]) (iterations : Nat)
    (initial : Tensor α [n] :=
      Tensor.scale (Tensor.ones [n]) (MathFunctions.sqrt (Algebraic.divNat 1 n))) :
    α × Tensor α [n] :=
  -- Retain the last iterate when the largest magnitude or the norm is not positive.
  let step (v : Tensor α [n]) : Tensor α [n] :=
    let next := Tensor.contract matrix v _ _ [n] .matvec
    let scale := Tensor.maxAbs next
    if scale > 0 then
      let scaled := Tensor.map (fun value => value / scale) next
      let norm := Factorization.normFn scaled.getScalar
      if norm > 0 then Tensor.map (fun value => value / norm) scaled else v
    else v
  let direction := step^[iterations] initial
  (dot direction (Tensor.contract matrix direction _ _ [n] .matvec), direction)


-- The Euclidean norm and distance, used by the k-nearest-neighbor specification and the empirical
-- robustness ratios.

/--
Euclidean (L2) norm of a tensor of any shape, the square root of the sum of the squares of its
entries. PyTorch analogue: `torch.linalg.vector_norm(t)`.

It is the scaled norm `Factorization.normFn` of the entries in row-major order: they are divided by
their largest magnitude before squaring, and the scale comes back after the square root, so a finite
norm does not overflow or lose its significant bits merely because the squares do: at `Float`,
`[1e300, 1e300]` and `[1.6e-162, 1.6e-162]` give `√2` times their entry. A NaN entry gives NaN, an
infinite entry and no NaN `+∞`, the zero tensor zero, and a norm above the format's range `+∞`,
except where the sum of the scaled squares overflows a narrow format and `normFn` folds `hypot`
instead: in the configured format with exponent width 3 and fraction width 8, 256 ones give
`245/16`, where the norm `16` is above the range. Over `ℝ`, `Tensor.l2Norm_real` states that it is
`‖t‖`.
-/
def l2Norm {s : Shape} (t : Tensor α s) : α :=
  Factorization.normFn fun i : Fin s.size => t.getFlat i

/--
Euclidean (L2) distance `l2Norm (x - y)` between two tensors of the same shape, their entries read
in row-major order.

PyTorch analogue: `torch.linalg.vector_norm(x - y)` or `torch.cdist` (batched). In binary64 from
the origin `[1.6e-162, 1.6e-162]` is at `2.26e-162` and `[2.8e-162, 0]` at `2.8e-162`, where the
square root of the sum of squares, `2^-1073` for both, gives both `3.14e-162`. An overflowing
subtraction gives an infinite distance, a NaN difference a NaN distance, and coincident inputs `0`.
-/
protected def dist {s : Shape} (x y : Tensor α s) : α :=
  l2Norm (x - y)

/--
L2 normalization of a tensor of any shape with an additive regularizer under the square root:
every entry is divided by `sqrt (sumᵢ x[i] ^ 2 + regularizer)` over all its entries, with the mean
square in place of the sum when `mean := true`. It is `Normalization.rmsFibers` over every axis:
the squares are summed in row-major order, and the mean divides their sum by the number of entries
in one `Algebraic.divNat`, so that number is not cast to the scalar. In binary16 at a zero
regularizer, `65536` entries of which one is `1` and the others zero have the mean square `2^-16`,
and the `1` normalizes to `256`.

The entries are divided by a shared scale, `maximum (maxAbs x) (sqrt |regularizer|)` (IEEE
maximum), before squaring and the regularizer by the square of that scale, so for a nonzero finite
scale every scaled entry has magnitude at most one. The scale is detached: its value cancels from
the real function, so it contributes no derivative and no max-selection kink.

Safe scaling of sums of squares is classical (see Edward Anderson (2017), "Algorithm 978: Safe
Scaling in the Level 1 BLAS", ACM Transactions on Mathematical Software 44(1), 1-28,
[doi:10.1145/3061665](https://doi.org/10.1145/3061665)), and here the regularizer is scaled too,
to preserve the epsilon-bearing formula. Finite output is not guaranteed in every format: the
reduction or a gradient can exceed that format's range.

There is no zero-norm branch, so callers choose a regularizer that makes the denominator meaningful
for their scalar type. Several attention and recurrent architectures normalize this way, and the
exact regularizer is part of their model specification.
-/
def normalizeL2 {s : Shape}
    (x : Tensor α s) (regularizer : α) (mean : Bool := false) :
    Tensor α s :=
  (Normalization.rmsFibers x (List.finRange s.rank) regularizer (mean := mean)).1

/--
Z-score normalization of a tensor of any shape: subtract the mean of all its entries and divide by
their population standard deviation.

An empty input (`s.size = 0`) is returned as it is. Otherwise the mean is `Algebraic.divNat` of the
sum. The centered tensor is divided by its gradient-stopped largest magnitude (`Tensor.maxAbs`)
before squaring, so no square overflows, and the scaled tensor over its standard deviation is the
z-score. The standard deviation is the root of the sum of the scaled squares divided once by
`s.size` (`Algebraic.divNat`). Where that sum is infinite, it is the root of the running mean
`m + (v² - m) / k` of the squares at the `k`-th entry, whose terms are at most one: in the
configured format with exponent width 3 and fraction width 8, whose largest finite value is
`15.96875`, 256 entries alternating `1` and `-1` have an infinite sum of squares and the standard
deviation `1`.
That format rounds an increment of magnitude at most `2^-11` to zero, so past the 2048th entry the
mean stops moving: 2048 zeros followed by 2048 entries alternating `1` and `-1` have the standard
deviation `0`, so their z-scores are NaN and infinite. When that magnitude is not positive, as when
every centered entry is zero or one is NaN, the mean-centered tensor is returned. The sum of the
entries and the centering can overflow. We divide by `s.size`, as `torch.std(x, correction=0)` does,
where the `torch.std` default (PyTorch 2.8 docs) is Bessel's `correction=1`: `[1, 2, 3]` maps to
`[-1.2247, 0, 1.2247]` here and to `[-1, 0, 1]` under `(x - x.mean()) / x.std()`.
-/
def normalizeZscore {s : Shape} (x : Tensor α s) :
  Tensor α s :=
  if s.size = 0 then
    x
  else
    let mean := Algebraic.divNat (Tensor.sum x) s.size
    let centered := Tensor.map (fun value => value - mean) x
    let scale := Context.detach (Tensor.maxAbs centered)
    if scale > 0 then
      let scaled := Tensor.map (fun value => value / scale) centered
      let squares := Tensor.sum (Tensor.square scaled)
      let std :=
        if Algebraic.isInf squares then
          MathFunctions.sqrt <| (List.finRange s.size).foldl (fun mean i =>
            let v := scaled.getFlat i
            mean + Algebraic.divNat (v * v - mean) (i.val + 1)) 0
        else MathFunctions.sqrt (Algebraic.divNat squares s.size)
      Tensor.map (fun value => value / std) scaled
    else
      centered

end TorchLean.Tensor
