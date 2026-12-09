import VersoManual
import TorchLean.Tensor.Factorization.Correctness
import TorchLean.Tensor.Factorization.Orthonormal
import TorchLean.Tensor.Factorization.Reconstruction
import TorchLean.Tensor.Einops.Elab.Einsum
import TorchLean.Tensor.Einops.Elab.Pack
import TorchLean.Tensor.Literal
import TorchLean.Tensor.Einops.Elab.Transform
import TorchLean.Tensor.Tactic.Einops.Report
import TorchLean.Tensor.LinearAlgebra
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.Tensor.Constructors

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

-- The executable tensor API, the two predicates, and the Gram-Schmidt proof layer live in three
-- namespaces. Opening them keeps each displayed `#check` on a line Verso's narrow code column can
-- hold, and makes the printed signatures read the way a caller writes them.
open TorchLean
open Factorization
open Tensor

-- Several signatures below print wider than this file's 100-column limit, so their `leanOutput`
-- blocks ask for `whitespace := lax` and are wrapped in the source. The rendered page still shows
-- each message exactly as Lean printed it.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: the Cholesky and QR factorizations and the checks of their results. -/

#doc (Manual) "Cholesky and QR" =>
%%%
tag := "factorizations-cholesky-qr"
file := "Cholesky-and-QR"
%%%

This page covers two matrix factorizations used throughout statistics and machine learning: the
Cholesky factorization of a symmetric matrix, the basis of Gaussian-process and kernel ridge
regression solves, and the QR factorization by classical Gram-Schmidt, the basis of least squares
and orthogonal projections. For each we give the algorithm, the algebraic property a correct result
must satisfy, the hypotheses under which TorchLean proves that its implementation has that
property, and what is known about its floating-point execution.

Shape checking alone does not establish correctness here. A factorization routine can return
arrays of the right sizes and still fail its algebraic requirements: a Cholesky factor with entries
above the diagonal, a QR result that reconstructs the input with a non-orthogonal `Q`, or a zero
pivot hidden behind a NaN. Each factorization therefore has two parts:

- a public executable operation, `Tensor.cholesky` or `Tensor.qr`, that computes tensors of a fixed
  shape
- a proposition describing the algebraic object that the operation must return.

The executable examples use the public `Tensor.*` API. The theorems are about the generic
`Factorization.*` definitions that implement the recurrences; their instances at $`\mathbb R` are
the objects of the proofs, and a floating-point evaluation is a separate matter. The last sections
explain how the array implementations that execution uses relate to these definitions.

For Cholesky over $`\mathbb{R}` or $`\mathbb{C}`, the proposition is

$$`\operatorname{IsCholesky}(A,L)
\;:\!\iff\;
\bigl(\forall i<j,\;L_{ij}=0\bigr)
\land\bigl(\forall i,\;L_{ii}\in\mathbb{R},\;0<L_{ii}\bigr)
\land A=LL^{\mathsf H},`

and with `upper := true`, PyTorch's `upper=True`, the factor is upper triangular and
$`A=L^{\mathsf H}L`.

For an $`m\times n` matrix $`A`, a $`Q` of shape $`m\times k` and an $`R` of shape $`k\times n`,
over $`\mathbb{R}` or $`\mathbb{C}`, the QR proposition is

$$`\operatorname{IsQR}(A,Q,R)
\;:\!\iff\;
Q^{\mathsf H} Q=I
\land\bigl(\forall j<i,\;R_{ij}=0\bigr)
\land\bigl(\forall i,\;R_{ii}\in\mathbb{R}\bigr)
\land A=QR.`

It is defined in `TorchLean.Tensor.Factorization.Decomposition`, next to the other decompositions
of PyTorch's and JAX's linear algebra, all stated as relations.

The conjuncts serve different purposes. For a covariance matrix, Cholesky reconstruction relates
the factor to the covariance, and triangularity makes substitution possible. For least squares, QR
reconstruction relates the factors to the design matrix, and orthonormality preserves Euclidean
lengths in the column coordinates; a small reconstruction residual does not imply orthonormality.
`IsCholesky` also requires a positive diagonal, as `torch.linalg.cholesky` documents for its
factor: without it, `L = [-1]` would factor `A = [1]`. For the computed factor, that condition
comes from the theorem's hypothesis that the pivots are positive.

The Lean blocks on this page are elaborated when the guide is built. The Python transcripts were
run separately with PyTorch 2.13 on the CPU, and the guide build does not check them.

# Dot Products And Norms

Both algorithms are built from inner products. Gram-Schmidt uses them to subtract projections onto
earlier columns, and Cholesky subtracts inner products of partial rows before taking a diagonal
square root. The dot product and the norm are defined on the plain function representation
`Fin p → α`, not on tensors:

```lean (name := dotSig)
#check @Factorization.dotFn
#check @Factorization.normFn
```

```leanOutput dotSig (whitespace := lax)
@dotFn : {α : Type} → [Add α] → [Mul α] → [Zero α] → {p : ℕ} →
  (Fin p → α) → (Fin p → α) → α
```

```leanOutput dotSig
@normFn : {α : Type} → [Context α] → {p : ℕ} → (Fin p → α) → α
```

`dotFn` needs only addition, multiplication and zero. The norm also needs a square root, which it
takes from TorchLean's scalar backend class `Context α`. At `α := Float` the definitions execute,
and at `α := ℝ` they are the objects of the proofs. Because one generic definition serves both, the
proofs and the executable code are not two separate transcriptions of the same recurrence.

The body of `dotFn` is a left fold, which fixes the accumulation order:

```
-- Accumulate products in index order; floating addition
-- cannot freely reassociate this fold.
def dotFn {p : Nat} (u v : Fin p → α) : α :=
  (List.finRange p).foldl (fun s i => s + u i * v i) 0
```

Mathematically this is $`\sum_i u_iv_i`, but the executable definition has to choose a summation
order. `Float` has no `AddCommMonoid` instance, so `Finset.sum` is not available: rounded addition
is not associative, and $`(a+b)+c` and $`a+(b+c)` can differ {Informal.citep goldberg1991}[]. The
left fold specifies which result is computed. Over the reals, associativity lets a theorem identify
the fold with the finite sum:

```lean (name := dotBridge)
#check @dotFn_eq_sum
```

```leanOutput dotBridge
@dotFn_eq_sum : ∀ {p : ℕ} (u v : Fin p → ℝ), dotFn u v = ∑ i, u i * v i
```

The theorem is specific to `ℝ`; in a floating-point run the summation order still matters. To
evaluate the fold, read the coordinates of two length-three tensors:

```lean (name := dotEval)
def uVec : Fin 3 → Float :=
  Tensor.getScalar ([1.0, 2.0, 3.0] : Tensor Float [3])

def vVec : Fin 3 → Float :=
  Tensor.getScalar ([4.0, 5.0, 6.0] : Tensor Float [3])

#eval Factorization.dotFn uVec vVec
```

```leanOutput dotEval
32.000000
```

That is $`1\cdot4+2\cdot5+3\cdot6=32`. The norm of `uVec` is $`\sqrt{14}`. `normFn` scales the
entries by the largest magnitude before squaring, $`s\sqrt{\sum_i(v_i/s)^2}` with
$`s=\max_i|v_i|`, as LAPACK's `nrm2` does, so that no square overflows and a nonzero vector does
not produce a zero sum:

```lean (name := normEval)
-- The norm divides by the largest magnitude, three, and
-- takes the square root of the scaled self-dot product.
#eval Factorization.normFn uVec
```

```leanOutput normEval
3.741657
```

Ordinary programs call the tensor-level dot product. Because the shape is part of the type, the
two arguments cannot have different shapes:

```lean (name := tensorDot)
def uTen : Tensor Float [3] := Tensor.from #[1.0, 2.0, 3.0]
def vTen : Tensor Float [3] := Tensor.from #[4.0, 5.0, 6.0]

#eval Tensor.dot uTen vTen
```

```leanOutput tensorDot
32.000000
```

```lean (name := tensorDotSig)
#check @Tensor.dot
```

```leanOutput tensorDotSig (whitespace := lax)
@dot : {α : Type} → [inst : Storage α] →
  [Add α] → [Mul α] → [Zero α] → {s : Shape} →
  Tensor α s → Tensor α s → optParam ReduceOrder ReduceOrder.leftFold → α
```

The shape parameter is an arbitrary `Shape`, not `[n]`, because the definition is
`Tensor.sum (a * b) order`: it sums the products of all scalar entries, by a left fold unless the
last argument names another reduction order. On `[n]` this is the vector dot product, and on
`[m, n]` it is the Frobenius inner product of two matrices. Both tensor arguments share the one
implicit `s`, so two tensors with the same number of entries but different shapes are rejected; an
explicit reshape is needed to say which coordinates are paired.

Two more lemmas connect the real operations to Euclidean inner products and norms:

```lean (name := innerBridge)
#check @dotFn_eq_inner
#check @normFn_eq_norm
```

```leanOutput innerBridge (whitespace := lax)
@dotFn_eq_inner : ∀ {p : ℕ} (u v : Fin p → ℝ),
  dotFn u v = inner ℝ (WithLp.toLp 2 u) (WithLp.toLp 2 v)
```

```leanOutput innerBridge
@normFn_eq_norm : ∀ {p : ℕ} (v : Fin p → ℝ), normFn v = ‖WithLp.toLp 2 v‖
```

`WithLp.toLp 2` keeps the coordinates and places them in a space with the Euclidean norm. The
distinction matters because the plain function type `Fin p → ℝ` carries Mathlib's sup norm, not the
Euclidean one. With these identifications, a projection coefficient computed by `dotFn` is the inner
product of `EuclideanSpace ℝ (Fin m)` and a divisor computed by `normFn` is the Euclidean length;
both are needed, since matching only the projection formula would leave open whether the resulting
columns have unit length.

This is how the QR proofs reuse Mathlib. The
{src "TorchLean/Tensor/Factorization/Orthonormal.lean"}[orthonormality file] proves that, when
every diagonal entry of $`R` is positive, the `j`-th executable column is Mathlib's
`gramSchmidtNormed ℝ` of the column map, and orthonormality then follows from Mathlib's
`gramSchmidtNormed_orthonormal'` {Informal.citep mathlib2020}[]. The work lies in proving that
column identity, which connects the implementation's lists and folds to the existing theorem.

# Cholesky Recurrence

For a symmetric matrix, the Cholesky algorithm computes a lower-triangular $`L` by

$$`L_{jj}
=\sqrt{A_{jj}-\sum_{k<j}L_{jk}^{\,2}},`

and, below the diagonal,

$$`L_{ij}
=\frac{A_{ij}-\sum_{k<j}L_{ik}L_{jk}}{L_{jj}}
\qquad(i>j).`

Entries with $`i<j` are zero. In the executable specification,
{src "TorchLean/Tensor/Factorization.lean"}[`choleskyColumns`] is a left fold that appends one
column at a time, `choleskyFn` reads the resulting columns as a matrix, and `Tensor.cholesky`, the
public entry point, wraps that function as a shaped tensor.

The fold representation simplifies the proofs: once column `j` is appended, later iterations never
change it. Generic lemmas about folds that append make this invariant reusable instead of
reproving list indexing at every matrix entry.

The two propositions are ordinary definitions:

```lean (name := preds)
#check @IsCholesky
#check @IsQR
```

```leanOutput preds (whitespace := lax)
@IsCholesky : {n : ℕ} →
  {𝕜 : Type u_1} → [RCLike 𝕜] → Matrix (Fin n) (Fin n) 𝕜 → Matrix (Fin n) (Fin n) 𝕜 →
    optParam Bool false → Prop
```

```leanOutput preds (whitespace := lax)
@IsQR : {𝕜 : Type u_1} →
  [RCLike 𝕜] → {m n k : ℕ} → Matrix (Fin m) (Fin n) 𝕜 → Matrix (Fin m) (Fin k) 𝕜 →
    Matrix (Fin k) (Fin n) 𝕜 → Prop
```

Both take Mathlib `Matrix` values over any `RCLike` field, and `IsCholesky` takes the triangle as
its last argument, lower by default. The recurrence is real, so its theorems are instances at `ℝ`.
The equalities in both propositions are exact; a floating-point residual tolerance would be a
separate property.

The factor is the generic function, readable at either scalar type:

```lean (name := cholFnSig)
#check @Factorization.choleskyFn
```

```leanOutput cholFnSig (whitespace := lax)
@choleskyFn : {α : Type} → [Context α] → {n : ℕ} →
  (Fin n → Fin n → α) → Fin n → Fin n → α
```

Triangularity needs only an index comparison:

```lean (name := lowerTri)
#check @choleskyFn_lower_triangular
```

```leanOutput lowerTri (whitespace := lax)
@choleskyFn_lower_triangular : ∀ {n : ℕ} (A : Fin n → Fin n → ℝ) {i j : Fin n},
  ↑i < ↑j → choleskyFn A i j = 0
```

The theorem applies to every real input matrix, including nonsymmetric matrices and matrices with
zero pivots. Applying it takes one line, with `norm_num` discharging $`0<2`:

```lean
example (A : Fin 3 → Fin 3 → ℝ) :
    Factorization.choleskyFn A 0 2 = 0 :=
  choleskyFn_lower_triangular A (by norm_num)
```

The column builder emits `0` whenever `i < j`, whatever the input values. This gives
triangularity and nothing about whether the remaining entries reconstruct the input.

Reconstruction needs two hypotheses:

```lean (name := cholPos)
#check @isCholesky_of_pos
```

```leanOutput cholPos (whitespace := lax)
@isCholesky_of_pos : ∀ {n : ℕ} (A : Fin n → Fin n → ℝ),
  (∀ (i j : Fin n), A i j = A j i) →
    (∀ (j : Fin n), 0 < choleskyFn A j j) →
      IsCholesky (Matrix.of A) (Matrix.of (choleskyFn A))
```

The positive-pivot condition is the algorithm's success condition: it permits the division by
$`L_{jj}` and makes the square root the positive one. Positive definiteness of $`A` is the standard
sufficient condition, but the theorem does not prove

$$`\operatorname{PosDef}(A)
\Longrightarrow
\forall j,\;0<L_{jj}.`

It assumes positivity of the pivots computed by the real specification instead, so it cannot be
applied from a positive-definiteness hypothesis alone until that implication is proved.

Positivity is used in two ways. A positive pivot is nonzero, which permits cancellation after the
division in the off-diagonal recurrence. On the diagonal, the square root must square back to the
radicand; over the reals, `Real.sqrt` is total and returns zero on a negative argument, and a
positive value excludes that case. Symmetry then lets the row identities cover both halves of the
matrix.

At the tensor level, `cholesky_reconstruction` states the entrywise identity for
$`L=\operatorname{cholesky}(A)`:

```lean (name := cholRecon)
#check @cholesky_reconstruction
```

```leanOutput cholRecon (whitespace := lax)
@cholesky_reconstruction : ∀ {n : ℕ} (A : Tensor ℝ [n, n]),
  (∀ (i j : Fin n), A.get2 i j = A.get2 j i) →
    (∀ (j : Fin n), 0 < A.cholesky.get2 j j) →
      ∀ (i j : Fin n), A.get2 i j = ∑ k, A.cholesky.get2 i k * A.cholesky.get2 j k
```

The conclusion is $`A_{ij}=\sum_k L_{ik}L_{jk}`, that is, $`A=LL^\top` entry by entry. The tensor
form is for callers that hold tensors, and its two hypotheses are the same as before, stated
through `Tensor.get2`.

## An Exact Cholesky Factor

`IsCholesky` can also be checked directly for a candidate factor. Take

$$`A=
\begin{pmatrix}4&2&2\\2&5&3\\2&3&6\end{pmatrix},
\qquad
L=
\begin{pmatrix}2&0&0\\1&2&0\\1&1&2\end{pmatrix}.`

```lean (name := exactChol)
def choleskyA : Matrix (Fin 3) (Fin 3) ℝ :=
  !![4, 2, 2; 2, 5, 3; 2, 3, 6]

def choleskyL : Matrix (Fin 3) (Fin 3) ℝ :=
  !![2, 0, 0; 1, 2, 0; 1, 1, 2]

example : IsCholesky choleskyA choleskyL := by
  refine ⟨?_, ?_, ?_⟩
  · intro i j hij
    fin_cases i <;> fin_cases j <;> simp_all [choleskyL]
  · intro i
    exact ⟨2, by norm_num,
      by fin_cases i <;> simp [choleskyL]⟩
  · show choleskyA = choleskyL * choleskyL.conjTranspose
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [choleskyA, choleskyL, Matrix.mul_apply,
        Fin.sum_univ_three] <;> norm_num
```

The three bullets prove triangularity, the positive real diagonal (each diagonal entry is `2`) and
reconstruction, where `choleskyL.conjTranspose` is the transpose over `ℝ`. The first bullet
enumerates the nine index pairs, discards the six where `i < j` fails, and finds literal zeros in
the other three. The third turns $`A=LL^\top` into nine scalar equations, expands the matrix
product with `Fin.sum_univ_three` and closes them with `norm_num`; the $`(2,1)` entry, for
instance, is $`1\cdot1+1\cdot2+2\cdot0=3`. Since the candidate has integer entries, no square root
or floating tolerance is involved.

This proof checks a factor that we supplied. It does not show that `choleskyFn` returns that
factor. Applying `isCholesky_of_pos choleskyA` instead would require
$`0<\operatorname{choleskyFn}A\,j\,j` for each `j`; those pivots are square roots of real
expressions, so discharging the hypothesis means unfolding the recurrence and the scalar operations
and proving the square-root identities for its diagonal entries.

# Cholesky Execution

The public executable operation is `Tensor.cholesky`:

```lean (name := cholSigs)
-- The return type fixes the square shape but carries no
-- reconstruction certificate.
#check @Tensor.cholesky
```

```leanOutput cholSigs (whitespace := lax)
@cholesky : {α : Type} → [inst : Storage α] → [Context α] → {n : ℕ} →
  Tensor α [n, n] → Tensor α [n, n]
```

```lean (name := cholRun)
def spd3 : Tensor Float [3, 3] :=
  [[4, 2, 2],
   [2, 5, 3],
   [2, 3, 6]]

#eval Tensor.to (Tensor.cholesky spd3) (Array Float)
```

```leanOutput cholRun (whitespace := lax)
#[2.000000, 0.000000, 0.000000, 1.000000, 2.000000, 0.000000, 1.000000,
  1.000000, 2.000000]
```

`Tensor.to ... (Array Float)` flattens in row-major order, so the rows are `2 0 0`, `1 2 0` and
`1 1 2`: the candidate `L` from the previous section.

The agreement is exact because every intermediate value in this run is a small integer:
$`\sqrt4=2`, then $`2/2=1`, then $`\sqrt{5-1}=2`, then $`(3-1)/2=1`, then $`\sqrt{6-1-1}=2`. Each
is representable in binary64 and each operation is exact. Changing `A 0 0` from `4` to `3` makes
the first pivot $`\sqrt3`, and comparing the floating factor with the real one then requires a
rounding analysis. The candidate-factor proof is over $`\mathbb R`, while this `Float` output is a
measurement on one input. The array implementation discussed under *Exact Proofs And Floating
Execution* is proved equal to the definition at every scalar type, so it does not affect that
comparison.

The symmetric indefinite matrix

$$`\begin{pmatrix}1&2\\2&1\end{pmatrix},`

with eigenvalues `3` and `-1`, has no Cholesky factor:

```lean (name := cholFail)
-- The second pivot is the square root of a negative number.
def indef2 : Tensor Float [2, 2] :=
  [[1, 2],
   [2, 1]]

#eval Tensor.to (Tensor.cholesky indef2) (Array Float)
```

```leanOutput cholFail
#[1.000000, 0.000000, 2.000000, NaN]
```

The first three entries are finite: $`L_{00}=\sqrt1=1`, $`L_{01}=0` by triangularity and
$`L_{10}=2/1=2`. The second pivot is $`\sqrt{1-2^2}=\sqrt{-3}`, and the NaN appears at index
`(1,1)`, the entry that `isCholesky_of_pos` requires to be positive in the real specification. The
real and floating square roots treat a negative argument differently (zero and NaN), so this run
illustrates a failed pivot but is not an application of the theorem.

A diagnostic for such a run must handle NaN deliberately. A sum of squared entrywise errors
propagates NaN, whereas comparison-based maxima and IEEE `maxNum`-style operations may return the
finite operand when the other is NaN and so hide the failure.

# Cholesky In PyTorch

On the positive-definite input, `torch.linalg.cholesky` returns the same factor
{Informal.citep pytorch2019}[]:

```
>>> import torch
>>> A = torch.tensor([[4.,2.,2.],[2.,5.,3.],[2.,3.,6.]])
>>> torch.linalg.cholesky(A)
tensor([[2., 0., 0.],
        [1., 2., 0.],
        [1., 1., 2.]])
```

On the indefinite matrix, PyTorch reports the failed pivot:

```
>>> B = torch.tensor([[1.,2.],[2.,1.]])
>>> torch.linalg.cholesky(B)
torch._C._LinAlgError: linalg.cholesky: The factorization could not be
completed because the input is not positive-definite (the leading minor
of order 2 is not positive-definite).
>>> torch.linalg.cholesky_ex(B).info
tensor(2, dtype=torch.int32)
```

The two libraries signal failure differently: PyTorch raises an exception, while TorchLean returns
a tensor containing NaN. `Tensor.cholesky` is a total Lean function, so it returns a value of type
`Tensor α [n, n]` for every input, and the scalar backend determines the result of invalid
arithmetic. The output type carries the dimensions, not a success flag or a proof that the entries
are finite, so a returned tensor does not discharge the positive-pivot premise. In the indefinite
example, the first column is usable but the second diagonal entry is not a positive square root.
Passing that tensor to a later solve would propagate the failure past the point where it first
became detectable, so with the `Float` backend, callers must check for a failed factorization
before using the output.

`cholesky_ex` returns `info = 2`, the one-based index of the first leading minor that is not
positive definite, which is the pivot where the Lean run produced its NaN. This is runtime
diagnostic data. TorchLean's $`\forall j,\;0<L_{jj}` is a hypothesis about the real
specification's pivots for a given matrix, and no theorem relates LAPACK's `info` to those pivots;
that would require an analysis of rounding in both implementations.

A successful numerical run is commonly summarized as $`A\approx LL^\top`, but using such a
statement requires an error measure and a bound. The theorem here is exact over $`\mathbb R`, and
the `Float` examples only measure residuals; no backward-error bound is proved for either floating
result. The {ref "fp32-soundness"}[Float32 Soundness] page develops the rounding machinery that
such a proof would need.

# Classical Gram-Schmidt As QR

For columns $`a_0,\ldots,a_{k-1}`, classical Gram-Schmidt computes

$$`\begin{aligned}
v_j &= a_j-\sum_{i<j}\langle q_i,a_j\rangle q_i,\\
r_{jj} &= \|v_j\|,\\
q_j &= v_j/r_{jj},\\
r_{ij} &= \langle q_i,a_j\rangle\quad(i<j).
\end{aligned}`

Here $`\langle\cdot,\cdot\rangle` and $`\|\cdot\|` are the real instances of `dotFn` and
`normFn`. Subtracting the projections leaves the component of the new column orthogonal to the
earlier basis columns, and normalizing it gives the next column of `Q`.

In the classical variant, every coefficient $`\langle q_i,a_j\rangle` uses the original column
$`a_j`; in exact arithmetic the components along the earlier orthonormal columns can be removed
independently. If $`a_j` lies in the span of the earlier columns, the residual is zero and there is
no direction to normalize. A positive $`r_{jj}` excludes this case, and the implementation tests
it before adding the normalized residual to the basis.

The specification uses the same column-building pattern as Cholesky. `gramSchmidtFn` is a fold
that maintains a list of basis columns and a list of `R` columns, and `Tensor.qr` runs it once and
writes both factors from the result. A column whose residual norm is not positive, including a NaN
norm, adds no basis column, so a later independent column can still enter the basis. Its `R`
column holds only its coefficients against the basis built so far.

The operation returns a structure with the two factors as named fields, and a mode
`Tensor.QRMode` fixes their shapes:

```lean (name := qrSigs)
#check Tensor.QRFactors
#check @Tensor.qr
```

```leanOutput qrSigs
TorchLean.Tensor.QRFactors (α : Type) [Storage α] (m n : ℕ) (mode : QRMode) : Type
```

```leanOutput qrSigs (whitespace := lax)
@qr : {α : Type} → [inst : Storage α] → [Context α] → {m n : ℕ} →
  Tensor α [m, n] → (mode : optParam QRMode QRMode.reduced) → QRFactors α m n mode
```

In the default mode `.reduced`, the fields have the reduced shapes:

```
-- The shared inner dimension lets the reduced factors
-- multiply back to the input shape.
result.q : Tensor α [m, min m n]
result.r : Tensor α [min m n, n]
```

In mode `.sameShape`, `Tensor.qr A .sameShape` has `q : Tensor α [m, n]` and `r : Tensor α [n, n]`,
the shapes of the theorems below. Both modes run the same `gramSchmidtFn` recurrence, which builds
at most `min m n` basis columns, and write their factors from it. The columns of `Q` and the rows
of `R` whose index is at least the number of basis columns are zero (`get2_qr_q_of_length_le`,
`get2_qr_r_of_length_le`): rank deficiency is filled with zeros, not completed to an orthonormal
set. When `n ≤ m`, the two modes give the same shapes `[m, n]` and `[n, n]`. For a wide matrix,
$`R_{jj}=0` for every `j ≥ m`, so the positive-pivot hypothesis of `qMat_transpose_mul_self` and
`isQR_of_pos` never holds, and those theorems do not cover wide inputs.

Each conjunct of `IsQR` has its own theorem; over `ℝ` the diagonal is real automatically.
Upper-triangularity, like its Cholesky counterpart, needs no hypothesis:

```lean (name := upperTri)
#check @rMat_upper_triangular
```

```leanOutput upperTri (whitespace := lax)
@rMat_upper_triangular : ∀ {n m : ℕ} (A : Fin m → Fin n → ℝ) {k j : Fin n},
  ↑j < ↑k → rMat A k j = 0
```

`rMat` and `qMat` are the proof layer's views of the two factors, plain functions of the row and
column index, so that induction over columns does not pass through tensors. Orthonormality and
reconstruction need the rank hypothesis:

```lean (name := qrPos)
#check @qMat_transpose_mul_self
#check @isQR_of_pos
```

```leanOutput qrPos (whitespace := lax)
@qMat_transpose_mul_self : ∀ {m n : ℕ} (A : Fin m → Fin n → ℝ),
  (∀ (j : Fin n), 0 < rMat A j j) →
    ((Matrix.of fun i k => qMat A i k).transpose * Matrix.of fun i k => qMat A i k) = 1
```

```leanOutput qrPos (whitespace := lax)
@isQR_of_pos : ∀ {m n : ℕ} (A : Fin m → Fin n → ℝ),
  (∀ (j : Fin n), 0 < rMat A j j) →
    IsQR (Matrix.of A) (Matrix.of fun i k => qMat A i k) (Matrix.of fun k j => rMat A k j)
```

For classical Gram-Schmidt, $`\forall j,\;0<R_{jj}` is the executable form of full column rank:
every new column has a nonzero component orthogonal to its predecessors. As on the Cholesky side,
the theorems take the pivot condition as a hypothesis instead of deriving it from a rank predicate,
and that implication is not proved.

At the tensor level the two results are stated through `Tensor.get2`:

```lean (name := qrTensor)
#check @qr_reconstruction
#check @qrQ_orthonormal
```

```leanOutput qrTensor (whitespace := lax)
@qr_reconstruction : ∀ {n m : ℕ} (A : Tensor ℝ [m, n]),
  (∀ (j : Fin n), 0 < (A.qr QRMode.sameShape).r.get2 j j) →
    ∀ (i : Fin m) (j : Fin n), A.get2 i j =
      ∑ k, (A.qr QRMode.sameShape).q.get2 i k * (A.qr QRMode.sameShape).r.get2 k j
```

```leanOutput qrTensor (whitespace := lax)
@qrQ_orthonormal : ∀ {m n : ℕ} (A : Tensor ℝ [m, n]),
  (∀ (j : Fin n), 0 < (A.qr QRMode.sameShape).r.get2 j j) →
    ∀ (a b : Fin n),
      ∑ i, (A.qr QRMode.sameShape).q.get2 i a * (A.qr QRMode.sameShape).q.get2 i b =
        if a = b then 1 else 0
```

The right-hand side `if a = b then 1 else 0` is $`Q^\top Q=I` written entrywise, and both theorems
have the same hypothesis. The sum ranges over the row index `i`, while `a` and `b` select the two
columns being compared. For a tall matrix the identity concerns columns only: `Q` has shape
`[m, n]`, so `Qᵀ Q` has shape `[n, n]`, and nothing is claimed about `Q Qᵀ`, which is not the
`[m, m]` identity when `m > n` because the columns span a proper subspace. In least squares,
multiplication by `Qᵀ` extracts coordinates in that subspace and multiplication by `Q` reconstructs
the component of a vector lying in it.

# QR Factors And Residuals

The following matrix is a standard textbook example:

$$`A=
\begin{pmatrix}
12&-51&4\\
6&167&-68\\
-4&24&-41
\end{pmatrix}.`

```lean (name := qrRun)
def classicQR : Tensor Float [3, 3] :=
  [[12, -51, 4],
   [6, 167, -68],
   [-4, 24, -41]]

#eval Tensor.to (Tensor.qr classicQR).q (Array Float)
#eval Tensor.to (Tensor.qr classicQR).r (Array Float)
```

```leanOutput qrRun (whitespace := lax)
#[0.857143, -0.394286, -0.331429, 0.428571, 0.902857, 0.034286, -0.285714,
  0.171429, -0.942857]
```

```leanOutput qrRun (whitespace := lax)
#[14.000000, 21.000000, -14.000000, 0.000000, 175.000000, -70.000000,
  0.000000, 0.000000, 35.000000]
```

The rows of `R` are `14 21 -14`, `0 175 -70` and `0 0 35`, the exact values. The strictly lower
triangle is zero, as `rMat_upper_triangular` guarantees without any hypothesis. The diagonal
entries `14`, `175` and `35` are positive in this run, but that is an observation of the `Float`
execution, not a proof of the hypothesis for the real instance. The diagonal cannot be negative,
since $`r_{jj}=\|v_j\|` is a norm; over the reals it can be zero, which the positive-pivot
hypothesis excludes, and floating execution can also produce NaN or overflow.

The first column of `Q` is $`(0.857143,0.428571,-0.285714)`, which is
$`(12,6,-4)/14=(6/7,3/7,-2/7)`. The divisor is $`\|a_0\|=\sqrt{144+36+16}=\sqrt{196}=14`, which is
also `R[0,0]`.

The theorem asserts orthonormality over $`\mathbb R`. In floating point we can measure it:

```lean (name := qrDots)
def qColumn (j : Fin 3) : Fin 3 → Float :=
  fun i => Tensor.get2 (Tensor.qr classicQR).q i j

#eval Factorization.dotFn (qColumn 0) (qColumn 0)
#eval Factorization.dotFn (qColumn 0) (qColumn 1)
```

```leanOutput qrDots
1.000000
```

```leanOutput qrDots
-0.000000
```

The display `-0.000000` does not distinguish a small negative value from a negative zero. Scaling
by $`10^{18}` shows that the value is nonzero:

```lean (name := qrDotsScaled)
-- Scale the diagnostics to expose values that six decimal
-- places hide.
#eval Factorization.dotFn (qColumn 0) (qColumn 1) * 1e18
#eval Factorization.dotFn (qColumn 1) (qColumn 2) * 1e18
```

```leanOutput qrDotsScaled
-27.755576
```

```leanOutput qrDotsScaled
582.867088
```

The two off-diagonal inner products are $`-2.78\times10^{-17}` and $`5.83\times10^{-16}`, small
relative to binary64 numbers near one. For the real factors the theorem gives zero, but the
floating factors do not satisfy $`Q^\top Q=I` exactly. Bounding the deviation requires a rounding
model. The {ref "fp32-soundness"}[Float32 Soundness] page has one for other operators; the
factorization layer has none.

For reconstruction, take the largest entrywise difference between $`QR` and $`A`, scaled in the
same way:

```lean (name := qrResidual)
-- Each reconstruction entry is a row of Q dotted with a
-- column of R.
def qRow (i : Fin 3) : Fin 3 → Float :=
  fun k => Tensor.get2 (Tensor.qr classicQR).q i k

def rCol (j : Fin 3) : Fin 3 → Float :=
  fun k => Tensor.get2 (Tensor.qr classicQR).r k j

def reconResidual : Float :=
  ((List.finRange 3).flatMap fun i =>
      (List.finRange 3).map fun j =>
        (Factorization.dotFn (qRow i) (rCol j) -
          Tensor.get2 classicQR i j).abs).foldl max 0.0

#eval reconResidual * 1e18
```

```leanOutput qrResidual
0.000000
```

The scaled maximum residual still displays as zero. Scaling makes the diagnostic more sensitive
than printing the residual itself, though a decimal print does not prove that the residual is
bitwise zero, and the measurement concerns this one $`3\times3` matrix.

The two diagnostics measure different things. Reconstruction takes dot products of rows of `Q` with
columns of `R`, whereas orthonormality takes dot products of pairs of columns of `Q`, with different
cancellations and rounding steps. A factorization can therefore reproduce its input very closely
and still have nonzero cross-column products. For a model that repeatedly uses an orthogonal basis,
such as a projection layer, the cross-column error matters even when the reconstruction residual is
smaller.

In float64, `torch.linalg.qr` returns factors of this matrix with the opposite signs:

```
>>> C = torch.tensor([[12.,-51.,4.],[6.,167.,-68.],[-4.,24.,-41.]],
...                  dtype=torch.float64)
>>> Q, R = torch.linalg.qr(C)
>>> R
tensor([[ -14.0000,  -21.0000,   14.0000],
        [   0.0000, -175.0000,   70.0000],
        [   0.0000,    0.0000,  -35.0000]], dtype=torch.float64)
>>> (Q @ R - C).abs().max().item()
2.842170943040401e-14
>>> (Q.T @ Q - torch.eye(3, dtype=torch.float64)).abs().max().item()
2.220446049250313e-16
```

LAPACK computes QR by Householder reflections, and the reflection at each step is chosen for
numerical stability, which here makes every $`r_{jj}` negative. Since $`(-Q)(-R)=QR`, this is a
valid factorization of the same matrix. `IsQR` allows negative diagonal entries, and in exact
arithmetic the signs are the only freedom: `IsQR.iff_exists_diagonal_signs` shows that when the
first `k` columns of `A` are linearly independent (the condition under which PyTorch's
documentation calls the decomposition unique up to the signs of the diagonal of `R`), two QR
factorizations differ by a diagonal matrix of `±1` entries, and `eq_of_isQR` shows that, when the
Gram-Schmidt pivots are positive, the Gram-Schmidt factors are the only ones whose `R` has a
positive diagonal. The implementation
theorems `isQR_of_pos` and `qrQ_orthonormal` concern TorchLean's real Gram-Schmidt factors, not the
floating factors that LAPACK returns; relating the two would need, besides normalizing the signs,
an analysis of both algorithms' floating-point arithmetic.

In these runs, LAPACK's reconstruction error is $`2.8\times10^{-14}` and its orthonormality error is
$`2.2\times10^{-16}`. The Gram-Schmidt reconstruction residual displays as zero even after scaling,
and the larger of its two displayed off-diagonal products is $`5.8\times10^{-16}`, although those
two entries do not measure the full Gram-matrix error. Measurements on one $`3\times3` matrix say
nothing about the stability of the two algorithms. Classical Gram-Schmidt is known to lose
orthogonality as columns become nearly dependent, and a stability analysis has to relate the error
to the conditioning of the input across that whole class of matrices.

# Rank-Deficient Inputs

The smallest rank-deficient case is a $`2\times2` matrix whose second column is twice its first:

```lean (name := deficientRun)
-- The dependent second column has zero residual, so it
-- adds no basis column.
def deficient2 : Tensor Float [2, 2] :=
  [[1, 2],
   [0, 0]]

#eval Tensor.to (Tensor.qr deficient2).q (Array Float)
#eval Tensor.to (Tensor.qr deficient2).r (Array Float)
```

```leanOutput deficientRun
#[1.000000, 0.000000, 0.000000, 0.000000]
```

```leanOutput deficientRun
#[1.000000, 2.000000, 0.000000, 0.000000]
```

Reconstruction still holds, since $`QR` is `[[1, 2], [0, 0]]`, which is `A`. But the second
column of `Q` is the zero vector, with squared norm zero instead of one:

```lean (name := deficientDot)
def dCol (j : Fin 2) : Fin 2 → Float :=
  fun i => Tensor.get2 (Tensor.qr deficient2).q i j

#eval Factorization.dotFn (dCol 1) (dCol 1)
```

```leanOutput deficientDot
0.000000
```

So $`Q^\top Q=\operatorname{diag}(1,0)`. The pivot hypothesis fails at `j = 1`, where
$`r_{11}=\|v_1\|=0`; the dependent column adds no basis column, and the second column of `Q`
remains zero.

On the same matrix, LAPACK returns a full orthogonal basis:

```
>>> D = torch.tensor([[1.,2.],[0.,0.]])
>>> Q, R = torch.linalg.qr(D)
>>> Q
tensor([[1., 0.],
        [-0., 1.]])
>>> R
tensor([[1., 2.],
        [0., 0.]])
```

This `Q` satisfies $`Q^\top Q=I` exactly, and the rank deficiency shows only as $`R_{11}=0`.
Householder reflections are built from the input columns but do not normalize each residual into a
new basis column, so they produce an orthogonal completion. In TorchLean's Gram-Schmidt, a column
with zero residual norm adds no basis column, and the unused columns of `Q` stay zero.

Reconstruction does not constrain the missing direction. The second row of `R` is zero, so the
second column of `Q` contributes nothing to `QR`, but it does change `Qᵀ Q`. This is how the two
implementations reconstruct the same matrix while giving different orthonormality results. A
consumer that needs a full basis has to check that property of the returned `Q`; it does not follow
from reconstruction.

For TorchLean's real Gram-Schmidt factors, $`0<R_{jj}` for every `j` means that every column enters
the basis, so no column of `Q` is zero. This is a hypothesis about those particular factors, not a
portable success test for arbitrary QR implementations, whose nonzero diagonal entries can have
either sign.

For a wide $`2\times3` input, `Tensor.qr` returns `q : Tensor Float [2, 2]` and
`r : Tensor Float [2, 3]` (`[2, 3]` and `[3, 3]` in mode `.sameShape`), and both types are known at
elaboration time. For a matrix with a duplicated column, the reconstruction residual may stay small
while `Qᵀ Q` differs from the identity, and floating cancellation can leave tiny nonzero residual
columns where the real computation gives exact zeros. Reconstruction observed on one rank-deficient
example does not discharge the positive-pivot hypothesis of the general theorem.

# Triangular Solves And Ridge Regression

Once $`A=LL^\top`, a linear system reduces to two triangular substitutions: forward substitution
for $`Lz=b`, then back substitution for $`L^\top x=z`. TorchLean provides this solve, and a ridge
variant that adds $`\gamma I` to the matrix first:

```lean (name := ridgeSig)
#check @Tensor.solveRidge
```

```leanOutput ridgeSig (whitespace := lax)
@Tensor.solveRidge : {α : Type} → [inst : Storage α] → [Context α] → {n : ℕ} →
  Tensor α [n, n] → α → Tensor α [n] → Tensor α [n]
```

With $`\gamma=0` it is an ordinary solve, and a $`2\times2` case can be checked by hand:

```lean (name := ridgeRun)
def kernel2 : Tensor Float [2, 2] :=
  [[2, 1],
   [1, 3]]

def target2 : Tensor Float [2] := Tensor.from #[1.0, 2.0]

#eval Tensor.to
  (Tensor.solveRidge kernel2 0.0 target2) (Array Float)
```

```leanOutput ridgeRun
#[0.200000, 0.600000]
```

The determinant is $`2\cdot3-1=5`, so
$`x=\tfrac15\bigl(3\cdot1-1\cdot2,\;-1\cdot1+2\cdot2\bigr)=(1/5,3/5)`.

Forward substitution computes each entry of `z` from the earlier ones, dividing by a diagonal entry
of `L`; back substitution traverses the transposed factor in reverse order to obtain `x`. Adding
`γ I` changes only the diagonal of the matrix being factored, not the right-hand side. In kernel
ridge regression, the right-hand side holds the observed targets and the solution holds the
coefficients used for predictions through the kernel.

Over $`\mathbb R`, `sum_mul_add_mul_solveRidge_eq_getScalar` in
{src "TorchLean/Tensor/Factorization/Solve.lean"}[`FactorizationsSolve`] proves that the result
solves `(K + γ I) x = b`: for symmetric `K` such that `K + γ I` has positive Cholesky pivots,
`Tensor.solveRidge K γ b` is a solution. Symmetry and positive pivots make the factor reconstruct
`K + γ I`, and the pivots are its diagonal, so both substitutions divide by nonzero numbers.

Both substitutions are one function with one theorem: for a lower- or upper-triangular matrix with
nonzero diagonal, `mulVec_triSolveFn` proves that substitution returns the solution, and
`mulVec_choleskySolve` combines the two solves to show that `choleskySolve L b` solves
$`LL^\top x=b`. These are the linear solves of kernel ridge regression and Gaussian-process
regression, and over $`\mathbb R` they are exact under the stated hypotheses. The `#eval` checks
one `Float` input, which the real theorems do not cover.

# Exact Proofs And Floating Execution

The definitions and checks on this page provide different guarantees:

:::table +header
*
  * Object
  * Scalar
  * Guarantee
*
  * `Tensor.cholesky`, `Tensor.qr`
  * generic executable scalar backends
  * public computation with statically checked input and output shapes, and `Tensor.qr` runs the
    proved `gramSchmidtFn` recurrence in both shape modes
*
  * `IsCholesky`, `IsQR`
  * any `RCLike` field (`ℝ` or `ℂ`)
  * exact algebraic specification
*
  * `Tensor.cholesky`, `Tensor.qr A .sameShape` in the proofs
  * `ℝ`
  * exact reconstruction under pivot hypotheses
*
  * factorization examples
  * `Float`
  * executable residual checks on concrete matrices
:::

The `Float` outputs are evidence that the executable definitions behave as expected on those
inputs. They are not proofs of $`A=LL^\top` or $`Q^\top Q=I`: the $`-2.78\times10^{-17}` from
`qrDots` shows that machine arithmetic does not satisfy those identities in general. Conversely,
the real theorems prove no forward-error or backward-error bound for the `Float` execution.

Flocq {Informal.citep flocq2011}[] formalizes floating-point arithmetic in Rocq, with rounding
predicates and error lemmas. Such machinery addresses a separate question: how far a rounded
factorization can deviate from its exact counterpart over $`\mathbb R`. TorchLean's factorization
development proves the algebra over $`\mathbb R` first, where it can reuse `Matrix`,
`EuclideanSpace` and `gramSchmidtNormed_orthonormal'`. Its relation to floating-point arithmetic is
not proved, and a formalization of the arithmetic alone would not supply an algorithm's error bound.

`choleskyColumns`, `choleskySolve` and `Factorization.solveRidge` each have a `@[csimp]` theorem
(`choleskyColumns_eq_choleskyColumnsFast`, `choleskySolve_eq_choleskySolveFast`,
`solveRidge_eq_solveRidgeFast`) proving the definition equal to an internal array implementation.
The compiled Cholesky and ridge-solve examples therefore run the array code, while the proofs
reason about the reference definitions. QR's `gramSchmidtFn` has one as well,
`gramSchmidtFn_eq_gramSchmidtFnFast`, which equates it with a fold that computes the coefficients,
the residual and its norm once per column. None of the four proofs uses a law of the arithmetic, so
the equalities hold at `Float` as well as at $`\mathbb R`. The array versions keep computed
columns, whereas reading the factor from the closure representation can recompute earlier column
prefixes repeatedly.

The reconstruction identities are collected in
{src "TorchLean/Tensor/Factorization/Reconstruction.lean"}[
`Tensor.Factorization.Reconstruction`], and the orthonormal-column statements in
{src "TorchLean/Tensor/Factorization/Orthonormal.lean"}[`Tensor.Factorization.Orthonormal`].
The executable definitions are in
{src "TorchLean/Tensor/Factorization.lean"}[`Tensor.Factorization`], and the public entry points
in {src "TorchLean/Tensor/LinearAlgebra.lean"}[`Tensor.LinearAlgebra`]. Keeping these apart makes
it clear whether a cited result is a definition, an exact real identity, or evidence from a concrete
`Float` run.

# Factorization Proof Gaps

Connecting the exact reconstruction results to rank conditions, solvers and numerical stability
needs the following theorems, which are not proved:

1. positive definiteness implies positive executable Cholesky pivots
2. full column rank implies positive executable Gram-Schmidt pivots
3. reconstruction and orthonormality theorems for wide and rank-deficient QR inputs, where some
   pivot is zero
4. finite-precision stability bounds, especially for loss of orthogonality in classical
   Gram-Schmidt. Comparing its factors with Householder QR also requires accounting for their
   different sign conventions.

For the exact identities, we follow the standard treatment in Golub and Van Loan's *Matrix
Computations*. The distinction between exact factorization and floating-point stability follows
Higham's *Accuracy and Stability of Numerical Algorithms*, which is also the reference for the
loss of orthogonality that item four would have to quantify. TorchLean proves exact reconstruction
for its real specifications and tests concrete `Float` residuals; it does not prove stability
bounds.
