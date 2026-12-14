/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Layers.Activation
public import TorchLean.Tensor.Layers.Softmax
public import TorchLean.Tensor.Contract
public import TorchLean.Tensor.Layers.Linear

/-!
# Attention (spec layer)

Scaled dot-product attention over any leading batch axes, `Tensor.scaledDotProductAttention`, with
its backward pass and forward-mode derivative, and multi-head attention, which runs the three
without batch axes on every head.

`Attention(Q,K,V) = softmax(Q Kᵀ / √d) V`

The definitions follow the mathematics of deep learning libraries, PyTorch above all, as pure
functions on `TorchLean.Tensor`, so that proofs about shapes and gradients, reference
implementations for runtime extraction and verification backends such as interval semantics can
share them.

## Shapes and conventions

`Tensor.scaledDotProductAttention`, `Attention.scaledProducts` and the kernels `Attention.weights`,
`Attention.weightedValues`,
`Attention.weightedValuesBackward` and `Attention.weightedValuesJVP` take any leading batch axes and
read the matrices at each batch coordinate, with one optional `[rows, keys]` mask shared by every
batch entry.

`Tensor.scaledDotProductAttention` takes the softmax schedule as an argument. `twoPass` normalizes
every score row before the value product. `online blocks` is FlashAttention's schedule, an IO-aware
strategy that tiles the computation and keeps online softmax summaries so the full score matrix is
not materialized. For one query it makes one pass over blocks of keys of any size, keeping the
running maximum `m`, the normalizer `l = ∑ exp (s - m)` and the weighted sum
`o = ∑ exp (s - m) * v`. The maximum starts at the first allowed score that is not `-∞`, or at `-∞`
when every allowed score is `-∞`. A block raises the maximum to `m'`, multiplies `l` and `o` by
`exp (m - m')` and adds its own terms, and the output is `o / l`. Over the reals this is the softmax
average for every partition of the keys into blocks (`Softmax.onlineAverage_eq_div`,
`Tensor.scaledDotProductAttention_online_eq`), and `TorchLean.Verify.RuntimeApprox.OnlineSoftmax`
bounds its rounding error in every IEEE format. With a multiplier, an entry whose online average
is not finite takes the softmax weight times the multiplier before the value, as the two-pass
schedule does (`Attention.online`). No memory-traffic model is defined. The backward and JVP
recompute the two-pass weights for both schedules.

The CUDA runtime composes attention in Lean over LibTorch numerical primitives
(`TorchLean/NN/LibTorch/Attention.lean`). It materializes full score
matrices, saves probabilities and does not select a fused FlashAttention implementation. Lean does
not verify LibTorch or CUDA code, and a fused implementation needs its own refinement argument.

Core shapes:

- `Q : (nQ × d)` queries
- `K : (nK × d)` keys
- `V : (nK × dV)` values

`Tensor.scaledDotProductAttention` allows any value width. Multi-head attention takes `dV = d`, as
many transformer blocks do.

The optional Boolean mask has shape `(nQ × nK)`. Blocked entries get a zero numerator before row
normalization, the finite-scalar encoding of the PyTorch pattern
`scores.masked_fill(~mask, -torch.inf)`, so over real scalars with a nonzero denominator their
attention weight is zero.

In the two-pass schedule a row with no allowed entry gets zero weights from its own branch, with no
division, whatever its scores. The product with `V` follows the arithmetic of the scalar backend,
so in IEEE arithmetic a zero weight against an infinite value gives `0 * ∞`, a NaN. On a partially
allowed row, exceptional allowed scores can also make the denominator and the blocked weights NaN.
The online schedule folds over the allowed keys only, so a blocked score or value does not enter
its output, and a row without an allowed key is zero.

Vaswani et al.'s equations went in by hand: eq. (1) of Sec. 3.2.1 gives the weights and the
output, Sec. 3.2.2 the heads of `MultiheadAttention.forward`, and Sec. 3.2.3 the `-∞` mask.
`Tensor.scaledDotProductAttention` takes the scale as an argument, and multi-head attention takes
it as an argument with the default `1 / Attention.scaleDenominator d`, `1 / √d`, the default of
`torch.nn.functional.scaled_dot_product_attention` (PyTorch 2.8
docs). Like that page's reference code, we multiply the scores by it, where eq. (1) divides by `√d`.
A mask of `MultiheadAttention.forward` is the negation of a Boolean `attn_mask` for
`torch.nn.MultiheadAttention`, where `True` blocks a position, and `numHeads * headDim` need not
equal `dModel`, where torch gives each head `embed_dim // num_heads` features.

PyTorch analogy:

- `Tensor.scaledDotProductAttention` corresponds to
  `torch.nn.functional.scaled_dot_product_attention`, with a Boolean mask read as a true `-∞`
  mask. The multiplier `weights` of `Tensor.scaledDotProductAttention` is a weight on the
  probabilities; probability dropout is `Op.dropout` of the probabilities themselves
  (`nn.functional.attentionFromScores`).
- `MultiheadAttention.forward` corresponds to the core computation inside `nn.MultiheadAttention`
  / transformer blocks, ignoring biases and dropout.

References:
- Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz
  Kaiser, Illia Polosukhin, "Attention Is All You Need", NIPS 2017, arXiv:1706.03762.
- Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré, "FlashAttention: Fast and
  Memory-Efficient Exact Attention with IO-Awareness" (2022), arXiv:2205.14135.
- Tri Dao, "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"
  (2023), arXiv:2307.08691. Its Algorithm 1 is the forward pass that `online blocks` follows.
- Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao,
  "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision" (2024),
  arXiv:2407.08608.
-/

@[expose] public section


open TorchLean.Tensor TorchLean.Softmax
open TorchLean.Shape (size)

namespace TorchLean

variable {α : Type} [Storage α] [Context α]

/-!
## Boolean masks

TorchLean uses the Boolean `attn_mask` convention of PyTorch's
`torch.nn.functional.scaled_dot_product_attention`: `true` means a key/value position is
**allowed to be attended to**, and `false` means it is blocked, with a softmax numerator of
exactly zero.

If an entire row is `false`, every output weight in that row is zero. The masks that allow every
position and block every position are `Tensor.full [nQ, nK] true` and `Tensor.full [nQ, nK] false`.
-/

/-- The causal (lower-triangular) mask of `nQ` queries over `nK` keys, after
`torch.ones(nQ, nK, dtype=torch.bool).tril(diagonal)`: `mask[i,j] = true` iff `j ≤ i + diagonal`.

`causalMask n` is the square self-attention mask, under which each query position attends to
itself and to past positions. `causalMask nQ nK (nK - nQ)` aligns the last query with the last key,
as a decoder reading a cache of earlier keys does. The future mask, `true` iff `i + diagonal < j`,
is its complement (`Attention.not_get2_causalMask`).
-/
def Attention.causalMask (nQ : Nat) (nK : Nat := nQ) (diagonal : Nat := 0) :
    Tensor Bool [nQ, nK] :=
  Tensor.stackLeading (fun i =>
    Tensor.stackLeading (fun j =>
      Tensor.scalar (decide (j.1 ≤ i.1 + diagonal))))

/-- The denominator `√dModel` of scaled dot-product attention, and `1` when `dModel = 0`.

TorchLean's tensor shapes admit zero dimensions, and when `dModel = 0` the result has no feature
coordinates, so the denominator `1` gives the unique empty-feature result with no division by zero.
The scalar context constructs the root from the count, so a binary backend can recover a finite
root even when casting the dimension itself would overflow. -/
def Attention.scaleDenominator (dModel : Nat) : α :=
  if dModel = 0 then 1 else Context.sqrtNat dModel

/-- VJP of a softmax-like row normalization along the last axis from its known forward weights,
which by the symmetry of the Jacobian is also its JVP:

`dScores = weights ⊙ (dWeights - Σⱼ dWeightsⱼ * weightsⱼ)`.

For ordinary softmax `weights = softmax(scores)`. For a hard-masked softmax over real scalars, with
`weights = 0` at blocked entries, the same formula gives blocked logits zero gradient, a zero
product that exceptional floating-point operands need not give.

Attention uses `center := true`, which subtracts the upstream coordinate at a maximal weight before
taking the weighted sum. For normalized real weights the derivative is unchanged, and an all-zero
row gives zero under both formulas. In floating point the centered form keeps a small gradient at a
dominant logit after its probability rounds to one. The default computes the uncentered algebraic
formula, which applies to arbitrary supplied weights whose sum need not be one. A scalar, which has
no row, gives zero.
-/
def Softmax.backwardFromWeights {s : Shape} (weights dWeights : Tensor α s)
    (center : Bool := false) : Tensor α s :=
  match s with
  | .scalar => Tensor.scalar 0
  | .dim 0 .scalar => dWeights
  | .dim (Nat.succ n) .scalar =>
      if center then
        let pivot : Fin (Nat.succ n) := Softmax.pivot weights
        vecBackward weights dWeights (dWeights.getScalar pivot)
      else
        let rowDot : α := Tensor.sum (dWeights * weights)
        weights * (dWeights - Tensor.full _ rowDot)
  | .dim n inner =>
      Tensor.stackLeading (fun i : Fin n =>
        backwardFromWeights (s := inner)
          (Tensor.unstack weights i) (Tensor.unstack dWeights i) (center := center))

namespace Attention

/-- The exact coefficients of entry `(row, column)` of the scaled contraction
`scale * Σ_g left g * right g`, or `none` when an operand has no finite encoding. -/
@[noinline] def productCoefficients? {α : Type} [Storage α] [Context α]
    {m n p groups : Nat} (left : Fin groups → Tensor α [m, n])
    (right : Fin groups → Tensor α [n, p]) (scale : α)
    (row : Fin m) (column : Fin p) :
    Option (Numeric.CoefficientTree (Numeric.QuotientArithmetic.depth α)) := do
  let ops := (inferInstance : Numeric.QuotientArithmetic α)
  let coefficient ← ops.encode scale
  let zero ← ops.encode (0 : α)
  let total ← (List.finRange groups).foldl (fun accumulated group => do
    let initial ← accumulated
    (List.finRange n).foldl (fun accumulated index => do
      let total ← accumulated
      let a ← ops.encode (get2 (left group) row index)
      let b ← ops.encode (get2 (right group) index column)
      pure (Numeric.CoefficientTree.add total (Numeric.CoefficientTree.mul a b)))
      (some initial)) (some zero)
  pure (Numeric.CoefficientTree.mul total coefficient)

/-- Entry `(row, column)` of the scaled contraction, rounded once from the coefficients of
`productCoefficients?`. An exact zero takes the sign of `ordinary` when that is zero too. -/
@[noinline] def replayProducts? {α : Type} [Storage α] [Context α]
    {m n p groups : Nat} (left : Fin groups → Tensor α [m, n])
    (right : Fin groups → Tensor α [n, p]) (scale ordinary : α)
    (row : Fin m) (column : Fin p) : Option α := do
  let ops := (inferInstance : Numeric.QuotientArithmetic α)
  let result ← productCoefficients? left right scale row column
  let rounded ← ops.decode result
  pure <| if result.primal == 0 && ordinary == 0 then ops.copyPrimal ordinary rounded else rounded

/-- Scaled sums of the matrix products of one batch slice, the kernel of `scaledProducts`.

One product serves the forward pass or the VJP and two serve the JVP's joint contraction, and
`scaleFirst` scales the left operand before the product, the VJP's convention. On a supported
carrier the checked arithmetic follows the ordinary left-fold schedule within and between products.
An entry that loses range or absorbs a nonzero term is replayed from the exact coefficient trees of
every product and the scale, then rounded once, and without finite encodings of its inputs it keeps
the ordinary result. At `Dual α` an entry keeps its ordinary primal where only the tangent
arithmetic loses range or absorbs (`Numeric.QuotientArithmetic.merge`). Unsupported carriers compute
the ordinary expression.

The replay belongs to this reference scalar semantics, and an expanded IR or a foreign kernel need
not reproduce it.
-/
def scaledProductsSlice {α : Type} [Storage α] [Context α]
    {m n p groups : Nat} (left : Fin groups → Tensor α [m, n])
    (right : Fin groups → Tensor α [n, p]) (scale : α) (scaleFirst : Bool := false) :
    Tensor α [m, p] :=
  let ops := (inferInstance : Numeric.QuotientArithmetic α)
  if !ops.supported then
    let combined := match groups, left, right with
      | 0, _, _ => Tensor.zeros [m, p]
      | groups + 1, left, right =>
          let product := fun group => Tensor.matmul
            (if scaleFirst then Tensor.scale (left group) scale else left group) (right group)
          (List.finRange groups).foldl (fun total group =>
            total + product group.succ) (product 0)
    if scaleFirst then combined else Tensor.scale combined scale
  else
    Tensor.ofCoordFn fun coordinate =>
      let (total, flags) := match groups, left, right with
        | 0, _, _ => (0, 0)
        | groups + 1, left, right =>
          let product := fun group => (List.finRange n).foldl (fun (total, flags) index =>
            let a := get2 (left group) coordinate.1 index
            let (a, inputFlags) := if scaleFirst then ops.mulWithFlags a scale else (a, 0)
            let (value, productFlags) := ops.mulWithFlags a
              (get2 (right group) index coordinate.2.1)
            let (next, sumFlags) := ops.addWithFlags total value
            let stalled := (value != 0 && next == total).toNat
            (next, flags ||| inputFlags ||| productFlags ||| sumFlags ||| stalled))
            ((0 : α), (0 : Nat))
          (List.finRange groups).foldl (fun (total, flags) group =>
              let (part, partFlags) := product group.succ
              let (next, sumFlags) := ops.addWithFlags total part
              let stalled := (part != 0 && next == total).toNat
              (next, flags ||| partFlags ||| sumFlags ||| stalled)) (product 0)
      let (ordinary, scaleFlags) := if scaleFirst then (total, 0)
        else ops.mulWithFlags total scale
      if flags ||| scaleFlags == 0 then ordinary else ops.merge (flags ||| scaleFlags) ordinary
        ((replayProducts? left right scale ordinary coordinate.1 coordinate.2.1).getD ordinary)

/-- On an unsupported carrier, a one-product slice is the matrix product scaled afterwards, or
with `scaleFirst` the product of the scaled left operand. -/
theorem scaledProductsSlice_one {α : Type} [Storage α] [Context α]
    (h : Numeric.QuotientArithmetic.supported (α := α) = false) {m n p : Nat}
    (a : Tensor α [m, n]) (b : Tensor α [n, p]) (scale : α) (scaleFirst : Bool) :
    scaledProductsSlice (fun _ : Fin 1 => a) (fun _ => b) scale scaleFirst =
      if scaleFirst then Tensor.matmul (Tensor.scale a scale) b
      else Tensor.scale (Tensor.matmul a b) scale := by
  cases scaleFirst <;> simp [scaledProductsSlice, h]

/-- On an unsupported carrier, the JVP's product-rule slice is `matmul da b + matmul a db` scaled
afterwards, or with `scaleFirst` the same sum with each left operand scaled before its product. -/
theorem scaledProductsSlice_two {α : Type} [Storage α] [Context α]
    (h : Numeric.QuotientArithmetic.supported (α := α) = false) {m n p : Nat}
    (a da : Tensor α [m, n]) (b db : Tensor α [n, p]) (scale : α) (scaleFirst : Bool) :
    scaledProductsSlice (fun i : Fin 2 => if i.val == 0 then da else a)
        (fun i => if i.val == 0 then b else db) scale scaleFirst =
      if scaleFirst then
        Tensor.matmul (Tensor.scale da scale) b + Tensor.matmul (Tensor.scale a scale) db
      else Tensor.scale (Tensor.matmul da b + Tensor.matmul a db) scale := by
  cases scaleFirst <;> simp [scaledProductsSlice, h, List.finRange_succ]

/-- Scaled sums of matrix products over a shared batch prefix, used by attention's forward and
differential rules: each entry is the entry of `scaledProductsSlice` on the batch slices of the
operands at its batch coordinate. -/
def scaledProducts {α : Type} [Storage α] [Context α]
    {batch : Shape} {m n p groups : Nat}
    (left : Fin groups → Tensor α (batch ++ [m, n]))
    (right : Fin groups → Tensor α (batch ++ [n, p])) (scale : α) (scaleFirst : Bool := false) :
    Tensor α (batch ++ [m, p]) :=
  Tensor.ofCoordFn fun c =>
    let split := Shape.Coord.appendEquiv batch [m, p]
      c
    scaledProductsSlice (fun group => (left group).batchSlice split.1)
      (fun group => (right group).batchSlice split.1) scale scaleFirst split.2

/-- An entry of `scaledProducts` is the entry of `scaledProductsSlice` on the batch slices at its
batch coordinate. -/
theorem scaledProducts_apply {α : Type} [Storage α] [Context α] {batch : Shape}
    {m n p groups : Nat} (left : Fin groups → Tensor α (batch ++ [m, n]))
    (right : Fin groups → Tensor α (batch ++ [n, p])) (scale : α) (scaleFirst : Bool)
    (c : (batch ++ [m, p]).Coord) :
    scaledProducts left right scale scaleFirst c =
      let split := Shape.Coord.appendEquiv batch [m, p]
        c
      scaledProductsSlice (fun group => (left group).batchSlice split.1)
        (fun group => (right group).batchSlice split.1) scale scaleFirst split.2 :=
  Tensor.get_ofCoordFn _ c

/-- A left fold of tensor sums, read at one coordinate, is the fold of the entries there. -/
private theorem foldl_add_apply {α β : Type} [Storage α] [Add α] {s : Shape}
    (f : β → Tensor α s) (c : s.Coord) :
    ∀ (l : List β) (t : Tensor α s),
      (l.foldl (fun total g => total + f g) t) c = l.foldl (fun total g => total + f g c) (t c)
  | [], _ => rfl
  | _ :: l, t => by
      simp only [List.foldl_cons]
      rw [foldl_add_apply f c l, Tensor.add_apply]

/-- Entry `(i, j)` of `scaledProductsSlice` reads only row `i` of each left operand and column `j`
of each right operand, in both of its branches and in the replay: operands that agree there give
the same entry. -/
theorem scaledProductsSlice_congr {α : Type} [Storage α] [Context α]
    {m n p m' p' groups : Nat} {left : Fin groups → Tensor α [m, n]}
    {right : Fin groups → Tensor α [n, p]} {left' : Fin groups → Tensor α [m', n]}
    {right' : Fin groups → Tensor α [n, p']} (scale : α) (scaleFirst : Bool)
    {i : Fin m} {j : Fin p} {i' : Fin m'} {j' : Fin p'}
    (hl : ∀ g k, get2 (left g) i k = get2 (left' g) i' k)
    (hr : ∀ g k, get2 (right g) k j = get2 (right' g) k j') :
    scaledProductsSlice left right scale scaleFirst (i, j, PUnit.unit) =
      scaledProductsSlice left' right' scale scaleFirst (i', j', PUnit.unit) := by
  have hreplay : ∀ ordinary, replayProducts? left right scale ordinary i j =
      replayProducts? left' right' scale ordinary i' j' := by
    intro ordinary
    simp only [replayProducts?, productCoefficients?, hl, hr]
  unfold scaledProductsSlice
  by_cases hs : (inferInstance : Numeric.QuotientArithmetic α).supported
  · simp only [hs, Bool.not_true, Bool.false_eq_true, ite_false, Tensor.get_ofCoordFn]
    cases groups with
    | zero => rfl
    | succ g => simp only [hl, hr, hreplay]
  · simp only [hs, Bool.not_false, ite_true]
    have hrow : ∀ (A : Tensor α [m, n]) (A' : Tensor α [m', n]) (B : Tensor α [n, p])
        (B' : Tensor α [n, p']), (∀ k, get2 A i k = get2 A' i' k) →
        (∀ k, get2 B k j = get2 B' k j') →
        (Tensor.matmul A B) (i, j, PUnit.unit) = (Tensor.matmul A' B') (i', j', PUnit.unit) := by
      intro A A' B B' ha hb
      rw [Tensor.matmul_apply, Tensor.matmul_apply]
      simp only [ha, hb]
    have hscale : ∀ g k, get2 (Tensor.scale (left g) scale) i k =
        get2 (Tensor.scale (left' g) scale) i' k := by
      intro g k
      simp only [get2_eq_apply, Tensor.scale, Tensor.map_apply] at hl ⊢
      rw [hl]
    cases groups with
    | zero =>
        cases scaleFirst <;>
          simp [Tensor.scale, Tensor.map_apply]
    | succ g =>
        cases scaleFirst
        · simp only [Bool.false_eq_true, ite_false, Tensor.scale,
            Tensor.map_apply, foldl_add_apply, hrow _ _ _ _ (hl _) (hr _)]
        · simp only [ite_true, foldl_add_apply, hrow _ _ _ _ (hscale _) (hr _)]

/-- `scaledProducts` computed one outer batch index at a time, without reading a slice per entry.
The operands of every product are evaluated once per batch index (into an array, read by
`Tensor.readArray`) before the
fold of `scaledProductsSlice` reads them entry by entry, so a slice is copied once, not once per
multiply-add, and the cost is that of the products. -/
def scaledProductsFast {α : Type} [Storage α] [Context α]
    {batch : Shape} {m n p groups : Nat}
    (left : Fin groups → Tensor α (batch ++ [m, n]))
    (right : Fin groups → Tensor α (batch ++ [n, p])) (scale : α) (scaleFirst : Bool := false) :
    Tensor α (batch ++ [m, p]) :=
  match batch with
  | .scalar =>
      let lefts : Array (Tensor α [m, n]) := Array.ofFn left
      let rights : Array (Tensor α [n, p]) := Array.ofFn right
      scaledProductsSlice (Tensor.readArray lefts Array.size_ofFn)
        (Tensor.readArray rights Array.size_ofFn) scale scaleFirst
  | .dim _ _ => Tensor.stackLeading fun index =>
      let lefts := Array.ofFn fun group => (left group).unstack index
      let rights := Array.ofFn fun group => (right group).unstack index
      scaledProductsFast (Tensor.readArray lefts Array.size_ofFn)
        (Tensor.readArray rights Array.size_ofFn) scale scaleFirst

/-- Without a batch prefix, `scaledProductsFast` is the slice kernel on the operands. -/
theorem scaledProductsFast_scalar {α : Type} [Storage α] [Context α] {m n p groups : Nat}
    (left : Fin groups → Tensor α (Shape.scalar ++ [m, n]))
    (right : Fin groups → Tensor α (Shape.scalar ++ [n, p])) (scale : α) (scaleFirst : Bool) :
    scaledProductsFast left right scale scaleFirst =
      scaledProductsSlice left right scale scaleFirst := by
  simp only [scaledProductsFast]
  rw [Tensor.readArray_ofFn, Tensor.readArray_ofFn]

/-- Over a leading batch axis, `scaledProductsFast` stacks its values on the slices of the
operands. -/
theorem scaledProductsFast_dim {α : Type} [Storage α] [Context α] {k : Nat} {batch : Shape}
    {m n p groups : Nat} (left : Fin groups → Tensor α (Shape.dim k batch ++ [m, n]))
    (right : Fin groups → Tensor α (Shape.dim k batch ++ [n, p])) (scale : α)
    (scaleFirst : Bool) :
    scaledProductsFast left right scale scaleFirst = Tensor.stackLeading fun index =>
      scaledProductsFast (fun group => (left group).unstack index)
        (fun group => (right group).unstack index) scale scaleFirst := by
  simp only [scaledProductsFast, Tensor.readArray_ofFn]

/-- `scaledProductsFast` computes `scaledProducts`. -/
@[csimp] theorem scaledProducts_eq_scaledProductsFast :
    @scaledProducts = @scaledProductsFast := by
  funext α _ _ batch m n p groups left right scale scaleFirst
  refine Tensor.ext fun c => ?_
  rw [scaledProducts_apply]
  refine (Tensor.batchwise_apply (shapes := Sum.elim (fun _ : Fin groups => [m, n]) fun _ => [n, p])
    (fun inputs => scaledProductsFast (fun group => inputs (.inl group))
      (fun group => inputs (.inr group)) scale scaleFirst)
    (fun _ => scaledProductsFast_dim _ _ scale scaleFirst)
    (fun | .inl group => left group | .inr group => right group) c).trans ?_ |>.symm
  exact congrArg (fun t => Tensor.get t _)
    (scaledProductsFast_scalar (m := m) (n := n) (p := p) _ _ scale scaleFirst)

/-- The checked sum of two partial results `(value, flags)` of a scaled contraction: the sum of the
values, with the flags of both operands and of the addition, and one more when the right value is
nonzero and the sum is the left value. -/
def checkedAdd {α : Type} [Context α] (l r : α × Nat) : α × Nat :=
  let (total, flags) := l
  let (value, valueFlags) := r
  let (next, sumFlags) := (inferInstance : Numeric.QuotientArithmetic α).addWithFlags total value
  (next, flags ||| valueFlags ||| sumFlags ||| (value != 0 && next == total).toNat)

/-- `scale * (a * b)` in the order `order`, the scale after the sum: the slice of `scaledMatmul` in
another order than the left fold. On a supported carrier each entry folds the checked products of
its row and column with `order.fold` from `(0, 0)` and `checkedAdd`, and is replayed exactly and
rounded once by `replayProducts?` when a flag of the fold or of the scaling is set, merged with the
ordinary entry as in the left fold; otherwise it is `Tensor.scale (Tensor.matmul a b order) scale`.
-/
def scaledMatmul.slice {α : Type} [Storage α] [Context α] (order : Tensor.ReduceOrder)
    {m n p : Nat} (a : Tensor α [m, n]) (b : Tensor α [n, p]) (scale : α) : Tensor α [m, p] :=
  let ops := (inferInstance : Numeric.QuotientArithmetic α)
  if !ops.supported then Tensor.scale (Tensor.matmul a b order) scale
  else
    Tensor.ofCoordFn fun coordinate =>
      let (total, flags) := order.fold n checkedAdd (0, 0) fun index =>
        ops.mulWithFlags (get2 a coordinate.1 index) (get2 b index coordinate.2.1)
      let (ordinary, scaleFlags) := ops.mulWithFlags total scale
      if flags ||| scaleFlags == 0 then ordinary else ops.merge (flags ||| scaleFlags) ordinary
        ((replayProducts? (fun _ : Fin 1 => a) (fun _ => b) scale ordinary coordinate.1
          coordinate.2.1).getD ordinary)

/-- `scaledMatmul.slice` at each coordinate of a shared batch prefix. -/
def scaledMatmul.products {α : Type} [Storage α] [Context α] (order : Tensor.ReduceOrder)
    {batch : Shape} {m n p : Nat} (a : Tensor α (batch ++ [m, n]))
    (b : Tensor α (batch ++ [n, p])) (scale : α) : Tensor α (batch ++ [m, p]) :=
  match batch with
  | .scalar => scaledMatmul.slice order a b scale
  | .dim _ _ => Tensor.stackLeading fun index =>
      scaledMatmul.products order (Tensor.unstack a index) (Tensor.unstack b index) scale

/-- `scale` times the matrix product of `left` and `right`, with both batch prefixes broadcast to
`batch`, its sums in the order `order`. In the left fold, the default, it is one `scaledProducts`
contraction, so the scale lies inside the replay of each entry; in another order it is
`scaledMatmul.products`, which replays in the same way. -/
def scaledMatmul {α : Type} [Storage α] [Context α]
    {batchA batchB batch : Shape} {m n p : Nat}
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch)
    (left : Tensor α (batchA ++ [m, n]))
    (right : Tensor α (batchB ++ [n, p])) (scale : α) (order : Tensor.ReduceOrder := .leftFold) :
    Tensor α (batch ++ [m, p]) :=
  match order with
  | .leftFold =>
    have hA := Shape.CanBroadcastTo.concat_right [m, n] broadcastA
    let a := Tensor.broadcast left _ hA.dims hA.broadcastDims
    have hB := Shape.CanBroadcastTo.concat_right [n, p] broadcastB
    let b := Tensor.broadcast right _ hB.dims hB.broadcastDims
    scaledProducts (fun _ : Fin 1 => a) (fun _ => b) scale
  | order =>
    have hA := Shape.CanBroadcastTo.concat_right [m, n] broadcastA
    have hB := Shape.CanBroadcastTo.concat_right [n, p] broadcastB
    scaledMatmul.products order (Tensor.broadcast left _ hA.dims hA.broadcastDims)
      (Tensor.broadcast right _ hB.dims hB.broadcastDims) scale

/-- The tangent `scale * (deltaLeft * right + left * deltaRight)` of `scaledMatmul`. Both
product-rule terms share one replay, so large terms of opposite sign can cancel before rounding. -/
def scaledMatmulJVP {α : Type} [Storage α] [Context α]
    {batchA batchB batch : Shape} {m n p : Nat}
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch)
    (left deltaLeft : Tensor α (batchA ++ [m, n]))
    (right deltaRight : Tensor α (batchB ++ [n, p])) (scale : α) :
    Tensor α (batch ++ [m, p]) :=
  have hA := Shape.CanBroadcastTo.concat_right [m, n] broadcastA
  let a := Tensor.broadcast left _ hA.dims hA.broadcastDims
  let da := Tensor.broadcast deltaLeft _ hA.dims hA.broadcastDims
  have hB := Shape.CanBroadcastTo.concat_right [n, p] broadcastB
  let b := Tensor.broadcast right _ hB.dims hB.broadcastDims
  let db := Tensor.broadcast deltaRight _ hB.dims hB.broadcastDims
  scaledProducts (fun group : Fin 2 => if group.val == 0 then da else a)
    (fun group => if group.val == 0 then b else db) scale

/-- Cotangents of `scaledMatmul`: `scale * gradient * rightᵀ` for `left` and
`scale * leftᵀ * gradient` for `right`, each summed back over its broadcast batch axes, with the
scale inside each product's replay. -/
def scaledMatmulBackward {α : Type} [Storage α] [Context α]
    {batchA batchB batch : Shape} {m n p : Nat}
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch)
    (left : Tensor α (batchA ++ [m, n]))
    (right : Tensor α (batchB ++ [n, p])) (gradient : Tensor α (batch ++ [m, p]))
    (scale : α) : Tensor α (batchA ++ [m, n]) × Tensor α (batchB ++ [n, p]) :=
  have hA := Shape.CanBroadcastTo.concat_right [m, n] broadcastA
  let a := Tensor.broadcast left _ hA.dims hA.broadcastDims
  have hB := Shape.CanBroadcastTo.concat_right [n, p] broadcastB
  let b := Tensor.broadcast right _ hB.dims hB.broadcastDims
  let bt : Tensor α (batch ++ [p, n]) :=
    Tensor.permute b (Shape.adjacentSwap (batch ++ [n, p]) batch.rank) (batch ++ [p, n])
  let transposed : Tensor α (batch ++ [n, m]) :=
    Tensor.permute a (Shape.adjacentSwap (batch ++ [m, n]) batch.rank) (batch ++ [n, m])
  (Tensor.broadcastBackward hA.dims hA.broadcastDims
      (scaledProducts (fun _ : Fin 1 => gradient) (fun _ => bt) scale),
    Tensor.broadcastBackward hB.dims hB.broadcastDims
      (scaledProducts (fun _ : Fin 1 => transposed) (fun _ => gradient) scale))

/-- One row of the centered softmax pullback, replayed from the exact coefficients of its incoming
gradient by `Softmax.replayVecBackward?` under the conditions `flags` and anchored at the pivot of
`weights`. -/
def replayVecBackwardCoefficientsRow? {α : Type} [Storage α] [Context α] {p : Nat}
    (weights ordinary : Tensor α [p]) (flags : Nat)
    (coefficients : Fin p → Option
      (Numeric.CoefficientTree (Numeric.QuotientArithmetic.depth α))) :
    Option (Tensor α [p]) :=
  match p, weights, ordinary, coefficients with
  | 0, _, ordinary, _ => some ordinary
  | p + 1, weights, ordinary, coefficients =>
      let pivot : Fin (p + 1) := Softmax.pivot weights
      Softmax.replayVecBackward? weights ordinary flags coefficients (coefficients pivot)

/-- The exact coefficients of entry `(row, column)` of `left * right` times the same entry of
`factor`, or `none` when an operand has no finite encoding. -/
def weightedProductCoefficients? {α : Type} [Storage α] [Context α] {m n p : Nat}
    (left : Tensor α [m, n]) (right : Tensor α [n, p])
    (factor : Tensor α [m, p]) (row : Fin m) (column : Fin p) :
    Option (Numeric.CoefficientTree (Numeric.QuotientArithmetic.depth α)) := do
  let ops := (inferInstance : Numeric.QuotientArithmetic α)
  let product ← productCoefficients? (fun _ : Fin 1 => left) (fun _ => right) 1 row column
  let coefficient ← ops.encode (get2 factor row column)
  pure (Numeric.CoefficientTree.mul product coefficient)

/-- The exact coefficients of entry `(key, column)` of `(weights ⊙ multiplier)ᵀ * gradient`, both
pointwise factors of every term unrounded, or `none` when an operand has no finite encoding. -/
def weightedValueCoefficients? {α : Type} [Storage α] [Context α] {rows keys width : Nat}
    (weights multiplier : Tensor α [rows, keys]) (gradient : Tensor α [rows, width])
    (key : Fin keys) (column : Fin width) :
    Option (Numeric.CoefficientTree (Numeric.QuotientArithmetic.depth α)) := do
  let ops := (inferInstance : Numeric.QuotientArithmetic α)
  let zero ← ops.encode (0 : α)
  (List.finRange rows).foldl (fun accumulated row => do
    let total ← accumulated
    let p ← ops.encode (get2 weights row key)
    let m ← ops.encode (get2 multiplier row key)
    let g ← ops.encode (get2 gradient row column)
    pure (Numeric.CoefficientTree.add total
      (Numeric.CoefficientTree.mul (Numeric.CoefficientTree.mul p m) g))) (some zero)

/-- Entry `(row, column)` of `left * right` times `factor`, rounded once from the coefficients of
`weightedProductCoefficients?`. An exact zero takes the sign of `ordinary` when that is zero too. -/
@[noinline] def replayWeightedProducts? {α : Type} [Storage α] [Context α] {m n p : Nat}
    (left : Tensor α [m, n]) (right : Tensor α [n, p]) (factor : Tensor α [m, p]) (ordinary : α)
    (row : Fin m) (column : Fin p) : Option α := do
  let ops := (inferInstance : Numeric.QuotientArithmetic α)
  let result ← weightedProductCoefficients? left right factor row column
  let rounded ← ops.decode result
  pure <| if result.primal == 0 && ordinary == 0 then ops.copyPrimal ordinary rounded else rounded

/-- Entry `(key, column)` of `(weights ⊙ multiplier)ᵀ * gradient`, rounded once from the
coefficients of `weightedValueCoefficients?`. An exact zero keeps the sign of a zero `ordinary`. -/
@[noinline] def replayWeightedValues? {α : Type} [Storage α] [Context α] {rows keys width : Nat}
    (weights multiplier : Tensor α [rows, keys]) (gradient : Tensor α [rows, width]) (ordinary : α)
    (key : Fin keys) (column : Fin width) : Option α := do
  let ops := (inferInstance : Numeric.QuotientArithmetic α)
  let total ← weightedValueCoefficients? weights multiplier gradient key column
  let rounded ← ops.decode total
  pure <| if total.primal == 0 && ordinary == 0 then ops.copyPrimal ordinary rounded else rounded

/-- The range flags of an ordinary product that feeds a further map: the flags of every product and
partial sum of the entries of `left * right` in the left fold, with bit `0` where a sum absorbs a
nonzero term (`checkedAdd`), and `0` on an unsupported carrier. Only the flags leave the test, and
the caller keeps its own schedule for the values. -/
def productsRangeFlags {α : Type} [Storage α] [Context α] {m n p : Nat}
    (left : Tensor α [m, n]) (right : Tensor α [n, p]) : Nat :=
  let ops := (inferInstance : Numeric.QuotientArithmetic α)
  if !ops.supported then 0
  else (List.finRange m).foldl (fun flags row => (List.finRange p).foldl (fun flags column =>
    flags ||| ((List.finRange n).foldl (fun total index => checkedAdd total
      (ops.mulWithFlags (get2 left row index) (get2 right index column))) (0, 0)).2) flags) 0

end Attention

/-- Row weights of score matrices with any leading batch axes, as `Tensor.scaledDotProductAttention`
uses them: the last-axis softmax `Softmax.innermost` of each matrix, sharing one optional mask, so
a row with no allowed key has zero weights. -/
@[irreducible] def Attention.weights {α : Type} [Storage α] [Context α]
    {batch : Shape} {rows keys : Nat} (scores : Tensor α (batch ++ [rows, keys]))
    (mask : Option (Tensor Bool [rows, keys]) := none) :
    Tensor α (batch ++ [rows, keys]) :=
  Tensor.ofCoordFn fun c =>
    let split := Shape.Coord.appendEquiv batch [rows, keys]
      c
    Softmax.innermost (scores.batchSlice split.1) mask split.2

/-- An entry of `Attention.weights` is the entry of the last-axis softmax of the score matrix at its
batch coordinate. -/
theorem Attention.weights_apply {α : Type} [Storage α] [Context α] {batch : Shape}
    {rows keys : Nat} (scores : Tensor α (batch ++ [rows, keys]))
    (mask : Option (Tensor Bool [rows, keys])) (c : (batch ++ [rows, keys]).Coord) :
    Attention.weights scores mask c =
      let split := Shape.Coord.appendEquiv batch [rows, keys]
        c
      Softmax.innermost (scores.batchSlice split.1) mask split.2 := by
  unfold Attention.weights
  exact Tensor.get_ofCoordFn _ c

/-- A batch slice of `Attention.weights` is the last-axis softmax of the scores' slice. -/
theorem Attention.batchSlice_weights {α : Type} [Storage α] [Context α] {batch : Shape}
    {rows keys : Nat} (scores : Tensor α (batch ++ [rows, keys]))
    (mask : Option (Tensor Bool [rows, keys])) (p : batch.Coord) :
    (Attention.weights scores mask).batchSlice p =
      Softmax.innermost (scores.batchSlice p) mask :=
  Tensor.ext fun q => by
    rw [Tensor.batchSlice_apply, Attention.weights_apply]
    simp only [Equiv.apply_symm_apply]

/-- `Attention.weights` computed one outer batch index at a time. -/
def Attention.weightsFast {α : Type} [Storage α] [Context α]
    {batch : Shape} {rows keys : Nat} (scores : Tensor α (batch ++ [rows, keys]))
    (mask : Option (Tensor Bool [rows, keys]) := none) :
    Tensor α (batch ++ [rows, keys]) :=
  match batch, scores with
  | .scalar, scores => Softmax.innermost scores mask
  | .dim _ _, scores => Tensor.stackLeading fun i =>
      weightsFast (scores.unstack i) mask

/-- `Attention.weightsFast` computes `Attention.weights`. -/
@[csimp] theorem Attention.weights_eq_weightsFast :
    @Attention.weights = @Attention.weightsFast := by
  funext α _ _ batch rows keys scores mask
  refine Tensor.ext fun c => ?_
  rw [Attention.weights_apply]
  exact Tensor.batchwise_apply (shapes := fun _ : Unit => [rows, keys])
    (fun inputs => Attention.weightsFast (inputs ()) mask) (fun _ => rfl)
    (fun _ => scores) c |>.symm

/-- Mix value rows from saved weights over any leading batch axes: each matrix of weights, times the
matching matrix of `multiplier` when one is given, is multiplied by the value matrix, keeping the
pointwise product before the contraction. -/
@[irreducible] def Attention.weightedValues {α : Type} [Storage α] [Context α]
    {batch : Shape} {rows keys width : Nat}
    (weights : Tensor α (batch ++ [rows, keys]))
    (value : Tensor α (batch ++ [keys, width]))
    (multiplier : Option (Tensor α (batch ++ [rows, keys]))) :
    Tensor α (batch ++ [rows, width]) :=
  Tensor.ofCoordFn fun c =>
    let split := Shape.Coord.appendEquiv batch [rows, width]
      c
    (Tensor.matmul (multiplier.elim (weights.batchSlice split.1) fun multiplier =>
        weights.batchSlice split.1 * multiplier.batchSlice split.1)
      (value.batchSlice split.1)) split.2

/-- The weighted value product at a coordinate: the product of the matrices at its batch
coordinate. -/
theorem Attention.weightedValues_apply {α : Type} [Storage α] [Context α]
    {batch : Shape} {rows keys width : Nat} (weights : Tensor α (batch ++ [rows, keys]))
    (value : Tensor α (batch ++ [keys, width]))
    (multiplier : Option (Tensor α (batch ++ [rows, keys])))
    (c : (batch ++ [rows, width]).Coord) :
    Attention.weightedValues weights value multiplier c =
      let split := Shape.Coord.appendEquiv batch [rows, width]
        c
      (Tensor.matmul (multiplier.elim (weights.batchSlice split.1) fun multiplier =>
          weights.batchSlice split.1 * multiplier.batchSlice split.1)
        (value.batchSlice split.1)) split.2 := by
  unfold Attention.weightedValues
  exact Tensor.get_ofCoordFn _ c

/-- `Attention.weightedValues` computed one outer batch index at a time. -/
def Attention.weightedValuesFast {α : Type} [Storage α] [Context α]
    {batch : Shape} {rows keys width : Nat}
    (weights : Tensor α (batch ++ [rows, keys]))
    (value : Tensor α (batch ++ [keys, width]))
    (multiplier : Option (Tensor α (batch ++ [rows, keys]))) :
    Tensor α (batch ++ [rows, width]) :=
  match batch, weights, value, multiplier with
  | .scalar, weights, value, none => Tensor.matmul weights value
  | .scalar, weights, value, some multiplier => Tensor.matmul (weights * multiplier) value
  | .dim _ _, weights, value, multiplier => Tensor.stackLeading fun i =>
      weightedValuesFast (weights.unstack i) (value.unstack i)
        (multiplier.map (·.unstack i))

/-- `Attention.weightedValuesFast` computes `Attention.weightedValues`. -/
@[csimp] theorem Attention.weightedValues_eq_weightedValuesFast :
    @Attention.weightedValues = @Attention.weightedValuesFast := by
  funext α _ _ batch rows keys width weights value multiplier
  refine Tensor.ext fun c => ?_
  rw [Attention.weightedValues_apply]
  cases multiplier with
  | none =>
    exact Tensor.batchwise_apply
      (shapes := Sum.elim (fun _ : Unit => [rows, keys]) fun _ : Unit => [keys, width])
      (fun inputs => Attention.weightedValuesFast (inputs (.inl ())) (inputs (.inr ())) none)
      (fun _ => rfl) (fun | .inl () => weights | .inr () => value) c |>.symm
  | some multiplier =>
    exact Tensor.batchwise_apply
      (shapes := Sum.elim (fun _ : Bool => [rows, keys]) fun _ : Unit => [keys, width])
      (fun inputs => Attention.weightedValuesFast (inputs (.inl true)) (inputs (.inr ()))
        (some (inputs (.inl false))))
      (fun _ => rfl) (fun | .inl true => weights | .inl false => multiplier | .inr () => value) c
      |>.symm

/-- The `Attention.weightedValuesBackward` kernel on one matrix of each operand, giving the score,
value and multiplier cotangents. On a supported carrier a row whose weights are all zero passes no
gradient, and entries that are zero or at risk of range loss are replayed over finite coefficients,
which carry the output cotangent and the values through the multiplier and the centered softmax.
The conditions of each replay are range flags, so at `Dual α` an entry keeps its ordinary primal
where only the tangent arithmetic meets them (`Numeric.QuotientArithmetic.merge`). Unsupported
scalar carriers use the ordinary local formula. -/
def Attention.weightedValuesBackwardSlice {α : Type} [Storage α] [Context α]
    {rows keys width : Nat} (weights : Tensor α [rows, keys]) (value : Tensor α [keys, width])
    (multiplier : Tensor α [rows, keys]) (gradient : Tensor α [rows, width]) :
    Tensor α [rows, keys] × Tensor α [keys, width] × Tensor α [rows, keys] :=
  let ops := (inferInstance : Numeric.QuotientArithmetic α)
  let active := fun row => !(List.finRange keys).all fun key =>
    Algebraic.isZero (get2 weights row key)
  let gradient := if ops.supported then
    Tensor.stackLeading fun row =>
      if active row then gradient.unstack row else Tensor.zeros [width]
    else gradient
  let transposed := Tensor.permute value
      (Shape.adjacentSwap [keys, width] 0)
      (Shape.swapAdjacentAtDepth [keys, width] 0)
  let upstream := Tensor.matmul gradient transposed
  let upstream := if ops.supported then
    Tensor.stackLeading fun row =>
      if active row then upstream.unstack row else Tensor.zeros [keys]
    else upstream
  let ordinary := backwardFromWeights weights (upstream * multiplier)
    (center := true)
  let multiplierGradient := weights * upstream
  let contractionFlags := Attention.productsRangeFlags gradient transposed
  let scoreGradient := if !ops.supported then ordinary else Tensor.stackLeading fun row =>
    let previous := ordinary.unstack row
    let coefficient := Attention.weightedProductCoefficients? gradient transposed multiplier row
    let flags := (List.finRange keys).foldl (fun flags column =>
      flags ||| (previous.getScalar column == 0).toNat |||
        (ops.addWithFlags (previous.getScalar column) 0).2 |||
        (ops.mulWithFlags (get2 upstream row column) (get2 multiplier row column)).2)
      contractionFlags
    if flags == 0 then previous
    else (Attention.replayVecBackwardCoefficientsRow? (weights.unstack row) previous flags
      coefficient).getD previous
  let multiplierGradient := if !ops.supported then multiplierGradient else
    Tensor.stackLeading fun row => Tensor.stackLeading fun column => Tensor.scalar <|
      let previous := get2 multiplierGradient row column
      let flags := contractionFlags ||| (previous == 0).toNat |||
        (ops.addWithFlags previous 0).2 |||
        (ops.mulWithFlags (get2 weights row column) (get2 upstream row column)).2
      if flags == 0 then previous else ops.merge flags previous
        ((Attention.replayWeightedProducts? gradient transposed weights previous row column).getD
          previous)
  -- Bound once: `scaledProductsSlice` reads its operand for every entry and index.
  let weightedTransposed := Tensor.permute (weights * multiplier)
    (Shape.adjacentSwap [rows, keys] 0)
    (Shape.swapAdjacentAtDepth [rows, keys] 0)
  let valueGradient := Attention.scaledProductsSlice
    (fun _ : Fin 1 => weightedTransposed) (fun _ => gradient) 1
  let valueGradient := if !ops.supported then valueGradient else
    Tensor.stackLeading fun key => Tensor.stackLeading fun column => Tensor.scalar <|
      let previous := get2 valueGradient key column
      let flags := (List.finRange rows).foldl (fun flags row =>
        flags ||| (ops.mulWithFlags (get2 weights row key) (get2 multiplier row key)).2)
        ((previous == 0).toNat ||| (ops.addWithFlags previous 0).2)
      if flags == 0 then previous else ops.merge flags previous
        ((Attention.replayWeightedValues? weights multiplier gradient previous key column).getD
          previous)
  (scoreGradient, valueGradient, multiplierGradient)

/-- Cotangents of normalized scores, values and their differentiable multiplier over any leading
batch axes: each matrix is that of `Attention.weightedValuesBackwardSlice` at its batch
coordinate.
-/
@[irreducible] def Attention.weightedValuesBackward {α : Type} [Storage α] [Context α]
    {batch : Shape} {rows keys width : Nat}
    (weights : Tensor α (batch ++ [rows, keys]))
    (value : Tensor α (batch ++ [keys, width]))
    (multiplier : Tensor α (batch ++ [rows, keys]))
    (gradient : Tensor α (batch ++ [rows, width])) :
    Tensor α (batch ++ [rows, keys]) × Tensor α (batch ++ [keys, width]) ×
      Tensor α (batch ++ [rows, keys]) :=
  (Tensor.ofCoordFn fun c =>
      let split := Shape.Coord.appendEquiv batch [rows, keys]
        c
      (Attention.weightedValuesBackwardSlice (weights.batchSlice split.1) (value.batchSlice split.1)
        (multiplier.batchSlice split.1) (gradient.batchSlice split.1)).1 split.2,
    Tensor.ofCoordFn fun c =>
      let split := Shape.Coord.appendEquiv batch [keys, width]
        c
      (Attention.weightedValuesBackwardSlice (weights.batchSlice split.1) (value.batchSlice split.1)
        (multiplier.batchSlice split.1) (gradient.batchSlice split.1)).2.1 split.2,
    Tensor.ofCoordFn fun c =>
      let split := Shape.Coord.appendEquiv batch [rows, keys]
        c
      (Attention.weightedValuesBackwardSlice (weights.batchSlice split.1) (value.batchSlice split.1)
        (multiplier.batchSlice split.1) (gradient.batchSlice split.1)).2.2 split.2)

/-- The score cotangent at a coordinate: the score cotangent of the matrices at its batch
coordinate. -/
theorem Attention.weightedValuesBackward_fst_apply {α : Type} [Storage α] [Context α]
    {batch : Shape} {rows keys width : Nat} (weights : Tensor α (batch ++ [rows, keys]))
    (value : Tensor α (batch ++ [keys, width]))
    (multiplier : Tensor α (batch ++ [rows, keys]))
    (gradient : Tensor α (batch ++ [rows, width])) (c : (batch ++ [rows, keys]).Coord) :
    (Attention.weightedValuesBackward weights value multiplier gradient).1 c =
      let split := Shape.Coord.appendEquiv batch [rows, keys]
        c
      (Attention.weightedValuesBackwardSlice (weights.batchSlice split.1) (value.batchSlice split.1)
        (multiplier.batchSlice split.1) (gradient.batchSlice split.1)).1 split.2 := by
  unfold Attention.weightedValuesBackward
  exact Tensor.get_ofCoordFn _ c

/-- The value cotangent at a coordinate: the value cotangent of the matrices at its batch
coordinate. -/
theorem Attention.weightedValuesBackward_snd_fst_apply {α : Type} [Storage α] [Context α]
    {batch : Shape} {rows keys width : Nat} (weights : Tensor α (batch ++ [rows, keys]))
    (value : Tensor α (batch ++ [keys, width]))
    (multiplier : Tensor α (batch ++ [rows, keys]))
    (gradient : Tensor α (batch ++ [rows, width])) (c : (batch ++ [keys, width]).Coord) :
    (Attention.weightedValuesBackward weights value multiplier gradient).2.1 c =
      let split := Shape.Coord.appendEquiv batch [keys, width]
        c
      (Attention.weightedValuesBackwardSlice (weights.batchSlice split.1) (value.batchSlice split.1)
        (multiplier.batchSlice split.1) (gradient.batchSlice split.1)).2.1 split.2 := by
  unfold Attention.weightedValuesBackward
  exact Tensor.get_ofCoordFn _ c

/-- The multiplier cotangent at a coordinate: the multiplier cotangent of the matrices at its batch
coordinate. -/
theorem Attention.weightedValuesBackward_snd_snd_apply {α : Type} [Storage α] [Context α]
    {batch : Shape} {rows keys width : Nat} (weights : Tensor α (batch ++ [rows, keys]))
    (value : Tensor α (batch ++ [keys, width]))
    (multiplier : Tensor α (batch ++ [rows, keys]))
    (gradient : Tensor α (batch ++ [rows, width])) (c : (batch ++ [rows, keys]).Coord) :
    (Attention.weightedValuesBackward weights value multiplier gradient).2.2 c =
      let split := Shape.Coord.appendEquiv batch [rows, keys]
        c
      (Attention.weightedValuesBackwardSlice (weights.batchSlice split.1) (value.batchSlice split.1)
        (multiplier.batchSlice split.1) (gradient.batchSlice split.1)).2.2 split.2 := by
  unfold Attention.weightedValuesBackward
  exact Tensor.get_ofCoordFn _ c

/-- `Attention.weightedValuesBackward` computed one outer batch index at a time. -/
def Attention.weightedValuesBackwardFast {α : Type} [Storage α] [Context α]
    {batch : Shape} {rows keys width : Nat}
    (weights : Tensor α (batch ++ [rows, keys]))
    (value : Tensor α (batch ++ [keys, width]))
    (multiplier : Tensor α (batch ++ [rows, keys]))
    (gradient : Tensor α (batch ++ [rows, width])) :
    Tensor α (batch ++ [rows, keys]) × Tensor α (batch ++ [keys, width]) ×
      Tensor α (batch ++ [rows, keys]) :=
  match batch, weights, value, multiplier, gradient with
  | .scalar, weights, value, multiplier, gradient =>
      Attention.weightedValuesBackwardSlice weights value multiplier gradient
  | .dim _ _, weights, value, multiplier, gradient =>
      let results := Array.ofFn fun i => weightedValuesBackwardFast (weights.unstack i)
        (value.unstack i) (multiplier.unstack i) (gradient.unstack i)
      let result := Tensor.readArray results Array.size_ofFn
      (Tensor.stackLeading fun i => (result i).1, Tensor.stackLeading fun i => (result i).2.1,
        Tensor.stackLeading fun i => (result i).2.2)

/-- The inputs of `weightedValuesBackward` as one family over a batch prefix. -/
private abbrev Attention.weightedValuesShapes (rows keys width : Nat) : Fin 4 → Shape :=
  ![[rows, keys], [keys, width], [rows, keys], [rows, width]]

/-- A component of `weightedValuesBackwardFast` at a coordinate: that component of the
kernel on the matrices at its batch coordinate. -/
private theorem Attention.weightedValuesBackwardFast_component_apply {α : Type}
    [Storage α] [Context α]
    {batch : Shape} {rows keys width : Nat} {t : Shape}
    (component : ∀ {batch : Shape},
      Tensor α (batch ++ [rows, keys]) × Tensor α (batch ++ [keys, width]) ×
        Tensor α (batch ++ [rows, keys]) → Tensor α (batch ++ t))
    (outer : ∀ {n : Nat} {batch : Shape}
      (inputs : (i : Fin 4) →
        Tensor α ((Shape.dim n batch) ++ (weightedValuesShapes rows keys width i))),
      component (weightedValuesBackwardFast (inputs 0) (inputs 1) (inputs 2) (inputs 3)) =
        Tensor.stackLeading fun j => component (weightedValuesBackwardFast ((inputs 0).unstack j)
          ((inputs 1).unstack j) ((inputs 2).unstack j) ((inputs 3).unstack j)))
    (weights : Tensor α (batch ++ [rows, keys]))
    (value : Tensor α (batch ++ [keys, width]))
    (multiplier : Tensor α (batch ++ [rows, keys]))
    (gradient : Tensor α (batch ++ [rows, width])) (c : (batch ++ t).Coord) :
    component (weightedValuesBackwardFast weights value multiplier gradient) c =
      let split := Shape.Coord.appendEquiv batch t
        c
      component (batch := .scalar) (weightedValuesBackwardSlice
        (weights.batchSlice split.1) (value.batchSlice split.1) (multiplier.batchSlice split.1)
        (gradient.batchSlice split.1)) split.2 :=
  Tensor.batchwise_apply (shapes := weightedValuesShapes rows keys width)
    (fun inputs => component
      (weightedValuesBackwardFast (inputs 0) (inputs 1) (inputs 2) (inputs 3)))
    outer (fun | 0 => weights | 1 => value | 2 => multiplier | 3 => gradient) c

/-- `Attention.weightedValuesBackwardFast` computes `Attention.weightedValuesBackward`. -/
@[csimp] theorem Attention.weightedValuesBackward_eq_weightedValuesBackwardFast :
    @Attention.weightedValuesBackward = @Attention.weightedValuesBackwardFast := by
  funext α _ _ batch rows keys width weights value multiplier gradient
  refine Prod.ext (Tensor.ext fun c => ?_)
    (Prod.ext (Tensor.ext fun c => ?_) (Tensor.ext fun c => ?_))
  · rw [Attention.weightedValuesBackward_fst_apply]
    exact (weightedValuesBackwardFast_component_apply (fun result => result.1)
      (fun _ => by simp only [weightedValuesBackwardFast, Tensor.readArray_ofFn]; rfl)
      weights value multiplier gradient c).symm
  · rw [Attention.weightedValuesBackward_snd_fst_apply]
    exact (weightedValuesBackwardFast_component_apply (fun result => result.2.1)
      (fun _ => by simp only [weightedValuesBackwardFast, Tensor.readArray_ofFn]; rfl)
      weights value multiplier gradient c).symm
  · rw [Attention.weightedValuesBackward_snd_snd_apply]
    exact (weightedValuesBackwardFast_component_apply (fun result => result.2.2)
      (fun _ => by simp only [weightedValuesBackwardFast, Tensor.readArray_ofFn]; rfl)
      weights value multiplier gradient c).symm

/-- The `Attention.weightedValuesJVP` kernel on one matrix of each operand, from its saved row
weights. Entries that are zero or whose factors or ordinary sum lose range are replayed over finite
coefficients, and at `Dual α` an entry keeps its ordinary primal where only the tangent arithmetic
loses range (`Numeric.QuotientArithmetic.merge`). -/
def Attention.weightedValuesJVPSlice {α : Type} [Storage α] [Context α] {rows keys width : Nat}
    (weights : Tensor α [rows, keys]) (value : Tensor α [keys, width])
    (multiplier deltaScores : Tensor α [rows, keys]) (deltaValue : Tensor α [keys, width])
    (deltaMultiplier : Tensor α [rows, keys]) : Tensor α [rows, width] :=
  let deltaWeights := backwardFromWeights weights deltaScores (center := true)
  let deltaMixed := (deltaWeights * multiplier) + (weights * deltaMultiplier)
  let ordinary := Attention.scaledProductsSlice
    (fun group : Fin 2 => if group.val == 0 then deltaMixed else weights * multiplier)
    (fun group => if group.val == 0 then value else deltaValue) 1
  let ops := (inferInstance : Numeric.QuotientArithmetic α)
  if !ops.supported then ordinary else
    match keys, weights, value, multiplier, deltaScores, deltaValue, deltaMultiplier,
        deltaWeights with
    | 0, _, _, _, _, _, _, _ => ordinary
    | keys + 1, weights, value, multiplier, deltaScores, deltaValue, deltaMultiplier,
        deltaWeights =>
      Tensor.stackLeading fun row =>
        let probabilities := weights.unstack row
        let pivot : Fin (keys + 1) := Softmax.pivot probabilities
        let incoming := fun key => ops.encode (get2 deltaScores row key)
        let normalized := Softmax.vecBackwardCoefficients?
          probabilities incoming (incoming pivot)
        let factorFlags := (List.finRange (keys + 1)).foldl (fun flags key =>
          let dp := get2 deltaWeights row key
          let p := get2 weights row key
          let m := get2 multiplier row key
          let dm := get2 deltaMultiplier row key
          let (first, firstFlags) := ops.mulWithFlags dp m
          let (second, secondFlags) := ops.mulWithFlags p dm
          flags ||| firstFlags ||| secondFlags ||| (ops.addWithFlags first second).2 |||
            (ops.mulWithFlags p m).2 ||| (ops.addWithFlags dp 0).2) 0
        Tensor.stackLeading fun column => Tensor.scalar <|
          let previous := get2 ordinary row column
          let flags := factorFlags ||| (previous == 0).toNat ||| (ops.addWithFlags previous 0).2
          if flags == 0 then previous else ops.merge flags previous <| Option.getD
            (do
              let dp ← normalized
              let zero ← ops.encode (0 : α)
              let total ← (List.finRange (keys + 1)).foldl (fun accumulated key => do
                let total ← accumulated
                let p ← ops.encode (get2 weights row key)
                let m ← ops.encode (get2 multiplier row key)
                let v ← ops.encode (get2 value key column)
                let dm ← ops.encode (get2 deltaMultiplier row key)
                let dv ← ops.encode (get2 deltaValue key column)
                let dp ← dp key
                let mixed := Numeric.CoefficientTree.add
                  (Numeric.CoefficientTree.mul dp m)
                  (Numeric.CoefficientTree.mul p dm)
                let first := Numeric.CoefficientTree.mul mixed v
                let second := Numeric.CoefficientTree.mul
                  (Numeric.CoefficientTree.mul p m) dv
                pure (Numeric.CoefficientTree.add total
                  (Numeric.CoefficientTree.add first second))) (some zero)
              let rounded ← ops.decode total
              pure <| if total.primal == 0 && previous == 0 then
                ops.copyPrimal previous rounded else rounded) previous

/-- Product-rule tangent of the normalized matrix product over any leading batch axes, using its
saved row weights: each matrix is that of `Attention.weightedValuesJVPSlice` at its batch
coordinate. -/
@[irreducible] def Attention.weightedValuesJVP {α : Type} [Storage α] [Context α]
    {batch : Shape} {rows keys width : Nat}
    (weights : Tensor α (batch ++ [rows, keys]))
    (value : Tensor α (batch ++ [keys, width]))
    (multiplier deltaScores : Tensor α (batch ++ [rows, keys]))
    (deltaValue : Tensor α (batch ++ [keys, width]))
    (deltaMultiplier : Tensor α (batch ++ [rows, keys])) :
    Tensor α (batch ++ [rows, width]) :=
  Tensor.ofCoordFn fun c =>
    let split := Shape.Coord.appendEquiv batch [rows, width]
      c
    Attention.weightedValuesJVPSlice (weights.batchSlice split.1) (value.batchSlice split.1)
      (multiplier.batchSlice split.1) (deltaScores.batchSlice split.1)
      (deltaValue.batchSlice split.1) (deltaMultiplier.batchSlice split.1) split.2

/-- An entry of `Attention.weightedValuesJVP` is the entry of `Attention.weightedValuesJVPSlice` on
the matrices at its batch coordinate. -/
theorem Attention.weightedValuesJVP_apply {α : Type} [Storage α] [Context α] {batch : Shape}
    {rows keys width : Nat} (weights : Tensor α (batch ++ [rows, keys]))
    (value : Tensor α (batch ++ [keys, width]))
    (multiplier deltaScores : Tensor α (batch ++ [rows, keys]))
    (deltaValue : Tensor α (batch ++ [keys, width]))
    (deltaMultiplier : Tensor α (batch ++ [rows, keys]))
    (c : (batch ++ [rows, width]).Coord) :
    Attention.weightedValuesJVP weights value multiplier deltaScores deltaValue deltaMultiplier c =
      let split := Shape.Coord.appendEquiv batch [rows, width]
        c
      Attention.weightedValuesJVPSlice (weights.batchSlice split.1) (value.batchSlice split.1)
        (multiplier.batchSlice split.1) (deltaScores.batchSlice split.1)
        (deltaValue.batchSlice split.1) (deltaMultiplier.batchSlice split.1) split.2 := by
  unfold Attention.weightedValuesJVP
  exact Tensor.get_ofCoordFn _ c

/-- `Attention.weightedValuesJVP` computed one outer batch index at a time. -/
def Attention.weightedValuesJVPFast {α : Type} [Storage α] [Context α]
    {batch : Shape} {rows keys width : Nat}
    (weights : Tensor α (batch ++ [rows, keys]))
    (value : Tensor α (batch ++ [keys, width]))
    (multiplier deltaScores : Tensor α (batch ++ [rows, keys]))
    (deltaValue : Tensor α (batch ++ [keys, width]))
    (deltaMultiplier : Tensor α (batch ++ [rows, keys])) :
    Tensor α (batch ++ [rows, width]) :=
  match batch, weights, value, multiplier, deltaScores, deltaValue, deltaMultiplier with
  | .scalar, weights, value, multiplier, deltaScores, deltaValue, deltaMultiplier =>
      Attention.weightedValuesJVPSlice weights value multiplier deltaScores deltaValue
        deltaMultiplier
  | .dim _ _, weights, value, multiplier, deltaScores, deltaValue, deltaMultiplier =>
      Tensor.stackLeading fun i => weightedValuesJVPFast (weights.unstack i) (value.unstack i)
        (multiplier.unstack i) (deltaScores.unstack i) (deltaValue.unstack i)
        (deltaMultiplier.unstack i)

/-- The inputs of `weightedValuesJVP` as one family over a batch prefix. -/
private abbrev Attention.weightedValuesJVPShapes (rows keys width : Nat) : Fin 6 → Shape :=
  ![[rows, keys], [keys, width], [rows, keys], [rows, keys], [keys, width], [rows, keys]]

/-- `Attention.weightedValuesJVPFast` computes `Attention.weightedValuesJVP`. -/
@[csimp] theorem Attention.weightedValuesJVP_eq_weightedValuesJVPFast :
    @Attention.weightedValuesJVP = @Attention.weightedValuesJVPFast := by
  funext α _ _ batch rows keys width weights value multiplier deltaScores deltaValue
    deltaMultiplier
  refine Tensor.ext fun c => ?_
  rw [Attention.weightedValuesJVP_apply]
  exact Tensor.batchwise_apply (shapes := weightedValuesJVPShapes rows keys width)
    (fun inputs => Attention.weightedValuesJVPFast (inputs 0) (inputs 1) (inputs 2) (inputs 3)
      (inputs 4) (inputs 5))
    (fun _ => rfl)
    (fun
      | 0 => weights | 1 => value | 2 => multiplier | 3 => deltaScores | 4 => deltaValue
      | 5 => deltaMultiplier) c |>.symm

/-- FlashAttention's schedule on score matrices with any leading batch axes: every output entry is
`Softmax.onlineAttend` over the blocks of the allowed keys of its score row, in index
order, against its value column times the `multiplier` row when one is given. That average
multiplies each value by its multiplier before the weight, so a product can overflow where its
weighted term does not: in binary64, two keys of equal score with multipliers `2` and `0` and values
`2 ^ 1023` and `0` give `+∞`, and their average is `2 ^ 1023`. With a multiplier, where the average
is not finite, the entry multiplies the weight of each allowed key in the stable softmax of the row
(`Softmax.vec`) by its multiplier and then by its value, as the two-pass schedule does, and sums
these terms over the allowed keys in index order. Where that sum is not finite either, the entry is
the online average. A partial sum can overflow where the entry does not: in binary16, at four keys
of equal score, multipliers `4` and values `40000`, `40000`, `-40000` and `-40000`, the entry is NaN
and the two-pass entry `+∞`, where the output is `0`. A weight below the least subnormal is zero
in both sums, so the term of its key is lost where that term is representable: in binary16 at
scores `0` and `-20`, multipliers `0` and `2` and values `0` and `40000`, the entry is `0`, where
the output is about `1.649e-4`. -/
def Attention.online {α : Type} [Storage α] [Context α] {batch : Shape}
    {rows keys width : Nat} (blocks : Softmax.BlockPartition)
    (scores : Tensor α (batch ++ [rows, keys])) (value : Tensor α (batch ++ [keys, width]))
    (multiplier : Option (Tensor α (batch ++ [rows, keys])))
    (mask : Option (Tensor Bool [rows, keys])) : Tensor α (batch ++ [rows, width]) :=
  Tensor.ofCoordFn fun c =>
    let split := Shape.Coord.appendEquiv batch [rows, width]
      c
    let allowed j := mask.elim true fun mask => mask (split.2.1, j, ())
    let online := Softmax.onlineAttend blocks
      (fun j => scores.batchSlice split.1 (split.2.1, j, ()))
      (fun j => multiplier.elim (value.batchSlice split.1 (j, split.2.2.1, ())) fun multiplier =>
        multiplier.batchSlice split.1 (split.2.1, j, ()) *
          value.batchSlice split.1 (j, split.2.2.1, ()))
      allowed
    Context.orFinite online fun _ => multiplier.elim online fun multiplier =>
      let weights := Softmax.vec ((scores.batchSlice split.1).unstack split.2.1)
        (mask.map (·.unstack split.2.1))
      ((List.finRange keys).filter allowed).foldl (fun sum j =>
        sum + weights.getScalar j * multiplier.batchSlice split.1 (split.2.1, j, ()) *
          value.batchSlice split.1 (j, split.2.2.1, ())) 0

/-- An entry of `Attention.online`: `Softmax.onlineAttend` of the score row and the value column
through it where that is finite. Otherwise, with a multiplier, it is the sum over the allowed keys
of the softmax weight times the multiplier times the value where that sum is finite, and the
online average elsewhere. -/
theorem Attention.online_apply {α : Type} [Storage α] [Context α] {batch : Shape}
    {rows keys width : Nat} (blocks : Softmax.BlockPartition)
    (scores : Tensor α (batch ++ [rows, keys])) (value : Tensor α (batch ++ [keys, width]))
    (multiplier : Option (Tensor α (batch ++ [rows, keys])))
    (mask : Option (Tensor Bool [rows, keys])) (c : (batch ++ [rows, width]).Coord) :
    Attention.online blocks scores value multiplier mask c =
      let split := Shape.Coord.appendEquiv batch [rows, width]
        c
      let allowed j := mask.elim true fun mask => mask (split.2.1, j, ())
      let online := Softmax.onlineAttend blocks
        (fun j => scores.batchSlice split.1 (split.2.1, j, ()))
        (fun j => multiplier.elim (value.batchSlice split.1 (j, split.2.2.1, ())) fun multiplier =>
          multiplier.batchSlice split.1 (split.2.1, j, ()) *
            value.batchSlice split.1 (j, split.2.2.1, ()))
        allowed
      Context.orFinite online fun _ => multiplier.elim online fun multiplier =>
        let weights := Softmax.vec ((scores.batchSlice split.1).unstack split.2.1)
          (mask.map (·.unstack split.2.1))
        ((List.finRange keys).filter allowed).foldl (fun sum j =>
          sum + weights.getScalar j * multiplier.batchSlice split.1 (split.2.1, j, ()) *
            value.batchSlice split.1 (j, split.2.2.1, ())) 0 :=
  Tensor.get_ofCoordFn _ c

end TorchLean

/-! ## Attention over any leading batch axes -/

namespace TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/-- Scaled dot-product attention over any leading batch axes, PyTorch's
`scaled_dot_product_attention`: the softmax over the keys of the scores `scale * query keyᵀ`, with
the entries where `mask` is false blocked, times `weights` when it is given, times `value`. The
scores are `Attention.scaledMatmul`. From there `twoPass` applies
`Attention.weights` and `Attention.weightedValues`, and `online blocks` applies
`Attention.online`. -/
def scaledDotProductAttention {batch : Shape} {rows keys depth width : Nat}
    (query : Tensor α (batch ++ [rows, depth])) (key : Tensor α (batch ++ [keys, depth]))
    (value : Tensor α (batch ++ [keys, width])) (scale : α)
    (mask : Option (Tensor Bool [rows, keys]) := none)
    (weights : Option (Tensor α (batch ++ [rows, keys])) := none)
    (schedule : Softmax.Schedule := .twoPass) : Tensor α (batch ++ [rows, width]) :=
  let scores := Attention.scaledMatmul (Shape.CanBroadcastTo.refl batch)
    (Shape.CanBroadcastTo.refl batch) query
    (Tensor.permute key (Shape.adjacentSwap (batch ++ [keys, depth]) batch.rank)
      (batch ++ [depth, keys])) scale
  match schedule with
  | .twoPass =>
    Attention.weightedValues (Attention.weights scores mask) value weights
  | .online blocks => Attention.online blocks scores value weights mask

/-- The cotangents of the query, key, value and multiplier of `scaledDotProductAttention` for both
schedules (the last zero when `weights` is absent): `Attention.weightedValuesBackward` on the
two-pass weights, multiplier one without `weights`, then `Attention.scaledMatmulBackward` and the
key transpose. -/
def scaledDotProductAttentionBackward {batch : Shape} {rows keys depth width : Nat}
    (query : Tensor α (batch ++ [rows, depth])) (key : Tensor α (batch ++ [keys, depth]))
    (value : Tensor α (batch ++ [keys, width])) (scale : α)
    (mask : Option (Tensor Bool [rows, keys]))
    (weights : Option (Tensor α (batch ++ [rows, keys])))
    (gradient : Tensor α (batch ++ [rows, width])) :
    Tensor α (batch ++ [rows, depth]) × Tensor α (batch ++ [keys, depth]) ×
      Tensor α (batch ++ [keys, width]) × Tensor α (batch ++ [rows, keys]) :=
  let keyTranspose := Tensor.permute key
    (Shape.adjacentSwap (batch ++ [keys, depth]) batch.rank) (batch ++ [depth, keys])
  let scores := Attention.scaledMatmul (Shape.CanBroadcastTo.refl batch)
    (Shape.CanBroadcastTo.refl batch) query keyTranspose scale
  let values := Attention.weightedValuesBackward
    (Attention.weights scores mask) value (weights.getD (Tensor.full _ 1)) gradient
  let products := Attention.scaledMatmulBackward (Shape.CanBroadcastTo.refl batch)
    (Shape.CanBroadcastTo.refl batch) query keyTranspose values.1 scale
  (products.1, Tensor.permute products.2
      (Shape.adjacentSwap (batch ++ [depth, keys]) batch.rank) (batch ++ [keys, depth]),
    values.2.1, weights.elim (Tensor.zeros _) fun _ => values.2.2)

/-- The tangent of `scaledDotProductAttention` for both schedules along the query, key, value and
multiplier tangents (`dWeights` read only when `weights` is given): `Attention.weightedValuesJVP` on
the two-pass weights at the score tangent of `Attention.scaledMatmulJVP`. -/
def scaledDotProductAttentionJVP {batch : Shape} {rows keys depth width : Nat}
    (query : Tensor α (batch ++ [rows, depth])) (key : Tensor α (batch ++ [keys, depth]))
    (value : Tensor α (batch ++ [keys, width])) (scale : α)
    (mask : Option (Tensor Bool [rows, keys]))
    (weights : Option (Tensor α (batch ++ [rows, keys])))
    (dQuery : Tensor α (batch ++ [rows, depth])) (dKey : Tensor α (batch ++ [keys, depth]))
    (dValue : Tensor α (batch ++ [keys, width]))
    (dWeights : Option (Tensor α (batch ++ [rows, keys]))) :
    Tensor α (batch ++ [rows, width]) :=
  let transpose := fun (t : Tensor α (batch ++ [keys, depth])) => Tensor.permute t
    (Shape.adjacentSwap (batch ++ [keys, depth]) batch.rank) (batch ++ [depth, keys])
  let scores := Attention.scaledMatmul (Shape.CanBroadcastTo.refl batch)
    (Shape.CanBroadcastTo.refl batch) query (transpose key) scale
  let dScores := Attention.scaledMatmulJVP (Shape.CanBroadcastTo.refl batch)
    (Shape.CanBroadcastTo.refl batch) query dQuery (transpose key) (transpose dKey) scale
  Attention.weightedValuesJVP (Attention.weights scores mask) value
    (weights.getD (Tensor.full _ 1)) dScores dValue
    (weights.elim (Tensor.zeros _) fun _ => dWeights.getD (Tensor.zeros _))


/-- Without batch axes and without a multiplier, the two-pass `scaledDotProductAttention` is the
last-axis softmax `Softmax.innermost` of the scaled scores of one `Attention.scaledProductsSlice`
contraction, times `value`, at every scalar. -/
theorem scaledDotProductAttention_unbatched {rows keys depth width : Nat}
    (query : Tensor α [rows, depth]) (key : Tensor α [keys, depth])
    (value : Tensor α [keys, width]) (scale : α) (mask : Option (Tensor Bool [rows, keys])) :
    scaledDotProductAttention (batch := []) query key value scale mask =
      Tensor.matmul (Softmax.innermost (Attention.scaledProductsSlice (fun _ : Fin 1 => query)
        (fun _ => Tensor.permute key (Shape.adjacentSwap [keys, depth] 0) [depth, keys]) scale)
          mask) value := by
  have hScores : Attention.scaledMatmul (batch := []) (Shape.CanBroadcastTo.refl [])
      (Shape.CanBroadcastTo.refl []) query
      (Tensor.permute key (Shape.adjacentSwap [keys, depth] 0) [depth, keys]) scale =
      Attention.scaledProductsSlice (fun _ : Fin 1 => query)
        (fun _ => Tensor.permute key (Shape.adjacentSwap [keys, depth] 0) [depth, keys]) scale :=
    Tensor.ext fun c => by
      rw [Attention.scaledMatmul, Attention.scaledProducts_apply]
      simp only [Tensor.broadcast_self, batchSlice_unit]
      rfl
  have hWeights : ∀ scores : Tensor α [rows, keys],
      Attention.weights (batch := []) scores mask = Softmax.innermost scores mask :=
    fun scores => Tensor.ext fun c => by
      rw [Attention.weights_apply]
      simp only [batchSlice_unit]
      rfl
  refine Tensor.ext fun c => ?_
  dsimp only [scaledDotProductAttention]
  rw [Attention.weightedValues_apply]
  simp only [Option.elim_none, batchSlice_unit, hWeights]
  exact congrArg
    (fun scores => Tensor.get (Tensor.matmul (Softmax.innermost scores mask) value) c) hScores

end TorchLean.Tensor

namespace TorchLean

variable {α : Type} [Storage α] [Context α]

/-
  Multi-Head Attention
  Splits input into multiple heads, applies attention, then combines
-/
  /-- Multi-head attention parameters (projection matrices).

PyTorch analogy: the four linear maps of an attention block, `in_proj_weight` split into its three
blocks and `out_proj.weight`, in their layout.

- `Wq`, `Wk`, `Wv` project `dModel -> (numHeads * headDim)`
- `Wo` projects `(numHeads * headDim) -> dModel`

Each weight is stored `[out, in]`, as every linear map's (`Linear`), and projects a row `x` to
`W x` (`MultiheadAttention.project`). The projections have no bias terms, so statements about the
forward and derivative maps show the whole parameterization.
-/
  structure MultiheadAttention (α : Type) [Storage α]
      (numHeads dModel headDim : Nat) where
    /-- Query projection from `dModel` to all attention heads. -/
    queryWeight : Tensor α [(numHeads * headDim), dModel]
    /-- Key projection from `dModel` to all attention heads. -/
    keyWeight : Tensor α [(numHeads * headDim), dModel]
    /-- Value projection from `dModel` to all attention heads. -/
    valueWeight : Tensor α [(numHeads * headDim), dModel]
    /-- Projection from the concatenated heads back to `dModel`. -/
    outputWeight : Tensor α [dModel, (numHeads * headDim)]

/-- The projection of the rows of `x` by `weight`: `Linear.batchForward` along the rows at the zero
bias, so row `i` is `weight (x i) + 0`, the value `Op.linear` gives without a bias. Its
gradients are `Linear.batchBackwardInput` and `Linear.batchBackwardWeight`. -/
def MultiheadAttention.project {α : Type} [Storage α] [Context α] {n inDim outDim : Nat}
    (weight : Tensor α [outDim, inDim]) (x : Tensor α [n, inDim]) : Tensor α [n, outDim] :=
  Linear.batchForward [n] { weight, bias := Tensor.zeros [outDim] } x

/-- Entry `c` of a projection is entry `c.2` of the zero-bias affine map on row `c.1` of `x`, read
as a tensor of `x`'s own shape, so a row of a reshaped or permuted input reads through the
producer's law. -/
theorem MultiheadAttention.project_apply {α : Type} [Storage α] [Context α] {n inDim outDim : Nat}
    (weight : Tensor α [outDim, inDim]) (x : Tensor α [n, inDim]) (c : Shape.Coord [n, outDim]) :
    MultiheadAttention.project weight x c =
      Linear.forward { weight, bias := Tensor.zeros [outDim] } (x.unstack c.1) c.2 :=
  Tensor.stackLeading_apply _ c

/-
  Split tensor into multiple attention heads
-/
  /-- Split `(n, dModel)` into `(numHeads, n, headDim)`.

We store heads as the outermost axis, so a per-head computation is a `Tensor.stackLeading` over
`Fin numHeads`.

A feature coordinate is read as `(head, coordinate-within-head)`: the input is reshaped to
`(n, numHeads, headDim)` and its token and head axes are then swapped. A single reshape to
`(numHeads, n, headDim)` would read the coordinates in the wrong row-major order.
-/
  def MultiheadAttention.splitHeads
    {α : Type} [Storage α]
    {n dModel : Nat}
  (x : Tensor α [n, dModel])
  (numHeads headDim : Nat)
  (h : dModel = numHeads * headDim)
  : Tensor α [numHeads, n, headDim] :=
  let s₁ : Shape := .dim n (.dim dModel .scalar)
  let s₂ : Shape := .dim n (.dim numHeads (.dim headDim .scalar))
  have size_eq : Shape.size s₁ = Shape.size s₂ := by
    change n * (dModel * 1) = n * (numHeads * (headDim * 1))
    rw [h]
    simp
  Tensor.permute (Tensor.reshape x _ size_eq) (s₂.adjacentSwap 0) (s₂.swapAdjacentAtDepth 0)

/-
  Concatenate attention heads back into single tensor
-/
  /-- Combine a tensor of heads back into one `(n, numHeads * headDim)` tensor:
`Tensor.permute` by `Shape.adjacentSwap` exchanges the head and token axes, then `Tensor.reshape`
flattens the last two axes.
-/
  def MultiheadAttention.combineHeads
    {α : Type} [Storage α]
    {n numHeads headDim : Nat}
    (heads : Tensor α [numHeads, n, headDim]) :
    Tensor α [n, (numHeads * headDim)] :=
  let swapped : Tensor α [n, numHeads, headDim] :=
    Tensor.permute heads (Shape.adjacentSwap [numHeads, n, headDim] 0) [n, numHeads, headDim]
  let s₁ : Shape := .dim n (.dim numHeads (.dim headDim .scalar))
  let s₂ : Shape := .dim n (.dim (numHeads * headDim) .scalar)
  have hSize : Shape.size s₁ = Shape.size s₂ := by
    simp [s₁, s₂]
  Tensor.reshape swapped _ hSize

  /-- Multi-head attention of the rows of `query` over the rows of `keyValue`, every head sharing
the optional `mask`:

1. project `query` into `Q` and `keyValue` into `K,V`
2. split the projection dimension into heads
3. run scaled dot-product attention per head, multiplying the scores by `scale`, by default
   `1 / Attention.scaleDenominator headDim`, `1 / √headDim`
4. combine heads back and project with `Wo`

Self-attention of `x` is `MultiheadAttention.forward mha x x mask`.
-/
  def MultiheadAttention.forward
    {α : Type} [Storage α] [Context α]
    {numHeads dModel headDim nQ nK : Nat}
  (mha : MultiheadAttention α numHeads dModel headDim)
  (query : Tensor α [nQ, dModel]) (keyValue : Tensor α [nK, dModel])
  (mask : Option (Tensor Bool [nQ, nK])) (scale : α := 1 / Attention.scaleDenominator headDim) :
  Tensor α [nQ, dModel] :=

  -- Project the inputs to the full-width Q, K and V of all heads.
  let Q := project mha.queryWeight query
  let K := project mha.keyWeight keyValue
  let V := project mha.valueWeight keyValue

  -- Split heads: we represent heads as the outer axis, `(numHeads, nQ, headDim)` for `Q` and
  -- `(numHeads, nK, headDim)` for `K` and `V`.
  let QHeads := splitHeads Q numHeads headDim rfl
  let KHeads := splitHeads K numHeads headDim rfl
  let VHeads := splitHeads V numHeads headDim rfl

  -- Compute attention per head as a tensor indexed by `Fin numHeads`.
  let attentionHeads : Tensor α [numHeads, nQ, headDim] :=
    Tensor.stackLeading (fun headIdx =>
      Tensor.scaledDotProductAttention (batch := []) (Tensor.unstack QHeads headIdx)
        (Tensor.unstack KHeads headIdx) (Tensor.unstack VHeads headIdx) scale mask)

  -- Combine heads back to `(nQ, numHeads * headDim)`.
  let concatenated := combineHeads (α := α) (n := nQ) (numHeads := numHeads)
    (headDim := headDim) attentionHeads

  -- Project the concatenated heads back to the model dimension.
  project mha.outputWeight concatenated

/-- Everything `backward` sends backwards: the gradients of the four projection
matrices, as a `MultiheadAttention`, and the gradient with respect to the attended sequence.

PyTorch analogue of `parameters`: the `.grad` of `nn.MultiheadAttention.in_proj_weight` split into
its three blocks, plus `out_proj.weight.grad`. -/
structure MultiheadAttention.Gradients (n numHeads dModel headDim : Nat) (α : Type)
    [Storage α] where
  /-- Gradients for the four projection matrices. -/
  parameters : MultiheadAttention α numHeads dModel headDim
  /-- Gradient with respect to the input sequence `x`. -/
  input : Tensor α [n, dModel]

/-- Multi-head attention backward pass of `MultiheadAttention.forward mha x x mask`.

Returns gradients for input `x` and all projection matrices `(Wq,Wk,Wv,Wo)`.
The forward intermediates are recomputed locally instead of relying on a global tape. Each head
backpropagates through `Tensor.scaledDotProductAttentionBackward` without batch axes, at the
forward's scale `1 / Attention.scaleDenominator headDim`.
-/
def MultiheadAttention.backward
  {α : Type} [Storage α] [Context α]
  {n numHeads dModel headDim : Nat}
  (mha : MultiheadAttention α numHeads dModel headDim)
  (x : Tensor α [n, dModel])
  (mask : Option (Tensor Bool [n, n]))
  (gradOutput : Tensor α [n, dModel]) :
  Gradients n numHeads dModel headDim α :=

  -- Forward recomputation for intermediate values.
  let Q := project mha.queryWeight x
  let K := project mha.keyWeight x
  let V := project mha.valueWeight x

  let QHeads := splitHeads Q numHeads headDim rfl
  let KHeads := splitHeads K numHeads headDim rfl
  let VHeads := splitHeads V numHeads headDim rfl

  let attentionHeads : Tensor α [numHeads, n, headDim] :=
    Tensor.stackLeading (fun headIdx =>
      Tensor.scaledDotProductAttention (batch := []) (Tensor.unstack QHeads headIdx)
        (Tensor.unstack KHeads headIdx) (Tensor.unstack VHeads headIdx)
        (1 / Attention.scaleDenominator headDim) mask)

  let concatenated := combineHeads (α := α) (n := n) (numHeads := numHeads)
    (headDim := headDim) attentionHeads

  -- Backpropagate through the output projection.
  let gradConcat := Linear.batchBackwardInput [n] mha.outputWeight gradOutput
  let gradOutputWeight := Linear.batchBackwardWeight [n] concatenated gradOutput

  -- Backpropagate through the reshape and axis swap used to combine heads.
  let gradAttentionHeads := splitHeads gradConcat numHeads headDim rfl

  -- Backpropagate independently through each attention head.
  let (gradQHeads, gradKHeads, gradVHeads) :
      Tensor α [numHeads, n, headDim] ×
        Tensor α [numHeads, n, headDim] ×
        Tensor α [numHeads, n, headDim] :=
    let backwardHead (headIdx : Fin numHeads) :=
      Tensor.scaledDotProductAttentionBackward (batch := []) (Tensor.unstack QHeads headIdx)
        (Tensor.unstack KHeads headIdx) (Tensor.unstack VHeads headIdx)
        (1 / Attention.scaleDenominator headDim) mask none
            (Tensor.unstack gradAttentionHeads headIdx)
    let gQ : Fin numHeads → Tensor α [n, headDim] :=
      fun headIdx => (backwardHead headIdx).1
    let gK : Fin numHeads → Tensor α [n, headDim] :=
      fun headIdx => (backwardHead headIdx).2.1
    let gV : Fin numHeads → Tensor α [n, headDim] :=
      fun headIdx => (backwardHead headIdx).2.2.1
    (Tensor.stackLeading gQ, Tensor.stackLeading gK, Tensor.stackLeading gV)

  -- Undo the head split for Q, K, and V.
  let gradQ := combineHeads (α := α) (n := n) (numHeads := numHeads)
    (headDim := headDim) gradQHeads
  let gradK := combineHeads (α := α) (n := n) (numHeads := numHeads)
    (headDim := headDim) gradKHeads
  let gradV := combineHeads (α := α) (n := n) (numHeads := numHeads)
    (headDim := headDim) gradVHeads

  -- Backpropagate through the input projections and add the contributions to the input gradient
  -- from the Q, K, and V branches.
  let gradX := (Linear.batchBackwardInput [n] mha.queryWeight gradQ +
    Linear.batchBackwardInput [n] mha.keyWeight gradK) +
    Linear.batchBackwardInput [n] mha.valueWeight gradV

  { parameters :=
      { queryWeight := Linear.batchBackwardWeight [n] x gradQ
        keyWeight := Linear.batchBackwardWeight [n] x gradK
        valueWeight := Linear.batchBackwardWeight [n] x gradV
        outputWeight := gradOutputWeight }
    input := gradX }

/-- The fieldwise sum of two attention parameter records, which is how the gradients of two
sequences accumulate. -/
def MultiheadAttention.add {numHeads dModel headDim : Nat}
    (first second : MultiheadAttention α numHeads dModel headDim) :
    MultiheadAttention α numHeads dModel headDim :=
  { queryWeight := first.queryWeight + second.queryWeight
    keyWeight := first.keyWeight + second.keyWeight
    valueWeight := first.valueWeight + second.valueWeight
    outputWeight := first.outputWeight + second.outputWeight }

/-- The sum of a list of attention parameter records, such as the parameter gradients of a list of
sequences, added by a left fold from the first. For an empty list it is the zero record shaped like
the projections of `mha`. -/
def MultiheadAttention.sum {numHeads dModel headDim : Nat}
    (mha : MultiheadAttention α numHeads dModel headDim) :
    List (MultiheadAttention α numHeads dModel headDim) →
      MultiheadAttention α numHeads dModel headDim
  | [] =>
      { queryWeight := Tensor.map (fun _ => (0 : α)) mha.queryWeight
        keyWeight := Tensor.map (fun _ => (0 : α)) mha.keyWeight
        valueWeight := Tensor.map (fun _ => (0 : α)) mha.valueWeight
        outputWeight := Tensor.map (fun _ => (0 : α)) mha.outputWeight }
  | first :: rest => rest.foldl add first

/-- `backward` of every `(n, dModel)` sequence along the leading axes `leading`:
each sequence's input gradient at its index, and the parameter gradients of the sequences in
row-major order of the leading axes. -/
def MultiheadAttention.batchBackward
    {n numHeads dModel headDim : Nat}
    (mha : MultiheadAttention α numHeads dModel headDim) (mask : Option (Tensor Bool [n, n])) :
    (leading : Shape) → Tensor α (leading ++ [n, dModel]) →
      Tensor α (leading ++ [n, dModel]) →
      Tensor α (leading ++ [n, dModel]) ×
        List (MultiheadAttention α numHeads dModel headDim)
  | .scalar, x, gradOutput =>
      let gradients := backward mha x mask gradOutput
      (gradients.input, [gradients.parameters])
  | .dim m rest, x, gradOutput =>
      let parts := Array.ofFn fun i : Fin m =>
        batchBackward mha mask rest (Tensor.unstack x i)
          (Tensor.unstack gradOutput i)
      (Tensor.stackLeading fun i => (parts[i.val]'(by simp [parts])).1, parts.toList.flatMap (·.2))

/-- One sequence: its input gradient and its parameter gradients. -/
theorem MultiheadAttention.batchBackward_scalar
    {n numHeads dModel headDim : Nat}
    (mha : MultiheadAttention α numHeads dModel headDim) (mask : Option (Tensor Bool [n, n]))
    (x gradOutput : Tensor α [n, dModel]) :
    batchBackward mha mask .scalar x gradOutput =
      ((backward mha x mask gradOutput).input,
        [(backward mha x mask gradOutput).parameters]) := rfl

/-- Along a leading axis of `m` entries: the input gradient at index `i` is that of the `i`-th
slice, and the parameter gradients are those of the slices in index order. -/
theorem MultiheadAttention.batchBackward_dim
    {n numHeads dModel headDim m : Nat} {rest : Shape}
    (mha : MultiheadAttention α numHeads dModel headDim) (mask : Option (Tensor Bool [n, n]))
    (x gradOutput : Tensor α ((Shape.dim m rest) ++ [n, dModel])) :
    batchBackward mha mask (.dim m rest) x gradOutput =
      (Tensor.stackLeading fun i => (batchBackward mha mask rest
          (Tensor.unstack x i) (Tensor.unstack gradOutput i)).1,
        (List.ofFn fun i => batchBackward mha mask rest
          (Tensor.unstack x i) (Tensor.unstack gradOutput i)).flatMap (·.2)) := by
  simp only [batchBackward, Array.getElem_ofFn, Array.toList_ofFn]

/-- Forward-mode JVP for multi-head attention, along the input tangent `dx` and the parameter
tangent `dmha`.

The rule follows the computational graph of `MultiheadAttention.forward mha x x mask`:

1. project tangents through `Q/K/V` by the product rule, as `Wq dx + dWq x` row by row for the
   queries,
2. split primal and tangent projections into heads,
3. apply `Tensor.scaledDotProductAttentionJVP` without batch axes head-wise,
4. combine head tangents, then differentiate the final output projection.
-/
def MultiheadAttention.jvp
  {α : Type} [Storage α] [Context α]
  {n numHeads dModel headDim : Nat}
  (mha dmha : MultiheadAttention α numHeads dModel headDim)
  (x dx : Tensor α [n, dModel])
  (mask : Option (Tensor Bool [n, n])) :
  Tensor α [n, dModel] :=

  let Q := project mha.queryWeight x
  let K := project mha.keyWeight x
  let V := project mha.valueWeight x

  let dQ := project mha.queryWeight dx + project dmha.queryWeight x
  let dK := project mha.keyWeight dx + project dmha.keyWeight x
  let dV := project mha.valueWeight dx + project dmha.valueWeight x

  let QHeads := splitHeads Q numHeads headDim rfl
  let KHeads := splitHeads K numHeads headDim rfl
  let VHeads := splitHeads V numHeads headDim rfl
  let dQHeads := splitHeads dQ numHeads headDim rfl
  let dKHeads := splitHeads dK numHeads headDim rfl
  let dVHeads := splitHeads dV numHeads headDim rfl

  let attentionHeads : Tensor α [numHeads, n, headDim] :=
    Tensor.stackLeading (fun headIdx =>
      Tensor.scaledDotProductAttention (batch := []) (Tensor.unstack QHeads headIdx)
        (Tensor.unstack KHeads headIdx) (Tensor.unstack VHeads headIdx)
        (1 / Attention.scaleDenominator headDim) mask)

  let dAttentionHeads : Tensor α [numHeads, n, headDim] :=
    Tensor.stackLeading (fun headIdx =>
      Tensor.scaledDotProductAttentionJVP (batch := []) (Tensor.unstack QHeads headIdx)
        (Tensor.unstack KHeads headIdx) (Tensor.unstack VHeads headIdx)
        (1 / Attention.scaleDenominator headDim) mask none (Tensor.unstack dQHeads headIdx)
        (Tensor.unstack dKHeads headIdx) (Tensor.unstack dVHeads headIdx) none)

  let concatenated := combineHeads (α := α) (n := n) (numHeads := numHeads)
    (headDim := headDim) attentionHeads
  let dConcatenated := combineHeads (α := α) (n := n) (numHeads := numHeads)
    (headDim := headDim) dAttentionHeads

  project mha.outputWeight dConcatenated + project dmha.outputWeight concatenated

/-- Self-attention on a single sequence with one head and no mask.

`x` is projected to Q, K and V by `Wq`, `Wk` and `Wv`, attended by
`Tensor.scaledDotProductAttention` at width `projDim` and scale
`1 / Attention.scaleDenominator projDim`, and projected back to `dModel` by `Wo`, each weight
`[out, in]` (`MultiheadAttention.project`).

PyTorch analogue: the core of `nn.MultiheadAttention` / `TransformerEncoderLayer` (ignoring the
batch axis).
-/
def Tensor.selfAttention
  {α : Type} [Storage α] [Context α]
  {n dModel projDim : Nat}
  (x : Tensor α [n, dModel])
  (Wq : Tensor α [projDim, dModel])
  (Wk : Tensor α [projDim, dModel])
  (Wv : Tensor α [projDim, dModel])
  (Wo : Tensor α [dModel, projDim]) :
  Tensor α [n, dModel] := by
  let Q := MultiheadAttention.project Wq x
  let K := MultiheadAttention.project Wk x
  let V := MultiheadAttention.project Wv x
  let attended : Tensor α [n, projDim] :=
    Tensor.scaledDotProductAttention (batch := []) Q K V (1 / Attention.scaleDenominator projDim)
  exact MultiheadAttention.project Wo attended

end TorchLean
