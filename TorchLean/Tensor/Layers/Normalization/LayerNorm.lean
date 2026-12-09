/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Movement
public import TorchLean.Tensor.Reduce
public import TorchLean.Tensor.Elementwise
public import TorchLean.Tensor.Rescale

/-!
# Normalization layers (spec layer)

Shared pieces of TorchLean's normalization layers, and the JVP and VJP of LayerNorm over the last
axis of a matrix. The forward operators over any axes (`Tensor.layerNorm`, `Tensor.rmsNorm`,
`Tensor.batchNorm`, `Tensor.groupNorm`) are in `TorchLean.Tensor.Layers.Normalization`,
and most of them follow one pattern:

- compute per-axis statistics (mean and variance),
- normalize with an `epsilon` for numerical stability,
- apply an affine transform (`gamma`, `beta`) as PyTorch does.

LayerNorm, BatchNorm with batch statistics and GroupNorm divide the centered data by
`Tensor.normalizationScale` before squaring it, so no unscaled square is summed. LayerNorm then
takes the variance of the scaled data, which centers it a second time, and simplifying that second
centering changes floating-point execution. Every standard deviation is the IEEE root of the sum as
it stands, as in PyTorch, so a negative or NaN sum gives NaN.

Reading the definitions as normalization, and their JVPs and VJPs as derivatives, needs a positive
`epsilon` and the laws of real arithmetic, and the scalar-polymorphic definitions do not check
`epsilon`. Over floats the forward, JVP and VJP are separately rounded programs. Their closed forms
are derivatives of the real map, and they need not agree bit for bit with a native backend. We
worked both closed forms out by hand with the chain rule, and `TorchLean.LayerNorm.fderiv_eq_jvp`
and `TorchLean.LayerNorm.adjoint_fderiv_eq_backward` (`TorchLean/NN/Norm/LayerNorm/FDeriv.lean`)
prove them over `ℝ` for positive `epsilon`, `seqLen` and `embedDim`. The definitions themselves
take every extent: an empty matrix has an empty result, and no rows give zero parameter gradients.

## References (papers + PyTorch behavior)

- LayerNorm: Jimmy Lei Ba, Jamie Ryan Kiros and Geoffrey E. Hinton, "Layer Normalization" (2016),
  eqs. (3) and (4) of Sec. 3: https://arxiv.org/abs/1607.06450
- BatchNorm: Sergey Ioffe and Christian Szegedy, "Batch Normalization: Accelerating Deep Network
  Training by Reducing Internal Covariate Shift" (2015), Algorithms 1 and 2:
  https://arxiv.org/abs/1502.03167
- GroupNorm: Yuxin Wu and Kaiming He, "Group Normalization" (2018), eqs. (1), (2), (6) and (7) of
  Sec. 3.1: https://arxiv.org/abs/1803.08494
- RMSNorm: Biao Zhang and Rico Sennrich, "Root Mean Square Layer Normalization", NeurIPS 2019,
  eq. (4) of Sec. 4: https://arxiv.org/abs/1910.07467
- WeightNorm: Tim Salimans and Diederik P. Kingma, "Weight Normalization: A Simple
  Reparameterization to Accelerate Training of Deep Neural Networks" (2016):
  https://arxiv.org/abs/1602.07868

- PyTorch 2.8 LayerNorm: https://docs.pytorch.org/docs/2.8/generated/torch.nn.LayerNorm.html
- PyTorch 2.8 RMSNorm: https://docs.pytorch.org/docs/2.8/generated/torch.nn.RMSNorm.html
- PyTorch 2.8 GroupNorm: https://docs.pytorch.org/docs/2.8/generated/torch.nn.GroupNorm.html
- PyTorch 2.8 BatchNorm modules: https://docs.pytorch.org/docs/2.8/nn.html#normalization-layers
-/

@[expose] public section


namespace TorchLean.Tensor

variable {α : Type} [Storage α] [Context α] {s : Shape}

/-- The scale by which a normalization over `dims` divides the centered fiber `centered` before
squaring it: the IEEE maximum of the fiber's largest magnitude (zero for an empty fiber) and
`sqrt |regularizer|`, with the gradient stopped. -/
def normalizationScale (centered : Tensor α s) (dims : List (Fin s.rank))
    (regularizer : Tensor α (s.reduce dims false)) : Tensor α (s.reduce dims false) :=
  let largest : Tensor α (s.reduce dims false) :=
    if h : ∀ d ∈ dims, 0 < s.extent d then reduce .max (abs centered) dims false fun _ => h
    else full _ 0
  detach (Tensor.maximum largest (Tensor.sqrt (abs regularizer) .clampNegative))

end TorchLean.Tensor

namespace TorchLean
open TorchLean.Tensor
open FloatLib.Numerics (MathFunctions)

variable {α : Type} [Storage α] [Context α]
  [DecidableRel ((· > ·) : α → α → Prop)]

/-- The gradients of an affine normalization with respect to its input, scale and bias. -/
structure Normalization.Gradients (α : Type) [Storage α]
    (inputShape parameterShape : Shape) where
  /-- Gradient with respect to the input being normalized. -/
  input : Tensor α inputShape
  /-- Gradient with respect to the learned multiplicative scale. -/
  scale : Tensor α parameterShape
  /-- Gradient with respect to the learned additive bias. -/
  bias : Tensor α parameterShape
deriving Repr

/-- The scale of each row of `x` that `Normalization.normalizedRows` divides it by:
`Tensor.normalizationScale` of the row less its mean, the larger of its largest magnitude and
`sqrt |epsilon|`. The row mean sums the raw row in `order`. -/
def Normalization.rowScale {rows cols : Nat} (x : Tensor α [rows, cols]) (epsilon : α)
    (order : ReduceOrder := .leftFold) : Tensor α [rows] :=
  let s : Shape := [rows, cols]
  let rowMean := fun t : Tensor α s => Tensor.map (Algebraic.divNat · cols)
    (castShape (reduce .sum t [⟨1, Nat.one_lt_two⟩] false (order := order))
      (Shape.reduce_singleton _ _))
  let spread := fun t : Tensor α [rows] =>
    Tensor.broadcast (s := s.eraseIdx 1) t s _ (s.eraseIdx_broadcastDims 1)
  castShape (Tensor.normalizationScale (x - spread (rowMean x)) [⟨1, Nat.one_lt_two⟩]
      (castShape (Tensor.full [rows] epsilon) (Shape.reduce_singleton s ⟨1, Nat.one_lt_two⟩).symm))
    (Shape.reduce_singleton s ⟨1, Nat.one_lt_two⟩)

/-- The rows of `x` normalized as `Normalization.normalizedRows` normalizes them, with the scale of
row `i` read from entry `i` of `scale`: the row less its mean, divided by its scale and by
`std = sqrt (m + stabilizer)` for the mean `m` of the squared scaled row, recentered first when
`recenter`, every row sum in `order`, with the inverse standard deviation `1 / std / scale` of each
row. The stabilizer is `epsilon / scale / scale` unless it is given. With that stabilizer, at any
scale that bounds the row's magnitudes and `sqrt |epsilon|` the scale cancels in real arithmetic
(`get2_normalizedRows_fst` in `TorchLean.NN.Norm.MatrixEntries`). -/
def Normalization.normalizedRowsWithScale {rows cols : Nat} (x : Tensor α [rows, cols])
    (scale : Tensor α [rows]) (epsilon : α) (recenter : Bool) (order : ReduceOrder := .leftFold)
    (stabilizer : Tensor α [rows] := (Tensor.full [rows] epsilon / scale) / scale) :
    Tensor α [rows, cols] × Tensor α [rows] :=
  let s : Shape := [rows, cols]
  let rowMean := fun t : Tensor α s => Tensor.map (Algebraic.divNat · cols)
    (castShape (reduce .sum t [⟨1, Nat.one_lt_two⟩] false (order := order))
      (Shape.reduce_singleton _ _))
  let spread := fun t : Tensor α [rows] =>
    Tensor.broadcast (s := s.eraseIdx 1) t s _ (s.eraseIdx_broadcastDims 1)
  let scaled := (x - spread (rowMean x)) / spread scale
  let deviation := if recenter then scaled - spread (rowMean scaled) else scaled
  let meanSquare : Tensor α [rows] := rowMean (deviation * deviation)
  let std := Tensor.sqrt (meanSquare + stabilizer)
  (scaled / spread std, (Tensor.full _ 1 / std) / scale)

/-- The rows of `x` normalized as `Tensor.layerNorm` and `Tensor.batchNorm` normalize a fiber, with
the inverse standard deviation `1 / std / scale` of each row: `normalizedRowsWithScale` at each
row's own scale `rowScale`, the row less its mean divided by `scale = Tensor.normalizationScale` of
it and by `std = sqrt (m + epsilon / scale / scale)` for the mean `m` of the squared scaled row,
recentered first when `recenter`, every row sum in `order`. The row mean sums the raw row, which
overflows for a finite row of large entries, and then the row's scale is not finite. In a row whose
scale is not finite, an entry of either result that is not finite is that entry of the same
computation on `x / p`, for `p = 2 ^ (Nat.log2 cols + 2)`, the inverse standard deviation divided by
`p`, where that is finite (`Tensor.orFiniteWhere`). That computation takes `r = sqrt |epsilon| / p`,
the larger of `r` and the row's largest centered entry as its scale, and `(r / scale) ^ 2` with the
sign of `epsilon` in place of `epsilon / scale / scale`, so its scale is positive unless `r` and
every computed centered entry of `x / p` round to zero. At the least subnormal `epsilon` of
binary16, `epsilon / p ^ 2` rounds to zero, and so does `r` for `2 ^ 11` or more entries: a row of
2048 entries `2 ^ 15` gives NaN, `0 / 0`. The sum of 4096 entries `64 / p` stops growing at `8`, so
their centered entries are `1 / 512` and the row normalizes to `2.828125`, not `0`. The inverse
standard deviation `1 / std / scale` of `x / p` is divided by `p` where that is finite, and
otherwise `1 / std` is divided by `p` and then by `scale`, since the first overflows where `scale`
is small: four binary16 entries `40000` at that `epsilon` have `1 / std = 1`, `scale = 2 ^ -16` and
`p = 16`, and the inverse `4096`. Over `ℝ` both computations agree. A row with a finite scale keeps
its result, so a negative `epsilon` that leaves a negative variance gives NaN, as binary64
`[0, 2^-599]` at `epsilon = -2^-1070` does. -/
def Normalization.normalizedRows {rows cols : Nat} (x : Tensor α [rows, cols]) (epsilon : α)
    (recenter : Bool) (order : ReduceOrder := .leftFold) :
    Tensor α [rows, cols] × Tensor α [rows] :=
  let p := 2 ^ (Nat.log2 cols + 2)
  let scale := Normalization.rowScale x epsilon order
  let normal := Normalization.normalizedRowsWithScale x scale epsilon recenter order
  let rescaled := fun _ : Unit =>
    let x := Tensor.map (Algebraic.divNat · p) x
    let root := Tensor.full [rows]
      (Algebraic.divNat (MathFunctions.sqrt (Max.max (Algebraic.abs epsilon) 0)) p)
    let scale := Tensor.detach (Tensor.maximum (Normalization.rowScale x 0 order) root)
    let ratio := root / scale
    let s : Shape := [rows, cols]
    let rowMean := fun t : Tensor α s => Tensor.map (Algebraic.divNat · cols)
      (castShape (reduce .sum t [⟨1, Nat.one_lt_two⟩] false (order := order))
        (Shape.reduce_singleton _ _))
    let spread := fun t : Tensor α [rows] =>
      Tensor.broadcast (s := s.eraseIdx 1) t s _ (s.eraseIdx_broadcastDims 1)
    let scaled := (x - spread (rowMean x)) / spread scale
    let deviation := if recenter then scaled - spread (rowMean scaled) else scaled
    let meanSquare : Tensor α [rows] := rowMean (deviation * deviation)
    let std := Tensor.sqrt (meanSquare + Tensor.map (Algebraic.copysign · epsilon) (ratio * ratio))
    let inverse := Tensor.full _ 1 / std
    (scaled / spread std, orFinite (Tensor.map (Algebraic.divNat · p) (inverse / scale))
      fun _ => Tensor.map (Algebraic.divNat · p) inverse / scale)
  (orFiniteWhere (Tensor.broadcast (s := [rows, cols].eraseIdx 1) scale [rows, cols] _
      (Shape.eraseIdx_broadcastDims [rows, cols] 1)) normal.1 fun _ => (rescaled ()).1,
    orFiniteWhere scale normal.2 fun _ => (rescaled ()).2)

/-- The differential of row normalization applied to `d`, from the normalized rows `xHat` and the
inverse standard deviation `invStd` of each row (`normalizedRows`):
`invStd ⊙ (d - mean(d) - xHat ⊙ mean(d ⊙ xHat))`, each mean over one row, its sum a left fold
divided by `cols` in one `Algebraic.divNat`. A row normalization's tangent and its cotangent both go
through it: `LayerNorm.jvp` and `LayerNorm.backward` on the rows of a `(seqLen, embedDim)` matrix,
`BatchNorm.normalizedJVP` and `BatchNorm.normalizedBackward` on the channel rows of
`[channels, positions]`.

Over `ℝ` the formula is exact, as `xHat` carries `epsilon`: of `d` along `xHat` it keeps the
fraction `epsilon / (var + epsilon)`, `var` the row's variance. Where `var + epsilon` rounds to
`var`, `xHat` is the row normalized without `epsilon` and that fraction is lost, a term below one
rounding of `invStd ⊙ xHat ⊙ mean(d ⊙ xHat)`, since the fraction is then below the unit roundoff.
It can be the whole result: in binary32 the row `[-1, 1]` at `epsilon = 2^-24` along the tangent
`[-2^24, 2^24]` gives `[0, 0]` where the derivative is about `[-0.99999991, 0.99999991]`. -/
def Normalization.rowDifferential {rows cols : Nat} (d xHat : Tensor α [rows, cols])
    (invStd : Tensor α [rows]) : Tensor α [rows, cols] :=
  let s : Shape := [rows, cols]
  let meanD := Tensor.map (Algebraic.divNat · cols)
    (castShape (reduce .sum d [⟨1, Nat.one_lt_two⟩] false) (Shape.reduce_singleton _ _))
  let meanDXHat := Tensor.map (Algebraic.divNat · cols)
    (castShape (reduce .sum (d * xHat) [⟨1, Nat.one_lt_two⟩] false) (Shape.reduce_singleton _ _))
  Tensor.broadcast (s := s.eraseIdx 1) invStd s _ (s.eraseIdx_broadcastDims 1) *
    ((d - Tensor.broadcast (s := s.eraseIdx 1) meanD s _ (s.eraseIdx_broadcastDims 1)) -
      (xHat * Tensor.broadcast (s := s.eraseIdx 1) meanDXHat s _ (s.eraseIdx_broadcastDims 1)))

/-- Backward/VJP of `Tensor.layerNorm` over the last axis of a `(seqLen, embedDim)` matrix, with
named input, scale, and bias gradients, from the forward's normalized rows (`normalizedRows`) with
the statistics summed in `order`. The sums of the gradients are left folds. Every extent is allowed:
with no rows the scale and bias gradients are zero, and with no columns every result is empty. -/
def LayerNorm.backward
  {seqLen embedDim : Nat}
  (input : Tensor α [seqLen, embedDim])
  (scale : Tensor α [embedDim])
  (outputGradient : Tensor α [seqLen, embedDim])
  (epsilon : α := normalizationEpsilon) (order : ReduceOrder := .leftFold) :
  Normalization.Gradients α [seqLen, embedDim] [embedDim] :=

  -- No forward activations are passed in, so the normalized rows are recomputed from `input`.
  let normalized := Normalization.normalizedRows input epsilon true order
  let norm := normalized.1
  let invStd := normalized.2

  have h5 : Shape.CanBroadcastTo (.dim embedDim .scalar) (.dim seqLen (.dim embedDim .scalar)) := by
    apply Shape.CanBroadcastTo.expand_dims
    apply Shape.CanBroadcastTo.dim_eq
    exact Shape.CanBroadcastTo.scalar

  -- Affine parameters are shared across positions, so their gradients sum over axis 0.
  let biasGradient := castShape (reduce .sum outputGradient [⟨0, Nat.two_pos⟩] false)
      (Shape.reduce_singleton _ _)
  let scaleGradient := castShape
      (reduce .sum (outputGradient * norm) [⟨0, Nat.two_pos⟩] false)
      (Shape.reduce_singleton _ _)

  -- ∂L/∂x: the row differential (`Normalization.rowDifferential`) of `outputGradient ⊙ scale`, with
  -- per-position statistics over the feature axis.
  let scaleBroadcast := Tensor.broadcast scale _ h5.dims h5.broadcastDims
  let inputGradient := Normalization.rowDifferential (outputGradient * scaleBroadcast) norm invStd

  { input := inputGradient, scale := scaleGradient, bias := biasGradient }

/--
Forward-mode JVP of `Tensor.layerNorm` over the last axis of a `(seqLen, embedDim)` matrix.

At each sequence position LayerNorm is the map `y = gamma ⊙ xhat + beta` with
`xhat = (x - mean(x)) / sqrt(var(x)+eps)`. Input tangents go through the standard closed form
(`Normalization.rowDifferential`)

`dxhat = invStd ⊙ (dx - mean(dx) - xhat ⊙ mean(dx ⊙ xhat))`,

and affine tangents add `xhat ⊙ dgamma + dbeta`. Its reverse-mode counterpart is
`LayerNorm.backward`, and both take the normalized rows and inverse standard deviations of the
forward from `normalizedRows`, with the statistics summed in `order`. The sums of the tangents are
left folds. Every extent is allowed; with no rows or no columns the tangent is empty.
-/
def LayerNorm.jvp
  {seqLen embedDim : Nat}
  (x tangent : Tensor α [seqLen, embedDim])
  (gamma dgamma _beta dbeta : Tensor α [embedDim])
  (epsilon : α := normalizationEpsilon) (order : ReduceOrder := .leftFold) :
  Tensor α [seqLen, embedDim] :=

  let normalized := Normalization.normalizedRows x epsilon true order
  let norm := normalized.1
  let dnorm := Normalization.rowDifferential tangent norm normalized.2

  have h5 : Shape.CanBroadcastTo (.dim embedDim .scalar) (.dim seqLen (.dim embedDim .scalar)) := by
    apply Shape.CanBroadcastTo.expand_dims
    apply Shape.CanBroadcastTo.dim_eq
    exact Shape.CanBroadcastTo.scalar

  let gammaBroadcast := Tensor.broadcast gamma _ h5.dims h5.broadcastDims
  let dgammaBroadcast := Tensor.broadcast dgamma _ h5.dims h5.broadcastDims
  let dbetaBroadcast := Tensor.broadcast dbeta _ h5.dims h5.broadcastDims
  ((dnorm * gammaBroadcast) + (norm * dgammaBroadcast)) +
    dbetaBroadcast

end TorchLean
