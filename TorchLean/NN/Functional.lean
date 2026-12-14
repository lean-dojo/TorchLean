/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Program
public import TorchLean.NN.Ops.Tensor
public import TorchLean.Tensor.Layers.Conv.Window
public import TorchLean.Tensor.Shape.Broadcast
public import TorchLean.Tensor.Movement.Positions

@[expose] public section

open TorchLean.Shape (rank size size_append)

namespace TorchLean
namespace nn.functional

open TorchLean.Tensor
open Ops

/-!
# Functional Core

The functional operations built from the primitive `Ops` API: prefix-polymorphic layers,
elementwise helpers, broadcasting, embedding lookup, reductions and dropout. `linear`,
convolution, pooling, normalization and attention accept any prefix shape without separate batched
variants: `linear`, convolution and attention record one operator at the prefix, pooling one with
the unit window along the prefix (`Shape.Window.leading`), and layer normalization and transposed
convolution one on the prefix flattened to one axis. Convolution and pooling take the geometry of a
layer's `Shape.Window`: kernel extents, strides, padding before and after each axis, and dilations.
Eager and typed graph execution share them, so each stays close to the primitive operation it
wraps, and `nn.functional` exports them.
-/

/-! ## Prefix-polymorphic derived operations -/

/-- The affine map `W x + b` of the final axis of `input`, independently over any prefix shape,
with the weight in the layout `[outDim, inDim]` of `Linear`, as one `Op.linear` node at the
input's leading shape. Without a `bias` the bias is a zero constant, and in a binary format adding
it returns `W x` unchanged: each entry of `W x` is a sum folded from `+0`, so it is never `-0`, and
adding `+0` changes no other value.

PyTorch analogue: `torch.nn.functional.linear(input, weight, bias)`. -/
def linear {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {leadingShape : Shape} {inDim outDim : Nat}
    (input : Ref (m := m) (α := α) (leadingShape ++ [inDim]))
    (weight : Ref (m := m) (α := α) [outDim, inDim])
    (bias : Option (Ref (m := m) (α := α) [outDim]) := none) :
    m (Ref (m := m) (α := α) (leadingShape ++ [outDim])) := do
  let bias ← match bias with
    | none => Ops.const (m := m) (α := α) (Tensor.zeros [outDim])
    | some bias => pure bias
  Ops.apply (m := m) (α := α) (.linear (lead := leadingShape)) (weight, bias, input, ())

/-- Rank-polymorphic convolution over channels-first inputs with any prefix shape, with the kernel
extents, strides, padding before and after each axis and dilations of `window`. The weight is
`(outC, inC / groups, kernel...)` with the window's kernel extents: with `groups` (PyTorch's
`groups`, default 1) the input and output channels split into that many groups, each output group
reading only its input group, and `groups = inC` is the depthwise convolution. The geometry is valid
(`valid`, `Shape.ConvDims.Valid`, of one sample): positive kernel extents, strides and dilations,
and `groups` positive, dividing `outC`, with `inC = groups * kernelIn`. Without a `bias` the bias is
zero. It is one `Op.conv` node at the input's leading shape, whose batch axis stands for the prefix.

PyTorch analogue: `torch.nn.functional.conv{d}d(input, weight, bias, stride, padding, dilation,
groups)`, on an unbatched input when the prefix is empty, where PyTorch pads both sides of an axis
alike. -/
def conv {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {leadingShape : Shape} {d inC outC kernelIn : Nat} {inSpatial : Tensor Nat [d]}
    (window : Shape.Window d)
    (input : Ref (m := m) (α := α)
      (leadingShape ++ (inC :: inSpatial.to (List Nat))))
    (weight : Ref (m := m) (α := α)
      (outC :: kernelIn :: List.ofFn window.kernel))
    (bias : Option (Ref (m := m) (α := α) [outC]) := none)
    (groups : Nat := 1)
    (valid : (Shape.ConvDims.channelsFirst (n := 1) (c := inC) (o := outC) (i := kernelIn)
      (spatial := inSpatial.to (List Nat)) (kernel := List.ofFn window.kernel)
      (by simp)).Valid
      (fun j => window.stride (Fin.cast (by simp) j)) (fun _ => 1)
      (fun j => window.dilation (Fin.cast (by simp) j)) groups 1) :
    m (Ref (m := m) (α := α)
      (leadingShape ++ (outC :: (window.convOutputSpatial inSpatial).to (List Nat)))) := do
  let bias ← match bias with
    | none => Ops.const (m := m) (α := α) (Tensor.zeros [outC])
    | some bias => pure bias
  -- The batch axis of the convolution stands for the whole prefix (`lead := leadingShape`).
  Ops.apply (m := m) (α := α)
    (.conv (Shape.ConvDims.channelsFirst (n := leadingShape.size) (c := inC) (o := outC)
        (i := kernelIn) (spatial := inSpatial.to (List Nat))
        (kernel := List.ofFn window.kernel) (by simp))
      (fun j => window.stride (Fin.cast (by simp) j))
      (fun j => window.padLow (Fin.cast (by simp) j))
      (fun j => window.padHigh (Fin.cast (by simp) j))
      (fun j => window.dilation (Fin.cast (by simp) j)) groups
      (lead := leadingShape) rfl rfl
      (congrArg (fun t => leadingShape ++ t.drop 1)
        (Shape.conv_channelsFirst (n := leadingShape.size) (I := kernelIn) window inSpatial)).symm
      { valid with batchGroups_dvd_batch := Nat.one_dvd _ })
    (weight, bias, input, ())

/-- Rank-polymorphic transpose convolution over channels-first inputs with any prefix shape, with
the geometry of `window` and `outputPadding` more cells after each spatial axis. The weight is
`(inC, outC / groups, kernel...)` with the window's kernel extents: with `groups` the input and
output channels split into that many groups, each output group reading only its input group, and
`hGroups` states that the groups have `outC` output channels in total. Without a `bias` the bias is
a zero constant. It is one `Op.convTranspose` node whose batch axis is the flattened prefix,
between reshapes of the input and the output at that axis. The zero bias, the reshapes and the
transposed convolution form one transaction (`Ops.atomic`): a rejected call leaves the eager tape
unchanged.

PyTorch analogue: `torch.nn.functional.conv_transpose{d}d(input, weight, bias, stride, padding,
output_padding, groups, dilation)`, on an unbatched input when the prefix is empty. -/
def convTranspose {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {leadingShape : Shape} {d inC kernelOut outC : Nat} {inSpatial : Tensor Nat [d]}
    (window : Shape.Window d)
    (input : Ref (m := m) (α := α)
      (leadingShape ++ (inC :: inSpatial.to (List Nat))))
    (weight : Ref (m := m) (α := α)
      (inC :: kernelOut :: List.ofFn window.kernel))
    (bias : Option (Ref (m := m) (α := α) [outC]) := none)
    (groups : Nat := 1) (outputPadding : Fin d → Nat := fun _ => 0)
    (hGroups : groups * kernelOut = outC := by first | omega | rfl) :
    m (Ref (m := m) (α := α)
      (leadingShape ++ (outC ::
          (window.transposedOutputSpatial inSpatial outputPadding).to (List Nat)))) := do
  -- The prefix becomes the batch axis, of extent one without a prefix, as for an unbatched input.
  Ops.atomic (m := m) (α := α) do
    let bias ← match bias with
      | none => Ops.const (m := m) (α := α) (Tensor.zeros [outC])
      | some bias => pure bias
    let batched ← Ops.apply (m := m) (α := α)
      (.reshape (t := leadingShape.size :: inC :: inSpatial.to (List Nat))
        (size_append _ _)) (input, ())
    let y ← Ops.apply (m := m) (α := α)
      (.convTranspose (Shape.ConvDims.channelsFirst (n := leadingShape.size) (c := inC) (o := inC)
          (i := kernelOut) (spatial := inSpatial.to (List Nat))
          (kernel := List.ofFn window.kernel) (by simp)).swapKernel
        (fun j => window.stride (Fin.cast (by simp) j))
        (fun j => window.padLow (Fin.cast (by simp) j))
        (fun j => window.padHigh (Fin.cast (by simp) j))
        (fun j => outputPadding (Fin.cast (by simp) j))
        (fun j => window.dilation (Fin.cast (by simp) j)) groups)
      (weight, Ref.cast (m := m) (α := α) (by rw [← hGroups]; rfl) bias, batched, ())
    Ops.apply (m := m) (α := α)
      (.reshape ((congrArg Shape.size (Shape.convTranspose_channelsFirst (n := leadingShape.size)
          (inC := inC) (kernelOut := kernelOut) groups window inSpatial outputPadding)).trans
        (by
          rw [← hGroups]
          exact (size_append leadingShape (groups * kernelOut ::
            (window.transposedOutputSpatial inSpatial outputPadding).to (List Nat))).symm)))
      (y, ())

/-- Rank-polymorphic pooling `op` over channels-first inputs with any prefix shape, with the
geometry of `window` along the spatial axes, in ceil mode when `ceilMode` holds: one `Op.pool` node
whose window is the unit window along the prefix and the channel axis (`Shape.Window.leading`),
which pools each sample (`Tensor.pool_concat`). The maximum `.max` skips the padding cells, and the
average `.avg countIncludePad` counts the padding cells of its window when `countIncludePad` holds
and only the input cells otherwise.

PyTorch analogue: `torch.nn.functional.max_pool{d}d(input, kernel_size, stride, padding, dilation,
ceil_mode)` at `.max`, and `torch.nn.functional.avg_pool{d}d(input, kernel_size, stride, padding,
ceil_mode, count_include_pad)` at `.avg count_include_pad`. -/
def pool {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {leadingShape : Shape} {d channels : Nat} {inSpatial : Tensor Nat [d]}
    (op : PoolOp) (window : Shape.Window d)
    (input : Ref (m := m) (α := α)
      (leadingShape ++ (channels :: inSpatial.to (List Nat))))
    (ceilMode : Bool := false) :
    m (Ref (m := m) (α := α)
      (leadingShape ++
        (channels :: (window.poolOutputSpatial inSpatial ceilMode).to (List Nat)))) :=
  Ref.cast (m := m) (α := α) (Shape.pool_leading_channelsFirst leadingShape channels window
      inSpatial ceilMode (by simp [Shape.rank_eq_length])) <$>
    Ops.apply (m := m) (α := α)
      (.pool op (Shape.Window.leading leadingShape
        (window.cast (by simp [Shape.rank_eq_length])).cons) ceilMode)
      (input, ())

/-- Rank-polymorphic smooth maximum pooling at temperature `temp` over channels-first inputs with
any prefix shape, as one `Op.smoothMaxPool` node with the unit window along the prefix and the
channel axis, as `pool`. -/
def smoothMaxPool {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {leadingShape : Shape} {d channels : Nat} {inSpatial : Tensor Nat [d]}
    (window : Shape.Window d)
    (input : Ref (m := m) (α := α)
      (leadingShape ++ (channels :: inSpatial.to (List Nat)))) (temp : α)
    (ceilMode : Bool := false) :
    m (Ref (m := m) (α := α)
      (leadingShape ++
        (channels :: (window.poolOutputSpatial inSpatial ceilMode).to (List Nat)))) :=
  Ref.cast (m := m) (α := α) (Shape.pool_leading_channelsFirst leadingShape channels window
      inSpatial ceilMode (by simp [Shape.rank_eq_length])) <$>
    Ops.apply (m := m) (α := α)
      (.smoothMaxPool (Shape.Window.leading leadingShape
        (window.cast (by simp [Shape.rank_eq_length])).cons) ceilMode)
      (input, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar temp)), ())

/--
Layer normalization of `x` over its trailing axes `normalized`, with a scale and bias of shape
`normalized` shared across the `leading` axes (PyTorch's `F.layer_norm(x, normalized)`): one
`Op.layerNorm`. Every extent is allowed, and an empty input has an empty output.
-/
def layerNorm {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Ops (m := m) (α := α)] [Functor m]
    {leading normalized : Shape}
    (x : Ref (m := m) (α := α) (leading ++ normalized))
    (weight bias : Ref (m := m) (α := α) normalized)
    (eps : α := normalizationEpsilon) :
    m (Ref (m := m) (α := α) (leading ++ normalized)) :=
  Ops.apply (m := m) (α := α)
    (.layerNorm (seqLen := leading.size) (embedDim := normalized.size) (lead := leading)
      (normalized := normalized) rfl rfl rfl)
    (x, weight, bias, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar eps)), ())

/-- Scaled dot-product attention `softmax (scale · q kᵀ) v` over any leading batch axes, through the
registered `Op.scaledDotProductAttention`: an optional mask of allowed score entries, shared by the
batch, at the operator's Boolean port (a recorded mask, such as a comparison's output, or constant
data, `Ops.dataConst`), and the softmax schedule. The scale defaults to `1 /
Attention.scaleDenominator depth`, the inverse square root of the depth.

PyTorch analogue: `torch.nn.functional.scaled_dot_product_attention(query, key, value,
attn_mask=mask, scale=scale)` with a Boolean mask and no dropout.
-/
def scaledDotProductAttention {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Ops (m := m) (α := α)] [Functor m]
    {batch : Shape} {rows keys depth width : Nat}
    (query : Ref (m := m) (α := α) (batch ++ [rows, depth]))
    (key : Ref (m := m) (α := α) (batch ++ [keys, depth]))
    (value : Ref (m := m) (α := α) (batch ++ [keys, width]))
    (mask : Option (Ops.DataRef (m := m) (α := α) Bool [rows, keys]) := none)
    (scale : α := 1 / Attention.scaleDenominator depth)
    (schedule : Softmax.Schedule := .twoPass) :
    m (Ref (m := m) (α := α) (batch ++ [rows, width])) :=
  Ops.apply (m := m) (α := α)
    (.scaledDotProductAttention (batch := batch) (rows := rows) (keys := keys) (depth := depth)
      (width := width) (Op.Masking.of mask) schedule)
    (query, key, value, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar scale)),
      Op.maskArgs mask)

/-- Self-attention over any prefix shape, with an optional mask of allowed score entries at the
operator's Boolean port (recorded or constant data) and an optional output-feature bias; each
projection weight is `[out, in]`, as `linear`'s. -/
def multiheadAttention {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {leadingShape : Shape} {n numHeads dModel headDim : Nat} (hN : n ≠ 0)
    (wq wk wv : Ref (m := m) (α := α) [numHeads * headDim, dModel])
    (wo : Ref (m := m) (α := α) [dModel, numHeads * headDim])
    (x : Ref (m := m) (α := α) (leadingShape ++ [n, dModel]))
    (mask : Option (Ops.DataRef (m := m) (α := α) Bool [n, n]) := none)
    (outputBias : Option (Ref (m := m) (α := α) [dModel]) := none) :
    m (Ref (m := m) (α := α) (leadingShape ++ [n, dModel])) := do
  let output ← do
    match batchEq : leadingShape.size with
    | 0 =>
        Ops.const (m := m) (α := α)
          (s := leadingShape ++ [n, dModel])
          (Tensor.full (leadingShape ++ [n, dModel]) (0 : α))
    | batch + 1 => do
        let xFlat ← Ops.apply (m := m) (α := α)
            (.reshape (s := leadingShape ++ [n, dModel]) (t := [batch + 1, n, dModel]) (by
            simp [Shape.size_append, batchEq])) (x, ())
        let yFlat ← Ops.apply (m := m) (α := α)
          (.multiheadAttention (batch := [batch + 1]) (n := n) (numHeads := numHeads)
            (dModel := dModel) (headDim := headDim) hN (Op.Masking.of mask))
          (wq, wk, wv, wo, xFlat, Op.maskArgs mask)
        Ops.apply (m := m) (α := α)
            (.reshape (s := [batch + 1, n, dModel]) (t := leadingShape ++ [n, dModel]) (by
            simp [Shape.size_append, batchEq])) (yFlat, ())
  match outputBias with
  | none => pure output
  | some bias => do
      let cb : Shape.CanBroadcastTo [dModel] (leadingShape ++ [n, dModel]) := by
        simpa only [List.append_assoc, List.cons_append, List.nil_append] using
          Shape.canBroadcastTo_concat_right (leadingShape ++ [n]) [dModel]
      let biasFull ← Ops.apply (m := m) (α := α)
        (.broadcast cb.dims cb.broadcastDims) (bias, ())
      Ops.apply (m := m) (α := α) .add (output, biasFull, ())

/-! ## Elementwise helpers -/

/--
Elementwise square: $x\mapsto x^2$, one application of `Op.square`, whose pullback and tangent
`2 x g` are rounded once (`Tensor.squareBackward`).

PyTorch analogue: `torch.square`.
-/
def square {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Ops (m := m) (α := α)] [Functor m]
    {s : Shape} (x : Ref (m := m) (α := α) s) : m (Ref (m := m) (α := α) s) :=
  Ops.apply (m := m) (α := α) (.square (s := s)) (x, ())

/--
`x` where it is finite and `y` elsewhere, entry by entry; a NaN of `y` passes through at every
entry. It is `y` clamped to `[x, x]` where `x` is finite and to `[-∞, ∞]` elsewhere, by
`Op.nanToNum`, `Op.maximum` and `Op.minimum`, which the CUDA tape runs on device buffers with no
condition tensor. A finite `x` comes back exactly, the sign of a zero included. The cotangent and
the tangent reach `x` where it is finite and `y` elsewhere, except at the ties of the two extrema,
which split them: where `y` equals a finite `x` a quarter of each reaches `y`, and where `x` is not
finite and `y` is infinite a half. The operand not taken still
receives a zero cotangent, which its pullback turns into a NaN where it multiplies by an infinite
intermediate: a zero cotangent of `u * v` at `u = ∞` gives `v` the gradient `0 * ∞`.

PyTorch analogue: `torch.where(torch.isfinite(x), x, y)` where `y` has no NaN.
-/
def whereFinite {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s : Shape} (x y : Ref (m := m) (α := α) s) : m (Ref (m := m) (α := α) s) := do
  let negInf := Ops.dataConst (m := m) (α := α) (Tensor.scalar (-(1 / 0) : α))
  let posInf := Ops.dataConst (m := m) (α := α) (Tensor.scalar ((1 / 0) : α))
  let below ← Ops.apply (m := m) (α := α) (.nanToNum (s := s))
    (x, .data negInf, .data negInf, .data negInf, ())
  let above ← Ops.apply (m := m) (α := α) (.nanToNum (s := s))
    (x, .data posInf, .data posInf, .data posInf, ())
  Ops.apply (m := m) (α := α) (.minimum (s := s))
    ((← Ops.apply (m := m) (α := α) (.maximum (s := s)) (y, below, ())), above, ())

/-! ## Elementwise transcendentals for scientific forward models

Scientific forward models often combine affine terms with `exp`, `log`, `sin` or `cos`. The affine
helpers below are exported through `nn.functional`, and the transcendentals are the registered
operators `Op.exp`, `Op.log`, `Op.sin` and `Op.cos`, applied with `Ops.apply`. Each has a
registered backward rule, so a forward equation written once as a pure function can be
differentiated with reverse-mode `jacrev` and `grad`.

PyTorch analogues: `torch.exp`, `torch.log`, `torch.sin`, `torch.cos`, and `c·x` / `c·x + k` via
`torch.mul`/`torch.add` against scalars. -/

/-!
`Op.log` checks no input values (`Op.validate_eq_ok`). The eager CPU tape (`Tape.apply`), the IR
evaluator (`IR.Graph.eval`) and the typed graph nodes (`TypedGraph.GraphM.opNode_forward`)
accept every input and compute its forward map `Tensor.log` (`Op.rule?_log`). At `Float` and
`Float32` that map is `Float.log` and `Float32.log`: `-∞` at `+0` and at `-0`, NaN below zero and
at NaN, and `+∞` at `+∞`, the values of IEEE 754-2019 9.2 and 6.2. The CUDA tape runs LibTorch's
`aten::log` (`LibTorch.Buffer.log`) with no check, and the CUDA math library specifies the same
values for it. Over `ℝ` the map is `Real.log`, with `Real.log 0 = 0` and
`Real.log |x| = Real.log x` (`Real.log_zero`, `Real.log_abs`), so `Real.exp (Real.log x) = x`
needs `0 < x` (`Real.exp_log`). Use `Op.safeLogSoftplus`, which computes `log (softplus x + ε)` for
a frozen scalar input `ε`, when a model needs an epsilon-protected log-like operation.
-/

/-- Add a constant scalar $c$ to every element: $x\mapsto x+c$. The constant is recorded with
`Ops.const` at scalar shape and broadcast to `s`. -/
def shift {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s : Shape} (x : Ref (m := m) (α := α) s) (c : α) : m (Ref (m := m) (α := α) s) := do
  let cs ← Ops.const (m := m) (α := α) (s := Shape.scalar)
    (Tensor.scalar c)
  let cb ← Ops.apply (m := m) (α := α)
      (.broadcast (s := Shape.scalar) (t := s) (Shape.scalar_canBroadcastTo s).dims
        (Shape.scalar_canBroadcastTo s).broadcastDims) (cs, ())
  Ops.apply (m := m) (α := α) (.add (s := s)) (x, cb, ())

/-- Scalar affine map $x\mapsto xc+k$: `Op.scale` by `c`, then `shift` by `k`. -/
def affine {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s : Shape} (x : Ref (m := m) (α := α) s) (c k : α) : m (Ref (m := m) (α := α) s) := do
  let sx ← Ops.apply (m := m) (α := α) (.scale (s := s))
      (x, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar c)), ())
  shift (m := m) (α := α) (s := s) sx k

/-! ## Detach

Models stop gradients with the registered operator, `Ops.apply .detach (x, ())`, as
`VQVAE.Autograd.codebookLoss` does; the straight-through boundary of a VQ-VAE is the operator
`Op.straightThrough`. -/


/-! ## Broadcasting helpers -/

/-- Broadcast `x` to `t`, returning `x` itself with no broadcast node when `s = t`. -/
def broadcastTo {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s t : Shape} [Shape.BroadcastTo s t]
    (x : Ref (m := m) (α := α) s) : m (Ref (m := m) (α := α) t) :=
  if h : s = t then
    pure (h ▸ x)
  else
    Ops.apply (m := m) (α := α)
        (.broadcast (s := s) (t := t) (Shape.BroadcastTo.proof).dims
          (Shape.BroadcastTo.proof).broadcastDims) (x, ())

/-- The tensor of shape `s` with every entry `c`, as one scalar constant broadcast to `s`
(`Op.broadcast`): a backend receives one scalar from the host whatever `s`, and the CUDA tape fills
the buffer on the device. Its value is `Tensor.full s c` under every interpreter, since a broadcast
reads its one scalar at every coordinate, and it carries no gradient. A constant of the full shape
(`Ops.const (Tensor.full s c)`) would be built and uploaded at every call instead. -/
def full {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (s : Shape) (c : α) : m (Ref (m := m) (α := α) s) := do
  let scalar ← Ops.const (m := m) (α := α) (Tensor.full Shape.scalar c)
  Ops.apply (m := m) (α := α)
    (.broadcast (s := Shape.scalar) (t := s) (Shape.scalar_canBroadcastTo s).dims
      (Shape.scalar_canBroadcastTo s).broadcastDims) (scalar, ())

/-- Broadcast `x` and `y` to their common broadcast shape `t` (`Shape.broadcastShape?`), which
instance search computes from the operand shapes, and apply the elementwise operator `op` there.
A result beyond the common shape is a separate `broadcastTo` of the result. -/
def broadcastBinary {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s₁ s₂ t : Shape} [common : Shape.CommonBroadcast s₁ s₂ t]
    (op : Op [.value t, .value t] [.value t]) [Op.Supported α op]
    (x : Ref (m := m) (α := α) s₁) (y : Ref (m := m) (α := α) s₂) :
    m (Ref (m := m) (α := α) t) :=
  haveI : Shape.BroadcastTo s₁ t := ⟨common.left⟩
  haveI : Shape.BroadcastTo s₂ t := ⟨common.right⟩
  do
    let xb ← broadcastTo (m := m) (α := α) (s := s₁) (t := t) x
    let yb ← broadcastTo (m := m) (α := α) (s := s₂) (t := t) y
    Ops.apply (m := m) (α := α) op (xb, yb, ())

/--
Broadcasting add: `x + y` at the common broadcast shape of the operands (`broadcastBinary`).

PyTorch analogue: `torch.add` (broadcasting semantics).
-/
def add {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s₁ s₂ t : Shape} [Shape.CommonBroadcast s₁ s₂ t]
    (x : Ref (m := m) (α := α) s₁) (y : Ref (m := m) (α := α) s₂) :
    m (Ref (m := m) (α := α) t) :=
  broadcastBinary (m := m) (α := α) (.add (s := t)) x y

/--
Broadcasting multiply: `x * y` at the common broadcast shape of the operands (`broadcastBinary`).

PyTorch analogue: `torch.mul` (broadcasting semantics).
-/
def mul {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s₁ s₂ t : Shape} [Shape.CommonBroadcast s₁ s₂ t]
    (x : Ref (m := m) (α := α) s₁) (y : Ref (m := m) (α := α) s₂) :
    m (Ref (m := m) (α := α) t) :=
  broadcastBinary (m := m) (α := α) (.mul (s := t)) x y

/-! ## Indexing helpers -/

/--
Embedding lookup for a tensor of bounded token ids of any shape `s`: the registered `Op.embedding`,
the rows of the table at the ids with the embedding width appended to the axes of `s`. Its pullback
adds each upstream row into its table row, in row-major order of the ids. The element type
`Fin vocabularySize` makes an out-of-range token unrepresentable.

PyTorch analogue: `torch.nn.functional.embedding(ids, weight)`.
-/
def embedding {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Ops (m := m) (α := α)] [Functor m]
    {vocabularySize embeddingWidth : Nat} {s : Shape}
    (indices : Ops.DataRef
      (m := m) (α := α) (Fin vocabularySize) s)
    (weight : Ref (m := m) (α := α) [vocabularySize, embeddingWidth]) :
    m (Ref (m := m) (α := α) (s ++ [embeddingWidth])) :=
  Ops.apply (m := m) (α := α)
    (.embedding (num := vocabularySize) (dim := embeddingWidth) (t := s)) (weight, indices, ())

/-- At its first axis, a shape is that axis's extent followed by the other axes: the layout
`indexSelect` reads without moving an axis. -/
theorem eq_extent_cons_eraseIdx {s : Shape} (dim : Fin s.rank) (h : dim.val = 0) :
    s = s.extent dim :: s.eraseIdx dim := by
  obtain ⟨d, hd⟩ := dim
  simp only at h
  subst h
  cases s with
  | scalar => simp [Shape.rank_eq_length] at hd
  | dim e rest => rfl

/--
The entries of `x` at `indices` along `dim`, the selected axis first: entry `(k, c)` is the entry
of `x` at index `indices[k]` along `dim` and at `c` along the other axes, in their order. The axis
moves to the front (`Op.permute` by `dim.cycleRange.symm`, no node when it is first), the rows of
the `[extent, rest]` matrix view are read at `indices` (`Op.embedding`) and the result is viewed at
`count :: s.eraseIdx dim`. So the index data is the `count` entries of `indices`, not one index
tuple per output entry (`Tensor.selectIndices`, the gather of `Shape.selectBatch`), whatever the
shape and axis. The pullback adds each output cotangent row into its selected row, in order of
`indices` (`Op.embedding`'s), then moves the axis back.

PyTorch analogue: `torch.index_select(x, dim, indices).movedim(dim, 0)`.
-/
def indexSelect {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s : Shape} (x : Ref (m := m) (α := α) s) (dim : Fin s.rank) {count : Nat}
    (indices : Tensor (Fin (s.extent dim)) [count]) :
    m (Ref (m := m) (α := α) (count :: s.eraseIdx dim)) := do
  let front : Ref (m := m) (α := α) (s.extent dim :: s.eraseIdx dim) ←
    if h : dim.val = 0 then pure (Ref.cast (eq_extent_cons_eraseIdx dim h) x)
    else
      Ops.apply (m := m) (α := α)
        (.permute (s := s) dim.cycleRange.symm (s.extent dim :: s.eraseIdx dim)
          (Shape.permute_cycleRange_symm s dim).symm) (x, ())
  let table ← Ops.apply (m := m) (α := α)
    (.reshape (s := s.extent dim :: s.eraseIdx dim)
      (t := [s.extent dim, Shape.size (s.eraseIdx dim)]) (by simp)) (front, ())
  let rows ← embedding (m := m) (α := α) (Ops.dataConst (m := m) (α := α) indices) table
  Ops.apply (m := m) (α := α)
    (.reshape (s := [count] ++ [Shape.size (s.eraseIdx dim)]) (t := count :: s.eraseIdx dim)
      (by simp)) (rows, ())

/-- The `length` entries of `x` from `start` along `dim`, the other axes whole: `Op.slice` with
step `1`. PyTorch analogue: `torch.narrow(x, dim, start, length)`. -/
def narrow {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s : Shape} (x : Ref (m := m) (α := α) s) (dim : Fin s.rank) (start length : Nat)
    (h : start + length ≤ s.extent dim := by simp [Shape.extent]) :
    m (Ref (m := m) (α := α) (s.set dim length)) :=
  Ref.cast (Shape.slice_singleton s dim start length) <$>
    Ops.apply (m := m) (α := α)
      (.slice (s := s) [dim] [start] [start + length] [1]
        (Shape.sliceValid_singleton s dim start length h)) (x, ())

/-- The entries `start, ..., start + width - 1` of the axis after the leading shape `lead`, for an
operand of shape `lead ++ n :: tail`, the other axes whole: one `Op.slice` with step `1`, `narrow`
at axis `lead.length` with the result shape `lead ++ width :: tail`. PyTorch analogue:
`torch.narrow(x, len(lead), start, width)`. -/
def narrowAfter {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {lead tail : Shape} {n : Nat}
    (x : Ref (m := m) (α := α) (lead ++ Shape.dim n tail)) (start width : Nat)
    (h : start + width ≤ n) :
    m (Ref (m := m) (α := α) (lead ++ Shape.dim width tail)) :=
  have axis : lead.length < (lead ++ Shape.dim n tail).rank := by simp [Shape.dim, Shape.rank]
  have extent : (lead ++ Shape.dim n tail).extent ⟨lead.length, axis⟩ = n := by
    simp [Shape.extent]
  have shape : (lead ++ Shape.dim n tail).slice [⟨lead.length, axis⟩] [start] [start + width] [1] =
      lead ++ Shape.dim width tail := by
    rw [Shape.slice_singleton]
    exact Shape.set_append_rank lead tail n width
  Ref.cast shape <$> Ops.apply (m := m) (α := α)
    (.slice (s := lead ++ Shape.dim n tail) [⟨lead.length, axis⟩] [start] [start + width] [1]
      (Shape.sliceValid_singleton _ _ start width (by rw [extent]; exact h))) (x, ())

/-- `x` followed by `y` along the axis after the leading shape `lead`, for operands of shapes
`lead ++ a :: tail` and `lead ++ b :: tail`: one `Op.cat` at axis `lead.length`. PyTorch analogue:
`torch.cat((x, y), dim=len(lead))`. -/
def catAfter {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {lead tail : Shape} {a b : Nat}
    (x : Ref (m := m) (α := α) (lead ++ Shape.dim a tail))
    (y : Ref (m := m) (α := α) (lead ++ Shape.dim b tail)) :
    m (Ref (m := m) (α := α) (lead ++ Shape.dim (a + b) tail)) := do
  have set (k : Nat) :
      (lead ++ Shape.dim 0 tail).set lead.length k = lead ++ Shape.dim k tail := by
    simp [Shape.dim]
  let joined ← Ops.apply (m := m) (α := α)
    (.cat (s := lead ++ Shape.dim 0 tail) ⟨lead.length, by simp [Shape.dim, Shape.rank]⟩ [a, b])
    ((set a).symm ▸ x, (set b).symm ▸ y, ())
  pure (set (a + b) ▸ joined)

/-! ## Reductions -/

/-- The shape of `sum` and `mean` over the axes `dims` of a tensor of shape `s`, every axis when
`dims` is `none`: the scalar shape, or `s.reduce` with the reduced axes kept at extent one when
`keepdim`. -/
@[reducible] def reductionShape (s : Shape) : Option (List (Fin s.rank)) → Bool → Shape
  | none, false => Shape.scalar
  | dims, keepdim => s.reduce (dims.getD (List.finRange s.rank)) keepdim

/-- Sum over the axes `dims`, every axis when `dims` is `none`, keeping the reduced axes at extent
one when `keepdim`: one `Op.reduce .sum`, each fiber added from zero in the order `order`.

PyTorch analogue: `torch.sum(x, dim, keepdim)`, with `dim=None` as `none`.
-/
def sum {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s : Shape} (x : Ref (m := m) (α := α) s) (dims : Option (List (Fin s.rank)) := none)
    (keepdim : Bool := false) (order : Tensor.ReduceOrder := .leftFold) :
    m (Ref (m := m) (α := α) (reductionShape s dims keepdim)) :=
  match dims, keepdim with
  | none, false =>
      Ref.cast (Shape.reduce_finRange s) <$> Ops.apply (m := m) (α := α)
        (.reduce (s := s) .sum (List.finRange _) false
          (fun h => by rcases h with h | h <;> cases h) order) (x, ())
  | none, true => Ops.apply (m := m) (α := α)
      (.reduce (s := s) .sum (List.finRange _) true
        (fun h => by rcases h with h | h <;> cases h) order) (x, ())
  | some dims, keepdim => Ops.apply (m := m) (α := α)
      (.reduce (s := s) .sum dims keepdim (fun h => by rcases h with h | h <;> cases h) order)
      (x, ())

/-- Mean over the axes `dims`, every axis when `dims` is `none`, keeping the reduced axes at extent
one when `keepdim`: one `Op.mean`, each sum, added in the order `order`, divided once by the count
of its entries.

An empty reduction divides by one and returns its zero sum. `torch.mean` returns NaN there.

PyTorch analogue: `torch.mean(x, dim, keepdim)`, with `dim=None` as `none`.
-/
def mean {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s : Shape} (x : Ref (m := m) (α := α) s) (dims : Option (List (Fin s.rank)) := none)
    (keepdim : Bool := false) (order : Tensor.ReduceOrder := .leftFold) :
    m (Ref (m := m) (α := α) (reductionShape s dims keepdim)) :=
  match dims, keepdim with
  | none, false =>
      Ref.cast (Shape.reduce_finRange s) <$>
        Ops.apply (m := m) (α := α) (.mean (s := s) (List.finRange _) false order) (x, ())
  | none, true => Ops.apply (m := m) (α := α) (.mean (s := s) (List.finRange _) true order) (x, ())
  | some dims, keepdim => Ops.apply (m := m) (α := α) (.mean (s := s) dims keepdim order) (x, ())

/-- `c · S` for a scalar coefficient `c`, where `total k` is `k · S` with `k` applied to each
summand of `S` before the reduction, as in `Σ_i k |w_i|` or `Σ_i (k w_i) w_i`.

With `L` the largest of `1`, `c` and `-c` and `t` the clamp of `c` to `[-1, 1]`, so that `c = t L`
exactly, the value is `t · total L` where that is finite and `L · total t` elsewhere. A first run of
`t · total L`, cut from the tape by `Op.detach`, decides: `whereFinite` picks the two factors by it
and `total` runs once more on the inner one, so no pullback runs through the form not taken, where a
zero cotangent would meet an overflowed intermediate as `0 · ∞`. Over `ℝ` both forms are `c S` when
`total` is linear in `k`. `L` is the scalar's `maximum`, which keeps its first operand `1` at a tie,
rather than `max |c| 1`, so that `c = t L` holds also where the order compares real parts and the
absolute value is the magnitude, as for `ComplexScalar`: at `c = 2i` it gives `L = 1` and `t = 2i`,
where `max |c| 1 = 2` would give `4i`. For `|c| ≤ 1` the first form multiplies by `c` once, after
the reduction, so summands that `c` would round to zero one by one still count: at the least
subnormal `c` and the summands `1/2` and `1/2` it is `c`, where `Σ_i c t_i` is `0`. The second
multiplies each summand by `c`, so it keeps a sum whose unscaled form overflows: at `c = 1/2` and
two summands of the largest finite value `M` it is `M`. For `|c| > 1` the first form multiplies each
summand by `|c|`, so it keeps a summand whose unscaled form underflows: at `c = -2^600` and the
summand `(k w) w` at `w = 2^-600` it is `-2^-600`. The second multiplies by `|c|` after the
reduction, so it keeps a summand that `|c|` would overflow first: at `c = 2^1023` and the summand
`(k u) v` at `u = 4` and `v = 1/8` it is `2^1022`.

The gradient and the tangent are those of the form the value takes. Its pullback sends `t g` or
`L g` to the sum, where the summands meet the other factor, so where a summand's derivative
involves no sum, as in the penalties above, a gradient entry at the cotangent `1` is `c` times that
derivative, rounded once, whichever form the value takes. At another cotangent `g` the product
`t g` or `L g` is rounded first and can underflow or overflow where the gradient is in range: in
binary64, at `c = 2^-600`, the summand `(k w) w` at `w = 2^500` and `g = 2^-600`, `t g = 2^-1200`
rounds to `0`, so the gradient is `0` rather than `2 c w g = 2^-699`. A tangent is `t` or `L` times
the tangent of a sum, which can overflow where the tangent of `c S` is finite. -/
def scaledSum {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (c : Ref (m := m) (α := α) Shape.scalar)
    (total : Ref (m := m) (α := α) Shape.scalar → m (Ref (m := m) (α := α) Shape.scalar)) :
    m (Ref (m := m) (α := α) Shape.scalar) := do
  let one ← Ops.const (m := m) (α := α) (Tensor.scalar (1 : α))
  let minusOne ← Ops.const (m := m) (α := α) (Tensor.scalar (-1 : α))
  let large ← Ops.apply (m := m) (α := α) (.maximum (s := Shape.scalar))
    (one, (← Ops.apply (m := m) (α := α) (.maximum (s := Shape.scalar))
      (c, (← Ops.apply (m := m) (α := α) (.neg (s := Shape.scalar)) (c, ())), ())), ())
  let small ← Ops.apply (m := m) (α := α) (.minimum (s := Shape.scalar))
    ((← Ops.apply (m := m) (α := α) (.maximum (s := Shape.scalar)) (c, minusOne, ())), one, ())
  let probe ← Ops.apply (m := m) (α := α) (.detach (s := Shape.scalar))
    ((← Ops.apply (m := m) (α := α) .mul (small, ← total large, ())), ())
  let zero ← Ops.apply (m := m) (α := α) (.sub (s := Shape.scalar)) (probe, probe, ())
  let pick (x y : Ref (m := m) (α := α) Shape.scalar) := do
    whereFinite (m := m) (α := α)
      (← Ops.apply (m := m) (α := α) (.sub (s := Shape.scalar)) (x, zero, ())) y
  Ops.apply (m := m) (α := α) .mul ((← pick small large), ← total (← pick large small), ())

/-! ## Dropout -/

/--
Whether `p` is finite and lies in `[0, 1]`, the check for dropout probabilities and for cumulative
diffusion coefficients.
-/
def isInUnitInterval (p : Float) : Bool :=
  p.isFinite && 0.0 <= p && p <= 1.0

/--
Inverted dropout of `x` with drop probability `p` through `Op.dropout`, the implementation of the
dropout layer and of the attention layers' probability dropout. For `p` in `[0, 1]`
(`isInUnitInterval`) evaluation returns `x`. In training:
- at `p = 0` the result is `x`, every entry kept and divided by `1`;
- at `p = 1` it is `Op.dropout` on a zero sample, which makes every entry `+0`, a NaN or an
  infinite one too, with a zero derivative;
- in between, the sample `u` comes from `Op.rand` with the interpreter's next key under `seed`, an
  entry is kept iff `u ≥ p`, and a kept entry becomes `x / (1 - p)`. `p` enters as its exact value
  rounded once to the scalar.

Neither end draws a key, so the random operations after it read the same keys as they would
without it. A `p` that `isInUnitInterval` rejects is tested before any key is drawn or `p` is
converted, in either mode, and the result is the constant `0 / 0` at every entry, with a zero
derivative and no key drawn: a NaN in a binary format. A scalar type whose division is total, such
as `ℚ`, has no value that marks the rejection, so callers check `p` first, as the dropout and
attention layers and builders do before they run.

PyTorch analogue: `torch.nn.functional.dropout(x, p, training)`, which raises at a `p` outside
`[0, 1]`.
-/
def dropout {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {s : Shape} (x : Ref (m := m) (α := α) s) (p : Float) (seed : Nat) (training : Bool := true) :
    m (Ref (m := m) (α := α) s) := do
  if !isInUnitInterval p then
    full (m := m) (α := α) s (0 / 0)
  else if !training || p == 0.0 then
    pure x
  else if p == 1.0 then
    let sample ← full (m := m) (α := α) s 0
    Ops.apply (m := m) (α := α) (.dropout (s := s))
      (x, sample, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar 1)), ())
  else
    -- A finite binary64 value always has an exact rational, so the default is never taken.
    let probability : α :=
      ((FloatLib.Floats.ExecFloat.Binary.toRat?
          (FloatLib.Floats.ExecFloat.Binary.ofFloat p : FloatLib.Floats.Binary64)).getD 0 : ℚ)
    let sample ← Ops.applyRandom (m := m) (α := α) (.rand (s := s)) seed ()
    Ops.apply (m := m) (α := α) (.dropout (s := s))
      (x, sample, .data (Ops.dataConst (m := m) (α := α)
        (Tensor.scalar probability)), ())

/-! ## Attention -/

/--
Attention after the score product, over the leading shape `batch`: the softmax of `scores` over
the keys, hard-masked by `mask` when given (a row that allows no key has zero weights), times
`value`, as one `Op.attentionFromScores`. Without dropout, and at `p = 0` too, it is the unweighted
form, whose multiplier is one, with no tensor of ones. With `dropout? = some p` in training and
`p ≠ 0` the multiplier scales each probability before the product, a keep sample of zeros and
ones: `dropout` of the ones (drawn by
`Op.rand`, so the pullback and the tangent read the same sample), whose kept entries
`1 / (1 - p) ≥ 1` the minimum with one makes exactly one, and the result is scaled once by
`1 / (1 - p)`, `p`'s exact value rounded once to the scalar (by one at `p = 1`, where every entry is
dropped). So a probability `w` enters the product as `w` or `+0`, exactly, and a backend checks no
range of the multiplier's products because of dropout; in exact arithmetic the result is inverted
dropout of the probabilities, `(w / (1 - p))` at a kept entry, as in PyTorch, with one rounding of
each output entry more. A `p` that `dropout` rejects gives NaN entries, as there. The dropout
multiplier is made on the device: the ones are one scalar broadcast to the scores' shape (`full`),
so a backend never receives a tensor of the scores' shape from the host, and the mask is the
`[rows, keys]` Boolean input of the operator, a recorded mask (read at its tape node) or constant
data (`Ops.dataConst`), which the CUDA entry broadcasts on the device. A row that
allows no key passes no cotangent to the product, as in the pullback of `Op.attentionFromScores`.

PyTorch analogue: the softmax, dropout and value product of
`torch.nn.functional.scaled_dot_product_attention` with `dropout_p = p`.
-/
def attentionFromScores {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {batch : Shape} {rows keys width : Nat}
    (scores : Ref (m := m) (α := α) (batch ++ [rows, keys]))
    (value : Ref (m := m) (α := α) (batch ++ [keys, width]))
    (mask : Option (Ops.DataRef (m := m) (α := α) Bool [rows, keys]) := none)
    (dropout? : Option Float := none)
    (seed : Nat := 0) (training : Bool := true) :
    m (Ref (m := m) (α := α) (batch ++ [rows, width])) := do
  match dropout?.filter fun p => training && p != 0.0 with
  | none =>
      Ops.apply (m := m) (α := α)
        (.attentionFromScores (batch := batch) (rows := rows) (keys := keys) (width := width)
          (Op.Masking.of mask) .unweighted) (scores, value, Op.maskArgs mask)
  | some p => do
      let ones ← full (m := m) (α := α) (batch ++ [rows, keys]) (1 : α)
      let scaled ← dropout (m := m) (α := α) ones p seed
      -- The kept entries are `1 / (1 - p) ≥ 1`, so their minimum with one is exactly one.
      let keep ← Ops.apply (m := m) (α := α) .minimum (scaled, ones, ())
      let attended ← Ops.apply (m := m) (α := α)
        (.attentionFromScores (batch := batch) (rows := rows) (keys := keys) (width := width)
          (Op.Masking.of mask)) (scores, value, keep, Op.maskArgs mask)
      -- A finite binary64 value always has an exact rational, so the default is never taken.
      let rate : ℚ := (FloatLib.Floats.ExecFloat.Binary.toRat?
        (FloatLib.Floats.ExecFloat.Binary.ofFloat p : FloatLib.Floats.Binary64)).getD 0
      let factor : α := if isInUnitInterval p && p < 1.0 then (((1 - rate)⁻¹ : ℚ) : α) else 1
      Ops.apply (m := m) (α := α) .scale
        (attended, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar factor)), ())

end nn.functional
end TorchLean
