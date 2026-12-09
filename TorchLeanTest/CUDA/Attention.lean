/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public meta import TorchLean.Tensor.Einops.Elab.Einsum
public meta import TorchLean.Tensor.Einops.Elab.Pack
public meta import TorchLean.Tensor.Literal
public meta import TorchLean.Tensor.Einops.Elab.Transform
public meta import TorchLean.Tensor.Tactic.Einops.Report
public import TorchLean.Tensor.Literal
public import TorchLeanTest.Harness.CUDA
public import TorchLean.NN.Tape.Apply
public import TorchLean.Tensor.Operations
public import TorchLean.Tensor.Tactic.Init
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session

/-!
# Multi-head attention on CUDA against the CPU tape

Compares the CPU and CUDA eager tapes on `multi_head_attention`, forward and backward.
A NaN beside finite entries of a native score cotangent must request the host replay. A
coefficient that the buffer format rounds to `0` or `∞` is rejected before any native call. Over
two heads, each head's scores, output and gradients are those of the head alone. Under the causal
mask, a change of one token of `nn.multiheadAttention` on the device leaves the outputs of the
tokens before it and of the other sequence with their bits and changes those of that token and the
next, through the registered operator and through `MultiheadAttention.forward`.

The case stays small so float64/float32 roundoff differences stay limited.
-/

@[expose] public section

open TorchLean.Shape (size)

namespace TorchLeanTest
open TorchLean
open Harness.Gradient (assertTensorApprox)
namespace CUDA
namespace Attention

open TorchLean.Tensor

/-- Number of positions in the test sequence. -/
abbrev n : Nat := 2
/-- Number of attention heads. -/
abbrev numHeads : Nat := 2
/-- Feature width of each input and output position. -/
abbrev dModel : Nat := 4
/-- Feature width of each head. -/
abbrev headDim : Nat := 2

/-- The sequence is nonempty, as `Op.multiheadAttention` requires. -/
theorem n_ne_zero : n ≠ 0 := by decide

/-- Width of the concatenated heads, `numHeads * headDim`. -/
abbrev projDim : Nat := numHeads * headDim

/-- Query projection weight, `[out, in]`. -/
def wq : Tensor Float [projDim, dModel] :=
  (Tensor.from #[
    0.01, 0.02, 0.03, 0.04,
    0.05, 0.06, 0.07, 0.08,
    0.09, 0.10, 0.11, 0.12,
    0.13, 0.14, 0.15, 0.16
  ]).reshape [projDim, dModel] (by dsimp; decide)

/-- Key projection weight, `[out, in]`. -/
def wk : Tensor Float [projDim, dModel] :=
  (Tensor.from #[
    0.02, 0.01, 0.04, 0.03,
    0.06, 0.05, 0.08, 0.07,
    0.10, 0.09, 0.12, 0.11,
    0.14, 0.13, 0.16, 0.15
  ]).reshape [projDim, dModel] (by dsimp; decide)

/-- Value projection weight, `[out, in]`. -/
def wv : Tensor Float [projDim, dModel] :=
  (Tensor.from #[
    0.03, 0.00, 0.01, 0.02,
    0.00, 0.03, 0.02, 0.01,
    0.01, 0.02, 0.03, 0.00,
    0.02, 0.01, 0.00, 0.03
  ]).reshape [projDim, dModel] (by dsimp; decide)

/-- Output projection weight, `[out, in]`. -/
def wo : Tensor Float [dModel, projDim] :=
  (Tensor.from #[
    0.05, 0.00, 0.01, 0.02,
    0.00, 0.05, 0.02, 0.01,
    0.01, 0.02, 0.05, 0.00,
    0.02, 0.01, 0.00, 0.05
  ]).reshape [dModel, projDim] (by dsimp; decide)

/-- Input sequence of the tape comparison. -/
def x : Tensor Float [n, dModel] :=
  (Tensor.from #[
    0.10, -0.20, 0.05, 0.30,
    -0.05, 0.25, -0.10, 0.15
  ]).reshape [n, dModel] (by dsimp; decide)

/-- Attention mask, `true` where a query may attend to a key: the first position attends to
both positions and the second only to itself. -/
def mask : Tensor Bool [n, n] :=
  (Tensor.from #[
    true,  true,
    false, true
  ]).reshape [n, n] (by dsimp; decide)

/-- Evaluate a checked buffer operation at this point in a test's ownership sequence. -/
@[no_expose] def checked {α : Type} (action : Unit → Except String α) : IO α := do
  let result ← IO.lazyPure action
  IO.ofExcept result

/-- Throw unless `got` matches `want` entrywise: NaN matches NaN, infinities match by sign, and
finite entries agree within `tol`. -/
def assertMatches (label : String) (got want : FloatArray) (tol : Float) : IO Unit :=
  unless got.size == want.size && (List.range want.size).all (fun i =>
      let (a, b) := (got.get! i, want.get! i)
      (a.isNaN && b.isNaN) || a == b || Float.abs (a - b) ≤ tol) do
    throw <| IO.userError s!"{label}: got {got.toList}, expected {want.toList}"

/-- The two-pass reference on one masked sequence of `n` positions of width one, from flat
row-major arrays: the output of `Tensor.scaledDotProductAttention` and the `(dQ, dK, dV)` of
`Tensor.scaledDotProductAttentionBackward` for the output cotangent `g`, at the scale `1 / √1 = 1`.
A nonzero mask entry allows its key. -/
def reference (n : Nat) (q k v g mask : FloatArray) :
    FloatArray × FloatArray × FloatArray × FloatArray :=
  let column (values : FloatArray) : Tensor Float [n, 1] :=
    Tensor.ofCoordFn fun c => values.get! (Shape.Coord.index c 0)
  let allowed : Tensor Bool [n, n] := Tensor.ofCoordFn fun c =>
    mask.get! (Shape.Coord.index c 0 * n + Shape.Coord.index c 1) != 0
  let scale : Float := 1 / Attention.scaleDenominator 1
  let (dq, dk, dv, _) := Tensor.scaledDotProductAttentionBackward (batch := []) (column q)
    (column k) (column v) scale (some allowed) none (column g)
  ((Tensor.scaledDotProductAttention (batch := []) (column q) (column k) (column v) scale
      (some allowed)).to FloatArray, dq.to FloatArray, dk.to FloatArray, dv.to FloatArray)

/-- Compare the native `(dQ, dK, dV)` with the `reference` gradients, then release them. -/
def assertGradients (label : String) (expected : FloatArray × FloatArray × FloatArray × FloatArray)
    (dq dk dv : LibTorch.Buffer) (tol : Float) : IO Unit := do
  let (_, rdq, rdk, rdv) := expected
  for (name, gradient, want) in [("dQ", dq, rdq), ("dK", dk, rdk), ("dV", dv, rdv)] do
    assertMatches s!"{label} {name}" (← LibTorch.Buffer.toFloatArrayIO gradient) want tol
    discard <| LibTorch.Buffer.releaseIO gradient

/-- Saved probabilities and borrowed Q/K/V support repeated VJPs after output release. A fully
blocked row follows the two-pass reference, `Tensor.scaledDotProductAttention` and
`Tensor.scaledDotProductAttentionBackward`: its zero weights times a nonfinite value give NaN, a
nonfinite query or key meets its zero score cotangent in `dK` or `dQ`, and its cotangent, NaN
included, is suppressed. -/
def checkSavedBuffers : IO Unit := do
  let before ← LibTorch.MemoryStats.read
  let qs := FloatArray.mk #[0.0, 0.0]
  let ks := FloatArray.mk #[1.0, -1.0]
  let vs := FloatArray.mk #[2.0, 4.0]
  let rowMask := FloatArray.mk #[1.0, 1.0, 0.0, 0.0]
  let q ← LibTorch.Buffer.ofFloatArrayIO qs
  let k ← LibTorch.Buffer.ofFloatArrayIO ks
  let v ← LibTorch.Buffer.ofFloatArrayIO vs
  let allowed ← LibTorch.Buffer.ofFloatArrayIO rowMask
  let (output, probabilities) ← checked fun _ =>
    LibTorch.Buffer.attention false q k v (some allowed) 1 2 1 1.0
  discard <| LibTorch.Buffer.releaseIO allowed
  Harness.assertFloatArrayApprox "attention forward"
    (← LibTorch.Buffer.toFloatArrayIO output) (FloatArray.mk #[3.0, 0.0]) 1e-5
  Harness.assertFloatArrayApprox "attention saved probabilities"
    (← LibTorch.Buffer.toFloatArrayIO probabilities)
    (FloatArray.mk #[0.5, 0.5, 0.0, 0.0]) 1e-5
  discard <| LibTorch.Buffer.releaseIO output
  for blockedSeed in #[7.0, 0.0 / 0.0] do
    let gs := FloatArray.mk #[1.0, blockedSeed]
    let expected := reference 2 qs ks vs gs rowMask
    -- The blocked row's cotangent is suppressed, so a NaN there leaves every gradient finite.
    for (name, got, want) in [("dQ", expected.2.1, #[-1.0, 0.0]),
        ("dK", expected.2.2.1, #[0.0, 0.0]), ("dV", expected.2.2.2, #[0.5, 0.5])] do
      assertMatches s!"reference blocked cotangent {blockedSeed} {name}" got (FloatArray.mk want)
        0.0
    let seed ← LibTorch.Buffer.ofFloatArrayIO gs
    let (dq, dk, dv) ← checked fun _ =>
      LibTorch.Buffer.attentionBackward false q k v probabilities seed 1 2 1 1.0
    assertGradients s!"attention blocked cotangent {blockedSeed}" expected dq dk dv 1e-5
    discard <| LibTorch.Buffer.releaseIO seed
  -- A nonfinite query of the fully blocked row meets a zero score cotangent in dSᵀ Q.
  let allowed ← LibTorch.Buffer.ofFloatArrayIO rowMask
  let gs := FloatArray.mk #[1.0, 7.0]
  let seed ← LibTorch.Buffer.ofFloatArrayIO gs
  for value in #[0.0 / 0.0, 1.0 / 0.0, -1.0 / 0.0] do
    let blockedQs := FloatArray.mk #[0.0, value]
    let expected := reference 2 blockedQs ks vs gs rowMask
    let blockedQ ← LibTorch.Buffer.ofFloatArrayIO blockedQs
    let (output, saved) ← checked fun _ =>
      LibTorch.Buffer.attention false blockedQ k v (some allowed) 1 2 1 1.0
    assertMatches s!"attention blocked query {value} output"
      (← LibTorch.Buffer.toFloatArrayIO output) expected.1 0.0
    discard <| LibTorch.Buffer.releaseIO output
    let (dq, dk, dv) ← checked fun _ =>
      LibTorch.Buffer.attentionBackward false blockedQ k v saved seed 1 2 1 1.0
    assertGradients s!"attention blocked query {value}" expected dq dk dv 0.0
    for buffer in #[blockedQ, saved] do
      discard <| LibTorch.Buffer.releaseIO buffer
  for buffer in #[allowed, seed] do
    discard <| LibTorch.Buffer.releaseIO buffer
  for buffer in #[q, k, v, probabilities] do
    discard <| LibTorch.Buffer.releaseIO buffer
  -- A fully blocked row multiplies its zero weights by a nonfinite value or key.
  let zero ← LibTorch.Buffer.zerosIO 1
  let one ← LibTorch.Buffer.fullIO 1 1.0
  let (zeros, ones) := (FloatArray.mk #[0.0], FloatArray.mk #[1.0])
  for value in #[0.0 / 0.0, 1.0 / 0.0, -1.0 / 0.0] do
    let nonfinite ← LibTorch.Buffer.fullIO 1 value
    let (blocked, saved) ← checked fun _ =>
      LibTorch.Buffer.attention false zero zero nonfinite (some zero) 1 1 1 1.0
    assertMatches s!"attention blocked value {value} output"
      (← LibTorch.Buffer.toFloatArrayIO blocked)
      (reference 1 zeros zeros (FloatArray.mk #[value]) ones zeros).1 0.0
    for buffer in #[blocked, saved] do
      discard <| LibTorch.Buffer.releaseIO buffer
    -- At `Q = 0` both scales multiply only zeros and NaNs, so the reference at its scale `1` gives
    -- the expected values of both scaling branches.
    let expected := reference 1 zeros (FloatArray.mk #[value]) ones ones zeros
    for scale in #[1.0, 0.5] do
      let (blocked, saved) ← checked fun _ =>
        LibTorch.Buffer.attention false zero nonfinite one (some zero) 1 1 1 scale
      assertMatches s!"attention blocked key {value} output, scale {scale}"
        (← LibTorch.Buffer.toFloatArrayIO blocked) expected.1 0.0
      discard <| LibTorch.Buffer.releaseIO blocked
      let (dq, dk, dv) ← checked fun _ =>
        LibTorch.Buffer.attentionBackward false zero nonfinite one saved one 1 1 1 scale
      assertGradients s!"attention blocked key {value}, scale {scale}" expected dq dk dv 0.0
      discard <| LibTorch.Buffer.releaseIO saved
    discard <| LibTorch.Buffer.releaseIO nonfinite
  -- Allowed NaN and either infinity are not fully blocked rows, even at zero scale.
  for value in #[0.0 / 0.0, 1.0 / 0.0, -1.0 / 0.0] do
    let nonfinite ← LibTorch.Buffer.fullIO 1 value
    for (label, query, key) in #[("K", one, nonfinite), ("Q", nonfinite, one)] do
      for scale in #[1.0, 0.0] do
        let (invalid, invalidSaved) ← checked fun _ =>
          LibTorch.Buffer.attention false query key one (some one) 1 1 1 scale
        unless ((← LibTorch.Buffer.toFloatArrayIO invalid).get! 0).isNaN do
          throw <| IO.userError
            s!"attention hid allowed nonfinite arithmetic ({label}={value}, scale={scale})"
        for buffer in #[invalid, invalidSaved] do
          discard <| LibTorch.Buffer.releaseIO buffer
    discard <| LibTorch.Buffer.releaseIO nonfinite
  for buffer in #[zero, one] do
    discard <| LibTorch.Buffer.releaseIO buffer
  let empty ← LibTorch.Buffer.zerosIO 0
  for shape in (#[(0, 2, 1), (1, 0, 1), (1, 2, 0)] :
      Array (UInt32 × UInt32 × UInt32)) do
    let (batch, rows, cols) := shape
    let (emptyOutput, emptyProbabilities) ← checked fun _ =>
      LibTorch.Buffer.attention false empty empty empty none batch rows cols 1.0
    unless (← LibTorch.Buffer.sizeIO emptyProbabilities) == batch * rows * rows do
      throw <| IO.userError "empty attention returned probabilities with the wrong size"
    let (dq, dk, dv) ← checked fun _ =>
      LibTorch.Buffer.attentionBackward false
        empty empty empty emptyProbabilities empty batch rows cols 1.0
    for result in #[emptyOutput, dq, dk, dv] do
      unless (← LibTorch.Buffer.sizeIO result) == 0 do
        throw <| IO.userError "attention returned a nonempty output/gradient for an empty shape"
      discard <| LibTorch.Buffer.releaseIO result
    discard <| LibTorch.Buffer.releaseIO emptyProbabilities
  discard <| LibTorch.Buffer.releaseIO empty
  let after ← LibTorch.MemoryStats.read
  unless after.liveBytes == before.liveBytes do
    throw <| IO.userError "attention saved-buffer checks retained tensor payloads"

/-- Discard masked overflow and avoid intermediate overflow for shrinking and growing scales. -/
def checkFiniteInputRegressions : IO Unit := do
  let before ← LibTorch.MemoryStats.read
  let q ← LibTorch.Buffer.ofFloatArrayIO <| FloatArray.mk #[1e20, 1e20]
  let k ← LibTorch.Buffer.ofFloatArrayIO <| FloatArray.mk #[0.0, 1e20]
  let v ← LibTorch.Buffer.ofFloatArrayIO <| FloatArray.mk #[2.0, 3.0]
  let mask ← LibTorch.Buffer.ofFloatArrayIO <|
    FloatArray.mk #[1.0, 0.0, 1.0, 0.0]
  let (output, probabilities) ← checked fun _ =>
    LibTorch.Buffer.attention false q k v (some mask) 1 2 1 1.0
  Harness.assertFloatArrayApprox "attention discards masked overflow"
    (← LibTorch.Buffer.toFloatArrayIO output) (FloatArray.mk #[2.0, 2.0]) 0.0
  for buffer in #[q, k, v, mask, output, probabilities] do
    discard <| LibTorch.Buffer.releaseIO buffer
  let q ← LibTorch.Buffer.zerosIO 1
  let k ← LibTorch.Buffer.ofFloatArrayIO <|
    FloatArray.mk #[Float.ofNat (2 ^ 100)]
  let v ← LibTorch.Buffer.fullIO 1 1.0
  let (output, probabilities) ← checked fun _ =>
    LibTorch.Buffer.attention false q k v none 1 1 1 (Float.ofNat (2 ^ 60))
  Harness.assertFloatArrayApprox "attention scales the dot product"
    (← LibTorch.Buffer.toFloatArrayIO output) (FloatArray.mk #[1.0]) 0.0
  for buffer in #[q, k, v, output, probabilities] do
    discard <| LibTorch.Buffer.releaseIO buffer
  -- The raw dot product overflows, but the default head-dimension scale makes it finite.
  let q ← LibTorch.Buffer.fullIO 4 1.4e19
  let k ← LibTorch.Buffer.fullIO 4 1.4e19
  let v ← LibTorch.Buffer.ofFloatArrayIO <| FloatArray.mk #[2.0, 2.0, 4.0, 4.0]
  let seed ← LibTorch.Buffer.fullIO 4 1.0
  for scale in #[1.0 / Float.sqrt 2.0, -1.0 / Float.sqrt 2.0] do
    let (output, probabilities) ← checked fun _ =>
      LibTorch.Buffer.attention false q k v none 1 2 2 scale
    Harness.assertFloatArrayApprox "attention avoids raw dot-product overflow"
      (← LibTorch.Buffer.toFloatArrayIO output)
      (FloatArray.mk #[3.0, 3.0, 3.0, 3.0]) 0.0
    let (dq, dk, dv) ← checked fun _ =>
      LibTorch.Buffer.attentionBackward false q k v probabilities seed 1 2 2 scale
    Harness.assertFloatArrayApprox "attention large-input dQ"
      (← LibTorch.Buffer.toFloatArrayIO dq)
      (FloatArray.mk #[0.0, 0.0, 0.0, 0.0]) 0.0
    -- Compare after rescaling to keep the tolerance relative to these large finite derivatives.
    let normalizedDK := (← LibTorch.Buffer.toFloatArrayIO dk).data.map (· / 1.4e19)
    Harness.assertFloatArrayApprox "attention large-input dK" (FloatArray.mk normalizedDK)
      (FloatArray.mk #[-2.0 * scale, -2.0 * scale, 2.0 * scale, 2.0 * scale]) 1e-5
    Harness.assertFloatArrayApprox "attention large-input dV"
      (← LibTorch.Buffer.toFloatArrayIO dv)
      (FloatArray.mk #[1.0, 1.0, 1.0, 1.0]) 0.0
    for buffer in #[output, probabilities, dq, dk, dv] do
      discard <| LibTorch.Buffer.releaseIO buffer
  for buffer in #[q, k, v, seed] do
    discard <| LibTorch.Buffer.releaseIO buffer
  -- Tiny Float64 scales through `scaledProduct`: the products of these operands overflow binary32,
  -- so the guard asks for the host replay.
  let q ← LibTorch.Buffer.fullIO 2 1e30
  let k ← LibTorch.Buffer.ofFloatArrayIO <| FloatArray.mk #[0.0, 1e30]
  let v ← LibTorch.Buffer.ofFloatArrayIO <| FloatArray.mk #[2.0, 4.0]
  for (scale, expected) in #[(1e-46, 4.0), (-1e-46, 2.0), (0.0, 3.0)] do
    let (output, probabilities) ← checked fun _ =>
      LibTorch.Buffer.attention false q k v none 1 2 1 scale
    Harness.assertFloatArrayApprox "attention retains tiny Float64 scale"
      (← LibTorch.Buffer.toFloatArrayIO output)
      (FloatArray.mk #[expected, expected]) 0.0
    for buffer in #[output, probabilities] do
      discard <| LibTorch.Buffer.releaseIO buffer
  for buffer in #[q, k, v] do
    discard <| LibTorch.Buffer.releaseIO buffer
  -- `2^60 * 2^60` is finite and the scale `2^-150` is below binary32's range: the split keeps the
  -- product `2^-30` on the device, with no replay.
  let a ← LibTorch.Buffer.fullIO 1 (Float.ofNat (2 ^ 60))
  let (product, replay) ← checked fun _ =>
    .ok (LibTorch.Buffer.scaledBmm false a a 1 1 1 1 0 0 (1 / Float.ofNat (2 ^ 150)))
  if replay then
    throw <| IO.userError "scaled product of a tiny scale asked for the host replay"
  Harness.assertFloatArrayEq "scaled product of a tiny scale"
    (← LibTorch.Buffer.toFloatArrayIO product)
    (FloatArray.mk #[1 / Float.ofNat (2 ^ 30)])
  for buffer in #[a, product] do
    discard <| LibTorch.Buffer.releaseIO buffer
  let after ← LibTorch.MemoryStats.read
  unless after.liveBytes == before.liveBytes do
    throw <| IO.userError "attention scaling checks retained tensor payloads"

/-- Masked scaled dot-product attention over one batch axis: the LibTorch kernel (the scaled
product reading the key transposed, the masked softmax and the value product on the device) against
the CPU rule, for the output and the query, key and value gradients. -/
def checkScaledDotProductAttention : IO Unit := do
  let shape : Shape := [2, n, headDim]
  let query : Tensor Float [2, n, headDim] :=
    (Tensor.from #[0.5, -1.0, 2.0, 0.25, -0.75, 1.5, 0.0, 3.0]).reshape shape (by dsimp; decide)
  let key : Tensor Float [2, n, headDim] :=
    (Tensor.from #[1.0, 0.5, -0.5, 2.0, 0.25, -1.0, 1.5, 0.75]).reshape shape (by dsimp; decide)
  let value : Tensor Float [2, n, headDim] :=
    (Tensor.from #[1.0, -2.0, 0.5, 3.0, -1.5, 2.5, 4.0, -0.5]).reshape shape (by dsimp; decide)
  let seed : Tensor Float [2, n, headDim] :=
    (Tensor.from #[1.0, -0.5, 0.25, 2.0, -1.0, 0.5, 1.5, -2.0]).reshape shape (by dsimp; decide)
  let scale : Tensor Float [] := Tensor.scalar 0.5
  let op := Op.scaledDotProductAttention (batch := [2]) (rows := n) (keys := n)
    (depth := headDim) (width := headDim) (some mask) .twoPass
  let (c1, cq) := Tape.leaf (t := (Tape.empty : Tape (SomeTensor Float))) (.ofTensor query)
  let (c2, ck) := Tape.leaf (t := c1) (.ofTensor key)
  let (c3, cv) := Tape.leaf (t := c2) (.ofTensor value)
  let (c4, cy, ()) ← IO.ofExcept
    (Tape.apply (α := Float) c3 "scaled_dot_product_attention" op (cq, ck, cv, scale, ()))
  let yCpu ← Harness.CUDA.cpuValue (s := shape) c4 cy
  let gradsCpu ← IO.ofExcept <|
    Tape.backwardDenseAll (V := SomeTensor Float) (t := c4) cy (SomeTensor.ofTensor seed)
  let (g1, gq) := Tape.leaf (t := Tape.empty) (Harness.CUDA.tensorToSomeBuffer query)
  let (g2, gk) := Tape.leaf (t := g1) (Harness.CUDA.tensorToSomeBuffer key)
  let (g3, gv) := Tape.leaf (t := g2) (Harness.CUDA.tensorToSomeBuffer value)
  let (g4, recorded) ← LibTorch.Tape.apply g3 "scaled_dot_product_attention" op
    (gq, gk, gv, scale, ()) (pure .float32)
  let (gy, ()) ← IO.ofExcept recorded
  let yCuda ← Harness.CUDA.cudaValue (s := shape) g4 gy
  let gradsCuda ← IO.ofExcept
    (Tape.backwardDenseAll (t := g4) gy (Harness.CUDA.tensorToSomeBuffer seed))
  assertTensorApprox "scaled dot-product attention, output" yCuda yCpu (tol := 1e-4)
  for (what, gId, cId) in [("query", gq, cq), ("key", gk, ck), ("value", gv, cv)] do
    assertTensorApprox s!"scaled dot-product attention, {what} gradient"
      (← Harness.CUDA.cudaGrad (s := shape) gradsCuda gId)
      (← Harness.CUDA.cpuGrad (s := shape) gradsCpu cId) (tol := 1e-4)

/-- Masked attention from scores over a batch of two sequences on the device against the CPU tape:
the output and the gradients of the scores, the value and the multiplier. -/
def checkMaskedFromScores : IO Unit := do
  let scoreShape : Shape := [2, n, n]
  -- Rows and keys are both `n`, so the value and the output have one shape.
  let outShape : Shape := [2, n, headDim]
  let scores : Tensor Float [2, n, n] :=
    (Tensor.from #[0.5, -1.0, 2.0, 0.25, -0.75, 1.5, 0.0, 3.0]).reshape [2, n, n]
      (by dsimp; decide)
  let value : Tensor Float [2, n, headDim] :=
    (Tensor.from #[1.0, -2.0, 0.5, 3.0, -1.5, 2.5, 4.0, -0.5]).reshape [2, n, headDim]
      (by dsimp; decide)
  -- An inverted-dropout multiplier: one dropped entry per sequence, the kept ones scaled by 2.
  let multiplier : Tensor Float [2, n, n] :=
    (Tensor.from #[2.0, 0.0, 2.0, 2.0, 0.0, 2.0, 2.0, 2.0]).reshape [2, n, n] (by dsimp; decide)
  let seed : Tensor Float [2, n, headDim] :=
    (Tensor.from #[1.0, -0.5, 0.25, 2.0, -1.0, 0.5, 1.5, -2.0]).reshape [2, n, headDim]
      (by dsimp; decide)
  let op := Op.attentionFromScores (batch := [2]) (rows := n) (keys := n)
    (width := headDim) (some mask)
  let (c1, cs) := Tape.leaf (t := (Tape.empty : Tape (SomeTensor Float))) (.ofTensor scores)
  let (c2, cv) := Tape.leaf (t := c1) (.ofTensor value)
  let (c3, cm) := Tape.leaf (t := c2) (.ofTensor multiplier)
  let (c4, cy, ()) ← IO.ofExcept
    (Tape.apply (α := Float) c3 "attention_from_scores" op (cs, cv, cm, ()))
  let yCpu ← Harness.CUDA.cpuValue (s := outShape) c4 cy
  let gradsCpu ← IO.ofExcept <|
    Tape.backwardDenseAll (V := SomeTensor Float) (t := c4) cy (SomeTensor.ofTensor seed)
  let (g1, gs) := Tape.leaf (t := Tape.empty)
    (Harness.CUDA.tensorToSomeBuffer scores)
  let (g2, gv) := Tape.leaf (t := g1) (Harness.CUDA.tensorToSomeBuffer value)
  let (g3, gm) :=
    Tape.leaf (t := g2) (Harness.CUDA.tensorToSomeBuffer multiplier)
  let (g4, recorded) ← LibTorch.Tape.apply g3 "attention_from_scores" op
    (gs, gv, gm, ()) (pure .float32)
  let (gy, ()) ← IO.ofExcept recorded
  let yCuda ← Harness.CUDA.cudaValue (s := outShape) g4 gy
  let gradsCuda ← IO.ofExcept
    (Tape.backwardDenseAll (t := g4) gy (Harness.CUDA.tensorToSomeBuffer seed))
  assertTensorApprox "masked attention from scores, output" yCuda yCpu (tol := 1e-4)
  assertTensorApprox "masked attention from scores, scores gradient"
    (← Harness.CUDA.cudaGrad (s := scoreShape) gradsCuda gs)
    (← Harness.CUDA.cpuGrad (s := scoreShape) gradsCpu cs) (tol := 1e-4)
  assertTensorApprox "masked attention from scores, value gradient"
    (← Harness.CUDA.cudaGrad (s := outShape) gradsCuda gv)
    (← Harness.CUDA.cpuGrad (s := outShape) gradsCpu cv) (tol := 1e-4)
  assertTensorApprox "masked attention from scores, multiplier gradient"
    (← Harness.CUDA.cudaGrad (s := scoreShape) gradsCuda gm)
    (← Harness.CUDA.cpuGrad (s := scoreShape) gradsCpu cm) (tol := 1e-4)

/-- A NaN beside finite entries of the native score cotangent requests the host replay: binary32
weights `0.5`, values `[1e30, 1e30]`, multiplier `[[1e30, 1e30], [1, 1]]` and output cotangent
`[1, 1e-10]` overflow the first row's weighted cotangent, and the score, value and multiplier
cotangents must have the bits of `Attention.weightedValuesBackward`, NaNs matching NaNs. -/
def checkValuesBackwardReplay : IO Unit := do
  let weights : Tensor Float32 [1, 2, 2] := [[[0.5, 0.5], [0.5, 0.5]]]
  let value : Tensor Float32 [1, 2, 1] := [[[1e30], [1e30]]]
  let multiplier : Tensor Float32 [1, 2, 2] := [[[1e30, 1e30], [1, 1]]]
  let gradient : Tensor Float32 [1, 2, 1] := [[[1], [1e-10]]]
  let buffer {s : Shape} (x : Tensor Float32 s) : IO LibTorch.Buffer :=
    LibTorch.Buffer.ofFloatArrayIO
      (FloatArray.mk ((x.to (Array Float32)).map Float32.toFloat)) .float32
  let w ← buffer weights
  let v ← buffer value
  let m ← buffer multiplier
  let g ← buffer gradient
  let (ds, dv, dm) ← checked fun _ =>
    .ok (LibTorch.Buffer.attentionValuesBackward false w v m g 1 2 2 1)
  let (sds, sdv, sdm) :=
    Attention.weightedValuesBackward (batch := [1]) weights value multiplier gradient
  for (label, computed, expected) in [("score", ds, sds.to (Array Float32)),
      ("value", dv, sdv.to (Array Float32)), ("multiplier", dm, sdm.to (Array Float32))] do
    let got ← LibTorch.Buffer.toFloatArrayIO computed
    let want := expected.map Float32.toFloat
    unless got.size == want.size && (List.range want.size).all (fun i =>
        let (a, b) := (got.get! i, want[i]!)
        a.toBits == b.toBits || (a.isNaN && b.isNaN)) do
      throw <| IO.userError
        s!"attention {label} cotangent replay: got {got.toList}, expected {want.toList}"
  for buffer in #[w, v, m, g, ds, dv, dm] do
    discard <| LibTorch.Buffer.releaseIO buffer

/-- The number of entries of two tensors of one shape whose bits differ, and the largest absolute
difference. -/
def differences {s : Shape} (x y : Tensor Float s) : Nat × Float :=
  let ax := x.to FloatArray
  let ay := y.to FloatArray
  (List.range ax.size).foldl (init := (0, 0)) fun (count, largest) i =>
    let (a, b) := (ax.get! i, ay.get! i)
    (if a.toBits == b.toBits then count else count + 1, max largest (Float.abs (a - b)))

/-- Coefficients are checked in the buffer format before any native call: smooth max pooling of a
binary16 buffer is rejected at `beta = 2 ^ -26`, which binary16 rounds to `0`, and taken at
`beta = 1`, and attention of binary16 buffers is rejected at the scale `65536`, which binary16
rounds to `∞`, and taken at the scale `1`. -/
def checkFormatCoefficients : IO Unit := do
  let wide ← LibTorch.Buffer.fullIO 2 1.0
  let x := LibTorch.Buffer.cast wide .float16
  let (t, xId) :=
    Tape.leaf (t := (Tape.empty : Tape LibTorch.SomeBuffer)) { shape := [2], buffer := x }
  for (beta, refused) in [(Float.scaleB 1 (-26), true), (1, false)] do
    let (_, pooled) ← LibTorch.Tape.apply t "smooth_max_pool"
      (Op.smoothMaxPool (s := [2]) ⟨![2], ![2], ![0], ![0], ![1]⟩ false)
      (xId, Tensor.scalar beta, ()) (pure .float16)
    let shown ← try
        let _ ← IO.ofExcept pooled
        pure "taken"
      catch e => pure (toString e)
    let refusal : Bool := decide ((shown.splitOn "beta must be finite and nonzero").length > 1)
    unless refusal == refused do
      throw <| IO.userError s!"smooth max pooling of a binary16 buffer at beta {beta}: {shown}"
  let wideQ ← LibTorch.Buffer.fullIO 1 1.0
  let q := LibTorch.Buffer.cast wideQ .float16
  for (scale, refused) in [(65536, true), (1, false)] do
    match LibTorch.Buffer.attention false q q q none 1 1 1 scale with
    | .error e =>
        unless refused && e == "attention: scale must remain finite in the buffer dtype" do
          throw <| IO.userError s!"attention of binary16 buffers at scale {scale}: {e}"
    | .ok (output, probabilities) =>
        if refused then
          throw <| IO.userError s!"attention of binary16 buffers took the scale {scale}"
        for buffer in #[output, probabilities] do
          discard <| LibTorch.Buffer.releaseIO buffer
  for buffer in #[wide, x, wideQ, q] do
    discard <| LibTorch.Buffer.releaseIO buffer

/-- The heads of a call are independent. Two binary32 heads go through the reproducible product: the
first head's subnormal products ask for the host replay, and the second head's products do not. The
second head's first score `(1 + 2^-22) * (1 + 2^-23) - 1` is `3 * 2^-23` on the device and in
`Attention.scaledProducts`, and an exactly rounded replay would keep `2^-45` more. The scaled
scores of the call have the bits of `Attention.scaledProducts`. The scores, output, probabilities
and query, key and value gradients of `scaledProductEach`, `attention` and `attentionBackward`, and
the output and query, key and value gradients of the two-pass attention node on the tape
(`Op.scaledDotProductAttention`), over both heads have the bits of the calls over each head
alone. -/
def checkHeadSplit : IO Unit := do
  let before ← LibTorch.MemoryStats.read
  let tiny := Float.scaleB 1 (-70)
  let (up, near) := (1 + Float.scaleB 1 (-22), 1 + Float.scaleB 1 (-23))
  -- Row-major `[head, row, entry]`, four entries a head.
  let query := #[tiny, tiny, tiny, 0, up, 1, 0.5, 0.25]
  let key := #[tiny, tiny, 0, tiny, near, -1, 0.75, -0.5]
  let transposed := #[0, 2, 1, 3, 4, 6, 5, 7].map (key[·]!)
  let value := #[1, 2, 3, 4, -1, 0.5, 2, -3]
  let seed := #[1, -1, 0.5, 2, 0.25, 1, -2, 0.5]
  let bits (values : FloatArray) : Array UInt64 := values.data.map Float.toBits
  -- The results over the heads `[first, first + count)`.
  let results (first count : Nat) : IO (Array FloatArray) := do
    let part (values : Array Float) : IO LibTorch.Buffer :=
      LibTorch.Buffer.ofFloatArrayIO
        (FloatArray.mk (values.extract (4 * first) (4 * (first + count)))) .float32
    let (q, k, v, g) := (← part query, ← part key, ← part value, ← part seed)
    let heads := count.toUInt32
    let scores ← checked fun _ =>
      .ok (LibTorch.Buffer.scaledProductEach true q k heads 2 2 2 1.0 (transposeB := true))
    let (output, probabilities) ← checked fun _ =>
      LibTorch.Buffer.attention true q k v none heads 2 2 1.0
    let (dq, dk, dv) ← checked fun _ =>
      LibTorch.Buffer.attentionBackward true q k v probabilities g heads 2 2 1.0
    let shape : Shape := [count, 2, 2]
    let empty : Tape LibTorch.SomeBuffer := Tape.empty
    let (tape, qId) := Tape.leaf (t := empty) { shape, buffer := q }
    let (tape, kId) := Tape.leaf (t := tape) { shape, buffer := k }
    let (tape, vId) := Tape.leaf (t := tape) { shape, buffer := v }
    let op := Op.scaledDotProductAttention (batch := [count]) (rows := 2) (keys := 2) (depth := 2)
      (width := 2) none .twoPass
    let selected ← LibTorch.getReproducibleMatmul
    LibTorch.setReproducibleMatmul true
    let (tape, recorded) ← tryFinally
      (LibTorch.Tape.apply tape "attention" op (qId, kId, vId, Tensor.scalar 1.0, ())
        (pure .float32))
      (LibTorch.setReproducibleMatmul selected)
    let (yId, ()) ← IO.ofExcept recorded
    let y ← IO.ofExcept (LibTorch.Tape.requireValue (t := tape) yId shape)
    let gradients ← IO.ofExcept (Tape.backwardDenseAll (t := tape) yId { shape, buffer := g })
    let node ← #[qId, kId, vId].mapM fun id => match gradients[id]? with
      | some gradient => pure gradient.buffer
      | none => throw <| IO.userError s!"attention node: no gradient for leaf {id}"
    let outputs := #[scores, output, probabilities, dq, dk, dv, y] ++ node
    let arrays ← outputs.mapM LibTorch.Buffer.toFloatArrayIO
    for buffer in outputs ++ #[q, k, v, g] do
      discard <| LibTorch.Buffer.releaseIO buffer
    pure arrays
  let whole ← results 0 2
  let first ← results 0 1
  let second ← results 1 1
  let names := #["scores", "output", "probabilities", "dQ", "dK", "dV", "node output",
    "node dQ", "node dK", "node dV"]
  for i in [:names.size] do
    unless bits whole[i]! == bits first[i]! ++ bits second[i]! do
      throw <| IO.userError <| s!"attention over two heads, {names[i]!}: {whole[i]!.toList}, " ++
        s!"each head alone: {first[i]!.toList} and {second[i]!.toList}"
  let tensor (values : Array Float) : Tensor Float32 [2, 2, 2] := Tensor.ofCoordFn fun c =>
    let index := Shape.Coord.index c 0 * 4 + Shape.Coord.index c 1 * 2 + Shape.Coord.index c 2
    values[index]!.toFloat32
  let expected := (Attention.scaledProducts (batch := [2]) (groups := 1) (fun _ => tensor query)
    (fun _ => tensor transposed) (1 : Float32)).to (Array Float32)
  unless bits whole[0]! == expected.map (·.toFloat.toBits) do
    throw <| IO.userError <|
      s!"attention scores over two heads: {whole[0]!.toList}, expected {expected.toList}"
  let after ← LibTorch.MemoryStats.read
  unless after.liveBytes == before.liveBytes do
    throw <| IO.userError "attention head checks retained tensor payloads"

/-- Two sequences of four tokens of width 3, with `shift` added to token 2 of the first. -/
def causalInput (shift : Float) : Tensor Float [2, 4, 3] :=
  let tokens : Array Float := #[
    0.3, -0.1, 0.2, -0.4, 0.5, 0.1, 0.2, 0.2, -0.3, 0.1, -0.5, 0.4,
    -0.2, 0.3, 0.1, 0.4, -0.3, 0.2, -0.1, 0.1, 0.5, 0.3, 0.4, -0.2]
  Tensor.ofFlatFn fun i => if 6 ≤ i.val ∧ i.val < 9 then tokens[i.val]! + shift else tokens[i.val]!

/-- Whether the outputs `late` after the change of token 2 of the first sequence keep the bits of
the outputs `base` on tokens 0 and 1 and on the second sequence, and differ on tokens 2 and 3. -/
def causallyChanged (base late : Tensor Float [2, 4, 3]) : Bool :=
  let base := (base.to FloatArray).data.map Float.toBits
  let late := (late.to FloatArray).data.map Float.toBits
  base.extract 0 6 == late.extract 0 6 && base.extract 12 24 == late.extract 12 24 &&
    base.extract 6 9 != late.extract 6 9 && base.extract 9 12 != late.extract 9 12

/-- `nn.multiheadAttention` of two heads of width 2 under the causal mask, at its initial
parameters on CUDA, changes the outputs of `causalInput` as `causallyChanged` says when token 2 of
the first sequence changes: without input biases through the registered operator
(`functional.multiheadAttention`), and with them through `MultiheadAttention.forward`. -/
def checkCausalLayer : IO Unit := do
  for inputBias in [false, true] do
    let model := nn.multiheadAttention
      { headCount := 2, headWidth := 2, inputBias, outputBias := true }
      (mask := some (Attention.causalMask 4)) (batchShape := [2]) (sequenceLength := 4)
      (modelWidth := 3)
    let session ← (Trainer.create model { backend := .maintained .cuda, seed := 3200 }).open
    let base ← session.predict (causalInput 0)
    unless causallyChanged base (← session.predict (causalInput 1)) do
      throw <| IO.userError
        s!"causal nn.multiheadAttention (input bias {inputBias}) on CUDA: the mask leaks"

/-- Run the buffer and mask checks, then compare the CUDA and CPU tapes on `x` (value and gradients
to `2e-2`) and a batch of two sequences with one tape per sequence. -/
def run : IO Unit := do
  IO.println "=== CUDA kernel coverage: multi_head_attention ==="
  checkSavedBuffers
  checkFiniteInputRegressions
  checkValuesBackwardReplay
  checkFormatCoefficients
  checkHeadSplit
  checkCausalLayer

  -- A blocked extreme score must not influence stabilization. The second row checks the explicit
  -- all-blocked convention used by hard-masked attention.
  let extremeScores ← LibTorch.Buffer.ofFloatArrayIO <|
    FloatArray.mk #[1000.0, -1000.0, 3.0, 4.0]
  let extremeMask ← LibTorch.Buffer.ofFloatArrayIO <|
    FloatArray.mk #[0.0, 1.0, 0.0, 0.0]
  let extremeOut := LibTorch.Buffer.softmax extremeScores 2 2 (some extremeMask)
  let extremeHost := LibTorch.Buffer.toFloatArray extremeOut
  Harness.assertApprox "hard mask ignores blocked row maximum[0]" (extremeHost.get! 0) 0.0
    (tol := 1e-3)
  Harness.assertApprox "hard mask preserves allowed probability[1]" (extremeHost.get! 1) 1.0
    (tol := 1e-3)
  Harness.assertApprox "all-blocked hard mask row[0]" (extremeHost.get! 2) 0.0 (tol := 1e-3)
  Harness.assertApprox "all-blocked hard mask row[1]" (extremeHost.get! 3) 0.0 (tol := 1e-3)
  discard <| LibTorch.Buffer.releaseIO extremeScores
  discard <| LibTorch.Buffer.releaseIO extremeMask
  discard <| LibTorch.Buffer.releaseIO extremeOut

  let outShape : Shape := [n, dModel]

  -- CPU tape
  let t0 : Tape (SomeTensor Float) := Tape.empty
  let (t1, wqId) := Tape.leaf (t := t0) (.ofTensor wq) (name := some "wq")
  let (t2, wkId) := Tape.leaf (t := t1) (.ofTensor wk) (name := some "wk")
  let (t3, wvId) := Tape.leaf (t := t2) (.ofTensor wv) (name := some "wv")
  let (t4, woId) := Tape.leaf (t := t3) (.ofTensor wo) (name := some "wo")
  let (t5, xId) := Tape.leaf (t := t4) (.ofTensor x) (name := some "x")
  let (t6, yId, ()) ← IO.ofExcept
    (Tape.apply (α := Float) t5 "multi_head_attention"
      (Op.multiheadAttention (batch := []) (n := n) (numHeads := numHeads)
        (dModel := dModel) (headDim := headDim) n_ne_zero (some mask))
      (wqId, wkId, wvId, woId, xId, ()))
  let yCpu ← Harness.CUDA.cpuValue (s := outShape) t6 yId
  let seedCpu : SomeTensor Float :=
    SomeTensor.ofTensor (Tensor.full outShape (1.0 : Float))
  let gradsCpu ← IO.ofExcept (Tape.backwardDenseAll (V := SomeTensor Float) (t
      := t6) yId seedCpu)
  let dxCpu ← Harness.CUDA.cpuGrad (s := outShape) gradsCpu xId
  let dWqCpu ← Harness.CUDA.cpuGrad (s := [projDim, dModel]) gradsCpu wqId
  let dWkCpu ← Harness.CUDA.cpuGrad (s := [projDim, dModel]) gradsCpu wkId
  let dWvCpu ← Harness.CUDA.cpuGrad (s := [projDim, dModel]) gradsCpu wvId
  let dWoCpu ← Harness.CUDA.cpuGrad (s := [dModel, projDim]) gradsCpu woId

  -- CUDA tape
  let t0c : Tape LibTorch.SomeBuffer :=
    Tape.empty
  let (t1c, wqIdc) := Tape.leaf (t := t0c) (Harness.CUDA.tensorToSomeBuffer wq)
    (name := some "wq")
  let (t2c, wkIdc) := Tape.leaf (t := t1c) (Harness.CUDA.tensorToSomeBuffer wk)
    (name := some "wk")
  let (t3c, wvIdc) := Tape.leaf (t := t2c) (Harness.CUDA.tensorToSomeBuffer wv)
    (name := some "wv")
  let (t4c, woIdc) := Tape.leaf (t := t3c) (Harness.CUDA.tensorToSomeBuffer wo)
    (name := some "wo")
  let (t5c, xIdc) := Tape.leaf (t := t4c) (Harness.CUDA.tensorToSomeBuffer x)
    (name := some "x")
  let (t6c, directResult) ← LibTorch.Tape.apply t5c "multi_head_attention"
      (Op.multiheadAttention (batch := []) (n := n) (numHeads := numHeads)
        (dModel := dModel) (headDim := headDim) n_ne_zero (some mask))
      (wqIdc, wkIdc, wvIdc, woIdc, xIdc, ()) (pure .float32)
  let (yIdc, ()) ← IO.ofExcept directResult
  let yCuda ← Harness.CUDA.cudaValue (s := outShape) t6c yIdc
  let seedCuda : LibTorch.SomeBuffer :=
    { shape := outShape,
      buffer := ← LibTorch.Buffer.fullIO
        (UInt32.ofNat (Shape.size outShape)) 1.0 }
  let gradsCuda ← IO.ofExcept
    (Tape.backwardDenseAll (t := t6c) yIdc seedCuda)
  let dxCuda ← Harness.CUDA.cudaGrad (s := outShape) gradsCuda xIdc
  let dWqCuda ← Harness.CUDA.cudaGrad (s := [projDim, dModel]) gradsCuda wqIdc
  let dWkCuda ← Harness.CUDA.cudaGrad (s := [projDim, dModel]) gradsCuda wkIdc
  let dWvCuda ← Harness.CUDA.cudaGrad (s := [projDim, dModel]) gradsCuda wvIdc
  let dWoCuda ← Harness.CUDA.cudaGrad (s := [dModel, projDim]) gradsCuda woIdc

  -- Distinct samples are essential here: duplicated samples cannot expose a permutation that
  -- accidentally exchanges the batch and head axes.
  let xSecond : Tensor Float [n, dModel] :=
    (Tensor.from #[
      1.0, 2.0, 3.0, 1.0,
      -2.0, 1.0, 1.0, 3.0
    ]).reshape [n, dModel] (by dsimp; decide)
  let batchIdentity : Tensor Float [dModel, dModel] :=
    (Tensor.from #[
      1.0, 0.0, 0.0, 0.0,
      0.0, 1.0, 0.0, 0.0,
      0.0, 0.0, 1.0, 0.0,
      0.0, 0.0, 0.0, 1.0
    ]).reshape [dModel, dModel] (by dsimp; decide)
  let xFirst : Tensor Float [n, dModel] :=
    (Tensor.from #[
      4.0, 0.0, 1.0, 0.0,
      0.0, 4.0, 0.0, 1.0
    ]).reshape [n, dModel] (by dsimp; decide)
  let xBatch : Tensor Float [2, n, dModel] :=
    Tensor.stack 0 fun i => if i.val = 0 then xFirst else xSecond
  let batchShape : Shape := [2, n, dModel]
  let tb0 : Tape LibTorch.SomeBuffer :=
    Tape.empty
  let (tb1, bwq) :=
    Tape.leaf (t := tb0) (Harness.CUDA.tensorToSomeBuffer batchIdentity)
  let (tb2, bwk) :=
    Tape.leaf (t := tb1) (Harness.CUDA.tensorToSomeBuffer batchIdentity)
  let (tb3, bwv) :=
    Tape.leaf (t := tb2) (Harness.CUDA.tensorToSomeBuffer batchIdentity)
  let (tb4, bwo) :=
    Tape.leaf (t := tb3) (Harness.CUDA.tensorToSomeBuffer batchIdentity)
  let (tb5, bx) := Tape.leaf (t := tb4) (Harness.CUDA.tensorToSomeBuffer xBatch)
  let (tb6, batchResult) ← LibTorch.Tape.apply tb5 "multi_head_attention"
    (Op.multiheadAttention (batch := [2]) (n := n) (numHeads := numHeads)
      (dModel := dModel) (headDim := headDim) n_ne_zero (some mask))
    (bwq, bwk, bwv, bwo, bx, ()) (pure .float32)
  let (byId, ()) ← IO.ofExcept batchResult
  let yBatch ← Harness.CUDA.cudaValue (s := batchShape) tb6 byId
  let batchSeed : LibTorch.SomeBuffer :=
    { shape := batchShape,
      buffer := ← LibTorch.Buffer.fullIO
        (UInt32.ofNat (Shape.size batchShape)) 1.0 }
  let batchGrads ← IO.ofExcept
    (Tape.backwardDenseAll (t := tb6) byId batchSeed)
  let dxBatch ← Harness.CUDA.cudaGrad (s := batchShape) batchGrads bx
  let dWqBatch ← Harness.CUDA.cudaGrad (s := [projDim, dModel]) batchGrads bwq
  let dWkBatch ← Harness.CUDA.cudaGrad (s := [projDim, dModel]) batchGrads bwk
  let dWvBatch ← Harness.CUDA.cudaGrad (s := [projDim, dModel]) batchGrads bwv
  let dWoBatch ← Harness.CUDA.cudaGrad (s := [dModel, projDim]) batchGrads bwo

  -- Compare the batch with two independent CPU tapes, summing shared weight gradients.
  let cpuSample := fun (input : Tensor Float [n, dModel]) => do
    let (tc1, cq) :=
      Tape.leaf (t := (Tape.empty : Tape (SomeTensor Float))) (.ofTensor batchIdentity)
    let (tc2, ck) := Tape.leaf (t := tc1) (.ofTensor batchIdentity)
    let (tc3, cv) := Tape.leaf (t := tc2) (.ofTensor batchIdentity)
    let (tc4, co) := Tape.leaf (t := tc3) (.ofTensor batchIdentity)
    let (tc5, cx) := Tape.leaf (t := tc4) (.ofTensor input)
    let (tc6, cy, ()) ← IO.ofExcept <|
      Tape.apply tc5 "multi_head_attention"
        (Op.multiheadAttention (batch := []) (dModel := dModel) (numHeads := numHeads)
          (headDim := headDim) n_ne_zero (some mask)) (cq, ck, cv, co, cx, ())
    let output ← Harness.CUDA.cpuValue (s := outShape) tc6 cy
    let gradients ← IO.ofExcept <|
      Tape.backwardDenseAll tc6 cy (SomeTensor.ofTensor (Tensor.full outShape (1.0 : Float)))
    let dx ← Harness.CUDA.cpuGrad (s := outShape) gradients cx
    let dq ← Harness.CUDA.cpuGrad (s := [projDim, dModel]) gradients cq
    let dk ← Harness.CUDA.cpuGrad (s := [projDim, dModel]) gradients ck
    let dv ← Harness.CUDA.cpuGrad (s := [projDim, dModel]) gradients cv
    let dw ← Harness.CUDA.cpuGrad (s := [dModel, projDim]) gradients co
    pure (output, dx, dq, dk, dv, dw)
  let (y0, dx0, dq0, dk0, dv0, dw0) ← cpuSample xFirst
  let (y1, dx1, dq1, dk1, dv1, dw1) ← cpuSample xSecond
  let expectedY : Tensor Float batchShape :=
    Tensor.stack 0 fun i => if i.val = 0 then y0 else y1
  let expectedDx : Tensor Float batchShape :=
    Tensor.stack 0 fun i => if i.val = 0 then dx0 else dx1
  assertTensorApprox "batched mha forward" yBatch expectedY (tol := 2e-2)
  assertTensorApprox "batched mha dx" dxBatch expectedDx (tol := 2e-2)
  assertTensorApprox "batched mha dWq" dWqBatch (Tensor.add dq0 dq1) (tol := 2e-2)
  assertTensorApprox "batched mha dWk" dWkBatch (Tensor.add dk0 dk1) (tol := 2e-2)
  assertTensorApprox "batched mha dWv" dWvBatch (Tensor.add dv0 dv1) (tol := 2e-2)
  assertTensorApprox "batched mha dWo" dWoBatch (Tensor.add dw0 dw1) (tol := 2e-2)

  -- The batched entry against the entry of each sequence on the device.
  let cudaSample := fun (input : Tensor Float [n, dModel]) => do
    let (tc1, cq) := Tape.leaf (t := Tape.empty)
      (Harness.CUDA.tensorToSomeBuffer batchIdentity)
    let (tc2, ck) := Tape.leaf (t := tc1)
      (Harness.CUDA.tensorToSomeBuffer batchIdentity)
    let (tc3, cv) := Tape.leaf (t := tc2)
      (Harness.CUDA.tensorToSomeBuffer batchIdentity)
    let (tc4, co) := Tape.leaf (t := tc3)
      (Harness.CUDA.tensorToSomeBuffer batchIdentity)
    let (tc5, cx) := Tape.leaf (t := tc4) (Harness.CUDA.tensorToSomeBuffer input)
    let (tc6, recorded) ← LibTorch.Tape.apply tc5 "multi_head_attention"
      (Op.multiheadAttention (batch := []) (n := n) (numHeads := numHeads)
        (dModel := dModel) (headDim := headDim) n_ne_zero (some mask)) (cq, ck, cv, co, cx, ())
      (pure .float32)
    let (cy, ()) ← IO.ofExcept recorded
    let output ← Harness.CUDA.cudaValue (s := outShape) tc6 cy
    let seed : LibTorch.SomeBuffer :=
      { shape := outShape,
        buffer := ← LibTorch.Buffer.fullIO
          (UInt32.ofNat (Shape.size outShape)) 1.0 }
    let gradients ← IO.ofExcept (Tape.backwardDenseAll (t := tc6) cy seed)
    let dx ← Harness.CUDA.cudaGrad (s := outShape) gradients cx
    let dq ← Harness.CUDA.cudaGrad (s := [projDim, dModel]) gradients cq
    let dk ← Harness.CUDA.cudaGrad (s := [projDim, dModel]) gradients ck
    let dv ← Harness.CUDA.cudaGrad (s := [projDim, dModel]) gradients cv
    let dw ← Harness.CUDA.cudaGrad (s := [dModel, projDim]) gradients co
    pure (output, dx, dq, dk, dv, dw)
  let (cy0, cdx0, cdq0, cdk0, cdv0, cdw0) ← cudaSample xFirst
  let (cy1, cdx1, cdq1, cdk1, cdv1, cdw1) ← cudaSample xSecond
  let perSequenceY : Tensor Float batchShape :=
    Tensor.stack 0 fun i => if i.val = 0 then cy0 else cy1
  let perSequenceDx : Tensor Float batchShape :=
    Tensor.stack 0 fun i => if i.val = 0 then cdx0 else cdx1
  let compared := #[
    ("forward", differences yBatch perSequenceY),
    ("dx", differences dxBatch perSequenceDx),
    ("dWq", differences dWqBatch (Tensor.add cdq0 cdq1)),
    ("dWk", differences dWkBatch (Tensor.add cdk0 cdk1)),
    ("dWv", differences dWvBatch (Tensor.add cdv0 cdv1)),
    ("dWo", differences dWoBatch (Tensor.add cdw0 cdw1))]
  IO.println <| "batched mha entry vs each sequence's entry " ++
    s!"(entries whose bits differ, largest |difference|): {compared}"
  for (label, _, largest) in compared do
    unless largest ≤ 2e-2 do
      throw <| IO.userError s!"batched mha entry vs each sequence's entry, {label}: {largest}"
  -- The values and the input's gradient of a sequence do not depend on the others and agree bit
  -- for bit on this fixture. The projection gradients are summed over all rows at once, so their
  -- last bits may differ.
  for (label, differing, _) in compared.extract 0 2 do
    unless differing == 0 do
      throw <| IO.userError <|
        s!"batched mha entry vs each sequence's entry, {label}: {differing} entries differ"

  assertTensorApprox (s := outShape) "mha forward" yCuda yCpu (tol := 2e-2)
  assertTensorApprox (s := outShape) "mha dx" dxCuda dxCpu (tol := 2e-2)
  assertTensorApprox (s := [projDim, dModel]) "mha dWq" dWqCuda dWqCpu (tol := 2e-2)
  assertTensorApprox (s := [projDim, dModel]) "mha dWk" dWkCuda dWkCpu (tol := 2e-2)
  assertTensorApprox (s := [projDim, dModel]) "mha dWv" dWvCuda dWvCpu (tol := 2e-2)
  assertTensorApprox (s := [dModel, projDim]) "mha dWo" dWoCuda dWoCpu (tol := 2e-2)
  checkMaskedFromScores
  checkScaledDotProductAttention

end Attention
end CUDA
end TorchLeanTest
