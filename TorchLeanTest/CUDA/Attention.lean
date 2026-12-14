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
public import TorchLean.Tensor.TensorPack
public import TorchLean.Tensor.Tactic.Init
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session

/-!
# Multi-head attention on CUDA against the CPU tape

Compares the CPU and CUDA eager tapes on `multi_head_attention`, forward and backward. The
`Recovery` checks test the device recovery of guarded steps (attention's products and pullbacks,
`mulDiv`'s tangents, batch normalization's fallbacks) bit for bit against the specification.
A NaN beside finite entries of a native score cotangent must request the exact recovery. A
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
  -- Tiny Float64 scales through `scaledProductEach`: the products of these operands overflow
  -- binary32, so the flag asks for the exact recovery.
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
  -- product `2^-30` on the device, with no flag.
  let a ← LibTorch.Buffer.fullIO 1 (Float.ofNat (2 ^ 60))
  let (product, flags) ← checked fun _ =>
    .ok (LibTorch.Buffer.scaledBmmGroups false a a 1 1 1 1 0 0 (1 / Float.ofNat (2 ^ 150)))
  unless (← LibTorch.Buffer.toFloatArrayIO flags).data == #[0] do
    throw <| IO.userError "scaled product of a tiny scale flagged its product"
  Harness.assertFloatArrayEq "scaled product of a tiny scale"
    (← LibTorch.Buffer.toFloatArrayIO product)
    (FloatArray.mk #[1 / Float.ofNat (2 ^ 30)])
  for buffer in #[a, product, flags] do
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
    (depth := headDim) (width := headDim) .masked .twoPass
  let (c1, cq) := Tape.leaf (t := (Tape.empty : Tape (Tape.Value Float))) (.ofTensor query)
  let (c2, ck) := Tape.leaf (t := c1) (.ofTensor key)
  let (c3, cv) := Tape.leaf (t := c2) (.ofTensor value)
  let (c4, cy, ()) ← IO.ofExcept
    (Tape.apply (α := Float) c3 "scaled_dot_product_attention" op
      (cq, ck, cv, .data scale, .data mask, ()))
  let yCpu ← Harness.CUDA.cpuValue (s := shape) c4 cy
  let gradsCpu ← IO.ofExcept <|
    Tape.backwardDenseAll (V := Tape.Value Float) (t := c4) cy (Tape.Value.ofTensor seed)
  let (g1, gq) := Tape.leaf (t := Tape.empty) (Harness.CUDA.tensorToSomeBuffer query)
  let (g2, gk) := Tape.leaf (t := g1) (Harness.CUDA.tensorToSomeBuffer key)
  let (g3, gv) := Tape.leaf (t := g2) (Harness.CUDA.tensorToSomeBuffer value)
  let (g4, recorded) ← LibTorch.Tape.apply g3 "scaled_dot_product_attention" op
    (gq, gk, gv, .data scale, .data mask, ()) (pure .float32)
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
    (width := headDim) .masked
  let (c1, cs) := Tape.leaf (t := (Tape.empty : Tape (Tape.Value Float))) (.ofTensor scores)
  let (c2, cv) := Tape.leaf (t := c1) (.ofTensor value)
  let (c3, cm) := Tape.leaf (t := c2) (.ofTensor multiplier)
  let (c4, cy, ()) ← IO.ofExcept
    (Tape.apply (α := Float) c3 "attention_from_scores" op (cs, cv, cm, .data mask, ()))
  let yCpu ← Harness.CUDA.cpuValue (s := outShape) c4 cy
  let gradsCpu ← IO.ofExcept <|
    Tape.backwardDenseAll (V := Tape.Value Float) (t := c4) cy (Tape.Value.ofTensor seed)
  let (g1, gs) := Tape.leaf (t := Tape.empty)
    (Harness.CUDA.tensorToSomeBuffer scores)
  let (g2, gv) := Tape.leaf (t := g1) (Harness.CUDA.tensorToSomeBuffer value)
  let (g3, gm) :=
    Tape.leaf (t := g2) (Harness.CUDA.tensorToSomeBuffer multiplier)
  let (g4, recorded) ← LibTorch.Tape.apply g3 "attention_from_scores" op
    (gs, gv, gm, .data mask, ()) (pure .float32)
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

/-- A NaN beside finite entries of the native score cotangent requests the exact recovery: binary32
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
    .ok (LibTorch.Buffer.attentionValuesBackward false w v (some m) g 1 2 2 1)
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
      (xId, .data (Tensor.scalar beta), ()) (pure .float16)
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
first head's subnormal products ask for the exact recovery, and the second head's products do not.
The second head's first score `(1 + 2^-22) * (1 + 2^-23) - 1` is `3 * 2^-23` on the device and in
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
      (width := 2) .unmasked .twoPass
    let selected ← LibTorch.getReproducibleMatmul
    LibTorch.setReproducibleMatmul true
    let (tape, recorded) ← tryFinally
      (LibTorch.Tape.apply tape "attention" op (qId, kId, vId, .data (Tensor.scalar 1.0), ())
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

/-! ## Range recovery on the device

The exact recovery of flagged products and pullbacks runs on the device. These checks compare it,
bit for bit, with the specification's exact replay of each entry (`Attention.replayProducts?`,
`Attention.replayWeightedProducts?`, `Attention.replayWeightedValues?`,
`Attention.replayVecBackwardCoefficientsRow?`, and `Context.mulDivTangent` and
`Context.mulDivTangentBackwardDivisor` for the pointwise tangents) in the four native dtypes, on
random entries that span the format's range, and check that a flagged call reads nothing on the
host (`LibTorch.NativeCounter.hostReads`). -/

namespace Recovery

/-- A native dtype, its precision in bits and the exponent of its least normal value. -/
structure Format where
  /-- The dtype. -/
  dtype : LibTorch.DType
  /-- Bits of the significand. -/
  precision : Nat
  /-- The exponent of the least normal value. -/
  least : Int
  deriving Repr

/-- binary32, binary64, binary16 and bfloat16. -/
def formats : List Format :=
  [⟨.float32, 24, -126⟩, ⟨.float64, 53, -1022⟩, ⟨.float16, 11, -14⟩, ⟨.bfloat16, 8, -126⟩]

/-- `replay` at the host scalar of `dtype`, with its conversions from and to `Float`, exact on the
values of the dtype. -/
def atScalar {γ : Type} (dtype : LibTorch.DType)
    (replay : {α : Type} → [Storage α] → [Context α] → (Float → α) → (α → Float) → γ) : γ :=
  match dtype with
  | .float64 => replay id id
  | .float16 => replay FloatLib.Floats.Native.Half.ofFloat FloatLib.Floats.Native.Half.toFloat
  | .bfloat16 =>
    replay FloatLib.Floats.Native.BFloat16.ofFloat FloatLib.Floats.Native.BFloat16.toFloat
  | _ => replay Float.toFloat32 Float32.toFloat

/-- A linear congruential sequence: the next state. -/
def next (state : UInt64) : UInt64 := state * 6364136223846793005 + 1442695040888963407

/-- `count` values of the format from the seed: each zero with probability 1/8, else a random
significand of the format's precision times a power of two in `[low, low + spread)`, of random
sign. -/
def sample (f : Format) (seed : UInt64) (count : Nat) (low : Int) (spread : Nat) : FloatArray :=
  Id.run do
    let mut state := next (seed + 1)
    let mut out := FloatArray.emptyWithCapacity count
    for _ in [:count] do
      state := next state
      let bits := state >>> 11
      let zero := bits % 8 == 0
      let negative := (bits >>> 3) % 2 == 1
      let exponent := low + Int.ofNat ((bits >>> 4).toNat % spread)
      let significand := (bits >>> 20).toNat % (2 ^ (f.precision - 1)) + 2 ^ (f.precision - 1)
      let magnitude := Float.scaleB (Float.ofNat significand)
        (exponent - Int.ofNat (f.precision - 1))
      out := out.push (if zero then 0 else if negative then -magnitude else magnitude)
    return out

/-- `values` from `offset` as a `rows × columns` matrix of the scalar, read transposed
(`columns × rows` storage) when `transpose`. -/
def matrix {α : Type} [Storage α] (encode : Float → α) (values : FloatArray)
    (offset rows columns : Nat) (transpose : Bool := false) : Tensor α [rows, columns] :=
  Tensor.stackLeading fun row => Tensor.stackLeading fun column =>
    Tensor.scalar <| encode <| values.get! <| offset +
      (if transpose then column.val * rows + row.val else row.val * columns + column.val)

/-- Throw unless `got` and `want` have the same bits at every entry (`Harness.isBitwiseEqual`),
naming the first entry that differs. -/
def assertBits (label : String) (got want : FloatArray) : IO Unit := do
  unless Harness.isBitwiseEqual got.data want.data do
    let first := (List.range want.size).find? fun i => (got.get! i).toBits != (want.get! i).toBits
    throw <| IO.userError s!"{label}: {got.size} entries against {want.size}, first differing \
      entry {first}: {first.map got.get!} against {first.map want.get!}"

/-- The scaled batched product `scale * a b` of `groups` products `[rows, inner] × [inner,
columns]` (with `b` stored transposed when `transposeB`): where the product's flag is set, every
entry recovered on the device has the bits of `Attention.replayProducts?` at its ordinary entry, and
elsewhere the bits of the ordinary product. Returns how many products were flagged. -/
def checkProduct (f : Format) (a b : FloatArray) (groups rows inner columns : Nat) (scale : Float)
    (transposeB : Bool) : IO Nat := do
  let left ← LibTorch.Buffer.ofFloatArrayIO a f.dtype
  let right ← LibTorch.Buffer.ofFloatArrayIO b f.dtype
  let tB : UInt32 := if transposeB then 1 else 0
  let (g, m, n, p) := (groups.toUInt32, rows.toUInt32, inner.toUInt32, columns.toUInt32)
  let (ordinary, flags) := LibTorch.Buffer.scaledBmmGroups false left right g m n p 0 tB scale
    (recover := false)
  let (recovered, _) := LibTorch.Buffer.scaledBmmGroups false left right g m n p 0 tB scale
  let o ← LibTorch.Buffer.toFloatArrayIO ordinary
  let r ← LibTorch.Buffer.toFloatArrayIO recovered
  let flagged ← LibTorch.Buffer.toFloatArrayIO flags
  let expected := Id.run do
    let mut out := FloatArray.emptyWithCapacity (groups * rows * columns)
    for group in [:groups] do
      for row in [:rows] do
        for column in [:columns] do
          let index := (group * rows + row) * columns + column
          let previous := o.get! index
          let value := if flagged.get! group == 0 then previous else
            atScalar f.dtype fun encode decode =>
              let x := matrix encode a (group * rows * inner) rows inner
              let y := matrix encode b (group * inner * columns) inner columns transposeB
              if hr : row < rows then if hc : column < columns then
                ((Attention.replayProducts? (fun _ : Fin 1 => x) (fun _ => y) (encode scale)
                  (encode previous) ⟨row, hr⟩ ⟨column, hc⟩).map decode).getD previous
              else previous else previous
          out := out.push value
    return out
  assertBits s!"{repr f.dtype} scaled product at scale {scale}, transposeB {transposeB}" r expected
  for buffer in #[left, right, ordinary, flags, recovered] do
    discard <| LibTorch.Buffer.releaseIO buffer
  pure ((List.range groups).countP fun group => flagged.get! group != 0)

/-- Scaled products in every native dtype, with products whose entries are near the least normal
value of the format (flagged) beside products of moderate entries (not flagged), at scales that the
format holds exactly: the recovered entries have the bits of the exact replay, and both kinds of
product occur. -/
def checkProducts : IO Unit := do
  for f in formats do
    let (groups, rows, inner, columns) := (6, 3, 7, 4)
    let half := f.least / 2
    -- Groups 0, 2 and 4 are tiny, 1, 3 and 5 moderate.
    let part (seed : UInt64) (count : Nat) (group : Nat) : FloatArray :=
      if group % 2 == 0 then sample f (seed + group.toUInt64) count (half - 2) 6
      else sample f (seed + group.toUInt64) count (-3) 6
    let joined (seed : UInt64) (count : Nat) : FloatArray :=
      ⟨(List.range groups).foldl (fun out group => out ++ (part seed count group).data) #[]⟩
    let a := joined 11 (rows * inner)
    let b := joined 97 (inner * columns)
    let mut flagged := 0
    for scale in [1.0, 0.5, 4.0] do
      for transposeB in [false, true] do
        flagged := flagged + (← checkProduct f a b groups rows inner columns scale transposeB)
    unless 0 < flagged && flagged < 6 * groups do
      throw <| IO.userError s!"{repr f.dtype} scaled products: {flagged} of {6 * groups} flagged"
  IO.println "attention: flagged scaled products are recovered exactly on the device in binary32, \
    binary64, binary16 and bfloat16: ok"

/-- The values pullback of attention (`Buffer.attentionValuesBackward`) on matrices that all ask for
the exact recovery (each has a weight times multiplier below the least normal value) in every
native dtype: every entry of the score, value and multiplier cotangents has the bits of the
specification's exact replay (`Attention.replayVecBackwardCoefficientsRow?`,
`Attention.replayWeightedValues?`, `Attention.replayWeightedProducts?`), taken at the device's
entry as its ordinary value, so an exact zero may keep either sign. -/
def checkValuesPullback : IO Unit := do
  for f in formats do
    let (groups, rows, keys, width) := (3, 4, 5, 3)
    let scores := groups * rows * keys
    -- Weights of moderate size with one tiny entry a row, so every row is active and every
    -- matrix has a tiny pointwise factor.
    let moderate := sample f 5 scores (-4) 4
    let tinyExponent := f.least / 2 - 2
    let weightValues : FloatArray := ⟨(Array.range scores).map fun e =>
      let w := moderate.get! e
      if e % keys == 1 then Float.scaleB 1 tinyExponent
      else if w == 0 then 0.5 else Float.abs w⟩
    let multiplierValues : FloatArray := ⟨(Array.range scores).map fun e =>
      if e % keys == 1 then Float.scaleB 1 (tinyExponent + 1) else 1⟩
    let gradientValues := sample f 23 (groups * rows * width) (-3) 6
    let valueValues := sample f 41 (groups * keys * width) (-3) 6
    let upload (values : FloatArray) := LibTorch.Buffer.ofFloatArrayIO values f.dtype
    let (w, m, g, v) :=
      (← upload weightValues, ← upload multiplierValues, ← upload gradientValues,
        ← upload valueValues)
    let (ds, dv, dm) := LibTorch.Buffer.attentionValuesBackward false w v (some m) g
      groups.toUInt32 rows.toUInt32 keys.toUInt32 width.toUInt32
    let (dsHost, dvHost, dmHost) :=
      (← LibTorch.Buffer.toFloatArrayIO ds, ← LibTorch.Buffer.toFloatArrayIO dv,
        ← LibTorch.Buffer.toFloatArrayIO dm)
    let (dsWant, dvWant, dmWant) := atScalar f.dtype fun encode decode => Id.run do
      let mut dsOut := FloatArray.emptyWithCapacity scores
      let mut dmOut := FloatArray.emptyWithCapacity scores
      let mut dvOut := FloatArray.emptyWithCapacity (groups * keys * width)
      for group in [:groups] do
        let p := matrix encode weightValues (group * rows * keys) rows keys
        let factor := matrix encode multiplierValues (group * rows * keys) rows keys
        let gr := matrix encode gradientValues (group * rows * width) rows width
        let vt := matrix encode valueValues (group * keys * width) width keys true
        let previousDs := matrix encode dsHost (group * rows * keys) rows keys
        for row in List.finRange rows do
          let coefficients := Attention.weightedProductCoefficients? gr vt factor row
          let replayed := (Attention.replayVecBackwardCoefficientsRow? (p.unstack row)
            (previousDs.unstack row) 1 coefficients).getD (previousDs.unstack row)
          for column in List.finRange keys do
            dsOut := dsOut.push (decode (replayed.getScalar column))
            let previous := dmHost.get! ((group * rows + row.val) * keys + column.val)
            dmOut := dmOut.push <| ((Attention.replayWeightedProducts? gr vt p (encode previous)
              row column).map decode).getD previous
        for key in List.finRange keys do
          for column in List.finRange width do
            let previous := dvHost.get! ((group * keys + key.val) * width + column.val)
            dvOut := dvOut.push <| ((Attention.replayWeightedValues? p factor gr (encode previous)
              key column).map decode).getD previous
      return (dsOut, dvOut, dmOut)
    assertBits s!"{repr f.dtype} recovered score cotangent" dsHost dsWant
    assertBits s!"{repr f.dtype} recovered value cotangent" dvHost dvWant
    assertBits s!"{repr f.dtype} recovered multiplier cotangent" dmHost dmWant
    for buffer in #[w, m, g, v, ds, dv, dm] do
      discard <| LibTorch.Buffer.releaseIO buffer
  IO.println "attention: the values pullback of matrices that ask for recovery is recovered \
    exactly on the device in binary32, binary64, binary16 and bfloat16: ok"

/-- Attention forward and backward on flagged binary32 heads (entries of `2^-70`), directly and
through the tape's two-pass node with a causal mask, read nothing on the host: the native counter of
host reads does not move until the results are downloaded. -/
def checkNoHostReads : IO Unit := do
  let tiny := Float.scaleB 1 (-70)
  let heads : Nat := 3
  let (n, d) := (4, 2)
  let values (seed : UInt64) : FloatArray := ⟨(Array.range (heads * n * d)).map fun e =>
    tiny * (1 + ((next (seed + e.toUInt64) >>> 40).toNat % 7).toFloat)⟩
  let upload (values : FloatArray) := LibTorch.Buffer.ofFloatArrayIO values .float32
  let (q, k, v, g) := (← upload (values 1), ← upload (values 2), ← upload (values 3),
    ← upload (values 4))
  -- The score products are flagged.
  let (_, flags) := LibTorch.Buffer.scaledBmmGroups false q k heads.toUInt32 n.toUInt32
    d.toUInt32 n.toUInt32 0 1 0.5 (recover := false)
  unless (← LibTorch.Buffer.toFloatArrayIO flags).data.all (· != 0) do
    throw <| IO.userError "attention on tiny heads: a score product is not flagged"
  discard <| LibTorch.Buffer.releaseIO flags
  let before ← LibTorch.nativeCounter .hostReads
  let (output, probabilities) ← checked fun _ =>
    LibTorch.Buffer.attention false q k v none heads.toUInt32 n.toUInt32 d.toUInt32 0.5
  let (dq, dk, dv) ← checked fun _ =>
    LibTorch.Buffer.attentionBackward false q k v probabilities g heads.toUInt32 n.toUInt32
      d.toUInt32 0.5
  let direct := (← LibTorch.nativeCounter .hostReads) - before
  let shape : Shape := [heads, n, d]
  let empty : Tape LibTorch.SomeBuffer := Tape.empty
  let (tape, qId) := Tape.leaf (t := empty) { shape, buffer := q }
  let (tape, kId) := Tape.leaf (t := tape) { shape, buffer := k }
  let (tape, vId) := Tape.leaf (t := tape) { shape, buffer := v }
  let op := Op.scaledDotProductAttention (batch := [heads]) (rows := n) (keys := n) (depth := d)
    (width := d) .masked .twoPass
  let before ← LibTorch.nativeCounter .hostReads
  let (tape, recorded) ← LibTorch.Tape.apply tape "attention" op
    (qId, kId, vId, .data (Tensor.scalar 0.5), .data (Attention.causalMask n), ()) (pure .float32)
  let (yId, ()) ← IO.ofExcept recorded
  let gradients ← IO.ofExcept (Tape.backwardDenseAll (t := tape) yId { shape, buffer := g })
  let throughTape := (← LibTorch.nativeCounter .hostReads) - before
  unless direct == 0 && throughTape == 0 do
    throw <| IO.userError s!"attention on flagged heads read the device {direct} times directly \
      and {throughTape} times through the tape"
  for buffer in #[output, probabilities, dq, dk, dv, q, k, v, g] do
    discard <| LibTorch.Buffer.releaseIO buffer
  discard <| pure gradients
  IO.println "attention: forward and backward of flagged heads, directly and through the tape, \
    read nothing on the host: ok"

/-- The tape's two-pass attention keeps the probabilities its pullback reads and not the scores,
which only its forward reads: recording it over 8 heads of 256 positions in binary32 adds to the
bytes the tape's buffers hold the output and one `[256, 256]` matrix per head, where keeping the
scores too held two, and the reverse sweep through the node whose value stands in for the scores
gives finite query, key and value gradients of their shapes. -/
def checkScoresNotKept : IO Unit := do
  let heads : Nat := 8
  let (n, d) := (256, 16)
  let values (seed : UInt64) : FloatArray := ⟨(Array.range (heads * n * d)).map fun e =>
    ((next (seed + e.toUInt64) >>> 40).toNat % 17).toFloat / 16 - 0.5⟩
  let upload (values : FloatArray) := LibTorch.Buffer.ofFloatArrayIO values .float32
  let (q, k, v, g) := (← upload (values 5), ← upload (values 6), ← upload (values 7),
    ← upload (values 8))
  let shape : Shape := [heads, n, d]
  let empty : Tape LibTorch.SomeBuffer := Tape.empty
  let (tape, qId) := Tape.leaf (t := empty) { shape, buffer := q }
  let (tape, kId) := Tape.leaf (t := tape) { shape, buffer := k }
  let (tape, vId) := Tape.leaf (t := tape) { shape, buffer := v }
  let op := Op.scaledDotProductAttention (batch := [heads]) (rows := n) (keys := n) (depth := d)
    (width := d) .masked .twoPass
  let mask := Attention.causalMask n
  -- The mask's upload first, so that the bytes below are the recording's own.
  let (warm, warmed) ← LibTorch.Tape.apply tape "attention" op
    (qId, kId, vId, .data (Tensor.scalar 0.25), .data mask, ()) (pure .float32)
  discard <| IO.ofExcept warmed
  discard <| pure warm
  let before := (← LibTorch.MemoryStats.read).liveBytes
  let (tape, recorded) ← LibTorch.Tape.apply tape "attention" op
    (qId, kId, vId, .data (Tensor.scalar 0.25), .data mask, ()) (pure .float32)
  let (yId, ()) ← IO.ofExcept recorded
  let held := (← LibTorch.MemoryStats.read).liveBytes - before
  let scores := (heads * n * n * 4).toUInt64
  let output := (heads * n * d * 4).toUInt64
  unless held < output + scores + scores / 2 do
    throw <| IO.userError s!"two-pass attention: the recording holds {held} bytes, the output \
      {output} and the probabilities {scores}: the scores are kept too"
  let gradients ← IO.ofExcept (Tape.backwardDenseAll (t := tape) yId { shape, buffer := g })
  for id in [qId, kId, vId] do
    let some gradient := gradients[id]? | throw <| IO.userError "two-pass attention: no gradient"
    let entries := (← LibTorch.Buffer.toFloatArrayIO gradient.buffer).data
    unless gradient.shape == shape && entries.size == heads * n * d &&
        entries.all (fun x => !x.isNaN && !x.isInf) do
      throw <| IO.userError s!"two-pass attention: the gradient of node {id} is not a finite \
        tensor of shape {shape}"
  IO.println s!"attention: the two-pass recording holds {held} bytes (output {output}, \
    probabilities {scores}), not the scores: ok"

/-- The pullback of attention from scores on a graph (the GAT's `functional.attentionFromScores`
over `heads` heads and a neighbour mask), whose output cotangent is zero on most nodes (the
unlabeled ones) and near binary32's least normal value elsewhere, reads nothing on the host, and
agrees with the binary64 CPU tape to `1e-4` after both are scaled by `2^125`. -/
def checkGraphAttention : IO Unit := do
  let (heads, nodes, width) := (2, 6, 3)
  let neighbours : Tensor Bool [nodes, nodes] := Tensor.ofCoordFn fun c =>
    let (i, j) := (Shape.Coord.index c 0, Shape.Coord.index c 1)
    i == j || (i + 1) % nodes == j || (j + 2) % nodes == i
  let scoreShape : Shape := [heads, nodes, nodes]
  let outShape : Shape := [heads, nodes, width]
  let scores : Tensor Float [heads, nodes, nodes] := Tensor.ofFlatFn fun i =>
    ((next i.val.toUInt64 >>> 40).toNat % 13).toFloat / 4 - 1.5
  let value : Tensor Float [heads, nodes, width] := Tensor.ofFlatFn fun i =>
    ((next (i.val.toUInt64 + 77) >>> 40).toNat % 11).toFloat / 5 - 1
  let multiplier : Tensor Float [heads, nodes, nodes] := Tensor.full _ 1
  -- Only nodes 1 and 4 are labeled; their cotangent rows are near binary32's least normal value,
  -- so the products of the pullback are flagged and recovered.
  let seed : Tensor Float [heads, nodes, width] := Tensor.ofCoordFn fun c =>
    let node := Shape.Coord.index c 1
    if node == 1 || node == 4 then Float.scaleB 1 (-125) * (1 + (Shape.Coord.index c 2).toFloat)
    else 0
  let op := Op.attentionFromScores (batch := [heads]) (rows := nodes) (keys := nodes)
    (width := width) .masked
  let (c1, cs) := Tape.leaf (t := (Tape.empty : Tape (Tape.Value Float))) (.ofTensor scores)
  let (c2, cv) := Tape.leaf (t := c1) (.ofTensor value)
  let (c3, cm) := Tape.leaf (t := c2) (.ofTensor multiplier)
  let (c4, cy, ()) ← IO.ofExcept
    (Tape.apply (α := Float) c3 "attention_from_scores" op (cs, cv, cm, .data neighbours, ()))
  let gradsCpu ← IO.ofExcept <|
    Tape.backwardDenseAll (V := Tape.Value Float) (t := c4) cy (Tape.Value.ofTensor seed)
  let (g1, gs) := Tape.leaf (t := Tape.empty) (Harness.CUDA.tensorToSomeBuffer scores)
  let (g2, gv) := Tape.leaf (t := g1) (Harness.CUDA.tensorToSomeBuffer value)
  let (g3, gm) := Tape.leaf (t := g2) (Harness.CUDA.tensorToSomeBuffer multiplier)
  let seedBuffer := Harness.CUDA.tensorToSomeBuffer seed
  let before ← LibTorch.nativeCounter .hostReads
  let (g4, recorded) ← LibTorch.Tape.apply g3 "attention_from_scores" op
    (gs, gv, gm, .data neighbours, ()) (pure .float32)
  let (gy, ()) ← IO.ofExcept recorded
  let gradsCuda ← IO.ofExcept (Tape.backwardDenseAll (t := g4) gy seedBuffer)
  let reads := (← LibTorch.nativeCounter .hostReads) - before
  unless reads == 0 do
    throw <| IO.userError s!"graph attention's pullback read the device {reads} times"
  let scale := Float.scaleB 1 125
  let rescaled {s : Shape} (t : Tensor Float s) : Tensor Float s := t.map (· * scale)
  assertTensorApprox "graph attention, scores gradient"
    (rescaled (← Harness.CUDA.cudaGrad (s := scoreShape) gradsCuda gs))
    (rescaled (← Harness.CUDA.cpuGrad (s := scoreShape) gradsCpu cs)) (tol := 1e-4)
  assertTensorApprox "graph attention, value gradient"
    (rescaled (← Harness.CUDA.cudaGrad (s := outShape) gradsCuda gv))
    (rescaled (← Harness.CUDA.cpuGrad (s := outShape) gradsCpu cv)) (tol := 1e-4)
  IO.println "attention: the pullback of graph attention with zero and tiny node cotangents reads \
    nothing on the host and agrees with the CPU tape: ok"

/-- `Buffer.mulDivTangent` and `Buffer.mulDivTangentBackwardDivisor` (the tangent of `a b / c` and
its pullback to `c`, `Op.mulDivTangent`'s value and divisor pullback, which third and higher
input derivatives reach) of native buffers in the four dtypes have, at every entry, the bits of
`Context.mulDivTangent` and `Context.mulDivTangentBackwardDivisor` at the dtype's host scalar, on
512 entries of which half span the format's whole range (subnormals included) and half are
moderate; in each dtype some entries are recovered (the result is not the checked arithmetic's),
and the calls read nothing on the host. -/
def checkTangents : IO Unit := do
  for f in formats do
    let n := 512
    let low := f.least - Int.ofNat (f.precision - 1)
    let spread := (1 - f.least - low + 1).toNat
    let column (seed : UInt64) : FloatArray :=
      ⟨(sample f seed (n / 2) low spread).data ++ (sample f (seed + 99) (n / 2) (-3) 6).data⟩
    -- The divisor `c` (input 3) is nonzero, so no entry is a quotient by zero.
    let columns := (List.range 7).map fun k =>
      let values := column (40 + 7 * k.toUInt64 + f.precision.toUInt64)
      if k == 3 then ⟨values.data.map fun x => if x == 0 then 1 else x⟩ else values
    let buffers ← columns.mapM (LibTorch.Buffer.ofFloatArrayIO · f.dtype)
    -- The inputs as stored, so that the host computes at the device's values.
    let stored ← buffers.mapM LibTorch.Buffer.toFloatArrayIO
    let [g, a, b, c, da, db, dc] := buffers | throw <| IO.userError "tangents: seven columns"
    let before ← LibTorch.nativeCounter .hostReads
    let (tangent, divisor) ← checked fun _ =>
      .ok (LibTorch.Buffer.mulDivTangent a b c da db dc,
        LibTorch.Buffer.mulDivTangentBackwardDivisor g a b c da db dc)
    let reads := (← LibTorch.nativeCounter .hostReads) - before
    unless reads == 0 do
      throw <| IO.userError s!"{repr f.dtype} tangents read the device {reads} times"
    let entry (i : Nat) : Array Float := (stored.map (·.get! i)).toArray
    let atEntry (i : Nat) : Float × Float × Bool × Bool := atScalar f.dtype fun encode decode =>
      let x := (entry i).map encode
      let (g, a, b, c, da, db, dc) := (x[0]!, x[1]!, x[2]!, x[3]!, x[4]!, x[5]!, x[6]!)
      let t := Context.mulDivTangent a b c da db dc
      let p := Context.mulDivTangentBackwardDivisor g a b c da db dc
      -- The checked arithmetic's values, without recovery.
      let sum := Algebraic.mulDiv da b c + Algebraic.mulDiv a db c - Context.mulDivSquare dc a b c
      let chain := g * ((dc + dc) * (a * b) / c - (da * b + a * db)) / c / c
      (decode t, decode p, (decode t).toBits != (decode sum).toBits,
        (decode p).toBits != (decode chain).toBits)
    let expected := (List.range n).map atEntry
    assertBits s!"{repr f.dtype} mulDivTangent" (← LibTorch.Buffer.toFloatArrayIO tangent)
      ⟨(expected.map (·.1)).toArray⟩
    assertBits s!"{repr f.dtype} mulDivTangentBackwardDivisor"
      (← LibTorch.Buffer.toFloatArrayIO divisor) ⟨(expected.map (·.2.1)).toArray⟩
    let recovered := (expected.filter (·.2.2.1)).length
    let recoveredDivisor := (expected.filter (·.2.2.2)).length
    unless 0 < recovered && 0 < recoveredDivisor do
      throw <| IO.userError s!"{repr f.dtype} tangents: {recovered} and {recoveredDivisor} \
        recovered entries"
    for buffer in buffers ++ [tangent, divisor] do
      discard <| LibTorch.Buffer.releaseIO buffer
  IO.println "attention: the tangent of a b / c and its pullback to c are recovered exactly on \
    the device in binary32, binary64, binary16 and bfloat16 and read nothing on the host: ok"

/-- Attention from scores with a constant multiplier (a leaf that needs no gradient, as the GAT's
broadcast ones): the pullback gives no multiplier cotangent and the bits of the score and value
cotangents of the same node whose multiplier needs one, on a graph with cotangents near binary32's
least normal value, whose products are recovered. -/
def checkConstantMultiplier : IO Unit := do
  let (heads, nodes, width) := (2, 5, 3)
  let scoreShape : Shape := [heads, nodes, nodes]
  let outShape : Shape := [heads, nodes, width]
  let scores : Tensor Float [heads, nodes, nodes] := Tensor.ofFlatFn fun i =>
    ((next (i.val.toUInt64 + 5) >>> 40).toNat % 13).toFloat / 4 - 1.5
  let value : Tensor Float [heads, nodes, width] := Tensor.ofFlatFn fun i =>
    ((next (i.val.toUInt64 + 91) >>> 40).toNat % 11).toFloat / 5 - 1
  let multiplier : Tensor Float [heads, nodes, nodes] := Tensor.full _ 1
  let seed : Tensor Float [heads, nodes, width] := Tensor.ofFlatFn fun i =>
    Float.scaleB 1 (-125) * (1 + (i.val % 3).toFloat)
  let op := Op.attentionFromScores (batch := [heads]) (rows := nodes) (keys := nodes)
    (width := width) .unmasked
  let run (constant : Bool) : IO (Tensor Float [heads, nodes, nodes] ×
      Tensor Float [heads, nodes, width]) := do
    let (g1, gs) := Tape.leaf (t := Tape.empty) (Harness.CUDA.tensorToSomeBuffer scores)
    let (g2, gv) := Tape.leaf (t := g1) (Harness.CUDA.tensorToSomeBuffer value)
    let (g3, gm) := Tape.leaf (t := g2) (Harness.CUDA.tensorToSomeBuffer multiplier)
      (requiresGrad := !constant)
    let (g4, recorded) ← LibTorch.Tape.apply g3 "attention_from_scores" op
      (gs, gv, gm, ()) (pure .float32)
    let (gy, ()) ← IO.ofExcept recorded
    let grads ← IO.ofExcept
      (Tape.backwardDenseAll (t := g4) gy (Harness.CUDA.tensorToSomeBuffer seed))
    pure (← Harness.CUDA.cudaGrad (s := scoreShape) grads gs,
      ← Harness.CUDA.cudaGrad (s := outShape) grads gv)
  let (dsConstant, dvConstant) ← run true
  let (ds, dv) ← run false
  unless dsConstant.bits == ds.bits && dvConstant.bits == dv.bits do
    throw <| IO.userError "attention with a constant multiplier: the score or value cotangent \
      differs from the node with a learned multiplier"
  -- The buffer entry itself: no multiplier cotangent, and the same score and value cotangents.
  let (b, n, w) := (heads.toUInt32, nodes.toUInt32, width.toUInt32)
  let weights := LibTorch.Buffer.softmax (Harness.CUDA.tensorToSomeBuffer scores).buffer
    (b * n) n none
  let v := (Harness.CUDA.tensorToSomeBuffer value).buffer
  let m := (Harness.CUDA.tensorToSomeBuffer multiplier).buffer
  let g := (Harness.CUDA.tensorToSomeBuffer seed).buffer
  let (ds1, dv1, dm1) := LibTorch.Buffer.attentionValuesBackward false weights v (some m) g b n n w
  let (ds0, dv0, dm0) := LibTorch.Buffer.attentionValuesBackward false weights v (some m) g b n n w
    (multiplierCotangent := false)
  let words (x : LibTorch.Buffer) := LibTorch.Buffer.toBytesIO x
  unless LibTorch.Buffer.size dm0 == 0 && LibTorch.Buffer.size dm1 == b * n * n &&
      (← words ds0) == (← words ds1) && (← words dv0) == (← words dv1) do
    throw <| IO.userError "attentionValuesBackward without a multiplier cotangent: a different \
      score or value cotangent, or a multiplier cotangent"
  -- The multiplier one (`none`): no buffer of ones, and the bits of the buffer of ones, on these
  -- recovered products and on weights with subnormal entries, whose factor test alone asks.
  let (dsOne, dvOne, dmOne) :=
    LibTorch.Buffer.attentionValuesBackward false weights v none g b n n w
  let tiny : Tensor Float [heads, nodes, nodes] := Tensor.ofFlatFn fun i =>
    if i.val % 4 == 1 then Float.scaleB 1 (-140) else 0.25 + (i.val % 3).toFloat / 8
  let tinyWeights := (Harness.CUDA.tensorToSomeBuffer tiny).buffer
  let ordinary := (Harness.CUDA.tensorToSomeBuffer (Tensor.ofFlatFn fun i =>
    (1 + (i.val % 5).toFloat) / 8 : Tensor Float [heads, nodes, width])).buffer
  let (dsT, dvT, _) := LibTorch.Buffer.attentionValuesBackward false tinyWeights v (some m) ordinary
    b n n w (multiplierCotangent := false)
  let (dsTOne, dvTOne, dmTOne) := LibTorch.Buffer.attentionValuesBackward false tinyWeights v none
    ordinary b n n w
  unless LibTorch.Buffer.size dmOne == 0 && LibTorch.Buffer.size dmTOne == 0 &&
      (← words dsOne) == (← words ds0) && (← words dvOne) == (← words dv0) &&
      (← words dsTOne) == (← words dsT) && (← words dvTOne) == (← words dvT) do
    throw <| IO.userError "attentionValuesBackward with the multiplier one: a score or value \
      cotangent differs from the buffer of ones', or a multiplier cotangent"
  IO.println "attention: a constant multiplier gets no cotangent, the score and value cotangents \
    keep their bits, and the multiplier one has the bits of a buffer of ones: ok"

/-! ### The fused steps

The native steps that one kernel computes, against the same steps as separate buffer operations, bit
for bit:
the values pullback of attention before its recovery (`Buffer.attentionValuesFinish` against
`Buffer.reduceSumAxis`, `Buffer.mask`, `Buffer.mul` and `Buffer.softmaxByRowBackward`), with and
without deterministic algorithms; the ordered sums of `Buffer.reduceSumAxis` against the fold in
order on the host; the hard-masked softmax with a mask that every matrix of the batch shares, with
the mask of every row, and through ATen's `masked_fill` steps (a mask of another dtype); the range
flags of the scaled product against the rule `scaled_product` states; and attention recorded as
`Op.scaledDotProductAttention` against the fused buffer functions. -/

/-- `Buffer.attentionValuesBackward`'s steps before its recovery as separate buffer operations,
the composition that `Buffer.attentionValuesFinish` computes in one kernel: `(ds, dv, dm)`. -/
def composedValues (weights value : LibTorch.Buffer) (multiplier : Option LibTorch.Buffer)
    (gradient : LibTorch.Buffer) (batch rows keys width : UInt32) :
    LibTorch.Buffer × LibTorch.Buffer × LibTorch.Buffer :=
  let queries := (batch * rows).toNat
  let active := LibTorch.Buffer.reduceSumAxis weights #[queries, keys.toNat] 1
  let gradient := LibTorch.Buffer.mask gradient
    (LibTorch.Buffer.broadcastTo active #[queries] #[queries, width.toNat] #[1, 0])
  let (dp, _) := LibTorch.Buffer.scaledBmmGroups false gradient value batch rows width keys 0 1 1
    (recover := false)
  let dp := LibTorch.Buffer.mask dp
    (LibTorch.Buffer.broadcastTo active #[queries] #[queries, keys.toNat] #[1, 0])
  let mixed := multiplier.elim weights (LibTorch.Buffer.mul weights)
  let dv := LibTorch.Buffer.scaledProductEach false mixed gradient batch keys rows width 1
    (transposeA := true)
  let allowed := LibTorch.Buffer.mask dp weights
  let weighted := multiplier.elim allowed (LibTorch.Buffer.mul allowed)
  (LibTorch.Buffer.softmaxByRowBackward weights weighted (batch * rows) keys, dv,
    LibTorch.Buffer.mul dp weights)

/-- Throw unless two buffers hold the same bytes, naming the first entry that differs. -/
def assertSameBuffers (label : String) (got want : LibTorch.Buffer) : IO Unit := do
  unless (← LibTorch.Buffer.toBytesIO got) == (← LibTorch.Buffer.toBytesIO want) do
    assertBits label (← LibTorch.Buffer.toFloatArrayIO got) (← LibTorch.Buffer.toFloatArrayIO want)
    throw <| IO.userError s!"{label}: the bytes differ"

/-- `count` positive values of the format: `sample`'s magnitudes, a zero replaced by `1/2`. -/
def positive (f : Format) (seed : UInt64) (count : Nat) (low : Int) (spread : Nat) : FloatArray :=
  ⟨(sample f seed count low spread).data.map fun x => if x == 0 then 0.5 else Float.abs x⟩

/-- The values pullback's fused step against `composedValues`, bit for bit, in every native dtype,
with and without deterministic algorithms, with a multiplier (and its cotangent) and without, over
rows of 1, 5, 33, 300 and 2100 keys (past the keys a block holds in shared memory in every dtype),
under a mask with a fully blocked row. The weights are a masked softmax and the gradient and value
are positive, so no matrix asks for recovery but the first, which a NaN score and an infinite
gradient entry make unusable, so every matrix keeps the native results that both compute. -/
def checkValuesSteps : IO Unit := do
  let previous ← LibTorch.getDeterministic
  try
    for f in formats do
      for deterministic in [true, false] do
        LibTorch.setDeterministic deterministic
        for (groups, rows, keys, width) in
            [(3, 4, 5, 3), (2, 3, 33, 4), (2, 5, 300, 2), (2, 2, 1, 3), (2, 2, 2100, 2)] do
          for weighted in [false, true] do
            let scoreCount := groups * rows * keys
            let scoreValues : FloatArray := ⟨(sample f 7 scoreCount (-4) 3).data.set! 0
              (0.0 / 0.0)⟩
            let maskValues : FloatArray := ⟨(Array.range (rows * keys)).map fun e =>
              if e / keys == 1 || (e / keys == 0 && e % keys == keys - 1 && keys > 1) then 0 else 1⟩
            let gradientValues : FloatArray :=
              ⟨(positive f 23 (groups * rows * width) (-3) 4).data.set! 0 (1.0 / 0.0)⟩
            let upload (values : FloatArray) := LibTorch.Buffer.ofFloatArrayIO values f.dtype
            let scores ← upload scoreValues
            let mask ← upload maskValues
            let weights := LibTorch.Buffer.softmax scores (groups * rows).toUInt32 keys.toUInt32
              (some mask)
            let g ← upload gradientValues
            let v ← upload (positive f 41 (groups * keys * width) (-3) 4)
            let m ← upload (positive f 59 scoreCount (-1) 2)
            let multiplier := if weighted then some m else none
            let (b, r, k, w) := (groups.toUInt32, rows.toUInt32, keys.toUInt32, width.toUInt32)
            let (ds, dv, dm) := LibTorch.Buffer.attentionValuesBackward false weights v multiplier
              g b r k w (multiplierCotangent := weighted)
            let (ds', dv', dm') := composedValues weights v multiplier g b r k w
            let label := s!"{repr f.dtype} values pullback, deterministic {deterministic}, \
              {groups} x {rows} x {keys} x {width}, multiplier {weighted}"
            assertSameBuffers s!"{label}: score cotangent" ds ds'
            assertSameBuffers s!"{label}: value cotangent" dv dv'
            if weighted then assertSameBuffers s!"{label}: multiplier cotangent" dm dm'
            for buffer in #[scores, mask, weights, g, v, m, ds, dv, dm, ds', dv', dm'] do
              discard <| LibTorch.Buffer.releaseIO buffer
  finally
    LibTorch.setDeterministic previous
  IO.println "attention: the fused values pullback has the bits of its buffer steps in binary32, \
    binary64, binary16 and bfloat16, with and without deterministic algorithms: ok"

/-- `a + b` as ATen adds two values of the format: in binary64 for binary64, in binary32 rounded
once more to the format otherwise. -/
def formatPlus (f : Format) (a b : Float) : Float :=
  atScalar f.dtype fun encode decode =>
    match f.dtype with
    | .float64 => a + b
    | _ => decode (encode (a.toFloat32 + b.toFloat32).toFloat)

/-- `Buffer.reduceSumAxis` with deterministic algorithms against the fold in order from `+0` on the
host, each step ATen's sum in the format, along the middle axis of `[outer, extent, inner]` views
(rows of one chunk and of several, columns in partial groups of eight, an axis of one), entries of
both signs over 12 binades with zeros, a `-0` and a NaN: the same bits, a NaN where the host has
one. -/
def checkOrderedSums : IO Unit := do
  let previous ← LibTorch.getDeterministic
  try
    LibTorch.setDeterministic true
    for f in formats do
      for (outer, extent, inner) in
          [(5, 300, 1), (3, 1, 4), (2, 700, 9), (1, 513, 1), (2, 3, 40)] do
        let count := outer * extent * inner
        let values : FloatArray :=
          ⟨((sample f 13 count (-6) 12).data.set! 1 (-0.0)).set! (count - 1) (0.0 / 0.0)⟩
        let x ← LibTorch.Buffer.ofFloatArrayIO values f.dtype
        let sums := LibTorch.Buffer.reduceSumAxis x #[outer, extent, inner] 1
        let got ← LibTorch.Buffer.toFloatArrayIO sums
        let host := atScalar f.dtype fun encode decode =>
          (Array.range (outer * inner)).map fun e =>
            let (o, i) := (e / inner, e % inner)
            (List.range extent).foldl (fun acc k =>
              formatPlus f acc (decode (encode (values.get! ((o * extent + k) * inner + i))))) 0
        unless got.size == host.size && (List.range host.size).all (fun e =>
            (got.get! e).toBits == host[e]!.toBits || ((got.get! e).isNaN && host[e]!.isNaN)) do
          throw <| IO.userError s!"{repr f.dtype} ordered sums of [{outer}, {extent}, {inner}]: \
            {got.toList.take 8} against {host.toList.take 8}"
        for buffer in #[x, sums] do
          discard <| LibTorch.Buffer.releaseIO buffer
  finally
    LibTorch.setDeterministic previous
  IO.println "attention: deterministic sums along an axis are the fold in order of the format in \
    binary32, binary64, binary16 and bfloat16: ok"

/-- The hard-masked softmax with one `[rows, keys]` mask that every matrix of a batch reads, with
the mask of every row, and with that mask in another dtype (ATen's `masked_fill` steps): the same
bits, in every native dtype, with infinite and NaN scores among the allowed ones, a NaN mask entry
(which allows), a row that allows nothing and a row that allows one key. -/
def checkMaskedSoftmax : IO Unit := do
  for f in formats do
    let (batch, rows, keys) := (3, 4, 37)
    let count := batch * rows * keys
    let scoreValues : FloatArray := ⟨(((sample f 31 count (-3) 6).data.set! 2 (1.0 / 0.0)).set! 40
      (-1.0 / 0.0)).set! 80 (0.0 / 0.0)⟩
    let maskRow (e : Nat) : Float :=
      let (row, key) := (e / keys, e % keys)
      if row == 1 then 0 else if row == 2 then (if key == 5 then 1 else 0)
      else if key == 3 then 0.0 / 0.0 else if key % 4 == 1 then 0 else 1
    let shared : FloatArray := ⟨(Array.range (rows * keys)).map maskRow⟩
    let full : FloatArray := ⟨(Array.range count).map fun e => maskRow (e % (rows * keys))⟩
    let other : LibTorch.DType := if f.dtype == .float64 then .float32 else .float64
    let scores ← LibTorch.Buffer.ofFloatArrayIO scoreValues f.dtype
    let maskShared ← LibTorch.Buffer.ofFloatArrayIO shared f.dtype
    let maskFull ← LibTorch.Buffer.ofFloatArrayIO full f.dtype
    let maskOther ← LibTorch.Buffer.ofFloatArrayIO shared other
    let (n, k) := ((batch * rows).toUInt32, keys.toUInt32)
    let a := LibTorch.Buffer.softmax scores n k (some maskShared)
    let b := LibTorch.Buffer.softmax scores n k (some maskFull)
    let c := LibTorch.Buffer.softmax scores n k (some maskOther)
    assertSameBuffers s!"{repr f.dtype} masked softmax, shared and full masks" a b
    assertSameBuffers s!"{repr f.dtype} masked softmax, word steps and ATen's" a c
    for buffer in #[scores, maskShared, maskFull, maskOther, a, b, c] do
      discard <| LibTorch.Buffer.releaseIO buffer
  IO.println "attention: the masked softmax with a shared mask has the bits of the full mask's and \
    of ATen's masked steps in binary32, binary64, binary16 and bfloat16: ok"

/-- The range flag of one `rows × inner` by `inner × columns` product under the rule of
`scaled_product` (`matmul.cpp`), at the scalar of `dtype` (binary32 or binary64): `a` and `b` the
operands, `whole` the unscaled product and `value` the result as the device computed them, `split`
for a scale below one in magnitude with the operand factors `leftScale` and `rightScale`. -/
def hostFlag (wide : Bool) (a b whole value : Array Float) (rows inner columns : Nat)
    (split : Bool) (leftScale rightScale : Float) : Bool :=
  let times (x y : Float) : Float := if wide then x * y else (x.toFloat32 * y.toFloat32).toFloat
  let tiny : Float := if wide then Float.scaleB 1 (-1022) else Float.scaleB 1 (-126)
  let largest : Float := if wide then 1.7976931348623157e308 else 3.4028234663852886e38
  let nonfinite := (a ++ b).any (!·.isFinite)
  let nonzero := fun (x : Float) => x.isFinite && x != 0
  let least (xs : Array Float) := xs.foldl (fun l x => if nonzero x then min l x.abs else l)
    (1.0 / 0.0)
  let most (xs : Array Float) := xs.foldl (fun l x => if x.isFinite then max l x.abs else l) 0
  let rowNonzero (i : Nat) := (List.range inner).any fun k => nonzero a[i * inner + k]!
  let columnNonzero (j : Nat) := (List.range inner).any fun k => nonzero b[k * columns + j]!
  let scaledLost := split && ((a.any fun x => nonzero x && (times x leftScale).abs < tiny) ||
    (b.any fun x => nonzero x && (times x rightScale).abs < tiny))
  let resultLost (r : Array Float) := (List.range (rows * columns)).any fun e =>
    !r[e]!.isFinite || (r[e]!.abs < tiny && rowNonzero (e / columns) && columnNonzero (e % columns))
  let lost := scaledLost || (!split && resultLost whole) || resultLost value
  let range := rows * inner != 0 && inner * columns != 0 &&
    (times (least a) (least b) < tiny || times (most a) (most b) > largest)
  (lost || range) && !nonfinite

/-- The range flags of `Buffer.scaledBmmGroups` against `hostFlag`, in binary32 and binary64, over
products of moderate entries, of entries near the least normal value and near the largest finite
value, of a zero row, of rows that cancel to zero, of a nonfinite entry, and with scales one, four,
one half and `2^-100`, which splits so that a scaled entry is tiny. -/
def checkRangeFlags : IO Unit := do
  for f in formats.filter (fun f => f.dtype == .float32 || f.dtype == .float64) do
    let wide := f.dtype == .float64
    let (groups, rows, inner, columns) := (8, 5, 6, 7)
    let part (seed : UInt64) (count group : Nat) : Array Float :=
      let values := match group % 4 with
        | 0 => sample f (seed + group.toUInt64) count (-3) 6
        | 1 => sample f (seed + group.toUInt64) count (f.least / 2 - 1) 3
        | 2 => sample f (seed + group.toUInt64) count (if wide then 500 else 62) 3
        | _ => sample f (seed + group.toUInt64) count (-2) 3
      let values := values.data
      if group == 3 then (List.range inner).foldl (fun xs k =>
        xs.set! k (if k == 0 then 1.0 else if k == 1 then -1.0 else 0)) values
      else if group == 5 then values.set! 2 (1.0 / 0.0)
      else if group == 6 then (List.range inner).foldl (fun xs k => xs.set! k 0) values
      else values
    let joined (seed : UInt64) (count : Nat) : Array Float :=
      (List.range groups).foldl (fun out group => out ++ part seed count group) #[]
    -- Group 3's first row `[1, -1, 0, ...]` cancels against a right operand whose first two rows
    -- are equal.
    let a := joined 11 (rows * inner)
    let b0 := joined 97 (inner * columns)
    let b := (List.range columns).foldl (fun xs j =>
      xs.set! ((3 * inner + 1) * columns + j) xs[(3 * inner) * columns + j]!) b0
    let left ← LibTorch.Buffer.ofFloatArrayIO ⟨a⟩ f.dtype
    let right ← LibTorch.Buffer.ofFloatArrayIO ⟨b⟩ f.dtype
    let (g, m, n, p) := (groups.toUInt32, rows.toUInt32, inner.toUInt32, columns.toUInt32)
    let wholeBuffer := LibTorch.Buffer.bmm false left right g m n p
    let whole ← LibTorch.Buffer.toFloatArrayIO wholeBuffer
    for scale in [1.0, 4.0, 0.5, Float.scaleB 1 (-100)] do
      let (value, flags) := LibTorch.Buffer.scaledBmmGroups false left right g m n p 0 0 scale
        (recover := false)
      let valueHost ← LibTorch.Buffer.toFloatArrayIO value
      let flagHost ← LibTorch.Buffer.toFloatArrayIO flags
      let split := scale != 0 && scale.abs < 1
      let power := Float.scaleB 1 (Int.tdiv (Float.frExp scale).2 2)
      let operand (x : Float) := if wide then x else x.toFloat32.toFloat
      for group in [:groups] do
        let slice (xs : Array Float) (size : Nat) := xs.extract (group * size) ((group + 1) * size)
        let want := hostFlag wide (slice a (rows * inner)) (slice b (inner * columns))
          (slice whole.data (rows * columns)) (slice valueHost.data (rows * columns)) rows inner
          columns split (operand power) (operand (scale / power))
        unless want == (flagHost.get! group != 0) do
          throw <| IO.userError s!"{repr f.dtype} range flag of product {group} at scale {scale}: \
            {flagHost.get! group} where the rule gives {want}"
      for buffer in #[value, flags] do
        discard <| LibTorch.Buffer.releaseIO buffer
    for buffer in #[left, right, wholeBuffer] do
      discard <| LibTorch.Buffer.releaseIO buffer
  IO.println "attention: the range flags of scaled products follow their rule in binary32 and \
    binary64: ok"

/-- Masked attention recorded as `Op.scaledDotProductAttention` on the CUDA tape (the scaled scores
node and the attention node) against the fused buffer functions `Buffer.attention` and
`Buffer.attentionBackward` on the same operands, in every native dtype: the same output and query,
key and value cotangents, bit for bit, so composed and fused attention share their bits. -/
def checkRoutes : IO Unit := do
  for f in formats do
    let (heads, rows, depth) := (3, 6, 4)
    let count := heads * rows * depth
    let scaleValue : Float := 0.5
    let maskTensor : Tensor Bool [6, 6] := Tensor.ofFlatFn fun e => decide (e.val % 6 ≤ e.val / 6)
    let upload (seed : UInt64) :=
      LibTorch.Buffer.ofFloatArrayIO (sample f seed count (-2) 4) f.dtype
    let (q, k, v, seed) := (← upload 3, ← upload 5, ← upload 7, ← upload 9)
    let shape : Shape := [heads, rows, depth]
    let op := Op.scaledDotProductAttention (batch := [heads]) (rows := 6) (keys := 6)
      (depth := 4) (width := 4) .masked .twoPass
    let some' (b : LibTorch.Buffer) : LibTorch.SomeBuffer := { shape, buffer := b }
    let (g1, gq) := Tape.leaf (t := Tape.empty) (some' q)
    let (g2, gk) := Tape.leaf (t := g1) (some' k)
    let (g3, gv) := Tape.leaf (t := g2) (some' v)
    let (g4, recorded) ← LibTorch.Tape.apply g3 "scaled_dot_product_attention" op
      (gq, gk, gv, .data (Tensor.scalar scaleValue), .data maskTensor, ()) (pure f.dtype)
    let (gy, ()) ← IO.ofExcept recorded
    let y ← IO.ofExcept (LibTorch.Tape.requireValue (t := g4) gy shape)
    let grads ← IO.ofExcept (Tape.backwardDenseAll (t := g4) gy (some' seed))
    let mask ← LibTorch.Buffer.ofFloatArrayIO
      ⟨(Array.range 36).map fun e => if e % 6 ≤ e / 6 then 1 else 0⟩ f.dtype
    let (output, probabilities) ← IO.ofExcept
      (LibTorch.Buffer.attention false q k v (some mask) heads.toUInt32 6 4 scaleValue)
    let (dq, dk, dv) ← IO.ofExcept
      (LibTorch.Buffer.attentionBackward false q k v probabilities seed heads.toUInt32 6 4
        scaleValue)
    assertSameBuffers s!"{repr f.dtype} composed and fused attention: output" y output
    for (what, id, fused) in [("query", gq, dq), ("key", gk, dk), ("value", gv, dv)] do
      let some composed := grads[id]? | throw <| IO.userError "attention routes: no gradient"
      assertSameBuffers s!"{repr f.dtype} composed and fused attention: {what} cotangent"
        composed.buffer fused
    for buffer in #[q, k, v, seed, mask, output, probabilities, dq, dk, dv] do
      discard <| LibTorch.Buffer.releaseIO buffer
  IO.println "attention: composed scaled dot-product attention has the bits of the fused buffer \
    functions in binary32, binary64, binary16 and bfloat16: ok"

/-- Masked attention from scores without a multiplier (`Op.attentionFromScores` at `.unweighted`)
on the CUDA tape against the weighted form at a multiplier of ones, in every native dtype: the same
output and score and value cotangents, bit for bit, so the multiplier one of the unweighted rule is
the multiplier of ones of the weighted one. -/
def checkUnweighted : IO Unit := do
  for f in formats do
    let (heads, rows, keys, width) := (3, 6, 5, 4)
    let maskTensor : Tensor Bool [6, 5] := Tensor.ofFlatFn fun e => decide (e.val % 5 ≤ e.val / 5)
    let upload (seed : UInt64) (count : Nat) :=
      LibTorch.Buffer.ofFloatArrayIO (sample f seed count (-2) 4) f.dtype
    let scores ← upload 11 (heads * rows * keys)
    let value ← upload 13 (heads * keys * width)
    let seed ← upload 17 (heads * rows * width)
    let ones ← LibTorch.Buffer.ofFloatArrayIO ⟨Array.replicate (heads * rows * keys) 1.0⟩ f.dtype
    let leaf (shape : Shape) (b : LibTorch.Buffer) : LibTorch.SomeBuffer := { shape, buffer := b }
    let outShape : Shape := [heads, rows, width]
    let (t1, gs) := Tape.leaf (t := Tape.empty) (leaf [heads, rows, keys] scores)
    let (t2, gv) := Tape.leaf (t := t1) (leaf [heads, keys, width] value)
    let (t3, gm) := Tape.leaf (t := t2) (leaf [heads, rows, keys] ones)
    let weighted := Op.attentionFromScores (batch := [heads]) (rows := 6) (keys := 5) (width := 4)
      .masked .weighted
    let unweighted := Op.attentionFromScores (batch := [heads]) (rows := 6) (keys := 5)
      (width := 4) .masked .unweighted
    let (tw, recordedW) ← LibTorch.Tape.apply t3 "attention_weighted" weighted
      (gs, gv, gm, .data maskTensor, ()) (pure f.dtype)
    let (tu, recordedU) ← LibTorch.Tape.apply t2 "attention_unweighted" unweighted
      (gs, gv, .data maskTensor, ()) (pure f.dtype)
    let (yw, ()) ← IO.ofExcept recordedW
    let (yu, ()) ← IO.ofExcept recordedU
    let outW ← IO.ofExcept (LibTorch.Tape.requireValue (t := tw) yw outShape)
    let outU ← IO.ofExcept (LibTorch.Tape.requireValue (t := tu) yu outShape)
    assertSameBuffers s!"{repr f.dtype} unweighted and weighted attention: output" outU outW
    let gradsW ← IO.ofExcept (Tape.backwardDenseAll (t := tw) yw (leaf outShape seed))
    let gradsU ← IO.ofExcept (Tape.backwardDenseAll (t := tu) yu (leaf outShape seed))
    for (what, id) in [("score", gs), ("value", gv)] do
      let (some u, some w) := (gradsU[id]?, gradsW[id]?)
        | throw <| IO.userError "unweighted attention: no gradient"
      assertSameBuffers s!"{repr f.dtype} unweighted and weighted attention: {what} cotangent"
        u.buffer w.buffer
    for buffer in #[scores, value, seed, ones] do
      discard <| LibTorch.Buffer.releaseIO buffer
  IO.println "attention: attention from scores without a multiplier has the bits of the multiplier \
    of ones in binary32, binary64, binary16 and bfloat16: ok"

/-- Whether every entry of `got` has the bits of `want`'s, where `want`'s is finite, and is not
finite where `want`'s is not. -/
def matchesFinite (got want : FloatArray) : Bool :=
  got.size == want.size && (List.range want.size).all fun i =>
    let (a, b) := (got.get! i, want.get! i)
    if b.isFinite then a.toBits == b.toBits else !a.isFinite

/-- Batch normalization's fallbacks for entries that are not finite, on the device in the four
dtypes, against the specification at the dtype's host scalar. Three channels of 4096 positions whose
sums overflow the format in any order (random entries in `[2^(emax-2), 2^emax)`, positive or half
of them of either sign, and the constant `2^(emax-7)`), at epsilon `2^-10` and `-2^-10`:

- `Buffer.batchNormRescaled` with nonfinite ordinary inputs gives, at every entry, the bits of
  `Normalization.normalizedRows` (normalized input and inverse standard deviation), whose row sums
  are left folds: of the constant channel divided by `p = 2^14` they stop growing in binary16 and
  bfloat16, so the sums of ATen's order, which the rescaled steps used before, give other bits;
- the `Op.batchNorm` node over the channels gives the bits of `Tensor.batchNorm` and reads nothing
  on the host (before, every forward read one range flag);
- `Buffer.batchNormHalved` gives the bits of `BatchNorm.runningNormalized` at statistics whose
  quotient overflows (`x - mean` beyond the format's range), and its ordinary bits elsewhere. -/
def checkBatchNorm : IO Unit := do
  let (rows, cols) := (3, 4096)
  for f in formats do
    let emax := 1 - f.least
    let large (seed : UInt64) := sample f seed cols (emax - 2) 2
    let row0 := (large 7).data.map Float.abs
    let row1 := (large 8).data.mapIdx fun j v => if j < cols / 2 then v else Float.abs v
    let row2 := Array.replicate cols (Float.scaleB 1 (emax - 7))
    let x ← LibTorch.Buffer.ofFloatArrayIO ⟨row0 ++ row1 ++ row2⟩ f.dtype
    let stored ← LibTorch.Buffer.toFloatArrayIO x
    for epsilon in [Float.scaleB 1 (-10), -Float.scaleB 1 (-10)] do
      let tag := s!"{repr f.dtype} batch_norm at epsilon {epsilon}"
      let spec := atScalar f.dtype @fun α _ _ encode decode =>
        letI : DecidableRel ((· > ·) : α → α → Prop) := Algebraic.decidableGT
        let xT : Tensor α [rows, cols] := Tensor.ofFlatFn fun i => encode (stored.get! i.val)
        let (normalized, inverse) := Normalization.normalizedRows xT (encode epsilon) false
        let y := Tensor.batchNorm xT ⟨0, Nat.zero_lt_two⟩ (Tensor.full _ (encode 1))
          (Tensor.full _ (encode 0)) .batch (encode epsilon)
        let floats := fun (a : Array α) => FloatArray.mk (a.map decode)
        (floats normalized.toArray, floats inverse.toArray, floats y.toArray)
      let (normalized, inverse, y) := spec
      -- A negative epsilon leaves the constant channel a negative variance, NaN.
      unless (normalized.data.filter Float.isFinite).size ≥ 2 * cols do
        throw <| IO.userError s!"{tag}: the specification is not finite"
      -- The entry itself, every ordinary input NaN.
      let nan := fun n => LibTorch.Buffer.full n (0 / 0) f.dtype
      let n : UInt32 := (rows * cols).toUInt32
      let root := LibTorch.Buffer.sqrt (LibTorch.Buffer.abs
        (LibTorch.Buffer.full rows.toUInt32 epsilon f.dtype)) .clampNegative
      let before ← LibTorch.nativeCounter .hostReads
      let (xHat, invStd) ← checked fun _ => .ok (LibTorch.Buffer.batchNormRescaled x
        (nan rows.toUInt32) (nan n) (nan rows.toUInt32) root 1 rows.toUInt32 cols.toUInt32
        (epsilon < 0))
      unless (← LibTorch.nativeCounter .hostReads) == before do
        throw <| IO.userError s!"{tag}: the rescaled rows read the device on the host"
      unless matchesFinite (← LibTorch.Buffer.toFloatArrayIO xHat) normalized &&
          matchesFinite (← LibTorch.Buffer.toFloatArrayIO invStd) inverse do
        throw <| IO.userError s!"{tag}: the rescaled rows differ from Normalization.normalizedRows"
      -- The node.
      let ones ← LibTorch.Buffer.ofFloatArrayIO ⟨Array.replicate rows 1⟩ f.dtype
      let zeros ← LibTorch.Buffer.ofFloatArrayIO ⟨Array.replicate rows 0⟩ f.dtype
      let (t, xId) := Tape.leaf .empty { shape := [rows, cols], buffer := x }
      let (t, gammaId) := Tape.leaf t { shape := [rows], buffer := ones }
      let (t, betaId) := Tape.leaf t { shape := [rows], buffer := zeros }
      let mid ← LibTorch.nativeCounter .hostReads
      let (t, result) ← LibTorch.Tape.apply t "batch_norm" (Op.batchNorm (s := [rows, cols])
        ⟨0, Nat.zero_lt_two⟩) (xId, gammaId, betaId, .data (Tensor.scalar epsilon), ())
        (pure f.dtype)
      let (yId, ()) ← IO.ofExcept result
      let some value := t.getValue? yId | throw <| IO.userError s!"{tag}: no node"
      unless (← LibTorch.nativeCounter .hostReads) == mid do
        throw <| IO.userError s!"{tag}: the node read the device on the host"
      unless matchesFinite (← LibTorch.Buffer.toFloatArrayIO value.buffer) y do
        throw <| IO.userError s!"{tag}: the node differs from Tensor.batchNorm"
    -- Running statistics: channel `k` of `[2, 4]` at mean `-x` (rows 0, 1 overflow `x - mean`).
    let top := Float.scaleB 1 emax
    let xs : Array Float := #[top, 1.5 * top, 2, -3, -top, 1, 0, 4]
    let means : Array Float := #[-top, -top, 1, 0]
    let vars : Array Float := #[4, 4, 0.25, 9]
    let xb ← LibTorch.Buffer.ofFloatArrayIO ⟨xs⟩ f.dtype
    let meanB ← LibTorch.Buffer.ofFloatArrayIO ⟨Array.ofFn fun i : Fin 8 => means[i.val % 4]!⟩
      f.dtype
    let stdB ← LibTorch.Buffer.ofFloatArrayIO
      ⟨Array.ofFn fun i : Fin 8 => Float.sqrt vars[i.val % 4]!⟩ f.dtype
    let storedX ← LibTorch.Buffer.toFloatArrayIO xb
    let expected := atScalar f.dtype @fun α _ _ encode decode =>
      let t : Tensor α [2, 4] := Tensor.ofFlatFn fun i => encode (storedX.get! i.val)
      let v := fun (a : Array Float) => (Tensor.ofFlatFn fun i => encode a[i.val]! : Tensor α [4])
      FloatArray.mk ((BatchNorm.runningNormalized t ⟨1, by decide⟩ (v means) (v vars)
        (encode 0)).toArray.map decode)
    let ordinary := LibTorch.Buffer.div (LibTorch.Buffer.sub xb meanB) stdB
    let before ← LibTorch.nativeCounter .hostReads
    let halved := LibTorch.Buffer.batchNormHalved ordinary xb meanB stdB
    let got ← LibTorch.Buffer.toFloatArrayIO halved
    unless (← LibTorch.nativeCounter .hostReads) - before == 1 do
      throw <| IO.userError s!"{repr f.dtype} batch_norm halved: a host read besides the result's"
    unless matchesFinite got expected && got.data.all Float.isFinite do
      throw <| IO.userError s!"{repr f.dtype} batch_norm halved: {got.toList} against \
        {expected.toList}"
  IO.println "attention: batch normalization's rescaled rows and halved quotient run on the device \
    with the specification's bits in binary32, binary64, binary16 and bfloat16 and read nothing \
    on the host: ok"

end Recovery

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
  Recovery.checkProducts
  Recovery.checkValuesPullback
  Recovery.checkNoHostReads
  Recovery.checkScoresNotKept
  Recovery.checkGraphAttention
  Recovery.checkTangents
  Recovery.checkConstantMultiplier
  Recovery.checkValuesSteps
  Recovery.checkOrderedSums
  Recovery.checkMaskedSoftmax
  Recovery.checkRangeFlags
  Recovery.checkRoutes
  Recovery.checkUnweighted
  Recovery.checkBatchNorm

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
  let t0 : Tape (Tape.Value Float) := Tape.empty
  let (t1, wqId) := Tape.leaf (t := t0) (.ofTensor wq) (name := some "wq")
  let (t2, wkId) := Tape.leaf (t := t1) (.ofTensor wk) (name := some "wk")
  let (t3, wvId) := Tape.leaf (t := t2) (.ofTensor wv) (name := some "wv")
  let (t4, woId) := Tape.leaf (t := t3) (.ofTensor wo) (name := some "wo")
  let (t5, xId) := Tape.leaf (t := t4) (.ofTensor x) (name := some "x")
  let (t6, yId, ()) ← IO.ofExcept
    (Tape.apply (α := Float) t5 "multi_head_attention"
      (Op.multiheadAttention (batch := []) (n := n) (numHeads := numHeads)
        (dModel := dModel) (headDim := headDim) n_ne_zero .masked)
      (wqId, wkId, wvId, woId, xId, .data mask, ()))
  let yCpu ← Harness.CUDA.cpuValue (s := outShape) t6 yId
  let seedCpu : Tape.Value Float :=
    Tape.Value.ofTensor (Tensor.full outShape (1.0 : Float))
  let gradsCpu ← IO.ofExcept (Tape.backwardDenseAll (V := Tape.Value Float) (t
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
        (dModel := dModel) (headDim := headDim) n_ne_zero .masked)
      (wqIdc, wkIdc, wvIdc, woIdc, xIdc, .data mask, ()) (pure .float32)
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
      (dModel := dModel) (headDim := headDim) n_ne_zero .masked)
    (bwq, bwk, bwv, bwo, bx, .data mask, ()) (pure .float32)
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
      Tape.leaf (t := (Tape.empty : Tape (Tape.Value Float))) (.ofTensor batchIdentity)
    let (tc2, ck) := Tape.leaf (t := tc1) (.ofTensor batchIdentity)
    let (tc3, cv) := Tape.leaf (t := tc2) (.ofTensor batchIdentity)
    let (tc4, co) := Tape.leaf (t := tc3) (.ofTensor batchIdentity)
    let (tc5, cx) := Tape.leaf (t := tc4) (.ofTensor input)
    let (tc6, cy, ()) ← IO.ofExcept <|
      Tape.apply tc5 "multi_head_attention"
        (Op.multiheadAttention (batch := []) (dModel := dModel) (numHeads := numHeads)
          (headDim := headDim) n_ne_zero .masked) (cq, ck, cv, co, cx, .data mask, ())
    let output ← Harness.CUDA.cpuValue (s := outShape) tc6 cy
    let gradients ← IO.ofExcept <|
      Tape.backwardDenseAll tc6 cy (Tape.Value.ofTensor (Tensor.full outShape (1.0 : Float)))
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
        (dModel := dModel) (headDim := headDim) n_ne_zero .masked)
      (cq, ck, cv, co, cx, .data mask, ())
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
