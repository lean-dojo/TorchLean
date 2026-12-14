/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.CUDA.Graph
public import TorchLean.NN.Norm
public import TorchLeanTest.CUDA.Replay
public import TorchLeanTest.Floats.HalfPrecision

/-!
# Normalization rows on CUDA

Batch normalization with batch statistics (`Op.batchNorm`, which group and instance normalization
lower to) runs on CUDA as one generated kernel a pass over the `(outer, channels, inner)` view of
its input (`Buffer.batchNormRows`) and one for its pullback (`Buffer.batchNormRowsBackward`), along
any axis without moving it; each pass of the layer normalization (`Buffer.layerNorm`) is one kernel
too. Their row sums have an order of their own, so these checks compare with the CPU rule within a
tolerance of the dtype:

* batch normalization along each axis of a `[4, 6, 5]` input whose channels have 20, 24 and 30
  entries (not powers of two), its value and its input, scale and bias pullbacks, in binary64
  against the CPU rule within `1e-12`, and in binary32, binary16 and bfloat16 against the binary64
  result within the dtype's rounding;
* layer normalization of a `[6, 20]` input in the same four dtypes;
* group normalization with 2 groups and instance normalization (6 groups) of a `[3, 6, 4, 5]`
  input on a binary32 CUDA session against the CPU session, value and input pullback;
* the work of one call: a batch normalization along axis 1 of `[8, 4, 6, 6]` launches two
  generated kernels forward (the rows, then the device decision of the rows that take the rescaled
  steps, `Buffer.batchNormRescaled`, which copies the others and reads nothing on the host) and one
  backward, and a layer normalization one forward, so a forward made of separate ATen operations
  and axis moves, which launches no generated kernel, fails the check;
* batch norm's running variance of a binary16 channel whose squares overflow while its variance
  does not, and its running mean of one whose sum overflows while its mean does not, on a CUDA
  session (`HalfPrecision.checkRunningVariance`);
* batch norm's running statistics of channels whose sum or squares overflow, with an infinite or
  NaN entry, of zeros and of ordinary values, in binary32 and binary16, on CUDA bit for bit as on
  the CPU, with the rescaled retry as one kernel (`checkRunningRetry`);
* the binary32 pullback of a channel of `2^20` entries whose exact input gradient is zero: the
  pullback's row sums are rounded to binary32 once, so it is zero on the device (`checkLongRow`);
  and the pass of a channel of `2^20` equal entries, whose row sum is rounded once too, so every
  normalized entry is zero (`checkLongRowForward`).
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Normalization
open TorchLean
open TorchLeanTest.CUDA.Graph (buffer)
open Harness (isClose)
open Harness.CUDA (countOf)
open FloatLib.Floats.Native (Half)

/-- An input entry: a spread of values with a common offset, distinct at every coordinate. -/
def entry (seed : Nat) (i : Nat) : Float :=
  Float.ofNat ((i * 37 + seed * 11) % 29) / 7 - 1.5 + 3

/-- A buffer of `xs` in `dtype`. -/
def bufferIn (s : Shape) (xs : Array Float) (dtype : LibTorch.DType) : IO LibTorch.SomeBuffer := do
  pure { shape := s, buffer := ← LibTorch.Buffer.ofFloatArrayIO (FloatArray.mk xs) dtype }

/-- The value and the input, scale and bias pullbacks of the normalization `op` (batch or layer
normalization: input, scale and bias of `p` entries, epsilon `1/64`) of the entries `entry 0` on
the CUDA tape in `dtype`, for the cotangent `entry 1`. -/
def onTape {s p : Shape} (op : Op [.value s, .value p, .value p, .frozen []] [.value s])
    (dtype : LibTorch.DType) : IO (Array (Array Float)) := do
  let leaf := Tape.leaf (V := LibTorch.SomeBuffer)
  let (t, xId) := leaf .empty (← bufferIn s (Array.ofFn fun i : Fin s.size => entry 0 i) dtype)
  let (t, gammaId) := leaf t
    (← bufferIn p (Array.ofFn fun i : Fin p.size => Float.ofNat (i.val % 3) / 2 + 0.5) dtype)
  let (t, betaId) := leaf t
    (← bufferIn p (Array.ofFn fun i : Fin p.size => Float.ofNat i.val / 4 - 1) dtype)
  let (t, result) ← LibTorch.Tape.apply t "normalization" op
    (xId, gammaId, betaId, .data (Tensor.scalar (1 / 64 : Float)), ()) (pure dtype)
  let (y, ()) ← IO.ofExcept result
  let some value := t.getValue? y | throw <| IO.userError "tape: no normalization node"
  let seed ← bufferIn s (Array.ofFn fun i : Fin s.size => entry 1 i - 3) dtype
  let grads ← IO.ofExcept (Tape.backwardDenseAll t y seed)
  let mut out := #[(← LibTorch.Buffer.toFloatArrayIO value.buffer).data]
  for id in [xId, gammaId, betaId] do
    let some g := grads[id]? | throw <| IO.userError "tape: no normalization gradient"
    out := out.push (← LibTorch.Buffer.toFloatArrayIO g.buffer).data
  pure out

/-- The same results by the CPU rule in binary64. -/
def onCPU {s p : Shape} (op : Op [.value s, .value p, .value p, .frozen []] [.value s]) :
    Result (Array (Array Float)) := do
  let t : Tape (Tape.Value Float) := .empty
  let (t, xId) := Tape.leaf (t := t)
    (.ofTensor (Tensor.ofFlatFn (s := s) fun i => entry 0 i.val))
  let (t, gammaId) := Tape.leaf (t := t)
    (.ofTensor (Tensor.ofFlatFn (s := p) fun i => Float.ofNat (i.val % 3) / 2 + 0.5))
  let (t, betaId) := Tape.leaf (t := t)
    (.ofTensor (Tensor.ofFlatFn (s := p) fun i => Float.ofNat i.val / 4 - 1))
  let (t, yId, ()) ← Tape.apply t "normalization" op
    (xId, gammaId, betaId, .data (Tensor.scalar (1 / 64 : Float)), ())
  let seed : Tape.Value Float := .ofTensor (Tensor.ofFlatFn (s := s) fun i => entry 1 i.val - 3)
  let grads ← Tape.backwardDenseAll t yId seed
  let some y := t.getValue? yId | throw "no CPU value"
  let mut out := #[Tensor.toArray y.toSomeTensor.tensor]
  for id in [xId, gammaId, betaId] do
    let some g := grads[id]? | throw "no CPU gradient"
    out := out.push (Tensor.toArray g.toSomeTensor.tensor)
  pure out

/-- Throw unless `got` and `want` agree entry by entry within `tol` relative to the largest
magnitude of each array, which bounds the rounding of a sum of its terms. -/
def near (label : String) (got want : Array (Array Float)) (tol : Float) : IO Unit := do
  let parts := ["value", "input pullback", "scale pullback", "bias pullback"]
  unless got.size == want.size do throw <| IO.userError s!"{label}: {got.size} results"
  for ((g, w), part) in (got.zip want).zip parts.toArray do
    let scale := w.foldl (fun m v => max m (Float.abs v)) 1
    unless g.size == w.size && (g.zip w).all fun (a, b) => isClose a b (tol * scale) do
      throw <| IO.userError s!"{label}: {part} {g} against {w}"

/-- `op` in binary64 against the CPU rule, and in the narrower dtypes against binary64. -/
def compare {s p : Shape} (label : String)
    (op : Op [.value s, .value p, .value p, .frozen []] [.value s]) : IO Unit := do
  let cpu ← IO.ofExcept ((onCPU op).mapError fun e => s!"{label}: CPU rule: {e}")
  let wide ← onTape op .float64
  near s!"{label} in binary64" wide cpu 1e-12
  for (dtype, tol) in [(LibTorch.DType.float32, 1e-5), (.float16, 4e-3), (.bfloat16, 3e-2)] do
    near s!"{label} in {repr dtype}" (← onTape op dtype) wide tol

/-- Batch normalization along each axis of `[4, 6, 5]` and layer normalization of `[6, 20]`. -/
def checkRows : IO Unit := do
  compare "batch_norm along axis 0" (Op.batchNorm (s := [4, 6, 5]) ⟨0, by decide⟩)
  compare "batch_norm along axis 1" (Op.batchNorm (s := [4, 6, 5]) ⟨1, by decide⟩)
  compare "batch_norm along axis 2" (Op.batchNorm (s := [4, 6, 5]) ⟨2, by decide⟩)
  compare "layer_norm" (Op.layerNorm (seqLen := 6) (embedDim := 20) (lead := [6])
    (normalized := [20]) (x := [6, 20]) (Shape.size_vector _).symm (Shape.size_vector _).symm rfl)

/-- The value and input pullback of `nn.functional.groupNorm` with `groups` groups of a
`[3, 6, 4, 5]` input on a binary32 session of `device`. -/
def groupNormOn (device : Backend.Device) (groups : Nat) (h : 6 % groups = 0) :
    IO (Array Float × Array Float) := do
  let session ← Session.create (α := Float32) { backend := .maintained device }
  let x ← session.input (Tensor.ofFlatFn (s := [3, 6, 4, 5]) fun i => (entry 2 i.val).toFloat32)
    (requiresGrad := true)
  let weight ← session.input
    (Tensor.ofFlatFn (s := [6]) fun i => (Float.ofNat i.val / 3 + 0.5).toFloat32)
  let bias ← session.input
    (Tensor.ofFlatFn (s := [6]) fun i => (Float.ofNat i.val / 5 - 0.5).toFloat32)
  let y ← (nn.functional.groupNorm (m := SessionM Float32) (α := Float32) (groups := groups) h x
    weight bias).run session
  let dy : Tensor Float32 [3, 6, 4, 5] := Tensor.ofFlatFn fun i => (entry 3 i.val - 3).toFloat32
  let grads ← session.backwardDenseAll y dy
  let read := fun (v : Tensor Float32 [3, 6, 4, 5]) => (Tensor.toArray v).map Float32.toFloat
  pure (read (← session.getValue y), read (← Session.grad grads x))

/-- Group normalization with 2 groups and instance normalization on CUDA as on the CPU. -/
def checkGroups : IO Unit := do
  let compareAt := fun (groups : Nat) (h : 6 % groups = 0) => do
    let cpu ← groupNormOn .cpu groups h
    let cuda ← groupNormOn .cuda groups h
    near s!"group_norm with {groups} groups" #[cuda.1, cuda.2] #[cpu.1, cpu.2] 1e-5
  compareAt 2 (by decide)
  compareAt 6 (by decide)

/-- One batch normalization along axis 1 of `[8, 4, 6, 6]` launches two kernels forward (the rows
and the rescaled rows) and one backward, and one layer normalization one forward. -/
def checkLaunches : IO Unit := do
  let leaf := Tape.leaf (V := LibTorch.SomeBuffer)
  let s : Shape := [8, 4, 6, 6]
  let (t, xId) := leaf .empty (← buffer s (Array.ofFn fun i : Fin s.size => entry 4 i))
  let (t, gammaId) := leaf t (← buffer [4] #[1, 2, 3, 4])
  let (t, betaId) := leaf t (← buffer [4] #[0, 1, 2, 3])
  let ((t, result), forward, calls) ← countOf fun _ => LibTorch.Tape.apply t "batch_norm"
    (Op.batchNorm (s := [8, 4, 6, 6]) ⟨1, by decide⟩)
    (xId, gammaId, betaId, .data (Tensor.scalar (1 / 64 : Float)), ()) (pure .float32)
  let (y, ()) ← IO.ofExcept result
  let some value := t.getValue? y | throw <| IO.userError "tape: no batch_norm node"
  let (grads, backward, backCalls) ← countOf fun _ =>
    IO.ofExcept (Tape.backwardDenseAll t y value)
  unless grads[xId]?.isSome && forward == 2 && backward == 1 do
    throw <| IO.userError
      s!"batch_norm along axis 1: {forward} launches forward and {backward} backward, not 2 and 1"
  let (t, xId) := leaf .empty (← buffer [6, 20] (Array.ofFn fun i : Fin 120 => entry 5 i))
  let (t, gammaId) := leaf t (← buffer [20] (Array.replicate 20 1))
  let (t, betaId) := leaf t (← buffer [20] (Array.replicate 20 0))
  let ((_, result), layer, _) ← countOf fun _ => LibTorch.Tape.apply t "layer_norm"
    (Op.layerNorm (seqLen := 6) (embedDim := 20) (lead := [6]) (normalized := [20]) (x := [6, 20])
      (Shape.size_vector _).symm (Shape.size_vector _).symm rfl)
    (xId, gammaId, betaId, .data (Tensor.scalar (1 / 64 : Float)), ()) (pure .float32)
  let _ ← IO.ofExcept result
  unless layer == 1 do
    throw <| IO.userError s!"layer_norm: {layer} launches forward, not 1"
  IO.println s!"  batch_norm along axis 1: {calls} native calls forward, {backCalls} backward"

/-- The binary32 pullback of one channel of `2^20` entries with the cotangent `0.1` everywhere,
scale and inverse deviation `1`, and a normalized input of `+1` and `-1` in turn: the means `m1` of
the cotangent and `m2` of its product with the input are `0.1` and `0` exactly, so the exact input
gradient is zero at every entry, the scale gradient zero and the bias gradient `2^20 · 0.1` rounded
once. The row sums are rounded to binary32 once, so the device gives exactly these; summed in
binary32 by each thread before the block's tree, `m1` misses `0.1` and every input gradient is the
difference. -/
def checkLongRow : IO Unit := do
  let n : Nat := 2 ^ 20
  let tenth : Float := (Float.ofScientific 1 true 1).toFloat32.toFloat
  let dy ← LibTorch.Buffer.ofFloatArrayIO (FloatArray.mk (Array.replicate n tenth)) .float32
  let xhat ← LibTorch.Buffer.ofFloatArrayIO
    (FloatArray.mk (Array.ofFn fun i : Fin n => if i.val % 2 == 0 then 1 else -1)) .float32
  let one ← LibTorch.Buffer.ofFloatArrayIO (FloatArray.mk #[1]) .float32
  let (dx, dgamma, dbeta) := LibTorch.Buffer.batchNormRowsBackward dy xhat one one 1 1 n.toUInt32
  let dx ← LibTorch.Buffer.toFloatArrayIO dx
  let dgamma ← LibTorch.Buffer.toFloatArrayIO dgamma
  let dbeta ← LibTorch.Buffer.toFloatArrayIO dbeta
  let total := (tenth * n.toFloat).toFloat32.toFloat
  let largest := dx.data.foldl (fun m v => max m v.abs) 0
  unless largest == 0 && dgamma.data == #[0] && dbeta.data == #[total] do
    throw <| IO.userError s!"batch_norm pullback of a binary32 row of {n} entries: largest input \
      gradient {largest}, scale gradient {dgamma.data}, bias gradient {dbeta.data}, not 0, 0 and \
      {total}"

/-- The binary32 pass of one channel of `2^20` entries all `0.1` (rounded to binary32), with the
root `sqrt 1e-5` and `epsilon = 1e-5`: the row's sum is `2^20 · 0.1` exactly once it is rounded to
binary32, so its mean is the entry, every centered entry is zero and so is every normalized entry.
Summed in binary32 by each thread before the block's tree, the mean misses the entry by about
`4e-6`, and every normalized entry is about `1e-3`. -/
def checkLongRowForward : IO Unit := do
  let n : Nat := 2 ^ 20
  let tenth : Float := (Float.ofScientific 1 true 1).toFloat32.toFloat
  let x ← LibTorch.Buffer.ofFloatArrayIO (FloatArray.mk (Array.replicate n tenth)) .float32
  let root ← LibTorch.Buffer.ofFloatArrayIO (FloatArray.mk #[Float.sqrt 1e-5]) .float32
  let (flag, xhat, _, _) := LibTorch.Buffer.batchNormRows x root 1 1 n.toUInt32 1e-5
  let flag ← LibTorch.Buffer.toFloatArrayIO flag
  let xhat ← LibTorch.Buffer.toFloatArrayIO xhat
  let largest := xhat.data.foldl (fun m v => max m v.abs) 0
  unless flag.data == #[0] && xhat.size == n && largest == 0 do
    throw <| IO.userError s!"batch_norm of a binary32 row of {n} equal entries: flag \
      {flag.data}, largest normalized entry {largest}, not 0"

/-- The running mean and variance after the buffer update of `nn.Layer.batchNorm n c []` at
momentum `1` on `x`, through the session's hook as a training step runs it
(`BatchNorm.runningStatistics`), on a session of `device`, with deterministic reductions on CUDA,
read back as `Float`, and the native calls of the update. -/
def runningOf {α : Type} [Storage α] [Context α] [TensorTransfer α] (device : Backend.Device)
    (ofFloat : Float → α) (toFloat : α → Float) {n c : Nat} (x : Tensor α [n, c]) :
    IO (Array Float × Array Float × Nat) := do
  let layer := nn.Layer.batchNorm n c [] (momentum := 1)
  let session ← Session.create (α := α) { backend := .maintained device }
  let cast {s : Shape} (t : Tensor Float s) : Tensor α s := Tensor.map ofFloat t
  match layer.initState with
  | .cons weight (.cons bias (.cons mean (.cons variance (.cons momentum .nil)))) =>
    let weight ← Param.create (cast weight)
    let bias ← Param.create (cast bias)
    let mean ← Param.create (cast mean) (requiresGrad := false)
    let variance ← Param.create (cast variance) (requiresGrad := false)
    let momentum ← Param.create (cast momentum) (requiresGrad := false)
    let refs : Pack (TensorRef α) layer.stateShapes :=
      .cons (← session.use weight) (.cons (← session.use bias) (.cons (← session.use mean)
        (.cons (← session.use variance) (.cons (← session.use momentum) .nil))))
    let input ← session.input x
    let previous ← LibTorch.getDeterministic
    if device == .cuda then LibTorch.setDeterministic true
    let ((), _, calls) ← countOf fun _ =>
      ReaderT.run (layer.bufferEffect.observe (m := SessionM α) (α := α) layer.roles .train
        refs input) session
    if device == .cuda then LibTorch.setDeterministic previous
    Param.syncToHost mean
    Param.syncToHost variance
    pure (((← Param.getHostValue mean).toArray.map toFloat),
      ((← Param.getHostValue variance).toArray.map toFloat), calls)
  | _ => throw <| IO.userError "batch norm: unexpected state layout"

/-- Whether `a` and `b` hold the same values bit for bit, a NaN matching a NaN. -/
def sameBits (a b : Array Float) : Bool :=
  a.size == b.size && (a.zip b).all fun (u, v) => u.toBits == v.toBits || (u.isNaN && v.isNaN)

/-- Entry `i` of the `[8, 6]` input of `checkRunningRetry`, row-major: channel `0` ordinary values,
channel `1` the entries `big · (1 - r / 64)` of sample `r`, channel `2` the entries `±wide` in turn,
channel `3` ordinary values with `+∞` at sample `3`, channel `4` ordinary values with a NaN at
sample `5`, channel `5` zeros. -/
def retryEntry (big wide : Float) (i : Nat) : Float :=
  let r := i / 6
  match i % 6 with
  | 0 => entry 6 i
  | 1 => big * (1 - Float.ofNat r / 64)
  | 2 => if r % 2 == 0 then wide else -wide
  | 3 => if r == 3 then 1 / 0 else entry 7 i
  | 4 => if r == 5 then 0 / 0 else entry 8 i
  | _ => 0

/-- `checkRunningRetry` in one format (`ofFloat`, `toFloat`), named `name`: the running statistics
of the input `retryEntry big wide` on CUDA bit for bit as on the CPU, the rescaled values of
channels `1` (mean) and `2` (variance) finite, and the native calls of the update on CUDA the same
for that input and for one of ordinary values, and at most `maxCalls`. -/
def compareRetry (name : String) {α : Type} [Storage α] [Context α] [TensorTransfer α]
    (ofFloat : Float → α) (toFloat : α → Float) (big wide : Float) (maxCalls : Nat) :
    IO Unit := do
  let x : Tensor α [8, 6] := Tensor.ofFlatFn fun i => ofFloat (retryEntry big wide i.val)
  let (cpuMean, cpuVariance, _) ← runningOf .cpu ofFloat toFloat x
  let (cudaMean, cudaVariance, calls) ← runningOf .cuda ofFloat toFloat x
  unless sameBits cudaMean cpuMean && sameBits cudaVariance cpuVariance do
    throw <| IO.userError s!"{name} running statistics on cuda: mean {cudaMean}, variance \
      {cudaVariance}; on the cpu: mean {cpuMean}, variance {cpuVariance}"
  unless cpuMean[1]!.isFinite && cpuVariance[2]!.isFinite do
    throw <| IO.userError s!"{name} running statistics: the rescaled retry gave mean \
      {cpuMean[1]!} and variance {cpuVariance[2]!}"
  let finite : Tensor α [8, 6] := Tensor.ofFlatFn fun i => ofFloat (entry 9 i.val)
  let (_, _, finiteCalls) ← runningOf .cuda ofFloat toFloat finite
  unless calls ≤ maxCalls && finiteCalls == calls do
    throw <| IO.userError s!"{name} running statistics on cuda: {calls} native calls with \
      flagged rows and {finiteCalls} without, not the same and at most {maxCalls}"

/-- Batch norm's running statistics of eight samples of six channels (`retryEntry`), in binary32
and binary16, on CUDA bit for bit as on the CPU, where the update runs the rescaled retry with
operators: an ordinary channel; one whose sum overflows while its mean does not; one whose squares
overflow while its variance does not; one with an infinite entry and one with a NaN, which keep
their plain values; and one of zeros. On CUDA the retry of all rows is one kernel, so the update
makes at most `maxCalls` native calls, as many with flagged rows as without (`compareRetry`). -/
def checkRunningRetry (maxCalls : Nat) : IO Unit := do
  compareRetry "binary32" Float.toFloat32 Float32.toFloat 3.0e38 1.0e19 maxCalls
  compareRetry "binary16" Half.ofFloat Half.toFloat 60000 200 maxCalls
  IO.println s!"  batch norm running statistics: the rescaled retry on cuda as on the cpu, at \
    most {maxCalls} native calls an update"

/-- Every check of this file. -/
def run : IO Unit := do
  checkRows
  checkGroups
  checkLaunches
  checkLongRow
  checkLongRowForward
  TorchLeanTest.Floats.HalfPrecision.checkRunningVariance .cuda
  checkRunningRetry 24
  IO.println "normalization rows on CUDA: binary64 at the CPU rule, other dtypes within \
    rounding, one kernel a pass, binary16 running variance past the squares' range: ok"

end TorchLeanTest.CUDA.Normalization
