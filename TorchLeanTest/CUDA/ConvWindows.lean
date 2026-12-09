/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.CUDA.Matmul
public import TorchLeanTest.CUDA.Graph
public import TorchLeanTest.CUDA.Batch

/-!
# Convolutions as matrix products of their windows

With `Session.Config.reproducibleConv` a convolution on CUDA is the reproducible matrix product
of its windows and its kernel (`TorchLean.LibTorch.ConvWindows`). For convolutions of one to three
spatial axes with strides, padding that differs before and after, dilation, groups and batches,
in binary32 and binary64, these checks compare every word:

* the windows (`Buffer.convWindows`) with the input entries and padding zeros computed on the
  host;
* the value with `FloatLib.Numerics.BlockedDot.kernelEntry` on a window and a kernel row,
  plus the bias, computed on the host with Lean's fused multiply-add, and a group's product
  (`ConvWindows.kernelProduct`, the reproducible product on its own) on the group's windows
  uploaded from the host;
* the kernel's cotangent with `kernelEntry` over the batch and the positions, and the input's
  cotangent with `kernelEntry` over the output features, added to zero in the order of the
  kernel offsets;
* the windows' cotangent computed in two calls over ranges of the output features, the second
  on the features from 32 on, with `kernelEntry` continued from the first call's result
  (`kernelEntry_continue`, on the host), which is the whole sum's word.

The bias gradient is ATen's sum, so it is compared with the host's sum within rounding, and all
four results with cuDNN's convolution within rounding. The tape checks of
`TorchLeanTest.CUDA.Graph`, whose values are exact in any order, run again with the setting, and
a model with a convolution trains to the same bits twice and within rounding of cuDNN's.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.ConvWindows
open TorchLean

open TorchLean.LibTorch TorchLeanTest.CUDA.Matmul
open FloatLib.Numerics.BlockedDot (kernelEntry)

/-- A grouped convolution of a batch. -/
structure Case where
  batch : ℕ := 1
  groups : ℕ := 1
  /-- Input features of one group. -/
  inputs : ℕ
  /-- Output features of one group. -/
  features : ℕ
  spatial : Array ℕ
  kernel : Array ℕ
  stride : Array ℕ
  before : Array ℕ
  after : Array ℕ
  dilation : Array ℕ
  values : Matmul.OperandKind := .normal
  seed : ℕ := 1
  deriving Repr

namespace Case

/-- The product of the entries. -/
def volume (dims : Array ℕ) : ℕ := dims.foldl (· * ·) 1

/-- The output extent of each spatial axis. -/
def outSpatial (c : Case) : Array ℕ :=
  (Array.range c.spatial.size).map fun a =>
    let padded := c.spatial[a]! + c.before[a]! + c.after[a]!
    let span := (c.kernel[a]! - 1) * c.dilation[a]! + 1
    if padded < span then 0 else (padded - span) / c.stride[a]! + 1

def channels (c : Case) : ℕ := c.groups * c.inputs
def outputs (c : Case) : ℕ := c.groups * c.features
def positions (c : Case) : ℕ := volume c.outSpatial
def cells (c : Case) : ℕ := c.inputs * volume c.kernel
def inputDims (c : Case) : Array ℕ := #[c.batch, c.channels] ++ c.spatial
def kernelDims (c : Case) : Array ℕ := #[c.outputs, c.inputs] ++ c.kernel
def outputDims (c : Case) : Array ℕ := #[c.batch, c.outputs] ++ c.outSpatial
def layout (c : Case) : ConvWindows := ConvWindows.ofShapes c.kernelDims c.outputDims c.groups

/-- The coordinates of the row-major index `i` in `dims`. -/
def unravel (dims : Array ℕ) (i : ℕ) : Array ℕ :=
  (dims.foldr (fun d (acc : List ℕ × ℕ) => ((acc.2 % d) :: acc.1, acc.2 / d)) ([], i)).1.toArray

/-- The input position, row-major, under kernel offset `offset` at output position `position`,
or `none` in the padding. -/
def source (c : Case) (position offset : ℕ) : Option ℕ :=
  let p := unravel c.outSpatial position
  let k := unravel c.kernel offset
  (Array.range c.spatial.size).foldl (fun (acc : Option ℕ) a =>
    acc.bind fun index =>
      let at' := p[a]! * c.stride[a]! + k[a]! * c.dilation[a]!
      if at' < c.before[a]! ∨ c.spatial[a]! ≤ at' - c.before[a]! then none
      else some (index * c.spatial[a]! + (at' - c.before[a]!))) (some 0)

/-- Where the window entry of group `g`, batch element `n`, position `l` and cell `t` is. -/
def windowAt (c : Case) (g n l t : ℕ) : ℕ := ((g * c.batch + n) * c.positions + l) * c.cells + t

/-- Where the output entry of batch element `n`, feature `o` and position `l` is. -/
def outputAt (c : Case) (n o l : ℕ) : ℕ := (n * c.outputs + o) * c.positions + l

/-- `f` on the dimensions and the geometry, as `Buffer.conv` takes them. -/
def geometry {β : Type} (c : Case) (f : Array ℕ → Array ℕ → Array ℕ → Array ℕ → Array ℕ →
    Array ℕ → UInt32 → β) : β :=
  f c.inputDims c.kernelDims c.stride c.before c.after c.dilation c.groups.toUInt32

end Case

/-- The words of a buffer. -/
def wordsOf (width : ℕ) (buffer : Buffer) : IO (Array UInt64) := do
  let bytes ← buffer.toBytesIO
  pure <| (Array.range (bytes.size / width)).map fun i =>
    (TorchLean.Bytes.wordFromLE bytes (i * width) width).toUInt64

/-- Fail unless `got` holds the words of `want`. -/
def same {α : Type} [NativeScalar α] (c : Case) (what : String)
    (got : Array UInt64) (want : Array α) :
    IO Unit := do
  unless got.size == want.size do
    throw <| IO.userError s!"conv {repr c}: {what} has {got.size} entries, expected {want.size}"
  for h : q in [0:want.size] do
    unless got[q]! == NativeScalar.toBits (want[q]'h.upper) do
      throw <| IO.userError
          s!"conv {repr c}, {NativeScalar.bytes α * 8}-bit: {what} entry {q} has bits \
        {got[q]!}, the host gives {NativeScalar.toBits (want[q]'h.upper)}"

/-- Fail unless `got` and `want` agree within `tolerance` times the largest magnitude of `want`,
at least one. -/
def near (c : Case) (what : String) (got want : FloatArray) (tolerance : Float) : IO Unit := do
  unless got.size == want.size do
    throw <| IO.userError s!"conv {repr c}: {what} has {got.size} entries, expected {want.size}"
  let scale := want.foldl (fun m v => max m (Float.abs v)) 1.0
  for q in [0:want.size] do
    unless Float.abs (got[q]! - want[q]!) ≤ tolerance * scale do
      throw <| IO.userError s!"conv {repr c}: {what} entry {q} is {got[q]!}, expected {want[q]!}"

/-- Check one case in one precision. Returns the number of words compared. -/
def check (α : Type) [NativeScalar α] [Inhabited α] (c : Case) : IO ℕ := do
  let width := NativeScalar.bytes α
  let dtype := NativeScalar.dtype α
  let zero : α := NativeScalar.ofBits 0
  let (n, g, o, l, k) := (c.batch, c.groups, c.features, c.positions, c.cells)
  let space := Case.volume c.spatial
  let offsets := Case.volume c.kernel
  let layout := c.layout
  let wordsX := (Array.range (n * c.channels * space)).map (word width c.values false c.seed)
  let wordsW := (Array.range (c.outputs * k)).map (word width c.values true (c.seed + 1))
  let wordsB := (Array.range c.outputs).map (word width .normal true (c.seed + 2))
  let wordsG := (Array.range (n * c.outputs * l)).map (word width c.values false (c.seed + 3))
  let x : Array α := wordsX.map NativeScalar.ofBits
  let w : Array α := wordsW.map NativeScalar.ofBits
  let b : Array α := wordsB.map NativeScalar.ofBits
  let grad : Array α := wordsG.map NativeScalar.ofBits
  let xBuf ← upload width dtype wordsX
  let wBuf ← upload width dtype wordsW
  let bBuf ← upload width dtype wordsB
  let gBuf ← upload width dtype wordsG
  let windows : Array α := (Array.range (g * n * l * k)).map fun q =>
    let (t, row) := (q % k, q / k)
    let (position, element, group) := (row % l, row / l % n, row / l / n)
    match c.source position (t % offsets) with
    | some j => x[(element * c.channels + group * c.inputs + t / offsets) * space + j]!
    | none => zero
  let windowsBuf ← c.geometry (Buffer.convWindows xBuf)
  same c "windows" (← wordsOf width windowsBuf) windows
  let value : Array α := (Array.range (n * c.outputs * l)).map fun q =>
    let (position, feature, element) := (q % l, q / l % c.outputs, q / l / c.outputs)
    NativeScalar.add
      (kernelEntry NativeScalar.fma NativeScalar.add zero
        (fun t => windows[c.windowAt (feature / o) element position t]!)
        (fun t => w[feature * k + t]!) 32 k none)
      b[feature]!
  let valueBuf := layout.forward (layout.kernelProduct wBuf) windowsBuf bBuf
  same c "value" (← wordsOf width valueBuf) value
  -- The product of each group on its windows uploaded from the host.
  for group in [0:g] do
    let groupWindows := windows.extract (group * n * l * k) ((group + 1) * n * l * k)
    let hostWindows ← upload width dtype (groupWindows.map NativeScalar.toBits)
    let product ← wordsOf width (layout.kernelProduct wBuf group hostWindows)
    let want : Array α := (Array.range (n * l * o)).map fun q =>
      let (feature, row) := (group * o + q % o, q / o)
      kernelEntry NativeScalar.fma NativeScalar.add zero
        (fun t => windows[c.windowAt group (row / l) (row % l) t]!)
        (fun t => w[feature * k + t]!) 32 k none
    same c "product of the windows and the kernel" product want
  -- The kernel's cotangent: a sum over the batch and the positions.
  let dKernel : Array α := (Array.range (c.outputs * k)).map fun q =>
    let (t, feature) := (q % k, q / k)
    kernelEntry NativeScalar.fma NativeScalar.add zero
      (fun row => grad[c.outputAt (row / l) feature (row % l)]!)
      (fun row => windows[c.windowAt (feature / o) (row / l) (row % l) t]!) 32 (n * l) none
  same c "kernel cotangent"
    (← wordsOf width (layout.kernelCotangent (layout.byFeature gBuf) windowsBuf)) dKernel
  -- The windows' cotangent: a sum over the output features of the group.
  let dWindows : Array α := (Array.range (g * n * l * k)).map fun q =>
    let (t, row) := (q % k, q / k)
    let (position, element, group) := (row % l, row / l % n, row / l / n)
    kernelEntry NativeScalar.fma NativeScalar.add zero
      (fun f => grad[c.outputAt element (group * o + f) position]!)
      (fun f => w[(group * o + f) * k + t]!) 32 o none
  -- The input's cotangent: the windows' cotangents added to zero, kernel offset by offset.
  let dInput : Array α := (Array.range (n * c.channels * space)).map fun q =>
    let (j, channel, element) := (q % space, q / space % c.channels, q / space / c.channels)
    (List.range offsets).foldl (fun acc offset =>
      (List.range l).foldl (fun acc position =>
        if c.source position offset == some j then
          NativeScalar.add acc dWindows[c.windowAt (channel / c.inputs) element position
            (channel % c.inputs * offsets + offset)]!
        else acc) acc) zero
  let dInputBuf := c.geometry (layout.inputCotangent (layout.cotangentProduct wBuf) gBuf)
  same c "input cotangent" (← wordsOf width dInputBuf) dInput
  -- The bias gradient, ATen's sum over the batch and the positions.
  let gradients ← gBuf.toFloatArrayIO
  let dBias : Array Float := (Array.range c.outputs).map fun feature =>
    (List.range (n * l)).foldl
      (fun acc row => acc + gradients[c.outputAt (row / l) feature (row % l)]!) 0
  let tolerance : Float := if width == 8 then 1e-12 else 1e-4
  if c.values == .normal then
    near c "bias cotangent" (← (layout.biasCotangent gBuf).toFloatArrayIO) (FloatArray.mk dBias)
      tolerance
    -- cuDNN's convolution, within rounding.
    let reference ← c.geometry (Buffer.conv xBuf wBuf bBuf)
    near c "value against cuDNN" (← valueBuf.toFloatArrayIO) (← reference.toFloatArrayIO)
      tolerance
    let (rKernel, rBias, rInput) := c.geometry (Buffer.convBackward xBuf wBuf gBuf)
    near c "kernel cotangent against cuDNN"
      (← (layout.kernelCotangent (layout.byFeature gBuf) windowsBuf).toFloatArrayIO)
      (← rKernel.toFloatArrayIO) tolerance
    near c "bias cotangent against cuDNN" (← (layout.biasCotangent gBuf).toFloatArrayIO)
      (← rBias.toFloatArrayIO) tolerance
    near c "input cotangent against cuDNN" (← dInputBuf.toFloatArrayIO) (← rInput.toFloatArrayIO)
      tolerance
  pure (windows.size + value.size + dKernel.size + dInput.size)

/-- The convolutions checked. Their kernel rows have 1 to 72 cells, their groups up to 40
output features and their batches up to 81 windows, so the sums over cells, over output features
and over windows each cross block boundaries of 32. -/
def cases : List Case := [
  { inputs := 1, features := 1, spatial := #[5], kernel := #[1], stride := #[1], before := #[0],
    after := #[0], dilation := #[1] },
  { batch := 2, inputs := 3, features := 4, spatial := #[9], kernel := #[3], stride := #[2],
    before := #[1], after := #[0], dilation := #[2], seed := 2 },
  { batch := 3, inputs := 8, features := 40, spatial := #[6, 5], kernel := #[3, 3],
    stride := #[1, 1], before := #[1, 1], after := #[1, 1], dilation := #[1, 1], seed := 3 },
  { batch := 2, groups := 2, inputs := 4, features := 3, spatial := #[7, 6], kernel := #[3, 2],
    stride := #[2, 1], before := #[1, 0], after := #[2, 1], dilation := #[1, 2], seed := 4 },
  { batch := 2, groups := 6, inputs := 1, features := 1, spatial := #[5, 5], kernel := #[3, 3],
    stride := #[1, 1], before := #[1, 1], after := #[1, 1], dilation := #[1, 1], seed := 5 },
  { batch := 2, groups := 3, inputs := 2, features := 34, spatial := #[4, 4], kernel := #[2, 2],
    stride := #[2, 2], before := #[0, 0], after := #[0, 0], dilation := #[1, 1], seed := 6 },
  { batch := 2, inputs := 2, features := 3, spatial := #[4, 3, 5], kernel := #[2, 3, 2],
    stride := #[1, 2, 1], before := #[1, 1, 0], after := #[0, 1, 1], dilation := #[1, 1, 2],
    seed := 7 },
  { batch := 2, inputs := 5, features := 33, spatial := #[6, 6], kernel := #[3, 3],
    stride := #[1, 1], before := #[1, 1], after := #[1, 1], dilation := #[1, 1],
    values := .zeros, seed := 8 },
  { batch := 2, groups := 2, inputs := 3, features := 2, spatial := #[8], kernel := #[4],
    stride := #[3], before := #[2], after := #[1], dilation := #[1], values := .zeros,
    seed := 9 }]

/-- The windows' cotangent in two calls over ranges of the output features, the second
continuing the first, has the words of the whole sum: on the host, `kernelEntry` on the features
from 32 on, started from `kernelEntry` on the first 32, is `kernelEntry` on all of them. -/
def checkContinued (α : Type) [NativeScalar α] [Inhabited α] : IO Unit := do
  let width := NativeScalar.bytes α
  let zero : α := NativeScalar.ofBits 0
  let (features, cells) := (75, 9)
  let g : Array α := (Array.range features).map fun i =>
      NativeScalar.ofBits (word width .normal false 11 i)
  let w : Array α := (Array.range (features * cells)).map fun i =>
    NativeScalar.ofBits (word width .normal true 12 i)
  for t in [0:cells] do
    let whole := kernelEntry NativeScalar.fma NativeScalar.add zero (fun f => g[f]!)
        (fun f => w[f * cells + t]!)
      32 features none
    let first := kernelEntry NativeScalar.fma NativeScalar.add zero (fun f => g[f]!)
        (fun f => w[f * cells + t]!)
      32 32 none
    let continued := kernelEntry NativeScalar.fma NativeScalar.add zero (fun f => g[32 + f]!)
      (fun f => w[(32 + f) * cells + t]!) 32 (features - 32) (some first)
    unless NativeScalar.toBits continued == NativeScalar.toBits whole do
      throw <| IO.userError s!"conv: the sum over output features continued from 32 has bits \
        {NativeScalar.toBits continued}, the whole sum {NativeScalar.toBits whole}"

/-- A kernel longer than its padded input: no output position. -/
def emptyCase : Case :=
  { batch := 2, inputs := 3, features := 2, spatial := #[2], kernel := #[5], stride := #[1],
    before := #[1], after := #[0], dilation := #[1] }

/-- The exports without output positions: a kernel longer than its input gives no windows, and
the input cotangent of no windows is zeros of the input's size. -/
def checkEmpty : IO Unit := do
  let c := emptyCase
  let x ← upload 4 .float32 ((Array.range 12).map (word 4 .normal false 1))
  let windows ← c.geometry (Buffer.convWindows x)
  unless windows.size == 0 do
    throw <| IO.userError s!"conv: {windows.size} window entries without an output position"
  let back ← wordsOf 4 (c.geometry (Buffer.convWindowsBackward windows))
  unless back.size == 12 && back.all (· == 0) do
    throw <| IO.userError s!"conv: the input cotangent of no windows is {back}"

/-- Two steps of a model with a convolution; the parameter bits and the last loss. -/
def train (reproducibleConv : Bool) : IO (Array UInt64 × Float) := do
  let trainer := Trainer.create Batch.convNet
    { backend := .maintained .cuda, seed := 3, deterministic := true, reproducibleMatmul := true
      reproducibleConv, optimizer := optim.adam { lr := 0.01 } }
  let session ← trainer.open
  let mut loss : Float := 0
  for _ in [0:3] do
    loss ← session.step Batch.imageSample (loss := true)
  pure ((← session.state).bits, loss)

/-- Run `action` with convolutions as products of their windows, and restore both settings. -/
def withWindows (action : IO Unit) : IO Unit := do
  let matmul ← getReproducibleMatmul
  let conv ← getReproducibleConv
  try
    setReproducibleMatmul true
    setReproducibleConv true
    action
  finally
    setReproducibleConv conv
    setReproducibleMatmul matmul

/-- All checks. -/
def run : IO Unit := do
  IO.println "=== convolutions as matrix products of their windows ==="
  let mut words := 0
  for c in cases do
    words := words + (← check Float32 c) + (← check Float c)
  IO.println s!"  {cases.length} convolutions in binary32 and binary64: {words} words of the \
    windows, the value, the kernel cotangent and the input cotangent equal to kernelEntry on the \
    host; the products equal to the reproducible product on host windows; cuDNN's results within \
    rounding"
  checkContinued Float32
  checkContinued Float
  checkEmpty
  IO.println "  a sum over output features continued from a start value at 32: the bits of the \
    whole sum; no output position: no windows, a zero input cotangent"
  withWindows do
    Graph.checkConv
    Graph.checkConvPullback
    Graph.checkConvPaddedEmpty
  IO.println "  the tape's convolution checks with the setting: grouped, dilated, leading axes, \
    the pullback, the padded empty input"
  let refused ← try
      let trainer :=
        Trainer.create Batch.convNet { backend := .maintained .cuda, reproducibleConv := true }
      discard trainer.open
      pure false
    catch _ => pure true
  unless refused do
    throw <| IO.userError "conv: reproducibleConv without reproducibleMatmul was accepted"
  let (bits, loss) ← train true
  let (again, lossAgain) ← train true
  unless bits == again && loss.toBits == lossAgain.toBits do
    throw <| IO.userError "conv: training with reproducibleConv twice gave different bits"
  let (cudnn, reference) ← train false
  unless Harness.isClose loss reference 1e-4 1e-4 do
    throw <| IO.userError s!"conv: loss {loss} with reproducibleConv, {reference} with cuDNN"
  unless bits != cudnn do
    throw <| IO.userError "conv: training with reproducibleConv gave cuDNN's bits, so the \
      setting was not exercised"
  IO.println s!"  a model with a convolution trained with reproducibleConv: the same bits twice, \
    other bits than cuDNN's, loss {loss} against cuDNN's {reference}; without reproducibleMatmul \
    it is refused"

end TorchLeanTest.CUDA.ConvWindows
