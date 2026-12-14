/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Controls
public import TorchLean.NN.Functional.Fourier.Transform
public import TorchLean.NN.Functional.Graph
public import TorchLean.NN.Layer.RoPE
public import TorchLean.NN.ScalarTrainer.EagerOps
public import TorchLean.NN.Session.Lifecycle
public import TorchLeanTest.Harness
public import TorchLeanTest.Harness.CUDA

/-!
# Index data of index selections, Fourier transforms and rotary embeddings

`nn.functional.indexSelect` reads a tensor at a vector of indices along one axis through
`Op.embedding`, so the index data it passes is that vector. `run` checks on a session on `device`:

- `indexSelect` along each axis of a `[3, 4, 2]` tensor, with repeated indices: its value reads
  the input at the selected index along the axis and at the output's other indices, and the
  input's pullback adds the seed there in output order, bit for bit, with deterministic
  reductions on CUDA;
- the complex transform `nn.functional.fft` of a `[4, 32]` grid with four channels and the rotary
  embedding `nn.Layer.RoPE.rotate` of a `[4, 32, 16]` input record no `gather` node, whose index
  tensor would hold one index tuple per output entry;
- on CUDA, each of the three uploads at most the bytes of its index vectors (the indices and the
  offsets of the other axes) and small constants, not one position per output entry;
- a neighbour mean over a fixed edge list (`checkFixedEdges`) uploads its positions once: a second
  recording with the same edge tensors, or with new tensors of the same entries, uploads none.

These are runtime regressions: no theorem covers the data a backend receives.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.IndexData
open TorchLean
open TorchLeanTest.Harness (expect)

/-- Distinct entries whose sums round. -/
def ramp (s : Shape) (offset : Float) : Tensor Float s :=
  Tensor.ofFlatFn fun i => Float.ofNat i.val * 0.37 + offset

/-- Whether the session's tape holds a node named `name`. -/
def recorded (session : Session Float) (name : String) : IO Bool := do
  if session.options.isCUDA then
    return (← session.cudaTape).nodes.any (·.name == some name)
  else
    return (← session.cpuTape).nodes.any (·.name == some name)

/-- `indexSelect` along axis `dim` of `[3, 4, 2]` at `indices`: the value and the pullback of a
ramp seed against the row-major reads and the ordered sums of the module docstring, on `device`.
On CUDA the forward uploads at most the `count` indices. -/
def checkIndexSelect (device : Backend.Device) (dim : Fin 3) (count : Nat)
    (indices : Tensor (Fin (Shape.extent [3, 4, 2] ⟨dim.val, dim.isLt⟩)) [count]) :
    IO Unit := do
  let s : Shape := [3, 4, 2]
  let extents : Array Nat := #[3, 4, 2]
  let strides : Array Nat := #[8, 2, 1]
  let rest := (List.range 3).filter (· ≠ dim.val)
  let restExtents := rest.map (extents[·]!)
  let restSize := restExtents.foldl (· * ·) 1
  let label := s!"indexSelect(axis={dim.val}) on {device.cliName}"
  let x := ramp s (-1.1)
  let seed := ramp (count :: s.eraseIdx dim.val) 0.3
  let chosen : Array Nat := Array.ofFn fun i : Fin count =>
    (indices.getFlat ⟨i.val, by simp⟩).val
  -- The operand entry that output entry `k * restSize + r` reads: index `chosen[k]` along `dim`
  -- and the digits of `r` along the other axes, outermost first.
  let source (o : Nat) : Nat := Id.run do
    let mut r := o % restSize
    let mut position := chosen[o / restSize]! * strides[dim.val]!
    for (axis, extent) in (rest.zip restExtents).reverse do
      position := position + (r % extent) * strides[axis]!
      r := r / extent
    return position
  let session ← Session.create (α := Float) { backend := .maintained device }
  try
    let xRef ← session.input x (requiresGrad := true)
    let (yRef, uploaded) ← Harness.CUDA.uploadedBy
      ((nn.functional.indexSelect (m := SessionM Float) (α := Float) xRef ⟨dim.val, dim.isLt⟩
        indices) session)
    let y ← session.getValue yRef
    let gradients ← session.backwardDenseAll yRef seed
    let dx ← Session.grad gradients xRef
    let xs := x.to (Array Float)
    let seeds := seed.to (Array Float)
    let expected := (Array.range (count * restSize)).map fun o => xs[source o]!
    let mut expectedGrad := Array.replicate xs.size (0 : Float)
    for o in [0:count * restSize] do
      expectedGrad := expectedGrad.modify (source o) (· + seeds[o]!)
    expect s!"{label}: value" (y.bits == expected.map Float.toBits)
    expect s!"{label}: pullback" (dx.bits == expectedGrad.map Float.toBits)
    if device == Backend.Device.cuda then
      expect s!"{label}: uploaded {uploaded} bytes, more than its {count} indices and \
        {restSize} offsets" (uploaded ≤ 8 * (count + restSize))
  finally session.resetTape

/-- `nn.functional.fft` of a `[4, 32]` grid with four channels on `device`: no `gather` node, and
on CUDA at most twice the bytes of its index vectors and signs. Each axis of length `n` transforms
two parts of rows, each read at two vectors of `n` bin indices with `n` signs and one index for
each packed component: `2 * (3 * n + 2)` numbers, `1792` bytes of binary64 or `Nat` here. One
position per output entry would be `32768` bytes. -/
def checkFourier (device : Backend.Device) : IO Unit := do
  let session ← Session.create (α := Float) { backend := .maintained device }
  try
    let re ← session.input (ramp [List.prod [4, 32], 4] 0.1) (requiresGrad := true)
    let im ← session.input (ramp [List.prod [4, 32], 4] (-0.2)) (requiresGrad := true)
    let ((yRe, _), uploaded) ← Harness.CUDA.uploadedBy
      ((nn.functional.fft (m := SessionM Float) (α := Float) [4, 32] (by decide) re im) session)
    expect s!"fft on {device.cliName}: a gather node" (!(← recorded session "gather"))
    expect s!"fft on {device.cliName}: no embedding node" (← recorded session "embedding")
    if device == Backend.Device.cuda then
      expect s!"fft: uploaded {uploaded} bytes, more than 3584" (uploaded ≤ 3584)
    discard <| session.getValue yRe
  finally session.resetTape

/-- `nn.Layer.RoPE.rotate` of a `[4, 32, 16]` input on `device`, an architecture with an index
selection: no `gather` node, and on CUDA at most twice the bytes of its `16` pair indices, `16`
signs and one zero. One position per output entry would be `16384` bytes. -/
def checkRoPE (device : Backend.Device) : IO Unit := do
  let session ← Session.create (α := Float) { backend := .maintained device }
  try
    let cos ← session.input (nn.Layer.RoPE.cosines 32 16 0)
    let sin ← session.input (nn.Layer.RoPE.sines 32 16 0)
    let x ← session.input (ramp ([4] ++ [32, 16]) 0.05) (requiresGrad := true)
    let (y, uploaded) ← Harness.CUDA.uploadedBy
      ((nn.Layer.RoPE.rotate (m := SessionM Float) (α := Float) [4] cos sin x) session)
    expect s!"rope on {device.cliName}: a gather node" (!(← recorded session "gather"))
    if device == Backend.Device.cuda then
      expect s!"rope: uploaded {uploaded} bytes, more than 528" (uploaded ≤ 528)
    discard <| session.getValue y
  finally session.resetTape

/-- Index data that do not change, given again: a mean of neighbour rows in the manner of a
GraphSAGE layer, an architecture with an edge list (`nn.functional.gatherRows` of the rows of a
`[6, 3]` feature matrix at an edge list's sources, then `nn.functional.scatterRows` of those rows
into the matrix at the targets), recorded twice with the same edge tensors and once with new
tensors of the same entries, forward and backward. On CUDA the first recording uploads the
positions and every later one uploads nothing: the entries derive the positions once
(`Shape.Positions.memo`) and the device cache of constants holds them. Every recording gives the
same value and gradient bits. -/
def checkFixedEdges (device : Backend.Device) : IO Unit := do
  let edges (ends : List Nat) : Tensor (Fin 6) [9] :=
    Tensor.ofFlatFn fun i => ⟨ends.getD i.val 0 % 6, Nat.mod_lt _ (by decide)⟩
  let sources := edges [0, 1, 2, 3, 4, 5, 0, 2, 4]
  let targets := edges [1, 2, 3, 4, 5, 0, 3, 5, 1]
  let x := ramp [6, 3] 0.2
  let seed := ramp [6, 3] (-0.4)
  let layer (sources targets : Tensor (Fin 6) [9]) : IO (Array UInt64 × Array UInt64 × Nat) := do
    let session ← Session.create (α := Float) { backend := .maintained device }
    try
      let ((y, dx), uploaded) ← Harness.CUDA.uploadedBy do
        let xRef ← session.input x (requiresGrad := true)
        let rows ← (nn.functional.gatherRows (m := SessionM Float) (α := Float) xRef sources)
          session
        let yRef ← (nn.functional.scatterRows (m := SessionM Float) (α := Float) .sum xRef targets
          rows) session
        let y ← session.getValue yRef
        let dx ← Session.grad (← session.backwardDenseAll yRef seed) xRef
        pure (y, dx)
      pure (y.bits, dx.bits, uploaded)
    finally session.resetTape
  -- The input and the seed are uploaded at every recording; only the positions may not be.
  let (y1, g1, first) ← layer sources targets
  let (y2, g2, again) ← layer sources targets
  let copy (t : Tensor (Fin 6) [9]) : Tensor (Fin 6) [9] := Tensor.ofFlatFn fun i => t.getFlat i
  let (y3, g3, equal) ← layer (copy sources) (copy targets)
  let label := s!"fixed edges on {device.cliName}"
  expect s!"{label}: the recordings differ" (y1 == y2 && y1 == y3 && g1 == g2 && g1 == g3)
  if device == Backend.Device.cuda then
    -- `x` and `seed` are 18 binary64 values each.
    let data := 2 * 18 * 8
    expect s!"{label}: the second recording uploaded {again - data} bytes of positions, the \
      first {first - data}" (first > again && again == data)
    expect s!"{label}: new edge tensors of the same entries uploaded {equal - data} bytes of \
      positions" (equal == data)

/-- The checks of the module docstring on `device`, with deterministic reductions on CUDA. -/
def run (device : Backend.Device) : IO Unit := do
  let previous ← LibTorch.getDeterministic
  if device == Backend.Device.cuda then LibTorch.setDeterministic true
  try
    let repeated (n : Nat) (h : 0 < n) : Tensor (Fin n) [5] :=
      Tensor.ofFlatFn fun i => ⟨[2, 0, 2, 1, 3].getD i.val 0 % n, Nat.mod_lt _ h⟩
    checkIndexSelect device 0 5 (repeated 3 (by decide))
    checkIndexSelect device 1 5 (repeated 4 (by decide))
    checkIndexSelect device 2 5 (repeated 2 (by decide))
    checkFourier device
    checkRoPE device
    checkFixedEdges device
    IO.println s!"  index data on {device.cliName}: index selections, fft and RoPE pass their \
      index vectors only"
  finally
    if device == Backend.Device.cuda then LibTorch.setDeterministic previous

end TorchLeanTest.CUDA.IndexData
