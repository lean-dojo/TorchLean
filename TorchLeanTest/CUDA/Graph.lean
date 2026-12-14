/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.Graph
public import TorchLean.NN.IR.Builder
public import TorchLean.NN.IR.Tangent
public import TorchLean.NN.Kernel.Function
public import TorchLean.NN.Functional
public import TorchLeanTest.Harness.CUDA
public import TorchLean.Tensor.Layers.Conv.Window
public import TorchLeanTest.Harness.Process
import all TorchLean.CUDA.LibTorch.Buffer

/-!
# Graph evaluation through the CUDA table

`TorchLean.IR.Graph.runBuffers` runs a graph of registered operators through their entries in
`LibTorch.OpKernel.ofOp`. These checks build small graphs with `TorchLean.IR.Graph.Builder`, run
them, and compare the outputs with expected values. Every value compared with a hand-computed one
or with the CPU rule is exact in binary32.

## Single operators

* Slicing: a slice along an inner axis and an empty slice. On the tape, an empty slice along an
  inner axis and one of a configured binary128 buffer along the first axis, both starting beyond
  the axis, give empty values and zero pullbacks of the input's shape (and format).
* Pooling: max pooling with a batch axis before the channel axis and without a channel axis,
  average pooling with two leading axes, and smooth max pooling of two entries at the subnormal
  `beta = 2 ^ -149` and at infinite pivots.
* Layer normalization over two trailing axes (a view, the matrix layer normalization and the view
  back), with given constants, matches the entry on the matrix of those axes bit for bit.
* Convolution with two groups, dilation two, stride two and padding one before and none after,
  on a batch, on one sample without a batch axis and behind two leading axes, with its packed
  kernel and bias as constants. On the tape its kernel, bias and input pullbacks are the
  hand-computed sums, and an input without entries whose padding makes the output nonempty
  multiplies the padding zeros by the weights. Rank-2 and rank-3 convolutions with per-axis
  geometry and the symmetric one-sample convolution match the CPU rule in value and pullbacks.
* Functional API on a CUDA session against a CPU session: `nn.functional.conv` (one `Op.conv`
  node) without a prefix and behind two leading axes; `nn.functional.linear` (one `Op.linear`
  node) behind two leading axes, with and without a bias; the three functional poolings (one
  pooling node each) without a prefix and behind two leading axes, one of them empty; and
  `nn.functional.convTranspose` (one `Op.convTranspose` node whose batch axis is the prefix)
  without a prefix, behind two leading axes and behind an empty prefix. Strides of `2^32` along
  axes of one window or one input entry and dilations of `2^32` along kernel axes of one cell, in
  the convolution, the transposed convolution and the max and average pools in floor and ceil
  mode, match the CPU session too (the entries clamp them where they are not read).
* Batch normalization with running statistics (NaN where the variance is NaN or below `-epsilon`,
  as in torch) and `detach`, in graphs and on the tape, where `x + detach x` sends the gradient
  through the first use only.
* `straightThrough` returns the selected values bit for bit (a negative zero, the least
  subnormal and a NaN among them), also where the encoder output is infinite or NaN, in a graph
  and on the tape. On the tape its node borrows the selected buffer, and its pullback sends the
  seed's bit patterns to the encoder output and nothing to the selected input.

Malformed native metadata is an IO error.

## The runner

* Inputs: it reads an index constant (a gather) and a value buffer at a frozen port (a scaled
  product of a vector and a matrix).
* Validation before any node runs: it rejects a graph with a later node without an entry, or with
  a later missing input or constant.
* Custom programs: it runs one, rejects one without its program or of another precision, and runs
  one of three inputs.
* Scalar types: it runs at the scalar type of the payload (`x + c` and a frozen scale in binary64,
  `x + c` in configured binary128 with the CPU's bit patterns). It rejects a binary32 buffer in a
  binary64 run, an entry without configured formats in a binary128 run, and a scalar type without
  device buffers.
* General entries: a layer normalization of three axes, vector operands of matrix products,
  convolutions behind several leading axes (one of them empty) and without a batch axis, and
  linear maps behind no, one and two leading axes, with no rows, no inputs or no outputs. On the
  tape their values and pullbacks equal the matrix entry's or the CPU rule's, and a linear map is
  one node that keeps only its output live.
* Broadcasts: a matrix product records a broadcast of an operand only when the broadcast expands
  it, so a product of two matrices keeps only its output live, and the native broadcast that
  inserts axes of extent one allocates nothing. Broadcasts at placements other than the
  right-aligned one (along the first or a middle axis, and at the first and last) match the CPU
  rule in value and pullback.
* A convolution that fails after its first view on the tape removes that view again.

## Tangent kernels

The tangent graph of `x / y` along a tangent of `y`, whose divisor term is an `Op.mulDivTangent`
node, runs through the entries, and so does the tangent graph of `a b / c` in binary32 where its
terms leave the range, as does its pullback to `c` on the tape. `Buffer.mulDivTangent` on float16
and bfloat16 buffers, and with `Buffer.mulDivTangentBackwardDivisor` on configured binary32 and
binary128 buffers, gives the CPU's bit patterns in that scalar type. Each rejects configured
binary32 buffers stored in words of 8 or 2 bytes, empty or not.

## Launches on encoded 16-bit buffers

One launch of `x[i] * y[0]`, with inputs of two elements and one, runs on resident encoded buffers
and on host bytes in binary16 and bfloat16, and produces the bit patterns of the source semantics
`Expr.eval` in the arithmetic of the format. The resident launch rejects buffers of the other
format of the same width (`0x3c00` is `1` in binary16 and `2^-7` in bfloat16), buffers of a native
format, and a missing operand.

A pooling whose positions overflow a native size ends its process. The rejections that end their
process each run in a separate child process (`refusals`).
-/

@[expose] public section

open TorchLean.Shape (rank)

namespace TorchLeanTest.CUDA.Graph
open TorchLean

open Harness.CUDA
open Harness (assertFloatArrayEq)

/-- The binary32 buffer of `xs` at shape `s`. -/
def buffer (s : Shape) (xs : Array Float) : IO LibTorch.SomeBuffer := do
  pure { shape := s, buffer := ← LibTorch.Buffer.ofFloatArrayIO (FloatArray.mk xs) }

/-- Whether two buffers have the same dtype and the same bytes. -/
def sameWords (a b : LibTorch.Buffer) : IO Bool := do
  pure (LibTorch.Buffer.dtype a == LibTorch.Buffer.dtype b &&
    (← LibTorch.Buffer.toBytesIO a) ==
      (← LibTorch.Buffer.toBytesIO b))

/-- The value buffer `buf` of shape `s` as a resident value. -/
def valueOf (s : Shape) (buf : LibTorch.Buffer) : IR.Resident :=
  ⟨⟨.value, s⟩, buf⟩

/-- The buffer of output `k` of node `j`, a value. -/
def bufferAt (values : Array (List IR.Resident)) (j k : Nat) : IO LibTorch.Buffer := do
  match values[j]? >>= (·[k]?) with
  | some ⟨⟨.value, _⟩, buf⟩ => pure buf
  | _ => throw <| IO.userError s!"operator graph: no value at node {j}, output {k}"

/-- The entries of output `k` of node `j`, a value buffer, read back to the host. -/
def wordsAt (values : Array (List IR.Resident)) (j k : Nat) : IO FloatArray := do
  LibTorch.Buffer.toFloatArrayIO (← bufferAt values j k)

/-- The entries of node `j`'s first output after running the built operator graph `g` with
`payload` on the value buffers `inputs`, graph input `i` read from `inputs[i]`. -/
def runOutput (g : Except String IR.Graph) (payload : IR.Payload Float32)
    (inputs : Array LibTorch.SomeBuffer) (j : Nat) : IO FloatArray := do
  let g ← IO.ofExcept (g.mapError fun e => s!"graph: build: {e}")
  wordsAt (← g.runBuffers payload (inputs.map fun b => valueOf b.shape b.buffer)) j 0

/-- The operator graph of a layer normalization of `[2, 3, 4]` over its two trailing axes, with its
payload: `Op.layerNorm` with the leading axes `[2]`, the normalized axes `[3, 4]` and the constants
`gamma`, `beta` and `epsilon`. -/
def layerNormForm (gamma beta : Tensor Float32 [3, 4]) (epsilon : Float32) :
    IR.Graph × IR.Payload Float32 :=
  ({ nodes := #[.input 0 (.value [2, 3, 4]),
      .const (.value [3, 4]), .const (.value [3, 4]), .const (.frozen []),
      .op ⟨_, _, Op.layerNorm (seqLen := 2) (embedDim := 12) (lead := [2])
        (normalized := [3, 4]) (x := [2, 3, 4]) (by decide) (by decide) rfl⟩
        #[⟨0, 0⟩, ⟨1, 0⟩, ⟨2, 0⟩, ⟨3, 0⟩]],
     outputs := #[⟨4, 0⟩] },
   { const? := fun j => match j with
      | 1 => some ⟨.value [3, 4], gamma⟩
      | 2 => some ⟨.value [3, 4], beta⟩
      | 3 => some ⟨.frozen [], Tensor.scalar epsilon⟩
      | _ => none })

/-- The numbers `0, 1, ..., n - 1`. -/
def iota (n : Nat) : Array Float := Array.ofFn fun i : Fin n => i.val.toFloat

/-- The slice `1:3` along the middle axis of `[2, 3, 4]`, against the entries it keeps. -/
def checkSlice : IO Unit := do
  let (b, x) := ({} : IR.Graph.Builder).input 0 (.value [2, 3, 4])
  let (b, ys) := b.op (Op.slice (s := [2, 3, 4]) [⟨1, by decide⟩] [1] [3] [1] (by decide)) [x]
  let got ← runOutput (b.build ys.toArray) {} #[← buffer [2, 3, 4] (iota 24)] 1
  let expected := Id.run do
    let mut out := #[]
    for b in [0:2] do
      for j in [1:3] do
        for k in [0:4] do
          out := out.push (b * 12 + j * 4 + k).toFloat
    pure out
  assertFloatArrayEq "graph: slice along axis 1" got (FloatArray.mk expected)

/-- Max pooling with `2 × 2` windows and stride two over the last two axes of `[2, 2, 4, 4]`,
where a batch axis precedes the channel axis. -/
def checkBatchedMaxPool : IO Unit := do
  let (b, r) := ({} : IR.Graph.Builder).input 0 (.value [2, 2, 4, 4])
  let (b, ys) := b.op (Op.pool (s := [2, 2, 4, 4]) .max
    ⟨![1, 1, 2, 2], ![1, 1, 2, 2], ![0, 0, 0, 0], ![0, 0, 0, 0], ![1, 1, 1, 1]⟩ false) [r]
  let x := Array.ofFn fun i : Fin 64 => (i.val * 37 % 64).toFloat
  let got ← runOutput (b.build ys.toArray) {} #[← buffer [2, 2, 4, 4] x] 1
  let expected := Array.ofFn fun i : Fin 16 =>
    let plane := i.val / 4
    let row := i.val % 4 / 2
    let col := i.val % 2
    [0, 1].foldl (fun acc dr => [0, 1].foldl (fun acc dc =>
      max acc x[plane * 16 + (2 * row + dr) * 4 + 2 * col + dc]!) acc) (-1)
  assertFloatArrayEq "graph: max pooling with a batch axis" got (FloatArray.mk expected)

/-- Max pooling over both axes of `[4, 4]`, without a channel axis, and average pooling of
`[2, 2, 4, 4]` with its two leading axes folded. -/
def checkPoolsWithoutChannel : IO Unit := do
  let x := Array.ofFn fun i : Fin 16 => (i.val * 5 % 16).toFloat
  let (b, r) := ({} : IR.Graph.Builder).input 0 (.value [4, 4])
  let (b, ys) := b.op (Op.pool (s := [4, 4]) .max ⟨![2, 2], ![2, 2], ![0, 0], ![0, 0], ![1, 1]⟩
    false) [r]
  let got ← runOutput (b.build ys.toArray) {} #[← buffer [4, 4] x] 1
  let expected := Array.ofFn fun i : Fin 4 =>
    [0, 1].foldl (fun acc dr => [0, 1].foldl (fun acc dc =>
      max acc x[(2 * (i.val / 2) + dr) * 4 + 2 * (i.val % 2) + dc]!) acc) (-1)
  assertFloatArrayEq "graph: max pooling without a channel axis" got (FloatArray.mk expected)
  let y := Array.ofFn fun i : Fin 64 => (i.val * 13 % 64).toFloat
  let (b, r) := ({} : IR.Graph.Builder).input 0 (.value [2, 2, 4, 4])
  let (b, ys) := b.op (Op.pool (s := [2, 2, 4, 4]) (.avg true)
    ⟨![1, 1, 2, 2], ![1, 1, 2, 2], ![0, 0, 0, 0], ![0, 0, 0, 0], ![1, 1, 1, 1]⟩ false) [r]
  let got ← runOutput (b.build ys.toArray) {} #[← buffer [2, 2, 4, 4] y] 1
  let expected := Array.ofFn fun i : Fin 16 =>
    let plane := i.val / 4
    let row := i.val % 4 / 2
    let col := i.val % 2
    ([0, 1].foldl (fun acc dr => [0, 1].foldl (fun acc dc =>
      acc + y[plane * 16 + (2 * row + dr) * 4 + 2 * col + dc]!) acc) 0) / 4
  assertFloatArrayEq "graph: average pooling with two leading axes" got (FloatArray.mk expected)

/-- The binary32 bits of `Op.smoothMaxPool` at `beta` over the one window of `[v, w]`. -/
def smoothMaxPoolWord (beta : Float32) (v w : Float) : IO UInt32 := do
  let (b, r) := ({} : IR.Graph.Builder).input 0 (.value [2])
  let (b, c) := b.const (.frozen [])
  let (b, ys) := b.op (Op.smoothMaxPool (s := [2]) ⟨![2], ![2], ![0], ![0], ![1]⟩ false) [r, c]
  let got ← runOutput (b.build ys.toArray)
    { const? := fun j => if j = 1 then some ⟨.frozen [], Tensor.scalar beta⟩ else none }
    #[← buffer [2] #[v, w]] 2
  pure (got.get! 0).toFloat32.toBits

/-- Smooth max pooling of two entries: `[0, -∞]` at the subnormal `beta = 2 ^ -149` and `[0, ∞]`
at `-2 ^ -149` give `0`, which a product with the overflowing `1 / beta` would turn into NaN, and
the infinite pivots of `[∞, 1]` and `[-∞, -∞]` at `beta = 1` give `∞` and `-∞`. -/
def checkSmoothMaxPool : IO Unit := do
  let inf : Float := 1.0 / 0.0
  let tiny := Float32.ofBits 1
  for (beta, v, w, expected) in ([(tiny, 0, -inf, 0x00000000), (-tiny, 0, inf, 0x00000000),
      (1, inf, 1, 0x7F800000), (1, -inf, -inf, 0xFF800000)] :
      List (Float32 × Float × Float × UInt32)) do
    let got ← smoothMaxPoolWord beta v w
    unless got == expected do
      throw <| IO.userError s!"graph: smooth max pooling of [{v}, {w}] at beta {beta}: got \
        0x{got.toBitVec.toHex}, expected 0x{expected.toBitVec.toHex}"

/-- An empty slice whose start lies beyond its stop, and a layer normalization over two axes with a
payload of scale and bias of the shape of those axes, against the matrix entry with the flattened
scale and bias. -/
def checkEdges : IO Unit := do
  let (b, r) := ({} : IR.Graph.Builder).input 0 (.value [4])
  let (b, ys) := b.op (Op.slice (s := [4]) [⟨0, by decide⟩] [5] [3] [1] (by decide)) [r]
  let got ← runOutput (b.build ys.toArray) {} #[← buffer [4] (iota 4)] 1
  unless got.size == 0 do throw <| IO.userError "graph: an empty slice has entries"
  let gammaValues : Array Float := #[0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3]
  let betaValues : Array Float := #[-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
  let gamma : Tensor Float32 [3, 4] := (Tensor.from
    (#[0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3] : Array Float32)).reshape
    [3, 4] (by decide)
  let beta : Tensor Float32 [3, 4] := (Tensor.from
    (#[-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5] : Array Float32)).reshape [3, 4] (by decide)
  let x := Array.ofFn fun i : Fin 24 => (i.val * 11 % 24).toFloat / 8
  let (g, payload) := layerNormForm gamma beta (1 / 64)
  let got ← runOutput (.ok g) payload #[← buffer [2, 3, 4] x] 4
  let (t, xId) := Tape.leaf .empty (← buffer [2, 12] x)
  let (t, gammaId) := Tape.leaf t (← buffer [12] gammaValues)
  let (t, betaId) := Tape.leaf t (← buffer [12] betaValues)
  let (t, result) ← LibTorch.Tape.apply t "layer_norm"
    (.layerNorm (lead := [2]) (normalized := [12]) (x := [2, 12])
      (Shape.size_vector _).symm (Shape.size_vector _).symm rfl)
    (xId, gammaId, betaId, .data (Tensor.scalar (1 / 64 : Float)), ()) (pure .float32)
  let (id, ()) ← IO.ofExcept result
  let some expected := t.getValue? id | throw <| IO.userError "graph: no layer_norm node"
  let expected ← LibTorch.Buffer.toFloatArrayIO expected.buffer
  unless got.size == expected.size &&
      (List.range got.size).all fun i => (got.get! i).toBits == (expected.get! i).toBits do
    throw <| IO.userError "graph: layer_norm with a payload differs from the matrix entry"

/-- An empty slice along an inner axis whose start lies beyond the axis, on the tape: no entries,
and a pullback of zeros at the input's shape. -/
def checkEmptySlicePullback : IO Unit := do
  let s : Shape := [2, 4, 3]
  let d : Fin s.rank := ⟨1, by decide⟩
  let (t, x) := Tape.leaf .empty (← buffer s (iota 24))
  let (t, result) ← LibTorch.Tape.apply t "slice"
    (.slice (s := s) [d] [5] [3] [1] (by decide)) (x, ()) (pure .float32)
  let (y, ()) ← IO.ofExcept result
  let some value := t.getValue? y | throw <| IO.userError "graph: no empty slice node"
  let values ← LibTorch.Buffer.toFloatArrayIO value.buffer
  unless value.shape == [2, 0, 3] && values.size == 0 do
    throw <| IO.userError "graph: the empty slice has entries"
  let grads ← IO.ofExcept (Tape.backwardDenseAll t y value)
  let some dx := grads[x]? | throw <| IO.userError "graph: no gradient for the sliced input"
  let dxValues ← LibTorch.Buffer.toFloatArrayIO dx.buffer
  unless dx.shape == s && dxValues.size == 24 &&
      (List.range 24).all (fun i => dxValues.get! i == 0) do
    throw <| IO.userError "graph: the empty slice's pullback is not zeros of the input shape"

/-- A configured binary128 buffer sliced along its first axis with the start beyond the stop: an
empty value in the same format and a pullback of zeros of the input's shape and format. -/
def checkConfiguredEmptySlice : IO Unit := do
  -- The configured words stay on the CUDA tape with the encoded dtype, as in `Recording.run`.
  let session ← Session.create
    (α := FloatLib.Floats.ExecFloat.Binary 15 112) { backend := .maintained .cuda }
    (encodedTape := true)
  let x ← session.input (Tensor.full [4] (1 : FloatLib.Floats.ExecFloat.Binary 15 112))
    (requiresGrad := true)
  let t ← session.cudaTape
  let d : Fin (Shape.rank [4]) := ⟨0, by decide⟩
  let (t, result) ← LibTorch.Tape.apply t "slice"
    (.slice (s := [4]) [d] [5] [3] [1] (by decide)) (x.id, ()) (pure .float32)
  let (y, ()) ← IO.ofExcept result
  let some value := t.getValue? y | throw <| IO.userError "graph: no configured empty slice"
  let some input := t.getValue? x.id | throw <| IO.userError "graph: no configured input"
  let format := LibTorch.Buffer.format? input.buffer
  unless value.shape == [0] && format.isSome &&
      LibTorch.Buffer.format? value.buffer == format do
    throw <| IO.userError "graph: the configured empty slice lost its shape or format"
  let grads ← IO.ofExcept (Tape.backwardDenseAll t y value)
  let some dx := grads[x.id]? | throw <| IO.userError "graph: no gradient for the configured input"
  let zeros := LibTorch.Buffer.zerosLike input.buffer
  unless dx.shape == [4] && LibTorch.Buffer.format? dx.buffer == format &&
      (← LibTorch.Buffer.toEncodedIO dx.buffer) ==
        (← LibTorch.Buffer.toEncodedIO zeros) do
    throw <| IO.userError "graph: the configured empty slice's pullback is not zeros"

/-- A dense IR kernel entry `(o, c, t)`: `o + c + t + 1` inside output channel `o`'s group (input
channels `2o`, `2o + 1`), `100` outside it, which the packed kernel never reads. -/
def convWeight : List Nat → Float
  | o :: c :: t :: _ => if c / 2 = o then Float.ofNat (o + c + t + 1) else 100
  | _ => 0

/-- The input `x[n, c, j]` of the convolution checks, small integers. -/
def convInput (n c j : Nat) : Float := Float.ofNat ((n * 20 + c * 5 + j) % 7) - 3

/-- The input position read by output position `p` at window cell `t`, if it is not padding. -/
def convSource (p t : Nat) : Option Nat :=
  let q := 2 * p + 2 * t
  if q = 0 || q - 1 ≥ 5 then none else some (q - 1)

/-- `y[n, o, p] = b[o] + Σ w[o, c, t] * x[n, c, convSource p t]` over `o`'s group and `t < 2`. -/
def convValue (n o p : Nat) : Float :=
  (List.range 2).foldl (fun acc c => (List.range 2).foldl (fun acc t =>
    match convSource p t with
    | some j => acc + convWeight [o, 2 * o + c, t] * convInput n (2 * o + c) j
    | none => acc) acc) (if o = 0 then 0.5 else -1)

/-- The graph of an input of shape `x`, the packed kernel `(2, 2, 2)` and the bias as constants 1
and 2 (`convConstants`), and the convolution `o` over them. -/
def convGraph {x y : Shape} (o : Op [.value [2, 2, 2], .value [2], .value x] [.value y]) :
    Except String IR.Graph :=
  let (b, r) := ({} : IR.Graph.Builder).input 0 (.value x)
  let (b, k) := b.const (.value [2, 2, 2])
  let (b, c) := b.const (.value [2])
  let (b, ys) := b.op o [k, c, r]
  b.build ys.toArray

/-- The packed kernel `(o, c, t) ↦ convWeight [o, 2o + c, t]` of the two groups and the bias
`[0.5, -1]`, at constants 1 and 2. -/
def convConstants : IR.Payload Float32 :=
  { const? := fun
      | 1 => some ⟨.value [2, 2, 2], Tensor.ofCoordFn fun (⟨o, _⟩, ⟨c, _⟩, ⟨t, _⟩, _) =>
          (convWeight [o, 2 * o + c, t]).toFloat32⟩
      | 2 => some ⟨.value [2], Tensor.from (#[0.5, -1] : Array Float32)⟩
      | _ => none }

/-- The convolution with two groups, stride two, padding one before and dilation two, on a batch
of two samples, on one sample without a batch axis and behind the leading axes `[1, 2]`, against
`convValue`. -/
def checkConv : IO Unit := do
  let x := Array.ofFn fun i : Fin 40 => convInput (i.val / 20) (i.val % 20 / 5) (i.val % 5)
  let expected := Array.ofFn fun i : Fin 8 => convValue (i.val / 4) (i.val % 4 / 2) (i.val % 2)
  let dims : Shape.ConvDims [2, 4, 5] [2, 2, 2] 1 := Shape.ConvDims.channelsFirst rfl
  let got ← runOutput (convGraph (Op.conv dims (fun _ => 2) (fun _ => 1) (fun _ => 0) (fun _ => 2)
    2 (lead := [2]) (by decide) rfl rfl (by decide))) convConstants #[← buffer [2, 4, 5] x] 3
  assertFloatArrayEq "graph: grouped dilated conv of a batch" got (FloatArray.mk expected)
  let dims : Shape.ConvDims [1, 4, 5] [2, 2, 2] 1 := Shape.ConvDims.channelsFirst rfl
  let got ← runOutput (convGraph (Op.conv dims (fun _ => 2) (fun _ => 1) (fun _ => 0) (fun _ => 2)
    2 (lead := []) (by decide) rfl rfl (by decide))) convConstants
    #[← buffer [4, 5] (x.extract 0 20)] 3
  assertFloatArrayEq "graph: conv without a batch axis" got (FloatArray.mk (expected.extract 0 4))
  let dims : Shape.ConvDims [2, 4, 5] [2, 2, 2] 1 := Shape.ConvDims.channelsFirst rfl
  let got ← runOutput (convGraph (Op.conv dims (fun _ => 2) (fun _ => 1) (fun _ => 0) (fun _ => 2)
    2 (lead := [1, 2]) (by decide) rfl rfl (by decide))) convConstants #[← buffer [1, 2, 4, 5] x] 3
  assertFloatArrayEq "graph: conv behind two leading axes" got (FloatArray.mk expected)

/-- The convolution entry on the tape with the packed kernel `(2, 2, 2)`, seeded with its own
value `g`: the kernel gradient `Σ g[n, o, p] * x[n, 2o + c, j]`, the bias gradient `Σ g[n, o, p]`
and the input gradient `Σ g[n, o, p] * w[o, c, t]`, over the positions `j = convSource p t`. -/
def checkConvPullback : IO Unit := do
  let x := Array.ofFn fun i : Fin 40 => convInput (i.val / 20) (i.val % 20 / 5) (i.val % 5)
  let packed := Array.ofFn fun i : Fin 8 =>
    convWeight [i.val / 4, 2 * (i.val / 4) + i.val % 4 / 2, i.val % 2]
  let (t, kernelId) := Tape.leaf .empty (← buffer [2, 2, 2] packed)
  let (t, biasId) := Tape.leaf t (← buffer [2] #[0.5, -1])
  let (t, inputId) := Tape.leaf t (← buffer [2, 4, 5] x)
  let dims : Shape.ConvDims [2, 4, 5] [2, 2, 2] 1 := Shape.ConvDims.channelsFirst rfl
  let (t, result) ← LibTorch.Tape.apply t "conv"
    (.conv dims (fun _ => 2) (fun _ => 1) (fun _ => 0) (fun _ => 2) 2 (Shape.size_vector _).symm
      (Shape.expandAxis_extent _ _).symm (Shape.conv_eq_expandAxis_batch _ _ _ _ _ _) (by decide))
    (kernelId, biasId, inputId, ()) (pure .float32)
  let (y, ()) ← IO.ofExcept result
  let some value := t.getValue? y | throw <| IO.userError "graph: no conv node"
  let g ← LibTorch.Buffer.toFloatArrayIO value.buffer
  let expected := Array.ofFn fun i : Fin 8 => convValue (i.val / 4) (i.val % 4 / 2) (i.val % 2)
  assertFloatArrayEq "tape: grouped dilated conv" g (FloatArray.mk expected)
  let grads ← IO.ofExcept (Tape.backwardDenseAll t y value)
  let read := fun (id : Nat) (what : String) => do
    let some v := grads[id]? | throw <| IO.userError s!"tape: no conv {what} gradient"
    LibTorch.Buffer.toFloatArrayIO v.buffer
  let cells := (List.range 2).flatMap fun n => (List.range 2).flatMap fun p =>
    (List.range 2).filterMap fun t => (convSource p t).map fun j => (n, p, t, j)
  let gAt := fun n o p => expected[n * 4 + o * 2 + p]!
  let dKernel := Array.ofFn fun i : Fin 8 =>
    let (o, c, t) := (i.val / 4, i.val % 4 / 2, i.val % 2)
    cells.foldl (fun acc (n, p, t', j) =>
      if t' = t then acc + gAt n o p * convInput n (2 * o + c) j else acc) 0
  let dBias := Array.ofFn fun o : Fin 2 =>
    (List.range 2).foldl (fun acc n =>
      (List.range 2).foldl (fun acc p => acc + gAt n o.val p) acc) 0
  let dInput := Array.ofFn fun i : Fin 40 =>
    let (n, c, j) := (i.val / 20, i.val % 20 / 5, i.val % 5)
    let o := c / 2
    cells.foldl (fun acc (n', p, t, j') =>
      if n' = n && j' = j then acc + gAt n o p * convWeight [o, c, t] else acc) 0
  assertFloatArrayEq "tape: conv kernel pullback" (← read kernelId "kernel") (FloatArray.mk dKernel)
  assertFloatArrayEq "tape: conv bias pullback" (← read biasId "bias") (FloatArray.mk dBias)
  assertFloatArrayEq "tape: conv input pullback" (← read inputId "input") (FloatArray.mk dInput)

/-- An input without entries whose padding makes the output nonempty. The windows read only padding
zeros, and their products with the infinite weight make both outputs NaN (zero times infinity). -/
def checkConvPaddedEmpty : IO Unit := do
  let inf : Float := 1 / 0
  let (t, kernelId) := Tape.leaf .empty (← buffer [1, 1, 1] #[inf])
  let (t, biasId) := Tape.leaf t (← buffer [1] #[0])
  let (t, inputId) := Tape.leaf t (← buffer [1, 1, 0] #[])
  let dims : Shape.ConvDims [1, 1, 0] [1, 1, 1] 1 := Shape.ConvDims.channelsFirst rfl
  let (t, result) ← LibTorch.Tape.apply t "conv"
    (.conv dims (fun _ => 1) (fun _ => 1) (fun _ => 1) (fun _ => 1) 1 (Shape.size_vector _).symm
      (Shape.expandAxis_extent _ _).symm (Shape.conv_eq_expandAxis_batch _ _ _ _ _ _) (by decide))
    (kernelId, biasId, inputId, ()) (pure .float32)
  let (y, ()) ← IO.ofExcept result
  let some value := t.getValue? y | throw <| IO.userError "tape: no padded empty conv node"
  let got ← LibTorch.Buffer.toFloatArrayIO value.buffer
  unless got.size == 2 && (got.get! 0).isNaN && (got.get! 1).isNaN do
    throw <| IO.userError s!"tape: a padded empty conv with an infinite weight gave {got}"

/-- The layer `op` (a convolution or a linear map) with weight `k`, a bias of `c` entries, input `s`
and output `y`, on the CPU tape by its rule and on the CUDA tape by its entry, with the weight `w`,
the bias `b` and the input `x` given as functions of the index: the CUDA value and its weight, bias
and input pullbacks for the cotangent of the value itself equal the CPU ones. The cases use small
integers, so every sum is exact in binary32 in any order. -/
def compareLayerOp (tag : String) {k s y : Shape} {c : Nat}
    (op : Op [.value k, .value [c], .value s] [.value y]) (w b x : List Nat → Float) :
    IO Unit := do
  let biasShape : Shape := [c]
  let wT : Tensor Float k := Tensor.ofCoordFn fun i => w (Shape.Coord.toList k i)
  let bT : Tensor Float biasShape := Tensor.ofCoordFn fun i => b (Shape.Coord.toList biasShape i)
  let xT : Tensor Float s := Tensor.ofCoordFn fun i => x (Shape.Coord.toList s i)
  let cpu : Result (Array (Array Float)) := do
    let t : Tape (Tape.Value Float) := .empty
    let (t, kId) := Tape.leaf (t := t) (.ofTensor wT)
    let (t, bId) := Tape.leaf (t := t) (.ofTensor bT)
    let (t, xId) := Tape.leaf (t := t) (.ofTensor xT)
    let (t, yId, ()) ← Tape.apply t tag op (kId, bId, xId, ())
    let some y := t.getValue? yId | throw "no CPU value"
    let grads ← Tape.backwardDenseAll t yId y
    let some dk := grads[kId]? | throw "no CPU weight gradient"
    let some db := grads[bId]? | throw "no CPU bias gradient"
    let some dx := grads[xId]? | throw "no CPU input gradient"
    pure (#[y, dk, db, dx].map fun v => Tensor.toArray v.toSomeTensor.tensor)
  let expected ← IO.ofExcept (cpu.mapError fun e => s!"{tag}: CPU rule: {e}")
  let upload := fun (sh : Shape) (t : FloatArray) => do
    pure ({ shape := sh, buffer := ← LibTorch.Buffer.ofFloatArrayIO t } :
      LibTorch.SomeBuffer)
  let leaf := Tape.leaf (V := LibTorch.SomeBuffer)
  let (t, kernelId) := leaf .empty (← upload k (FloatArray.mk (Tensor.toArray wT)))
  let (t, biasId) := leaf t (← upload biasShape (FloatArray.mk (Tensor.toArray bT)))
  let (t, inputId) := leaf t (← upload s (FloatArray.mk (Tensor.toArray xT)))
  let (t, result) ← LibTorch.Tape.apply t tag op (kernelId, biasId, inputId, ())
    (pure .float32)
  let (y, ()) ← IO.ofExcept result
  let some value := t.getValue? y | throw <| IO.userError s!"{tag}: no CUDA node"
  assertFloatArrayEq s!"{tag}: value" (← LibTorch.Buffer.toFloatArrayIO value.buffer)
    (FloatArray.mk expected[0]!)
  let grads ← IO.ofExcept (Tape.backwardDenseAll t y value)
  for (id, what, j) in [(kernelId, "weight", 1), (biasId, "bias", 2), (inputId, "input", 3)] do
    let some g := grads[id]? | throw <| IO.userError s!"{tag}: no {what} gradient"
    assertFloatArrayEq s!"{tag}: {what} pullback"
      (← LibTorch.Buffer.toFloatArrayIO g.buffer) (FloatArray.mk expected[j]!)

/-- `compareLayerOp` for `Op.conv` with batch axis `dims.input 0` alone (`lead` its extent). -/
def compareConv (tag : String) {s k : Shape} {r : Nat} (dims : Shape.ConvDims s k r)
    (stride padLow padHigh dilation : Fin r → Nat) (groups : Nat)
    (valid : dims.Valid stride (fun _ => 1) dilation groups 1) (w b x : List Nat → Float) :
    IO Unit :=
  compareLayerOp tag (Op.conv dims stride padLow padHigh dilation groups (Shape.size_vector _).symm
    (Shape.expandAxis_extent _ _).symm (Shape.conv_eq_expandAxis_batch _ _ _ _ _ _) valid) w b x

/-- A small integer of an index list, depending on every coordinate and on `salt`. -/
def mix (salt : Nat) (i : List Nat) : Float :=
  Float.ofNat ((i.foldl (fun acc j => acc * 5 + j) salt) % 7) - 3

/-- Rank-2 and rank-3 convolutions with different extents, strides, paddings and dilations per
axis (two groups of two output channels in rank 2), and the symmetric one-sample convolution the
eager API records, each against the CPU rule. -/
def checkConvAgainstRule : IO Unit := do
  let dims2 : Shape.ConvDims [2, 4, 5, 4] [4, 2, 2, 3] 2 := Shape.ConvDims.channelsFirst rfl
  compareConv "conv rank 2" dims2 (fun j => [2, 1].getD j.val 1) (fun j => [1, 0].getD j.val 0)
    (fun j => [0, 2].getD j.val 0) (fun j => [1, 2].getD j.val 1) 2 (by decide) (mix 1) (mix 2)
    (mix 3)
  let dims3 : Shape.ConvDims [2, 2, 3, 4, 3] [2, 2, 2, 1, 2] 3 := Shape.ConvDims.channelsFirst rfl
  compareConv "conv rank 3" dims3 (fun j => [1, 2, 1].getD j.val 1)
    (fun j => [0, 1, 1].getD j.val 0) (fun j => [1, 0, 0].getD j.val 0)
    (fun j => [2, 1, 1].getD j.val 1) 1 (by decide) (mix 4) (mix 5) (mix 6)
  let dims : Shape.ConvDims [1, 2, 4, 4] [3, 2, 3, 3] 2 := Shape.ConvDims.channelsFirst rfl
  compareConv "conv one sample, symmetric" dims (fun _ => 1) (fun _ => 1) (fun _ => 1)
    (fun _ => 1) 1 (by decide) (mix 7) (mix 8) (mix 9)

/-- `nn.functional.conv` without a prefix and behind `[2, 3]` (one group, dilation `(1, 2)`, padding
`(1, 1)` before and `(0, 1)` after) on a CPU session and on a CUDA session, which records it as one
`Op.conv` node at the prefix: the view of its input at one batch axis, the convolution and the view
of its output, in one transaction. The value and the kernel, bias and input gradients for the
cotangent of the value itself are equal. -/
def checkEagerConv : IO Unit := do
  let window : Shape.Window 2 :=
    { kernel := ![3, 2], stride := ![1, 2], padLow := ![1, 1], padHigh := ![0, 1],
      dilation := ![1, 2] }
  let inSpatial : Tensor Nat [2] := Tensor.from (#[4, 5] : Array Nat)
  let run := fun (lead : Shape) (device : Backend.Device) => do
    let session ← Session.create (α := Float) { backend := .maintained device }
    let w ← session.input (Tensor.ofCoordFn (s := 3 :: 2 :: List.ofFn window.kernel)
      fun i => mix 10 (Shape.Coord.toList _ i)) (requiresGrad := true)
    let b ← session.input (Tensor.ofCoordFn (s := [3]) fun i => mix 11 (Shape.Coord.toList _ i))
      (requiresGrad := true)
    let x ← session.input (Tensor.ofCoordFn (s := lead ++ (2 :: Tensor.to inSpatial (List Nat)))
      fun i => mix 12 (Shape.Coord.toList _ i)) (requiresGrad := true)
    let y ← (nn.functional.conv (m := SessionM Float) (α := Float) (leadingShape := lead)
      (inSpatial := inSpatial) window x w (some b) 1 (by decide)).run session
    let value ← session.getValue y
    let grads ← session.backwardDenseAll y value
    pure #[Tensor.toArray value,
      Tensor.toArray (← Session.grad grads w),
      Tensor.toArray (← Session.grad grads b),
      Tensor.toArray (← Session.grad grads x)]
  for lead in [[], [2, 3]] do
    let cpu ← run lead .cpu
    let cuda ← run lead .cuda
    for (what, j) in [("value", 0), ("kernel pullback", 1), ("bias pullback", 2),
        ("input pullback", 3)] do
      assertFloatArrayEq s!"eager conv behind {lead}: {what}" (FloatArray.mk cuda[j]!)
        (FloatArray.mk cpu[j]!)

/-- `nn.functional.convTranspose` from two channels to three (window `3 × 2`, stride `(1, 2)`,
padding `(1, 0)`) on `4 × 5` inputs without a prefix, behind `[2, 3]` and behind `[2, 0]`, on a CPU
session and on a CUDA session, which records it as one `Op.convTranspose` node whose batch axis is
the prefix and runs the batch in one native call. The value and the kernel, bias and input
gradients for the cotangent of the value itself are equal bit for bit: the entries are small
integers, so every sum is exact, and without samples the kernel and bias gradients are `+0`. The
same holds behind `[2, 3]` with the output padding `(0, 1)`, and for a second geometry with every
attribute the native call takes: four input channels in two groups to six output channels, window
`3 × 2`, stride `(2, 1)`, padding `(2, 0)` before and `(1, 1)` after, dilation `(1, 2)` and output
padding `(1, 0)`, behind `[]` and `[2, 3]`. -/
def checkEagerConvTranspose : IO Unit := do
  let window : Shape.Window 2 := { kernel := ![3, 2], stride := ![1, 2], padLow := ![1, 0] }
  let inSpatial : Tensor Nat [2] := Tensor.from (#[4, 5] : Array Nat)
  let run := fun (lead : Shape) (outputPadding : Fin 2 → Nat) (device : Backend.Device) => do
    let session ← Session.create (α := Float) { backend := .maintained device }
    let w ← session.input (Tensor.ofCoordFn (s := 2 :: 3 :: List.ofFn window.kernel)
      fun i => mix 13 (Shape.Coord.toList _ i)) (requiresGrad := true)
    let b ← session.input (Tensor.ofCoordFn (s := [3]) fun i => mix 14 (Shape.Coord.toList _ i))
      (requiresGrad := true)
    let x ← session.input (Tensor.ofCoordFn (s := lead ++ (2 :: Tensor.to inSpatial (List Nat)))
      fun i => mix 15 (Shape.Coord.toList _ i)) (requiresGrad := true)
    let y ← (nn.functional.convTranspose (m := SessionM Float) (α := Float)
      (leadingShape := lead) (inSpatial := inSpatial) window x w (some b)
      (outputPadding := outputPadding)).run session
    let value ← session.getValue y
    let grads ← session.backwardDenseAll y value
    pure #[Tensor.toArray value,
      Tensor.toArray (← Session.grad grads w),
      Tensor.toArray (← Session.grad grads b),
      Tensor.toArray (← Session.grad grads x)]
  for lead in [[], [2, 3], [2, 0]] do
    let cpu ← run lead (fun _ => 0) .cpu
    let cuda ← run lead (fun _ => 0) .cuda
    for (what, j) in [("value", 0), ("kernel pullback", 1), ("bias pullback", 2),
        ("input pullback", 3)] do
      assertFloatArrayEq s!"eager transposed conv behind {lead}: {what}"
        (FloatArray.mk cuda[j]!) (FloatArray.mk cpu[j]!)
  let padded : Fin 2 → Nat := ![0, 1]
  let cpu ← run [2, 3] padded .cpu
  let cuda ← run [2, 3] padded .cuda
  for (what, j) in [("value", 0), ("kernel pullback", 1), ("bias pullback", 2),
      ("input pullback", 3)] do
    assertFloatArrayEq s!"eager transposed conv with output padding: {what}"
      (FloatArray.mk cuda[j]!) (FloatArray.mk cpu[j]!)
  let general : Shape.Window 2 :=
    { kernel := ![3, 2], stride := ![2, 1], padLow := ![2, 0], padHigh := ![1, 1],
      dilation := ![1, 2] }
  let runGeneral := fun (lead : Shape) (device : Backend.Device) => do
    let session ← Session.create (α := Float) { backend := .maintained device }
    let w ← session.input (Tensor.ofCoordFn (s := 4 :: 3 :: List.ofFn general.kernel)
      fun i => mix 16 (Shape.Coord.toList _ i)) (requiresGrad := true)
    let b ← session.input (Tensor.ofCoordFn (s := [6]) fun i => mix 17 (Shape.Coord.toList _ i))
      (requiresGrad := true)
    let x ← session.input (Tensor.ofCoordFn (s := lead ++ (4 :: Tensor.to inSpatial (List Nat)))
      fun i => mix 18 (Shape.Coord.toList _ i)) (requiresGrad := true)
    let y ← (nn.functional.convTranspose (m := SessionM Float) (α := Float)
      (leadingShape := lead) (inSpatial := inSpatial) general x w (some b) (groups := 2)
      (outputPadding := ![1, 0])).run session
    let value ← session.getValue y
    let grads ← session.backwardDenseAll y value
    pure #[Tensor.toArray value,
      Tensor.toArray (← Session.grad grads w),
      Tensor.toArray (← Session.grad grads b),
      Tensor.toArray (← Session.grad grads x)]
  for lead in [[], [2, 3]] do
    let cpu ← runGeneral lead .cpu
    let cuda ← runGeneral lead .cuda
    for (what, j) in [("value", 0), ("kernel pullback", 1), ("bias pullback", 2),
        ("input pullback", 3)] do
      assertFloatArrayEq s!"eager grouped, dilated, padded transposed conv behind {lead}: {what}"
        (FloatArray.mk cuda[j]!) (FloatArray.mk cpu[j]!)

/-- `nn.functional.pool` at `.max` and at `.avg true`, and `smoothMaxPool` (at `temp = 4`), windows
`3 × 2`, stride `(2, 1)` and padding `(1, 0)`, on two `4 × 5` channels without a prefix, behind
`[2, 3]` and behind `[2, 0]`, on a CPU session and on a CUDA session, which records each as one
pooling node with the unit window along the prefix and the channel axis. The values and the input
gradients for the cotangent of the value itself are equal: bit for bit for the maximum, whose inputs
are distinct multiples of `2^-8`, so that its gradient sums are exact, and within `10^-12`, absolute
or relative, for the others. -/
def checkEagerPools : IO Unit := do
  let window : Shape.Window 2 := { kernel := ![3, 2], stride := ![2, 1], padLow := ![1, 0] }
  let inSpatial : Tensor Nat [2] := Tensor.from (#[4, 5] : Array Nat)
  let run := fun (lead : Shape) (pool : Nat) (device : Backend.Device) => do
    let session ← Session.create (α := Float) { backend := .maintained device }
    -- Distinct multiples of `2^-8`: the index fold is below the prime `4001`.
    let x ← session.input (Tensor.ofCoordFn (s := lead ++ (2 :: Tensor.to inSpatial (List Nat)))
      fun i => Float.ofNat (((Shape.Coord.toList _ i).foldl (fun acc j => acc * 7 + j) 0 * 1237) %
        4001) / 256 - 8)
      (requiresGrad := true)
    let y ← (match pool with
      | 0 => nn.functional.pool (m := SessionM Float) (α := Float) (leadingShape := lead)
          (inSpatial := inSpatial) .max window x
      | 1 => nn.functional.pool (m := SessionM Float) (α := Float) (leadingShape := lead)
          (inSpatial := inSpatial) (.avg true) window x
      | _ => nn.functional.smoothMaxPool (m := SessionM Float) (α := Float)
          (leadingShape := lead) (inSpatial := inSpatial) window x 4).run session
    let value ← session.getValue y
    let grads ← session.backwardDenseAll y value
    pure #[Tensor.toArray value, Tensor.toArray (← Session.grad grads x)]
  for lead in [[], [2, 3], [2, 0]] do
    for (name, pool) in [("max", 0), ("average", 1), ("smooth max", 2)] do
      let cpu ← run lead pool .cpu
      let cuda ← run lead pool .cuda
      for (what, j) in [("value", 0), ("input pullback", 1)] do
        let label := s!"eager {name} pooling behind {lead}: {what}"
        if pool == 0 then
          assertFloatArrayEq label (FloatArray.mk cuda[j]!) (FloatArray.mk cpu[j]!)
        else
          unless cuda[j]!.size == cpu[j]!.size &&
              (cuda[j]!.zip cpu[j]!).all fun (a, e) => Harness.isClose a e 1e-12 1e-12 do
            throw <| IO.userError s!"{label}: {cuda[j]!} against the CPU's {cpu[j]!}"

/-- Strides of `2^32` along axes of one window or of one input entry and dilations of `2^32` along
kernel axes of one cell, which the CUDA entries clamp before their native calls (`windowed`,
`transposedWindowed`): `nn.functional.conv`, `nn.functional.convTranspose` with output padding `1`,
and max and average pools in floor and ceil mode, on a CPU session and on a CUDA session, values and
pullbacks equal: no entry refuses them ("dimension does not fit in UInt32"). -/
def checkWideAttributes : IO Unit := do
  let wide := 2 ^ 32
  let window : Shape.Window 2 := { kernel := ![3, 1], stride := ![wide, 1], dilation := ![1, wide] }
  let inSpatial : Tensor Nat [2] := Tensor.from (#[4, 5] : Array Nat)
  let same := fun (label : String) (cpu cuda : Array (Array Float)) => do
    for (what, j) in [("value", 0), ("input pullback", 1)] do
      unless cuda[j]!.size == cpu[j]!.size &&
          (cuda[j]!.zip cpu[j]!).all fun (a, e) => Harness.isClose a e 1e-12 1e-12 do
        throw <| IO.userError s!"{label}: {what}: CUDA {cuda[j]!} against the CPU's {cpu[j]!}"
  let conv := fun (device : Backend.Device) => do
    let session ← Session.create (α := Float) { backend := .maintained device }
    let w ← session.input (Tensor.ofCoordFn (s := 3 :: 2 :: List.ofFn window.kernel)
      fun i => mix 60 (Shape.Coord.toList _ i)) (requiresGrad := true)
    let x ← session.input (Tensor.ofCoordFn (s := [] ++ (2 :: Tensor.to inSpatial (List Nat)))
      fun i => mix 61 (Shape.Coord.toList _ i)) (requiresGrad := true)
    let y ← (nn.functional.conv (m := SessionM Float) (α := Float) (leadingShape := [])
      (inSpatial := inSpatial) window x w none 1 (by decide)).run session
    let value ← session.getValue y
    let grads ← session.backwardDenseAll y value
    pure #[Tensor.toArray value, Tensor.toArray (← Session.grad grads x)]
  same "conv with stride 2^32 and dilation 2^32" (← conv .cpu) (← conv .cuda)
  let transposed : Shape.Window 2 :=
    { kernel := ![2, 1], stride := ![wide, 1], dilation := ![1, wide] }
  let single : Tensor Nat [2] := Tensor.from (#[1, 5] : Array Nat)
  let convT := fun (device : Backend.Device) => do
    let session ← Session.create (α := Float) { backend := .maintained device }
    let w ← session.input (Tensor.ofCoordFn (s := 2 :: 3 :: List.ofFn transposed.kernel)
      fun i => mix 62 (Shape.Coord.toList _ i)) (requiresGrad := true)
    let x ← session.input (Tensor.ofCoordFn (s := [] ++ (2 :: Tensor.to single (List Nat)))
      fun i => mix 63 (Shape.Coord.toList _ i)) (requiresGrad := true)
    let y ← (nn.functional.convTranspose (m := SessionM Float) (α := Float) (leadingShape := [])
      (inSpatial := single) transposed x w (outputPadding := ![1, 0])).run session
    let value ← session.getValue y
    let grads ← session.backwardDenseAll y value
    pure #[Tensor.toArray value, Tensor.toArray (← Session.grad grads x)]
  same "transposed conv with stride 2^32 and dilation 2^32" (← convT .cpu) (← convT .cuda)
  for ceilMode in [false, true] do
    for (name, op) in [("max", Tensor.PoolOp.max), ("average", Tensor.PoolOp.avg true)] do
      let pool := fun (device : Backend.Device) => do
        let session ← Session.create (α := Float) { backend := .maintained device }
        let x ← session.input (Tensor.ofCoordFn (s := [] ++ (2 :: Tensor.to inSpatial (List Nat)))
          fun i => mix 64 (Shape.Coord.toList _ i)) (requiresGrad := true)
        let y ← (nn.functional.pool (m := SessionM Float) (α := Float) (leadingShape := [])
          (inSpatial := inSpatial) op window x ceilMode).run session
        let value ← session.getValue y
        let grads ← session.backwardDenseAll y value
        pure #[Tensor.toArray value, Tensor.toArray (← Session.grad grads x)]
      same s!"{name} pool with stride 2^32 and dilation 2^32, ceil mode {ceilMode}"
        (← pool .cpu) (← pool .cuda)

/-- `nn.functional.linear` behind `[2, 3]`, with a bias and without one, on a CPU session and on a
CUDA session, which records it as one `Op.linear` node at that prefix. The values and the weight,
input and bias gradients for the cotangent of the value itself are equal. -/
def checkEagerLinear : IO Unit := do
  let run := fun (device : Backend.Device) (withBias : Bool) => do
    let session ← Session.create (α := Float) { backend := .maintained device }
    let w ← session.input (Tensor.ofCoordFn (s := [3, 4]) fun i => mix 54 (Shape.Coord.toList _ i))
      (requiresGrad := true)
    let b ← session.input (Tensor.ofCoordFn (s := [3]) fun i => mix 55 (Shape.Coord.toList _ i))
      (requiresGrad := true)
    let x ← session.input (Tensor.ofCoordFn (s := [2, 3, 4]) fun i =>
      mix 56 (Shape.Coord.toList _ i)) (requiresGrad := true)
    let y ← (nn.functional.linear (m := SessionM Float) (α := Float) (leadingShape := [2, 3]) x w
      (if withBias then some b else none)).run session
    let value ← session.getValue y
    let grads ← session.backwardDenseAll y value
    let mut out := #[Tensor.toArray value, Tensor.toArray (← Session.grad grads w),
      Tensor.toArray (← Session.grad grads x)]
    if withBias then
      out := out.push (Tensor.toArray (← Session.grad grads b))
    pure out
  for withBias in [true, false] do
    let cpu ← run .cpu withBias
    let cuda ← run .cuda withBias
    for (what, j) in [("value", 0), ("weight gradient", 1), ("input gradient", 2),
        ("bias gradient", 3)].take cpu.size do
      assertFloatArrayEq s!"eager linear (bias {withBias}): {what}" (FloatArray.mk cuda[j]!)
        (FloatArray.mk cpu[j]!)

/-- Metadata the typed entry never sends, at the native boundary: a kernel claiming `2^32 - 1`
input channels per group of `2^32 - 1` groups over an input without channels is an IO error. -/
def checkConvMalformed : IO Unit := do
  let empty ← LibTorch.Buffer.ofFloatArrayIO (FloatArray.mk #[])
  try
    let _ ← LibTorch.Buffer.conv empty empty empty #[1, 0, 1] #[0, 4294967295, 1]
      #[1] #[0] #[0] #[1] 4294967295
    throw <| IO.userError "native conv: malformed channel groups were accepted"
  catch e =>
    unless (e.toString.splitOn "invalid channel groups").length > 1 do
      throw <| IO.userError s!"native conv: unexpected error for malformed groups: {e}"

/-- Running mean of the three channels along axis 1. -/
def runningMean : Array Float := #[1, -1, 0]
/-- Scale of the three channels. -/
def bnGamma : Array Float := #[2, 1, 3]
/-- Bias of the three channels. -/
def bnBeta : Array Float := #[0.5, 0, -1]
/-- The denominators `√(var + 1)` of the three channels, with epsilon `1` and the running variance
`3, 0, 15`, so every quotient is exact. -/
def bnDenominator : Array Float := #[2, 1, 4]

/-- Batch normalization of `[2, 3]` along axis 1 with these running statistics and epsilon `1`,
in a graph and on the tape, against the hand-computed value and input, scale and bias pullbacks.
A NaN running variance, and one below `-1`, give NaN in their channels and leave the other channel
unchanged. Running statistics that are tape nodes, as a layer's buffers are, give the same value
with no byte downloaded, and so does the Huber loss of a target that is a tape node. -/
def checkBatchNormRunning : IO Unit := do
  let x : Array Float := #[3, 4, 8, -1, -3, -4]
  let normalized := Array.ofFn fun i : Fin 6 =>
    (x[i.val]! - runningMean[i.val % 3]!) / bnDenominator[i.val % 3]!
  let expected := Array.ofFn fun i : Fin 6 =>
    normalized[i.val]! * bnGamma[i.val % 3]! + bnBeta[i.val % 3]!
  let payload : IR.Payload Float32 :=
    { const? := fun
        | 1 => some ⟨.value [3], Tensor.from (#[2, 1, 3] : Array Float32)⟩
        | 2 => some ⟨.value [3], Tensor.from (#[0.5, 0, -1] : Array Float32)⟩
        | 3 => some ⟨.frozen [3], Tensor.from (#[1, -1, 0] : Array Float32)⟩
        | 4 => some ⟨.frozen [3], Tensor.from (#[3, 0, 15] : Array Float32)⟩
        | 5 => some ⟨.frozen [], Tensor.scalar 1⟩
        | _ => none }
  let (b, r) := ({} : IR.Graph.Builder).input 0 (.value [2, 3])
  let (b, gamma) := b.const (.value [3])
  let (b, beta) := b.const (.value [3])
  let (b, mean) := b.const (.frozen [3])
  let (b, var) := b.const (.frozen [3])
  let (b, eps) := b.const (.frozen [])
  let (b, ys) := b.op (Op.batchNormRunning (s := [2, 3]) ⟨1, by decide⟩)
    [r, gamma, beta, mean, var, eps]
  let source ← buffer [2, 3] x
  let got ← runOutput (b.build ys.toArray) payload #[source] 6
  assertFloatArrayEq "graph: batch_norm with running statistics" got (FloatArray.mk expected)
  let (t, xId) := Tape.leaf .empty source
  let (t, gammaId) := Tape.leaf t (← buffer [3] bnGamma)
  let (t, betaId) := Tape.leaf t (← buffer [3] bnBeta)
  let (t, result) ← LibTorch.Tape.apply t "batch_norm"
    (.batchNormRunning (s := [2, 3]) ⟨1, by decide⟩)
    (xId, gammaId, betaId, .data (Tensor.from (#[1, -1, 0] : Array Float) : Tensor Float [3]),
      .data (Tensor.from (#[3, 0, 15] : Array Float) : Tensor Float [3]),
      .data (Tensor.scalar 1), ())
    (pure .float32)
  let (y, ()) ← IO.ofExcept result
  let some value := t.getValue? y | throw <| IO.userError "tape: no batch_norm node"
  assertFloatArrayEq "tape: batch_norm with running statistics"
    (← LibTorch.Buffer.toFloatArrayIO value.buffer) (FloatArray.mk expected)
  let grads ← IO.ofExcept (Tape.backwardDenseAll t y value)
  let read := fun (id : Nat) (what : String) => do
    let some v := grads[id]? | throw <| IO.userError s!"tape: no batch_norm {what} gradient"
    LibTorch.Buffer.toFloatArrayIO v.buffer
  let dx := Array.ofFn fun i : Fin 6 =>
    expected[i.val]! * bnGamma[i.val % 3]! / bnDenominator[i.val % 3]!
  let dGamma := Array.ofFn fun c : Fin 3 =>
    expected[c.val]! * normalized[c.val]! + expected[3 + c.val]! * normalized[3 + c.val]!
  let dBeta := Array.ofFn fun c : Fin 3 => expected[c.val]! + expected[3 + c.val]!
  assertFloatArrayEq "tape: batch_norm input pullback" (← read xId "input") (FloatArray.mk dx)
  assertFloatArrayEq "tape: batch_norm scale pullback" (← read gammaId "scale")
    (FloatArray.mk dGamma)
  assertFloatArrayEq "tape: batch_norm bias pullback" (← read betaId "bias") (FloatArray.mk dBeta)
  -- The root of a NaN and of `-5 + 1` is NaN.
  let (t, result) ← LibTorch.Tape.apply t "batch_norm"
    (.batchNormRunning (s := [2, 3]) ⟨1, by decide⟩)
    (xId, gammaId, betaId, .data (Tensor.from (#[1, -1, 0] : Array Float) : Tensor Float [3]),
      .data (Tensor.from (#[0 / 0, -5, 15] : Array Float) : Tensor Float [3]),
      .data (Tensor.scalar 1), ())
    (pure .float32)
  let (y, ()) ← IO.ofExcept result
  let some value := t.getValue? y | throw <| IO.userError "tape: no NaN batch_norm node"
  let got ← LibTorch.Buffer.toFloatArrayIO value.buffer
  unless [0, 1, 3, 4].all (fun i => (got.get! i).isNaN) &&
      [2, 5].all (fun i => got.get! i == expected[i]!) do
    throw <| IO.userError s!"tape: a NaN running variance gave {got}"
  -- The statistics as tape nodes are read on the device.
  let (t, meanId) := Tape.leaf t (← buffer [3] runningMean)
  let (t, varId) := Tape.leaf t (← buffer [3] #[3, 0, 15])
  let downloaded ← LibTorch.nativeCounter .downloadBytes
  let (t, result) ← LibTorch.Tape.apply t "batch_norm"
    (.batchNormRunning (s := [2, 3]) ⟨1, by decide⟩)
    (xId, gammaId, betaId, .ref meanId, .ref varId, .data (Tensor.scalar 1), ()) (pure .float32)
  let downloads := (← LibTorch.nativeCounter .downloadBytes) - downloaded
  let (y, ()) ← IO.ofExcept result
  let some value := t.getValue? y | throw <| IO.userError "tape: no batch_norm node"
  assertFloatArrayEq "tape: batch_norm with running statistics on the tape"
    (← LibTorch.Buffer.toFloatArrayIO value.buffer) (FloatArray.mk expected)
  unless downloads == 0 do
    throw <| IO.userError s!"tape: batch_norm read its running statistics on the host \
      ({downloads} bytes)"
  -- The Huber loss of a target node, against the same target as host data.
  -- The bytes the entry itself downloads, and the loss read afterwards.
  let huber := fun (t : Tape LibTorch.SomeBuffer)
      (target : Port.FrozenArg (fun _ => Nat) (Tensor Float ·) [3]) => do
    let downloaded ← LibTorch.nativeCounter .downloadBytes
    let (t, result) ← LibTorch.Tape.apply t "huber" (.huberLoss (s := [3]) .mean)
      (gammaId, target, .data (Tensor.scalar 1), ()) (pure .float32)
    let downloads := (← LibTorch.nativeCounter .downloadBytes) - downloaded
    let (y, ()) ← IO.ofExcept result
    let some value := t.getValue? y | throw <| IO.userError "tape: no huber node"
    pure (t, ← LibTorch.Buffer.toFloatArrayIO value.buffer, downloads)
  let (t, onHost, _) ←
    huber t (.data (Tensor.from (#[1, -1, 0] : Array Float) : Tensor Float [3]))
  let (_, onDevice, downloads) ← huber t (.ref meanId)
  unless onDevice.data == onHost.data && downloads == 0 do
    throw <| IO.userError s!"tape: the Huber loss of a target node gives {onDevice} with \
      {downloads} bytes downloaded, against {onHost}"

/-- Batch normalization with batch statistics along `dim`, on the CPU tape by the rule of
`Op.batchNorm` and on the CUDA tape by its entry, one node that normalizes the channels along
`dim` in place (`Buffer.batchNormRows`, and `Buffer.batchNormRescaled` for the rows that take the
rescaled steps): the value and the input, scale and bias pullbacks for the cotangent of the value
itself are equal. Channel `k` has its entries at `1 + k ∓ 2 ^ (k % 2)` by the parity of the other
coordinates, half of them on each side when some other extent is even, times `magnitude k` (one by
default). With a power-of-two count per channel and epsilon `0`, every result is exact in
binary32. Returns the host reads (`LibTorch.NativeCounter.hostReads`) of the CUDA node's forward
and backward. -/
def compareBatchNorm {s : Shape} (dim : Fin s.rank) (magnitude : Nat → Float := fun _ => 1) :
    IO Nat := do
  let tag := s!"batch_norm along axis {dim.val} of {s}"
  let c := s.extent dim
  let op := Op.batchNorm dim
  let xT : Tensor Float s := Tensor.ofCoordFn fun i =>
    let cs := Shape.Coord.toList s i
    let k := cs[dim.val]!
    let side : Float := if (cs.foldl (· + ·) 0 - k) % 2 = 0 then -1 else 1
    magnitude k * (Float.ofNat (1 + k) + side * Float.ofNat (2 ^ (k % 2)))
  let gammaT : Tensor Float [c] :=
    Tensor.ofCoordFn fun i => Float.ofNat ((Shape.Coord.toList [c] i)[0]! % 3 + 1)
  let betaT : Tensor Float [c] :=
    Tensor.ofCoordFn fun i => Float.ofNat (Shape.Coord.toList [c] i)[0]! - 1
  let cpu : Result (Array (Array Float)) := do
    let t : Tape (Tape.Value Float) := .empty
    let (t, xId) := Tape.leaf (t := t) (.ofTensor xT)
    let (t, gammaId) := Tape.leaf (t := t) (.ofTensor gammaT)
    let (t, betaId) := Tape.leaf (t := t) (.ofTensor betaT)
    let (t, yId, ()) ← Tape.apply t "batch_norm" op
      (xId, gammaId, betaId, .data (Tensor.scalar 0), ())
    let some y := t.getValue? yId | throw "no CPU batch_norm value"
    let grads ← Tape.backwardDenseAll t yId y
    let some dx := grads[xId]? | throw "no CPU input gradient"
    let some dGamma := grads[gammaId]? | throw "no CPU scale gradient"
    let some dBeta := grads[betaId]? | throw "no CPU bias gradient"
    pure (#[y, dx, dGamma, dBeta].map fun v => Tensor.toArray v.toSomeTensor.tensor)
  let expected ← IO.ofExcept (cpu.mapError fun e => s!"{tag}: CPU rule: {e}")
  let (t, xId) := Tape.leaf .empty (← buffer s (Tensor.toArray xT))
  let (t, gammaId) := Tape.leaf t (← buffer [c] (Tensor.toArray gammaT))
  let (t, betaId) := Tape.leaf t (← buffer [c] (Tensor.toArray betaT))
  let before ← LibTorch.nativeCounter .hostReads
  let (t, result) ← LibTorch.Tape.apply t "batch_norm" op
    (xId, gammaId, betaId, .data (Tensor.scalar 0), ()) (pure .float32)
  let (y, ()) ← IO.ofExcept result
  let some value := t.getValue? y | throw <| IO.userError s!"{tag}: no CUDA node"
  let grads ← IO.ofExcept (Tape.backwardDenseAll t y value)
  let reads := (← LibTorch.nativeCounter .hostReads) - before
  assertFloatArrayEq s!"{tag}: value" (← LibTorch.Buffer.toFloatArrayIO value.buffer)
    (FloatArray.mk expected[0]!)
  for (id, what, j) in [(xId, "input", 1), (gammaId, "scale", 2), (betaId, "bias", 3)] do
    let some g := grads[id]? | throw <| IO.userError s!"{tag}: no {what} gradient"
    assertFloatArrayEq s!"{tag}: {what} pullback"
      (← LibTorch.Buffer.toFloatArrayIO g.buffer) (FloatArray.mk expected[j]!)
  pure reads

/-- `compareBatchNorm` along each axis of `[2, 4, 2]`; and along axis 1 of `[2, 2, 4]` with
channel 0 at `2^125` times the default entries, whose channel sum overflows binary32, so its rows
take the rescaled steps: every value and pullback is the CPU rule's, and no call reads the device
on the host (before, each training-mode forward read one range flag). -/
def checkBatchNormAxes : IO Unit := do
  let mut reads := 0
  reads := reads + (← compareBatchNorm (s := [2, 4, 2]) ⟨0, by decide⟩)
  reads := reads + (← compareBatchNorm (s := [2, 4, 2]) ⟨1, by decide⟩)
  reads := reads + (← compareBatchNorm (s := [2, 4, 2]) ⟨2, by decide⟩)
  reads := reads + (← compareBatchNorm (s := [2, 2, 4]) ⟨1, by decide⟩
    (magnitude := fun k => if k == 0 then Float.scaleB 1 125 else 1))
  unless reads == 0 do
    throw <| IO.userError s!"batch_norm read the device {reads} times on the host"

/-- `detach` returns its parent's values in a graph, and on the tape its node borrows the parent's
buffer and needs no gradient. -/
def checkDetach : IO Unit := do
  let x : Array Float := #[1.5, -2, 0]
  let (b, r) := ({} : IR.Graph.Builder).input 0 (.value [3])
  let (b, ys) := b.op (Op.detach (s := [3])) [r]
  let got ← runOutput (b.build ys.toArray) {} #[← buffer [3] x] 1
  assertFloatArrayEq "graph: detach" got (FloatArray.mk x)
  let (t, xId) := Tape.leaf .empty (← buffer [3] x)
  let (t, result) ← LibTorch.Tape.apply t "detach" (.detach (s := [3])) (xId, ())
    (pure .float32)
  let (y, ()) ← IO.ofExcept result
  let some node := t.getNode? y | throw <| IO.userError "tape: no detach node"
  unless !node.requiresGrad && !node.ownsValue && node.parents == #[xId] do
    throw <| IO.userError "tape: the detach node owns its value or needs a gradient"
  assertFloatArrayEq "tape: detach"
    (← LibTorch.Buffer.toFloatArrayIO node.value.buffer) (FloatArray.mk x)
  -- `x + detach x` with `x` requiring a gradient: only the first use contributes, `dx = 1`.
  let (t, xId) := Tape.leaf .empty (← buffer [3] x)
  let (t, result) ← LibTorch.Tape.apply t "detach" (.detach (s := [3])) (xId, ())
    (pure .float32)
  let (d, ()) ← IO.ofExcept result
  let (t, result) ← LibTorch.Tape.apply t "add" (.add (s := [3])) (xId, d, ())
    (pure .float32)
  let (z, ()) ← IO.ofExcept result
  let grads ← IO.ofExcept
    (Tape.backwardDenseAll t z (← buffer [3] #[1, 1, 1]))
  let some dx := grads[xId]? | throw <| IO.userError "tape: no gradient through x + detach x"
  assertFloatArrayEq "tape: x + detach x"
    (← LibTorch.Buffer.toFloatArrayIO dx.buffer) (FloatArray.mk #[1, 1, 1])

/-- `straightThrough` of an encoder output with infinite and NaN entries and of selected values
with a negative zero, the least subnormal and a NaN. In a graph and on the tape the output is the
selected values bit for bit. On the tape the node borrows the selected buffer and needs a gradient
where the encoder output does, and its pullback sends a copy of the seed to the encoder output
alone. -/
def checkStraightThrough : IO Unit := do
  let encoded : Array Float := #[1 / 0, 1, 0 / 0, 3]
  let selected : Array Float := #[-0.0, Float.scaleB 1 (-149), 5, 0 / 0]
  let selectedBuffer ← buffer [4] selected
  let selectedWords := (← LibTorch.Buffer.toFloatArrayIO selectedBuffer.buffer).data
  let (b, e) := ({} : IR.Graph.Builder).input 0 (.value [4])
  let (b, x) := b.input 1 (.value [4])
  let (b, ys) := b.op (Op.straightThrough (s := [4])) [e, x]
  let got ← runOutput (b.build ys.toArray) {} #[← buffer [4] encoded, selectedBuffer] 2
  unless Harness.isBitwiseEqual got.data selectedWords do
    throw <| IO.userError s!"graph: straightThrough gave {got}, expected {selectedWords}"
  let (t, eId) := Tape.leaf .empty (← buffer [4] encoded)
  let (t, xId) := Tape.leaf t selectedBuffer (requiresGrad := false)
  let (t, result) ← LibTorch.Tape.apply t "straightThrough" (.straightThrough (s := [4]))
    (eId, xId, ()) (pure .float32)
  let (y, ()) ← IO.ofExcept result
  let some node := t.getNode? y | throw <| IO.userError "tape: no straightThrough node"
  unless node.requiresGrad && !node.ownsValue && node.parents == #[eId, xId] &&
      (← sameWords node.value.buffer selectedBuffer.buffer) do
    throw <| IO.userError "tape: the straightThrough node is not the borrowed selected buffer"
  let seed ← buffer [4] #[1, -2, 0.5, 0 / 0]
  let grads ← IO.ofExcept (Tape.backwardDense t y seed)
  let some de := grads[eId]?.join | throw <| IO.userError "tape: no straightThrough pullback"
  unless (← sameWords de.buffer seed.buffer) && (grads[xId]?.join).isNone do
    throw <| IO.userError "tape: the straightThrough pullback is not the seed to the encoder alone"

/-- Max pooling of `[1, 2, 2, 2, 2]` with the unit window on every axis, and the sort along its
first axis after it, which has no CUDA entry. -/
def pooledSort : Except String IR.Graph :=
  let (b, r) := ({} : IR.Graph.Builder).input 0 (.value [1, 2, 2, 2, 2])
  let (b, ys) := b.op (Op.pool (s := [1, 2, 2, 2, 2]) .max (Shape.Window.unit _) false) [r]
  let (b, zs) := b.op (Op.sort (s := [1, 2, 2, 2, 2]) ⟨0, by decide⟩ false) ys
  b.build zs.toArray

/-- Operator graphs that read an index constant (a gather of the rows in reverse order), and that
take the scaled product of a vector and a matrix whose scale is a value buffer at the frozen port.
The operator runner reports a later node without an entry before any node runs. -/
def checkOperatorRunner : IO Unit := do
  let (g, r) := ({} : IR.Graph.Builder).input 0 (.value [2, 3])
  let (g, index) := g.const (.index [2] [2])
  let (g, ys) := g.op (Op.gather (s := [2, 3]) (t := [2]) [⟨0, by decide⟩] []
    ⟨by decide, by decide, by decide⟩) [r, index]
  let got ← runOutput (g.build ys.toArray)
    { const? := fun j => if j = 1 then
        some ⟨.index [2] [2], Tensor.from (#[1, 0] : Array (Fin 2))⟩ else none }
    #[← buffer [2, 3] (iota 6)] 2
  assertFloatArrayEq "graph: gather of the rows in reverse order" got
    (FloatArray.mk #[3, 4, 5, 0, 1, 2])
  let (g, va) := ({} : IR.Graph.Builder).input 0 (.value [3])
  let (g, vb) := g.input 1 (.value [3, 2])
  let (g, scale) := g.input 2 (.value [])
  let (g, ys) := g.op (Op.scaledMatmul (batchA := []) (batchB := []) (batch := []) (m := 1)
    (n := 3) (p := 2) true false (fun _ => rfl) (fun h => nomatch h)
    (Shape.CanBroadcastTo.refl []) (Shape.CanBroadcastTo.refl [])) [va, vb, scale]
  let a : Array Float := #[1, 2, 3]
  let b := (iota 6).map (· - 2)
  let got ← runOutput (g.build ys.toArray) {}
    #[← buffer [3] a, ← buffer [3, 2] b, ← buffer [] #[0.5]] 3
  let expected := Array.ofFn fun i : Fin 2 =>
    0.5 * (List.range 3).foldl (fun acc j => acc + a[j]! * b[j * 2 + i.val]!) 0
  assertFloatArrayEq "graph: scaled product of a vector and a matrix" got (FloatArray.mk expected)
  let op ← IO.ofExcept pooledSort
  let source ← buffer [1, 2, 2, 2, 2] (iota 16)
  try
    let _ ← op.runBuffers (α := Float32) {} #[⟨⟨.value, source.shape⟩, source.buffer⟩]
    throw <| IO.userError "operator graph: a node without an entry was accepted"
  catch e =>
    unless (e.toString.splitOn "node 2: no CUDA entry").length > 1 do
      throw <| IO.userError s!"operator graph: a node ran before every node was checked: {e}"

/-- The run of `g` on `inputs` is rejected with a message containing `text`. -/
def expectRefusal (tag : String) (g : IR.Graph) (payload : IR.Payload Float32)
    (inputs : Array IR.Resident) (text : String) : IO Unit :=
  Harness.refuses tag text (g.runBuffers payload inputs)

/-- The scaled product of `[2, 3]` and `[3, 2]` with its scale read from graph input `2` at
`scale`. -/
def ofScaledMatmul (scale : Port) : IR.Graph :=
  { nodes := #[.input 0 (.value [2, 3]), .input 1 (.value [3, 2]), .input 2 scale,
      .op ⟨_, _, Op.scaledMatmul (batchA := []) (batchB := []) (batch := []) (m := 2) (n := 3)
        (p := 2) false false (fun h => nomatch h) (fun h => nomatch h)
        (Shape.CanBroadcastTo.refl []) (Shape.CanBroadcastTo.refl [])⟩ #[⟨0, 0⟩, ⟨1, 0⟩, ⟨2, 0⟩]],
    outputs := #[⟨3, 0⟩] }

/-- The entries of a node's only output when it is a Boolean value. -/
def boolsOf : Option (List IR.Resident) → Option (Array Bool)
  | some [⟨⟨.bool, _⟩, .data t⟩] => some (Tensor.toArray t)
  | _ => none

/-- The operator runner's ports: a frozen scale supplied on the host, the same scale supplied as a
value buffer to a frozen and to a value input node, a detached input supplied detached and as a
value, and Boolean values of an input node and of a constant give the expected values. Rejected:
a host tensor supplied to a value input node, a frozen or detached node feeding a value port, a
sort (the table has no entry for an operator of several outputs, so no CUDA run reads a second
output), and a later missing input or constant, reported before an earlier pooling node of spatial
rank four records. -/
def checkResidentPaths : IO Unit := do
  let a := iota 6
  let b := (iota 6).map (· - 2)
  let xa ← buffer [2, 3] a
  let xb ← buffer [3, 2] b
  let half ← buffer [] #[0.5]
  let expected := FloatArray.mk <| Array.ofFn fun i : Fin 4 =>
    0.5 * (List.range 3).foldl (fun acc j => acc + a[i.val / 2 * 3 + j]! * b[j * 2 + i.val % 2]!) 0
  for (tag, scale, supplied) in [("frozen scale on the host", Port.frozen [],
        (⟨⟨.frozen, []⟩, .data (Tensor.scalar 0.5)⟩ : IR.Resident)),
      ("value buffer read at a frozen input", Port.frozen [], valueOf [] half.buffer),
      ("value input feeding a frozen port", Port.value [], valueOf [] half.buffer)] do
    let values ← (ofScaledMatmul scale).runBuffers (α := Float32) {}
      #[valueOf [2, 3] xa.buffer, valueOf [3, 2] xb.buffer,
      supplied]
    assertFloatArrayEq s!"operator graph: {tag}" (← wordsAt values 3 0) expected
  let x ← buffer [3] #[1.5, -2, 0]
  let detached : IR.Graph :=
    { nodes := #[.input 0 (.detached [3]), .op ⟨_, _, Op.detach (s := [3])⟩ #[⟨0, 0⟩]],
      outputs := #[⟨1, 0⟩] }
  for supplied in [(⟨⟨.detached, [3]⟩, x.buffer⟩ : IR.Resident), valueOf [3] x.buffer] do
    let values ← detached.runBuffers (α := Float32) {} #[supplied]
    assertFloatArrayEq "operator graph: detached input" (← wordsAt values 1 0)
      (FloatArray.mk #[1.5, -2, 0])
  let mask : Tensor Bool [2] := Tensor.from (#[true, false] : Array Bool)
  let flags : Tensor Bool [2] := Tensor.from (#[false, true] : Array Bool)
  let booleans : IR.Graph :=
    { nodes := #[.input 0 (.bool [2]), .const (.bool [2])], outputs := #[⟨0, 0⟩, ⟨1, 0⟩] }
  let values ← booleans.runBuffers (α := Float32)
    { const? := fun j => if j = 1 then some ⟨.bool [2], mask⟩ else none }
    #[⟨⟨.bool, [2]⟩, .data flags⟩]
  unless boolsOf values[0]? == some #[false, true] && boolsOf values[1]? == some #[true, false] do
    throw <| IO.userError "operator graph: Boolean values changed"
  expectRefusal "host tensor for a value input" (ofScaledMatmul (.value []))
    {} #[valueOf [2, 3] xa.buffer, valueOf [3, 2] xb.buffer,
      ⟨⟨.frozen, []⟩, .data (Tensor.scalar 0.5)⟩]
    "where"
  expectRefusal "frozen node feeding a value port"
    { nodes := #[.input 0 (.frozen [3]), .op ⟨_, _, Op.relu (s := [3])⟩ #[⟨0, 0⟩]],
      outputs := #[] } {} #[⟨⟨.frozen, [3]⟩, .data (Tensor.full [3] 1)⟩] "does not accept"
  expectRefusal "detached node feeding a value port"
    { nodes := #[.input 0 (.detached [3]), .op ⟨_, _, Op.relu (s := [3])⟩ #[⟨0, 0⟩]],
      outputs := #[] } {} #[⟨⟨.detached, [3]⟩, x.buffer⟩] "does not accept"
  expectRefusal "sort"
    { nodes := #[.input 0 (.value [3]),
        .op ⟨_, _, Op.sort (s := [3]) ⟨0, by decide⟩ false⟩ #[⟨0, 0⟩]],
      outputs := #[⟨1, 1⟩] } {} #[valueOf [3] x.buffer] "node 1: no CUDA entry for sort"
  let op ← IO.ofExcept pooledSort
  let op := { op with nodes := op.nodes.pop, outputs := #[] }
  let source ← buffer [1, 2, 2, 2, 2] (iota 16)
  expectRefusal "later missing input" { op with nodes := op.nodes.push (.input 1 (.value [3])) }
    {} #[valueOf source.shape source.buffer] "node 2: missing input 1"
  expectRefusal "later missing constant" { op with nodes := op.nodes.push (.const (.value [3])) }
    {} #[valueOf source.shape source.buffer] "node 2: missing constant"

/-- The graph `x + c` of an input `x` of shape `[3]` and a value constant `c` at node `1`. -/
def addConstant : Except String IR.Graph :=
  let (b, x) := ({} : IR.Graph.Builder).input 0 (.value [3])
  let (b, c) := b.const (.value [3])
  let (b, ys) := b.op (Op.add (s := [3])) [x, c]
  b.build ys.toArray

/-- The runner at the scalar of its payload. In binary64, `x + c` is the host's sum, in a binary64
buffer, and a binary64 value buffer read at the frozen scale of a scaled product passes its value.
In configured binary128, `x + c` has the bits of the CPU's sum in the format. Rejected: a binary32
buffer in a binary64 run, a node whose entry does not run configured formats in a binary128 run,
and a scalar type without device buffers, `Rat`. -/
def checkResidentFormats : IO Unit := do
  let sum ← IO.ofExcept addConstant
  let xs : Array Float := #[1.5, -2, 0.25]
  let payload : IR.Payload Float :=
    { const? := fun j => if j = 1 then some ⟨.value [3], Tensor.from #[0.5, 3, -1]⟩ else none }
  let input ← LibTorch.Buffer.ofFloatArrayIO (FloatArray.mk xs) .float64
  let values ← sum.runBuffers payload #[valueOf [3] input]
  let out ← bufferAt values 2 0
  unless LibTorch.Buffer.dtype out == .float64 do
    throw <| IO.userError "graph: binary64 x + c is not a binary64 buffer"
  assertFloatArrayEq "graph: binary64 x + c" (← LibTorch.Buffer.toFloatArrayIO out)
    (FloatArray.mk #[1.5 + 0.5, -2 + 3, 0.25 + -1])
  let a : Array Float := #[1, 2, 3, 4, 5, 6.5]
  let b : Array Float := #[0.25, -1, 2, 3, -4, 0.5]
  let wide (xs : Array Float) := LibTorch.Buffer.ofFloatArrayIO (FloatArray.mk xs) .float64
  let values ← (ofScaledMatmul (.frozen [])).runBuffers (α := Float) {}
    #[valueOf [2, 3] (← wide a), valueOf [3, 2] (← wide b),
      valueOf [] (← wide #[0.5])]
  let expected := Array.ofFn fun i : Fin 4 =>
    0.5 * (List.range 3).foldl (fun acc j => acc + a[i.val / 2 * 3 + j]! * b[j * 2 + i.val % 2]!) 0
  assertFloatArrayEq "graph: binary64 frozen scale" (← wordsAt values 3 0) (FloatArray.mk expected)
  Harness.refuses "graph: binary32 buffer in a binary64 run" "input 0 must be a binary64 buffer"
    (sum.runBuffers payload #[valueOf [3] (← buffer [3] xs).buffer])
  let x : Tensor FloatLib.Floats.Binary128 [3] :=
    Tensor.from (#[3, -2, 1] : Array FloatLib.Floats.Binary128)
  let c : Tensor FloatLib.Floats.Binary128 [3] :=
    Tensor.from (#[1, 4, -5] : Array FloatLib.Floats.Binary128)
  let values ← sum.runBuffers
    { const? := fun j => if j = 1 then some ⟨.value [3], c⟩ else none }
    #[valueOf [3] (← TensorTransfer.toSomeBuffer x).buffer]
  let out ← bufferAt values 2 0
  unless (← LibTorch.Buffer.toEncodedIO out) ==
      Kernel.Scalar.pack inferInstance
        (Tensor.ofFn fun i => x[i] + c[i] : Tensor FloatLib.Floats.Binary128 [3]) do
    throw <| IO.userError "graph: binary128 x + c is not the CPU's sum"
  let relu : IR.Graph :=
    { nodes := #[.input 0 (.value [3]), .op ⟨_, _, Op.relu (s := [3])⟩ #[⟨0, 0⟩]],
      outputs := #[⟨1, 0⟩] }
  Harness.refuses "graph: relu in a binary128 run"
    "node 1: configured GPU arithmetic does not support relu"
    (relu.runBuffers (α := FloatLib.Floats.Binary128) {}
      #[valueOf [3] (← TensorTransfer.toSomeBuffer x).buffer])
  Harness.refuses "graph: a run over Rat" "has no device buffers"
    (sum.runBuffers (α := Rat) {} #[valueOf [3] input])

/-- The checked program of `x + 1` at binary32. -/
def addOne : Except String (Kernel.Elementwise 1 (fun x : Float32 => x + 1)) := by
  prepare_tensor_function

/-- The checked program of `x * y + z` at binary32, of three inputs read in order. -/
def mulAdd : Except String (Kernel.Elementwise 3 (fun x y z : Float32 => x * y + z)) := by
  prepare_tensor_function

/-- A custom operation `x + 1` in a graph, and two custom nodes rejected before they run: one
without its program, and one of no input whose program reads input `0` (no CUDA source). Its program
launched on a binary64 input is rejected at zero outputs as at one: the launch checks its inputs
before its empty result. The three-input program `mulAdd` gives the binary32 `x * y + z` of the host
at every entry on the device, and its reference fails at the first input it cannot read, input `1`
when inputs `1` and `2` are empty. -/
def checkCustom : IO Unit := do
  let program ← IO.ofExcept (addOne.map (·.program))
  let (b, r) := ({} : IR.Graph.Builder).input 0 (.value [3])
  let (b, ys) := b.op (Op.custom "addOne" [[3]] [3]) [r]
  let op ← IO.ofExcept (b.build ys.toArray)
  let payload : IR.Payload Float32 :=
    { custom? := fun j => if j = 1 then some program else none }
  let source ← buffer [3] #[1, 2, -0.5]
  assertFloatArrayEq "graph: custom x + 1" (← runOutput (.ok op) payload #[source] 1)
    (FloatArray.mk #[2, 3, 0.5])
  expectRefusal "custom without its program" op {} #[valueOf [3] source.buffer]
      "missing checked body"
  expectRefusal "custom without CUDA source"
    { nodes := #[.op ⟨_, _, Op.custom "addOne" [] [3]⟩ #[]], outputs := #[⟨0, 0⟩] }
    { custom? := fun j => if j = 0 then some program else none } #[] "is not declared"
  let launch ← IO.ofExcept (Kernel.Launch.ofScalar program.scalar 1 program.expression)
  let double := LibTorch.Buffer.cast source.buffer .float64
  for count in [(0 : UInt64), 1] do
    Harness.refuses s!"custom on a binary64 input, {count} outputs"
      "kernel: input device, dtype or layout mismatch"
      (IO.ofExcept (launch.runBuffers #[double] count))
  let fused ← IO.ofExcept (mulAdd.map (·.program))
  let x : Tensor Float32 [5] := Tensor.ofFn fun i => Float32.ofNat i.val - 2
  let y : Tensor Float32 [5] := Tensor.ofFn fun i => Float32.ofNat (3 * i.val % 5) / 2
  let z : Tensor Float32 [5] := Tensor.ofFn fun i => 1 - Float32.ofNat i.val
  let actual ← fused.run (.cons x (.pair y z)) [5] (device := .cuda)
  for i in List.finRange 5 do
    unless actual[i].toBits == (x[i] * y[i] + z[i]).toBits do
      throw <| IO.userError s!"custom x * y + z: incorrect result at {i}"
  let failed : Bool := match fused.reference (Kernel.Reader.ofArrays #[#[1], #[], #[]]) 0 with
    | .error error => error == .bounds 1 0 0
    | .ok _ => false
  unless failed do
    throw <| IO.userError "custom x * y + z: the reference does not fail at input 1"

/-- The value and the input, scale and bias pullbacks of layer normalization `op` of an input of
shape `s` on the CUDA tape, for the cotangent of the value itself. -/
def layerNormOnTape {s : Shape} (op : Op [.value s, .value [4], .value [4], .frozen []] [.value s])
    (x : Array Float) : IO (Array LibTorch.Buffer) := do
  let leaf := Tape.leaf (V := LibTorch.SomeBuffer)
  let (t, xId) := leaf .empty (← buffer s x)
  let (t, gammaId) := leaf t (← buffer [4] #[0.5, 1, 1.5, 2])
  let (t, betaId) := leaf t (← buffer [4] #[-1, 0, 1, 2])
  let (t, result) ← LibTorch.Tape.apply t "layer_norm" op
    (xId, gammaId, betaId, .data (Tensor.scalar (1 / 64 : Float)), ()) (pure .float32)
  let (y, ()) ← IO.ofExcept result
  let some value := t.getValue? y | throw <| IO.userError "tape: no layer_norm node"
  let grads ← IO.ofExcept (Tape.backwardDenseAll t y value)
  let mut out := #[value.buffer]
  for id in [xId, gammaId, betaId] do
    let some g := grads[id]? | throw <| IO.userError "tape: no layer_norm gradient"
    out := out.push g.buffer
  pure out

/-- The operator `op` (a matrix product, a scaled one or a concatenation) of `a` and `b` (functions
of the index with small integer values), with the further arguments `more` (the frozen scale of a
scaled product), on the CPU tape by its rule and on the CUDA tape by its entry: the value and both
pullbacks for the cotangent of the value itself are equal. -/
def compareProduct (tag : String) {sa sb so : Shape} {rest : List Port}
    (op : Op (.value sa :: .value sb :: rest) [.value so]) (a b : List Nat → Float)
    (more : Tape.Args (Tensor Float ·) rest) : IO Unit := do
  let aT : Tensor Float sa := Tensor.ofCoordFn fun i => a (Shape.Coord.toList sa i)
  let bT : Tensor Float sb := Tensor.ofCoordFn fun i => b (Shape.Coord.toList sb i)
  let cpu : Result (Array (Array Float)) := do
    let t : Tape (Tape.Value Float) := .empty
    let (t, aId) := Tape.leaf (t := t) (.ofTensor aT)
    let (t, bId) := Tape.leaf (t := t) (.ofTensor bT)
    let (t, yId, ()) ← Tape.apply t tag op (aId, bId, more)
    let some y := t.getValue? yId | throw "no CPU value"
    let grads ← Tape.backwardDenseAll t yId y
    let some da := grads[aId]? | throw "no CPU left gradient"
    let some db := grads[bId]? | throw "no CPU right gradient"
    pure (#[y, da, db].map fun v => Tensor.toArray v.toSomeTensor.tensor)
  let expected ← IO.ofExcept (cpu.mapError fun e => s!"{tag}: CPU rule: {e}")
  let leaf := Tape.leaf (V := LibTorch.SomeBuffer)
  let (t, aId) := leaf .empty (← buffer sa (Tensor.toArray aT))
  let (t, bId) := leaf t (← buffer sb (Tensor.toArray bT))
  let (t, result) ← LibTorch.Tape.apply t tag op (aId, bId, more)
    (pure .float32)
  let (y, ()) ← IO.ofExcept result
  let some value := t.getValue? y | throw <| IO.userError s!"{tag}: no CUDA value"
  assertFloatArrayEq s!"{tag}: value" (← LibTorch.Buffer.toFloatArrayIO value.buffer)
    (FloatArray.mk expected[0]!)
  let grads ← IO.ofExcept (Tape.backwardDenseAll t y value)
  for (id, what, j) in [(aId, "left", 1), (bId, "right", 2)] do
    let some g := grads[id]? | throw <| IO.userError s!"{tag}: no {what} gradient"
    assertFloatArrayEq s!"{tag}: {what} pullback"
      (← LibTorch.Buffer.toFloatArrayIO g.buffer) (FloatArray.mk expected[j]!)

/-- Whether layer normalization `general` of an input of shape `s` and the matrix entry `matrix` on
the `(seqLen, embedDim)` view of the same entries agree bit for bit, in value and pullbacks. -/
def sameLayerNorm {s m : Shape}
    (general : Op [.value s, .value [4], .value [4], .frozen []] [.value s])
    (matrix : Op [.value m, .value [4], .value [4], .frozen []] [.value m]) (x : Array Float) :
    IO Bool := do
  let a ← layerNormOnTape general x
  let b ← layerNormOnTape matrix x
  pure (a.size == 4 && b.size == 4 && (← (a.zip b).allM fun (u, v) => sameWords u v))

/-- `Op.linear` of an `[outDim, inDim]` weight behind the leading shape `lead`: one node on the CUDA
tape, whose forward keeps only its output live, with the value and pullbacks of the CPU rule
(`compareLayerOp`) for the entries `mix salt`, `mix (salt + 1)` and `mix (salt + 2)`. -/
def checkGeneralEntries.compareLinear (tag : String) (lead : Shape) (inDim outDim salt : Nat) :
    IO Unit := do
  let op := Op.linear (lead := lead) (inDim := inDim) (outDim := outDim)
  let leaf := Tape.leaf (V := LibTorch.SomeBuffer)
  let (t, wId) := leaf .empty (← buffer [outDim, inDim] (iota (outDim * inDim)))
  let (t, bId) := leaf t (← buffer [outDim] (iota outDim))
  let (t, xId) := leaf t (← buffer (lead ++ [inDim]) (iota (lead ++ [inDim]).size))
  let before ← LibTorch.MemoryStats.read
  let (t, result) ← LibTorch.Tape.apply t "linear" op (wId, bId, xId, ()) (pure .float32)
  discard <| IO.ofExcept result
  let after ← LibTorch.MemoryStats.read
  unless t.size == 4 do
    throw <| IO.userError s!"tape: {tag} recorded {t.size - 3} nodes"
  let bytes := ((lead ++ [outDim]).size * 4).toUInt64
  unless after.liveBytes - before.liveBytes == bytes do
    throw <| IO.userError s!"tape: {tag} kept {after.liveBytes - before.liveBytes} live bytes, \
      not {bytes}"
  compareLayerOp tag op (mix salt) (mix (salt + 1)) (mix (salt + 2))

/-- The general entries on the tape. A layer normalization of `[2, 3, 4]` over its last axis and one
of a vector match the matrix entry on `[6, 4]` and on `[1, 4]` bit for bit, value and pullbacks.
Matrix products with a vector on the left (also behind a broadcast batch prefix), on the right and
on both sides, three scaled ones, convolutions behind two leading axes of extents two and three,
behind `[1, 2]` and without a batch axis, and linear maps of a vector, behind `[1]`, `[4]`,
`[2, 3]` and the empty `[0]` and `[2, 0]`, of no input features and to no output features match the
CPU rule in value and pullbacks, each linear map one node that keeps only its output live
(`checkGeneralEntries.compareLinear`). A convolution behind two leading axes whose recording fails
after its first view returns the tape it was given. -/
def checkGeneralEntries : IO Unit := do
  let x := Array.ofFn fun i : Fin 24 => (i.val * 7 % 24).toFloat / 4
  unless (← sameLayerNorm (Op.layerNorm (seqLen := 6) (embedDim := 4)
      (lead := [2, 3]) (normalized := [4]) (x := [2, 3, 4]) (by decide) (by decide) rfl)
      (Op.layerNorm (seqLen := 6) (embedDim := 4) (lead := [6])
        (normalized := [4]) (x := [6, 4]) (Shape.size_vector _).symm (Shape.size_vector _).symm
        rfl) x) do
    throw <| IO.userError "tape: layer_norm of three axes differs from the matrix entry"
  unless (← sameLayerNorm (Op.layerNorm (seqLen := 1) (embedDim := 4)
      (lead := []) (normalized := [4]) (x := [4]) rfl (by decide) rfl)
      (Op.layerNorm (seqLen := 1) (embedDim := 4) (lead := [1])
        (normalized := [4]) (x := [1, 4]) (Shape.size_vector _).symm (Shape.size_vector _).symm
        rfl) #[0.5, -1, 2, 0.25]) do
    throw <| IO.userError "tape: layer_norm of a vector differs from the matrix entry"
  compareProduct "matmul vector-batch" (Op.matmul (batchA := []) (batchB := [2]) (batch := [2])
    (m := 1) (n := 3) (p := 4) true false (fun _ => rfl) (fun h => nomatch h) (by decide)
    (Shape.CanBroadcastTo.refl [2])) (mix 13) (mix 14) ()
  compareProduct "matmul batch-vector" (Op.matmul (batchA := [2]) (batchB := []) (batch := [2])
    (m := 2) (n := 3) (p := 1) false true (fun h => nomatch h) (fun _ => rfl)
    (Shape.CanBroadcastTo.refl [2]) (by decide)) (mix 15) (mix 16) ()
  compareProduct "matmul vector-vector" (Op.matmul (batchA := []) (batchB := []) (batch := [])
    (m := 1) (n := 3) (p := 1) true true (fun _ => rfl) (fun _ => rfl)
    (Shape.CanBroadcastTo.refl []) (Shape.CanBroadcastTo.refl [])) (mix 17) (mix 18) ()
  compareProduct "matmul broadcast vectors-batch" (Op.matmul (batchA := [1]) (batchB := [3])
    (batch := [3]) (m := 1) (n := 2) (p := 4) true false (fun _ => rfl) (fun h => nomatch h)
    (by decide) (Shape.CanBroadcastTo.refl [3])) (mix 25) (mix 26) ()
  compareProduct "scaled matmul vector-batch" (Op.scaledMatmul (batchA := [])
    (batchB := [2]) (batch := [2]) (m := 1) (n := 3) (p := 4) true false (fun _ => rfl)
    (fun h => nomatch h) (by decide) (Shape.CanBroadcastTo.refl [2])) (mix 27) (mix 28)
      (.data (Tensor.scalar 0.5), ())
  compareProduct "scaled matmul batch-broadcast vectors" (Op.scaledMatmul (batchA := [2])
    (batchB := [1]) (batch := [2]) (m := 2) (n := 3) (p := 1) false true (fun h => nomatch h)
    (fun _ => rfl) (Shape.CanBroadcastTo.refl [2]) (by decide)) (mix 29) (mix 30)
      (.data (Tensor.scalar 0.5), ())
  compareProduct "scaled matmul vector-vector" (Op.scaledMatmul (batchA := [])
    (batchB := []) (batch := []) (m := 1) (n := 3) (p := 1) true true (fun _ => rfl)
    (fun _ => rfl) (Shape.CanBroadcastTo.refl []) (Shape.CanBroadcastTo.refl [])) (mix 34) (mix 35)
      (.data (Tensor.scalar 0.5), ())
  let dims : Shape.ConvDims [2, 4, 5] [2, 2, 2] 1 := Shape.ConvDims.channelsFirst rfl
  compareLayerOp "conv behind [1, 2]" (Op.conv dims (fun _ => 2) (fun _ => 1)
    (fun _ => 0) (fun _ => 2) 2 (lead := [1, 2]) (by decide) rfl rfl (by decide)) (mix 19) (mix 20)
    (mix 21)
  -- A kernel of the wrong shape: the recording fails after the input's view and returns the tape
  -- it was given. The size of `t` and the shape, dtype and bytes of its leaves are read before the
  -- recording, and the failed recording returns a tape of that size with those leaves.
  let leaf := Tape.leaf (V := LibTorch.SomeBuffer)
  let (t, kernelId) := leaf .empty (← buffer [2, 2, 3] (iota 12))
  let (t, biasId) := leaf t (← buffer [2] #[0, 0])
  let (t, inputId) := leaf t (← buffer [1, 2, 4, 5] (iota 40))
  let ids := [kernelId, biasId, inputId]
  let size := t.size
  let leaves ← ids.mapM fun id => do
    let some v := t.getValue? id
      | throw <| IO.userError s!"tape: no leaf {id}"
    pure (v.shape, LibTorch.Buffer.dtype v.buffer, ← LibTorch.Buffer.toBytesIO v.buffer)
  let (t', result) ← LibTorch.Tape.apply t "conv" (Op.conv dims (fun _ => 1)
    (fun _ => 0) (fun _ => 0) (fun _ => 1) 2 (lead := [1, 2]) (by decide) rfl rfl (by decide))
    (kernelId, biasId, inputId, ()) (pure .float32)
  match result with
  | .ok _ => throw <| IO.userError "tape: a conv with a kernel of the wrong shape recorded"
  | .error message =>
      unless message == "autograd: shape mismatch" do
        throw <| IO.userError s!"tape: unexpected conv failure: {message}"
  let mut intact := t'.size == size
  for (id, (shape, dtype, bytes)) in ids.zip leaves do
    match t'.getValue? id with
    | some a =>
      intact := intact && a.shape == shape && LibTorch.Buffer.dtype a.buffer == dtype &&
        (← LibTorch.Buffer.toBytesIO a.buffer) == bytes
    | none => intact := false
  unless intact do
    throw <| IO.userError "tape: a failed conv behind two leading axes changed the tape"
  let dims : Shape.ConvDims [6, 4, 5] [2, 2, 2] 1 := Shape.ConvDims.channelsFirst rfl
  compareLayerOp "conv behind [2, 3]" (Op.conv dims (fun _ => 2) (fun _ => 1)
    (fun _ => 0) (fun _ => 2) 2 (lead := [2, 3]) (by decide) rfl rfl (by decide)) (mix 31) (mix 32)
    (mix 33)
  let dims : Shape.ConvDims [0, 4, 5] [2, 2, 2] 1 := Shape.ConvDims.channelsFirst rfl
  compareLayerOp "conv behind [2, 0]" (Op.conv dims (fun _ => 2) (fun _ => 1)
    (fun _ => 0) (fun _ => 2) 2 (lead := [2, 0]) (by decide) rfl rfl (by decide)) (mix 57) (mix 58)
    (mix 59)
  let dims : Shape.ConvDims [1, 4, 5] [2, 2, 2] 1 := Shape.ConvDims.channelsFirst rfl
  compareLayerOp "conv without a batch axis" (Op.conv dims (fun _ => 1) (fun _ => 1)
    (fun _ => 1) (fun _ => 1) 2 (lead := []) (by decide) rfl rfl (by decide)) (mix 22) (mix 23)
    (mix 24)
  checkGeneralEntries.compareLinear "linear of a vector" [] 3 2 36
  checkGeneralEntries.compareLinear "linear behind [1]" [1] 4 3 54
  checkGeneralEntries.compareLinear "linear behind [4]" [4] 3 2 39
  checkGeneralEntries.compareLinear "linear behind [2, 3]" [2, 3] 5 3 42
  checkGeneralEntries.compareLinear "linear behind [0]" [0] 4 3 60
  checkGeneralEntries.compareLinear "linear behind [2, 0]" [2, 0] 3 2 45
  checkGeneralEntries.compareLinear "linear of no features" [3] 0 2 48
  checkGeneralEntries.compareLinear "linear to no features" [3] 2 0 51

/-- The concatenation of two parts along the first axis (one native concatenation), along a middle
axis and along the last axis (the transposed path of the CUDA entry) against the CPU rule. -/
def checkCatAgainstRule : IO Unit := do
  compareProduct "cat axis 0" (sa := [2, 3]) (sb := [1, 3]) (so := [3, 3])
    (Op.cat (s := [0, 3]) ⟨0, by decide⟩ [2, 1]) (mix 36) (mix 37) ()
  compareProduct "cat axis 1" (sa := [2, 2, 3]) (sb := [2, 1, 3]) (so := [2, 3, 3])
    (Op.cat (s := [2, 0, 3]) ⟨1, by decide⟩ [2, 1]) (mix 38) (mix 39) ()
  compareProduct "cat last axis" (sa := [2, 3, 1]) (sb := [2, 3, 2]) (so := [2, 3, 3])
    (Op.cat (s := [2, 3, 0]) ⟨2, by decide⟩ [1, 2]) (mix 40) (mix 41) ()

/-- The tape after the matrix product `op` of leaves of `iota` at their shapes, with the names of
its nodes and the live bytes its forward pass adds. -/
def checkProductBroadcasts.recordProduct {sa sb so : Shape}
    (op : Op [.value sa, .value sb] [.value so]) :
    IO (Tape LibTorch.SomeBuffer × Array String × UInt64) := do
  let leaf := Tape.leaf (V := LibTorch.SomeBuffer)
  let (t, aId) := leaf .empty (← buffer sa (iota sa.size))
  let (t, bId) := leaf t (← buffer sb (iota sb.size))
  let before ← LibTorch.MemoryStats.read
  let (t, result) ← LibTorch.Tape.apply t "matmul" op (aId, bId, ()) (pure .float32)
  discard <| IO.ofExcept result
  let after ← LibTorch.MemoryStats.read
  pure (t, t.nodes.filterMap (·.name), after.liveBytes - before.liveBytes)

/-- A matrix product on the tape broadcasts an operand only when the broadcast expands it and the
operand is not a single matrix shared by every product in the batch. Two matrices, two batches of
extent two, and a left operand of batch `[1]` against `[2]`, which both products read, are viewed
and multiplied with no broadcast node, and their forward passes keep only the output live (24, 48
and 48 bytes). The batched
product matches the CPU rule in value and pullbacks. The native broadcast that inserts axes of
extent one allocates nothing and preserves the input's values, and a permuted one of as many
entries gives the transposed entries. -/
def checkProductBroadcasts : IO Unit := do
  let product := ["reshape", "reshape", "bmm", "reshape"]
  let cases : List (String × IO (Tape LibTorch.SomeBuffer × Array String × UInt64) ×
      List String × UInt64) := [
    ("matrices", checkProductBroadcasts.recordProduct (Op.matmul (batchA := []) (batchB := [])
      (batch := []) (m := 3) (n := 4) (p := 2) false false (fun h => nomatch h)
      (fun h => nomatch h) (Shape.CanBroadcastTo.refl []) (Shape.CanBroadcastTo.refl [])),
      product, 24),
    ("batches", checkProductBroadcasts.recordProduct (Op.matmul (batchA := [2]) (batchB := [2])
      (batch := [2]) (m := 3) (n := 4) (p := 2) false false (fun h => nomatch h)
      (fun h => nomatch h) (Shape.CanBroadcastTo.refl [2]) (Shape.CanBroadcastTo.refl [2])),
      product, 48),
    ("broadcast batch", checkProductBroadcasts.recordProduct (Op.matmul (batchA := [1])
      (batchB := [2]) (batch := [2]) (m := 3) (n := 4) (p := 2) false false (fun h => nomatch h)
      (fun h => nomatch h) (by decide) (Shape.CanBroadcastTo.refl [2])),
      product, 48)]
  for (tag, record, names, bytes) in cases do
    let (_, recorded, live) ← record
    unless recorded.toList == names do
      throw <| IO.userError s!"tape: matmul {tag} recorded {recorded}"
    unless live == bytes do
      throw <| IO.userError s!"tape: matmul {tag} kept {live} live bytes, not {bytes}"
  compareProduct "matmul batch-batch" (Op.matmul (batchA := [2]) (batchB := [2]) (batch := [2])
    (m := 3) (n := 4) (p := 2) false false (fun h => nomatch h) (fun h => nomatch h)
    (Shape.CanBroadcastTo.refl [2]) (Shape.CanBroadcastTo.refl [2])) (mix 36) (mix 37) ()
  let x ← LibTorch.Buffer.ofFloatArrayIO (FloatArray.mk (iota 6))
  let before ← LibTorch.MemoryStats.read
  let same ← IO.lazyPure fun _ =>
    LibTorch.Buffer.broadcastTo x #[2, 1, 3] #[1, 2, 1, 3] #[0, 1, 2, 3]
  let words ← LibTorch.Buffer.toFloatArrayIO same
  let after ← LibTorch.MemoryStats.read
  unless after.allocatedBytes == before.allocatedBytes do
    throw <| IO.userError s!"broadcast inserting axes of extent one allocated \
      {after.allocatedBytes - before.allocatedBytes} bytes"
  assertFloatArrayEq "broadcast inserting axes of extent one" words (FloatArray.mk (iota 6))
  -- `same` is released after the reading, so that a copy would be live at it
  LibTorch.Buffer.release same
  assertFloatArrayEq "permuted broadcast"
    (← LibTorch.Buffer.toFloatArrayIO (LibTorch.Buffer.broadcastTo x #[2, 3] #[3, 2] #[2, 1]))
    (FloatArray.mk #[0, 3, 1, 4, 2, 5])

/-- The broadcast of `x` (a function of the index with small integer values) to `t` with the axes
of `s` placed at `dims`, on the CPU tape by its rule and on the CUDA tape by its entry: the value
and the pullback for the cotangent of the value itself are equal. -/
def compareBroadcast (tag : String) {s t : Shape} (dims : Fin s.rank → Fin t.rank)
    (h : Shape.BroadcastDims s t dims) (x : List Nat → Float) : IO Unit := do
  let op : Op [.value s] [.value t] := .broadcast dims h
  let xT : Tensor Float s := Tensor.ofCoordFn fun i => x (Shape.Coord.toList s i)
  let cpu : Result (Array (Array Float)) := do
    let tape : Tape (Tape.Value Float) := .empty
    let (tape, xId) := Tape.leaf (t := tape) (.ofTensor xT)
    let (tape, yId, ()) ← Tape.apply tape "broadcast" op (xId, ())
    let some y := tape.getValue? yId | throw "no CPU broadcast"
    let grads ← Tape.backwardDenseAll tape yId y
    let some dx := grads[xId]? | throw "no CPU gradient"
    pure (#[y, dx].map fun v => Tensor.toArray v.toSomeTensor.tensor)
  let expected ← IO.ofExcept (cpu.mapError fun e => s!"{tag}: CPU rule: {e}")
  let (tape, xId) := Tape.leaf (V := LibTorch.SomeBuffer) .empty (← buffer s (Tensor.toArray xT))
  let (tape, result) ← LibTorch.Tape.apply tape "broadcast" op (xId, ()) (pure .float32)
  let (y, ()) ← IO.ofExcept result
  let some value := tape.getValue? y | throw <| IO.userError s!"{tag}: no CUDA broadcast"
  assertFloatArrayEq s!"{tag}: value" (← LibTorch.Buffer.toFloatArrayIO value.buffer)
    (FloatArray.mk expected[0]!)
  let grads ← IO.ofExcept (Tape.backwardDenseAll tape y value)
  let some g := grads[xId]? | throw <| IO.userError s!"{tag}: no gradient"
  assertFloatArrayEq s!"{tag}: pullback" (← LibTorch.Buffer.toFloatArrayIO g.buffer)
    (FloatArray.mk expected[1]!)

/-- Broadcasts at placements other than PyTorch's right-aligned one run by the CUDA entry and match
the CPU rule in value and pullback (`compareBroadcast`): a vector along the first axis of `[3, 4]`
and along the middle axis of `[2, 4, 3]`, a `[2, 1]` placed at the first and last axes of
`[2, 3, 4]`, and, as before, a right-aligned `[1, 4]` and a scalar. -/
def checkPlacedBroadcasts : IO Unit := do
  compareBroadcast "broadcast along the first axis" (s := [3]) (t := [3, 4])
    (fun _ => ⟨0, by decide⟩) (by decide) (mix 50)
  compareBroadcast "broadcast along the middle axis" (s := [4]) (t := [2, 4, 3])
    (fun _ => ⟨1, by decide⟩) (by decide) (mix 51)
  compareBroadcast "broadcast at the first and last axes" (s := [2, 1]) (t := [2, 3, 4])
    (fun i => if i.val = 0 then ⟨0, by decide⟩ else ⟨2, by decide⟩) (by decide) (mix 52)
  let cb : Shape.CanBroadcastTo [1, 4] [2, 3, 4] := by decide
  compareBroadcast "right-aligned broadcast" cb.dims cb.broadcastDims (mix 53)
  compareBroadcast "broadcast of a scalar" (s := []) (t := [2, 3]) (fun i => i.elim0)
    (Shape.BroadcastDims.scalar [2, 3]) (mix 54)

/-- The tangent graph of `x / y` along a tangent `dy` of `y` (`IR.Graph.tangent`), whose divisor
term is an `Op.mulDivTangent` node, runs by the CUDA entries: `-dy x / y²` is `-1` at
`(x, y, dy) = (1, 1, 1)` and `-3` at `(3, 2, 4)`. -/
def checkDivisorTangent : IO Unit := do
  let g : IR.Graph := ⟨#[.input 0 (.value [2]), .input 1 (.value [2]), .input 2 (.value [2]),
    .op ⟨_, _, Op.div (s := [2]) .none⟩ #[⟨0, 0⟩, ⟨1, 0⟩]], #[⟨3, 0⟩]⟩
  let (t, P, _) ← IO.ofExcept <| (g.tangent ({} : IR.Payload Float32)
    fun j => if j = 1 then some ⟨2, 0⟩ else none).mapError fun e => s!"graph: tangent: {e}"
  let some r := t.outputs[1]? | throw <| IO.userError "graph: the tangent graph has no tangent"
  let inputs ← [#[1, 3], #[1, 2], #[1, 4]].mapM (buffer [2])
  let values ← t.runBuffers P (inputs.toArray.map fun b => valueOf b.shape b.buffer)
  assertFloatArrayEq "graph: tangent of x / y along y" (← wordsAt values r.node r.out)
    (FloatArray.mk #[-1, -3])

/-- The tangent graph of `a b / c` along tangents `da`, `db` and `dc` of all three inputs, an
`Op.mulDivTangent` node, runs by the CUDA entries in binary32: with `A = 2^127` the tangent is `A`
at `a = da = A` and `b = c = db = dc = 1`, where the sum `(A + A) - A` of its terms overflows, and
`-2^-60` at `a = b = 2^-80`, `c = 1`, `da = db = 0` and `dc = 2^100`, where `a b / c` rounds to
zero. -/
def checkMulDivTangent : IO Unit := do
  let g : IR.Graph := ⟨#[.input 0 (.value [2]), .input 1 (.value [2]), .input 2 (.value [2]),
    .input 3 (.value [2]), .input 4 (.value [2]), .input 5 (.value [2]),
    .op ⟨_, _, Op.mulDiv (s := [2])⟩ #[⟨0, 0⟩, ⟨1, 0⟩, ⟨2, 0⟩]], #[⟨6, 0⟩]⟩
  let (t, P, _) ← IO.ofExcept <| (g.tangent ({} : IR.Payload Float32)
    fun j => if j < 3 then some ⟨j + 3, 0⟩ else none).mapError fun e => s!"graph: tangent: {e}"
  let some r := t.outputs[1]? | throw <| IO.userError "graph: the tangent graph has no tangent"
  let A := Float.scaleB 1 127
  let tiny := Float.scaleB 1 (-80)
  let inputs ← [#[A, tiny], #[1, tiny], #[1, 1], #[A, 0], #[1, 0], #[1, Float.scaleB 1 100]].mapM
    (buffer [2])
  let values ← t.runBuffers P (inputs.toArray.map fun b => valueOf b.shape b.buffer)
  assertFloatArrayEq "graph: tangent of a b / c" (← wordsAt values r.node r.out)
    (FloatArray.mk #[A, -Float.scaleB 1 (-60)])

/-- The pullback of `g` to `c` of an `Op.mulDivTangent` node on the CUDA tape in binary32,
`g (2 dc a b / c³ - (da b + a db) / c²)`, is `2^-59` at `a = b = 2^-80`, `c = dc = 1`,
`da = db = 0` and `g = 2^100`, where `a b` rounds to zero, and `2^68` at `a = b = 2^-30`,
`c = g = 1`, `da = db = 0` and `dc = 2^127`, where `dc + dc` overflows. -/
def checkMulDivTangentPullback : IO Unit := do
  let tiny := Float.scaleB 1 (-80)
  let small := Float.scaleB 1 (-30)
  let (t, aId) := Tape.leaf .empty (← buffer [2] #[tiny, small])
  let (t, bId) := Tape.leaf t (← buffer [2] #[tiny, small])
  let (t, cId) := Tape.leaf t (← buffer [2] #[1, 1])
  let (t, daId) := Tape.leaf t (← buffer [2] #[0, 0])
  let (t, dbId) := Tape.leaf t (← buffer [2] #[0, 0])
  let (t, dcId) := Tape.leaf t (← buffer [2] #[1, Float.scaleB 1 127])
  let (t, result) ← LibTorch.Tape.apply t "mulDivTangent" (Op.mulDivTangent (s := [2]))
    (aId, bId, cId, daId, dbId, dcId, ()) (pure .float32)
  let (y, ()) ← IO.ofExcept result
  let seed ← buffer [2] #[Float.scaleB 1 100, 1]
  let grads ← IO.ofExcept (Tape.backwardDenseAll t y seed)
  let some gc := grads[cId]? | throw <| IO.userError "tape: no mulDivTangent pullback to c"
  let expected := FloatArray.mk #[Float.scaleB 1 (-59), Float.scaleB 1 68]
  assertFloatArrayEq "tape: mulDivTangent pullback to c"
    (← LibTorch.Buffer.toFloatArrayIO gc.buffer) expected

/-- `Buffer.mulDivTangent` of native float16 and bfloat16 buffers is the CPU's at `Half` and
`BFloat16`: at `a = b = c = da = dc = 1` and `db = 2^-11` (`2^-8` in bfloat16) the sum `1 + db`
rounds to `1` and the tangent is `0`. -/
def checkHalfMulDivTangent : IO Unit := do
  for (tag, dtype, db) in [("float16", LibTorch.DType.float16, Float.scaleB 1 (-11)),
      ("bfloat16", .bfloat16, Float.scaleB 1 (-8))] do
    let one ← LibTorch.Buffer.ofFloatArrayIO (FloatArray.mk #[1]) dtype
    let small ← LibTorch.Buffer.ofFloatArrayIO (FloatArray.mk #[db]) dtype
    let tangent := LibTorch.Buffer.mulDivTangent one one one one small one
    assertFloatArrayEq s!"buffer: mulDivTangent in {tag}"
      (← LibTorch.Buffer.toFloatArrayIO tangent) (FloatArray.mk #[0])

/-- `Buffer.mulDivTangent` and `Buffer.mulDivTangentBackwardDivisor` of encoded buffers of the
configured format `α`, of `m` fraction bits and exponent bias `bias`, have the bits of
`Context.mulDivTangent` and `Context.mulDivTangentBackwardDivisor` at `α` on the CPU, in four
entries. With `A = 2 ^ bias` the largest power of two of `α`, the tangent is `A` at `a = da = A`
and `b = c = db = dc = 1`, where the sum `(A + A) - A` of its terms overflows, and `-2^-60` at
`a = b = 2^-80`, `c = 1`, `da = db = 0` and `dc = 2^100`; the pullback of `g` to `c` is `2^-59`
there at `g = 1` and at `dc = 1` and `g = 2^100`, and `2 ^ (bias - 59)` at `a = b = 2^-30`,
`c = g = 1`, `da = db = 0` and `dc = A`, where `dc + dc` overflows. -/
def checkConfiguredMulDivTangent.atFormat (tag : String) (α : Type) [Context α] [Kernel.Scalar α]
    (m bias : Nat) : IO Unit := do
  let .binary format := Kernel.Scalar.precision (α := α)
    | throw <| IO.userError s!"buffer: {tag} is not a configured format"
  let width := (Kernel.ScalarFormat.binary format).bytes
  let encode (xs : Array α) : ByteArray :=
    xs.foldl (fun out x => Bytes.pushWordLE out width (Numeric.Word.toBits x).toNat) .empty
  let power (k : Int) : α := Numeric.Word.ofNatBits ((k + bias).toNat * 2 ^ m)
  let zero : α := Numeric.Word.ofNatBits 0
  let A := power bias
  let (t, s, one) := (power (-80), power (-30), power 0)
  -- The entries of `a`, `b`, `c`, `da`, `db`, `dc` and `g`.
  let columns := #[#[A, t, t, s], #[one, t, t, s], #[one, one, one, one], #[A, zero, zero, zero],
    #[one, zero, zero, zero], #[one, power 100, one, A], #[one, one, power 100, one]]
  let entries := (Array.range 4).map fun i => columns.map (·[i]!)
  let tangents := entries.map fun x => Context.mulDivTangent x[0]! x[1]! x[2]! x[3]! x[4]! x[5]!
  let pullbacks := entries.map fun x =>
    Context.mulDivTangentBackwardDivisor x[6]! x[0]! x[1]! x[2]! x[3]! x[4]! x[5]!
  unless encode #[tangents[0]!, tangents[1]!, pullbacks[1]!, pullbacks[2]!, pullbacks[3]!] ==
      encode #[A, -power (-60), power (-59), power (-59), power (bias - 59)] do
    throw <| IO.userError s!"buffer: the CPU's mulDivTangent in {tag} is not the exact one"
  let buffers ← columns.mapM fun xs =>
    LibTorch.Buffer.ofEncodedIO (encode xs) format width.toUInt64
  let some (a, b, c, da, db, dc, g) := do
      pure (← buffers[0]?, ← buffers[1]?, ← buffers[2]?, ← buffers[3]?, ← buffers[4]?,
        ← buffers[5]?, ← buffers[6]?)
    | throw <| IO.userError "buffer: missing configured inputs"
  let tangent := LibTorch.Buffer.mulDivTangent a b c da db dc
  let pullback := LibTorch.Buffer.mulDivTangentBackwardDivisor g a b c da db dc
  unless (← LibTorch.Buffer.toEncodedIO tangent) == encode tangents do
    throw <| IO.userError s!"buffer: mulDivTangent in {tag} is not the CPU's"
  unless (← LibTorch.Buffer.toEncodedIO pullback) == encode pullbacks do
    throw <| IO.userError s!"buffer: mulDivTangentBackwardDivisor in {tag} is not the CPU's"

/-- `checkConfiguredMulDivTangent.atFormat` in configured binary32 and binary128. -/
def checkConfiguredMulDivTangent : IO Unit := do
  checkConfiguredMulDivTangent.atFormat "configured binary32"
    (FloatLib.Floats.ExecFloat.Binary 8 23) 23 127
  checkConfiguredMulDivTangent.atFormat "configured binary128"
    (FloatLib.Floats.ExecFloat.Binary 15 112) 112 16383

/-- The kernel `x[i] * y[0]` of two inputs, which reads its second input at index `0` at every
output index. -/
def scaleByFirst {α : Type} : Kernel.Expr α [.index] .scalar :=
  .binary .mul (.load 0 (.var .zero)) (.load 1 (.index 0))

/-- The bit patterns `xs` of `format` as bytes, each little-endian. -/
def formatWords (format : FloatLib.Floats.Formats.BinaryInterchange.FloatFormat) (xs : Array Nat) :
    ByteArray :=
  TorchLean.Bytes.pushWords .empty (Kernel.ScalarFormat.binary format).bytes id xs

/-- The bit patterns of `scaleByFirst` on the bit patterns `xs` and `ys` of `format`, computed by
the source semantics `Expr.eval` in the arithmetic of the format (`ScalarFormat.arithmetic`). -/
@[noinline, nospecialize] def scaleByFirstWords
    (format : FloatLib.Floats.Formats.BinaryInterchange.FloatFormat) (xs ys : Array Nat) :
    Except Kernel.Error (List Nat) :=
  let value (n : Nat) : FloatLib.Floats.Formats.BinaryInterchange.Model format :=
    ⟨BitVec.ofNat format.bitWidth n⟩
  (List.range xs.size).mapM fun i => do
    let y : FloatLib.Floats.Formats.BinaryInterchange.Model format ←
      Kernel.Expr.eval (Kernel.ScalarFormat.binary format).arithmetic
        (Kernel.Reader.ofArrays #[xs.map value, ys.map value]) (Kernel.Env.output i.toUInt64)
        scaleByFirst
    pure y.bits.toNat

/-- The launch of `scaleByFirst` in `format` on the bit patterns `xs` and the single bit pattern
`ys`, operands of different sizes, gives the bit patterns of `scaleByFirstWords` on resident
encoded buffers and on host bytes. On the buffers, the launch in `other`, a format of the same
width, and in native binary32 rejects them, and so does the launch without its second operand. -/
@[no_expose] def checkIndexedLaunch (name : String)
    (format other : FloatLib.Floats.Formats.BinaryInterchange.FloatFormat)
    (xs ys : Array Nat) : IO Unit := do
  let label := s!"graph: x[i] * y[0] in {name}"
  let expected ← match scaleByFirstWords format xs ys with
    | .ok words => pure (formatWords format words.toArray)
    | .error _ => throw <| IO.userError s!"{label}: the source semantics fails"
  let width := (Kernel.ScalarFormat.binary format).bytes.toUInt64
  let launch ← IO.ofExcept (Kernel.Launch.of (.binary format) id 2 scaleByFirst)
  let x ← LibTorch.Buffer.ofEncodedIO (formatWords format xs) format width
  let y ← LibTorch.Buffer.ofEncodedIO (formatWords format ys) format width
  let resident ← IO.ofExcept (launch.runBuffers #[x, y] xs.size.toUInt64)
  unless (← LibTorch.Buffer.toEncodedIO resident) == expected do
    throw <| IO.userError s!"{label}: the resident launch is not the source semantics"
  let host ← launch.runBytes #[formatWords format xs, formatWords format ys] xs.size.toUInt64
  unless host == expected do
    throw <| IO.userError s!"{label}: the host launch is not the source semantics"
  for (name, precision) in [("another format", Kernel.ScalarFormat.binary other),
      ("binary32", .native .binary32)] do
    let refused ← IO.ofExcept (Kernel.Launch.of precision id 2 scaleByFirst)
    Harness.refuses s!"{label} at {name}" "an input's format, width or storage is not the launch's"
      (IO.ofExcept (refused.runBuffers #[x, y] xs.size.toUInt64))
  Harness.refuses s!"{label} without its second operand" "1 operands for a launch of 2"
    (IO.ofExcept (launch.runBuffers #[x] xs.size.toUInt64))

/-- `checkIndexedLaunch` at binary16 and bfloat16, on the bit patterns of `1`, `-0` and `2.5` in
each. -/
def checkIndexedLaunches : IO Unit := do
  checkIndexedLaunch "binary16" .binary16 .bfloat16 #[0x3c00, 0x8000] #[0x4100]
  checkIndexedLaunch "bfloat16" .bfloat16 .binary16 #[0x3f80, 0x8000] #[0x4020]

/-- A call the native code must reject, with the message it must give. Each runs in its own
process (`TORCHLEAN_GRAPH_PROBE`), because a rejected pure call ends the process. The first three
pass `Buffer.mulDivTangent` or `Buffer.mulDivTangentBackwardDivisor`, which compute configured
formats on the host, a configured binary32 buffer stored in words of another width than
binary32's four bytes: two words of 8 bytes, each word followed by four zero bytes, beside buffers
of two 4-byte words (`padded`), whose host decoding would read the first padding word as the second
entry; two words of 2 bytes beside those (`narrow`), whose decoding would read past the storage; and
empty buffers of 8-byte words alone (`empty`). The last is a pooling of no channel whose three
spatial extents of `2^32 - 1` have more positions than a native size holds (`pool-extent`). -/
def refusals : List (String × String) :=
  [("padded", "encoded buffer: incompatible input storage"),
   ("narrow", "encoded buffer: incompatible input storage"),
   ("empty", "encoded buffer: incompatible input storage"),
   ("pool-extent", "shape size overflow")]

/-- Make the rejected call `name`; it must not return. -/
@[no_expose] def probe (name : String) : IO Unit := do
  let .binary format := Kernel.Scalar.precision (α := FloatLib.Floats.ExecFloat.Binary 8 23)
    | throw <| IO.userError "graph probe: binary32 is not a configured format"
  -- `n` words of `1` in binary32, each stored in `width` bytes: the word and zero bytes after it,
  -- or its low bytes.
  let ones (n width : Nat) : IO LibTorch.Buffer :=
    LibTorch.Buffer.ofEncodedIO ((List.range n).foldl
      (fun out _ => Bytes.pushWordLE out width 0x3f800000) .empty) format width.toUInt64
  let one ← ones 2 4
  let result ← match name with
    | "padded" => do
        let padded ← ones 2 8
        pure (LibTorch.Buffer.mulDivTangent padded one one one one one)
    | "narrow" => do
        let narrow ← ones 2 2
        pure (LibTorch.Buffer.mulDivTangentBackwardDivisor one one one one one one narrow)
    | "empty" => do
        let empty ← ones 0 8
        pure (LibTorch.Buffer.mulDivTangent empty empty empty empty empty empty)
    | "pool-extent" => do
        let extent := 2 ^ 32 - 1
        let empty ← LibTorch.Buffer.ofFloatArrayIO (FloatArray.mk #[])
        pure (LibTorch.Buffer.maxPool empty #[extent, extent, extent] #[1, 1, 1] #[1, 1, 1]
          #[0, 0, 0] #[0, 0, 0] #[1, 1, 1] 0 0)
    | other => throw <| IO.userError s!"unknown graph probe {other}"
  discard <| LibTorch.Buffer.toEncodedIO result
  throw <| IO.userError s!"graph probe {name} returned"

/-- Run every graph and tape check of this file. -/
def run : IO Unit := do
  checkSlice
  checkBatchedMaxPool
  checkPoolsWithoutChannel
  checkSmoothMaxPool
  checkEdges
  checkEmptySlicePullback
  checkConfiguredEmptySlice
  checkConv
  checkConvPullback
  checkConvPaddedEmpty
  checkConvAgainstRule
  checkEagerConv
  checkEagerConvTranspose
  checkEagerLinear
  checkEagerPools
  checkWideAttributes
  checkConvMalformed
  checkBatchNormRunning
  checkBatchNormAxes
  checkDetach
  checkStraightThrough
  checkOperatorRunner
  checkResidentPaths
  checkCustom
  checkResidentFormats
  checkGeneralEntries
  checkCatAgainstRule
  checkProductBroadcasts
  checkPlacedBroadcasts
  checkDivisorTangent
  checkMulDivTangent
  checkMulDivTangentPullback
  checkHalfMulDivTangent
  checkConfiguredMulDivTangent
  checkIndexedLaunches
  Harness.Process.checkRefusals "graph" "TORCHLEAN_GRAPH_PROBE" refusals
    (env := #[("TORCHLEAN_REQUIRE_CUDA", some "1")])
  IO.println s!"  graph evaluation: registered operators run by their CUDA entries, \
    {refusals.length} native refusals checked"
  IO.println "  operator graphs: operator-runner checks passed"

end TorchLeanTest.CUDA.Graph
