/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.Activation
public import TorchLean.NN.LibTorch.Indexing
public import TorchLean.CUDA.LibTorch.ConvPool
public import TorchLean.CUDA.LibTorch.ConvWindows
public import TorchLean.NN.LibTorch.Attention
public import TorchLean.NN.LibTorch.Fourier
public import TorchLean.CUDA.LibTorch.Broadcast
public import TorchLean.Tensor.Axes
public import TorchLean.Tensor.Op.Args
public import TorchLean.NN.Backend.LibTorch
public import TorchLean.Tensor.Op.Table.Rule

/-!
# The CUDA implementation table

`LibTorch.OpKernel.ofOp op` is the CUDA implementation of the registered operator `op`, attributes
included, or `none` where LibTorch has none. `LibTorch.Tape.apply` records an operator on the CUDA
tape `Tape SomeBuffer` through its entry. An entry holds what the operator needs on the device: the
LibTorch kernel calls, the checks of shapes against the `UInt32` ABI, the node with its parents and
gradient flag and the workspace the node keeps for its backward (released with the tape). The
entries are private to this module.

The backward closures return fresh gradient buffers, which the tape's gradient accumulator owns.
A temporary buffer is freed with its last reference.
-/

public section

open TorchLean.Shape (size)

namespace TorchLean
namespace LibTorch

/-- The CUDA implementation of one registered operator with its attributes. Its parents
(`Port.Args (fun _ => Nat) (Tensor Float ·)`) are a tape node for a value or detached port, a host
tensor of `Float` for a frozen port and the host tensor for an index, Boolean or integer port. Its
outputs (`Port.Outs (fun _ => Nat)`) are a tape node for a value port and the host tensor for an
index, Boolean or integer port. -/
structure OpKernel (ins outs : List Port) where
  /-- Record the operator on the tape from its parents under the node label given, reading the
  session's buffer format only where it creates a buffer without inputs. It returns the
  extended tape with the outputs, or the tape it was given with the error, and throws no
  exception. An entry reads each node from the tape before it appends it and keeps no second
  reference to the tape across an append, so each append updates the node array in place. -/
  record : Tape SomeBuffer → String → IO LibTorch.DType →
    Port.Args (fun _ => Nat) (Tensor Float ·) ins →
    IO (Tape SomeBuffer × Result (Port.Outs (fun _ => Nat) outs))
  /-- Whether the entry runs on buffers of a configured scalar format (`Buffer.format?`). -/
  configuredFormats : Bool := false
  /-- The entry's contract, built with the builders of `Backend.LibTorch` or, for
  multi-head attention, `Backend.LibTorch.multiheadAttentionContract`: name, trust level, forward
  and VJP support, layout, notes on its shape, layout, value and VJP claims, and numerical policy.
  `detach`'s entry, which no planner selects, has none. -/
  contract? : Option Backend.KernelContract

/-- `.ok ()` when the native `Buffer.divCount` boundary accepts a division of a `dtype` buffer by
`count`, and otherwise the error of the kernel `op`. The boundary aborts the process on a binary32,
binary16 or bfloat16 count of `2 ^ 29` or more, a binary64 count of `2 ^ 53` or more and an encoded
buffer, so the means, losses and normalizations below run this check first. -/
def checkDivCount (op : String) (dtype : DType) (count : Nat) : Result Unit :=
  match dtype with
  | .float32 =>
    if count < 2 ^ 29 then pure ()
    else throw s!"autograd: cuda: {op}: a binary32 count must be below 2^29, got {count}"
  | .float16 | .bfloat16 =>
    if count < 2 ^ 29 then pure ()
    else throw s!"autograd: cuda: {op}: a 16-bit count must be below 2^29, got {count}"
  | .float64 =>
    if count < 2 ^ 53 then pure ()
    else throw s!"autograd: cuda: {op}: a binary64 count must be below 2^53, got {count}"
  | .encoded =>
    throw s!"autograd: cuda: {op}: a binary16, bfloat16, binary32 or binary64 buffer is required"

/-- `.ok ()` unless `reproducible` and an operand among `operands` has no reproducible matrix
product, which exists in binary32 and binary64 only (`Buffer.withMatmulSource`). Its native
boundary ends the process on a binary16, bfloat16 or encoded operand, so the entries with products
run this check first. -/
def checkReproducibleProduct (op : String) (reproducible : Bool) (operands : List Buffer) :
    Result Unit :=
  if reproducible then
    operands.forM fun operand => match Buffer.dtype operand with
      | .float32 | .float64 => pure ()
      | .float16 | .bfloat16 => throw s!"autograd: cuda: {op}: the reproducible matrix product \
          supports binary32 and binary64 only; binary16 and bfloat16 buffers need \
          reproducibleMatmul off"
      | .encoded => throw s!"autograd: cuda: {op}: the reproducible matrix product needs \
          binary32 or binary64 buffers, not encoded ones"
  else pure ()

namespace OpKernel

open Backend.LibTorch Coverage
open TorchLean.Tape (Node)

/-- `t` with `node` appended and the node as the one output, or `t` with the error. An entry
reads its node from the tape before it appends it, so the append updates the node array in
place. -/
@[inline] private def appendValue {s : Shape} (t : Tape SomeBuffer) :
    Result (Node SomeBuffer) → Tape SomeBuffer × Result (Port.Outs (fun _ => Nat) [.value s])
  | .ok node => let (t, id) := t.addNode node; (t, .ok (id, ()))
  | .error message => (t, .error message)

/-- An entry whose recording is pure and returns one value node: `node` reads the node from the
tape, which it does not extend, and the entry appends it. A failed recording returns the tape it
was given. -/
@[inline] private def ofResult {ins : List Port} {s : Shape}
    (contract? : Option Backend.KernelContract)
    (node : Tape SomeBuffer → String → Port.Args (fun _ => Nat) (Tensor Float ·) ins →
      Result (Node SomeBuffer))
    (configuredFormats : Bool := false) : OpKernel ins [.value s] where
  record t name _ args := pure (appendValue t (node t name args))
  configuredFormats
  contract?

/-- The recording of an entry with several nodes: it extends the tape, or fails with the tape as it
stands. -/
private abbrev Recording := EStateM String (Tape SomeBuffer)

/-- Append the node that `node` reads from the tape, and return its id. -/
@[inline] private def Recording.append (node : Tape SomeBuffer → Result (Node SomeBuffer)) :
    Recording Nat := fun t => match node t with
  | .ok node => let (t, id) := t.addNode node; .ok id t
  | .error message => .error message t

/-- Run the steps of an entry with several nodes on `t`, a tape of `size` nodes: the tape they
extend with the outputs, or the first `size` nodes of the tape with the error. The size is an
argument, read before the steps take the tape; read in the error arm, it would keep a second
reference to the tape across the steps, and each append would copy the node array. -/
@[noinline] private def recordSteps {α : Type} (size : Nat)
    (steps : Tape SomeBuffer → IO (Tape SomeBuffer × Result α)) (t : Tape SomeBuffer) :
    IO (Tape SomeBuffer × Result α) := do
  let (t, result) ← steps t
  pure <| match result with
    | .ok outputs => (t, .ok outputs)
    | .error message => ({ nodes := t.nodes.shrink size }, .error message)

/-- An entry whose recording is pure and appends several nodes, the last of them its value. A
failed recording returns the tape it was given, without the nodes appended before it failed. -/
@[inline] private def ofRecording {ins : List Port} {s : Shape}
    (contract? : Option Backend.KernelContract)
    (steps : String → Port.Args (fun _ => Nat) (Tensor Float ·) ins → Recording Nat)
    (configuredFormats : Bool := false) : OpKernel ins [.value s] where
  record t name _ args :=
    recordSteps t.size (fun t => pure <| match steps name args t with
      | .ok id t => (t, .ok (id, ()))
      | .error message t => (t, .error message)) t
  configuredFormats
  contract?

/-- `ofRecording` for an entry with matrix products: the recording reads once whether they are the
reproducible product (`getReproducibleMatmul`) and passes it to `steps`, whose values and
pullbacks then use it. With the reproducible product, a parent that it does not run on is an error
(`checkReproducibleProduct`). -/
@[inline] private def ofProducts {ins : List Port} {s : Shape}
    (contract? : Option Backend.KernelContract)
    (steps : Bool → String → Port.Args (fun _ => Nat) (Tensor Float ·) ins → Recording Nat) :
    OpKernel ins [.value s] where
  record t name dtype args := do
    let reproducible ← getReproducibleMatmul
    let parents := ((Port.Args.refs (κ := Nat) (fun id => id) ins args).filterMap id).filterMap
      fun id => (t.getValue? id).map (·.buffer)
    match checkReproducibleProduct name reproducible parents with
    | .error message => pure (t, .error message)
    | .ok () => (ofRecording contract? (steps reproducible)).record t name dtype args
  contract?

/-! ## Shared helpers -/

/-- Fold the leading axes into a row count and keep the last axis as the column count, for the row
kernels. A scalar, an empty last axis or an empty leading fold is an error. -/
private def foldRowsColsLastAxis (s : Shape) : Result (UInt32 × UInt32) := do
  match s.reverse with
  | [] =>
      throw "autograd: softmax: scalar input is not supported"
  | cols :: restRev =>
      let rowsFold : Nat := restRev.foldl (init := 1) (fun acc d => acc * d)
      if cols = 0 then
        throw "autograd: softmax: last dimension is 0"
      else if rowsFold = 0 then
        throw "autograd: softmax: folded leading dimension is 0"
      else
        let some rows32 := Bytes.toUInt32? rowsFold | throw SomeBuffer.tooLarge
        let some cols32 := Bytes.toUInt32? cols | throw SomeBuffer.tooLarge
        pure (rows32, cols32)

/-- The same buffer at another shape of equal size, as a view the node does not own. The pullback
copies the cotangent. -/
@[inline] private def reshapeNode (s t : Shape) (tape : Tape SomeBuffer) (name : String) (x : Nat) :
    Result (Node SomeBuffer) :=
  Tape.unary tape name x s t (fun x => x) (fun _x dLdy => Buffer.copy dLdy) (ownsValue := false)

/-- A scalar buffer broadcast to `outShape`, the pullback of a reduction to a scalar. -/
private def broadcastScalarToShape (g : Buffer) (outShape : Shape) : Buffer :=
  Buffer.broadcastTo g #[] outShape.toArray
    (Broadcast.axisMap (s := .scalar) (t := outShape) Fin.elim0)

/-! ## Elementwise entries -/

private def add {s : Shape} : OpKernel [.value s, .value s] [.value s] :=
  ofResult (pointwiseContract "add" elementwise .torchLeanTape) (configuredFormats := true)
      fun t name (a, b, ()) =>
    Tape.binary t name a b s s s Buffer.add (fun _a _b dLdy => Buffer.duplicate dLdy)

private def sub {s : Shape} : OpKernel [.value s, .value s] [.value s] :=
  ofResult (pointwiseContract "sub" elementwise .torchLeanTape) (configuredFormats := true)
      fun t name (a, b, ()) =>
    Tape.binary t name a b s s s Buffer.sub fun _a _b dLdy => (Buffer.copy dLdy, Buffer.neg dLdy)

private def mul {s : Shape} : OpKernel [.value s, .value s] [.value s] :=
  ofResult (pointwiseContract "mul" elementwise .torchLeanTape) (configuredFormats := true)
      fun t name (a, b, ()) =>
    Tape.binary t name a b s s s Buffer.mul fun a b dLdy => (Buffer.mul dLdy b, Buffer.mul dLdy a)

/-- Division with the CPU rule's pullbacks `g / b` and `-(Context.mulDivSquare g a 1 b)`
(`Buffer.mulDivSquare`), formed from `g`, `a` and `b` without the quotient `a / b`, which can
underflow where `-g a / b²` is normal. -/
private def div {s : Shape} : OpKernel [.value s, .value s] [.value s] :=
  ofResult (pointwiseContract "div" empty .torchLeanTape) (configuredFormats := true)
      fun t name (a, b, ()) =>
    Tape.binary t name a b s s s Buffer.div fun a b dLdy =>
      let da := Buffer.div dLdy b
      let scaled := Buffer.mulDivSquare dLdy a (Buffer.onesLike b) b
      let db := Buffer.neg scaled
      (da, db)

/-- `Algebraic.mulDiv a b c` by `Buffer.mulDiv`, with the CPU rule's pullbacks `mulDiv g b c`,
`mulDiv g a c` and `-(mulDivSquare g a b c)` (`Buffer.mulDivSquare`), formed from `a`, `b` and `c`
without the value `a b / c`, which can underflow. -/
private def mulDiv {s : Shape} : OpKernel [.value s, .value s, .value s] [.value s] :=
  ofResult (pointwiseContract "mulDiv" empty .torchLeanTape) (configuredFormats := true)
      fun t name (aId, bId, cId, ()) => do
    let a ← Tape.requireValue t aId s
    let b ← Tape.requireValue t bId s
    let c ← Tape.requireValue t cId s
    unless Buffer.storedFormat a == Buffer.storedFormat b &&
        Buffer.storedFormat a == Buffer.storedFormat c do
      throw "autograd: mulDiv operands have different dtypes"
    let node : Node SomeBuffer :=
      { name := some name
        value := { shape := s, buffer := Buffer.mulDiv a b c }
        requiresGrad := (t.getNode? aId).any (·.requiresGrad) ||
          (t.getNode? bId).any (·.requiresGrad) || (t.getNode? cId).any (·.requiresGrad)
        parents := #[aId, bId, cId]
        backward := fun dLdyAny => do
          let dLdy ← dLdyAny.validateAt s
          let da := Buffer.mulDiv dLdy.buffer b c
          let db := Buffer.mulDiv dLdy.buffer a c
          let scaled := Buffer.mulDivSquare dLdy.buffer a b c
          let dc := Buffer.neg scaled
          pure #[(0, { shape := s, buffer := da }), (1, { shape := s, buffer := db }),
            (2, { shape := s, buffer := dc })] }
    pure node

/-- `Context.mulDivTangent a b c da db dc` by `Buffer.mulDivTangent`, with the CPU rule's
pullbacks: `T g b c 0 db dc` and `T g a c 0 da dc` to `a` and `b`, with `T` the operator,
`Buffer.mulDivTangentBackwardDivisor g a b c da db dc` to `c`, and `mulDiv g b c`,
`mulDiv g a c` and `-(mulDivSquare g a b c)` to `da`, `db` and `dc`. -/
private def mulDivTangent {s : Shape} :
    OpKernel [.value s, .value s, .value s, .value s, .value s, .value s] [.value s] :=
  ofResult (pointwiseContract "mulDivTangent" empty .torchLeanTape) (configuredFormats := true)
      fun t name (aId, bId, cId, daId, dbId, dcId, ()) => do
    let ids := #[aId, bId, cId, daId, dbId, dcId]
    let a ← Tape.requireValue t aId s
    let b ← Tape.requireValue t bId s
    let c ← Tape.requireValue t cId s
    let da ← Tape.requireValue t daId s
    let db ← Tape.requireValue t dbId s
    let dc ← Tape.requireValue t dcId s
    unless #[b, c, da, db, dc].all fun x => Buffer.storedFormat a == Buffer.storedFormat x do
      throw "autograd: mulDivTangent operands have different dtypes"
    let node : Node SomeBuffer :=
      { name := some name
        value := { shape := s, buffer := Buffer.mulDivTangent a b c da db dc }
        requiresGrad := ids.any fun id => (t.getNode? id).any (·.requiresGrad)
        parents := ids
        backward := fun dLdyAny => do
          let dLdy ← dLdyAny.validateAt s
          let g := dLdy.buffer
          let zero := Buffer.zerosLike g
          let ga := Buffer.mulDivTangent g b c zero db dc
          let gb := Buffer.mulDivTangent g a c zero da dc
          let gc := Buffer.mulDivTangentBackwardDivisor g a b c da db dc
          let gda := Buffer.mulDiv g b c
          let gdb := Buffer.mulDiv g a c
          let square := Buffer.mulDivSquare g a b c
          let gdc := Buffer.neg square
          let grads := #[ga, gb, gc, gda, gdb, gdc]
          pure <| grads.mapIdx fun k buffer => (k, { shape := s, buffer := buffer }) }
    pure node

/-- Squaring with the CPU rule's pullback `Algebraic.mulDiv x g (1 / 2)` (`Buffer.squareBackward`),
`2 x g` rounded once at finite operands, where `(2 x) g` overflows and `x g + x g` underflows at
some of them. -/
private def square {s : Shape} : OpKernel [.value s] [.value s] :=
  ofResult (pointwiseContract "square" elementwise .torchLeanTape) (configuredFormats := true)
      fun t name (x, ()) =>
    Tape.unary t name x s s (fun x => Buffer.mul x x) Buffer.squareBackward

/-- Direct negation, preserving signed zero, with the sign-reversing pullback. -/
private def neg {s : Shape} : OpKernel [.value s] [.value s] :=
  ofResult (pointwiseContract "neg" empty .torchLeanTape) (configuredFormats := true)
      fun t name (x, ()) =>
    Tape.unary t name x s s Buffer.neg fun _ seed => Buffer.neg seed

private def scale {s : Shape} : OpKernel [.value s, .frozen []] [.value s] :=
  ofResult (pointwiseContract "scale" elementwise .torchLeanTape) fun t name (x, c, ()) =>
    Tape.unary t name x s s (fun x => Buffer.scale x c.item) fun _x dLdy => Buffer.scale dLdy c.item

private def abs {s : Shape} : OpKernel [.value s] [.value s] :=
  ofResult (pointwiseContract "abs" elementwise .backend) fun t name (x, ()) =>
    Tape.unary t name x s s Buffer.abs Buffer.absBackward

private def sqrt {s : Shape} (policy : Tensor.SqrtPolicy) : OpKernel [.value s] [.value s] :=
  ofResult (pointwiseContract "sqrt" elementwise .backend) fun t name (x, ()) =>
    Tape.unary t name x s s (Buffer.sqrt · policy) (Buffer.sqrtBackward · · policy)

private def clamp {s : Shape} : OpKernel [.value s, .frozen [], .frozen []] [.value s] :=
  ofResult (pointwiseContract "clamp" elementwise .backend) fun t name (x, lo, hi, ()) =>
    Tape.unary t name x s s (fun x => Buffer.clamp x lo.item hi.item)
      fun x dLdy => Buffer.clampBackward x dLdy lo.item hi.item

private def nanToNum {s : Shape} :
    OpKernel [.value s, .frozen [], .frozen [], .frozen []] [.value s] :=
  ofResult (pointwiseContract "nan_to_num" elementwise .backend)
      fun t name (x, nan, posinf, neginf, ()) =>
    Tape.unary t name x s s (fun x => Buffer.nanToNum x nan.item posinf.item neginf.item)
      Buffer.nanToNumBackward

/-- The maximum of two parents. Distinct parents split ties as `Buffer.maximumBackward` does, and
one node at both positions receives the upstream gradient once. -/
private def maximum {s : Shape} : OpKernel [.value s, .value s] [.value s] :=
  ofResult (pointwiseContract "max" elementwise .backend) fun t name (a, b, ()) =>
    if a == b then
      Tape.unary t name a s s (fun x => Buffer.maximum x x) fun _ seed => Buffer.scale seed 1.0
    else
      Tape.binary t name a b s s s Buffer.maximum Buffer.maximumBackward

/-- The minimum of two parents, with the tie and repeated-parent conventions of `maximum`. -/
private def minimum {s : Shape} : OpKernel [.value s, .value s] [.value s] :=
  ofResult (pointwiseContract "min" elementwise .backend) fun t name (a, b, ()) =>
    if a == b then
      Tape.unary t name a s s (fun x => Buffer.minimum x x) fun _ seed => Buffer.scale seed 1.0
    else
      Tape.binary t name a b s s s Buffer.minimum Buffer.minimumBackward

/-- `Op.select`: the entry of the first value where the host condition holds and of the second
elsewhere (`Buffer.select`), each copied. The pullbacks are `Tensor.selectBackward`'s, the
cotangent where the parent is selected and `+0` elsewhere, and one node at both positions receives
their sum. The node keeps the uploaded condition as workspace. -/
private def select {s : Shape} : OpKernel [.bool s, .value s, .value s] [.value s] :=
  ofResult (pointwiseContract "select" elementwise .torchLeanTape)
      fun t name (condition, xId, yId, ()) => do
    let x ← Tape.requireValue t xId s
    let y ← Tape.requireValue t yId s
    unless Buffer.storedFormat x == Buffer.storedFormat y do
      throw "autograd: select operands have different dtypes"
    let holds := Buffer.ofFloatArray (flattenBoolMask condition) x.dtype
    let node : Node SomeBuffer :=
      { name := some name
        value := { shape := s, buffer := Buffer.select holds x y }
        requiresGrad :=
          (t.getNode? xId).any (·.requiresGrad) || (t.getNode? yId).any (·.requiresGrad)
        parents := #[xId, yId]
        workspace := #[holds].map SomeBuffer.ofWorkspace
        backward := fun seed => do
          let seed ← seed.validateAt s
          let zero := Buffer.zerosLike seed.buffer
          let dx := Buffer.select holds seed.buffer zero
          let dy := Buffer.select holds zero seed.buffer
          pure #[(0, { shape := s, buffer := dx }), (1, { shape := s, buffer := dy })] }
    pure node

private def relu {s : Shape} : OpKernel [.value s] [.value s] :=
  ofResult (primitiveContract "relu" elementwise
      "ReLU forward follows the pointwise activation contract."
      "ReLU VJP is checked through runtime autograd tests."
      .backend .notApplicable) fun t name (x, ()) =>
    Tape.unary t name x s s Buffer.relu Buffer.reluBackward

/-- Exponential from the vendor math library. The pullback recomputes `exp x` as a temporary. -/
private def exp {s : Shape} : OpKernel [.value s] [.value s] :=
  ofResult (vendorMathContract "exp" elementwise .torchLeanTape) fun t name (x, ()) =>
    Tape.unary t name x s s Buffer.exp fun x dLdy =>
      let ex := Buffer.exp x
      Buffer.mul dLdy ex

/-- Sine, with angles measured in radians, from the vendor math library. -/
private def sin {s : Shape} : OpKernel [.value s] [.value s] :=
  ofResult (vendorMathContract "sin" empty .torchLeanTape) fun t name (x, ()) =>
    Tape.unary t name x s s Buffer.sin fun x dLdy =>
      let derivative := Buffer.cos x
      Buffer.mul derivative dLdy

/-- Cosine, with angles measured in radians, from the vendor math library. -/
private def cos {s : Shape} : OpKernel [.value s] [.value s] :=
  ofResult (vendorMathContract "cos" empty .torchLeanTape) fun t name (x, ()) =>
    Tape.unary t name x s s Buffer.cos fun x dLdy =>
      let sine := Buffer.sin x
      let derivative := Buffer.scale sine (-1.0)
      Buffer.mul derivative dLdy

/-- The hyperbolic sine from the vendor math library. -/
private def sinh {s : Shape} : OpKernel [.value s] [.value s] :=
  ofResult (vendorMathContract "sinh" elementwise .torchLeanTape) fun t name (x, ()) =>
    Tape.unary t name x s s Buffer.sinh fun x dLdy =>
      let derivative := Buffer.cosh x
      Buffer.mul derivative dLdy

/-- The hyperbolic cosine from the vendor math library. -/
private def cosh {s : Shape} : OpKernel [.value s] [.value s] :=
  ofResult (vendorMathContract "cosh" elementwise .torchLeanTape) fun t name (x, ()) =>
    Tape.unary t name x s s Buffer.cosh fun x dLdy =>
      let derivative := Buffer.sinh x
      Buffer.mul derivative dLdy

/-- The natural logarithm from the vendor math library, with IEEE 754 values outside the positive
reals (`-inf` at zero, NaN below it). -/
private def log {s : Shape} : OpKernel [.value s] [.value s] :=
  ofResult (vendorMathContract "log" elementwise .torchLeanTape) fun t name (x, ()) =>
    Tape.unary t name x s s Buffer.log fun x dLdy => Buffer.div dLdy x

private def reciprocal {s : Shape} : OpKernel [.value s] [.value s] :=
  ofResult (pointwiseContract "inv" elementwise .torchLeanTape) fun t name (x, ()) =>
    Tape.unary t name x s s Buffer.reciprocal fun x dLdy =>
      let negative := Buffer.neg dLdy
      let quotient := Buffer.div negative x
      Buffer.div quotient x

/-- The smooth logarithm surrogate `log (softplus x + ε)` for an `ε` that stays positive after
conversion to the input dtype. Nothing here checks that condition. -/
private def safeLogSoftplus {s : Shape} : OpKernel [.value s, .frozen []] [.value s] :=
  ofResult (pointwiseContract "safe_log" elementwise .torchLeanTape) fun t name (x, ε, ()) => do
    let ε := ε.item
    let n ← SomeBuffer.numelU32 s
    Tape.unary t name x s s
      (fun x =>
        let epsBuf := Buffer.full n ε (Buffer.dtype x)
        let sp := Buffer.softplus x n
        let denom := Buffer.add sp epsBuf
        Buffer.log denom)
      fun x dLdy =>
        let epsBuf := Buffer.full n ε (Buffer.dtype x)
        let sp := Buffer.softplus x n
        let denom := Buffer.add sp epsBuf
        let sig := Buffer.sigmoid x
        let dlog := Buffer.div sig denom
        Buffer.mul dLdy dlog

/-- Sigmoid with the native input-based pullback, both from the vendor math library's
exponential. -/
private def sigmoid {s : Shape} : OpKernel [.value s] [.value s] :=
  ofResult (vendorMathContract "sigmoid" elementwise .backend) fun t name (x, ()) =>
    Tape.unary t name x s s Buffer.sigmoid Buffer.sigmoidBackward

/-- Tanh with the native input-based pullback, both from the vendor math library. -/
private def tanh {s : Shape} : OpKernel [.value s] [.value s] :=
  ofResult (vendorMathContract "tanh" elementwise .backend) fun t name (x, ()) =>
    Tape.unary t name x s s Buffer.tanh Buffer.tanhBackward

/-- SiLU as one node. ATen evaluates the split-exponential value and the local pullback, both with
the vendor math library's exponential. -/
private def silu {s : Shape} : OpKernel [.value s] [.value s] :=
  ofResult (vendorMathContract "silu" elementwise .backend) fun t name (x, ()) =>
    Tape.unary t name x s s Buffer.silu Buffer.siluBackward

/-- The contract of the `gelu` entry, with the qualifications of its value and VJP. -/
private def geluContract : Backend.KernelContract :=
  let c := primitiveContract
    "gelu"
    elementwise
    ("GELU's staged formula in `Activation.geluTanh`'s order with its constants, using CUDA " ++
      "vendor transcendental operations; bit equality with the Lean reference, which is the " ++
      "specification, is not guaranteed (binary32 sample: 12 of 15 IR inputs equal, " ++
      "3 one ulp away).")
    ("GELU VJP in `Activation.geluTanhDeriv`'s order with the vendor `exp`, keeping the " ++
      "squared reciprocal cosh where it is subnormal or zero instead of `tanhDeriv`'s replay, " ++
      "checked through runtime autograd tests.")
    .backend .notApplicable
  { c with
    valueNote.qualification :=
      "staged formula with CUDA vendor transcendental operations; bit equality with the Lean " ++
        "reference, which is the specification, is not guaranteed (binary32 sample: " ++
        "12 of 15 IR inputs equal, 3 one ulp away)"
    vjpNote.qualification :=
      "`Activation.geluTanhDeriv`'s order with the CUDA vendor `exp` and without " ++
        "`tanhDeriv`'s replay where the squared reciprocal cosh is subnormal or zero, so not " ++
        "bit-exact to the Lean reference, which is the specification" }

/-- Tanh-approximate GELU as one node, which need not be one GPU kernel launch: the staged formula
of `Activation.geluTanh` (its order and constants) with vendor transcendental operations, bit
equality with the Lean reference not guaranteed, and the pullback (`staged_gelu_backward`) in the
order of `Activation.geluTanhDeriv` with the vendor `exp` and no `tanh`, except that where
the squared reciprocal cosh of `u = β (x + κ x³)` is subnormal or zero (`|u|` above about
`64 ln 2` in binary32 and `512 ln 2` in binary64) it keeps that square, which
`TorchLean.Numeric.tanhDeriv` replaces by `4 q^4 / (1 + q^4)^2` at the rounded
`q = exp (-|u| / 2)`, rounded once. On a 15-input binary32
sample, 12 outputs agree with the reference and three differ by one ulp, which is neither a global
bound nor a gradient measurement. -/
private def gelu {s : Shape} : OpKernel [.value s] [.value s] :=
  ofResult geluContract fun t name (x, ()) =>
    Tape.unary t name x s s (Buffer.gelu · .tanh) (Buffer.geluBackward · · .tanh)

/-- Softplus at the frozen `beta` without a threshold (`Op.softplus .smooth`), in the branches of
`Activation.softplusWith`: at `y = x * beta` (`Buffer.scale`) and `t = log1p (exp (-|y|)) / beta`,
with the vendor math library's `exp` and `log1p` and one IEEE division by `beta` in the dtype, it is
`x + t` where `y > 0` and `t` elsewhere, a NaN `y` included. Its pullback multiplies by the CUDA
sigmoid of `y`, which calls the vendor `exp`, or by `+0` where `beta` rounds to zero in the dtype
(`DType.round`), as `1e-50` does in binary32, where the rule's slope is `0`. The linear tail runs on
its generated entry (`LibTorch.OpKernel.generated`). -/
private def softplus {s : Shape} : OpKernel [.value s, .frozen []] [.value s] :=
  ofResult (vendorMathContract "softplus" elementwise .torchLeanTape) fun t name (x, beta, ()) => do
    let n ← SomeBuffer.numelU32 s
    let beta := beta.item
    Tape.unary t name x s s
      (fun x =>
        let y := Buffer.scale x beta
        let tail := Buffer.div (Buffer.log1p (Buffer.exp (Buffer.neg (Buffer.abs y))))
          (Buffer.full n beta (Buffer.dtype x))
        Buffer.select (Buffer.gt y (Buffer.full n 0.0 (Buffer.dtype x))) (Buffer.add x tail) tail)
      fun x dLdy => Buffer.mul dLdy <|
        if (Buffer.dtype x).round beta == 0 then Buffer.full n 0.0 (Buffer.dtype x)
        else Buffer.sigmoid (Buffer.scale x beta)

/-- The binary cross-entropy of logits `x` against a target `y`, unreduced, as
`Tensor.binaryCrossEntropyWithLogits`: `y softplus (-x) + (1 - y) softplus x`, each term selected
to zero where its weight is zero (`Buffer.mask`, which also discards a NaN product there). The
pullbacks are `g ((1 - y) σ(x) - y σ(-x))` and `-(x g)`. The softplus and the sigmoids are the
vendor math library's. -/
private def binaryCrossEntropyWithLogits {s : Shape} :
    OpKernel [.value s, .value s] [.value s] :=
  ofResult (vendorMathContract "binary_cross_entropy_with_logits"
      (full "TorchLeanTest.CUDA.LogisticRegression") .torchLeanTape) fun t name (x, y, ()) => do
    let n ← SomeBuffer.numelU32 s
    Tape.binary t name x y s s s
      (fun x y =>
        let ones := Buffer.full n 1.0 (Buffer.dtype x)
        let complement := Buffer.sub ones y
        let negX := Buffer.neg x
        let spNeg := Buffer.softplus negX n
        let spPos := Buffer.softplus x n
        let weightedNeg := Buffer.mul y spNeg
        let weightedPos := Buffer.mul complement spPos
        let keptNeg := Buffer.mask weightedNeg y
        let keptPos := Buffer.mask weightedPos complement
        Buffer.add keptNeg keptPos)
      fun x y dLdy =>
        let ones := Buffer.full n 1.0 (Buffer.dtype x)
        let complement := Buffer.sub ones y
        let negX := Buffer.neg x
        let sigPos := Buffer.sigmoid x
        let sigNeg := Buffer.sigmoid negX
        let towardOne := Buffer.mul complement sigPos
        let towardZero := Buffer.mul y sigNeg
        let slope := Buffer.sub towardOne towardZero
        let dx := Buffer.mul slope dLdy
        let product := Buffer.mul x dLdy
        (dx, Buffer.neg product)

/-! ## Normalization, softmax, losses and the affine layer -/

/-- Weighted logits cross-entropy along `dim` with its two native pullbacks, the mean over the
fibers along `dim` at `.mean` and their sum at `.sum`. -/
private def crossEntropy {s : Shape} (dim : Fin s.rank) (reduction : Loss.Reduction) :
    OpKernel [.value s, .value s] [.value .scalar] :=
  ofResult (primitiveContract "cross_entropy" empty
      "Weighted log-probabilities retain original logits for overflow reconstruction."
      "TorchLean selects both pullbacks; ATen evaluates their numerical formulas."
      .backend .implementationDefined) fun t name (logits, target, ()) => do
    Tape.validateU32Dimensions "cross_entropy" s.toArray
    let some axis32 := Bytes.toUInt32? dim.val | throw SomeBuffer.tooLarge
    let mean := reduction == .mean
    if mean then
      checkDivCount "cross_entropy" (Buffer.dtype (← Tape.requireValue t logits s))
        (s.size / s.extent dim)
    Tape.binary t name logits target s s Shape.scalar
      (fun logits target => Buffer.crossEntropy logits target s.toArray axis32 mean)
      (fun logits target seed => Buffer.crossEntropyBackward logits target seed s.toArray
        axis32 mean)

/-- `Context.orFinite` at each entry of two buffers of one length and dtype: the entry of `a` where
it is finite, else that of `b` where that is finite, else that of `a`, each copied. An entry times
zero is a NaN exactly where the entry is not finite, and `Buffer.select` reads a NaN condition as
nonzero. -/
private def orFiniteEach (a b : Buffer) : Buffer :=
  Buffer.select (Buffer.scale a 0.0) (Buffer.select (Buffer.scale b 0.0) a b) a

/-- Whether an entry of one of `buffers` is infinite or NaN, read from one device flag
(`Buffer.isMaxAbsNonfinite`): an entry times zero is a NaN exactly at such an entry and a zero at
a finite one, so the binary64 sum of every such product is a NaN exactly then. -/
private def anyNonfinite (buffers : Array Buffer) : Bool :=
  let zeroSum := fun b => Buffer.cast (Buffer.reduceSum (Buffer.scale b 0.0)) .float64
  match buffers.toList.map zeroSum with
  | [] => false
  | first :: rest => Buffer.isMaxAbsNonfinite (rest.foldl Buffer.add first)

/-- `v` divided by the power of two `p`, below `2 ^ 53`, at each entry: the exact quotient rounded
once to `v`'s dtype (`Algebraic.divNat`). The division runs in binary64 (`Buffer.divCount`), where
the quotient of a narrower dtype's entry is exact, so its one rounding is the cast back. -/
private def divPowerOfTwo (v : Buffer) (p : Nat) : Buffer :=
  Buffer.cast (Buffer.divCount (Buffer.cast v .float64) p.toUInt64) (Buffer.dtype v)

/-- The layer normalization node of a `(seqLen, embedDim)` buffer over its last axis. The native
primitive evaluates the forward formula, with the fallback of `Normalization.normalizedRows` in a
row whose scale is not finite and the output from the normalized input it keeps, and TorchLean's
pullback. The node keeps the normalized input and the inverse standard deviation for the pullback,
so both passes use the caller's epsilon. The primitive takes positive extents only: with no rows or
no columns the node returns the empty output, an empty input gradient and zero scale and bias
gradients, as `TorchLean.LayerNorm.backward` does, without calling it. -/
private def layerNormNode (seqLen embedDim : Nat) (t : Tape SomeBuffer) (name : String)
    (xId gammaId betaId : Nat) (epsilon : Float) : Result (Node SomeBuffer) := do
  let some rows32 := Bytes.toUInt32? seqLen | throw SomeBuffer.tooLarge
  let some cols32 := Bytes.toUInt32? embedDim | throw SomeBuffer.tooLarge
  let x ← Tape.requireValue t xId (.dim seqLen (.dim embedDim .scalar))
  let gamma ← Tape.requireValue t gammaId (.dim embedDim .scalar)
  let beta ← Tape.requireValue t betaId (.dim embedDim .scalar)
  let empty := seqLen == 0 || embedDim == 0
  let (y, xHat, invStd) :=
    if empty then (Buffer.zerosLike x 0, Buffer.zerosLike x 0, Buffer.zerosLike x 0)
    else Buffer.layerNorm x gamma beta rows32 cols32 epsilon
  let outShape : Shape := .dim seqLen (.dim embedDim .scalar)
  let node : Node SomeBuffer :=
    { name := some name
      value := { shape := outShape, buffer := y }
      requiresGrad := (t.getNode? xId).any (·.requiresGrad) ||
        (t.getNode? gammaId).any (·.requiresGrad) ||
        (t.getNode? betaId).any (·.requiresGrad)
      parents := #[xId, gammaId, betaId]
      workspace := if empty then #[] else #[xHat, invStd].map SomeBuffer.ofWorkspace
      backward := fun dLdyAny => do
        let dLdy ← dLdyAny.validateAt outShape
        let (dx, dGamma, dBeta) ←
          if empty then
            pure (Buffer.zerosLike dLdy.buffer 0, Buffer.zerosLike gamma cols32,
              Buffer.zerosLike gamma cols32)
          else
            checkDivCount "layer_norm" (Buffer.dtype dLdy.buffer) embedDim
            pure (Buffer.layerNormBackward dLdy.buffer xHat invStd gamma rows32 cols32)
        pure #[
          (0, { shape := outShape, buffer := dx }),
          (1, { shape := .dim embedDim .scalar, buffer := dGamma }),
          (2, { shape := .dim embedDim .scalar, buffer := dBeta })
        ] }
  pure node

/-- The contract of the `layerNorm` entry, with the qualification of its value. -/
private def layerNormContract : Backend.KernelContract :=
  let c := primitiveContract
    "layer_norm"
    empty
    "LayerNorm follows the per-row normalization contract."
    "LayerNorm VJP calls the native backward primitive."
    .backend .implementationDefined
  { c with
    valueNote.qualification :=
      "rows normalized in binary64 in the steps of `TorchLean.Normalization.normalizedRows` with \
        ATen's row sums, " ++
        "and binary32 results rounded once before the binary32 affine map, so not bit-exact to " ++
        "the Lean reference, which is the specification" }

/-- Layer normalization of `x`, the axes `lead` followed by the axes `normalized`, over the axes of
`normalized`, as `Op.layerNorm`'s rule reads it: the input viewed as the `(seqLen, embedDim)`
matrix, the scale and bias viewed as `[embedDim]` vectors, the matrix node, and the view back. A
view at its own shape is left out, so a matrix input with vector parameters has none. Each row runs
the steps of `Normalization.normalizedRows` in binary64 with ATen's row sums. A binary32 row's
normalized values and inverse standard deviation are rounded once to binary32 before the binary32
affine map, so the words can differ from the rule's. -/
private def layerNorm {seqLen embedDim : Nat} {normalized x : Shape} :
    OpKernel [.value x, .value normalized, .value normalized, .frozen []] [.value x] :=
  ofRecording layerNormContract fun name (xId, gammaId, betaId, epsilon, ()) => do
    let matrix : Shape := [seqLen, embedDim]
    let view (s t : Shape) (id : Nat) : Recording Nat :=
      if s = t then pure id else Recording.append (reshapeNode s t · "reshape" id)
    let rows ← view x matrix xId
    let gammaId ← view normalized [embedDim] gammaId
    let betaId ← view normalized [embedDim] betaId
    let y ← Recording.append
      (layerNormNode seqLen embedDim · name rows gammaId betaId epsilon.item)
    view matrix x y

/-- The contract of the `batchNorm` and `batchNormRunning` entries. -/
private def batchNormContract : Backend.KernelContract :=
  primitiveContract
    "batch_norm"
    empty
    "BatchNorm follows the per-channel normalization contract, with batch or running statistics."
    "Lean composes the BatchNorm VJP from LibTorch numerical primitives."
    .torchLeanTape .implementationDefined

/-- The node of batch normalization over every axis after the channel axis, with
`Normalization.normalizedRows`'s formula: each centered row is divided by its scale before it is
squared. In a row with a centered entry that is not finite, a normalized entry or inverse standard
deviation that is not finite is that of the rescaled steps of `normalizedRows`, where that is
finite (`Tensor.orFiniteWhere`): on the input divided by `p = 2 ^ (Nat.log2 n + 2)`, for the `n`
positions of a channel, with `r = sqrt |epsilon| / p` in place of `sqrt |epsilon|` and
`(r / scale) ^ 2` with the sign of epsilon in place of `epsilon / scale / scale`, so that the
scale is positive wherever `r` is, also where `epsilon / p ^ 2` underflows. `r` is computed in the
dtype and can round to zero too: in binary16 at `epsilon = 2^-24` a row of 2048 entries `2 ^ 15`
gives `0 / 0`, as `Normalization.normalizedFibers` states. The steps on the rescaled input run only
when such a row exists, which one device flag tells. The output is
the chosen normalized input times `gamma` plus `beta`, and the node keeps the normalized input and
the inverse standard deviation, so the pullback reads the values the forward used. The row
reductions see the spatial axes folded into one contiguous dimension, a view of the storage that
works at any spatial rank. With no channels or no positions the node calls no primitive: the
output and the input gradient are empty and the scale and bias gradients are zero, as
`TorchLean.BatchNorm.backward` defines them. -/
private def batchNormFront (channels : Nat) (spatial : Shape) (t : Tape SomeBuffer) (name : String)
    (xId gammaId betaId : Nat) (epsilon : Float) : Result (Node SomeBuffer) := do
    let some rows32 := Bytes.toUInt32? channels | throw SomeBuffer.tooLarge
    let cols : Nat := Shape.size spatial
    let some cols32 := Bytes.toUInt32? cols | throw SomeBuffer.tooLarge
    let xShape : Shape := .dim channels spatial
    let x ← Tape.requireValue t xId xShape
    checkDivCount "batch_norm" (Buffer.dtype x) cols
    let gamma ← Tape.requireValue t gammaId (.dim channels .scalar)
    let beta ← Tape.requireValue t betaId (.dim channels .scalar)
    let requiresGrad := (t.getNode? xId).any (·.requiresGrad) ||
      (t.getNode? gammaId).any (·.requiresGrad) || (t.getNode? betaId).any (·.requiresGrad)
    if channels == 0 || cols == 0 then
      return {
        name := some name
        value := { shape := xShape, buffer := Buffer.zerosLike x 0 }
        requiresGrad := requiresGrad
        parents := #[xId, gammaId, betaId]
        workspace := #[]
        backward := fun dLdyAny => do
          let dLdy ← dLdyAny.validateAt xShape
          let zeros := Buffer.zerosLike gamma rows32
          pure #[
            (0, { shape := xShape, buffer := Buffer.zerosLike dLdy.buffer 0 }),
            (1, { shape := .dim channels .scalar, buffer := zeros }),
            (2, { shape := .dim channels .scalar, buffer := zeros })
          ] }
    -- As `Normalization.normalizedRows` without recentering: the row less its mean, divided by its
    -- scale (the IEEE maximum of its largest magnitude and `root`), then by
    -- `std = sqrt (m + stabilizer scale)` for the mean `m` of its squares, each row sum divided
    -- once by the number of positions. `reduceMaxByRow` skips a NaN, which changes no output: a
    -- centered row has a NaN only when its mean is NaN or infinite, and then every normalized entry
    -- of the row is NaN either way.
    let spread := fun v => Buffer.broadcastTo v #[channels] #[channels, cols] #[1, 0]
    let rowMean := fun v =>
      Buffer.divCount (Buffer.reduceSumAxis v #[channels, cols] 1) cols.toUInt64
    let gammaB := spread gamma
    let normalize := fun (input root : Buffer) (stabilizer : Buffer → Buffer) =>
      let centered := Buffer.sub input (spread (rowMean input))
      let scale :=
        Buffer.maximum (Buffer.reduceMaxByRow (Buffer.abs centered) rows32 cols32) root
      let scaled := Buffer.div centered (spread scale)
      let meanSquare := rowMean (Buffer.mul scaled scaled)
      let std := Buffer.sqrt (Buffer.add meanSquare (stabilizer scale))
      (centered, Buffer.div scaled (spread std), Buffer.reciprocal std, scale)
    let epsVec := Buffer.full rows32 epsilon (Buffer.dtype x)
    let root := Buffer.sqrt (Buffer.abs epsVec) .clampNegative
    let (centered, xHat, inverse, scale) :=
      normalize x root fun scale => Buffer.div (Buffer.div epsVec scale) scale
    let invStd := Buffer.div inverse scale
    -- The scale of a row is not finite where a centered entry is, and a NaN exactly then flags the
    -- row; an epsilon that is not finite makes the steps on the rescaled input give NaNs too. Each
    -- quotient by `p` is the exact quotient rounded once to the dtype, as `Algebraic.divNat` gives
    -- it, and the inverse standard deviation `1 / std / scale / p` falls back to
    -- `1 / std / p / scale` where it is not finite, as at a small scale.
    let flag := Buffer.reduceSumAxis (Buffer.scale centered 0.0) #[channels, cols] 1
    let (xHat, invStd) :=
      if anyNonfinite #[flag] then
        let p := 2 ^ (Nat.log2 cols + 2)
        let root' := divPowerOfTwo root p
        let (_, xHat', inverse', scale') := normalize (divPowerOfTwo x p) root' fun scale =>
          let ratio := Buffer.div root' scale
          let square := Buffer.mul ratio ratio
          if epsilon.toBits >>> 63 == 1 then Buffer.neg square else square
        let invStd' := orFiniteEach (divPowerOfTwo (Buffer.div inverse' scale') p)
          (Buffer.div (divPowerOfTwo inverse' p) scale')
        (Buffer.select (spread flag) (orFiniteEach xHat xHat') xHat,
          Buffer.select flag (orFiniteEach invStd invStd') invStd)
      else (xHat, invStd)
    let y := Buffer.add (Buffer.mul xHat gammaB) (spread beta)
    let node : Node SomeBuffer :=
      { name := some name
        value := { shape := xShape, buffer := y }
        requiresGrad := requiresGrad
        parents := #[xId, gammaId, betaId]
        workspace := #[xHat, invStd, gammaB].map SomeBuffer.ofWorkspace
        backward := fun dLdyAny => do
          let dLdy ← dLdyAny.validateAt xShape
          -- dBeta and dGamma sum over the folded spatial axis.
          let dBeta := Buffer.reduceSumAxis dLdy.buffer #[channels, cols] 1
          let dGamma := Buffer.reduceSumAxis (Buffer.mul dLdy.buffer xHat) #[channels, cols] 1
          -- As `BatchNorm.normalizedBackward`: invStd * ((dXhat - m1) - xHat * m2), with m1 and
          -- m2 the row means of dXhat and dXhat * xHat.
          let dXhat := Buffer.mul dLdy.buffer gammaB
          let term := Buffer.sub (Buffer.sub dXhat (spread (rowMean dXhat)))
            (Buffer.mul xHat (spread (rowMean (Buffer.mul dXhat xHat))))
          let dx := Buffer.mul (spread invStd) term
          pure #[
            (0, { shape := xShape, buffer := dx }),
            (1, { shape := .dim channels .scalar, buffer := dGamma }),
            (2, { shape := .dim channels .scalar, buffer := dBeta })
          ] }
    pure node

/-- Batch normalization along `dim` with batch statistics. Along the first axis it is one node,
`batchNormFront`. Along another axis it is three nodes, as the rule of `Op.batchNorm` moves `dim`
first and back: adjacent swaps move the axis to the front, `batchNormFront` normalizes there and
the reverse swaps move the result back, with pullbacks that move the cotangent exactly. -/
private def batchNorm {s : Shape} (dim : Fin s.rank) :
    OpKernel [.value s, .value [s.extent dim], .value [s.extent dim], .frozen []] [.value s] :=
  ofRecording batchNormContract fun name (x, gamma, beta, epsilon, ()) => do
    let front : Shape := .dim (s.extent dim) (s.eraseIdx dim)
    let normalize := fun x t => batchNormFront (s.extent dim) (s.eraseIdx dim) t name x gamma beta
      epsilon.item
    if dim.val = 0 then Recording.append (normalize x)
    else
      let depths := Buffer.moveAxisToFrontDepths dim.val
      unless depths.foldl Shape.swapAdjacentAtDepth s == front &&
          depths.reverse.foldl Shape.swapAdjacentAtDepth front == s do
        throw "autograd: cuda: batch_norm: swap schedule does not produce the channel-first shape"
      let steps ← liftExcept (Buffer.checkedSwapSteps s.rank depths)
      let moved ← Recording.append (Tape.unary · "permute" x s front
        (fun x => Buffer.applySwaps x s steps)
        fun _x dLdy => Buffer.applySwaps dLdy front steps.reverse)
      let normalized ← Recording.append (normalize moved)
      Recording.append (Tape.unary · "permute" normalized front s
        (fun x => Buffer.applySwaps x front steps.reverse)
        fun _x dLdy => Buffer.applySwaps dLdy s steps)

/-- Batch normalization along `dim` with frozen running statistics
(`Tensor.batchNorm x dim gamma beta (.running mean var) epsilon`), with each channel vector
broadcast along `dim`. The denominator of a channel is `BatchNorm.runningStd`: the IEEE root
`sqrt (var + epsilon)` (`Buffer.sqrt`), or, where the sum is not finite, `h + h` for the root `h`
of `var / 4 + epsilon / 4`, where that is finite. The normalized input is
`BatchNorm.runningNormalized`: `(x - mean) / denominator`, or, where that is not finite, the same
quotient of `x` and `mean` halved by the denominator halved, where that is finite, each halving
the exact quotient rounded once; the halved quotient runs only when an entry is not finite, which
one device flag tells. The result is the normalized input times `gamma` plus `beta`. The
statistics are uploaded in the input's dtype, and neither they nor epsilon receive a gradient. The
node keeps the normalized input and the broadcast `gamma` and denominator for the pullback. A
failed upload is the entry's error. -/
private def batchNormRunning {s : Shape} (dim : Fin s.rank) :
    OpKernel [.value s, .value [s.extent dim], .value [s.extent dim], .frozen [s.extent dim],
      .frozen [s.extent dim], .frozen []] [.value s] where
  record t name _ := fun (xId, gammaId, betaId, mean, var, epsilon, ()) => do
    let channels := s.extent dim
    let checked : Result (UInt32 × Buffer × Buffer × Buffer) := do
      Tape.validateU32Dimensions "batch_norm" s.toArray
      let some channels32 := Bytes.toUInt32? channels | throw SomeBuffer.tooLarge
      let x ← Tape.requireValue t xId s
      checkDivCount "batch_norm" (Buffer.dtype x) 4
      pure (channels32, x, ← Tape.requireValue t gammaId [channels],
        ← Tape.requireValue t betaId [channels])
    match checked with
    | .error message => pure (t, .error message)
    | .ok (channels32, x, gamma, beta) =>
      let dtype := Buffer.dtype x
      let node : Result (Node SomeBuffer) ← try
        let meanBuf ← Buffer.ofFloatArrayIO (mean.to FloatArray) dtype
        let varBuf ← Buffer.ofFloatArrayIO (var.to FloatArray) dtype
        let inDims := #[channels]
        let outDims := s.toArray
        let axisMap := Broadcast.axisMap (s := [channels]) (t := s) fun _ => dim
        let spread := fun v => Buffer.broadcastTo v inDims outDims axisMap
        let epsVec := Buffer.full channels32 epsilon.item dtype
        let quarter := fun v => Buffer.divCount v 4
        let half := fun v => Buffer.divCount v 2
        let sum := Buffer.add varBuf epsVec
        let root := Buffer.sqrt (Buffer.add (quarter varBuf) (quarter epsVec))
        -- An entry times zero is a NaN exactly where the entry is not finite, so the quartered
        -- root replaces only the root of a sum that is not finite.
        let denominator := orFiniteEach (Buffer.sqrt sum)
          (Buffer.select (Buffer.scale sum 0.0) (Buffer.add root root) (Buffer.sqrt sum))
        let denominatorB := spread denominator
        let xHat := Buffer.div (Buffer.sub x (spread meanBuf)) denominatorB
        let xHat := if anyNonfinite #[xHat] then
            orFiniteEach xHat (Buffer.div (Buffer.sub (half x) (spread (half meanBuf)))
              (spread (half denominator)))
          else xHat
        let gammaB := spread gamma
        let y := Buffer.add (Buffer.mul xHat gammaB) (spread beta)
        pure <| .ok
          { name := some name
            value := { shape := s, buffer := y }
            requiresGrad := (t.getNode? xId).any (·.requiresGrad) ||
              (t.getNode? gammaId).any (·.requiresGrad) ||
              (t.getNode? betaId).any (·.requiresGrad)
            parents := #[xId, gammaId, betaId]
            workspace := #[xHat, gammaB, denominatorB].map SomeBuffer.ofWorkspace
            backward := fun dLdyAny => do
              let dLdy ← dLdyAny.validateAt s
              let weighted := Buffer.mul dLdy.buffer gammaB
              let dx := Buffer.div weighted denominatorB
              let normalized := Buffer.mul dLdy.buffer xHat
              let dGamma := Buffer.broadcastToBackward normalized inDims outDims axisMap
              let dBeta := Buffer.broadcastToBackward dLdy.buffer inDims outDims axisMap
              pure #[
                (0, { shape := s, buffer := dx }),
                (1, { shape := [channels], buffer := dGamma }),
                (2, { shape := [channels], buffer := dBeta })
              ] }
      catch e => pure (.error (toString e))
      pure (appendValue t node)
  contract? := batchNormContract

/-- Adjacent-swap depths that reorder the axes so that axis `i` of the result is axis `order[i]` of
the input: each output position in turn receives its axis by swaps toward the front. -/
private def swapDepths (order : List Nat) : List Nat :=
  go 0 (List.range order.length) order
where
  go (i : Nat) (current : List Nat) : List Nat → List Nat
    | [] => []
    | a :: rest =>
        let j := current.idxOf a
        (List.range (j - i)).map (fun k => j - 1 - k) ++
          go (i + 1) (current.take i ++ [a] ++ (current.drop i).erase a) rest

/--
A row operation along `axis` whose pullback uses the saved output. Adjacent swaps move the axis
last, the row kernels run on the moved buffer, and the reverse swaps move the result back. The
pullback moves the cotangent the same way. Along the last axis there is no swap. Otherwise the node
keeps a moved copy of the output for the pullback and releases it with the tape. A Boolean `mask` of
the input's shape moves with the input, and the row kernels receive it as a buffer of the input's
dtype, nonzero where an entry is allowed. Empty tensors are copied.
-/
@[inline] private def rowOp {s : Shape} (t : Tape SomeBuffer) (name : String) (xId : Nat)
    (axis : Nat) (forward : Buffer → UInt32 → UInt32 → Option Buffer → Buffer)
    (backward : Buffer → Buffer → UInt32 → UInt32 → Buffer)
    (mask : Option (Tensor Bool s) := none) : Result (Node SomeBuffer) := do
  -- With no coordinates, both the result and its cotangent have the same empty shape.
  if Shape.size s == 0 then
    return ← Tape.unary t name xId s s Buffer.copy (fun _ gradient => Buffer.copy gradient)
  let (moved, depths) := if h : axis < s.rank then
      let σ := Fin.cycleIcc (⟨axis, h⟩ : Fin s.rank) ⟨s.rank - 1, Nat.sub_one_lt_of_lt h⟩
      (s.permute σ, swapDepths ((List.finRange s.rank).map fun i => (σ i).val))
    else (s, [])
  let (rows32, cols32) ← foldRowsColsLastAxis moved
  let steps ← Buffer.checkedSwapSteps s.rank depths
  let back ← Buffer.checkedSwapSteps s.rank depths.reverse
  let x ← Tape.requireValue t xId s
  let allowed := mask.map fun mask =>
    Buffer.applySwaps (Buffer.ofFloatArray (flattenBoolMask mask) x.dtype) s steps
  let yMoved := forward (Buffer.applySwaps x s steps) rows32 cols32 allowed
  let y := Buffer.applySwaps yMoved moved back
  let node : Node SomeBuffer :=
    { name := some name
      value := { shape := s, buffer := y }
      requiresGrad := (t.getNode? xId).any (·.requiresGrad)
      parents := #[xId]
      workspace := if steps.isEmpty then #[] else #[SomeBuffer.ofWorkspace yMoved]
      backward := fun dLdyAny => do
        let dLdy ← dLdyAny.validateAt s
        let dxMoved := backward yMoved (Buffer.applySwaps dLdy.buffer s steps) rows32 cols32
        pure #[(0, { shape := s, buffer := Buffer.applySwaps dxMoved moved back })] }
  pure node

/-- Softmax along `dim` with the pivoted pullback. -/
private def softmax {s : Shape} (dim : Fin s.rank) : OpKernel [.value s] [.value s] :=
  ofResult (primitiveContract "softmax" (full "TorchLeanTest.CUDA.Softmax")
      "Softmax kernels follow the row/axis normalization contract."
      "Softmax VJPs are checked through runtime autograd tests."
      .torchLeanTape .implementationDefined) fun t name (x, ()) =>
    rowOp (s := s) t name x dim.val (fun x rows cols _ => Buffer.softmax x rows cols)
      Buffer.softmaxByRowBackward

/-- Stable log-softmax along `dim`. -/
private def logSoftmax {s : Shape} (dim : Fin s.rank) : OpKernel [.value s] [.value s] :=
  ofResult (primitiveContract "log_softmax" (full "TorchLeanTest.CUDA.Softmax")
      "Log-softmax kernels follow the stable row/axis normalization contract."
      "Log-softmax VJPs are checked through runtime autograd tests."
      .torchLeanTape .implementationDefined) fun t name (x, ()) =>
    rowOp (s := s) t name x dim.val (fun x rows cols _ => Buffer.logSoftmaxByRow x rows cols)
      Buffer.logSoftmaxByRowBackward

/-- Softmax along `dim` of the entries the Boolean mask allows (`Op.maskedSoftmax`): a blocked
entry is zero, and so is a row that allows no entry. The pullback is the pivoted softmax pullback of
the saved output, with the upstream values of a row that allows no entry suppressed, so that row's
gradient is zero. -/
private def maskedSoftmax {s : Shape} (dim : Fin s.rank) :
    OpKernel [.value s, .bool s] [.value s] :=
  ofResult (primitiveContract "masked_softmax" (full "TorchLeanTest.CUDA.Softmax")
      "Masked softmax kernels follow the hard-masked row normalization contract."
      "Masked softmax VJPs are checked against Tensor.maskedSoftmaxBackward."
      .torchLeanTape .implementationDefined) fun t name (xId, mask, ()) =>
    rowOp (s := s) t name xId dim.val
      (fun x rows cols allowed => Buffer.softmax x rows cols allowed)
      (fun y gradient rows cols =>
        -- A row that allows no entry has zero probabilities, so a zero sum.
        let matrix := #[rows.toNat, cols.toNat]
        let active := Buffer.reduceSumAxis y matrix 1
        let activeColumns := Buffer.broadcastTo active #[rows.toNat] matrix #[1, 0]
        Buffer.softmaxByRowBackward y (Buffer.mask gradient activeColumns) rows cols)
      (mask := some mask)

/-- `Op.linear` at the leading shape `lead`: the affine map `W x + b` of every row `x` of the input
viewed as `(lead.size, inDim)`, for `W : (outDim, inDim)` and `b : outDim`, as the one product of
the rows with the stored weight read transposed, plus the bias broadcast over the rows. The node
keeps no workspace, as its pullback reads only the weight, the input and the seed. The weight
cotangent is the product of the transposed seed with the rows, the input cotangent the seed times
the weight, and the bias cotangent the seed itself at `lead = []`, as the vector rule returns it,
and otherwise its sum over the rows, folded from `+0` as `Linear.batchBackwardBias` is under
deterministic algorithms. Empty rows, inputs or outputs give empty values and zero sums.

Under the vendor product the order of each entry's additions is the library's and can depend on
the layout it reads, so the value and the cotangents can differ in their last bits from those of a
product with a stored copy of `Wᵀ`. A cotangent entry that is a single product (one row for the
weight's, one output for the input's) keeps the `-0` the vendor returns, as the product with the
copy does. The reproducible product (`setReproducibleMatmul`) reads
the stored weight through an address map, and its generated source adds each entry's terms in the
one order of `FloatLib.Numerics.BlockedDot.kernelEntry` from `+0` (`Kernel.Matmul.source_denotes`,
a theorem about the source, not the device). So its bits are those of the product with the copy,
NaN payloads aside: the weight cotangent multiplies the seed by the rows where the product with the
copy multiplies the rows by the seed, and which of several NaN operands a result carries is not
fixed. -/
private def linear {lead : Shape} {inDim outDim : Nat} :
    OpKernel [.value [outDim, inDim], .value [outDim], .value (lead ++ [inDim])]
      [.value (lead ++ [outDim])] :=
  ofProducts (primitiveContract "linear" (full "TorchLeanTest.CUDA.Graph")
      "Linear layer kernels follow the row matrix product plus broadcast bias contract."
      ("The weight cotangent is the native product of the transposed seed and the rows, the " ++
        "input cotangent the seed times the weight, and the bias cotangent the seed or its sum " ++
        "over the rows.")
      .torchLeanTape .implementationDefined) fun reproducible name (wId, bId, xId, ()) =>
    Recording.append fun t => do
    let some rows32 := Bytes.toUInt32? lead.size | throw SomeBuffer.tooLarge
    let some out32 := Bytes.toUInt32? outDim | throw SomeBuffer.tooLarge
    let some in32 := Bytes.toUInt32? inDim | throw SomeBuffer.tooLarge
    let one32 : UInt32 := 1
    let rows := #[lead.size, outDim]
    let wBuf ← Tape.requireValue t wId [outDim, inDim]
    let bBuf ← Tape.requireValue t bId [outDim]
    let xBuf ← Tape.requireValue t xId (lead ++ [inDim])
    let xw := Buffer.bmm reproducible xBuf wBuf one32 rows32 in32 out32 (transposeB := 1)
    let yBuf := Buffer.add xw (Buffer.broadcastTo bBuf #[outDim] rows #[0, 1])
    let node : Node SomeBuffer :=
      { name := some name
        value := { shape := lead ++ [outDim], buffer := yBuf }
        requiresGrad := (t.getNode? wId).any (·.requiresGrad) ||
          (t.getNode? bId).any (·.requiresGrad) ||
          (t.getNode? xId).any (·.requiresGrad)
        parents := #[wId, bId, xId]
        workspace := #[]
        backward := fun dLdyAny => do
          let dLdy ← dLdyAny.validateAt (lead ++ [outDim])
          let g := dLdy.buffer
          let dW := Buffer.bmm reproducible g xBuf one32 out32 rows32 in32 (transposeA := 1)
          let db := if lead.isEmpty then Buffer.copy g else Buffer.reduceSumAxis g rows 0
          let dx := Buffer.bmm reproducible g wBuf one32 rows32 out32 in32
          pure #[
              (0, { shape := [outDim, inDim], buffer := dW })
            , (1, { shape := [outDim], buffer := db })
            , (2, { shape := lead ++ [inDim], buffer := dx }) ] }
    pure node

/-- `Op.mseLoss reduction`: the mean of the squared differences of the inputs (`Buffer.mse`) at
`.mean`, and their sum (`reduceSum`) at `.sum`. The node keeps the difference of its inputs as
workspace for the pullback, the slope of `Tensor.mseLossBackward` (`Buffer.mseSlope` at `.mean`,
`d + d` at `.sum`) times the seed, negated for the target. -/
private def mseLoss {s : Shape} (reduction : Loss.Reduction) :
    OpKernel [.value s, .value s] [.value .scalar] :=
  ofResult (primitiveContract "mse_loss" (forwardOnly "TorchLeanTest.CUDA.Trainer")
      "MSE loss follows the squared residual contract, then the mean or the sum."
      ("The VJP is the native slope of `TorchLean.Tensor.mseLossBackward` times the seed, \
        negated " ++
        "for the target.")
      .torchLeanTape .implementationDefined) fun t name (yhatId, targetId, ()) => do
    let yhat ← Tape.requireValue t yhatId s
    let target ← Tape.requireValue t targetId s
    let mean := reduction == .mean
    if mean then
      checkDivCount "mse_loss" (Buffer.dtype yhat) (Tensor.meanDenominator s)
    let diff := Buffer.sub yhat target
    -- `Tensor.mseLoss`, divided by one when empty (`Buffer.mse`).
    let count := (Tensor.meanDenominator s).toUInt64
    let loss :=
      if mean then Buffer.mse diff count
      else
        let squares := Buffer.mul diff diff
        Buffer.reduceSum squares
    let node : Node SomeBuffer :=
      { name := some name
        value := { shape := Shape.scalar, buffer := loss }
        requiresGrad := (t.getNode? yhatId).any (·.requiresGrad) ||
          (t.getNode? targetId).any (·.requiresGrad)
        parents := #[yhatId, targetId]
        workspace := #[diff].map SomeBuffer.ofWorkspace
        backward := fun dLdyAny => do
          let dLdy ← dLdyAny.validateAt Shape.scalar
          -- `Tensor.mseLossBackward` times the seed.
          let gBroad := broadcastScalarToShape dLdy.buffer s
          let slope := if mean then Buffer.mseSlope diff count else Buffer.add diff diff
          let dYhat := Buffer.mul slope gBroad
          let dTarget := Buffer.scale dYhat (-1.0)
          pure #[
            (0, { shape := s, buffer := dYhat }),
            (1, { shape := s, buffer := dTarget })
          ] }
    pure node

/-- `Op.huberLoss reduction` with the target and the threshold frozen: `Loss.Huber.term` at each
entry (`Buffer.huberTerms`), summed by `reduceSum` and, at `.mean`, divided once by the count
(`divCount`). The node keeps the difference for the pullback, the slope of
`Tensor.huberLossBackward` (`Buffer.huberSlope`) times the seed. A failed upload is the error. -/
private def huberLoss {s : Shape} (reduction : Loss.Reduction) :
    OpKernel [.value s, .frozen s, .frozen []] [.value .scalar] where
  record t name _ := fun (predictionId, target, delta, ()) => do
    let mean := reduction == .mean
    let prediction : Result Buffer := do
      let prediction ← Tape.requireValue t predictionId s
      if mean then
        checkDivCount "huber_loss" (Buffer.dtype prediction) (Tensor.meanDenominator s)
      pure prediction
    match prediction with
    | .error message => pure (t, .error message)
    | .ok prediction =>
      let node : Result (Node SomeBuffer) ← try
        let targetBuf ← Buffer.ofFloatArrayIO (target.to FloatArray)
          (Buffer.dtype prediction)
        let threshold := delta.item
        let count := (Tensor.meanDenominator s).toUInt64
        let terms := Buffer.huberTerms prediction targetBuf threshold
        let diff := Buffer.sub prediction targetBuf
        let total := Buffer.reduceSum terms
        let loss := if mean then Buffer.divCount total count else total
        pure <| .ok
          { name := some name
            value := { shape := Shape.scalar, buffer := loss }
            requiresGrad := (t.getNode? predictionId).any (·.requiresGrad)
            parents := #[predictionId]
            workspace := #[diff].map SomeBuffer.ofWorkspace
            backward := fun dLdyAny => do
              let dLdy ← dLdyAny.validateAt Shape.scalar
              let gBroad := broadcastScalarToShape dLdy.buffer s
              let slope := Buffer.huberSlope diff threshold
              let scaled := if mean then Buffer.divCount slope count else slope
              let dPrediction := Buffer.mul scaled gBroad
              pure #[(0, { shape := s, buffer := dPrediction })] }
      catch e => pure (.error (toString e))
      pure (appendValue t node)
  contract? := primitiveContract "huber_loss" (full "TorchLeanTest.CUDA.Trainer")
    "Huber loss follows TorchLean.Loss.Huber.term at each entry, then the sum or the mean."
    "Huber VJP is checked by CUDA runtime coverage."
    .torchLeanTape .implementationDefined

/-! ## Shapes and broadcasting -/

private def reshape {s t : Shape} : OpKernel [.value s] [.value t] :=
  ofResult (viewContract "reshape" empty .torchLeanTape) (configuredFormats := true)
      fun tape name (x, ()) =>
    reshapeNode s t tape name x

/-- The axes permuted by adjacent swaps of the buffer. The pullback applies the swaps to the
cotangent in reverse order, and the identity permutation copies. -/
private def permute {s : Shape} (perm : Equiv.Perm (Fin s.rank)) (out : Shape) :
    OpKernel [.value s] [.value out] :=
  ofResult (viewContract "permute" empty .torchLeanTape) fun t name (x, ()) => do
    let depths := swapDepths ((List.finRange s.rank).map fun i => (perm i).val)
    unless s.permute perm == out do
      throw "autograd: cuda: permute: the output shape is not the permuted input shape"
    let steps ← Buffer.checkedSwapSteps s.rank depths
    Tape.unary t name x s out
      (fun x => if steps.isEmpty then Buffer.copy x else Buffer.applySwaps x s steps)
      fun _x dLdy =>
        if steps.isEmpty then Buffer.copy dLdy
        else Buffer.applySwaps dLdy out steps.reverse

/-- Broadcast to `t` with the axes of `s` placed at `dims`, with a pullback that sums the cotangent
over the other axes natively. -/
@[inline] private def broadcastNode {s t : Shape} (dims : Fin s.rank → Fin t.rank)
    (tape : Tape SomeBuffer) (name : String) (x : Nat) : Result (Node SomeBuffer) :=
  let inDims := s.toArray
  let outDims := t.toArray
  let axisMap := Broadcast.axisMap dims
  Tape.unary tape name x s t (fun x => Buffer.broadcastTo x inDims outDims axisMap)
    fun _x dLdy => Buffer.broadcastToBackward dLdy inDims outDims axisMap

private def broadcast {s t : Shape} (dims : Fin s.rank → Fin t.rank) :
    OpKernel [.value s] [.value t] :=
  ofResult (viewContract "broadcast" empty .backend) fun tape name (x, ()) =>
    broadcastNode dims tape name x

/-! ## Matrix products -/

/-- The batched product of `[batch, m, n]` and `[batch, n, p]` buffers, with the scale kept inside
each contraction when there is one, by the reproducible product when `reproducible`. A shared
operand (`sharedA`, `sharedB`) is one matrix, `[1, m, n]` or `[1, n, p]`, that every product reads
with no copy of it (`Buffer.bmmShared`); a scaled product has none. The pullbacks are the products
with the other operand transposed, scaled the same way, and the left (right) operand's cotangent is
then passed through `foldA` (`foldB`), which for a shared operand sums its `batch` matrices. -/
@[inline] private def bmm (reproducible : Bool) (batch m n p : Nat) (scale : Option Float)
    (sharedA sharedB : Bool) (foldA foldB : Buffer → Buffer) (t : Tape SomeBuffer) (a b : Nat) :
    Result (Node SomeBuffer) := do
  let some b32 := Bytes.toUInt32? batch | throw SomeBuffer.tooLarge
  let some m32 := Bytes.toUInt32? m | throw SomeBuffer.tooLarge
  let some n32 := Bytes.toUInt32? n | throw SomeBuffer.tooLarge
  let some p32 := Bytes.toUInt32? p | throw SomeBuffer.tooLarge
  let σ₁ : Shape := .dim (if sharedA then 1 else batch) (.dim m (.dim n .scalar))
  let σ₂ : Shape := .dim (if sharedB then 1 else batch) (.dim n (.dim p .scalar))
  let τ : Shape := .dim batch (.dim m (.dim p .scalar))
  let product (x y : Buffer) (m n p : UInt32) (sharedX sharedY : Bool) (tX tY : UInt32) :=
    if sharedX || sharedY then Buffer.bmmShared reproducible x y b32 m n p sharedX sharedY tX tY
    else Buffer.bmm reproducible x y b32 m n p tX tY
  Tape.binary t "bmm" a b σ₁ σ₂ τ
    (fun a b => match scale with
      | none => product a b m32 n32 p32 sharedA sharedB 0 0
      | some scale => Buffer.scaledProduct reproducible a b b32 m32 n32 p32 scale)
    fun a b dLdy =>
      let dA := match scale with
        | none => product dLdy b m32 p32 n32 false sharedB 0 1
        | some scale =>
          Buffer.scaledProduct reproducible dLdy b b32 m32 p32 n32 scale (transposeB := true)
      let dB := match scale with
        | none => product a dLdy n32 m32 p32 sharedA false 1 0
        | some scale =>
          Buffer.scaledProduct reproducible a dLdy b32 n32 m32 p32 scale (transposeA := true)
      (foldA dA, foldB dB)

/-- Operand `x`, of shape `lead ++ inner`, as the product reads it broadcast to `batch ++ inner`:
the node, its shape, whether it is one matrix that every product reads, and the map of its cotangent
from the product. When `lead` has as many entries as `batch`, the broadcast copies each word once
and in order (its axis map is monotone), so `x` already holds its words and is returned with its own
shape, without a node, and its cotangent is the product's. When `lead` has one entry and
`shareable`, `x` is one matrix that every product reads, with no node and no copy, and its
cotangent, a matrix for each product, is summed by the broadcast's pullback. Otherwise the broadcast
is recorded, a copy. -/
private def matmulProgram.broadcastOperand {lead batch : Shape} (inner : Shape) (shareable : Bool)
    (cb : Shape.CanBroadcastTo lead batch) (x : Nat) :
    Recording (Nat × Shape × Bool × (Buffer → Buffer)) :=
  let dims := (Shape.CanBroadcastTo.concat_right inner cb).dims
  if lead.size == batch.size then pure (x, lead ++ inner, false, id)
  else if shareable && lead.size == 1 then
    pure (x, lead ++ inner, true, fun g =>
      Buffer.broadcastToBackward g (lead ++ inner).toArray (batch ++ inner).toArray
        (Broadcast.axisMap dims))
  else do
    let y ← Recording.append (broadcastNode dims · "broadcastTo" x)
    pure (y, batch ++ inner, false, id)

/-- The broadcast matrix product as at most six recorded nodes: each operand broadcast to the
common batch prefix when that expands it and it is not one matrix that every product reads
(`matmulProgram.broadcastOperand`; a scaled product reads none so), both viewed as
`[batch.size, rows, cols]`, or `[1, rows, cols]` for one matrix, the batched product, and the view
back to `batch ++ [m, p]`. -/
private def matmulProgram {batchA batchB batch : Shape} {m n p : Nat} (reproducible : Bool)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (scale : Option Float) (a b : Nat) :
    Recording Nat := do
  let (commonA, shapeA, sharedA, foldA) ←
    matmulProgram.broadcastOperand [m, n] scale.isNone broadcastA a
  let (commonB, shapeB, sharedB, foldB) ←
    matmulProgram.broadcastOperand [n, p] scale.isNone broadcastB b
  let flatA ← Recording.append
    (reshapeNode shapeA [if sharedA then 1 else batch.size, m, n] · "reshape" commonA)
  let flatB ← Recording.append
    (reshapeNode shapeB [if sharedB then 1 else batch.size, n, p] · "reshape" commonB)
  let flatOut ← Recording.append
    (bmm reproducible batch.size m n p scale sharedA sharedB foldA foldB · flatA flatB)
  Recording.append (reshapeNode [batch.size, m, p] (batch ++ [m, p]) · "reshape" flatOut)

/-- `matmulProgram` with vector operands, as `Op.matmul`'s rule reads them: a left vector (`lv`)
viewed as a one-row matrix and a right vector (`rv`) as a one-column matrix, the program, and the
result viewed without the axis of each vector. Two matrices get the program alone. -/
private def matmulViews {batchA batchB batch : Shape} {m n p : Nat} (reproducible lv rv : Bool)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (scale : Option Float) (a b : Nat) :
    Recording Nat := do
  let a ← if lv then
      Recording.append (reshapeNode (Shape.matmulLeft lv batchA m n) (batchA ++ [m, n]) ·
        "reshape" a)
    else pure a
  let b ← if rv then
      Recording.append (reshapeNode (Shape.matmulRight rv batchB n p) (batchB ++ [n, p]) ·
        "reshape" b)
    else pure b
  let c ← matmulProgram (m := m) (n := n) (p := p) reproducible broadcastA broadcastB scale a b
  if lv || rv then
    Recording.append (reshapeNode (batch ++ [m, p]) (Shape.matmulOut lv rv batch m p) ·
      "reshape" c)
  else pure c

private def matmul {batchA batchB batch : Shape} {m n p : Nat} (lv rv : Bool)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) :
    OpKernel [.value (Shape.matmulLeft lv batchA m n), .value (Shape.matmulRight rv batchB n p)]
      [.value (Shape.matmulOut lv rv batch m p)] :=
  ofProducts (primitiveContract "matmul" (full "TorchLeanTest.CUDA.Graph")
      "Matrix products agree with the row-major runtime contract."
      "Backward products are checked through autograd/runtime parity."
      .torchLeanTape .implementationDefined) fun reproducible _ (a, b, ()) =>
    matmulViews (m := m) (n := n) (p := p) reproducible lv rv broadcastA broadcastB none a b

/-- `matmul` with the frozen scale kept inside each contraction (`Buffer.scaledProduct`) and
conservative range recovery from the original operands: its range-loss flag costs at most one
device synchronization, and a flagged product may run reference coefficient arithmetic on the CPU.
Neither this mixed execution path nor its VJP promises a fixed-left accumulation schedule. -/
private def scaledMatmul {batchA batchB batch : Shape} {m n p : Nat} (lv rv : Bool)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) :
    OpKernel [.value (Shape.matmulLeft lv batchA m n), .value (Shape.matmulRight rv batchB n p),
        .frozen []] [.value (Shape.matmulOut lv rv batch m p)] :=
  ofProducts (primitiveContract "scaled_matmul" (full "TorchLeanTest.CUDA.Graph")
      "ATen evaluates scaled matrix products; flagged range loss replays original finite operands."
      "TorchLean records scaled matrix cotangents with the same range-recovery boundary."
      .torchLeanTape .implementationDefined) fun reproducible _ (a, b, scale, ()) =>
    matmulViews (m := m) (n := n) (p := p) reproducible lv rv broadcastA broadcastB
      (some scale.item) a b

/-! ## Convolution and pooling

The pooling and transposed-convolution kernels take one channel-first sample `(C, spatial...)` with
one to three spatial axes, the window parameters as dimension arrays, padding equal before and
after, unit dilation and one group. Pooling folds the axes before the spatial ones, which have the
unit window, into `C`, one channel when there are none. The convolution kernel takes a batch
`(N, C, spatial...)`, PyTorch's packed grouped kernel, and dilation and padding before and after
each axis. An input whose batch axis stands for several leading axes, or for none, is viewed as that
batch. The pooling and transposed-convolution checks keep the order and texts of the native spatial
operations: rank, kernel and stride, the channels, then each array against the `UInt32` ABI, then
the output size.

The convolution has no entry outside the native layout (`isConvSupported`: another layout or a
spatial rank outside one to three), and its geometry is valid by `Op.conv`'s type. Its recording
checks each array and the output size in that order. A native failure of its
forward call is the entry's error, while a native failure in the pooling and
transposed-convolution kernels aborts the process. -/

/-- The spatial rank, kernel and stride checks of the native spatial operations. -/
private def checkSpatial (opName : String) (d : Nat) (kernel stride : List Nat) :
    Result Unit := do
  if d = 0 then
    throw s!"autograd: cuda: {opName}: d=0 is not supported"
  if d > 3 then
    throw s!"autograd: cuda: {opName}: spatial rank must be at most 3"
  if kernel.any (· == 0) then
    throw s!"autograd: cuda: {opName}: kernel_size must be > 0"
  if stride.any (· == 0) then
    throw s!"autograd: cuda: {opName}: stride must be > 0"

/-- The spatial metadata as native arrays, axis sizes checked before element counts. -/
private def spatialArrays (opName : String) (spatial kernel stride padding : List Nat) :
    Result (Array Nat × Array Nat × Array Nat × Array Nat) := do
  let arrays := (spatial.toArray, kernel.toArray, stride.toArray, padding.toArray)
  Tape.validateU32Dimensions opName arrays.1
  Tape.validateU32Dimensions opName arrays.2.1
  Tape.validateU32Dimensions opName arrays.2.2.1
  Tape.validateU32Dimensions opName arrays.2.2.2
  let _ ← SomeBuffer.numelU32 spatial
  let _ ← SomeBuffer.numelU32 kernel
  pure arrays

/-- The output's spatial and full element counts against the `UInt32` ABI, the spatial axes
after the `lead` leading ones. -/
private def checkOutput (lead : Nat) (out : Shape) : Result Unit := do
  let _ ← SomeBuffer.numelU32 (out.drop lead)
  let _ ← SomeBuffer.numelU32 out

/-- Whether pooling attributes are the native ones: padding equal before and after, and unit
dilation, on every axis, and floor mode. -/
private def supportsPool {s : Shape} (window : Shape.Window s.rank) (ceilMode : Bool) : Bool :=
  (List.finRange s.rank).all (fun a => window.padLow a == window.padHigh a &&
    window.dilation a == 1) && !ceilMode

/-- The kernel, stride and padding of `window` along the axes the native kernels pool,
`window.pooledAxes`. The axes before them have the unit window and fold into the native channel
count. -/
private def poolParams {s : Shape} (window : Shape.Window s.rank) :
    List Nat × List Nat × List Nat :=
  (window.pooledAxes.map window.kernel, window.pooledAxes.map window.stride,
    window.pooledAxes.map window.padLow)

/-- A pooling node from its forward and backward kernels on the native metadata. -/
@[inline] private def poolNode {s : Shape} (out : Shape) (opName : String)
    (kernel stride padding : List Nat)
    (forward : Buffer → Array Nat → Array Nat → Array Nat → Array Nat → UInt32 → Buffer)
    (backward : Buffer → Buffer → Array Nat → Array Nat → Array Nat → Array Nat → UInt32 → Buffer)
    (t : Tape SomeBuffer) (name : String) (xId : Nat) : Result (Node SomeBuffer) := do
  let lead := s.rank - kernel.length
  checkSpatial opName kernel.length kernel stride
  let some inC32 := Bytes.toUInt32? (s.take lead).prod | throw SomeBuffer.tooLarge
  let (inSpatial, kernelArr, strideArr, paddingArr) ←
    spatialArrays opName (s.drop lead) kernel stride padding
  checkOutput lead out
  let xBuf ← Tape.requireValue t xId s
  let output ← SomeBuffer.validate
    { shape := out, buffer := forward xBuf inSpatial kernelArr strideArr paddingArr inC32 }
  let node : Node SomeBuffer :=
    { name := some name
      value := output
      requiresGrad := (t.getNode? xId).any (·.requiresGrad)
      parents := #[xId]
      backward := fun dLdyAny => do
        let dLdy ← dLdyAny.validateAt out
        let dx := backward xBuf dLdy.buffer inSpatial kernelArr strideArr paddingArr inC32
        pure #[(0, { shape := s, buffer := dx })] }
  pure node

/-- Max pooling that skips padded cells and keeps each window's first maximum in row-major order,
ordering `0` above `-0` as `Tensor.pool .max` does, or its last NaN if it has one. -/
private def maxPool {s : Shape} (window : Shape.Window s.rank) (ceilMode : Bool) :
    OpKernel [.value s] [.value (s.pool window ceilMode)] :=
  ofResult (primitiveContract "max_pool" (forwardOnly "TorchLeanTest.CUDA.Graph")
      "LibTorch CUDA `max_pool` follows the channel-first runtime contract."
      "LibTorch CUDA `max_pool` VJP calls the native backward primitive."
      .backend .implementationDefined) fun t name (x, ()) =>
    let (kernel, stride, padding) := poolParams window
    poolNode (s := s) (s.pool window ceilMode) "max_pool" kernel stride padding Buffer.maxPool
      Buffer.maxPoolBackward t name x

/-- Average pooling counting the padding (PyTorch's `count_include_pad`). -/
private def avgPool {s : Shape} (window : Shape.Window s.rank) (ceilMode : Bool) :
    OpKernel [.value s] [.value (s.pool window ceilMode)] :=
  ofResult (primitiveContract "avg_pool" (forwardOnly "TorchLeanTest.CUDA.Graph")
      "Average-pooling follows the channel-first window contract."
      "Average-pooling VJP calls the native backward primitive."
      .backend .implementationDefined) fun t name (x, ()) =>
    let (kernel, stride, padding) := poolParams window
    poolNode (s := s) (s.pool window ceilMode) "avg_pool" kernel stride padding Buffer.avgPool
      (fun _x dLdy => Buffer.avgPoolBackward dLdy) t name x

/-- Smooth max pooling. `beta` must be finite and nonzero in the input dtype, where conversion can
underflow a nonzero value to zero or overflow a finite value to infinity. -/
private def smoothMaxPool {s : Shape} (window : Shape.Window s.rank) (ceilMode : Bool) :
    OpKernel [.value s, .frozen []] [.value (s.pool window ceilMode)] :=
  ofResult (primitiveContract "smooth_max_pool" empty
      ("Smooth max pooling uses finite nonzero beta and max/min shifts " ++
        "(0 in the forward if infinite).")
      "The native backward rule uses the shifted window weights."
      .backend .implementationDefined) fun t name (xId, beta, ()) => do
    let beta := beta.item
    let out := s.pool window ceilMode
    let (kernel, stride, padding) := poolParams window
    let lead := s.rank - kernel.length
    checkSpatial "smooth_max_pool" kernel.length kernel stride
    let some inC32 := Bytes.toUInt32? (s.take lead).prod | throw SomeBuffer.tooLarge
    let (inSpatial, kernelArr, strideArr, paddingArr) ←
      spatialArrays "smooth_max_pool" (s.drop lead) kernel stride padding
    checkOutput lead out
    let xBuf ← Tape.requireValue t xId s
    let effectiveBeta := (Buffer.dtype xBuf).round beta
    if !effectiveBeta.isFinite || effectiveBeta == 0 then
      throw "autograd: cuda: smooth_max_pool: beta must be finite and nonzero"
    let output ← SomeBuffer.validate
      { shape := out
        buffer := Buffer.smoothMaxPool xBuf beta inSpatial kernelArr strideArr paddingArr
          inC32 }
    let node : Node SomeBuffer :=
      { name := some name
        value := output
        requiresGrad := (t.getNode? xId).any (·.requiresGrad)
        parents := #[xId]
        backward := fun dLdyAny => do
          let dLdy ← dLdyAny.validateAt out
          let dx := Buffer.smoothMaxPoolBackward xBuf dLdy.buffer beta inSpatial kernelArr strideArr
            paddingArr inC32
          pure #[(0, { shape := s, buffer := dx })] }
    pure node

/-- Whether a convolution's layout is that of the native grouped convolution: PyTorch's
channel-first layout, the input `(N, C, spatial...)` and the packed kernel
`(O, C / groups, window...)`, with one to three spatial axes. The geometry is valid by `Op.conv`'s
type (`Shape.ConvDims.Valid`). -/
def isConvSupported {s k : Shape} {r : Nat} (dims : Shape.ConvDims s k r) : Bool :=
  1 ≤ r && r ≤ 3 && s.rank == r + 2 && k.rank == r + 2 &&
    (List.finRange (r + 2)).all fun i => (dims.input i).val == i.val &&
      (dims.kernel i).val == i.val

/-- Whether transposed-convolution attributes are the native ones: PyTorch's channel-first layout
with the kernel `(inC, outC, window...)` whose `inC` is the input's channel count, padding equal
before and after, unit dilation, no output padding and one group. -/
private def supportsConvTranspose {s k : Shape} {r : Nat} (dims : Shape.ConvDims s k r)
    (padLow padHigh dilation outputPadding : Fin r → Nat) (groups : Nat) : Bool :=
  let kernelAxis := fun i : Fin (r + 2) => if i.val = 0 then 1 else if i.val = 1 then 0 else i.val
  s.rank == r + 2 && k.rank == r + 2 && groups == 1 && k.headD 0 == s.getD 1 0 &&
    (List.finRange (r + 2)).all (fun i => (dims.input i).val == i.val &&
      (dims.kernel i).val == kernelAxis i) &&
    (List.finRange r).all fun j => padLow j == padHigh j && dilation j == 1 && outputPadding j == 0

/-- Neighbours of `parts` concatenated in pairs, `rounds` times: at `parts.size` rounds, the parts
one after another as one buffer, every entry copied about `log₂ parts.size` times. -/
private def concatPairs : Nat → Array Buffer → Array Buffer
  | 0, parts => parts
  | rounds + 1, parts =>
    if parts.size ≤ 1 then parts
    else concatPairs rounds <| (Array.range ((parts.size + 1) / 2)).filterMap fun i =>
      match parts[2 * i]?, parts[2 * i + 1]? with
      | some a, some b => some (Buffer.concat a b a.size b.size)
      | first, _ => first

/-- A transposed-convolution node over the batch `s = N :: inC :: spatial`. The native kernel takes
one unbatched `(inC, spatial...)` sample, so each sample's slice of the input is a native call and
the outputs are concatenated; the pullback calls the native backward on each sample, concatenates
the input gradients and sums the kernel and bias gradients over the samples in order, `+0` without
samples. -/
@[inline] private def convTransposeNode {s k : Shape} (out : Shape)
    (opName : String) (inC outC : Nat)
    (kernelId biasId inputId : Nat) (stride padding : List Nat)
    (forward : Buffer → Buffer → Buffer → Array Nat → Array Nat → Array Nat → Array Nat →
      UInt32 → UInt32 → Buffer)
    (backward : Buffer → Buffer → Buffer → Array Nat → Array Nat → Array Nat → Array Nat →
      UInt32 → UInt32 → Buffer × Buffer × Buffer)
    (t : Tape SomeBuffer) (name : String) : Result (Node SomeBuffer) := do
  let window := k.drop 2
  checkSpatial opName window.length window stride
  let some inC32 := Bytes.toUInt32? inC | throw SomeBuffer.tooLarge
  let some outC32 := Bytes.toUInt32? outC | throw SomeBuffer.tooLarge
  let (inSpatial, kernelArr, strideArr, paddingArr) ←
    spatialArrays opName (s.drop 2) window stride padding
  checkOutput 1 out
  let kernelBuf ← Tape.requireValue t kernelId k
  let biasBuf ← Tape.requireValue t biasId (.dim outC .scalar)
  let inputBuf ← Tape.requireValue t inputId s
  let samples := s.headD 0
  let dtype := Buffer.dtype kernelBuf
  -- Sample `i` of a buffer of `samples` parts of `size` entries; the buffer itself for one sample.
  let sample := fun (x : Buffer) (size i : Nat) =>
    if samples = 1 then x else Buffer.slice x x.size (i * size).toUInt32 size.toUInt32
  -- The buffers of the samples, one after another; empty without samples.
  let join := fun (parts : Array Buffer) =>
    ((concatPairs parts.size parts)[0]?).getD (Buffer.zeros 0 dtype)
  let inSample := Shape.size (s.drop 1)
  let outSample := Shape.size (out.drop 1)
  let output ← SomeBuffer.validate
    { shape := out
      buffer := join <| (Array.range samples).map fun i =>
        forward (sample inputBuf inSample i) kernelBuf biasBuf inSpatial kernelArr strideArr
          paddingArr inC32 outC32 }
  let node : Node SomeBuffer :=
    { name := some name
      value := output
      requiresGrad := (t.getNode? kernelId).any (·.requiresGrad) ||
        (t.getNode? biasId).any (·.requiresGrad) ||
        (t.getNode? inputId).any (·.requiresGrad)
      parents := #[kernelId, biasId, inputId]
      backward := fun dLdyAny => do
        let dLdy ← dLdyAny.validateAt out
        let grads := (Array.range samples).map fun i =>
          backward (sample inputBuf inSample i) kernelBuf (sample dLdy.buffer outSample i)
            inSpatial kernelArr strideArr paddingArr inC32 outC32
        -- The sum over the samples, folded in order from the first; `+0` without samples.
        let total := fun (part : Buffer × Buffer × Buffer → Buffer) (size : Nat) =>
          match grads[0]? with
          | some first =>
            (grads.extract 1).foldl (fun acc g => Buffer.add acc (part g)) (part first)
          | none => Buffer.zeros size.toUInt32 dtype
        pure #[
          (0, { shape := k, buffer := total (·.1) k.size }),
          (1, { shape := .dim outC .scalar, buffer := total (·.2.1) outC }),
          (2, { shape := s, buffer := join (grads.map (·.2.2)) })
        ] }
  pure node

/-- The convolution of the batch `s = N :: C :: spatial` with the packed kernel
`k = O :: C / groups :: window` (`Buffer.conv`), with `groups` feature groups, dilation and padding
before and after each spatial axis. The pullback (`Buffer.convBackward`) returns the kernel, bias
and input gradients. A native failure of the forward call is the entry's error.

With `LibTorch.setReproducibleConv` at the recording (`getReproducibleConv`) and a nonempty output
and kernel row, the value and the pullback are instead the reproducible products of the
convolution's windows (`LibTorch.ConvWindows`), which `getReproducibleMatmul` must then select too;
the node keeps the windows for its pullback. -/
private def conv {s k : Shape} {r : Nat} (dims : Shape.ConvDims s k r)
    (stride padLow padHigh dilation : Fin r → Nat) (groups : Nat) :
    OpKernel [.value k, .value [k.extent (dims.kernel ⟨0, by omega⟩)], .value s]
      [.value (s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1)] where
  record t name _ := fun (kernelId, biasId, inputId, ()) => do
    let out := s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1
    let biasShape : Shape := [k.extent (dims.kernel ⟨0, by omega⟩)]
    let strides := (List.ofFn stride).toArray
    let before := (List.ofFn padLow).toArray
    let after := (List.ofFn padHigh).toArray
    let dilations := (List.ofFn dilation).toArray
    let checked : Result (UInt32 × Buffer × Buffer × Buffer) := do
      let some groups32 := Bytes.toUInt32? groups | throw SomeBuffer.tooLarge
      for metadata in [s.toArray, k.toArray, strides, before, after, dilations] do
        Tape.validateU32Dimensions "conv" metadata
      -- The spatial products first, so that no channel count of zero hides an oversized one.
      let _ ← SomeBuffer.numelU32 (s.drop 2)
      let _ ← SomeBuffer.numelU32 (k.drop 2)
      let _ ← SomeBuffer.numelU32 s
      let _ ← SomeBuffer.numelU32 k
      checkOutput 2 out
      pure (groups32, ← Tape.requireValue t kernelId k, ← Tape.requireValue t biasId biasShape,
        ← Tape.requireValue t inputId s)
    match checked with
    | .error message => pure (t, .error message)
    | .ok (groups32, kernelBuf, biasBuf, inputBuf) =>
      let node : Result (Node SomeBuffer) ← try
        let layout := ConvWindows.ofShapes k.toArray out.toArray groups
        let byWindows := (← getReproducibleConv) && Shape.size out != 0 && layout.cells != 0
        if byWindows && !(← getReproducibleMatmul) then
          throw <| IO.userError "autograd: cuda: conv: convolutions as products of their windows \
            need the reproducible matrix product (reproducibleMatmul)"
        if byWindows then
          IO.ofExcept (checkReproducibleProduct "conv" true [kernelBuf, inputBuf])
        if byWindows &&
            (Bytes.toUInt32? (layout.groups * layout.rows * layout.cells)).isNone then
          throw <| IO.userError SomeBuffer.tooLarge
        -- The value, the workspace the pullback reads and the pullback.
        let (y, kept, pullback) ← (do
          if byWindows then
            let windows ← Buffer.convWindows inputBuf s.toArray k.toArray strides before after
              dilations groups32
            pure (layout.forward (layout.kernelProduct kernelBuf) windows biasBuf, #[windows],
              fun gradient =>
                (layout.kernelCotangent (layout.byFeature gradient) windows,
                  layout.biasCotangent gradient,
                  layout.inputCotangent (layout.cotangentProduct kernelBuf) gradient s.toArray
                    k.toArray strides before after dilations groups32))
          else
            pure (← Buffer.conv inputBuf kernelBuf biasBuf s.toArray k.toArray strides before after
                dilations groups32, #[],
              fun gradient => Buffer.convBackward inputBuf kernelBuf gradient s.toArray k.toArray
                strides before after dilations groups32) :
          IO (Buffer × Array Buffer × (Buffer → Buffer × Buffer × Buffer)))
        pure <| match SomeBuffer.validate { shape := out, buffer := y } with
          | .error message => .error message
          | .ok output => .ok
            { name := some name
              value := output
              requiresGrad := (t.getNode? kernelId).any (·.requiresGrad) ||
                (t.getNode? biasId).any (·.requiresGrad) ||
                (t.getNode? inputId).any (·.requiresGrad)
              parents := #[kernelId, biasId, inputId]
              workspace := kept.map SomeBuffer.ofWorkspace
              backward := fun dLdyAny => do
                let dLdy ← dLdyAny.validateAt out
                let (dKernel, dBias, dInput) := pullback dLdy.buffer
                pure #[
                  (0, { shape := k, buffer := dKernel }),
                  (1, { shape := biasShape, buffer := dBias }),
                  (2, { shape := s, buffer := dInput })
                ] }
      catch e => pure (.error (toString e))
      pure (appendValue t node)
  contract? :=
    let c := primitiveContract "conv" (full "TorchLeanTest.CUDA.Graph")
      "Convolution follows the generic channel-first runtime contract."
      "Convolution VJP calls the native backward primitive."
      .backend .implementationDefined
    some { c with
      vjpNote.qualification :=
        "`+0` gradients at an empty output, where the Lean rule multiplies the absent cotangent " ++
          "entries, read as zero, by the weights (a NaN input gradient at an infinite weight), " ++
          "and the same products past a nonempty output are untested at infinite weights" }

/-- The convolution of an input `x` whose batch axis stands for several leading axes, as
`Op.conv`'s rule reads it: `x` viewed at the one-batch shape `s` (the leading axes folded row-major
in place), `conv`'s node, and its output viewed at `y`. When `x` is `s` and `y` is `conv`'s output
shape there are no views. -/
private def convLeading {s k : Shape} {r : Nat} (dims : Shape.ConvDims s k r)
    (stride padLow padHigh dilation : Fin r → Nat) (groups : Nat) (x y : Shape) :
    OpKernel [.value k, .value [k.extent (dims.kernel ⟨0, by omega⟩)], .value x] [.value y] where
  record t name dtype := fun (kernelId, biasId, inputId, ()) => do
    let entry := conv dims stride padLow padHigh dilation groups
    let out := s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1
    if x = s && y = out then
      entry.record t name dtype (kernelId, biasId, inputId, ())
    else
      recordSteps t.size (fun t => do
        match reshapeNode x s t "reshape" inputId with
        | .error message => pure (t, .error message)
        | .ok node =>
          let (t, input) := t.addNode node
          let (t, result) ← entry.record t name dtype (kernelId, biasId, input, ())
          match result with
          | .error message => pure (t, .error message)
          | .ok (z, ()) => pure (appendValue t (reshapeNode out y t "reshape" z))) t
  contract? := (conv dims stride padLow padHigh dilation groups).contract?

/-- The contract of the `convTranspose` entry, with the qualification of its VJP. -/
private def convTransposeContract : Backend.KernelContract :=
  let c := primitiveContract
    "conv_transpose"
    (full "TorchLeanTest.CUDA.Graph")
    "Transpose convolution follows the generic channel-first runtime contract."
    "Transpose-convolution VJP calls the native backward primitive."
    .backend .implementationDefined
  { c with
    vjpNote.qualification :=
      "`+0` kernel and input gradients at an empty output, where the Lean rule multiplies the " ++
        "absent cotangent entries, read as zero, by the input and kernel entries (NaN at an " ++
        "infinite entry); a batch's kernel and bias gradients are summed sample by sample" }

/-- Channel-first transposed convolution with the kernel in PyTorch's `(inC, outC, kernel...)`
layout, over any batch, sample by sample (`convTransposeNode`). At an empty output the native
backward (`Buffer.convTransposeBackward`) returns `+0` kernel and input gradients, where
`Op.convTranspose`'s rule multiplies the absent cotangent entries, read as zero, by the input and
kernel entries (NaN at an infinite entry). -/
private def convTranspose {s k : Shape} {r : Nat} (dims : Shape.ConvDims s k r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat) :
    OpKernel [.value k, .value [groups * k.extent (dims.kernel ⟨0, by omega⟩)], .value s]
      [.value (s.convTranspose k dims stride padLow padHigh outputPadding dilation groups)] :=
  ofResult convTransposeContract fun t name (kernelId, biasId, inputId, ()) =>
    convTransposeNode (s := s) (k := k)
      (s.convTranspose k dims stride padLow padHigh outputPadding dilation groups) "conv_transpose"
      (k.headD 0) (k.getD 1 0)
      kernelId biasId inputId (List.ofFn stride) (List.ofFn padLow)
      Buffer.convTranspose Buffer.convTransposeBackward t name

/-! ## Attention -/

/-- Attention after its score product, with conservative host range recovery in its pullback
(`Buffer.attentionValuesBackward`): the softmax weights of the scores (hard-masked when a mask is
given), times the multiplier, times the value. The saved probabilities are the node's only
workspace, and the input buffers stay borrowed tape parents. -/
private def attentionFromScores {batch : Shape} {rows keys width : Nat}
    (mask : Option (Tensor Bool [rows, keys])) :
    OpKernel [.value (batch ++ [rows, keys]), .value (batch ++ [keys, width]),
      .value (batch ++ [rows, keys])] [.value (batch ++ [rows, width])] :=
  ofProducts (primitiveContract "attention" empty
      "ATen executes row softmax, an optional multiplier and matrix multiplication."
      "TorchLean retains saved probabilities and original cotangents through the centered pullback."
      .torchLeanTape .implementationDefined)
      fun reproducible name (scoresId, valueId, multiplierId, ()) => Recording.append fun t => do
    let some b := Bytes.toUInt32? batch.size | throw SomeBuffer.tooLarge
    let some r := Bytes.toUInt32? rows | throw SomeBuffer.tooLarge
    let some k := Bytes.toUInt32? keys | throw SomeBuffer.tooLarge
    let some w := Bytes.toUInt32? width | throw SomeBuffer.tooLarge
    let some rowCount := Bytes.toUInt32? (batch.size * rows) | throw SomeBuffer.tooLarge
    let some scoreCount := Bytes.toUInt32? (batch.size * rows * keys) | throw SomeBuffer.tooLarge
    let some _ := Bytes.toUInt32? (batch.size * keys * width) | throw SomeBuffer.tooLarge
    let some outputCount := Bytes.toUInt32? (batch.size * rows * width) | throw SomeBuffer.tooLarge
    let scoreShape := batch ++ [rows, keys]
    let valueShape := batch ++ [keys, width]
    let outputShape := batch ++ [rows, width]
    let scores ← Tape.requireValue t scoresId scoreShape
    let value ← Tape.requireValue t valueId valueShape
    let multiplier ← Tape.requireValue t multiplierId scoreShape
    unless scores.dtype == value.dtype && scores.dtype == multiplier.dtype do
      throw "attention: inputs must have the same buffer dtype"
    let probabilities := if scoreCount == 0 then Buffer.zeros scoreCount scores.dtype else
      let allowed := mask.map fun mask =>
        Buffer.broadcastTo (Buffer.ofFloatArray (flattenBoolMask mask) scores.dtype)
          #[rows, keys] #[batch.size, rows, keys] #[0, 1, 2]
      Buffer.softmax scores rowCount k allowed
    let mixed := Buffer.mul probabilities multiplier
    let output :=
      if outputCount == 0 then Buffer.zeros outputCount scores.dtype else
        Buffer.bmm reproducible mixed value b r k w
    let node : Node SomeBuffer :=
      { name := some name
        value := { shape := outputShape, buffer := output }
        requiresGrad := #[scoresId, valueId, multiplierId].any fun id =>
          (t.getNode? id).any (·.requiresGrad)
        parents := #[scoresId, valueId, multiplierId]
        workspace := #[SomeBuffer.ofWorkspace probabilities]
        backward := fun seed => do
          let gradient ← seed.validateAt outputShape
          let (ds, dv, dm) := Buffer.attentionValuesBackward reproducible probabilities value
            multiplier gradient.buffer b r k w
          pure #[(0, { shape := scoreShape, buffer := ds }),
            (1, { shape := valueShape, buffer := dv }),
            (2, { shape := scoreShape, buffer := dm })] }
    pure node

/-- The scaled scores `Q Kᵀ` of `batch ++ [rows, depth]` queries and `batch ++ [keys, depth]` keys,
with the stored key read transposed (`transposeB`) and the range replay decided for each matrix
(`Buffer.scaledProductEach`). The node keeps no copy of `Kᵀ`. Its pullbacks are those of `bmm` at a
stored `Kᵀ`: the query cotangent is the seed times the key, and the key cotangent is the transposed
query times the seed, a `[depth, keys]` matrix transposed back. Under the reproducible product each
entry adds the same terms in the same order as the product with a stored `Kᵀ`, read through another
address map (`Kernel.Matmul.source_denotes`), so the bits are equal. Under the vendor product the
order of the additions is the library's and can depend on the layout it reads. -/
private def attentionScores {batch : Shape} {rows keys depth : Nat} :
    OpKernel [.value (batch ++ [rows, depth]), .value (batch ++ [keys, depth]), .frozen []]
      [.value (batch ++ [rows, keys])] :=
  ofProducts none fun reproducible name (queryId, keyId, scale, ()) =>
    Recording.append fun t => do
    let some b := Bytes.toUInt32? batch.size | throw SomeBuffer.tooLarge
    let some r := Bytes.toUInt32? rows | throw SomeBuffer.tooLarge
    let some k := Bytes.toUInt32? keys | throw SomeBuffer.tooLarge
    let some d := Bytes.toUInt32? depth | throw SomeBuffer.tooLarge
    let scale := scale.item
    let steps ← Buffer.checkedSwapSteps (batch.rank + 2) [batch.rank]
    Tape.binary t name queryId keyId (batch ++ [rows, depth]) (batch ++ [keys, depth])
      (batch ++ [rows, keys])
      (fun q key => Buffer.scaledProductEach reproducible q key b r d k scale (transposeB := true))
      fun q key seed =>
        let dq := Buffer.scaledProductEach reproducible seed key b r k d scale
        let dkT := Buffer.scaledProductEach reproducible q seed b d r k scale (transposeA := true)
        (dq, Buffer.applySwaps dkT (batch ++ [depth, keys]) steps)

/-- Scaled dot-product attention in the two-pass schedule (`Op.scaledDotProductAttention`): the
scaled scores with the key read in place (`attentionScores`) and the `attentionFromScores` kernel
at a multiplier of ones, recorded as three nodes under `name`. The multiplier one is exact in every
format, so the output and the query, key and value cotangents are those of the two kernels, as
`Tensor.scaledDotProductAttentionBackward` composes them. When a step fails, such as the scaled
scores rejecting a binary16 or bfloat16 query under the reproducible product, the entry returns the
tape it was given, without the nodes of the steps before. -/
private def scaledDotProductAttention {batch : Shape} {rows keys depth width : Nat}
    (mask : Option (Tensor Bool [rows, keys])) :
    OpKernel [.value (batch ++ [rows, depth]), .value (batch ++ [keys, depth]),
      .value (batch ++ [keys, width]), .frozen []] [.value (batch ++ [rows, width])] where
  record t name dtype := fun (queryId, keyId, valueId, scale, ()) =>
    recordSteps t.size (fun t => do
      let (t, scored) ← (attentionScores (batch := batch) (rows := rows) (keys := keys)
          (depth := depth)).record t s!"{name}.scores" dtype (queryId, keyId, scale, ())
      match scored with
      | .error message => pure (t, .error message)
      | .ok (scoresId, ()) =>
      let ones : Result Buffer := do
        let scores ← Tape.requireValue t scoresId (batch ++ [rows, keys])
        let some count := Bytes.toUInt32? (batch.size * rows * keys) | throw SomeBuffer.tooLarge
        pure (Buffer.full count 1 scores.dtype)
      match ones with
      | .error message => pure (t, .error message)
      | .ok ones =>
      let (t, onesId) := Tape.leaf t { shape := batch ++ [rows, keys], buffer := ones }
        (name := some s!"{name}.multiplier") (requiresGrad := false)
      (attentionFromScores (batch := batch) (rows := rows) (keys := keys) (width := width)
        mask).record t name dtype (scoresId, valueId, onesId, ())) t
  contract? := primitiveContract "scaled_dot_product_attention"
      (full "TorchLeanTest.CUDA.Attention")
      "ATen executes the scaled scores, row softmax and the value product."
      "TorchLean composes the scaled-product and attention pullbacks on the tape."
      .torchLeanTape .implementationDefined

/-- The native multi-head attention node of `batch` sequences laid out as `inputShape`, the steps of
`MultiheadAttention.forward` with query and key/value `x`: the projections `Q = x Wqᵀ`,
`K = x Wkᵀ`, `V = x Wvᵀ` over the rows of every sequence (each weight `[out, in]`, the transposed
operand of `Op.linear`'s product), the heads split to `(batch, numHeads, n, headDim)`, the
attention of every head, and the heads combined and projected by `Wo`. As in
`MultiheadAttention.forward` and its pullback, a blocked entry has a zero softmax numerator, a fully
blocked row has zero weights, the forward multiplies zero weights by nonfinite values into NaN, and
the pullback suppresses the cotangent of a fully blocked row, as
`Attention.weightedValuesBackwardSlice` does. On a row whose allowed scores give a NaN denominator,
a blocked weight stays zero where the reference weight is NaN. Lean composes the forward and the
backward and keeps the probabilities on the tape, while LibTorch runs the numerical primitives
without an autograd graph. The host mask is copied to the device. -/
private def multiheadAttentionNode
  {n numHeads dModel headDim : Nat} (_hSeq : n ≠ 0)
  (batch : Nat) (_hBatch : batch ≠ 0) (inputShape : Shape)
  (t : Tape SomeBuffer) (name : String) (wqId wkId wvId woId xId : Nat)
  (mask : Option (Tensor Bool [n, n])) :
  IO (Result (Node SomeBuffer)) := (do
  let one32 : UInt32 := 1
  let depth1 : UInt32 := 1
  let some n32 := Bytes.toUInt32? n | throw SomeBuffer.tooLarge
  let some dModel32 := Bytes.toUInt32? dModel | throw SomeBuffer.tooLarge
  let some head32 := Bytes.toUInt32? headDim | throw SomeBuffer.tooLarge
  let projDim : Nat := numHeads * headDim
  let some proj32 := Bytes.toUInt32? projDim | throw SomeBuffer.tooLarge
  let rows : Nat := batch * n
  let some rows32 := Bytes.toUInt32? rows | throw SomeBuffer.tooLarge
  let batchHeads : Nat := batch * numHeads
  let some batchHeads32 := Bytes.toUInt32? batchHeads | throw SomeBuffer.tooLarge
  let wq ← ExceptT.mk (pure <| Tape.requireValue (t := t) wqId (.dim projDim (.dim dModel .scalar)))
  let wk ← ExceptT.mk (pure <| Tape.requireValue (t := t) wkId (.dim projDim (.dim dModel .scalar)))
  let wv ← ExceptT.mk (pure <| Tape.requireValue (t := t) wvId (.dim projDim (.dim dModel .scalar)))
  let wo ← ExceptT.mk (pure <| Tape.requireValue (t := t) woId (.dim dModel (.dim projDim .scalar)))
  let x ← ExceptT.mk (pure <| Tape.requireValue (t := t) xId inputShape)
  let reproducible ← liftM getReproducibleMatmul
  ExceptT.mk <| pure <| checkReproducibleProduct name reproducible [x, wq, wk, wv, wo]
  -- Flatten the leading batch into the row axis for the shared projections.
  let Q := Buffer.bmm reproducible x wq one32 rows32 dModel32 proj32 (transposeB := 1)
  let K := Buffer.bmm reproducible x wk one32 rows32 dModel32 proj32 (transposeB := 1)
  let V := Buffer.bmm reproducible x wv one32 rows32 dModel32 proj32 (transposeB := 1)
  -- Split heads:
  --   `(batch,n,projDim)` views as `(batch,n,numHeads,headDim)`, then swaps to
  --   `(batch,numHeads,n,headDim)`. The first two axes are folded into the BMM batch axis.
  let dimsView : Array Nat := #[batch, n, numHeads, headDim]
  let dimsHead : Array Nat := #[batch, numHeads, n, headDim]
  let Qh := Buffer.swapAdjacentAtDepth Q dimsView depth1
  let Kh := Buffer.swapAdjacentAtDepth K dimsView depth1
  let Vh := Buffer.swapAdjacentAtDepth V dimsView depth1
  let scaleDenom : Float := if headDim = 0 then 1.0 else Float.sqrt (Float.ofNat headDim)
  let scale : Float := 1.0 / scaleDenom
  -- Optional mask: `mask[i,j]=true` means allowed.
  let maskB : Option Buffer :=
    match mask with
    | none => none
    | some m =>
        let mF := Buffer.ofFloatArray
          (flattenBoolMask (s := .dim n (.dim n .scalar)) m) (Buffer.dtype Qh)
        let inDims : Array Nat := #[n, n]
        let outDims : Array Nat := #[batchHeads, n, n]
        let axisMap : Array Nat := #[0, 1, 2]
        some (Buffer.broadcastTo mF inDims outDims axisMap)
  let result ← liftM <| IO.lazyPure fun _ =>
    Buffer.attention reproducible Qh Kh Vh maskB batchHeads32 n32 head32 scale
  for buffer in maskB.toArray do
    discard <| liftM (Buffer.releaseIO buffer)
  let (outHeads, probabilities) ← match result with
    | .ok output => pure output
    | .error message =>
        for buffer in #[Qh, Kh, Vh] do
          discard <| liftM (Buffer.releaseIO buffer)
        throw message
  -- Combine heads and fold the leading axes back into `rows` for the output projection.
  let concat := Buffer.swapAdjacentAtDepth outHeads dimsHead depth1
  let y := Buffer.bmm reproducible concat wo one32 rows32 proj32 dModel32 (transposeB := 1)
  let node : Node SomeBuffer :=
    { name := some name
      value := { shape := inputShape, buffer := y }
      requiresGrad := (t.getNode? wqId).any (·.requiresGrad) ||
        (t.getNode? wkId).any (·.requiresGrad) ||
        (t.getNode? wvId).any (·.requiresGrad) ||
        (t.getNode? woId).any (·.requiresGrad) ||
        (t.getNode? xId).any (·.requiresGrad)
      parents := #[wqId, wkId, wvId, woId, xId]
      workspace := #[Qh, Kh, Vh, probabilities, concat].map SomeBuffer.ofWorkspace
      backward := fun dLdyAny => do
        let dLdy ← dLdyAny.validateAt inputShape
        -- The pullbacks of the output projection `y = concat @ woᵀ`.
        let dConcat := Buffer.bmm reproducible dLdy.buffer wo one32 rows32 dModel32 proj32
        let dWo :=
          Buffer.bmm reproducible dLdy.buffer concat one32 dModel32 rows32 proj32
            (transposeA := 1)
        let dOutHeads := Buffer.swapAdjacentAtDepth dConcat dimsView depth1
        let (dQh, dKh, dVh) ←
          match Buffer.attentionBackward reproducible Qh Kh Vh probabilities dOutHeads
              batchHeads32 n32 head32 scale with
          | .ok (dq, dk, dv) =>
              pure (dq, dk, dv)
          | .error message => .error message
        -- Undo the head permutation and view each projection gradient as `(rows, projDim)`.
        let dQ := Buffer.swapAdjacentAtDepth dQh dimsHead depth1
        let dK := Buffer.swapAdjacentAtDepth dKh dimsHead depth1
        let dV := Buffer.swapAdjacentAtDepth dVh dimsHead depth1
        -- The pullbacks of the projections `Q = x @ wqᵀ`, `K = x @ wkᵀ` and `V = x @ wvᵀ`.
        let dxQ := Buffer.bmm reproducible dQ wq one32 rows32 proj32 dModel32
        let dxK := Buffer.bmm reproducible dK wk one32 rows32 proj32 dModel32
        let dxV := Buffer.bmm reproducible dV wv one32 rows32 proj32 dModel32
        let dxQK := Buffer.add dxQ dxK
        let dx := Buffer.add dxQK dxV
        let dWq := Buffer.bmm reproducible dQ x one32 proj32 rows32 dModel32 (transposeA := 1)
        let dWk := Buffer.bmm reproducible dK x one32 proj32 rows32 dModel32 (transposeA := 1)
        let dWv := Buffer.bmm reproducible dV x one32 proj32 rows32 dModel32 (transposeA := 1)
        pure #[
          (4, { shape := inputShape, buffer := dx }),
          (0, { shape := .dim projDim (.dim dModel .scalar), buffer := dWq }),
          (1, { shape := .dim projDim (.dim dModel .scalar), buffer := dWk }),
          (2, { shape := .dim projDim (.dim dModel .scalar), buffer := dWv }),
          (3, { shape := .dim dModel (.dim projDim .scalar), buffer := dWo })
        ] }
  pure node : ExceptT String IO (Node SomeBuffer)).run

/-- Multi-head self-attention of the sequences along the leading axes `batch` as one node: one
native product per projection over all `batch.size * n` rows, then the attention of the
`batch.size * numHeads` heads. The value and the input's gradient of a sequence depend on that
sequence alone. Each projection gradient is one native product summed over all rows at once, with
no per-sequence partial sums. With no leading axes it is the node of one sequence. It emits the
input's gradient before the four projections', and a leading axis of extent zero is an error. -/
private def multiheadAttention {batch : Shape} {n numHeads dModel headDim : Nat} (h1 : n ≠ 0)
    (mask : Option (Tensor Bool [n, n])) :
    OpKernel [.value [numHeads * headDim, dModel], .value [numHeads * headDim, dModel],
      .value [numHeads * headDim, dModel], .value [dModel, numHeads * headDim],
      .value (batch ++ [n, dModel])] [.value (batch ++ [n, dModel])] where
  record t name _ := fun (wq, wk, wv, wo, x, ()) => do
    if hb : batch.size ≠ 0 then
      let result ← try
          multiheadAttentionNode (n := n) (numHeads := numHeads) (dModel := dModel)
            (headDim := headDim) h1 batch.size hb (batch ++ [n, dModel]) t name wq wk wv wo x
            mask
        catch e => pure (.error (toString e))
      pure (appendValue t result)
    else pure (t, .error s!"autograd: cuda: {name}: a leading axis has extent zero")
  contract? := Backend.LibTorch.multiheadAttentionContract

/-! ## Reductions, concatenation and slicing -/

/-- The sum over every axis by the flat native sum, which with deterministic algorithms enabled is
the tree of `LibTorch.reduceSumTree`. The pullback broadcasts the scalar cotangent. -/
private def reduceSumAll {s : Shape} (dims : List (Fin s.rank)) :
    OpKernel [.value s] [.value (s.reduce dims false)] :=
  ofResult (reductionContract "reduce_sum" elementwise .torchLeanTape) fun t name (x, ()) =>
    Tape.unary t name x s (s.reduce dims false) Buffer.reduceSum
      fun _x dLdy => broadcastScalarToShape dLdy s

/-- The sum over one axis by the native axis sum. The pullback broadcasts the cotangent back. -/
private def reduceSumAxis {s : Shape} (axis : Fin s.rank) :
    OpKernel [.value s] [.value (s.reduce [axis] false)] :=
  ofResult (reduceSumAll (s := s) [axis]).contract? fun t name (x, ()) => do
    let some axis32 := Bytes.toUInt32? axis.val | throw SomeBuffer.tooLarge
    let dims := s.toArray
    Tape.unary t name x s (s.reduce [axis] false) (fun x => Buffer.reduceSumAxis x dims axis32)
      fun _x dLdy =>
        let (inDims, outDims, axisMap) := Broadcast.afterSumArgs s axis.val
        Buffer.broadcastTo dLdy inDims outDims axisMap

/-- The contract of the `mean` and `meanAll` entries. -/
private def meanContract : Backend.KernelContract :=
  reductionContract "reduce_mean" (forwardOnly "TorchLeanTest.CUDA.Stress")
    .torchLeanTape

/-- The mean over one axis: the native axis sum divided once by the axis extent (by one for an
empty axis, as `Op.mean` divides an empty fiber by one), and each entry of the broadcast cotangent
divided once by the same count. -/
private def mean {s : Shape} (axis : Fin s.rank) :
    OpKernel [.value s] [.value (s.reduce [axis] false)] :=
  ofResult meanContract fun t name (x, ()) => do
    let some axis32 := Bytes.toUInt32? axis.val | throw SomeBuffer.tooLarge
    let dims := s.toArray
    let extent := s.extent axis
    let divisor := if extent = 0 then 1 else extent
    checkDivCount "mean" (Buffer.dtype (← Tape.requireValue t x s)) divisor
    let count := divisor.toUInt64
    Tape.unary t name x s (s.reduce [axis] false)
      (fun x =>
        let sum := Buffer.reduceSumAxis x dims axis32
        Buffer.divCount sum count)
      fun _x dLdy =>
        let (inDims, outDims, axisMap) := Broadcast.afterSumArgs s axis.val
        let dLdx := Buffer.broadcastTo dLdy inDims outDims axisMap
        Buffer.divCount dLdx count

/-- The mean over every axis: the flat native sum divided once by the element count, by one for an
empty tensor (`Buffer.reduceMean`), and each entry of the broadcast scalar cotangent divided once
by the same count. -/
private def meanAll {s : Shape} (dims : List (Fin s.rank)) :
    OpKernel [.value s] [.value (s.reduce dims false)] :=
  ofResult meanContract fun t name (x, ()) => do
    checkDivCount "mean" (Buffer.dtype (← Tape.requireValue t x s)) (Tensor.meanDenominator s)
    Tape.unary t name x s (s.reduce dims false) Buffer.reduceMean
      fun _x dLdy =>
        let dLdx := broadcastScalarToShape dLdy s
        Buffer.divCount dLdx (Tensor.meanDenominator s).toUInt64

/-- Two inputs concatenated along `dim`. Each input's pullback is its block of the cotangent. Along
the first axis this is one native concatenation, which also runs buffers of a configured scalar
format. Along another axis each input is read as the matrix whose rows are the coordinates before
`dim` and transposed, the transposes are concatenated and the result is transposed back; the
pullback transposes the cotangent, cuts it and transposes the blocks back. The transposes read
native values, so that path takes native binary32 and binary64 buffers only and rejects a buffer of
a configured scalar format. -/
private def cat {s : Shape} (dim : Fin s.rank) (n m : Nat) :
    OpKernel [.value (s.set dim n), .value (s.set dim m)]
      [.value (s.set dim [n, m].sum)] :=
  ofResult (viewContract "concat" (full "TorchLeanTest.CUDA.Graph") .torchLeanTape)
      (configuredFormats := dim.val == 0) fun t name (a, b, ()) => do
    let rows : Nat := Shape.size (s.take dim.val)
    let inner : Nat := Shape.size (s.drop (dim.val + 1))
    let some nLen32 := Bytes.toUInt32? (rows * (n * inner)) | throw SomeBuffer.tooLarge
    let some mLen32 := Bytes.toUInt32? (rows * (m * inner)) | throw SomeBuffer.tooLarge
    let some nmLen32 := Bytes.toUInt32? (rows * (n * inner) + rows * (m * inner))
      | throw SomeBuffer.tooLarge
    let concat (a b : Buffer) : Buffer := Buffer.concat a b nLen32 mLen32
    let split (y : Buffer) : Buffer × Buffer :=
      (Buffer.slice y nmLen32 0 nLen32, Buffer.slice y nmLen32 nLen32 mLen32)
    if dim.val = 0 then
      Tape.binary t name a b (s.set dim n) (s.set dim m) (s.set dim [n, m].sum) concat
        fun _a _b dLdy => split dLdy
    else
      if let some stored := t.getValue? a then
        if (Buffer.format? stored.buffer).isSome then
          throw "autograd: configured GPU arithmetic does not support `cat` along an axis other \
            than the first; use CPU"
      let transpose (x : Buffer) (r c : Nat) : Buffer := Buffer.swapAdjacentAtDepth x #[r, c] 0
      Tape.binary t name a b (s.set dim n) (s.set dim m) (s.set dim [n, m].sum)
        (fun a b =>
          let aT := transpose a rows (n * inner)
          let bT := transpose b rows (m * inner)
          transpose (concat aT bT) ((n + m) * inner) rows)
        fun _a _b dLdy =>
          let (da, db) := split (transpose dLdy rows ((n + m) * inner))
          (transpose da (n * inner) rows, transpose db (m * inner) rows)

/-- The entries `start .. stop - 1` along the first axis of `s` as one node of shape `out`. The
pullback pads the cotangent with zeros on both sides. -/
@[inline] private def sliceFront (s out : Shape) (start stop : Nat) (t : Tape SomeBuffer)
    (name : String) (x : Nat) : Result (Node SomeBuffer) := do
    let n := s.headD 0
    let len := stop - start
    -- An empty slice reads nothing, so its start, which may lie beyond the axis, becomes 0.
    let start := if len = 0 then 0 else start
    let inner : Nat := Shape.size s.tail
    let nTot : Nat := n * inner
    let startOff : Nat := start * inner
    let lenTot : Nat := len * inner
    let rightTot : Nat := nTot - (startOff + lenTot)
    let some nTot32 := Bytes.toUInt32? nTot | throw SomeBuffer.tooLarge
    let some start32 := Bytes.toUInt32? startOff | throw SomeBuffer.tooLarge
    let some len32 := Bytes.toUInt32? lenTot | throw SomeBuffer.tooLarge
    let some right32 := Bytes.toUInt32? rightTot | throw SomeBuffer.tooLarge
    let some midLen32 := Bytes.toUInt32? (startOff + lenTot) | throw SomeBuffer.tooLarge
    Tape.unary t name x s out
      (fun x => Buffer.slice x nTot32 start32 len32)
      fun _x dLdy =>
        let left := Buffer.zerosLike dLdy start32
        let right := Buffer.zerosLike dLdy right32
        let leftPadded := Buffer.concat left dLdy start32 len32
        Buffer.concat leftPadded right midLen32 right32

/-- The entries `start .. stop - 1` along `d`, none when `stop ≤ start`. Along the first axis this
is one node, which also runs buffers of a configured scalar format. Along another axis it is three
nodes: adjacent swaps move the axis to the front, the slice cuts it there and the reverse swaps
move it back, with pullbacks that move and pad the cotangent exactly. The swaps read native values,
so that path takes native binary32 and binary64 buffers only and rejects a buffer of a configured
scalar format before the first swap. -/
private def slice {s : Shape} (d : Fin s.rank) (start stop : Nat) :
    OpKernel [.value s] [.value (s.slice [d] [start] [stop] [1])] :=
  ofRecording (viewContract "slice" (forwardOnly "TorchLeanTest.CUDA.Graph") .torchLeanTape)
      (configuredFormats := d.val == 0)
      fun name (x, ()) => do
    let out := s.slice [d] [start] [stop] [1]
    if d.val = 0 then Recording.append (sliceFront s out start stop · name x)
    else
      if let some stored := (← get).getValue? x then
        if (Buffer.format? stored.buffer).isSome then
          throw "autograd: configured GPU arithmetic does not support `slice` along an axis other \
            than the first; use CPU"
      let depths := Buffer.moveAxisToFrontDepths d.val
      let front : Shape := .dim (s.extent d) (s.eraseIdx d)
      let cut : Shape := .dim (stop - start) (s.eraseIdx d)
      unless depths.foldl Shape.swapAdjacentAtDepth s == front &&
          depths.reverse.foldl Shape.swapAdjacentAtDepth cut == out do
        throw "autograd: cuda: slice: swap schedule does not produce the output shape"
      let steps ← liftExcept (Buffer.checkedSwapSteps s.rank depths)
      let moved ← Recording.append (Tape.unary · "permute" x s front
        (fun x => Buffer.applySwaps x s steps)
        fun _x dLdy => Buffer.applySwaps dLdy front steps.reverse)
      let sliced ← Recording.append (sliceFront front cut start stop · name moved)
      Recording.append (Tape.unary · "permute" sliced cut out
        (fun x => Buffer.applySwaps x cut steps.reverse)
        fun _x dLdy => Buffer.applySwaps dLdy out steps)

/-! ## Gather, one index along an axis, embedding, reversal, and scatter

The gather and scatter entries compute on the host, by the coordinate map of `Tensor.gather`, one
row-major position per entry: the position an output entry reads or an update lands on. They move
single entries with the native row kernels. The entry of `indexAt` moves the axis to the front and
reads one row, the entry of `embedding` reads one table row per index, and the entry of `flip`
reads one entry per output entry by the coordinate map of `Tensor.flip`. -/

/-- The row-major position in the operand that each entry of
`Tensor.gather x dims batchDims indices` reads: at an output coordinate `(ct, cr)`, the coordinate
`h.source (indices ct) ct cr` of `Tensor.gather_apply`, linearized, in row-major order of the
output. There is one position per output entry, and the operand is not read. -/
private def gatherPositions {s t : Shape} (dims : List (Fin s.rank))
    (batchDims : List (Fin s.rank × Fin t.rank)) (h : Shape.GatherValid s t dims batchDims)
    (indices : Tensor (Einops.AxisTuple s.extent dims) t) : Array Nat :=
  Array.ofFn fun i : Fin (Shape.size
      (t ++ s.eraseAxes (dims ++ batchDims.map Prod.fst))) =>
    let parts := Shape.Coord.appendEquiv t
      (s.eraseAxes (dims ++ batchDims.map Prod.fst)) (Shape.Coord.unlinearize i)
    (Shape.Coord.linearize (h.source (indices parts.1) parts.1 parts.2)).val

/-- The contract of the `gather`, `indexAt` and `embedding` entries. -/
private def gatherContract : Backend.KernelContract :=
  primitiveContract
    "gather"
    (full "TorchLeanTest.CUDA.Indexing")
    "Each output entry copies the operand entry at its index tuple and batch coordinates."
    ("Op.gather's and Op.embedding's VJPs add output gradients into zeros at the read " ++
      "positions, including repeated positions; Op.indexAt's copies its cotangent into the " ++
      "selected slice, +0 elsewhere.")
    .torchLeanTape .implementationDefined

/-- Gather as one node: each output entry copies the entry of `x` at the position the rule reads
(`gatherPositions`). The pullback adds the cotangent into zeros at those positions with the native
scatter-add in output order. With deterministic reductions the native scatter-add is an ordered
fold (an assumption about the native implementation in `csrc/libtorch/torchlean.cpp` that ATen
does not guarantee), so on finite `Float32` values the pullback has the bits of the rule's. Without
deterministic reductions, repeated positions add in an implementation-defined order. -/
private def gather {s t : Shape} (dims : List (Fin s.rank))
    (batchDims : List (Fin s.rank × Fin t.rank)) (h : Shape.GatherValid s t dims batchDims) :
    OpKernel [.value s, .index (dims.map s.extent) t]
      [.value (t ++ s.eraseAxes (dims ++ batchDims.map Prod.fst))] :=
  ofResult gatherContract fun tape name (x, indices, ()) => do
    let out := t ++ s.eraseAxes (dims ++ batchDims.map Prod.fst)
    let rows ← SomeBuffer.numelU32 s
    let count ← SomeBuffer.numelU32 out
    let sources := gatherPositions dims batchDims h
        (Tensor.map (Port.IndexTuple.toAxisTuple _ dims) indices)
    Tape.unary tape name x s out (fun x => Buffer.gatherRows x rows 1 sources count)
      fun _ gradient =>
        let zeros := Buffer.zerosLike gradient rows
        Buffer.scatterAddRows zeros gradient rows 1 sources count

/-- Embedding as one node: the native row gather copies the table row that each index names, in
row-major order of the indices. The pullback adds each cotangent row into a zero table at its
index's row with the native row scatter-add, in the same order. With deterministic reductions (the
same assumption about the native implementation as `gather`'s pullback) that is the ordered fold
of `Tensor.embeddingBackward`, so on finite `Float32` values the pullback has the bits of the
rule's. Without deterministic reductions, repeated indices add in an implementation-defined order.
-/
private def embedding {num dim : Nat} {t : Shape} :
    OpKernel [.value [num, dim], .index [num] t] [.value (t ++ [dim])] :=
  ofResult gatherContract fun tape name (weight, indices, ()) => do
    let some rows := Bytes.toUInt32? num | throw SomeBuffer.tooLarge
    let some cols := Bytes.toUInt32? dim | throw SomeBuffer.tooLarge
    let entries ← SomeBuffer.numelU32 [num, dim]
    let count ← SomeBuffer.numelU32 t
    let _ ← SomeBuffer.numelU32 (t ++ [dim])
    let ids : Array Nat := Array.ofFn fun i : Fin (Shape.size t) =>
      (indices (Shape.Coord.unlinearize i) : Fin num).val
    Tape.unary tape name weight [num, dim] (t ++ [dim])
      (fun weight => Buffer.gatherRows weight rows cols ids count)
      fun _ gradient =>
        let zeros := Buffer.zerosLike gradient entries
        Buffer.scatterAddRows zeros gradient rows cols ids count

/-- The row-major position in the operand that each entry of `Tensor.flip x dims` reads, in
row-major order of the output: the coordinate of `Tensor.flip_apply`, reversed along each axis of
`dims`, linearized. -/
private def flipPositions {s : Shape} (dims : List (Fin s.rank)) : Array Nat :=
  Array.ofFn fun i : Fin (Shape.size s) =>
    let c : s.Coord := Shape.Coord.unlinearize i
    (Shape.Coord.linearize (Shape.Coord.ofFun fun d =>
      if d ∈ dims then (Shape.Coord.get c d).rev else Shape.Coord.get c d)).val

/-- Reversal along `dims` as one node: the native row gather copies the operand entry at each
output entry's `flipPositions`. The read coordinate is an involution (`Tensor.flipSource`), so the
pullback, the cotangent flipped along the same axes, gathers the cotangent at the same positions.
Both are copies, so values and gradients have the bits of the rule's. -/
private def flip {s : Shape} (dims : List (Fin s.rank)) : OpKernel [.value s] [.value s] :=
  ofResult (viewContract "flip" (full "TorchLeanTest.CUDA.Indexing") .torchLeanTape)
      fun tape name (x, ()) => do
    let count ← SomeBuffer.numelU32 s
    let sources := flipPositions dims
    Tape.unary tape name x s s (fun x => Buffer.gatherRows x count 1 sources count)
      fun _ gradient => Buffer.gatherRows gradient count 1 sources count

/-- One index along `dim`, the axis removed, as one node: adjacent swaps move the axis to the front
and the native row gather reads the row `index`. The pullback places the cotangent between blocks
of zeros in that layout, as the slice entry does, and moves the axis back. On native buffers the
value and the node's local pullback are copies with the bits of the rule's, negative zeros
included, though the tape may add other contributions to the parent's gradient. -/
private def indexAt {s : Shape} (dim : Fin s.rank) (index : Fin (s.extent dim)) :
    OpKernel [.value s] [.value (s.eraseIdx dim)] :=
  ofResult gatherContract fun t name (xId, ()) => do
    let axis := dim.val
    let outShape := s.eraseIdx axis
    let x ← Tape.requireValue (t := t) xId s
    let some rows32 := Bytes.toUInt32? (s.extent dim) | throw SomeBuffer.tooLarge
    let cols32 ← SomeBuffer.numelU32 outShape
    let _ ← SomeBuffer.numelU32 s
    let some before32 := Bytes.toUInt32? (index.val * cols32.toNat) | throw SomeBuffer.tooLarge
    let some through32 := Bytes.toUInt32? ((index.val + 1) * cols32.toNat)
      | throw SomeBuffer.tooLarge
    let some after32 := Bytes.toUInt32? ((rows32.toNat - index.val - 1) * cols32.toNat)
      | throw SomeBuffer.tooLarge
    let steps ← Buffer.checkedSwapSteps s.rank (Buffer.moveAxisToFrontDepths axis)
    let reverseSteps := steps.reverse
    let one32 : UInt32 := 1
    let indices : Array Nat := #[index.val]
    let y := Buffer.gatherRows (Buffer.applySwaps x s steps) rows32 cols32 indices one32
    let node : Node SomeBuffer :=
      { name := some name
        value := { shape := outShape, buffer := y }
        requiresGrad := (t.getNode? xId).any (·.requiresGrad)
        parents := #[xId]
        backward := fun seed => do
          let gradient ← seed.validateAt outShape
          let before := Buffer.zerosLike gradient.buffer before32
          let after := Buffer.zerosLike gradient.buffer after32
          let leftPadded := Buffer.concat before gradient.buffer before32 cols32
          let frontDx := Buffer.concat leftPadded after through32 after32
          let dx := Buffer.applySwaps frontDx (.dim (s.extent dim) outShape) reverseSteps
          pure #[(0, { shape := s, buffer := dx })] }
    pure node

/-- The sum scatter as one node: each update entry is added to the entry of `base` it lands on, the
position the gather with no batch pairs reads (`gatherPositions`, the gather of the rule's update
pullback `Tensor.scatterBackwardUpdates`), by the native scatter-add in update order. With
deterministic reductions that is an ordered fold from the entry of `base` (the same assumption about
the native implementation as `gather`'s pullback), so on finite `Float32` values the result has the
bits of the rule's. Without deterministic reductions, repeated positions add in an
implementation-defined order. The pullback copies the cotangent to `base` and reads it at the
landing positions for the updates. -/
private def scatterSum {s t : Shape} (dims : List (Fin s.rank)) (h : dims.Nodup) :
    OpKernel [.value s, .index (dims.map s.extent) t, .value (t ++ s.eraseAxes dims)] [.value s] :=
  ofResult (primitiveContract "scatter_add" (full "TorchLeanTest.CUDA.Indexing")
      "Indexed source values accumulate into the base tensor, including repeated indices."
      "The VJP gathers output gradients at the source indices and preserves the base gradient."
      .torchLeanTape .implementationDefined) fun tape name (base, indices, updates, ()) => do
    let updateShape := t ++ s.eraseAxes dims
    let rows ← SomeBuffer.numelU32 s
    let count ← SomeBuffer.numelU32 updateShape
    let targets := gatherPositions dims [] ⟨by simpa using h, by simp, by simp⟩
      (Tensor.map (Port.IndexTuple.toAxisTuple _ dims) indices)
    Tape.binary tape name base updates s updateShape s
      (fun base updates => Buffer.scatterAddRows base updates rows 1 targets count)
      fun _ _ gradient => (Buffer.copy gradient, Buffer.gatherRows gradient rows 1 targets count)

/-! ## Real Fourier transforms and the diagonal selective scan

The native transforms run along the last axis of a `[batch, n]` layout whose extent is the one the
transform length reads, so they neither trim nor pad it, and the scans along the first axis of a
`[seqLen, state]` layout. Other attributes have no entry. -/

/-- The packed real transform along the last axis with its real-linear adjoint. Spectral layers
compose it with channel mixing and `irfft`. -/
private def rfft {s : Shape} (dim : Fin s.rank) (n : Nat) :
    OpKernel [.value s] [.value (s.set dim (n / 2 + 1) ++ [2])] :=
  ofResult (primitiveContract "fft_fno" (full "TorchLeanTest.CUDA.FFT")
      "Packed rFFT/irFFT follow the documented half-spectrum contract."
      ("Lean composes the real-linear transform adjoints and spectral channel mixing, " ++
        "propagating gradients to the input and both weight components.")
      .torchLeanTape .implementationDefined) fun t name (x, ()) => do
    if n = 0 then throw "autograd: rfft1d: transform length must be positive"
    let some batch32 := Bytes.toUInt32? (s.headD 0) | throw SomeBuffer.tooLarge
    let some n32 := Bytes.toUInt32? n | throw SomeBuffer.tooLarge
    Tape.unary t name x s (s.set dim (n / 2 + 1) ++ [2])
      (fun x => Buffer.rfftPacked x batch32 n32)
      (fun _ gradient => Buffer.rfftPackedBackward gradient batch32 n32)

/-- The normalized packed inverse along the last axis with its packed-coordinate adjoint. -/
private def irfft {s : Shape} (dim : Fin s.rank) (n : Nat) :
    OpKernel [.value (s ++ [2])] [.value (s.set dim n)] :=
  ofResult (rfft (s := s) dim n).contract? fun t name (x, ()) => do
    if n = 0 then throw "autograd: irfft1d: transform length must be positive"
    let some batch32 := Bytes.toUInt32? (s.headD 0) | throw SomeBuffer.tooLarge
    let some n32 := Bytes.toUInt32? n | throw SomeBuffer.tooLarge
    Tape.unary t name x (s ++ [2]) (s.set dim n)
      (fun x => Buffer.irfftPacked x batch32 n32)
      (fun _ gradient => Buffer.irfftPackedBackward gradient batch32 n32)

/-- The diagonal scan `h t = a t * h (t - 1) + b t * x t` along the first axis, the coefficients
shared across time or one row per step, with all four input gradients. -/
private def selectiveScan {s : Shape} (dim : Fin s.rank) (sharedA sharedB : Bool) :
    OpKernel [.value (Tensor.scanCoefficientShape s dim sharedA),
      .value (Tensor.scanCoefficientShape s dim sharedB), .value s, .value (s.eraseIdx dim)]
      [.value s] :=
  ofResult (primitiveContract "selective_scan" (full "TorchLeanTest.CUDA.SelectiveScan")
      "Shared and token-dependent coefficients follow the diagonal recurrence contract."
      ("Reverse recurrence differentiates coefficients, inputs, and the initial state; shared " ++
        "coefficient cotangents are added from `+0` in increasing time.")
      .backend .implementationDefined) fun t name (aId, bId, xId, initialId, ()) => do
    let seqLen := s.headD 0
    let state := s.getD 1 0
    let some time32 := Bytes.toUInt32? seqLen | throw SomeBuffer.tooLarge
    let some state32 := Bytes.toUInt32? state | throw SomeBuffer.tooLarge
    let shapeA := Tensor.scanCoefficientShape s dim sharedA
    let shapeB := Tensor.scanCoefficientShape s dim sharedB
    let layoutA := Buffer.ScanCoefficients.ofShared sharedA
    let layoutB := Buffer.ScanCoefficients.ofShared sharedB
    let a ← Tape.requireValue t aId shapeA
    let b ← Tape.requireValue t bId shapeB
    let x ← Tape.requireValue t xId s
    let initial ← Tape.requireValue t initialId (s.eraseIdx dim)
    let output := Buffer.selectiveScan a b x initial time32 state32 layoutA layoutB
    let node : Node SomeBuffer :=
      { name := some name
        value := { shape := s, buffer := output }
        requiresGrad := (t.getNode? aId).any (·.requiresGrad) ||
          (t.getNode? bId).any (·.requiresGrad) ||
          (t.getNode? xId).any (·.requiresGrad) ||
          (t.getNode? initialId).any (·.requiresGrad)
        parents := #[aId, bId, xId, initialId]
        backward := fun gradient => do
          let checked ← gradient.validateAt s
          let (da, db, dx, dInitial) := Buffer.selectiveScanBackward a b x initial output
            checked.buffer time32 state32 layoutA layoutB
          pure #[
            (0, { shape := shapeA, buffer := da }),
            (1, { shape := shapeB, buffer := db }),
            (2, { shape := s, buffer := dx }),
            (3, { shape := s.eraseIdx dim, buffer := dInitial })] }
    return node

/-! ## Distillation, the top-k mask and random tensors -/

/-- The cross-entropy of the student's logits against the teacher's along `dim`, the mean over the
fibers along `dim` at `.mean` and their sum at `.sum`. Both are parents, but only the student
receives a contribution because the teacher is a detached input. -/
private def distillLoss {s : Shape} (dim : Fin s.rank) (reduction : Loss.Reduction) :
    OpKernel [.value s, .detached s] [.value .scalar] :=
  ofResult (primitiveContract "distill" empty
      "Teacher-logit cross-entropy with a separated log-softmax normalizer."
      "Student VJP uses logit differences near the teacher and a far-field probability difference."
      .backend .implementationDefined) fun t name (studentId, teacherId, ()) => do
    Tape.validateU32Dimensions "distill" s.toArray
    let some axis32 := Bytes.toUInt32? dim.val | throw SomeBuffer.tooLarge
    let student ← Tape.requireValue t studentId s
    let teacher ← Tape.requireValue t teacherId s
    let mean := reduction == .mean
    if mean then
      checkDivCount "distill" (Buffer.dtype student) (s.size / s.extent dim)
    let loss := Buffer.distill student teacher s.toArray axis32 mean
    let node : Node SomeBuffer :=
      { name := some name
        value := { shape := Shape.scalar, buffer := loss }
        requiresGrad := (t.getNode? studentId).any (·.requiresGrad)
        parents := #[studentId, teacherId]
        backward := fun seed => do
          let seed ← seed.validateAt Shape.scalar
          let result := Buffer.distillBackward student teacher seed.buffer s.toArray axis32 mean
          pure #[(0, { shape := s, buffer := result })] }
    pure node

/-- `Tensor.detach`: the parent's buffer as a borrowed value that receives no gradient. The node
owns no storage, and its parent receives no contribution. -/
private def detach {s : Shape} : OpKernel [.detached s] [.value s] :=
  ofResult none (configuredFormats := true) fun t name (xId, ()) => do
    let x ← Tape.requireValue t xId s
    pure
      { name := some name
        value := { shape := s, buffer := x }
        ownsValue := false
        requiresGrad := false
        parents := #[xId]
        backward := fun _ => .ok #[] }

/-- `Tensor.straightThrough`: the selected parent's buffer as a borrowed value, so the value is
the selected entries bit for bit, whatever the encoded parent holds. The encoded parent receives
a copy of the cotangent and the selected parent, a detached input, none. Both parents must have
the same dtype and format. -/
private def straightThrough {s : Shape} : OpKernel [.value s, .detached s] [.value s] :=
  ofResult (viewContract "straight_through" (full "TorchLeanTest.CUDA.Graph") .torchLeanTape)
      (configuredFormats := true) fun t name (encodedId, selectedId, ()) => do
    let encoded ← Tape.requireValue t encodedId s
    let selected ← Tape.requireValue t selectedId s
    unless Buffer.dtype encoded == Buffer.dtype selected &&
        Buffer.format? encoded == Buffer.format? selected do
      throw "autograd: straightThrough operands have different dtypes"
    pure
      { name := some name
        value := { shape := s, buffer := selected }
        ownsValue := false
        requiresGrad := (t.getNode? encodedId).any (·.requiresGrad)
        parents := #[encodedId, selectedId]
        backward := fun seed => do
          let seed ← seed.validateAt s
          pure #[(0, { shape := s, buffer := Buffer.copy seed.buffer })] }

/-- The top-`k` mask along the last axis (`MoE.topkMask`) of a detached input: a node whose
parent receives no contribution. Buffers of a configured scalar format are rejected. -/
private def topkMask {s : Shape} (k : Nat) : OpKernel [.detached s] [.value s] :=
  ofResult (forwardOnlyContract "top_k_mask" (forwardOnly "TorchLeanTest.CUDA.MoE")
      ("The kernel compares every pair of entries in a row and counts, so the mask is exact and " ++
        "equals `TorchLean.MoE.topkMaskInnermost`, ties to the lower index.")) fun t name
          (xId, ()) => do
    if let some stored := t.getValue? xId then
      if (Buffer.format? stored.buffer).isSome then
        throw "autograd: configured GPU arithmetic does not support `top_k_mask`; use CPU"
    let x ← Tape.requireValue t xId s
    let mask ←
      if Shape.size s == 0 then pure (Buffer.copy x)
      else do
        let (rows, cols) ← foldRowsColsLastAxis s
        pure (Buffer.topkMaskByRow x rows cols (Nat.min k cols.toNat).toUInt32)
    pure
      { name := some name
        value := { shape := s, buffer := mask }
        requiresGrad := false
        parents := #[xId]
        backward := fun _ => .ok #[] }

/-- A random node without parents or gradient: `draw` allocates its buffer in the session's native
dtype from the checked element count, and a failed dtype read or draw returns the tape with its
error. The native allocators have no configured format, so the entry does not run in one
(`configuredFormats` is `false`): the resident runner rejects it in a configured format before any
node runs, and a session rejects it once its tape holds configured buffers. -/
@[inline] private def randomNode {ins : List Port} {s : Shape}
    (contract : Backend.KernelContract)
    (draw : UInt32 → LibTorch.DType → Port.Args (fun _ => Nat) (Tensor Float ·) ins → IO Buffer) :
    OpKernel ins [.value s] where
  record t name dtype args := do
    match Bytes.toUInt32? (Shape.size s) with
    | none => pure (t, .error SomeBuffer.tooLarge)
    | some count =>
        let drawn : Except String Buffer ←
          try pure (Except.ok (← draw count (← dtype) args))
          catch e => pure (Except.error (toString e))
        match drawn with
        | .error message => pure (t, .error message)
        | .ok buf =>
            let (t, id) :=
              Tape.leaf t { shape := s, buffer := buf } (name := some name) (requiresGrad := false)
            pure (t, .ok (id, ()))
  contract? := some contract

/-- A tensor of the draws `d / 2^32` keyed by `key` (`Buffer.randIO`), each `d` a 32-bit
word, rounded into the session's dtype, so a float32 draw can be `1`. -/
private def rand {s : Shape} (key : UInt64) : OpKernel [] [.value s] :=
  randomNode (forwardOnlyContract "rand_uniform"
      (forwardOnly "TorchLeanTest.CUDA.Stress")
      "LibTorch CUDA deterministic random-uniform buffers follow the seeded runtime contract.")
      fun count dtype () =>
    Buffer.randIO count key dtype

/-- A keep mask drawn from `key`: one with the frozen keep probability, zero otherwise. -/
private def bernoulli {s : Shape} (key : UInt64) : OpKernel [.frozen []] [.value s] :=
  randomNode (forwardOnlyContract "bernoulli_mask"
      (forwardOnly "TorchLeanTest.CUDA.Stress")
      "LibTorch CUDA deterministic Bernoulli masks follow the seeded runtime contract.")
      fun count dtype (probability, ()) =>
    Buffer.bernoulliIO count probability.item key dtype

/-- Dropout with a uniform sample and a frozen drop probability `p` (`Op.dropout`): one
`Buffer.dropout` call in each pass, an IEEE division by `1 - p` at a kept entry and `x * 0` at the
others. Every entry is `+0` when `p ≥ 1`, and the sample is a parent that receives no contribution,
as `distillLoss`'s teacher is. -/
private def dropout {s : Shape} : OpKernel [.value s, .detached s, .frozen []] [.value s] :=
  ofResult (pointwiseContract "dropout" elementwise .torchLeanTape)
      fun t name (xId, sampleId, p, ()) => do
    let x ← Tape.requireValue t xId s
    let drawn ← Tape.requireValue t sampleId s
    -- A mixed-precision step draws at the session's dtype and computes at a narrower one; the
    -- rule reads the sample at `x`'s scalar, as `Op.dropout` does.
    let sample := if drawn.dtype == x.dtype then drawn else drawn.cast x.dtype
    let node : Node SomeBuffer :=
      { name := some name
        value := { shape := s, buffer := Buffer.dropout x sample p.item }
        requiresGrad := (t.getNode? xId).any (·.requiresGrad)
        parents := #[xId, sampleId]
        backward := fun seed => do
          let seed ← seed.validateAt s
          pure #[(0, { shape := s, buffer := Buffer.dropout seed.buffer sample p.item })] }
    pure node

/-- `k`, recording with the device of its first parent with a value on the tape selected, so the
constants and uploads it makes sit on the device of the buffers it reads. With that device already
selected (`LibTorch.currentDevice`) it records as `k` does. A selection that fails returns the
tape it was given with the error, and a restoration of the previous selection that fails returns
`k`'s tape with the error, so the entry throws no exception. -/
private def onParentDevice {ins outs : List Port} (k : OpKernel ins outs) : OpKernel ins outs :=
  { k with
    record := fun t name dtype args => do
      let parents := (Port.Args.refs (κ := Nat) (fun id => id) ins args).filterMap id
      let some value := parents.findSome? t.getValue? | k.record t name dtype args
      let device := value.buffer.device
      if (← LibTorch.currentDevice) == device then k.record t name dtype args else
      match ← (LibTorch.setThreadDevice (device + 1)).toBaseIO with
      | .error e => pure (t, .error (toString e))
      | .ok previous =>
        let (t, result) ← k.record t name dtype args
        match ← (LibTorch.setThreadDevice previous).toBaseIO with
        | .ok _ => pure (t, result)
        | .error e => pure (t, .error (toString e)) }

end OpKernel

/-- The CUDA implementation of `op`, or `none` where LibTorch has none. Each entry records with the
device of its first parent with a value selected. -/
def OpKernel.ofOp {ins outs : List Port} (op : Op ins outs) : Option (OpKernel ins outs) :=
  Option.map OpKernel.onParentDevice <| match op with
  | .add => some OpKernel.add
  | .sub => some OpKernel.sub
  | .mul => some OpKernel.mul
  | .square => some OpKernel.square
  | .div .none => some OpKernel.div
  | .mulDiv => some OpKernel.mulDiv
  | .mulDivTangent => some OpKernel.mulDivTangent
  | .neg => some OpKernel.neg
  | .scale => some OpKernel.scale
  | .abs => some OpKernel.abs
  | .sqrt policy => some (OpKernel.sqrt policy)
  | .clamp .both .frozen .interior => some OpKernel.clamp
  | .nanToNum => some OpKernel.nanToNum
  | .maximum => some OpKernel.maximum
  | @Op.select _ .scalar => some OpKernel.select
  | .minimum => some OpKernel.minimum
  | .relu => some OpKernel.relu
  | .exp => some OpKernel.exp
  | .sin => some OpKernel.sin
  | .cos => some OpKernel.cos
  | .sinh => some OpKernel.sinh
  | .cosh => some OpKernel.cosh
  | .log => some OpKernel.log
  | .reciprocal => some OpKernel.reciprocal
  | .safeLogSoftplus => some OpKernel.safeLogSoftplus
  | .sigmoid => some OpKernel.sigmoid
  | .tanh => some OpKernel.tanh
  | .silu => some OpKernel.silu
  | .gelu .tanh => some OpKernel.gelu
  | .softplus .smooth => some OpKernel.softplus
  | .binaryCrossEntropyWithLogits => some OpKernel.binaryCrossEntropyWithLogits
  | .crossEntropy dim reduction .logits => some (OpKernel.crossEntropy dim reduction)
  | @Op.layerNorm seqLen embedDim _ normalized x _ _ _ =>
      some (OpKernel.layerNorm (seqLen := seqLen) (embedDim := embedDim) (normalized := normalized)
        (x := x))
  | .batchNorm dim => some (OpKernel.batchNorm dim)
  | .batchNormRunning dim => some (OpKernel.batchNormRunning dim)
  | .softmax dim => some (OpKernel.softmax dim)
  | .logSoftmax dim => some (OpKernel.logSoftmax dim)
  | .maskedSoftmax dim => some (OpKernel.maskedSoftmax dim)
  | @Op.linear lead _ _ => some (OpKernel.linear (lead := lead))
  | .mseLoss reduction => some (OpKernel.mseLoss reduction)
  | .huberLoss reduction => some (OpKernel.huberLoss reduction)
  | .attentionFromScores mask => some (OpKernel.attentionFromScores mask)
  | .scaledDotProductAttention mask .twoPass => some (OpKernel.scaledDotProductAttention mask)
  | .multiheadAttention h1 mask => some (OpKernel.multiheadAttention h1 mask)
  | .reshape _ => some OpKernel.reshape
  | .detach => some OpKernel.detach
  | .straightThrough => some OpKernel.straightThrough
  | .gather dims batchDims h => some (OpKernel.gather dims batchDims h)
  | .indexAt dim index => some (OpKernel.indexAt dim index)
  | .flip dims => some (OpKernel.flip dims)
  | .embedding => some OpKernel.embedding
  | .scatter (.reduce .sum true) dims h => some (OpKernel.scatterSum dims h)
  | .distillLoss dim reduction => some (OpKernel.distillLoss dim reduction)
  | @Op.topkMask s dim k => if dim.val + 1 == s.rank then some (OpKernel.topkMask k) else none
  | .rand key => some (OpKernel.rand key)
  | .bernoulli key => some (OpKernel.bernoulli key)
  | .dropout => some OpKernel.dropout
  | @Op.rfft s dim n _ =>
      if s.rank == 2 && dim.val == 1 && s.extent dim == n then some (OpKernel.rfft dim n)
      else none
  | @Op.irfft s dim n _ =>
      if s.rank == 2 && dim.val == 1 && s.extent dim == n / 2 + 1 then
        some (OpKernel.irfft dim n)
      else none
  | @Op.selectiveScan s dim sharedA sharedB =>
      if s.rank == 2 && dim.val == 0 then some (OpKernel.selectiveScan dim sharedA sharedB)
      else none
  | @Op.reduce s .sum dims false _ .leftFold =>
      if dims.map (·.val) == List.range s.rank then some (OpKernel.reduceSumAll dims)
      else match dims with
        | [axis] => some (OpKernel.reduceSumAxis axis)
        | _ => none
  | @Op.mean s dims false .leftFold =>
      if dims.map (·.val) == List.range s.rank then some (OpKernel.meanAll dims)
      else match dims with
        | [axis] => some (OpKernel.mean axis)
        | _ => none
  | .cat dim [n, m] => some (OpKernel.cat dim n m)
  | .slice [d] [start] [stop] [1] _ => some (OpKernel.slice d start stop)
  | .permute perm out _ => some (OpKernel.permute perm out)
  | .broadcast dims _ .scalar => some (OpKernel.broadcast dims)
  | .matmul lv rv _ _ broadcastA broadcastB => some (OpKernel.matmul lv rv broadcastA broadcastB)
  | .scaledMatmul lv rv _ _ broadcastA broadcastB =>
      some (OpKernel.scaledMatmul lv rv broadcastA broadcastB)
  | .pool .max window ceilMode _ =>
      if OpKernel.supportsPool window ceilMode then some (OpKernel.maxPool window ceilMode)
      else none
  | .pool (.avg true) window ceilMode =>
      if OpKernel.supportsPool window ceilMode then some (OpKernel.avgPool window ceilMode)
      else none
  | .smoothMaxPool window ceilMode =>
      if OpKernel.supportsPool window ceilMode then some (OpKernel.smoothMaxPool window ceilMode)
      else none
  | @Op.conv _ _ _ dims stride padLow padHigh dilation groups _ x y _ _ _ _ =>
      if OpKernel.isConvSupported dims then
        some (OpKernel.convLeading dims stride padLow padHigh dilation groups x y)
      else none
  | .convTranspose dims stride padLow padHigh outputPadding dilation groups =>
      if OpKernel.supportsConvTranspose dims padLow padHigh dilation outputPadding groups then
        some (OpKernel.convTranspose dims stride padLow padHigh outputPadding dilation groups)
      else none
  | _ => none

/-- The LibTorch CUDA implementation table as the planner sees it: the capsule of each entry's
contract for its operator, under provider `libTorch` on device `cuda`. -/
def implementation : Backend.Implementation :=
  Backend.Implementation.ofContracts "libtorch" .libTorch .cuda fun op =>
    (OpKernel.ofOp op).bind (·.contract?)

/-- `implementation` is the LibTorch CUDA table named `libtorch`, of provider `libTorch` on
device `cuda`. -/
theorem implementation_name :
    implementation.name = "libtorch" ∧ implementation.provider = .libTorch ∧
      implementation.device = .cuda :=
  ⟨rfl, rfl, rfl⟩

namespace Tape

/-- Record the registered operator `op` on the CUDA tape through its entry, under the node label
`name`, with `dtype` the session's buffer format: the extended tape with the outputs, or the given
tape with the error. An operator without an entry is an error, and so is a parent of a configured
scalar format (`Buffer.format?`) where the entry does not run such buffers, as in
`Session.cudaEntry`. -/
def apply {ins outs : List Port} (t : Tape SomeBuffer) (name : String) (op : Op ins outs)
    (args : Port.Args (fun _ => Nat) (Tensor Float ·) ins) (dtype : IO LibTorch.DType) :
    IO (Tape SomeBuffer × Result (Port.Outs (fun _ => Nat) outs)) :=
  match OpKernel.ofOp op with
  | some k =>
      let parents := (Port.Args.refs (κ := Nat) (fun id => id) ins args).filterMap id
      if !k.configuredFormats && parents.any fun id =>
          (t.getValue? id).any fun value => (Buffer.format? value.buffer).isSome then
        pure (t, .error s!"autograd: configured GPU arithmetic does not support `{name}`; use CPU")
      else k.record t name dtype args
  | none => pure (t, .error s!"torch: cuda: `{name}` is unsupported by LibTorch")

end Tape

end LibTorch
end TorchLean
