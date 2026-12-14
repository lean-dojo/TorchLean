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
public import TorchLean.Tensor.Movement.Positions
public import TorchLean.Tensor.Op.Args
public import TorchLean.NN.Backend.LibTorch
public import TorchLean.Tensor.Op.Table.Rule
public import TorchLean.Tensor.Op.Run
public import TorchLean.NN.LibTorch.OpKernel
public import TorchLean.NN.LibTorch.Product
public import TorchLean.NN.LibTorch.Layout
public import TorchLean.NN.LibTorch.DataEntry

/-!
# The CUDA implementation table

`LibTorch.OpKernel.ofOp op` is the CUDA implementation of the registered operator `op`, attributes
included, or `none` where LibTorch has none. `LibTorch.Tape.apply` records an operator on the CUDA
tape `Tape SomeBuffer` through its entry. An entry holds what the operator needs on the device: the
LibTorch kernel calls, the checks of shapes against the `UInt32` ABI, the node with its parents and
the workspace the node keeps for its backward (released with the tape). The entries are in
this module, `TorchLean.NN.LibTorch.Product` (the matrix products and contractions) and
`TorchLean.NN.LibTorch.Layout` (strided slices, padding and concatenation of any number of inputs);
the structure, the readers of an entry's arguments and the entry builders are in
`TorchLean.NN.LibTorch.OpKernel`. A two-input concatenation and a unit-step slice along one axis
keep their own entries, which along the first axis also run buffers of a configured scalar format.

Every entry builds its nodes with `Tape.node`, directly or through `Tape.unary`, `Tape.binary` and
`Tape.binaryWith`, so a node requires a gradient when one of its parents does and its backward
computes only the contributions of the parents that require one: separate parts through `Tape.pick`,
and the gradients of one native call that returns several through that call's output mask
(`Tape.mask`, then `Tape.keep`): the extrema, cross-entropy, layer normalization, the convolutions
and the selective scan. The attention pullback `Buffer.attentionValuesBackward`, the batch-norm
rows (`Buffer.batchNormRowsBackward`) and the scatter extrema compute their cotangents together,
and their nodes keep the flagged ones.

The entries of data and the adapters of every entry are in `TorchLean.NN.LibTorch.DataEntry`.
A frozen, index, Boolean or integer argument is a tape node or host data (`Tape.Args`), and a
Boolean output is a node holding a buffer of `1` and `0` in its operands' dtype (`SomeBuffer.bool`),
with no gradient, whose parents are the operand nodes. Every entry lists the nodes it reads at
frozen, index, Boolean and integer ports among the parents of the nodes it returns, after their own
(`OpKernel.withReads`); those parents carry no gradient. The comparisons `eq ne lt le gt ge`, the
predicates `isNaN isInf isFinite` and the Boolean operators `logicalNot logicalAnd logicalOr
logicalXor` at the scalar element run on the device and append such a node (`booleanEntry`),
reading a frozen operand at a node without moving it to the host. A Boolean input at a node
(`select`, `maskedSoftmax`, `cast .bool`, the mask input of `attentionFromScores`,
`scaledDotProductAttention` and `multiheadAttention`) is read from the tape, and host data is
uploaded through the device cache of masks (`Tape.requireMask`); a value node there is an error
(`Tape.requireBool`). A data movement at Boolean elements runs the entry of its scalar form on the
Boolean nodes (`OpKernel.onBool`). Every other entry takes its frozen inputs on the host (`Parents`,
read back by `Tape.hostParents`). An operator whose ports are all frozen, index, Boolean or integer
data and that has no device entry (the integer and bitwise operators, `argmax`, `argmin`, the index
codecs, the comparisons of integer words, the data movements of words and those Boolean movements
whose scalar form has no entry) runs through `OpKernel.dataOnly?`, which computes it on the host
with its own rule and returns host data, since index and integer data have no device form here (the
buffers hold floating-point formats only).

The backward closures return fresh gradient buffers, which the tape's gradient accumulator owns.
A temporary buffer is freed with its last reference.
-/

public section

open TorchLean.Shape (size)

namespace TorchLean
namespace LibTorch

namespace OpKernel

open Backend.LibTorch Coverage
open TorchLean.Tape (Node)

/-! ## Elementwise entries -/

private def add {s : Shape} : OpKernel [.value s, .value s] [.value s] :=
  ofResult (pointwiseContract "add" elementwise .torchLeanTape) (configuredFormats := true)
      fun t name (a, b, ()) =>
    Tape.binaryWith t name a b s s s Buffer.add fun _a _b dLdy flags =>
      -- Two contributions get two handles of one storage (`Buffer.duplicate`), one gets a copy.
      if flags.all id then
        let (da, db) := Buffer.duplicate dLdy
        #[(0, { shape := s, buffer := da }), (1, { shape := s, buffer := db })]
      else Tape.pick flags #[(0, s, fun _ => Buffer.copy dLdy), (1, s, fun _ => Buffer.copy dLdy)]

private def sub {s : Shape} : OpKernel [.value s, .value s] [.value s] :=
  ofResult (pointwiseContract "sub" elementwise .torchLeanTape) (configuredFormats := true)
      fun t name (a, b, ()) =>
    Tape.binary t name a b s s s Buffer.sub (fun _a _b dLdy => Buffer.copy dLdy)
      fun _a _b dLdy => Buffer.neg dLdy

private def mul {s : Shape} : OpKernel [.value s, .value s] [.value s] :=
  ofResult (pointwiseContract "mul" elementwise .torchLeanTape) (configuredFormats := true)
      fun t name (a, b, ()) =>
    Tape.binary t name a b s s s Buffer.mul (fun _a b dLdy => Buffer.mul dLdy b)
      fun a _b dLdy => Buffer.mul dLdy a

/-- Division with the CPU rule's pullbacks `g / b` and `-(Context.mulDivSquare g a 1 b)`
(`Buffer.mulDivSquare`), formed from `g`, `a` and `b` without the quotient `a / b`, which can
underflow where `-g a / b²` is normal. -/
private def div {s : Shape} : OpKernel [.value s, .value s] [.value s] :=
  ofResult (pointwiseContract "div" empty .torchLeanTape) (configuredFormats := true)
      fun t name (a, b, ()) =>
    Tape.binary t name a b s s s Buffer.div (fun _a b dLdy => Buffer.div dLdy b)
      fun a b dLdy => Buffer.neg (Buffer.mulDivSquare dLdy a (Buffer.onesLike b) b)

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
    pure <| Tape.node t name { shape := s, buffer := Buffer.mulDiv a b c } #[aId, bId, cId]
      fun g flags => pure <| Tape.pick flags #[(0, s, fun _ => Buffer.mulDiv g b c),
        (1, s, fun _ => Buffer.mulDiv g a c),
        (2, s, fun _ => Buffer.neg (Buffer.mulDivSquare g a b c))]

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
    pure <| Tape.node t name { shape := s, buffer := Buffer.mulDivTangent a b c da db dc } ids
      fun g flags =>
        -- One zero buffer for the two parts that read it, made only if one of them runs.
        let zero := Thunk.mk fun _ => Buffer.zerosLike g
        pure <| Tape.pick flags #[(0, s, fun _ => Buffer.mulDivTangent g b c zero.get db dc),
          (1, s, fun _ => Buffer.mulDivTangent g a c zero.get da dc),
          (2, s, fun _ => Buffer.mulDivTangentBackwardDivisor g a b c da db dc),
          (3, s, fun _ => Buffer.mulDiv g b c), (4, s, fun _ => Buffer.mulDiv g a c),
          (5, s, fun _ => Buffer.neg (Buffer.mulDivSquare g a b c))]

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
      Tape.binaryWith t name a b s s s Buffer.maximum fun a b g flags =>
        let (da, db) := Buffer.maximumBackward a b g (Tape.mask flags)
        Tape.keep flags #[(0, s, da), (1, s, db)]

/-- The minimum of two parents, with the tie and repeated-parent conventions of `maximum`. -/
private def minimum {s : Shape} : OpKernel [.value s, .value s] [.value s] :=
  ofResult (pointwiseContract "min" elementwise .backend) fun t name (a, b, ()) =>
    if a == b then
      Tape.unary t name a s s (fun x => Buffer.minimum x x) fun _ seed => Buffer.scale seed 1.0
    else
      Tape.binaryWith t name a b s s s Buffer.minimum fun a b g flags =>
        let (da, db) := Buffer.minimumBackward a b g (Tape.mask flags)
        Tape.keep flags #[(0, s, da), (1, s, db)]

/-- `Op.select`: the entry of the first value where the condition holds and of the second
elsewhere (`Buffer.select`), each copied. The condition is a Boolean node of the tape, read on the
device, or a host mask, uploaded (`Tape.requireMask`). The pullbacks are `Tensor.selectBackward`'s,
the cotangent where the parent is selected and `+0` elsewhere, and one node at both positions
receives their sum. The node keeps an uploaded condition as workspace. -/
private def select {s : Shape} : OpKernel [.bool s, .value s, .value s] [.value s] :=
  ofResult (pointwiseContract "select" elementwise .torchLeanTape)
      fun t name (condition, xId, yId, ()) => do
    let x ← Tape.requireValue t xId s
    let y ← Tape.requireValue t yId s
    unless Buffer.storedFormat x == Buffer.storedFormat y do
      throw "autograd: select operands have different dtypes"
    let (holds, made) ← Tape.requireMask t condition x.dtype
    pure <| Tape.node t name { shape := s, buffer := Buffer.select holds x y } #[xId, yId]
      (workspace := if made then #[SomeBuffer.ofWorkspace holds] else #[]) fun g flags =>
        let zero := Thunk.mk fun _ => Buffer.zerosLike g
        pure <| Tape.pick flags #[(0, s, fun _ => Buffer.select holds g zero.get),
          (1, s, fun _ => Buffer.select holds zero.get g)]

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
private def gelu {s : Shape} (approximate : GELUApproximation) : OpKernel [.value s] [.value s] :=
  ofResult (match approximate with
      | .tanh => geluContract
      | .none => vendorMathContract "gelu_erf" (full "TorchLeanTest.CUDA.Layout") .torchLeanTape)
      fun t name (x, ()) =>
    Tape.unary t name x s s (Buffer.gelu · approximate) (Buffer.geluBackward · · approximate)

/-- The error function from the vendor math library (`Buffer.erf`, ATen's `erf`, not FloatLib's
`Model.erf` of the CPU rule, correctly rounded where `Model.erfCertified` holds), with
`Tensor.erfBackward`'s pullback `2 / √π * exp (-(x * x)) * g`, its constant computed in the dtype
(`DType.constant`). -/
private def erf {s : Shape} : OpKernel [.value s] [.value s] :=
  ofResult (vendorMathContract "erf" (full "TorchLeanTest.CUDA.Layout") .torchLeanTape)
      fun t name (x, ()) =>
    Tape.unary t name x s s Buffer.erf fun x dLdy =>
      let d := Buffer.dtype x
      let c := Buffer.full (Buffer.size x)
        (d.constant (2 / Float32.sqrt (FloatLib.Numerics.MathFunctions.pi : Float32))
          (2 / Float.sqrt (FloatLib.Numerics.MathFunctions.pi : Float))) d
      Buffer.mul (Buffer.mul c (Buffer.exp (Buffer.neg (Buffer.mul x x)))) dLdy

/-- The power `x ^ y` (`Buffer.pow`, the dtype's C `pow` through ATen), with the ordinary
pullbacks of the CPU rule without its range recovery: `(y * x ^ (y - 1)) * g` to the base, `0 * g`
where `y` is zero (`Numeric.powBackwardBase`), and to a live exponent `g * (x ^ y * log x)`,
`g * 0` where `x` is zero and `y` is not negative (`Numeric.powerExponentBackward`). -/
private def powBase (x y g : Buffer) : Buffer :=
  let zero := Buffer.zerosLike x
  let slope := Buffer.mul y (Buffer.pow x (Buffer.sub y (Buffer.onesLike x)))
  Buffer.mul (Buffer.select (Buffer.eq y zero) zero slope) g

/-- The power with a frozen exponent: `powBase`'s pullback to the base. -/
private def powFrozen {s : Shape} : OpKernel [.value s, .frozen s] [.value s] :=
  ofResult (vendorMathContract "pow" (full "TorchLeanTest.CUDA.Layout") .torchLeanTape)
      fun t name (x, y, ()) => do
    let xb ← Tape.requireValue t x s
    let yb := Buffer.ofFloatArray (y.to FloatArray) (Buffer.dtype xb)
    Tape.unary t name x s s (fun x => Buffer.pow x yb) fun x g => powBase x yb g

/-- The power with a live exponent: `powBase`'s pullback to the base and
`g * (x ^ y * log x)` to the exponent, `g * 0` where `x` is zero and `y` is not negative. -/
private def powLive {s : Shape} : OpKernel [.value s, .value s] [.value s] :=
  ofResult (vendorMathContract "pow" (full "TorchLeanTest.CUDA.Layout") .torchLeanTape)
      fun t name (x, y, ()) =>
    Tape.binary t name x y s s s Buffer.pow powBase fun x y g =>
      let zero := Buffer.zerosLike x
      let vanishes := Buffer.mul (Buffer.eq x zero) (Buffer.ge y zero)
      Buffer.mul g (Buffer.select vanishes zero (Buffer.mul (Buffer.pow x y) (Buffer.log x)))

/-- The binary64 value whose upload in `dtype` (`Buffer.ofFloatArray` rounds binary64 once to
binary32, binary16 or bfloat16, to the 16-bit formats through a binary32 value rounded to odd,
`narrowed` in `buffer.cpp`) is the natural `n` rounded once to `dtype`, ties to even, as `Op.cast`'s
rule casts it at a scalar of that format. Below `2 ^ 53` for binary32, and `2 ^ 24` for binary16 and
bfloat16, it is `n` itself, exact in binary64, which the upload rounds once. Above, it is `n`
rounded to that many bits toward zero with the last bit set when bits were dropped (rounding to
odd), whose rounding to binary32 (24 bits), binary16 (11) or bfloat16 (8) is that of `n` itself,
since the kept bits exceed the target's by at least two (Boldo and Melquiond, "Emulation of FMA and
correctly rounded sums: proved algorithms using rounding to odd", IEEE Trans. Computers 2008).
Binary64 and configured formats take `n.toFloat`. -/
def castUploadValue (dtype : DType) (n : Nat) : Float :=
  let bits := match dtype with
    | .float32 => 53
    | .float16 | .bfloat16 => 24
    | .float64 | .encoded => 0
  if bits == 0 || n < 2 ^ bits then n.toFloat
  else
    let dropped := n.log2 + 1 - bits
    let kept := n >>> dropped
    let odd := if kept <<< dropped == n then kept else kept ||| 1
    odd.toFloat.scaleB dropped

/-- The cast of index or integer entries to the scalar (`Op.cast (.index _)`, `Op.cast (.integer
_ _)`), whose port holds host data, which has no device form here (`Tape.hostData`): the values
`read` computes on the host for the session's dtype, uploaded in that dtype as a node without
parents and without a gradient. -/
private def castData {s : Shape} (source : Op.CastSource)
    (read : DType → Tape.Args (Tensor Float ·) [source.port s] → Result FloatArray) :
    OpKernel [source.port s] [.value s] where
  record t name dtype args := do
    let d ← dtype
    match read d args with
    | .error message => pure (t, .error s!"autograd: cuda: {name}: {message}")
    | .ok y =>
      let (t, id) := t.leaf { shape := s, buffer := Buffer.ofFloatArray y d }
        (name := some name) (requiresGrad := false)
      pure (t, .ok (id, ()))
  contract? := some <| forwardOnlyContract "cast" empty
    "Index and integer entries are cast on the host and uploaded, each rounded once to the dtype."

/-- `castData` of `source`: in binary64 and configured formats the rule at `Float` on the host
data; in binary32, binary16 and bfloat16 each entry's magnitude through `castUploadValue` and its
sign, so that the upload rounds it once to the dtype, as the rule at that format does, where the
rule at `Float` followed by the upload would round an integer above `2 ^ 53` twice. -/
private def castHost {s : Shape} (source : Op.CastSource) (data : ∀ {β : Type} [Storage β],
      Port.FrozenArg (fun _ => Nat) (Tensor β ·) s → Result (Tensor β s)) :
    OpKernel [source.port s] [.value s] :=
  castData source fun d args =>
    let wide := d == .float64 || d == .encoded
    match source, args with
    | .index bound, (x, ()) => do
        let x ← data x
        if wide then
          let some rule := (Op.cast (s := s) (.index bound)).rule? (α := Float)
            | throw "no rule"
          pure ((rule.forward (x, ())).1.to FloatArray)
        else
          pure (FloatArray.mk (x.toArray.map fun i => castUploadValue d i.val))
    | .integer signed width, (x, ()) => do
        let x ← data x
        if wide then
          let some rule := (Op.cast (s := s) (.integer signed width)).rule? (α := Float)
            | throw "no rule"
          pure ((rule.forward (x, ())).1.to FloatArray)
        else
          pure (FloatArray.mk (x.toArray.map fun w =>
            let k := Word.toInteger signed w
            let v := castUploadValue d k.natAbs
            if k < 0 then -v else v))
    | .bool, _ => throw "a Boolean cast has its own entry"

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
      (fun x y dLdy =>
        let ones := Buffer.full n 1.0 (Buffer.dtype x)
        let complement := Buffer.sub ones y
        let negX := Buffer.neg x
        let sigPos := Buffer.sigmoid x
        let sigNeg := Buffer.sigmoid negX
        let towardOne := Buffer.mul complement sigPos
        let towardZero := Buffer.mul y sigNeg
        let slope := Buffer.sub towardOne towardZero
        Buffer.mul slope dLdy)
      fun x _y dLdy => Buffer.neg (Buffer.mul x dLdy)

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
    Tape.binaryWith t name logits target s s Shape.scalar
      (fun logits target => Buffer.crossEntropy logits target s.toArray axis32 mean)
      fun logits target seed flags =>
        let (dLogits, dTarget) := Buffer.crossEntropyBackward logits target seed s.toArray
          axis32 mean (Tape.mask flags)
        Tape.keep flags #[(0, s, dLogits), (1, s, dTarget)]

/-- `Context.orFinite` at each entry of two buffers of one length and dtype: the entry of `a` where
it is finite, else that of `b` where that is finite, else that of `a`, each copied. An entry times
zero is a NaN exactly where the entry is not finite, and `Buffer.select` reads a NaN condition as
nonzero. -/
private def orFiniteEach (a b : Buffer) : Buffer :=
  Buffer.select (Buffer.scale a 0.0) (Buffer.select (Buffer.scale b 0.0) a b) a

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
  let vector : Shape := .dim embedDim .scalar
  pure <| Tape.node t name { shape := outShape, buffer := y } #[xId, gammaId, betaId]
    (workspace := if empty then #[] else #[xHat, invStd].map SomeBuffer.ofWorkspace)
    fun g flags => do
      if empty then
        return Tape.pick flags #[(0, outShape, fun _ => Buffer.zerosLike g 0),
          (1, vector, fun _ => Buffer.zerosLike gamma cols32),
          (2, vector, fun _ => Buffer.zerosLike gamma cols32)]
      checkDivCount "layer_norm" (Buffer.dtype g) embedDim
      let (dx, dGamma, dBeta) :=
        Buffer.layerNormBackward g xHat invStd gamma rows32 cols32 (Tape.mask flags)
      pure <| Tape.keep flags #[(0, outShape, dx), (1, vector, dGamma), (2, vector, dBeta)]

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
    "BatchNorm VJP with batch statistics calls the native backward kernel; with running \
      statistics Lean composes it from LibTorch numerical primitives."
    .torchLeanTape .implementationDefined

/-- The node of batch normalization of `x : s` along `dim` with batch statistics, with
`Normalization.normalizedRows`'s formula on each channel's row, its entries at every other
coordinate: each centered row is divided by its scale before it is squared. One native kernel
normalizes every row (`Buffer.batchNormRows` on the `(outer, channels, inner)` view of the
storage, so no axis moves, at any rank and along any axis). In a row with a centered entry that is
not finite, a normalized entry or inverse standard deviation that is not finite is that of the
rescaled steps of `normalizedRows`, where that is finite (`Tensor.orFiniteWhere`): on the input
divided by `p = 2 ^ (Nat.log2 n + 2)`, for the `n` positions of a channel, with
`r = sqrt |epsilon| / p` in place of `sqrt |epsilon|` and `(r / scale) ^ 2` with the sign of
epsilon in place of `epsilon / scale / scale`, so that the scale is positive wherever `r` is, also
where `epsilon / p ^ 2` underflows. `r` is computed in the dtype and can round to zero too: in
binary16 at `epsilon = 2^-24` a row of 2048 entries `2 ^ 15` gives `0 / 0`, as
`Normalization.normalizedFibers` states. One kernel (`Buffer.batchNormRescaled`) reads the row
flags of the first and computes the rescaled steps of the flagged rows on the device, every row
sum of those steps a left fold, so no flag is read on the host and a row without one costs a copy.
The output is the chosen normalized input times `gamma` plus `beta`, and the node keeps the
normalized input and the inverse standard deviation, so the pullback, one native kernel
(`Buffer.batchNormRowsBackward`), reads the values the forward used. With no channels or no
positions the node calls no primitive: the output and the input gradient are empty and the scale
and bias gradients are zero, as `TorchLean.BatchNorm.backward` defines them. -/
private def batchNormNode (s : Shape) (dim : Fin s.rank) (t : Tape SomeBuffer) (name : String)
    (xId gammaId betaId : Nat) (epsilon : Float) : Result (Node SomeBuffer) := do
    let channels := s.extent dim
    let some rows32 := Bytes.toUInt32? channels | throw SomeBuffer.tooLarge
    let some outer := Bytes.toUInt32? (s.take dim.val).prod | throw SomeBuffer.tooLarge
    let some inner := Bytes.toUInt32? (s.drop (dim.val + 1)).prod | throw SomeBuffer.tooLarge
    let cols : Nat := (s.take dim.val).prod * (s.drop (dim.val + 1)).prod
    let x ← Tape.requireValue t xId s
    checkDivCount "batch_norm" (Buffer.dtype x) cols
    let gamma ← Tape.requireValue t gammaId (.dim channels .scalar)
    let beta ← Tape.requireValue t betaId (.dim channels .scalar)
    let vector : Shape := .dim channels .scalar
    if channels == 0 || cols == 0 then
      return Tape.node t name { shape := s, buffer := Buffer.zerosLike x 0 }
        #[xId, gammaId, betaId] fun g flags =>
          pure <| Tape.pick flags #[(0, s, fun _ => Buffer.zerosLike g 0),
            (1, vector, fun _ => Buffer.zerosLike gamma rows32),
            (2, vector, fun _ => Buffer.zerosLike gamma rows32)]
    let spread := fun v =>
      Buffer.broadcastTo v #[channels] #[outer.toNat, channels, inner.toNat] #[0, 1, 0]
    let epsVec := Buffer.full rows32 epsilon (Buffer.dtype x)
    let root := Buffer.sqrt (Buffer.abs epsVec) .clampNegative
    -- The row flags (NaN where a centered entry is not finite), the normalized input, `1 / std`
    -- and the scale of each row.
    let (flag, xHat, inverse, scale) := Buffer.batchNormRows x root outer rows32 inner epsilon
    let invStd := Buffer.div inverse scale
    -- The kernel takes the rescaled steps exactly in the flagged rows; an epsilon that is not
    -- finite makes them give NaNs too.
    let (xHat, invStd) := Buffer.batchNormRescaled x flag xHat invStd root outer rows32 inner
      (epsilon.toBits >>> 63 == 1)
    let y := Buffer.add (Buffer.mul xHat (spread gamma)) (spread beta)
    pure <| Tape.node t name { shape := s, buffer := y } #[xId, gammaId, betaId]
      (workspace := #[xHat, invStd].map SomeBuffer.ofWorkspace) fun g flags =>
        -- As `BatchNorm.normalizedBackward`: invStd * ((dXhat - m1) - xHat * m2), with m1 and m2
        -- the row means of dXhat = g * gamma and dXhat * xHat, and the sums over each row of
        -- g * xHat and g for the scale and the bias, in one native call.
        let (dx, dGamma, dBeta) :=
          Buffer.batchNormRowsBackward g xHat gamma invStd outer rows32 inner
        pure <| Tape.keep flags #[(0, s, dx), (1, vector, dGamma), (2, vector, dBeta)]

/-- Batch normalization along `dim` with batch statistics: one node, `batchNormNode`, along every
axis. -/
private def batchNorm {s : Shape} (dim : Fin s.rank) :
    OpKernel [.value s, .value [s.extent dim], .value [s.extent dim], .frozen []] [.value s] :=
  ofRecording batchNormContract fun name (x, gamma, beta, epsilon, ()) => do
    Recording.append (batchNormNode s dim · name x gamma beta epsilon.item)

/-- Batch normalization along `dim` with frozen running statistics
(`Tensor.batchNorm x dim gamma beta (.running mean var) epsilon`), with each channel vector
broadcast along `dim`. The denominator of a channel is `BatchNorm.runningStd`: the IEEE root
`sqrt (var + epsilon)` (`Buffer.sqrt`), or, where the sum is not finite, `h + h` for the root `h`
of `var / 4 + epsilon / 4`, where that is finite. The normalized input is
`BatchNorm.runningNormalized`: `(x - mean) / denominator`, or, where that is not finite, the same
quotient of `x` and `mean` halved by the denominator halved, where that is finite, each halving
the exact quotient rounded once; one kernel (`Buffer.batchNormHalved`) takes the halved quotient
at those entries on the device, so no flag is read on the host. The result is the normalized input
times `gamma` plus `beta`. A statistic that is a tape node (the running buffers of a layer) is
read on the device, converted to the input's dtype where it has another one, and host data is
uploaded in that dtype (`OpKernel.operand`), so no statistic goes through the host; epsilon is
read on the host (`Tape.hostScalar`). Neither the statistics nor epsilon receive a gradient. The
node keeps the normalized input and the broadcast `gamma` and denominator for the pullback. A
failed read or upload is the entry's error. -/
private def batchNormRunning {s : Shape} (dim : Fin s.rank) :
    OpKernel [.value s, .value [s.extent dim], .value [s.extent dim], .frozen [s.extent dim],
      .frozen [s.extent dim], .frozen []] [.value s] where
  record := fun t name _ (xId, gammaId, betaId, mean, var, epsilon, ()) => do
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
      let statistic := fun (p : Port.FrozenArg (fun _ => Nat) (Tensor Float ·) [channels]) => do
        match ← operand t (pure dtype) p with
        | .ok b => pure (if Buffer.dtype b == dtype then b else Buffer.cast b dtype)
        | .error message => throw (IO.userError message)
      let node : Result (Node SomeBuffer) ← try
        let epsilon ← IO.ofExcept (← Tape.hostScalar t epsilon)
        let meanBuf ← statistic mean
        let varBuf ← statistic var
        let inDims := #[channels]
        let outDims := s.toArray
        let axisMap := Broadcast.axisMap (s := [channels]) (t := s) fun _ => dim
        let spread := fun v => Buffer.broadcastTo v inDims outDims axisMap
        let epsVec := Buffer.full channels32 epsilon dtype
        let quarter := fun v => Buffer.divCount v 4
        let sum := Buffer.add varBuf epsVec
        let root := Buffer.sqrt (Buffer.add (quarter varBuf) (quarter epsVec))
        -- An entry times zero is a NaN exactly where the entry is not finite, so the quartered
        -- root replaces only the root of a sum that is not finite.
        let denominator := orFiniteEach (Buffer.sqrt sum)
          (Buffer.select (Buffer.scale sum 0.0) (Buffer.add root root) (Buffer.sqrt sum))
        let denominatorB := spread denominator
        let meanB := spread meanBuf
        let xHat := Buffer.batchNormHalved (Buffer.div (Buffer.sub x meanB) denominatorB) x meanB
          denominatorB
        let gammaB := spread gamma
        let y := Buffer.add (Buffer.mul xHat gammaB) (spread beta)
        pure <| .ok <| Tape.node t name { shape := s, buffer := y } #[xId, gammaId, betaId]
          (workspace := #[xHat, gammaB, denominatorB].map SomeBuffer.ofWorkspace) fun g flags =>
            pure <| Tape.pick flags #[
              (0, s, fun _ => Buffer.div (Buffer.mul g gammaB) denominatorB),
              (1, [channels], fun _ =>
                Buffer.broadcastToBackward (Buffer.mul g xHat) inDims outDims axisMap),
              (2, [channels], fun _ => Buffer.broadcastToBackward g inDims outDims axisMap)]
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
the input's shape, a node of the tape or host data (`Tape.requireMask`), moves with the input, and
the row kernels receive it as a buffer of the input's dtype, nonzero where an entry is allowed.
Empty tensors are copied.
-/
@[inline] private def rowOp {s : Shape} (t : Tape SomeBuffer) (name : String) (xId : Nat)
    (axis : Nat) (forward : Buffer → UInt32 → UInt32 → Option Buffer → Buffer)
    (backward : Buffer → Buffer → UInt32 → UInt32 → Buffer)
    (mask : Option (Port.FrozenArg (fun _ => Nat) (Tensor Bool ·) s) := none) :
    Result (Node SomeBuffer) := do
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
  let allowed ← mask.mapM fun mask => do
    pure (Buffer.applySwaps (← Tape.requireMask t mask x.dtype).1 s steps)
  let yMoved := forward (Buffer.applySwaps x s steps) rows32 cols32 allowed
  let y := Buffer.applySwaps yMoved moved back
  pure <| Tape.node t name { shape := s, buffer := y } #[xId]
    (workspace := if steps.isEmpty then #[] else #[SomeBuffer.ofWorkspace yMoved]) fun g _ =>
      let dxMoved := backward yMoved (Buffer.applySwaps g s steps) rows32 cols32
      pure #[(0, { shape := s, buffer := Buffer.applySwaps dxMoved moved back })]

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
    pure <| Tape.node t name { shape := lead ++ [outDim], buffer := yBuf } #[wId, bId, xId]
      fun g flags => pure <| Tape.pick flags #[
        (0, [outDim, inDim], fun _ =>
          Buffer.bmm reproducible g xBuf one32 out32 rows32 in32 (transposeA := 1)),
        (1, [outDim], fun _ =>
          if lead.isEmpty then Buffer.copy g else Buffer.reduceSumAxis g rows 0),
        (2, lead ++ [inDim], fun _ => Buffer.bmm reproducible g wBuf one32 rows32 out32 in32)]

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
    pure <| Tape.node t name { shape := Shape.scalar, buffer := loss } #[yhatId, targetId]
      (workspace := #[diff].map SomeBuffer.ofWorkspace) fun g flags =>
        -- `Tensor.mseLossBackward` times the seed, made once for the parts that read it.
        let dYhat := Thunk.mk fun _ =>
          let slope := if mean then Buffer.mseSlope diff count else Buffer.add diff diff
          Buffer.mul slope (broadcastScalarToShape g s)
        pure <| Tape.pick flags #[(0, s, fun _ => dYhat.get),
          (1, s, fun _ => Buffer.scale dYhat.get (-1.0))]

/-- `Op.huberLoss reduction` with the target and the threshold frozen: `Loss.Huber.term` at each
entry (`Buffer.huberTerms`), summed by `reduceSum` and, at `.mean`, divided once by the count
(`divCount`). A target that is a tape node is read on the device, converted to the prediction's
dtype where it has another one, and host data is uploaded in that dtype (`OpKernel.operand`); the
threshold is read on the host (`Tape.hostScalar`). The node keeps the difference for the pullback,
the slope of `Tensor.huberLossBackward` (`Buffer.huberSlope`) times the seed. A failed read or
upload is the error. -/
private def huberLoss {s : Shape} (reduction : Loss.Reduction) :
    OpKernel [.value s, .frozen s, .frozen []] [.value .scalar] where
  record := fun t name _ (predictionId, target, delta, ()) => do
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
        let dtype := Buffer.dtype prediction
        let targetBuf ← match ← operand t (pure dtype) target with
          | .ok b => pure (if Buffer.dtype b == dtype then b else Buffer.cast b dtype)
          | .error message => throw (IO.userError message)
        let threshold ← IO.ofExcept (← Tape.hostScalar t delta)
        let count := (Tensor.meanDenominator s).toUInt64
        let terms := Buffer.huberTerms prediction targetBuf threshold
        let diff := Buffer.sub prediction targetBuf
        let total := Buffer.reduceSum terms
        let loss := if mean then Buffer.divCount total count else total
        pure <| .ok <| Tape.node t name { shape := Shape.scalar, buffer := loss }
          #[predictionId] (workspace := #[diff].map SomeBuffer.ofWorkspace) fun g _ =>
            let slope := Buffer.huberSlope diff threshold
            let scaled := if mean then Buffer.divCount slope count else slope
            pure #[(0, { shape := s, buffer := Buffer.mul scaled (broadcastScalarToShape g s) })]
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

private def broadcast {s t : Shape} (dims : Fin s.rank → Fin t.rank) :
    OpKernel [.value s] [.value t] :=
  ofResult (viewContract "broadcast" empty .backend) fun tape name (x, ()) =>
    broadcastNode dims tape name x

/-! ## Convolution and pooling

The pooling and transposed-convolution kernels take one channel-first sample `(C, spatial...)` with
one to three spatial axes, the window parameters as dimension arrays, padding equal before and
after, unit dilation and one group. Pooling folds the axes before the spatial ones, which have the
unit window, into `C`, one channel when there are none. The convolution kernel takes a batch
`(N, C, spatial...)`, PyTorch's packed grouped kernel, and dilation and padding before and after
each axis. An input whose batch axis stands for several leading axes, or for none, is viewed as that
batch. The pooling and transposed-convolution checks keep the order and texts of the native spatial
operations: rank, kernel and stride, the channels, then each array against the `UInt32` ABI, then
the output size. Every stride and dilation reaches the native calls clamped where it is not read
(`windowed`, `transposedWindowed`), with the same output extents and the same cells read, so an
attribute of `2^32` or more along an axis of one window passes the `UInt32` check.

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

/-- The strides and dilations of a convolution or pool along its spatial axes as the native calls
take them, clamped where they are not read. A dilation along an axis whose kernel has one cell is
`1`, since the kernel covers one cell at any dilation. A stride above `n + low + high + e + 1`, with
`e` the dilated kernel extent, is that bound: at it and at every larger stride the axis has the
same windows, one at offset zero or none, in floor mode (`Shape.windowCount`) and in ceil mode
(`Shape.poolExtent`), so the native calls compute the same output extents and read the same cells,
and a stride of `2^32` or more along an axis of one window stays below the native interface's
`UInt32` bound. -/
private def windowed (spatial kernel stride padLow padHigh dilation : List Nat) :
    List Nat × List Nat :=
  let dilation := (kernel.zip dilation).map fun (k, d) => if k ≤ 1 then 1 else d
  let bounds := ((spatial.zip kernel).zip ((padLow.zip padHigh).zip dilation)).map
    fun ((n, k), ((low, high), d)) => n + low + high + Shape.dilatedKernelExtent k d + 1
  ((stride.zip bounds).map fun (s, b) => min s b, dilation)

/-- The strides and dilations of a transposed convolution as the native calls take them, clamped
where they are not read: along an axis of at most one input entry the stride, and along an axis
whose kernel has at most one cell the dilation, is at most the output padding plus one. The output
extents (`Shape.convTransposeOutDim`) and the cells read stay the same, and so does whether the
output padding lies below the larger of the two, which the native call requires. -/
private def transposedWindowed (spatial kernel stride outputPadding dilation : List Nat) :
    List Nat × List Nat :=
  let cap (extent value padding : Nat) := if extent ≤ 1 then min value (padding + 1) else value
  (((spatial.zip stride).zip outputPadding).map fun ((n, s), e) => cap n s e,
    ((kernel.zip dilation).zip outputPadding).map fun ((k, d), e) => cap k d e)

/-- The native metadata of a pool along the axes the native kernels pool. -/
private structure PoolGeometry where
  /-- The kernel extent of each pooled axis. -/
  kernel : List Nat
  /-- The stride of each pooled axis. -/
  stride : List Nat
  /-- The padding before each pooled axis. -/
  padLow : List Nat
  /-- The padding after each pooled axis. -/
  padHigh : List Nat
  /-- The dilation of each pooled axis. -/
  dilation : List Nat
  /-- Bit 0 for ceil mode, bit 1 for an average whose divisor counts padding cells. -/
  mode : UInt32

/-- The native metadata of a pool with `window` along `window.pooledAxes`: the kernel, stride,
padding before and after, and dilation of each such axis, and the mode word of `ceilMode` and
`countIncludePad`. The axes before them have the unit window and fold into the native channel
count. Every window has native metadata. -/
private def poolGeometry {s : Shape} (window : Shape.Window s.rank) (ceilMode : Bool)
    (countIncludePad : Bool := true) : PoolGeometry :=
  let axes := window.pooledAxes
  { kernel := axes.map window.kernel, stride := axes.map window.stride
    padLow := axes.map window.padLow, padHigh := axes.map window.padHigh
    dilation := axes.map window.dilation
    mode := (if ceilMode then 1 else 0) + (if countIncludePad then 2 else 0) }

/-- A native pool call on a buffer of `inC` channels: the input spatial extents, the kernel,
stride, padding before and after and dilation arrays, the mode word and the channel count. -/
private abbrev PoolCall (β : Type) :=
  Array Nat → Array Nat → Array Nat → Array Nat → Array Nat → Array Nat → UInt32 → UInt32 → β

/-- A pool's native call on an input buffer of shape `s`: `call k x` is `k x` applied to the
metadata of `g` (its strides and dilations `windowed`) and the channel count, after checking the
spatial rank, the kernel and stride, each array against the `UInt32` ABI and the output size. -/
private def poolCall {s : Shape} (opName : String) (out : Shape) (g : PoolGeometry) :
    Result ((Buffer → PoolCall Buffer) → Buffer → Buffer) := do
  let lead := s.rank - g.kernel.length
  checkSpatial opName g.kernel.length g.kernel g.stride
  let some inC32 := Bytes.toUInt32? (s.take lead).prod | throw SomeBuffer.tooLarge
  let (stride, dilation) := windowed (s.drop lead) g.kernel g.stride g.padLow g.padHigh g.dilation
  let (inSpatial, kernelArr, strideArr, paddingArr) ←
    spatialArrays opName (s.drop lead) g.kernel stride g.padLow
  let highArr := g.padHigh.toArray
  let dilationArr := dilation.toArray
  Tape.validateU32Dimensions opName highArr
  Tape.validateU32Dimensions opName dilationArr
  checkOutput lead out
  pure fun k x => k x inSpatial kernelArr strideArr paddingArr highArr dilationArr g.mode inC32

/-- A pooling node from its forward and backward kernels on the native metadata. -/
@[inline] private def poolNode {s : Shape} (out : Shape) (opName : String) (g : PoolGeometry)
    (forward : Buffer → PoolCall Buffer)
    (backward : Buffer → Buffer → PoolCall Buffer)
    (t : Tape SomeBuffer) (name : String) (xId : Nat) : Result (Node SomeBuffer) := do
  let call ← poolCall (s := s) opName out g
  let xBuf ← Tape.requireValue t xId s
  let output ← SomeBuffer.validate { shape := out, buffer := call forward xBuf }
  pure <| Tape.node t name output #[xId] fun g _ =>
    let dx := call (fun x => backward x g) xBuf
    pure #[(0, { shape := s, buffer := dx })]

/-- Max pooling with any window, ceil mode or not, that skips padded cells and keeps each window's
first maximum in row-major order, ordering `0` above `-0` as `Tensor.pool .max` does, or its last
NaN if it has one. -/
private def maxPool {s : Shape} (window : Shape.Window s.rank) (ceilMode : Bool) :
    OpKernel [.value s] [.value (s.pool window ceilMode)] :=
  ofResult (primitiveContract "max_pool" (forwardOnly "TorchLeanTest.CUDA.Graph")
      "LibTorch CUDA `max_pool` follows the channel-first runtime contract."
      "LibTorch CUDA `max_pool` VJP calls the native backward primitive."
      .backend .implementationDefined) fun t name (x, ()) =>
    poolNode (s := s) (s.pool window ceilMode) "max_pool" (poolGeometry window ceilMode)
      Buffer.maxPool Buffer.maxPoolBackward t name x

/-- Average pooling with any window, ceil mode or not, dividing each window sum by its cells in the
padded input when `countIncludePad` (PyTorch's `count_include_pad`), by its input cells
otherwise. -/
private def avgPool {s : Shape} (window : Shape.Window s.rank) (ceilMode countIncludePad : Bool) :
    OpKernel [.value s] [.value (s.pool window ceilMode)] :=
  ofResult (primitiveContract "avg_pool" (forwardOnly "TorchLeanTest.CUDA.Graph")
      "Average-pooling follows the channel-first window contract."
      "Average-pooling VJP calls the native backward primitive."
      .backend .implementationDefined) fun t name (x, ()) =>
    poolNode (s := s) (s.pool window ceilMode) "avg_pool"
      (poolGeometry window ceilMode countIncludePad) Buffer.avgPool
      (fun _x dLdy => Buffer.avgPoolBackward dLdy) t name x

/-- Smooth max pooling with any window. `beta` must be finite and nonzero in the input dtype, where
conversion can underflow a nonzero value to zero or overflow a finite value to infinity. -/
private def smoothMaxPool {s : Shape} (window : Shape.Window s.rank) (ceilMode : Bool) :
    OpKernel [.value s, .frozen []] [.value (s.pool window ceilMode)] :=
  ofResult (primitiveContract "smooth_max_pool" empty
      ("Smooth max pooling uses finite nonzero beta and max/min shifts " ++
        "(0 in the forward if infinite).")
      "The native backward rule uses the shifted window weights."
      .backend .implementationDefined) fun t name (xId, beta, ()) => do
    let beta := beta.item
    let out := s.pool window ceilMode
    let call ← poolCall (s := s) "smooth_max_pool" out (poolGeometry window ceilMode)
    let xBuf ← Tape.requireValue t xId s
    let effectiveBeta := (Buffer.dtype xBuf).round beta
    if !effectiveBeta.isFinite || effectiveBeta == 0 then
      throw "autograd: cuda: smooth_max_pool: beta must be finite and nonzero"
    let output ← SomeBuffer.validate
      { shape := out, buffer := call (fun x => Buffer.smoothMaxPool x beta) xBuf }
    pure <| Tape.node t name output #[xId] fun g _ =>
      let dx := call (fun x => Buffer.smoothMaxPoolBackward x g beta) xBuf
      pure #[(0, { shape := s, buffer := dx })]

/-- Whether a convolution's layout is that of the native grouped convolution: PyTorch's
channel-first layout, the input `(N, C, spatial...)` and the packed kernel
`(O, C / groups, window...)`, with one to three spatial axes. The geometry is valid by `Op.conv`'s
type (`Shape.ConvDims.Valid`). -/
def isConvSupported {s k : Shape} {r : Nat} (dims : Shape.ConvDims s k r) : Bool :=
  1 ≤ r && r ≤ 3 && s.rank == r + 2 && k.rank == r + 2 &&
    (List.finRange (r + 2)).all fun i => (dims.input i).val == i.val &&
      (dims.kernel i).val == i.val

/-- Whether transposed-convolution attributes are the native ones: PyTorch's channel-first layout
with the kernel `(inC, outC / groups, window...)` whose `inC` is the input's channel count, and
positive `groups`. Every padding before and after, output padding and dilation is native. -/
private def supportsConvTranspose {s k : Shape} {r : Nat} (dims : Shape.ConvDims s k r)
    (groups : Nat) : Bool :=
  let kernelAxis := fun i : Fin (r + 2) => if i.val = 0 then 1 else if i.val = 1 then 0 else i.val
  s.rank == r + 2 && k.rank == r + 2 && groups != 0 && k.headD 0 == s.getD 1 0 &&
    (List.finRange (r + 2)).all fun i => (dims.input i).val == i.val &&
      (dims.kernel i).val == kernelAxis i

/-- A transposed-convolution node over the batch `s = N :: inC :: spatial` with the kernel
`k = inC :: outC / groups :: window`: one native call over the whole batch, forward
(`Buffer.convTranspose`) and backward (`Buffer.convTransposeBackward`, which sums the kernel and
bias gradients over the samples; `+0` without samples), with `groups` feature groups, padding
before and after, output padding and dilation along each spatial axis, the strides and dilations
`transposedWindowed`. -/
@[inline] private def convTransposeNode {s k : Shape} (out : Shape) (opName : String)
    (groups : Nat) (kernelId biasId inputId : Nat)
    (stride padLow padHigh outputPadding dilation : List Nat)
    (t : Tape SomeBuffer) (name : String) : Result (Node SomeBuffer) := do
  let window := k.drop 2
  let inC := k.headD 0
  let outC := groups * k.getD 1 0
  checkSpatial opName window.length window stride
  if dilation.any (· == 0) then
    throw s!"autograd: cuda: {opName}: dilation must be > 0"
  let some inC32 := Bytes.toUInt32? inC | throw SomeBuffer.tooLarge
  let some outC32 := Bytes.toUInt32? outC | throw SomeBuffer.tooLarge
  let some groups32 := Bytes.toUInt32? groups | throw SomeBuffer.tooLarge
  let some samples32 := Bytes.toUInt32? (s.headD 0) | throw SomeBuffer.tooLarge
  let (stride, dilation) := transposedWindowed (s.drop 2) window stride outputPadding dilation
  let (inSpatial, kernelArr, strideArr, lowArr) ←
    spatialArrays opName (s.drop 2) window stride padLow
  let (highArr, extraArr, dilationArr) := (padHigh.toArray, outputPadding.toArray, dilation.toArray)
  Tape.validateU32Dimensions opName highArr
  Tape.validateU32Dimensions opName extraArr
  Tape.validateU32Dimensions opName dilationArr
  checkOutput 1 out
  let kernelBuf ← Tape.requireValue t kernelId k
  let biasBuf ← Tape.requireValue t biasId (.dim outC .scalar)
  let inputBuf ← Tape.requireValue t inputId s
  let output ← SomeBuffer.validate
    { shape := out
      buffer := Buffer.convTranspose inputBuf kernelBuf biasBuf inSpatial kernelArr strideArr lowArr
        highArr extraArr dilationArr samples32 inC32 outC32 groups32 }
  pure <| Tape.node t name output #[kernelId, biasId, inputId] fun g flags =>
    -- One native backward computes the gradients `flags` asks for (`Tape.mask`).
    let (dKernel, dBias, dInput) := Buffer.convTransposeBackward inputBuf kernelBuf g inSpatial
      kernelArr strideArr lowArr highArr extraArr dilationArr samples32 inC32 outC32 groups32
      (Tape.mask flags)
    pure <| Tape.keep flags #[(0, k, dKernel), (1, .dim outC .scalar, dBias), (2, s, dInput)]

/-- The convolution of the batch `s = N :: C :: spatial` with the packed kernel
`k = O :: C / groups :: window` (`Buffer.conv`), with `groups` feature groups, dilation and padding
before and after each spatial axis, the strides and dilations `windowed`. The pullback
(`Buffer.convBackward`) returns the kernel, bias and input gradients. A native failure of the
forward call is the entry's error.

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
    let (strideList, dilationList) := windowed (s.drop 2) (k.drop 2) (List.ofFn stride)
      (List.ofFn padLow) (List.ofFn padHigh) (List.ofFn dilation)
    let strides := strideList.toArray
    let before := (List.ofFn padLow).toArray
    let after := (List.ofFn padHigh).toArray
    let dilations := dilationList.toArray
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
        -- The value, the workspace the pullback reads and the pullback, which computes the
        -- kernel, bias and input gradients that the flags ask for.
        let (y, kept, pullback) ← (do
          if byWindows then
            let windows ← Buffer.convWindows inputBuf s.toArray k.toArray strides before after
              dilations groups32
            pure (layout.forward (layout.kernelProduct kernelBuf) windows biasBuf, #[windows],
              fun gradient flags => Tape.pick flags #[
                (0, k, fun _ => layout.kernelCotangent (layout.byFeature gradient) windows),
                (1, biasShape, fun _ => layout.biasCotangent gradient),
                (2, s, fun _ => layout.inputCotangent (layout.cotangentProduct kernelBuf) gradient
                  s.toArray k.toArray strides before after dilations groups32)])
          else
            pure (← Buffer.conv inputBuf kernelBuf biasBuf s.toArray k.toArray strides before after
                dilations groups32, #[],
              fun gradient flags =>
                let (dKernel, dBias, dInput) := Buffer.convBackward inputBuf kernelBuf gradient
                  s.toArray k.toArray strides before after dilations groups32 (Tape.mask flags)
                Tape.keep flags #[(0, k, dKernel), (1, biasShape, dBias), (2, s, dInput)]) :
          IO (Buffer × Array Buffer × (Buffer → Array Bool → Array (Nat × SomeBuffer))))
        pure <| match SomeBuffer.validate { shape := out, buffer := y } with
          | .error message => .error message
          | .ok output => .ok <| Tape.node t name output #[kernelId, biasId, inputId]
              (workspace := kept.map SomeBuffer.ofWorkspace) fun g flags => pure (pullback g flags)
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
        "infinite entry); a batch's kernel and bias gradients are summed by the native reduction" }

/-- Channel-first transposed convolution with the kernel in PyTorch's `(inC, outC / groups,
kernel...)` layout, with any groups, padding before and after, output padding and dilation, over
any batch in one native call (`convTransposeNode`). At an empty output the native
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
      groups kernelId biasId inputId (List.ofFn stride) (List.ofFn padLow) (List.ofFn padHigh)
      (List.ofFn outputPadding) (List.ofFn dilation) t name

/-! ## Attention -/

/-- The node of attention after its score product, with conservative range recovery on the device
in its pullback (`Buffer.attentionValuesBackward`): the softmax weights of the scores (hard-masked
when `mask` is given, by the mask read from the tape or uploaded through the device cache of
masks, `Tape.requireMask`), times the multiplier at the node `multiplierId?`, times the value. The
multiplier `none` is the multiplier one: no buffer of ones is made, read or multiplied, the node has
no third parent, and its pullback has the cotangents of a multiplier of ones
(`Buffer.attentionValuesBackward` with `none`). The saved probabilities are the node's only
workspace, and the input buffers stay borrowed tape parents. The scores are the value of the node
`scoresId`, or `scores?` when the entry that recorded that node kept its value off the tape
(`scoresNode`). -/
private def attentionNode {batch : Shape} {rows keys width : Nat} (reproducible : Bool)
    (t : Tape SomeBuffer) (name : String) (scoresId valueId : Nat) (multiplierId? : Option Nat)
    (mask : Option (Port.FrozenArg (fun _ => Nat) (Tensor Bool ·) [rows, keys]))
    (scores? : Option Buffer := none) :
    Result (Node SomeBuffer) := do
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
  let scores ← match scores? with
    | some scores => pure scores
    | none => Tape.requireValue t scoresId scoreShape
  let value ← Tape.requireValue t valueId valueShape
  let multiplier ← multiplierId?.mapM fun id => Tape.requireValue t id scoreShape
  unless scores.dtype == value.dtype && multiplier.all (·.dtype == scores.dtype) do
    throw "attention: inputs must have the same buffer dtype"
  -- The `[rows, keys]` mask, which every matrix of the batch reads in place (`Buffer.softmax`).
  let allowed ← match mask with
    | none => pure none
    | some mask => do
      let (mask, _) ← Tape.requireMask t mask scores.dtype
      pure (some mask)
  let probabilities := if scoreCount == 0 then Buffer.zeros scoreCount scores.dtype else
    Buffer.softmax scores rowCount k allowed
  let mixed := multiplier.elim probabilities (Buffer.mul probabilities)
  let output :=
    if outputCount == 0 then Buffer.zeros outputCount scores.dtype else
      Buffer.bmm reproducible mixed value b r k w
  pure <| Tape.node t name { shape := outputShape, buffer := output }
    (#[scoresId, valueId] ++ multiplierId?.toArray)
    (workspace := #[SomeBuffer.ofWorkspace probabilities]) fun g flags =>
      -- `attentionValuesBackward` computes the cotangents together, with its range recovery; a
      -- multiplier that needs no gradient, such as a constant, gets no cotangent computed, and
      -- the node keeps those of the flagged parents.
      let (ds, dv, dm) := Buffer.attentionValuesBackward reproducible probabilities value
        multiplier g b r k w (multiplierCotangent := flags[2]?.getD false)
      pure <| Tape.keep flags <| #[(0, scoreShape, ds), (1, valueShape, dv)] ++
        (if multiplier.isSome then #[(2, scoreShape, dm)] else #[])

/-- The contract of the `attentionFromScores` entry. -/
private def attentionContract : Backend.KernelContract :=
  primitiveContract "attention" empty
    "ATen executes row softmax, an optional multiplier and matrix multiplication."
    "TorchLean retains saved probabilities and original cotangents through the centered pullback."
    .torchLeanTape .implementationDefined

/-- Attention after its score product: `attentionNode` at the multiplier's node, or without a
multiplier (`.unweighted`), the multiplier one, with no buffer of ones. -/
private def attentionFromScores {batch : Shape} {rows keys width : Nat} (masking : Op.Masking) :
    (weighting : Op.Weighting) →
    OpKernel (.value (batch ++ [rows, keys]) :: .value (batch ++ [keys, width]) ::
      Op.weightPorts weighting (batch ++ [rows, keys]) (Op.maskPorts masking [rows, keys]))
      [.value (batch ++ [rows, width])]
  | .weighted => ofProducts attentionContract
      fun reproducible name (scoresId, valueId, multiplierId, mask) => Recording.append fun t =>
    attentionNode (batch := batch) (rows := rows) (keys := keys) (width := width) reproducible t
      name scoresId valueId (some multiplierId) (Op.maskArg? masking mask)
  | .unweighted => ofProducts attentionContract
      fun reproducible name (scoresId, valueId, mask) => Recording.append fun t =>
    attentionNode (batch := batch) (rows := rows) (keys := keys) (width := width) reproducible t
      name scoresId valueId none (Op.maskArg? masking mask)

/-- The node of the scaled scores `Q Kᵀ` of `batch ++ [rows, depth]` queries and
`batch ++ [keys, depth]` keys, and the scores, with the stored key read transposed (`transposeB`)
and the range recovery decided for each matrix on the device (`Buffer.scaledProductEach`). The node
keeps no copy of `Kᵀ`. Its pullbacks are `Buffer.scoresPullback`'s, which the fused attention node
takes too: the query cotangent is the seed times the key and the key cotangent the transposed seed
times the query, each read as stored, with no transposed copy, and both from one call when both are
needed. They read the query, the key and the seed, never the scores, so when `keep` is false the
node's value is an empty buffer of the scores' format on their device and the scores are only
returned: an entry that reads them itself and records no other reader of them lets them go once
it has. -/
private def scoresNode {batch : Shape} {rows keys depth : Nat} (reproducible : Bool)
    (t : Tape SomeBuffer) (name : String) (queryId keyId : Nat) (scale : Float) (keep : Bool) :
    Result (Node SomeBuffer × Buffer) := do
  let some b := Bytes.toUInt32? batch.size | throw SomeBuffer.tooLarge
  let some r := Bytes.toUInt32? rows | throw SomeBuffer.tooLarge
  let some k := Bytes.toUInt32? keys | throw SomeBuffer.tooLarge
  let some d := Bytes.toUInt32? depth | throw SomeBuffer.tooLarge
  let q ← Tape.requireValue t queryId (batch ++ [rows, depth])
  let key ← Tape.requireValue t keyId (batch ++ [keys, depth])
  unless Buffer.storedFormat q == Buffer.storedFormat key do
    throw "autograd: binary operands have different dtypes"
  let scores := Buffer.scaledProductEach reproducible q key b r d k scale (transposeB := true)
  let value := if keep then scores else Buffer.zerosLike scores 0
  pure (Tape.node t name { shape := batch ++ [rows, keys], buffer := value } #[queryId, keyId]
    fun seed flags =>
      let (dq, dk) := Buffer.scoresPullback reproducible q key seed b r k d scale
        (flags[0]?.getD false) (flags[1]?.getD false)
      pure (Tape.keep flags #[(0, batch ++ [rows, depth], dq), (1, batch ++ [keys, depth], dk)]),
    scores)

/-- Scaled dot-product attention in the two-pass schedule (`Op.scaledDotProductAttention`): the
scaled scores with the key read in place (`scoresNode`) and the attention node without a
multiplier (`attentionNode` at `none`, the multiplier one: no buffer of ones), recorded as two nodes
under `name`. The scores node does not keep the scores, which only the attention node's forward
reads, so a recording holds one `[rows, keys]` matrix per head, the attention node's
probabilities, where it held two. The output and the query, key and value cotangents are those of
the two kernels, as `Tensor.scaledDotProductAttentionBackward` composes them with the multiplier
one. When a step fails, such as the scaled scores rejecting a binary16 or bfloat16 query under the
reproducible product, the entry returns the tape it was given, without the nodes of the steps
before. -/
private def scaledDotProductAttention {batch : Shape} {rows keys depth width : Nat}
    (masking : Op.Masking) :
    OpKernel (.value (batch ++ [rows, depth]) :: .value (batch ++ [keys, depth]) ::
      .value (batch ++ [keys, width]) :: .frozen [] :: Op.maskPorts masking [rows, keys])
      [.value (batch ++ [rows, width])] :=
  ofProducts (primitiveContract "scaled_dot_product_attention"
      (full "TorchLeanTest.CUDA.Attention")
      "ATen executes the scaled scores, row softmax and the value product."
      "TorchLean composes the scaled-product and attention pullbacks on the tape."
      .torchLeanTape .implementationDefined)
    fun reproducible name (queryId, keyId, valueId, scale, mask) => do
      let scored ← (fun t => match scoresNode (batch := batch) (rows := rows) (keys := keys)
          (depth := depth) reproducible t s!"{name}.scores" queryId keyId scale.item
          (keep := false) with
        | .ok (node, scores) => let (t, id) := t.addNode node; .ok (id, scores) t
        | .error message => .error message t : Recording (Nat × Buffer))
      Recording.append fun t => attentionNode (batch := batch) (rows := rows) (keys := keys)
        (width := width) reproducible t name scored.1 valueId none (Op.maskArg? masking mask)
        (scores? := some scored.2)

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
without an autograd graph. A mask at a tape node is read there, a host mask is uploaded through the
device cache of masks (`Tape.requireMask`). -/
private def multiheadAttentionNode
  {n numHeads dModel headDim : Nat} (_hSeq : n ≠ 0)
  (batch : Nat) (_hBatch : batch ≠ 0) (inputShape : Shape)
  (t : Tape SomeBuffer) (name : String) (wqId wkId wvId woId xId : Nat)
  (mask : Option (Port.FrozenArg (fun _ => Nat) (Tensor Bool ·) [n, n])) :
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
  -- Optional mask: `mask[i,j]=true` means allowed. Every head reads the `[n, n]` mask in place.
  let maskB : Option Buffer ← match mask with
    | none => pure none
    | some m => do
        let (mF, _) ← ExceptT.mk (pure (Tape.requireMask t m (Buffer.dtype Qh)))
        pure (some mF)
  let result ← liftM <| IO.lazyPure fun _ =>
    Buffer.attention reproducible Qh Kh Vh maskB batchHeads32 n32 head32 scale
  let (outHeads, probabilities) ← match result with
    | .ok output => pure output
    | .error message =>
        for buffer in #[Qh, Kh, Vh] do
          discard <| liftM (Buffer.releaseIO buffer)
        throw message
  -- Combine heads and fold the leading axes back into `rows` for the output projection.
  let concat := Buffer.swapAdjacentAtDepth outHeads dimsHead depth1
  let y := Buffer.bmm reproducible concat wo one32 rows32 proj32 dModel32 (transposeB := 1)
  let projection : Shape := .dim projDim (.dim dModel .scalar)
  pure (Tape.node t name { shape := inputShape, buffer := y } #[wqId, wkId, wvId, woId, xId]
    (workspace := #[Qh, Kh, Vh, probabilities, concat].map SomeBuffer.ofWorkspace) fun g flags => do
      let wanted := fun k => flags[k]?.getD false
      -- The output projection `y = concat @ woᵀ` first, then the attention of the heads, which
      -- every other gradient reads, only when one of them is asked for.
      let dWo := fun _ =>
        Buffer.bmm reproducible g concat one32 dModel32 rows32 proj32 (transposeA := 1)
      if !(wanted 0 || wanted 1 || wanted 2 || wanted 4) then
        return Tape.pick flags #[(3, .dim dModel (.dim projDim .scalar), dWo)]
      let dConcat := Buffer.bmm reproducible g wo one32 rows32 dModel32 proj32
      let dOutHeads := Buffer.swapAdjacentAtDepth dConcat dimsView depth1
      let (dQh, dKh, dVh) ← Buffer.attentionBackward reproducible Qh Kh Vh probabilities
        dOutHeads batchHeads32 n32 head32 scale
      -- Undo the head permutation and view each projection gradient as `(rows, projDim)`.
      let dQ := Buffer.swapAdjacentAtDepth dQh dimsHead depth1
      let dK := Buffer.swapAdjacentAtDepth dKh dimsHead depth1
      let dV := Buffer.swapAdjacentAtDepth dVh dimsHead depth1
      -- The pullbacks of the projections `Q = x @ wqᵀ`, `K = x @ wkᵀ` and `V = x @ wvᵀ`, the
      -- input's first.
      pure <| Tape.pick flags #[
        (4, inputShape, fun _ =>
          let dxQ := Buffer.bmm reproducible dQ wq one32 rows32 proj32 dModel32
          let dxK := Buffer.bmm reproducible dK wk one32 rows32 proj32 dModel32
          let dxV := Buffer.bmm reproducible dV wv one32 rows32 proj32 dModel32
          Buffer.add (Buffer.add dxQ dxK) dxV),
        (0, projection, fun _ =>
          Buffer.bmm reproducible dQ x one32 proj32 rows32 dModel32 (transposeA := 1)),
        (1, projection, fun _ =>
          Buffer.bmm reproducible dK x one32 proj32 rows32 dModel32 (transposeA := 1)),
        (2, projection, fun _ =>
          Buffer.bmm reproducible dV x one32 proj32 rows32 dModel32 (transposeA := 1)),
        (3, .dim dModel (.dim projDim .scalar), dWo)]) : ExceptT String IO (Node SomeBuffer)).run

/-- Multi-head self-attention of the sequences along the leading axes `batch` as one node: one
native product per projection over all `batch.size * n` rows, then the attention of the
`batch.size * numHeads` heads. The value and the input's gradient of a sequence depend on that
sequence alone. Each projection gradient is one native product summed over all rows at once, with
no per-sequence partial sums. With no leading axes it is the node of one sequence. It emits the
input's gradient before the four projections', and a leading axis of extent zero is an error. -/
private def multiheadAttention {batch : Shape} {n numHeads dModel headDim : Nat} (h1 : n ≠ 0)
    (masking : Op.Masking) :
    OpKernel (.value [numHeads * headDim, dModel] :: .value [numHeads * headDim, dModel] ::
      .value [numHeads * headDim, dModel] :: .value [dModel, numHeads * headDim] ::
      .value (batch ++ [n, dModel]) :: Op.maskPorts masking [n, n])
      [.value (batch ++ [n, dModel])] where
  record t name _ := fun (wq, wk, wv, wo, x, mask) => do
    if hb : batch.size ≠ 0 then
      let result ← try
          multiheadAttentionNode (n := n) (numHeads := numHeads) (dModel := dModel)
            (headDim := headDim) h1 batch.size hb (batch ++ [n, dModel]) t name wq wk wv wo x
            (Op.maskArg? masking mask)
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

/-- The maximum (`largest`) or minimum over one axis, `Op.reduce .max` / `.min` in every order,
with the axis kept or not: `Buffer.extremumAxis` on the `(outer, extent, inner)` view of the
input, the IEEE 754-2019 `maximum` / `minimum` fold (associative and commutative, so every order
gives it). The pullback is `Buffer.extremumAxisBackward`, `Tensor.reduceBackward`: the cotangent
split evenly among the entries equal to the extremum. `Op.reduce`'s type makes the axis
nonempty. -/
private def extremumAxis {s : Shape} (axis : Fin s.rank) (keepdim largest : Bool) :
    OpKernel [.value s] [.value (s.reduce [axis] keepdim)] :=
  ofResult (reductionContract (if largest then "reduce_max" else "reduce_min") elementwise
      .backend) fun t name (x, ()) => do
    let some outer := Bytes.toUInt32? (s.take axis.val).prod | throw SomeBuffer.tooLarge
    let some extent := Bytes.toUInt32? (s.extent axis) | throw SomeBuffer.tooLarge
    let some inner := Bytes.toUInt32? (s.drop (axis.val + 1)).prod | throw SomeBuffer.tooLarge
    if extent == 0 then
      throw "autograd: cuda: reduce: a maximum or minimum needs a nonempty axis"
    Tape.unary t name x s (s.reduce [axis] keepdim)
      (fun x => Buffer.extremumAxis x outer extent inner largest)
      fun x dLdy => Buffer.extremumAxisBackward x dLdy outer extent inner largest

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
    let first (y : Buffer) : Buffer := Buffer.slice y nmLen32 0 nLen32
    let second (y : Buffer) : Buffer := Buffer.slice y nmLen32 nLen32 mLen32
    if dim.val = 0 then
      Tape.binary t name a b (s.set dim n) (s.set dim m) (s.set dim [n, m].sum) concat
        (fun _a _b dLdy => first dLdy) fun _a _b dLdy => second dLdy
    else
      if let some stored := t.getValue? a then
        if (Buffer.format? stored.buffer).isSome then
          throw "autograd: configured GPU arithmetic does not support `cat` along an axis other \
            than the first; use CPU"
      let transpose (x : Buffer) (r c : Nat) : Buffer := Buffer.swapAdjacentAtDepth x #[r, c] 0
      Tape.binaryWith t name a b (s.set dim n) (s.set dim m) (s.set dim [n, m].sum)
        (fun a b =>
          let aT := transpose a rows (n * inner)
          let bT := transpose b rows (m * inner)
          transpose (concat aT bT) ((n + m) * inner) rows)
        fun _a _b dLdy flags =>
          -- The transposed cotangent, made once for the blocks that read it.
          let moved := Thunk.mk fun _ => transpose dLdy rows ((n + m) * inner)
          Tape.pick flags #[
            (0, s.set dim n, fun _ => transpose (first moved.get) (n * inner) rows),
            (1, s.set dim m, fun _ => transpose (second moved.get) (m * inner) rows)]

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

The positions a gather reads and a scatter writes are an outer sum
(`Shape.GatherValid.linearize_source_outer`): output entry `k` of `t ++ r` reads the operand at
`gatherBases[k / size r] + gatherRests[k % size r]`. The gather and scatter entries compute the
`size t` numbers of the index entries and the `size r` numbers of the remaining axes on the host and
the device forms the positions (`Buffer.gatherOuter`, `Buffer.scatterAddOuter`), so no position per
output entry is computed or uploaded. The native side uploads the two vectors as staged host
arrays and reads no index on the host, so a replay region records these calls and re-stages the
vectors of every call (`LibTorch.Replay`). The entry of `indexAt` moves the axis to the front and
slices one row (`Buffer.slice`), the entry of `embedding` reads one table row per index as the outer
sum of the row starts and the columns, and the entry of `flip` reverses on the device
(`Buffer.flip`). -/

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

/-- Gather as one node: output entry `k` copies the entry of `x` at the position the rule reads,
`gatherBases[k / size r] + gatherRests[k % size r]` for the remaining axes `r`
(`Shape.GatherValid.linearize_source_outer`), formed on the device from the two vectors
(`Buffer.gatherOuter`). The pullback adds the cotangent into zeros at those positions with the
native scatter-add in output order. With deterministic reductions the native scatter-add is an
ordered fold (an assumption about the native implementation in `csrc/libtorch/torchlean.cpp` that
ATen does not guarantee), so on finite `Float32` values the pullback has the bits of the rule's.
Without deterministic reductions, repeated positions add in an implementation-defined order. -/
private def gather {s t : Shape} (dims : List (Fin s.rank))
    (batchDims : List (Fin s.rank × Fin t.rank)) (_h : Shape.GatherValid s t dims batchDims) :
    OpKernel [.value s, .index (dims.map s.extent) t]
      [.value (t ++ s.eraseAxes (dims ++ batchDims.map Prod.fst))] :=
  ofResult gatherContract fun tape name (x, indices, ()) => do
    let out := t ++ s.eraseAxes (dims ++ batchDims.map Prod.fst)
    let entries ← SomeBuffer.numelU32 s
    let _ ← SomeBuffer.numelU32 out
    let indices ← Tape.hostData name indices
    -- Derived once for index data that do not change (`Shape.Positions.memo`).
    let bases := Shape.Positions.memo indices s!"gather {dims} {batchDims} {s} {t}" fun _ =>
      Shape.gatherBases dims batchDims (Tensor.map (Port.IndexTuple.toAxisTuple _ dims) indices)
    let rests := Shape.gatherRests s dims batchDims
    Tape.unary tape name x s out (fun x => Buffer.gatherOuter x entries bases rests)
      fun _ gradient =>
        Buffer.scatterAddOuter (Buffer.zerosLike gradient entries) gradient entries bases rests

/-- Embedding as one node: the native gather copies the table row that each index names, in
row-major order of the indices, as the outer sum of the row starts `id * dim`, read from the index
tensor's storage, and the columns `0, ..., dim - 1` (`Buffer.gatherOuter`, whole rows). The
pullback adds each cotangent row into a zero table at its index's row with the native scatter-add,
in the same order. With deterministic reductions (the same assumption about the native
implementation as `gather`'s pullback) that is the ordered fold of `Tensor.embeddingBackward`, so on
finite `Float32` values the pullback has the bits of the rule's. Without deterministic reductions,
repeated indices add in an implementation-defined order. -/
private def embedding {num dim : Nat} {t : Shape} :
    OpKernel [.value [num, dim], .index [num] t] [.value (t ++ [dim])] :=
  ofResult gatherContract fun tape name (weight, indices, ()) => do
    let some _ := Bytes.toUInt32? num | throw SomeBuffer.tooLarge
    let some _ := Bytes.toUInt32? dim | throw SomeBuffer.tooLarge
    let entries ← SomeBuffer.numelU32 [num, dim]
    let _ ← SomeBuffer.numelU32 t
    let _ ← SomeBuffer.numelU32 (t ++ [dim])
    let indices ← Tape.hostData name indices
    -- Row `id` of the row-major `[num, dim]` table holds the entries `id * dim + j`, `j < dim`;
    -- derived once for index data that do not change (`Shape.Positions.memo`).
    let starts : Array Nat := Shape.Positions.memo indices s!"embedding {num} {dim} {t}" fun _ =>
      Array.ofFn fun i : Fin (Shape.size t) => (indices.getFlat i : Fin num).val * dim
    let columns := Array.range dim
    Tape.unary tape name weight [num, dim] (t ++ [dim])
      (fun weight => Buffer.gatherOuter weight entries starts columns)
      fun _ gradient =>
        Buffer.scatterAddOuter (Buffer.zerosLike gradient entries) gradient entries starts columns

/-- Reversal along `dims` as one node: the native reversal (`Buffer.flip`, ATen's `flip`) along
each listed axis, once however often it is listed, which reads at each output coordinate the
coordinate of `Tensor.flip_apply`. The read coordinate is an involution (`Tensor.flipSource`), so
the pullback, the cotangent flipped along the same axes, is the same reversal of the cotangent.
Both are copies, so values and gradients have the bits of the rule's. -/
private def flip {s : Shape} (dims : List (Fin s.rank)) : OpKernel [.value s] [.value s] :=
  ofResult (viewContract "flip" (full "TorchLeanTest.CUDA.Indexing") .torchLeanTape)
      fun tape name (x, ()) => do
    let _ ← SomeBuffer.numelU32 s
    let shape := s.toArray
    let axes := ((List.finRange s.rank).filter (· ∈ dims)).toArray.map (·.val)
    Tape.unary tape name x s s (fun x => Buffer.flip x shape axes)
      fun _ gradient => Buffer.flip gradient shape axes

/-- One index along `dim`, the axis removed, as one node: adjacent swaps move the axis to the front
and the native slice reads the row `index`, a run of the moved layout (`Buffer.slice`). The
pullback places the cotangent between blocks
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
    let entries ← SomeBuffer.numelU32 s
    let some before32 := Bytes.toUInt32? (index.val * cols32.toNat) | throw SomeBuffer.tooLarge
    let some through32 := Bytes.toUInt32? ((index.val + 1) * cols32.toNat)
      | throw SomeBuffer.tooLarge
    let some after32 := Bytes.toUInt32? ((rows32.toNat - index.val - 1) * cols32.toNat)
      | throw SomeBuffer.tooLarge
    let steps ← Buffer.checkedSwapSteps s.rank (Buffer.moveAxisToFrontDepths axis)
    let reverseSteps := steps.reverse
    -- Row `index` of the moved `[extent, cols]` layout is the run of `cols` entries from
    -- `index * cols`, a slice: no position is computed or uploaded.
    let y := Buffer.slice (Buffer.applySwaps x s steps) entries before32 cols32
    pure <| Tape.node t name { shape := outShape, buffer := y } #[xId] fun g _ =>
      let before := Buffer.zerosLike g before32
      let after := Buffer.zerosLike g after32
      let leftPadded := Buffer.concat before g before32 cols32
      let frontDx := Buffer.concat leftPadded after through32 after32
      let dx := Buffer.applySwaps frontDx (.dim (s.extent dim) outShape) reverseSteps
      pure #[(0, { shape := s, buffer := dx })]

/-- The sum scatter as one node: each update entry is added to the entry of `base` it lands on, the
position the gather with no batch pairs reads (`Shape.GatherValid.linearize_source_outer` for the
gather of the rule's update pullback `Tensor.scatterBackwardUpdates`), formed on the device from
the outer-sum vectors, the bases read from the index storage (`Shape.scatterBases`, which is
`Shape.gatherBases` by `Shape.scatterBases_eq`), by the native scatter-add in update order
(`Buffer.scatterAddOuter`). With
deterministic reductions that is an ordered fold from the entry of `base` (the same assumption about
the native implementation as `gather`'s pullback), so on finite `Float32` values the result has the
bits of the rule's. Without deterministic reductions, repeated positions add in an
implementation-defined order. The pullback copies the cotangent to `base` and reads it at the
landing positions for the updates. -/
private def scatterSum {s t : Shape} (dims : List (Fin s.rank)) (_h : dims.Nodup) :
    OpKernel [.value s, .index (dims.map s.extent) t, .value (t ++ s.eraseAxes dims)] [.value s] :=
  ofResult (primitiveContract "scatter_add" (full "TorchLeanTest.CUDA.Indexing")
      "Indexed source values accumulate into the base tensor, including repeated indices."
      "The VJP gathers output gradients at the source indices and preserves the base gradient."
      .torchLeanTape .implementationDefined) fun tape name (base, indices, updates, ()) => do
    let updateShape := t ++ s.eraseAxes dims
    let entries ← SomeBuffer.numelU32 s
    let _ ← SomeBuffer.numelU32 updateShape
    let indices ← Tape.hostData name indices
    -- Derived once for index data that do not change (`Shape.Positions.memo`).
    let bases := Shape.Positions.memo indices s!"scatter {dims} {s} {t}" fun _ =>
      Shape.scatterBases dims indices
    let rests := Shape.gatherRests s dims ([] : List (Fin s.rank × Fin t.rank))
    Tape.binary tape name base updates s updateShape s
      (fun base updates => Buffer.scatterAddOuter base updates entries bases rests)
      (fun _ _ gradient => Buffer.copy gradient)
      fun _ _ gradient => Buffer.gatherOuter gradient entries bases rests

/-- The maximum or minimum scatter that includes the base as one node: each update entry is folded
into the entry of `base` it lands on (the positions of `scatterSum`, formed on the device from the
outer-sum vectors) by IEEE 754-2019's maximum (`maximum` true) or minimum, `Context.maximum` and
`Context.minimum` of the entry and the update (`Buffer.scatterExtremumOuter`). With deterministic
reductions each entry folds its updates in update order from its base entry, the rule's order, so
the result has the bits of the rule's; without them the device folds the updates in an
implementation-defined order, which changes only the payload of a NaN result. The pullback is the
rule's even split (`Tensor.scatterExtremumBackward` with the base included): the base entry and the
updates that tie the output entry share its cotangent, divided once by their count, on the device
(`Buffer.scatterExtremumOuterBackward`). -/
private def scatterExtremum {s t : Shape} (maximum : Bool) (dims : List (Fin s.rank))
    (_h : dims.Nodup) :
    OpKernel [.value s, .index (dims.map s.extent) t, .value (t ++ s.eraseAxes dims)] [.value s] :=
  ofResult (primitiveContract (if maximum then "scatter_amax" else "scatter_amin")
      (full "TorchLeanTest.CUDA.Indexing")
      "Indexed source values fold into the base tensor by the IEEE maximum or minimum."
      ("The VJP splits each output gradient evenly among the base entry and the updates that " ++
        "tie the output, as Tensor.scatterExtremumBackward.")
      .torchLeanTape .implementationDefined) fun tape name (baseId, indices, updatesId, ()) => do
    let updateShape := t ++ s.eraseAxes dims
    let entries ← SomeBuffer.numelU32 s
    let _ ← SomeBuffer.numelU32 updateShape
    let indices ← Tape.hostData name indices
    -- Derived once for index data that do not change (`Shape.Positions.memo`).
    let bases := Shape.Positions.memo indices s!"scatter {dims} {s} {t}" fun _ =>
      Shape.scatterBases dims indices
    let rests := Shape.gatherRests s dims ([] : List (Fin s.rank × Fin t.rank))
    let base ← Tape.requireValue (t := tape) baseId s
    let updates ← Tape.requireValue (t := tape) updatesId updateShape
    unless Buffer.storedFormat base == Buffer.storedFormat updates do
      throw "autograd: binary operands have different dtypes"
    let y := Buffer.scatterExtremumOuter base updates entries bases rests maximum
    -- One native pullback computes both cotangents; the node keeps those of the flagged parents.
    pure <| Tape.node tape name { shape := s, buffer := y } #[baseId, updatesId] fun g flags =>
      let (dBase, dUpdates) :=
        Buffer.scatterExtremumOuterBackward base updates y g entries bases rests
      pure <| Tape.keep flags #[(0, s, dBase), (1, updateShape, dUpdates)]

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
    return Tape.node t name { shape := s, buffer := output } #[aId, bId, xId, initialId]
      fun g flags =>
        let (da, db, dx, dInitial) := Buffer.selectiveScanBackward a b x initial output g time32
          state32 layoutA layoutB (Tape.mask flags)
        pure <| Tape.keep flags
          #[(0, shapeA, da), (1, shapeB, db), (2, s, dx), (3, s.eraseIdx dim, dInitial)]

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
    pure <| Tape.node t name { shape := Shape.scalar, buffer := loss } #[studentId, teacherId]
      (detached := [1]) fun g _ =>
        let dx := Buffer.distillBackward student teacher g s.toArray axis32 mean
        pure #[(0, { shape := s, buffer := dx })]

/-- `Tensor.detach`: the parent's buffer as a borrowed value that receives no gradient. The node
owns no storage, and its parent receives no contribution. -/
private def detach {s : Shape} : OpKernel [.detached s] [.value s] :=
  ofResult none (configuredFormats := true) fun t name (xId, ()) => do
    let x ← Tape.requireValue t xId s
    pure <| Tape.node t name { shape := s, buffer := x } #[xId] (detached := [0])
      (ownsValue := false) fun _ _ => pure #[]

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
    pure <| Tape.node t name { shape := s, buffer := selected } #[encodedId, selectedId]
      (detached := [1]) (ownsValue := false) fun g _ =>
        pure #[(0, { shape := s, buffer := Buffer.copy g })]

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
    pure <| Tape.node t name { shape := s, buffer := mask } #[xId] (detached := [0])
      fun _ _ => pure #[]

/-- A random node without parents or gradient: `draw` allocates its buffer in the session's native
dtype from the checked element count, and a failed dtype read or draw returns the tape with its
error. The native allocators have no configured format, so the entry does not run in one
(`configuredFormats` is `false`): the resident runner rejects it in a configured format before any
node runs, and a session rejects it once its tape holds configured buffers. -/
@[inline] private def randomNode {ins : List Port} {s : Shape}
    (contract : Backend.KernelContract)
    (draw : UInt32 → LibTorch.DType → Parents ins → IO Buffer) :
    OpKernel ins [.value s] where
  record := onHost fun t name dtype args => do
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
    pure <| Tape.node t name { shape := s, buffer := Buffer.dropout x sample p.item }
      #[xId, sampleId] (detached := [1]) fun g _ =>
        pure #[(0, { shape := s, buffer := Buffer.dropout g sample p.item })]

end OpKernel

/-- The entries of the table by operator, `none` for an operator without one. -/
private def OpKernel.table? {ins outs : List Port} (op : Op ins outs) :
    Option (OpKernel ins outs) :=
  match op with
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
  | .eq .scalar => some (OpKernel.compare "eq" Buffer.eq)
  | .ne .scalar => some (OpKernel.compare "ne" Buffer.ne)
  | .lt .scalar => some (OpKernel.compare "lt" Buffer.lt)
  | .le .scalar => some (OpKernel.compare "le" Buffer.le)
  | .gt .scalar => some (OpKernel.compare "gt" Buffer.gt)
  | .ge .scalar => some (OpKernel.compare "ge" Buffer.ge)
  | .isNaN => some (OpKernel.classify "isnan" Buffer.isNaN)
  | .isInf => some (OpKernel.classify "isinf" Buffer.isInf)
  | .isFinite => some (OpKernel.classify "isfinite" Buffer.isFinite)
  | .logicalNot => some OpKernel.logicalNot
  | .logicalAnd => some (OpKernel.logical "logical_and" Buffer.mul)
  | .logicalOr => some (OpKernel.logical "logical_or" Buffer.maximum)
  | .logicalXor => some (OpKernel.logical "logical_xor" Buffer.ne)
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
  | .gelu approximate => some (OpKernel.gelu approximate)
  | .erf => some OpKernel.erf
  | .pow .scalar .frozen => some OpKernel.powFrozen
  | .pow .scalar .live => some OpKernel.powLive
  | .cast (.index b) => some (OpKernel.castHost (.index b) (Tape.hostData "cast"))
  | .cast (.integer signed width) =>
      some (OpKernel.castHost (.integer signed width) (Tape.hostData "cast"))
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
  | .attentionFromScores masking weighting =>
    some (OpKernel.attentionFromScores masking weighting)
  | .scaledDotProductAttention masking .twoPass => some (OpKernel.scaledDotProductAttention masking)
  | .multiheadAttention h1 masking => some (OpKernel.multiheadAttention h1 masking)
  | .reshape _ => some OpKernel.reshape
  | .detach => some OpKernel.detach
  | .straightThrough => some OpKernel.straightThrough
  | .gather dims batchDims h => some (OpKernel.gather dims batchDims h)
  | .indexAt dim index => some (OpKernel.indexAt dim index)
  | .flip dims => some (OpKernel.flip dims)
  | .embedding => some OpKernel.embedding
  | .scatter .replace dims h => some (OpKernel.scatterReplace dims h)
  | .scatter (.reduce .sum true) dims h => some (OpKernel.scatterSum dims h)
  | .scatter (.reduce .max true) dims h => some (OpKernel.scatterExtremum true dims h)
  | .scatter (.reduce .min true) dims h => some (OpKernel.scatterExtremum false dims h)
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
  | .reduce .max [axis] keepdim _ _ => some (OpKernel.extremumAxis axis keepdim true)
  | .reduce .min [axis] keepdim _ _ => some (OpKernel.extremumAxis axis keepdim false)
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
  | .cumsum dim .leftFold => some (OpKernel.cumsum dim)
  | .cat dim [n, m] => some (OpKernel.cat dim n m)
  | .cat dim sizes => some (OpKernel.concat dim sizes)
  | .slice [d] [start] [stop] [1] _ => some (OpKernel.slice d start stop)
  | .slice dims starts stops steps _ => some (OpKernel.strided dims starts stops steps)
  | .pad low high interior => some (OpKernel.pad low high interior)
  | .contract dims batchDims _ _ => some (OpKernel.contraction dims batchDims)
  | .permute perm out _ => some (OpKernel.permute perm out)
  | .broadcast dims _ .scalar => some (OpKernel.broadcast dims)
  | .matmul lv rv _ _ broadcastA broadcastB => some (OpKernel.matmul lv rv broadcastA broadcastB)
  | .scaledMatmul lv rv _ _ broadcastA broadcastB =>
      some (OpKernel.scaledMatmul lv rv broadcastA broadcastB)
  | .pool .max window ceilMode _ => some (OpKernel.maxPool window ceilMode)
  | .pool (.avg countIncludePad) window ceilMode =>
      some (OpKernel.avgPool window ceilMode countIncludePad)
  | .smoothMaxPool window ceilMode => some (OpKernel.smoothMaxPool window ceilMode)
  | @Op.conv _ _ _ dims stride padLow padHigh dilation groups _ x y _ _ _ _ =>
      if OpKernel.isConvSupported dims then
        some (OpKernel.convLeading dims stride padLow padHigh dilation groups x y)
      else none
  | .convTranspose dims stride padLow padHigh outputPadding dilation groups =>
      if OpKernel.supportsConvTranspose dims groups then
        some (OpKernel.convTranspose dims stride padLow padHigh outputPadding dilation groups)
      else none
  | _ => none

/-- The entry at Boolean elements of the operator whose scalar form is `f`: the table's entry of
the scalar form run on Boolean nodes (`OpKernel.onBool`), if it has one. -/
private def OpKernel.ofScalarForm {ins outs : List Port} (f : Op.ScalarForm ins outs) :
    Option (OpKernel ins outs) := by
  obtain ⟨ins', outs', op', rfl, rfl⟩ := f
  exact (OpKernel.table? op').map OpKernel.onBool

/-- The CUDA implementation of `op`, or `none` where LibTorch has none: the table's entry
(`OpKernel.table?`); for a data movement at Boolean elements, the entry of its scalar form run on
Boolean nodes (`Op.scalarForm?`, `OpKernel.onBool`), so the mask stays on the device; and for an
operator with only data ports and no entry of its own, `OpKernel.dataOnly?`. The comparisons,
predicates and Boolean operators at the scalar element run on the device and keep their output on
the tape (`OpKernel.booleanEntry`). Every entry lists the nodes it reads at frozen, index, Boolean
and integer ports among the parents of its outputs (`OpKernel.withReads`) and records with the
device of its first parent with a value selected. -/
def OpKernel.ofOp {ins outs : List Port} (op : Op ins outs) : Option (OpKernel ins outs) :=
  Option.map (fun k => k.withReads.onParentDevice) <|
    (OpKernel.table? op).orElse fun _ =>
      ((Op.scalarForm? op).bind OpKernel.ofScalarForm).orElse fun _ => OpKernel.dataOnly? op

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
    (args : Tape.Args (Tensor Float ·) ins) (dtype : IO LibTorch.DType) :
    IO (Tape SomeBuffer × Result (Tape.Outs outs)) :=
  match OpKernel.ofOp op with
  | some k =>
      if !k.configuredFormats && (Tape.Args.nodes ins args).any fun id =>
          (t.getValue? id).any fun value => (Buffer.format? value.buffer).isSome then
        pure (t, .error s!"autograd: configured GPU arithmetic does not support `{name}`; use CPU")
      else k.record t name dtype args
  | none => pure (t, .error s!"torch: cuda: `{name}` is unsupported by LibTorch")

end Tape

end LibTorch
end TorchLean
