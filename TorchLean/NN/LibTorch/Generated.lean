/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.Kernel
public import TorchLean.CUDA.Kernel.Launch
public import TorchLean.CUDA.Kernel.Elab

/-!
# Generated CUDA entries of pointwise operators

`LibTorch.OpKernel.generated op` is a CUDA entry of the registered pointwise operator `op` whose
kernels `Kernel.Program.of` builds from the scalar functions of the operator's rule in `Op.rule?`,
at binary32 and binary64, and the kernel emitter turns into CUDA or HIP source when the entry first
runs. Each kernel's expression evaluates to the function it was built from
(`Kernel.Program.evalAt_eq_reference`), and the emitted statements keep its operation order
(`Kernel.Program.eval_emitLower_eq_reference`). The `_reference` theorems below state the functions
of some kernels as the rules' scalar functions of the kernels' inputs. The `_eq_select` theorems
state a rule's scalar function as the selection its kernel writes, with the value the kernel reads
from another input named, such as the `log1p (exp (-|x * beta|))` that `softplusSelect` reads as
input `1`; they do not mention the kernel. The kernels compile with floating-point contraction off
and correctly rounded division, so that a device whose arithmetic follows IEEE 754 rounds each of a
kernel's operations as the CPU tape does. The device's arithmetic, its runtime compiler, and the
inputs each entry passes its kernels (which buffer holds such a value) are not proved:
`TorchLeanTest.CUDA.Generated` compares every entry with the CPU tape on the device it runs on.
ELU's exponentials come from the vendor math library, and so do the `log1p (exp (-|u|))` and the
sigmoid of the scaled input `u` of softplus at its linear tail (`Buffer.log1p`, `Buffer.exp` and
`Buffer.sigmoid`, as in LibTorch's entry of the smooth tail), and `addcdiv`'s pullbacks, `lerp`'s
magnitude of the weight and the values of clamp from the LibTorch bridge's buffer operations
(`Buffer.mulDiv`, `Buffer.mulDivSquare`, `Buffer.abs`, `Buffer.clamp`, `Buffer.maximum` and
`Buffer.minimum`, as in LibTorch's entries); their contracts say so. The cast of a Boolean uploads
its `1` and `0`.

`generatedImplementation` offers these entries' capsules on CUDA after LibTorch's
(`Backend.Registry.maintained`), so an operator runs on its generated entry where LibTorch has none
or where the backend's admission record rejects LibTorch's (`Backend.Admission`). An operator whose
rule calls a function the kernel language does not express, such as a transcendental function, a
square root, a rounding to an integer, a NaN test or ReLU's NaN-propagating maximum, has no
generated entry. A kernel's function is the rule's written out, with a selection times the seed
written as a selection of products (`ite_mul_seed`), so the theorems below are equalities of the
same operations.
-/

public section

open TorchLean.Shape (size)
open FloatLib.Numerics (MathFunctions)

namespace TorchLean
namespace LibTorch

open Kernel (Program Reader)
open scoped Kernel
open TorchLean.Tape (Node)

/-- One generated kernel at the two native formats of the CUDA tape. -/
structure Generated.Kernels where
  /-- The kernel on binary32 buffers. -/
  float32 : Program Float32
  /-- The kernel on binary64 buffers. -/
  float64 : Program Float

namespace Generated

/-- The suite comparing the generated entries with the CPU tape. -/
def suite : String := "TorchLeanTest.CUDA.Generated"

/-- The output of `program` on `inputs` at `count` indices, in its scalar's format. -/
private def runProgram {α : Type} (label : String) (program : Program α) (inputs : Array Buffer)
    (count : UInt64) : Result Buffer :=
  match Kernel.Launch.ofScalar program.scalar inputs.size program.expression >>=
      (·.runBuffers inputs count) with
  | .ok output => pure output
  | .error message => throw s!"autograd: cuda: generated.{label}: {message}"

/-- The kernel's output on `inputs` at the element count of `s`. The inputs all have the dtype of
the first, binary32 or binary64, no configured format, and the element count of `s`, which is then
below `2 ^ 32` (`Buffer.size`), so that it is the launch's count. -/
def Kernels.run (s : Shape) (label : String) (k : Kernels) (inputs : Array Buffer) :
    Result Buffer := do
  let some first := inputs[0]? | throw s!"autograd: cuda: generated.{label}: no input"
  unless inputs.all fun b => b.dtype == first.dtype && b.format? == none do
    throw s!"autograd: cuda: generated.{label}: the inputs differ in dtype or have a format"
  unless inputs.all fun b => (Buffer.size b).toNat == size s do
    throw s!"autograd: cuda: generated.{label}: an input's element count is not that of {s}"
  let count := (size s).toUInt64
  match first.dtype with
  | .float32 => runProgram label k.float32 inputs count
  | .float64 => runProgram label k.float64 inputs count
  | _ => throw s!"autograd: cuda: generated.{label}: generated kernels run on binary32 and \
      binary64 buffers"

/-- Input `k` of a node's inputs, its parents' values followed by its uploaded inputs. -/
private def input (label : String) (inputs : Array Buffer) (k : Nat) : Result Buffer :=
  match inputs[k]? with
  | some buffer => pure buffer
  | none => throw s!"autograd: cuda: generated.{label}: no input {k}"

/-- The pointwise node of shape `s` over the value parents `ids`, which may repeat, read from the
tape, which it does not extend: `forward` of their values followed by `extra`, the host inputs
uploaded for the node, and `backward` of the same inputs and the seed, one computation of a
gradient per parent, named by its position among the parents, which runs only where that parent
requires a gradient (`Tape.node`). The node keeps `extra` as its workspace. -/
private def node {s : Shape} (t : Tape SomeBuffer) (name : String) (ids : Array Nat)
    (extra : Array Buffer) (forward : Array Buffer → Result Buffer)
    (backward : Array Buffer → Buffer → Array (Unit → Result Buffer)) :
    Result (Node SomeBuffer) := do
  let values ← ids.mapM fun id => Tape.requireValue t id s
  let inputs := values ++ extra
  let y ← forward inputs
  pure <| Tape.node t name { shape := s, buffer := y } ids
    (workspace := extra.map SomeBuffer.ofWorkspace) fun g flags =>
      (backward inputs g).zipIdx.filterMapM fun (part, k) =>
        if flags[k]?.getD false then return some (k, { shape := s, buffer := ← part () })
        else return none

/-- The contract `generated.{label}`, whose value and VJP `suite` compares with the CPU tape.
`vendor` names the functions an entry takes from the vendor math library, and `native` the
TorchLean buffer operations of the LibTorch bridge it calls between its kernels. -/
def contract (label : String) (vendor : List String := []) (native : List String := [])
    (summary : String := s!"Kernels generated from the scalar rule of `{label}` by \
      `Kernel.Program.of`.") : Backend.KernelContract :=
  let vendorNote := if vendor.isEmpty then [] else
    [s!"{", ".intercalate vendor} from the vendor math library, not bit-exact to the Lean \
      reference, which stays the specification"]
  let nativeNote := if native.isEmpty then [] else
    [s!"{", ".intercalate native} from the LibTorch bridge's buffer operations"]
  let qualification := "; ".intercalate (vendorNote ++ nativeNote)
  { name := s!"generated.{label}"
    trustLevel := .checked
    vjpMode := .torchLeanTape
    layout := .libTorchCUDAView
    shapeNote :=
      { summary := "Every input has the output's element count, checked before the launch."
        evidence := .runtimeGuard "generated kernel launch element-count check" }
    layoutNote :=
      { summary := "CUDA buffers retain their dtype in contiguous row-major LibTorch tensors."
        evidence := .runtimeGuard
          "LibTorch bridge dtype, device, contiguity, and element-count checks" }
    valueNote :=
      { summary, evidence := .testSuite suite, qualification }
    vjpNote :=
      { summary := s!"The rule's local VJP, generated the same way."
        evidence := .testSuite suite, qualification }
    numericalPolicy := { reduction := .notApplicable } }

/-- An entry of `contract label vendor native` whose recording is pure and returns one value
node: `node` reads the node from the tape, and the entry appends it, so the append updates the node
array in place. A failed recording returns the tape it was given. -/
private def entry {ins : List Port} {s : Shape} (label : String) (vendor native : List String)
    (node : Tape SomeBuffer → String → Parents ins → Result (Node SomeBuffer)) :
    OpKernel ins [.value s] where
  record := OpKernel.onHost fun t name _ args => pure <| match node t name args with
    | .ok node => let (t, id) := t.addNode node; (t, .ok (id, ()))
    | .error message => (t, .error message)
  contract? := some (contract label vendor native)

/-- `stx` with each identifier `scalar` replaced by `type`, except the name of a named argument,
as the first `α` of `(α := α)`. -/
private meta partial def atScalar (scalar : Lean.Name) (type : Lean.Syntax) :
    Lean.Syntax → Lean.Syntax
  | stx@(.ident ..) => if stx.getId == scalar then type else stx
  | .node info kind args =>
    if kind == ``Lean.Parser.Term.namedArgument then
      .node info kind (args.modify 3 (atScalar scalar type))
    else .node info kind (args.map (atScalar scalar type))
  | stx => stx

/-- `Kernels.of [p, …] fun α => source` is `Program.of source` at binary32 and at binary64, with
the scalar type `α` replaced by `Float32` and by `Float` (`atScalar`), and the binary32 kernel
reading each captured `Float` parameter `p` rounded once to binary32 (`Float.toFloat32`), as the
rule at `Float32` reads it. `Program.of` reifies a function at one concrete scalar when it
elaborates, so the two kernels are two elaborations of one source. -/
local syntax "Kernels.of " ("[" ident,* "] ")? "fun " ident " => " term : term

macro_rules
  | `(Kernels.of $[[$ps,*]]? fun $scalar => $source) => do
    let atType (type : Lean.Name) : Lean.Term := ⟨atScalar scalar.getId (Lean.mkIdent type) source⟩
    let float32 ← ((ps.map (·.getElems)).getD #[]).foldrM (init := atType ``Float32)
      fun (p : Lean.Ident) body => `(let $p := Float.toFloat32 $p; $body)
    `(({ float32 := Program.of $float32, float64 := Program.of $(atType ``Float) } : Kernels))

/-! ## Kernels

Each pair of kernels is `Kernels.of` a rule's scalar function, with the rule's frozen scalars
captured. A gradient kernel that reads the operator's inputs reads the seed after them, and
`seedProduct` reads it first. -/

/-- The reciprocal `1 / x`, `Context.reciprocal`. -/
def reciprocal : Kernels :=
  Kernels.of fun α => (fun (x : α) => 1 / x)

/-- The reciprocal's pullback `(-g / x) / x`. -/
def reciprocalBackward : Kernels :=
  Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
    let x ← read 0 i; let g ← read 1 i; pure ((-g / x) / x))

/-- Leaky ReLU at `slope`, `Activation.leakyReLU`. -/
def leakyReLU (slope : Float) : Kernels :=
  Kernels.of [slope] fun α => (fun (x : α) => if x > 0 then x else slope * x)

/-- Leaky ReLU's pullback at `slope`, `Activation.leakyReLUDeriv x slope * g`. -/
def leakyReLUBackward (slope : Float) : Kernels :=
  Kernels.of [slope] fun α => (fun (read : Reader α) (i : UInt64) => do
    let x ← read 0 i; let g ← read 1 i; pure (if x > 0 then 1 * g else slope * g))

/-- The inner selection of `Context.sign`, `-1` below zero and otherwise `x`, whose `detach` is
the identity on the native formats (`sign_eq_select`). -/
def signBelow : Kernels :=
  Kernels.of fun α => (fun (x : α) => if 0 > x then -1 else x)

/-- The outer selection of `Context.sign` from `x` and `t = signBelow x`: `1` above zero and
otherwise `t`. -/
def signAbove : Kernels :=
  Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
    let x ← read 0 i; let t ← read 1 i; pure (if x > 0 then 1 else t))

/-- `safeInv`'s value `1 / (x + ε)`, the quotient of one by the input with `ε` added to it. -/
def safeInv : Kernels :=
  Kernels.of fun α => (fun (x : α) => 1 / (x + Algebraic.defaultEpsilon))

/-- `safeInv`'s pullback `(-g / (x + ε)) / (x + ε)`. -/
def safeInvBackward : Kernels :=
  Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
    let x ← read 0 i; let g ← read 1 i
    pure ((-g / (x + Algebraic.defaultEpsilon)) / (x + Algebraic.defaultEpsilon)))

/-- `safeDiv`'s quotient `x / (y + ε)`, `Tensor.div x y (eps := some Algebraic.defaultEpsilon)`,
which is also `safeDiv`'s pullback at `x := g`. -/
def safeDiv : Kernels :=
  Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
    let x ← read 0 i; let y ← read 1 i; pure (x / (y + Algebraic.defaultEpsilon)))

/-- `Context.addcmul x a b value`. -/
def addcmul (value : Float) : Kernels :=
  Kernels.of [value] fun α => (fun (read : Reader α) (i : UInt64) => do
    let x ← read 0 i; let a ← read 1 i; let b ← read 2 i; pure (Context.addcmul x a b value))

/-- `Tensor.addcmulBackward`'s gradients `g * b * value` of `a` and `g * a * value` of `b`, from
the inputs `x, a, b` and the seed. -/
def addcmulBackward (value : Float) : Kernels × Kernels :=
  (Kernels.of [value] fun α => (fun (read : Reader α) (i : UInt64) => do
      let b ← read 2 i; let g ← read 3 i; pure (g * b * value)),
    Kernels.of [value] fun α => (fun (read : Reader α) (i : UInt64) => do
      let a ← read 1 i; let g ← read 3 i; pure (g * a * value)))

/-- `FMA.fma x y z`, `x * y + z` rounded once. -/
def fma : Kernels :=
  Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
    let x ← read 0 i; let y ← read 1 i; let z ← read 2 i; pure (FMA.fma x y z))

/-- The seed `g`, input zero, times input one `v`: `g * v`, a pullback of a product. -/
def seedProduct : Kernels :=
  Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
    let g ← read 0 i; let v ← read 1 i; pure (g * v))

/-- `Context.addcdiv x a b value`, `x + value * (a / b)`. -/
def addcdiv (value : Float) : Kernels :=
  Kernels.of [value] fun α => (fun (read : Reader α) (i : UInt64) => do
    let x ← read 0 i; let a ← read 1 i; let b ← read 2 i; pure (Context.addcdiv x a b value))

/-- `Context.lerp a b w` from `a`, `b`, `w` and `m = Algebraic.abs w`: `a + w * (b - a)` where
`1 / 2 > m` and otherwise `b - (b - a) * (1 - w)` (`lerp_eq_select`). -/
def lerpSelect : Kernels :=
  Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
    let a ← read 0 i; let b ← read 1 i; let w ← read 2 i; let m ← read 3 i
    pure (if ((1 / 2 : Rat) : α) > m then a + w * (b - a) else b - (b - a) * (1 - w)))

/-- `Tensor.lerpBackward`'s gradients `g * (1 - w)` of `a`, `g * w` of `b` and `g * (b - a)` of
`w`, from the inputs `a, b, w` and the seed. -/
def lerpBackward : Kernels × Kernels × Kernels :=
  (Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
      let w ← read 2 i; let g ← read 3 i; pure (g * (1 - w))),
    Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
      let w ← read 2 i; let g ← read 3 i; pure (g * w)),
    Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
      let a ← read 0 i; let b ← read 1 i; let g ← read 3 i; pure (g * (b - a))))

/-- The scaled input `x * inputScale` of ELU and of softplus at its linear tail (`inputScale` its
`beta`), whose `expm1` and `exp`, and `log1p (exp (-|x * beta|))` and sigmoid, the vendor math
library takes. -/
def eluInput (inputScale : Float) : Kernels :=
  Kernels.of [inputScale] fun α => (fun (x : α) => x * inputScale)

/-- ELU from the input `x` and `e = expm1 (x * inputScale)`: `Activation.elu` with its `expm1` read
at `1` (`elu_eq_select`). -/
def eluSelect (alpha scale : Float) : Kernels :=
  Kernels.of [alpha, scale] fun α => (fun (read : Reader α) (i : UInt64) => do
    let x ← read 0 i; let e ← read 1 i
    pure (if x > 0 then x * scale else e * (alpha * scale)))

/-- ELU's pullback from `x`, `v = exp (x * inputScale)` and the seed `g`: `Activation.eluDeriv`
with its `exp` read at `1`, times `g` (`eluDeriv_mul_eq_select`). -/
def eluBackward (alpha scale inputScale : Float) : Kernels :=
  Kernels.of [alpha, scale, inputScale] fun α => (fun (read : Reader α) (i : UInt64) => do
    let x ← read 0 i; let v ← read 1 i; let g ← read 2 i
    pure (if x > 0 then scale * g else alpha * scale * inputScale * v * g))

/-- Softplus at its linear tail from the input `x` and `l = log1p (exp (-|x * beta|))`:
`Activation.softplusThreshold` with its `log1p (exp (-(x * beta)))` where `x * beta > 0` and its
`log1p (exp (x * beta))` elsewhere read at `1` (`softplusThreshold_eq_select`). -/
def softplusSelect (beta threshold : Float) : Kernels :=
  Kernels.of [beta, threshold] fun α => (fun (read : Reader α) (i : UInt64) => do
    let x ← read 0 i; let l ← read 1 i
    pure (if x * beta > threshold then x else if x * beta > 0 then x + l / beta else l / beta))

/-- The pullback of softplus at its linear tail from `x`, `v = sigmoid (x * beta)` and the seed
`g`: `Activation.softplusThresholdDeriv` with its sigmoid read at `1`, times `g`
(`softplusThresholdDeriv_mul_eq_select`), and `0 * g` below the threshold at `beta = 0`. -/
def softplusBackward (beta threshold : Float) : Kernels :=
  Kernels.of [beta, threshold] fun α => (fun (read : Reader α) (i : UInt64) => do
    let x ← read 0 i; let v ← read 1 i; let g ← read 2 i
    pure (if x * beta > threshold then 1 * g
      else if Algebraic.isZero beta then 0 * g else v * g))

/-- The pullback of a clamp in its input from `x`, `lo`, `hi` and the seed: `Tensor.clampDerivative`
by `ties` times the seed (`clampDerivative_mul_eq_select`, `clampDerivative_closed_mul_eq_select`,
`ite_mul_seed` at `.split`). -/
def clampBackward : Tensor.ClampTies → Kernels
  | .interior =>
    Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
      let x ← read 0 i; let lo ← read 1 i; let hi ← read 2 i; let g ← read 3 i
      pure (if x > lo then if x < hi then 1 * g else 0 * g else 0 * g))
  | .closed =>
    Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
      let x ← read 0 i; let lo ← read 1 i; let hi ← read 2 i; let g ← read 3 i
      pure (if x > lo then (if hi > x then 1 * g else if x == hi then 1 * g else 0 * g)
        else if x == lo then (if hi > x then 1 * g else if x == hi then 1 * g else 0 * g)
        else 0 * g))
  | .split =>
    Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
      let x ← read 0 i; let lo ← read 1 i; let hi ← read 2 i; let g ← read 3 i
      pure (if lo > x then 0 * g else if x > hi then 0 * g
        else if hi > lo then
          (if x == lo then ((1 / 2 : Rat) : α) * g
          else if x == hi then ((1 / 2 : Rat) : α) * g else 1 * g)
        else 1 * g))

/-- The pullback of a clamp in its lower bound from `x`, `lo`, `hi` and the seed:
`Tensor.clampLowerDerivative` by `ties` times the seed (`clampLowerDerivative_mul_eq_select`,
`clampLowerDerivative_closed_mul_eq_select`, `ite_mul_seed` at `.split`). -/
def clampLowerBackward : Tensor.ClampTies → Kernels
  | .interior =>
    Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
      let x ← read 0 i; let lo ← read 1 i; let hi ← read 2 i; let g ← read 3 i
      pure (if lo > x then (if hi > lo then 1 * g else 0 * g)
        else if x == lo then (if hi > lo then 1 * g else 0 * g)
        else 0 * g))
  | .closed =>
    Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
      let x ← read 0 i; let lo ← read 1 i; let hi ← read 2 i; let g ← read 3 i
      pure (if lo > x then (if hi > lo then 1 * g else if lo == hi then 1 * g else 0 * g)
        else 0 * g))
  | .split =>
    Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
      let x ← read 0 i; let lo ← read 1 i; let hi ← read 2 i; let g ← read 3 i
      pure (if hi > lo then
          (if lo > x then 1 * g else if x == lo then ((1 / 2 : Rat) : α) * g else 0 * g)
        else if lo == hi then (if lo > x then 1 * g else 0 * g)
        else 0 * g))

/-- `clampUpperBackward .split`, a declaration of its own so that certifying its two kernels
(`Program.of`) has a heartbeat budget apart from the other two rules'. -/
def clampUpperSplitBackward : Kernels :=
  Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
    let x ← read 0 i; let lo ← read 1 i; let hi ← read 2 i; let g ← read 3 i
    pure (if lo > hi then 1 * g
      else if hi > lo then
        (if x > hi then 1 * g else if x == hi then ((1 / 2 : Rat) : α) * g else 0 * g)
      else if lo == hi then (if x > hi then 1 * g else 0 * g)
      else 0 * g))

/-- The pullback of a clamp in its upper bound from `x`, `lo`, `hi` and the seed:
`Tensor.clampUpperDerivative` by `ties` times the seed (`clampUpperDerivative_mul_eq_select`,
`clampUpperDerivative_closed_mul_eq_select`, `ite_mul_seed` at `.split`). -/
def clampUpperBackward : Tensor.ClampTies → Kernels
  | .interior =>
    Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
      let x ← read 0 i; let lo ← read 1 i; let hi ← read 2 i; let g ← read 3 i
      pure (if x > lo then (if x > hi then 1 * g else if x == hi then 1 * g else 0 * g)
        else if lo > x then (if lo > hi then 1 * g else if lo == hi then 1 * g else 0 * g)
        else if x == lo then (if lo > hi then 1 * g else if lo == hi then 1 * g else 0 * g)
        else 0 * g))
  | .closed =>
    Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
      let x ← read 0 i; let lo ← read 1 i; let hi ← read 2 i; let g ← read 3 i
      pure (if x > lo then (if x > hi then 1 * g else 0 * g)
        else if x == lo then (if x > hi then 1 * g else 0 * g)
        else if lo > x then (if lo > hi then 1 * g else 0 * g)
        else 0 * g))
  | .split => clampUpperSplitBackward

/-- The pullback of `maximum x b`, a clamp from below, in `x` from `x`, `b` and the seed:
`Tensor.clampBelowDerivative` by `ties` times the seed (`ite_mul_seed`,
`clampBelowDerivative_closed_mul_eq_select`, `ite_mul_seed` at `.split`). -/
def clampBelowBackward : Tensor.ClampTies → Kernels
  | .interior =>
    Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
      let x ← read 0 i; let b ← read 1 i; let g ← read 2 i
      pure (if x > b then 1 * g else 0 * g))
  | .closed =>
    Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
      let x ← read 0 i; let b ← read 1 i; let g ← read 2 i
      pure (if x > b then 1 * g else if x == b then 1 * g else 0 * g))
  | .split =>
    Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
      let x ← read 0 i; let b ← read 1 i; let g ← read 2 i
      pure (if b > x then 0 * g else if x == b then ((1 / 2 : Rat) : α) * g else 1 * g))

/-- The pullback of `minimum x b`, a clamp from above, in `x` from `x`, `b` and the seed:
`Tensor.clampAboveDerivative` by `ties` times the seed (`ite_mul_seed`,
`clampAboveDerivative_closed_mul_eq_select`, `ite_mul_seed` at `.split`). -/
def clampAboveBackward : Tensor.ClampTies → Kernels
  | .interior =>
    Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
      let x ← read 0 i; let b ← read 1 i; let g ← read 2 i
      pure (if b > x then 1 * g else 0 * g))
  | .closed =>
    Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
      let x ← read 0 i; let b ← read 1 i; let g ← read 2 i
      pure (if b > x then 1 * g else if x == b then 1 * g else 0 * g))
  | .split =>
    Kernels.of fun α => (fun (read : Reader α) (i : UInt64) => do
      let x ← read 0 i; let b ← read 1 i; let g ← read 2 i
      pure (if x > b then 0 * g else if x == b then ((1 / 2 : Rat) : α) * g else 1 * g))

/-! ## The kernels are the rules' functions -/

/-- `Activation.elu` selects between the scaled input and the scaled `expm1` of the scaled input,
which `eluSelect` reads. -/
theorem elu_eq_select {α : Type} [Context α] (x alpha scale inputScale : α) :
    Activation.elu x alpha scale inputScale =
      if x > 0 then x * scale else Context.expm1 (x * inputScale) * (alpha * scale) := rfl

/-- A selection times the seed is the selection of the two products. -/
theorem ite_mul_seed {α : Type} [Mul α] (p : Prop) [Decidable p] (a b g : α) :
    (if p then a else b) * g = if p then a * g else b * g :=
  apply_ite (· * g) p a b

/-- `Activation.eluDeriv` times the seed selects between `scale` and the scaled `exp` of the
scaled input times the seed, which `eluBackward` reads. -/
theorem eluDeriv_mul_eq_select {α : Type} [Context α] (x alpha scale inputScale g : α) :
    Activation.eluDeriv x alpha scale inputScale * g =
      if x > 0 then scale * g
      else alpha * scale * inputScale * MathFunctions.exp (x * inputScale) * g :=
  ite_mul_seed _ _ _ _

/-- `Activation.softplusThreshold` selects between the input, the input plus `l / beta` where
`x * beta > 0` and `l / beta` elsewhere, at the `l` that `softplusSelect` reads. -/
theorem softplusThreshold_eq_select {α : Type} [Context α] (x beta threshold : α) :
    Activation.softplusThreshold x beta threshold =
      let l := if x * beta > 0 then Context.log1p (MathFunctions.exp (-(x * beta)))
        else Context.log1p (MathFunctions.exp (x * beta))
      if x * beta > threshold then x else if x * beta > 0 then x + l / beta else l / beta := by
  by_cases h : x * beta > 0 <;>
    simp only [Activation.softplusThreshold, Activation.softplusWith, h, ↓reduceIte]

/-- `Activation.softplusThresholdDeriv` times the seed selects between the seed, `0` times the
seed at `beta = 0`, and the sigmoid of the scaled input times the seed, which `softplusBackward`
reads. -/
theorem softplusThresholdDeriv_mul_eq_select {α : Type} [Context α] (x beta threshold g : α) :
    Activation.softplusThresholdDeriv x beta threshold * g =
      if x * beta > threshold then 1 * g
      else if Algebraic.isZero beta then 0 * g else Context.sigmoid (x * beta) * g := by
  rw [Activation.softplusThresholdDeriv, Activation.softplusWithDeriv, ite_mul_seed, ite_mul_seed]

/-- The reciprocal kernels compute `Context.reciprocal`. -/
theorem reciprocal_reference :
    reciprocal.float64.reference =
        (fun read i => do let x ← read 0 i; pure (Context.reciprocal x)) ∧
    reciprocal.float32.reference =
        (fun read i => do let x ← read 0 i; pure (Context.reciprocal x)) :=
  ⟨rfl, rfl⟩

/-- The binary64 leaky ReLU kernels compute `Activation.leakyReLU · slope` and
`Activation.leakyReLUDeriv · slope * g`, and the binary32 ones the same at `slope.toFloat32`. -/
theorem leakyReLU_reference (slope : Float) :
    (leakyReLU slope).float64.reference = (fun read i => do
      let x ← read 0 i; pure (Activation.leakyReLU x slope)) ∧
    (leakyReLUBackward slope).float64.reference = (fun read i => do
      let x ← read 0 i; let g ← read 1 i; pure (Activation.leakyReLUDeriv x slope * g)) ∧
    (leakyReLU slope).float32.reference = (fun read i => do
      let x ← read 0 i; pure (Activation.leakyReLU x slope.toFloat32)) ∧
    (leakyReLUBackward slope).float32.reference = (fun read i => do
      let x ← read 0 i; let g ← read 1 i;
      pure (Activation.leakyReLUDeriv x slope.toFloat32 * g)) := by
  refine ⟨rfl, ?_, rfl, ?_⟩ <;> funext read i <;>
    simp only [Activation.leakyReLUDeriv, ite_mul_seed] <;> rfl

/-- On the native formats `Context.sign` is `signAbove` of `x` and `signBelow x`. -/
theorem sign_eq_select :
    (∀ x : Float, Context.sign x = if x > 0 then 1 else if 0 > x then -1 else x) ∧
    (∀ x : Float32, Context.sign x = if x > 0 then 1 else if 0 > x then -1 else x) :=
  ⟨fun _ => rfl, fun _ => rfl⟩

/-- The `addcmul` kernels compute `Context.addcmul x a b value`. -/
theorem addcmul_reference (value : Float) :
    (addcmul value).float64.reference = (fun read i => do
      let x ← read 0 i; let a ← read 1 i; let b ← read 2 i;
      pure (Context.addcmul x a b value)) ∧
    (addcmul value).float32.reference = (fun read i => do
      let x ← read 0 i; let a ← read 1 i; let b ← read 2 i;
      pure (Context.addcmul x a b value.toFloat32)) :=
  ⟨rfl, rfl⟩

/-- The `fma` kernels compute `FMA.fma x y z`, and the binary64 `addcdiv` kernel
`Context.addcdiv x a b value`, the binary32 one the same at `value.toFloat32`. -/
theorem fma_addcdiv_reference (value : Float) :
    fma.float64.reference = (fun read i => do
      let x ← read 0 i; let y ← read 1 i; let z ← read 2 i; pure (FMA.fma x y z)) ∧
    fma.float32.reference = (fun read i => do
      let x ← read 0 i; let y ← read 1 i; let z ← read 2 i; pure (FMA.fma x y z)) ∧
    (addcdiv value).float64.reference = (fun read i => do
      let x ← read 0 i; let a ← read 1 i; let b ← read 2 i;
      pure (Context.addcdiv x a b value)) ∧
    (addcdiv value).float32.reference = (fun read i => do
      let x ← read 0 i; let a ← read 1 i; let b ← read 2 i;
      pure (Context.addcdiv x a b value.toFloat32)) :=
  ⟨rfl, rfl, rfl, rfl⟩

/-- The mask of `Tensor.clampDerivative` at `.interior` times the seed selects on the two strict
comparisons, which `clampBackward .interior` reads. -/
theorem clampDerivative_mul_eq_select {α : Type} [Context α] (x lo hi g : α) :
    (if x > lo ∧ x < hi then (1 : α) else 0) * g =
      if x > lo then if x < hi then 1 * g else 0 * g else 0 * g := by
  rw [ite_mul_seed]
  by_cases h₁ : x > lo <;> by_cases h₂ : x < hi <;> simp [h₁, h₂]

/-- The mask of `Tensor.clampDerivative` at `.closed` times the seed selects on the strict
comparisons and the equalities `Context.isAtLeast` and `Context.isAtMost` read, which
`clampBackward .closed` reads. -/
theorem clampDerivative_closed_mul_eq_select {α : Type} [Context α] (x lo hi g : α) :
    (if (Context.isAtLeast x lo && Context.isAtMost x hi) = true then (1 : α) else 0) * g =
      if x > lo then (if hi > x then 1 * g else if x == hi then 1 * g else 0 * g)
      else if x == lo then (if hi > x then 1 * g else if x == hi then 1 * g else 0 * g)
      else 0 * g := by
  rw [ite_mul_seed]
  simp only [Context.isAtLeast, Context.isAtMost, Context.isGreater]
  by_cases h₁ : x > lo <;> by_cases h₂ : (x == lo) = true <;> by_cases h₃ : hi > x <;>
    by_cases h₄ : (x == hi) = true <;> simp [h₁, h₂, h₃, h₄]

/-- The mask of `Tensor.clampLowerDerivative` at `.interior` times the seed selects on the strict
comparisons and the equality `Context.isAtMost` reads, which `clampLowerBackward .interior`
reads. -/
theorem clampLowerDerivative_mul_eq_select {α : Type} [Context α] (x lo hi g : α) :
    (if Context.isAtMost x lo = true ∧ hi > lo then (1 : α) else 0) * g =
      if lo > x then (if hi > lo then 1 * g else 0 * g)
      else if x == lo then (if hi > lo then 1 * g else 0 * g)
      else 0 * g := by
  rw [ite_mul_seed]
  simp only [Context.isAtMost, Context.isGreater]
  by_cases h₁ : lo > x <;> by_cases h₂ : (x == lo) = true <;> by_cases h₃ : hi > lo <;>
    simp [h₁, h₂, h₃]

/-- The mask of `Tensor.clampLowerDerivative` at `.closed` times the seed selects on the strict
comparisons and the equality `Context.isAtMost` reads, which `clampLowerBackward .closed` reads. -/
theorem clampLowerDerivative_closed_mul_eq_select {α : Type} [Context α] (x lo hi g : α) :
    (if lo > x ∧ Context.isAtMost lo hi = true then (1 : α) else 0) * g =
      if lo > x then (if hi > lo then 1 * g else if lo == hi then 1 * g else 0 * g)
      else 0 * g := by
  rw [ite_mul_seed]
  simp only [Context.isAtMost, Context.isGreater]
  by_cases h₁ : lo > x <;> by_cases h₂ : hi > lo <;> by_cases h₃ : (lo == hi) = true <;>
    simp [h₁, h₂, h₃]

/-- The mask of `Tensor.clampUpperDerivative` at `.interior` times the seed selects on the strict
comparisons and the equalities `Context.isAtLeast` and `Context.isAtMost` read, which
`clampUpperBackward .interior` reads. -/
theorem clampUpperDerivative_mul_eq_select {α : Type} [Context α] (x lo hi g : α) :
    (if x > lo then (if Context.isAtLeast x hi = true then (1 : α) else 0)
      else if Context.isAtMost x lo = true ∧ Context.isAtLeast lo hi = true then 1 else 0) * g =
      if x > lo then (if x > hi then 1 * g else if x == hi then 1 * g else 0 * g)
      else if lo > x then (if lo > hi then 1 * g else if lo == hi then 1 * g else 0 * g)
      else if x == lo then (if lo > hi then 1 * g else if lo == hi then 1 * g else 0 * g)
      else 0 * g := by
  simp only [Context.isAtLeast, Context.isAtMost, Context.isGreater, Bool.or_eq_true,
    decide_eq_true_eq, ite_and, ite_or, ite_mul_seed]

/-- The mask of `Tensor.clampUpperDerivative` at `.closed` times the seed selects on the strict
comparisons and the equality `Context.isAtLeast` reads, which `clampUpperBackward .closed` reads. -/
theorem clampUpperDerivative_closed_mul_eq_select {α : Type} [Context α] (x lo hi g : α) :
    (if Context.isAtLeast x lo = true then (if x > hi then (1 : α) else 0)
      else if lo > x ∧ lo > hi then 1 else 0) * g =
      if x > lo then (if x > hi then 1 * g else 0 * g)
      else if x == lo then (if x > hi then 1 * g else 0 * g)
      else if lo > x then (if lo > hi then 1 * g else 0 * g)
      else 0 * g := by
  simp only [Context.isAtLeast, Context.isGreater, Bool.or_eq_true, decide_eq_true_eq, ite_and,
    ite_or, ite_mul_seed]

/-- The mask of `Tensor.clampBelowDerivative` at `.closed` times the seed selects on the strict
comparison and the equality `Context.isAtLeast` reads, which `clampBelowBackward .closed` reads. -/
theorem clampBelowDerivative_closed_mul_eq_select {α : Type} [Context α] (x b g : α) :
    (if Context.isAtLeast x b = true then (1 : α) else 0) * g =
      if x > b then 1 * g else if x == b then 1 * g else 0 * g := by
  rw [ite_mul_seed]
  simp only [Context.isAtLeast, Context.isGreater]
  by_cases h₁ : x > b <;> by_cases h₂ : (x == b) = true <;> simp [h₁, h₂]

/-- The mask of `Tensor.clampAboveDerivative` at `.closed` times the seed selects on the strict
comparison and the equality `Context.isAtMost` reads, which `clampAboveBackward .closed` reads. -/
theorem clampAboveDerivative_closed_mul_eq_select {α : Type} [Context α] (x b g : α) :
    (if Context.isAtMost x b = true then (1 : α) else 0) * g =
      if b > x then 1 * g else if x == b then 1 * g else 0 * g := by
  rw [ite_mul_seed]
  simp only [Context.isAtMost, Context.isGreater]
  by_cases h₁ : b > x <;> by_cases h₂ : (x == b) = true <;> simp [h₁, h₂]

/-- `Context.lerp` selects on `Algebraic.abs w`, which `lerpSelect` reads as an input. -/
theorem lerp_eq_select {α : Type} [Context α] (a b w : α) :
    Context.lerp a b w = letI m := Algebraic.abs w
      if ((1 / 2 : Rat) : α) > m then a + w * (b - a) else b - (b - a) * (1 - w) := rfl

end Generated

namespace OpKernel

open Generated

private def generatedReciprocal {s : Shape} : OpKernel [.value s] [.value s] :=
  entry "reciprocal" [] [] fun t name (x, ()) =>
    node (s := s) t name #[x] #[] (reciprocal.run s "reciprocal") fun xs g =>
      #[fun _ => reciprocalBackward.run s "reciprocal" (xs.push g)]

private def generatedLeakyReLU {s : Shape} : OpKernel [.value s, .frozen []] [.value s] :=
  entry "leakyReLU" [] [] fun t name (x, slope, ()) =>
    node (s := s) t name #[x] #[] ((leakyReLU slope.item).run s "leakyReLU") fun xs g =>
      #[fun _ => (leakyReLUBackward slope.item).run s "leakyReLU" (xs.push g)]

/-- ELU: the generated scaling, the vendor's `expm1`, then the generated selection; the pullback
takes the vendor's `exp` of the scaled input. -/
private def generatedELU {s : Shape} :
    OpKernel [.value s, .frozen [], .frozen [], .frozen []] [.value s] :=
  entry "elu" ["expm1", "exp"] [] fun t name (x, alpha, scale, inputScale, ()) =>
    let alpha := alpha.item; let scale := scale.item; let inputScale := inputScale.item
    node (s := s) t name #[x] #[]
      (fun xs => do
        let u ← (eluInput inputScale).run s "elu" xs
        (eluSelect alpha scale).run s "elu" (xs.push (Buffer.expm1 u)))
      fun xs g => #[fun _ => do
        let u ← (eluInput inputScale).run s "elu" xs
        (eluBackward alpha scale inputScale).run s "elu" (xs ++ #[Buffer.exp u, g])]

/-- Softplus at its linear tail: the generated scaling `u = x * beta`, the vendor's
`log1p (exp (-|u|))`, then the generated selection; the pullback takes the vendor's sigmoid of `u`.
-/
private def generatedSoftplus {s : Shape} :
    OpKernel [.value s, .frozen [], .frozen []] [.value s] :=
  entry "softplus" ["exp", "log1p"] ["abs", "neg", "exp", "log1p", "sigmoid"]
      fun t name (x, beta, threshold, ()) =>
    let beta := beta.item; let threshold := threshold.item
    node (s := s) t name #[x] #[]
      (fun xs => do
        let u ← (eluInput beta).run s "softplus" xs
        (softplusSelect beta threshold).run s "softplus"
          (xs.push (Buffer.log1p (Buffer.exp (Buffer.neg (Buffer.abs u))))))
      fun xs g => #[fun _ => do
        let u ← (eluInput beta).run s "softplus" xs
        (softplusBackward beta threshold).run s "softplus" (xs ++ #[Buffer.sigmoid u, g])]

/-- A clamp's frozen scalar bound uploaded at the element count and dtype of `x`. -/
private def clampBound (x : Buffer) (bound : Tensor Float []) : Buffer :=
  Buffer.full (Buffer.size x) bound.item (Buffer.dtype x)

/-- Clamp to frozen bounds at both ends by LibTorch's `Buffer.clamp`; the pullback is the generated
mask of `ties` times the seed, reading the bounds uploaded as buffers. -/
private def generatedClamp {s : Shape} (ties : Tensor.ClampTies) :
    OpKernel [.value s, .frozen [], .frozen []] [.value s] :=
  entry "clamp" [] ["clamp"] fun t name (x, lo, hi, ()) => do
    let x' ← Tape.requireValue t x s
    node (s := s) t name #[x] #[clampBound x' lo, clampBound x' hi]
      (fun xs => do pure (Buffer.clamp (← input "clamp" xs 0) lo.item hi.item))
      fun xs g => #[fun _ => (clampBackward ties).run s "clamp" (xs.push g)]

/-- Clamp from below at a frozen bound by LibTorch's `Buffer.maximum` of the input and the uploaded
bound; the pullback is the generated mask of `ties` times the seed. -/
private def generatedClampBelow {s : Shape} (ties : Tensor.ClampTies) :
    OpKernel [.value s, .frozen []] [.value s] :=
  entry "clamp" [] ["maximum"] fun t name (x, lo, ()) => do
    let x' ← Tape.requireValue t x s
    node (s := s) t name #[x] #[clampBound x' lo]
      (fun xs => do pure (Buffer.maximum (← input "clamp" xs 0) (← input "clamp" xs 1)))
      fun xs g => #[fun _ => (clampBelowBackward ties).run s "clamp" (xs.push g)]

/-- Clamp from above at a frozen bound by LibTorch's `Buffer.minimum` of the input and the uploaded
bound; the pullback is the generated mask of `ties` times the seed. -/
private def generatedClampAbove {s : Shape} (ties : Tensor.ClampTies) :
    OpKernel [.value s, .frozen []] [.value s] :=
  entry "clamp" [] ["minimum"] fun t name (x, hi, ()) => do
    let x' ← Tape.requireValue t x s
    node (s := s) t name #[x] #[clampBound x' hi]
      (fun xs => do pure (Buffer.minimum (← input "clamp" xs 0) (← input "clamp" xs 1)))
      fun xs g => #[fun _ => (clampAboveBackward ties).run s "clamp" (xs.push g)]

/-- Clamp to tensor bounds at both ends by LibTorch's `Buffer.maximum` and `Buffer.minimum`
(`Context.clamp`); the pullbacks are the generated masks of the input and of the two bounds by
`ties` times the seed. -/
private def generatedClampTensor {s : Shape} (ties : Tensor.ClampTies) :
    OpKernel [.value s, .value s, .value s] [.value s] :=
  entry "clamp" [] ["maximum", "minimum"] fun t name (x, lo, hi, ()) =>
    node (s := s) t name #[x, lo, hi] #[]
      (fun xs => do
        pure (Buffer.minimum (Buffer.maximum (← input "clamp" xs 0) (← input "clamp" xs 1))
          (← input "clamp" xs 2)))
      fun xs g =>
        let inputs := xs.push g
        #[fun _ => (clampBackward ties).run s "clamp" inputs,
          fun _ => (clampLowerBackward ties).run s "clamp" inputs,
          fun _ => (clampUpperBackward ties).run s "clamp" inputs]

/-- Clamp from below at a tensor bound by LibTorch's `Buffer.maximum`; the pullbacks are the
generated masks of the input by `ties` and of the bound by `ties.swap`, so the bound receives the
seed where the input lies below it, and at a tie at `.interior`. -/
private def generatedClampBelowTensor {s : Shape} (ties : Tensor.ClampTies) :
    OpKernel [.value s, .value s] [.value s] :=
  entry "clamp" [] ["maximum"] fun t name (x, lo, ()) =>
    node (s := s) t name #[x, lo] #[]
      (fun xs => do pure (Buffer.maximum (← input "clamp" xs 0) (← input "clamp" xs 1)))
      fun xs g =>
        let inputs := xs.push g
        #[fun _ => (clampBelowBackward ties).run s "clamp" inputs,
          fun _ => (clampAboveBackward ties.swap).run s "clamp" inputs]

/-- Clamp from above at a tensor bound by LibTorch's `Buffer.minimum`; the pullbacks are the
generated masks of the input by `ties` and of the bound by `ties.swap`, so the bound receives the
seed where the input lies above it, and at a tie at `.interior`. -/
private def generatedClampAboveTensor {s : Shape} (ties : Tensor.ClampTies) :
    OpKernel [.value s, .value s] [.value s] :=
  entry "clamp" [] ["minimum"] fun t name (x, hi, ()) =>
    node (s := s) t name #[x, hi] #[]
      (fun xs => do pure (Buffer.minimum (← input "clamp" xs 0) (← input "clamp" xs 1)))
      fun xs g =>
        let inputs := xs.push g
        #[fun _ => (clampAboveBackward ties).run s "clamp" inputs,
          fun _ => (clampBelowBackward ties.swap).run s "clamp" inputs]

/-- The sign, with a `+0` pullback as the rule's `0` at every entry. -/
private def generatedSign {s : Shape} : OpKernel [.value s] [.value s] :=
  entry "sign" [] [] fun t name (x, ()) =>
    node (s := s) t name #[x] #[]
      (fun xs => do
        signAbove.run s "sign" (xs.push (← signBelow.run s "sign" xs)))
      fun _ g => #[fun _ => pure (Buffer.zerosLike g)]

private def generatedSafeInv {s : Shape} : OpKernel [.value s] [.value s] :=
  entry "safeInv" [] [] fun t name (x, ()) =>
    node (s := s) t name #[x] #[] (safeInv.run s "safeInv") fun xs g =>
      #[fun _ => safeInvBackward.run s "safeInv" (xs.push g)]

/-- `x / (y + ε)` with the frozen `y` uploaded in the dtype of `x`; the pullback is the quotient of
the seed by `y + ε`. -/
private def generatedSafeDiv {s : Shape} : OpKernel [.value s, .frozen s] [.value s] :=
  entry "safeDiv" [] [] fun t name (x, y, ()) => do
    let x' ← Tape.requireValue t x s
    let y := Buffer.ofFloatArray (y.to FloatArray) x'.dtype
    node (s := s) t name #[x] #[y] (safeDiv.run s "safeDiv") fun _ g =>
      #[fun _ => safeDiv.run s "safeDiv" #[g, y]]

/-- `x + value * a * b`; the pullbacks are `g`, `g * b * value` and `g * a * value`
(`Tensor.addcmulBackward`). -/
private def generatedAddcmul {s : Shape} :
    OpKernel [.value s, .value s, .value s, .frozen []] [.value s] :=
  entry "addcmul" [] [] fun t name (x, a, b, value, ()) =>
    let value := value.item
    let (first, second) := addcmulBackward value
    node (s := s) t name #[x, a, b] #[] ((addcmul value).run s "addcmul") fun xs g =>
      let inputs := xs.push g
      #[fun _ => pure (Buffer.copy g), fun _ => first.run s "addcmul" inputs,
        fun _ => second.run s "addcmul" inputs]

/-- `x * y + z` rounded once; the pullbacks are `g * y`, `g * x` and `g` (`Op.fma`'s rule). -/
private def generatedFma {s : Shape} : OpKernel [.value s, .value s, .value s] [.value s] :=
  entry "fma" [] [] fun t name (x, y, z, ()) =>
    node (s := s) t name #[x, y, z] #[] (fma.run s "fma") fun xs g =>
      #[fun _ => do seedProduct.run s "fma" #[g, ← input "fma" xs 1],
        fun _ => do seedProduct.run s "fma" #[g, ← input "fma" xs 0], fun _ => pure (Buffer.copy g)]

/-- `x + value * (a / b)`; the pullbacks are `g`, `Algebraic.mulDiv g value b` and
`-(Context.mulDivSquare g value a b)` (`Tensor.addcdivBackward`), by `Buffer.mulDiv` and
`Buffer.mulDivSquare` as in LibTorch's `mulDiv` entry. -/
private def generatedAddcdiv {s : Shape} :
    OpKernel [.value s, .value s, .value s, .frozen []] [.value s] :=
  entry "addcdiv" [] ["mulDiv", "mulDivSquare"] fun t name (x, a, b, value, ()) =>
    let value := value.item
    node (s := s) t name #[x, a, b] #[] ((addcdiv value).run s "addcdiv") fun xs g =>
      -- The filled `value`, made once for the two parts that read it.
      let v := Thunk.mk fun _ => Buffer.full (Buffer.size g) value (Buffer.dtype g)
      #[fun _ => pure (Buffer.copy g),
        fun _ => do pure (Buffer.mulDiv g v.get (← input "addcdiv" xs 2)),
        fun _ => do
          pure (Buffer.neg (Buffer.mulDivSquare g v.get (← input "addcdiv" xs 1)
            (← input "addcdiv" xs 2)))]

/-- `Context.lerp a b w` by the generated selection on `w`'s magnitude from `Buffer.abs`; the
pullbacks are `Tensor.lerpBackward`'s. -/
private def generatedLerp {s : Shape} : OpKernel [.value s, .value s, .value s] [.value s] :=
  entry "lerp" [] ["abs"] fun t name (a, b, w, ()) =>
    let (da, db, dw) := lerpBackward
    node (s := s) t name #[a, b, w] #[]
      (fun xs => do lerpSelect.run s "lerp" (xs.push (Buffer.abs (← input "lerp" xs 2))))
      fun xs g =>
        let inputs := xs.push g
        #[fun _ => da.run s "lerp" inputs, fun _ => db.run s "lerp" inputs,
          fun _ => dw.run s "lerp" inputs]

/-- `if b then 1 else 0` at each entry of the condition, in the session's dtype: a Boolean node of
the tape read on the device, its buffer itself when it is in that dtype (the node then borrows
it), or a host condition uploaded (`Tape.requireMask`). A node without parents, as the rule's
pullback has none. -/
private def generatedCastBool {s : Shape} : OpKernel [.bool s] [.value s] where
  record t name dtype args := do
    let (condition, ()) := args
    match Tape.requireMask t condition (← dtype) with
    | .error message => pure (t, .error message)
    | .ok (y, made) =>
      let (t, id) := t.addNode
        { name := some name, value := { shape := s, buffer := y }, ownsValue := made
          requiresGrad := false, backward := fun _ => pure #[] }
      pure (t, .ok (id, ()))
  contract? := some <| contract "cast.bool"
    (summary := "The condition's entries as `1` and `0` in the session's dtype, read from the \
      tape or uploaded.")

/-- The generated CUDA entry of `op`, or `none` where its rule has no generated kernels. -/
def generated {ins outs : List Port} : Op ins outs → Option (OpKernel ins outs)
  | .reciprocal => some generatedReciprocal
  | .leakyReLU => some generatedLeakyReLU
  | .elu => some generatedELU
  | .softplus .linear => some generatedSoftplus
  | .clamp .both .frozen ties => some (generatedClamp ties)
  | .clamp .below .frozen ties => some (generatedClampBelow ties)
  | .clamp .above .frozen ties => some (generatedClampAbove ties)
  | .clamp .both .tensor ties => some (generatedClampTensor ties)
  | .clamp .below .tensor ties => some (generatedClampBelowTensor ties)
  | .clamp .above .tensor ties => some (generatedClampAboveTensor ties)
  | .sign => some generatedSign
  | .safeInv => some generatedSafeInv
  | .safeDiv => some generatedSafeDiv
  | .addcmul => some generatedAddcmul
  | .addcdiv => some generatedAddcdiv
  | .fma => some generatedFma
  | .lerp => some generatedLerp
  | .cast .bool => some generatedCastBool
  | _ => none

end OpKernel

/-- The generated CUDA table as the planner sees it: the capsule of each generated entry's contract
for its operator, under provider `torchLean` on device `cuda`. -/
def generatedImplementation : Backend.Implementation :=
  Backend.Implementation.ofContracts "generated" .torchLean .cuda fun op =>
    (OpKernel.generated op).bind (·.contract?)

/-- `generatedImplementation` is the CUDA table named `generated`, of provider `torchLean` on
device `cuda`. -/
theorem generatedImplementation_name :
    generatedImplementation.name = "generated" ∧
      generatedImplementation.provider = .torchLean ∧ generatedImplementation.device = .cuda :=
  ⟨rfl, rfl, rfl⟩

end LibTorch
end TorchLean
