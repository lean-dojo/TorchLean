/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.Admission
public import TorchLean.NN.IR.Pointwise
public import TorchLean.NN.LibTorch.Generated
public import TorchLean.NN.Session.Apply
public import TorchLean.NN.Session.Optimizer
public import TorchLeanTest.Harness

/-!
# Generated CUDA kernels and the admission of native ones

`LibTorch.OpKernel.generated` runs an operator on CUDA with kernels that `Kernel.Program.of` makes
from the operator's scalar rule. Each operator of `cases` is recorded on a CPU session and on a
CUDA session that rejects its LibTorch capsule (if it has one), as a backend whose admission check
failed would (`Config.refused`). This runs at binary64 and at binary32, on inputs with signed
zeros, subnormals of both formats, overflowing values, infinities and a NaN. The inputs are
recorded after another leaf, so that their node ids differ from their positions among the node's
parents:

* the CUDA session selects the generated capsule, and a session rejecting nothing selects it where
  LibTorch has no entry, as for GAT's `leakyReLU`;
* the value and the gradient of every input have the CPU's bits, any two NaNs being equal, except
  those of ELU and of softplus at its linear tail, whose exponential and logarithm come from the
  vendor math library and must agree within `1e-15` at binary64 and `1e-6` at binary32, relative;
* with the generated capsule rejected too, the selection fails and names both rejections.

`clamp` is checked in eight forms, frozen and tensor bounds, one or both, at both ties, with the
input at a bound in some entries.

`checkAdmission` checks `Backend.Admission`:

* neither recorded run (the MI355X run of HIP 7.2 and the A100 run of CUDA 13.0, both with torch
  2.13.0) rejects a LibTorch capsule;
* an unrecorded HIP release inherits the rejections of the recorded HIP runs;
* the linked backend uses the rejections of its own recorded run or, if it has none, those of its
  runtime's recorded runs (`Backend.Admission.current`), so these checks also run on a backend
  whose run is not yet recorded;
* a CUDA session given a rejection of cross-entropy's capsule does not select it, and the error
  names the check.

`run.checkCount` checks that a kernel at a shape of `2 ^ 64 + 1` elements is rejected on an input
of one element: the element count is one modulo `2 ^ 64`, so a 64-bit launch count would wrap
around and match that input.

`checkCoverage` lists the pointwise operators with a value result (those of `IR.Pointwise.entries`
and the activations and other pointwise operators of the op table), and checks that those with
neither a LibTorch entry nor a generated one are exactly `uncovered`, each listed with the reason
the kernel language cannot express its rule's scalar function.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Generated
open TorchLean
open TorchLeanTest.Harness (expect refuses isBitwiseEqual isClose)

/-- The number of inputs. -/
abbrev n : Nat := 13

/-- Signed zeros, a binary64 subnormal, a binary32 subnormal, ordinary values, a value below
binary32's subnormals' rounding to zero, one that overflows binary32, the infinities and a NaN. -/
def edges : Array Float :=
  #[0, -0, 5e-324, -1e-40, 1.5, -0.75, 3, -2, 1e-46, -1e300, 1 / 0, -1 / 0, 0 / 0]

/-- The gradient seed: finite, with a binary32 subnormal. -/
def seeds : Array Float := #[1, -2, 0.5, 3, -1.5, 1e-40, 2, -0.25, 7, -3, 1, -1, 0.75]

/-- `edges` rotated by `k`, so that a second operand meets other values. -/
def rotated (k : Nat) : Array Float := Array.ofFn fun (i : Fin n) => edges[(i.val + k) % n]!

/-- The generated operators checked, by the label of their contract, followed for the forms of
`clamp` by the form after a `/`. -/
def cases : List (String × IR.Operator) :=
  [ ("reciprocal", ⟨_, _, Op.reciprocal (s := [n])⟩),
    ("leakyReLU", ⟨_, _, Op.leakyReLU (s := [n])⟩),
    ("elu", ⟨_, _, Op.elu (s := [n])⟩), ("softplus", ⟨_, _, Op.softplus (s := [n]) .linear⟩),
    ("sign", ⟨_, _, Op.sign (s := [n])⟩),
    ("safeInv", ⟨_, _, Op.safeInv (s := [n])⟩), ("safeDiv", ⟨_, _, Op.safeDiv (s := [n])⟩),
    ("addcmul", ⟨_, _, Op.addcmul (s := [n])⟩), ("addcdiv", ⟨_, _, Op.addcdiv (s := [n])⟩),
    ("fma", ⟨_, _, Op.fma (s := [n])⟩), ("lerp", ⟨_, _, Op.lerp (s := [n])⟩),
    ("cast.bool", ⟨_, _, Op.cast (s := [n]) .bool⟩),
    ("clamp/interior", ⟨_, _, Op.clamp (s := [n])⟩),
    ("clamp/closed", ⟨_, _, Op.clamp (s := [n]) .both .frozen .closed⟩),
    ("clamp/below", ⟨_, _, Op.clamp (s := [n]) .below .frozen .interior⟩),
    ("clamp/above", ⟨_, _, Op.clamp (s := [n]) .above .frozen .closed⟩),
    ("clamp/tensor", ⟨_, _, Op.clamp (s := [n]) .both .tensor .closed⟩),
    ("clamp/tensor.interior", ⟨_, _, Op.clamp (s := [n]) .both .tensor .interior⟩),
    ("clamp/tensor.below", ⟨_, _, Op.clamp (s := [n]) .below .tensor .closed⟩),
    ("clamp/tensor.above", ⟨_, _, Op.clamp (s := [n]) .above .tensor .interior⟩),
    ("clamp/split", ⟨_, _, Op.clamp (s := [n]) .both .frozen .split⟩),
    ("clamp/tensor.split", ⟨_, _, Op.clamp (s := [n]) .both .tensor .split⟩),
    ("clamp/tensor.split.upper", ⟨_, _, Op.clamp (s := [n]) .both .tensor .split⟩),
    ("clamp/tensor.below.split", ⟨_, _, Op.clamp (s := [n]) .below .tensor .split⟩),
    ("clamp/tensor.above.split", ⟨_, _, Op.clamp (s := [n]) .above .tensor .split⟩) ]

/-- The name of the LibTorch capsule of an operator, if `LibTorch.OpKernel.ofOp` has one. -/
def libTorchCapsule? : IR.Operator → Option String
  | ⟨_, _, op⟩ => ((LibTorch.OpKernel.ofOp op).bind (·.contract?)).map (·.name)

/-- A rejection of `capsule` by this check. -/
def refusal (capsule : String) : Backend.Refusal :=
  { capsule, reason := "refused by TorchLeanTest.CUDA.Generated" }

section Recording

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α] [TensorTransfer α]

/-- `values` as a tensor. -/
def tensorOf (ofFloat : Float → α) (values : Array Float) : Tensor α [n] :=
  Tensor.ofFlatFn fun i => ofFloat values[i.val]!

/-- Record the operator labeled `label` on `session`: its output and the inputs whose gradients are
read. It is compiled once over the scalar: specialized at `Float` and `Float32` with every
operator's session code, `run` exceeds the compiler's heartbeats. -/
@[noinline, nospecialize]
def record (ofFloat : Float → α) (session : Session α) (label : String) :
    IO (TensorRef α [n] × Array (TensorRef α [n])) := do
  let leaf (k : Nat) := session.input (tensorOf ofFloat (rotated k)) (requiresGrad := true)
  let c (value : Float) : Port.FrozenArg (TensorRef α) (Tensor α ·) [] :=
    .data (Tensor.scalar (ofFloat value))
  -- A leaf first, so that no input's node id is its position among the parents of the node.
  let _ ← leaf 1
  let x ← leaf 0
  match label with
  | "reciprocal" => pure ((← session.apply label (.reciprocal (s := [n])) (x, ())).1, #[x])
  | "leakyReLU" => pure ((← session.apply label (.leakyReLU (s := [n])) (x, c 0.01, ())).1, #[x])
  | "elu" =>
    pure ((← session.apply label (.elu (s := [n])) (x, c 1.67, c 1.05, c 0.5, ())).1, #[x])
  | "softplus" =>
    -- `1.5` and `3` scale above the threshold `2`, the other finite inputs below it.
    pure ((← session.apply label (.softplus (s := [n]) .linear) (x, c 1.5, c 2, ())).1, #[x])
  | "sign" => pure ((← session.apply label (.sign (s := [n])) (x, ())).1, #[x])
  | "safeInv" => pure ((← session.apply label (.safeInv (s := [n])) (x, ())).1, #[x])
  | "safeDiv" =>
    pure ((← session.apply label (.safeDiv (s := [n]))
      (x, .data (tensorOf ofFloat (rotated 5)), ())).1,
      #[x])
  | "addcmul" =>
    let a ← leaf 3
    let b ← leaf 7
    pure ((← session.apply label (.addcmul (s := [n])) (x, a, b, c (-1.25), ())).1, #[x, a, b])
  | "addcdiv" =>
    let a ← leaf 3
    let b ← leaf 7
    pure ((← session.apply label (.addcdiv (s := [n])) (x, a, b, c (-1.25), ())).1, #[x, a, b])
  | "fma" =>
    let y ← leaf 3
    let z ← leaf 7
    pure ((← session.apply label (.fma (s := [n])) (x, y, z, ())).1, #[x, y, z])
  | "lerp" =>
    -- The weights meet both branches: magnitudes below `1 / 2`, at least `1 / 2`, and a NaN.
    let b ← leaf 3
    let w ← leaf 7
    pure ((← session.apply label (.lerp (s := [n])) (x, b, w, ())).1, #[x, b, w])
  | "cast.bool" =>
    -- The cast has no parents, so its value reaches the gradient of `x` through a product.
    let holds : Tensor Bool [n] := Tensor.ofFlatFn fun i => (rotated 4)[i.val]! > 0
    let (m, ()) ← session.apply label (.cast (s := [n]) .bool) (.data holds, ())
    pure ((← session.apply "mul" (.mul (s := [n])) (m, x, ())).1, #[x])
  -- Frozen bounds at `1.5` and `-0.75`, which `edges` holds, and `+0` against the signed zeros.
  -- Tensor bounds equal to `x` (`leaf 0`, ties everywhere) or rotations of `edges`, so that
  -- `lo > hi` somewhere too.
  | "clamp/interior" =>
    pure ((← session.apply "clamp" (.clamp (s := [n])) (x, c (-0.75), c 1.5, ())).1, #[x])
  | "clamp/closed" =>
    pure ((← session.apply "clamp" (.clamp (s := [n]) .both .frozen .closed)
      (x, c (-0.75), c 1.5, ())).1, #[x])
  | "clamp/below" =>
    pure ((← session.apply "clamp" (.clamp (s := [n]) .below .frozen .interior)
      (x, c 0, ())).1, #[x])
  | "clamp/above" =>
    pure ((← session.apply "clamp" (.clamp (s := [n]) .above .frozen .closed)
      (x, c 1.5, ())).1, #[x])
  | "clamp/tensor" =>
    let lo ← leaf 0
    let hi ← leaf 7
    pure ((← session.apply "clamp" (.clamp (s := [n]) .both .tensor .closed) (x, lo, hi, ())).1,
      #[x, lo, hi])
  | "clamp/tensor.interior" =>
    let lo ← leaf 3
    let hi ← leaf 0
    pure ((← session.apply "clamp" (.clamp (s := [n]) .both .tensor .interior)
      (x, lo, hi, ())).1, #[x, lo, hi])
  | "clamp/tensor.below" =>
    let b ← leaf 0
    pure ((← session.apply "clamp" (.clamp (s := [n]) .below .tensor .closed) (x, b, ())).1,
      #[x, b])
  | "clamp/tensor.above" =>
    let b ← leaf 5
    pure ((← session.apply "clamp" (.clamp (s := [n]) .above .tensor .interior) (x, b, ())).1,
      #[x, b])
  -- PyTorch 2.14's rule: ties with the lower bound (`lo = x`), then with the upper one (`hi = x`),
  -- where each tied operand receives half, and NaNs and `lo > hi` among the rotations.
  | "clamp/split" =>
    pure ((← session.apply "clamp" (.clamp (s := [n]) .both .frozen .split)
      (x, c (-0.75), c 1.5, ())).1, #[x])
  | "clamp/tensor.split" =>
    let lo ← leaf 0
    let hi ← leaf 7
    pure ((← session.apply "clamp" (.clamp (s := [n]) .both .tensor .split) (x, lo, hi, ())).1,
      #[x, lo, hi])
  | "clamp/tensor.split.upper" =>
    let lo ← leaf 3
    let hi ← leaf 0
    pure ((← session.apply "clamp" (.clamp (s := [n]) .both .tensor .split) (x, lo, hi, ())).1,
      #[x, lo, hi])
  | "clamp/tensor.below.split" =>
    let b ← leaf 0
    pure ((← session.apply "clamp" (.clamp (s := [n]) .below .tensor .split) (x, b, ())).1,
      #[x, b])
  | "clamp/tensor.above.split" =>
    let b ← leaf 5
    pure ((← session.apply "clamp" (.clamp (s := [n]) .above .tensor .split) (x, b, ())).1,
      #[x, b])
  | other => throw <| IO.userError s!"generated: no recording of {other}"

/-- The value and the input gradients, as binary64, of the operator labeled `label` on `session`
at the seed `seeds`. -/
def observe (ofFloat : Float → α) (toFloat : α → Float) (session : Session α) (label : String) :
    IO (Array (Array Float)) := do
  let flat {s : Shape} (t : Tensor α s) : Array Float :=
    TorchLean.Tensor.foldl (fun out v => out.push (toFloat v)) #[] t
  session.resetTape
  try
    let (out, inputs) ← record ofFloat session label
    let grads ← session.backwardDenseAll out (tensorOf ofFloat seeds)
    let mut observed := #[flat (← session.getValue out)]
    for input in inputs do
      observed := observed.push (flat (← Session.grad grads input))
    pure observed
  finally
    session.resetTape

/-- At the scalar `α`, named `dtype`: every operator of `cases` selects its generated capsule on a
CUDA session rejecting its LibTorch capsule, and on one rejecting nothing where LibTorch has none;
its value and gradients there have the CPU session's bits, or for ELU and softplus agree within
`relative`; with both capsules rejected, the selection fails and names both rejections. Compiled
once over the scalar, as `record` is. -/
@[noinline, nospecialize]
def checkAt (dtype : String) (ofFloat : Float → α) (toFloat : α → Float) (relative : Float) :
    IO Unit := do
  let native := (cases.filterMap fun (_, operator) => libTorchCapsule? operator).toArray
  let cpu ← Session.create (α := α) { backend := .maintained .cpu }
  let cuda ← Session.create (α := α) { backend := .maintained .cuda, refused := native.map refusal }
  let plain ← Session.create (α := α) { backend := .maintained .cuda }
  for (label, ⟨_, _, op⟩) in cases do
    let generated := s!"generated.{(label.splitOn "/").head!}"
    let selected := (← cuda.selectedCapsule op).name
    expect s!"{dtype} {label}: selected {selected}, not {generated}" (selected == generated)
    if (LibTorch.OpKernel.ofOp op).isNone then
      let selected := (← plain.selectedCapsule op).name
      expect s!"{dtype} {label} without a LibTorch entry: selected {selected}"
        (selected == generated)
    let want ← observe ofFloat toFloat cpu label
    let got ← observe ofFloat toFloat cuda label
    let agree (a b : Float) :=
      isBitwiseEqual #[a] #[b] (anyNaN := true) ||
        (label == "elu" || label == "softplus") &&
          isClose a b (absolute := 0) (relative := relative)
    for (part, (w, g)) in (#["value", "gradient 0", "gradient 1", "gradient 2"].zip
        (want.zip got)) do
      expect s!"{dtype} {label} {part} on CUDA {g} differs from the CPU's {w}"
        (w.size == g.size && (w.zip g).all fun (a, b) => agree a b)
    let both ← Session.create (α := α)
      { backend := .maintained .cuda, refused := (native.push generated).map refusal }
    refuses s!"{dtype} {label} with both capsules refused" s!"`{generated}` is refused"
      (both.selectedCapsule op)
    if let some capsule := libTorchCapsule? ⟨_, _, op⟩ then
      refuses s!"{dtype} {label} with both capsules refused" s!"`{capsule}` is refused"
        (both.selectedCapsule op)

end Recording

/-! ## Admission -/

/-- The cross-entropy operator, whose LibTorch capsule the session below rejects. -/
def crossEntropy : Op [.value [2, 3], .value [2, 3]] [.value .scalar] :=
  Op.crossEntropy (s := [2, 3]) ⟨1, by decide⟩ .mean .logits

/-- `Backend.Admission`'s recorded runs, its rule for an unrecorded release, the linked backend's
admission, and a session on this device that rejects cross-entropy's LibTorch capsule. -/
def checkAdmission : IO Unit := do
  let hip := Backend.Admission.refusals "HIP 7.2" "2.13.0"
  expect "cross-entropy's LibTorch capsule is not libtorch.cross_entropy"
    (libTorchCapsule? ⟨_, _, crossEntropy⟩ == some "libtorch.cross_entropy")
  expect s!"HIP 7.2 with torch 2.13.0 refuses {repr hip}"
    hip.isEmpty
  expect "CUDA 13.0 with torch 2.13.0 refuses a capsule"
    (Backend.Admission.refusals "CUDA 13.0" "2.13.0").isEmpty
  expect "an unrecorded HIP release does not take HIP 7.2's refusals"
    (Backend.Admission.refusals "HIP 7.3" "2.14.0" == hip)
  let platform ← LibTorch.platform
  let torch ← LibTorch.version
  expect s!"{platform} with torch {torch} is not admitted by its refusals"
    ((← Backend.Admission.current) == Backend.Admission.refusals platform torch)
  let refusal : Backend.Refusal :=
    { capsule := "libtorch.cross_entropy", reason := "check `numerics` failed" }
  let session ← Session.create (α := Float) { backend := .maintained .cuda, refused := #[refusal] }
  refuses "cross-entropy with its LibTorch capsule refused" "check `numerics`"
    (session.selectedCapsule crossEntropy)

/-- The reciprocal's kernel at a shape of `2 ^ 64 + 1` elements on an input of one element. -/
def run.checkCount : IO Unit := do
  let x ← LibTorch.Buffer.fullIO 1 2 .float64
  refuses "the reciprocal's kernel at 2 ^ 64 + 1 elements" "element count"
    (IO.ofExcept (LibTorch.Generated.reciprocal.run [2 ^ 64 + 1] "reciprocal" #[x]))

/-! ## Coverage -/

/-- The pointwise operators of the op table outside `IR.Pointwise.entries` at the shape `s`: the
activations and the others whose operands and result have one shape. -/
def others (s : Shape) : List IR.Operator :=
  [ ⟨_, _, Op.relu (s := s)⟩, ⟨_, _, Op.sigmoid (s := s)⟩, ⟨_, _, Op.tanh (s := s)⟩,
    ⟨_, _, Op.exp (s := s)⟩, ⟨_, _, Op.abs (s := s)⟩, ⟨_, _, Op.sin (s := s)⟩,
    ⟨_, _, Op.cos (s := s)⟩, ⟨_, _, Op.log (s := s)⟩, ⟨_, _, Op.softplus (s := s)⟩,
    ⟨_, _, Op.softplus (s := s) .linear⟩, ⟨_, _, Op.silu (s := s)⟩,
    ⟨_, _, Op.sqrt (s := s) .unclamped⟩, ⟨_, _, Op.sqrt (s := s) .clampNegative⟩,
    ⟨_, _, Op.sub (s := s)⟩,
    ⟨_, _, Op.reciprocal (s := s)⟩, ⟨_, _, Op.safeLogSoftplus (s := s)⟩,
    ⟨_, _, Op.clamp (s := s)⟩, ⟨_, _, Op.scale (s := s)⟩, ⟨_, _, Op.elu (s := s)⟩,
    ⟨_, _, Op.leakyReLU (s := s)⟩, ⟨_, _, Op.nanToNum (s := s)⟩, ⟨_, _, Op.addcmul (s := s)⟩,
    ⟨_, _, Op.addcdiv (s := s)⟩, ⟨_, _, Op.mulDiv (s := s)⟩, ⟨_, _, Op.safeInv (s := s)⟩,
    ⟨_, _, Op.smoothAbs (s := s)⟩, ⟨_, _, Op.safeDiv (s := s)⟩, ⟨_, _, Op.fma (s := s)⟩,
    ⟨_, _, Op.binaryCrossEntropyWithLogits (s := s)⟩ ]

/-- The pointwise operators at the shape `[2]` with a value result, which a session records: the
registered operators of every entry's fragment at the scalar, and `others`. The comparisons, NaN
tests and logical operators read host tensors into host Booleans and record no node. -/
def operators : List IR.Operator :=
  ((IR.Pointwise.entries.flatMap fun e => ((e.atScalar [2]).getD []).map (·.1)) ++
    others [2]).filter fun ⟨_, outs, _⟩ => outs.any (·.kind == .value)

/-- Why the kernel language cannot express a rule's scalar function. -/
def transcendental : String := "a transcendental function"
/-- Why the kernel language cannot express a rule's scalar function. -/
def squareRoot : String := "a square root"
/-- Why the kernel language cannot express a rule's scalar function. -/
def rounding : String := "a rounding to an integer"
/-- Why the kernel language cannot express a rule's scalar function. -/
def nanTest : String := "a NaN test or a sign bit"

/-- The pointwise operators without a CUDA entry, by tag, each with the reason the kernel language
cannot express its rule's scalar function. (`erf`, both GELUs and `pow` have LibTorch entries.) -/
def uncovered : List (String × String) :=
  [("rsqrt", squareRoot), ("div", rounding), ("floor", rounding), ("ceil", rounding),
    ("round", rounding), ("trunc", rounding), ("frac", rounding), ("exp2", transcendental),
    ("expm1", transcendental), ("log2", transcendental), ("log10", transcendental),
    ("log1p", transcendental), ("tan", transcendental), ("asin", transcendental),
    ("acos", transcendental), ("atan", transcendental), ("asinh", transcendental),
    ("acosh", transcendental), ("atanh", transcendental), ("fmod", rounding),
    ("remainder", rounding), ("atan2", transcendental), ("hypot", squareRoot),
    ("copysign", nanTest), ("fmax", nanTest), ("fmin", nanTest), ("smoothAbs", squareRoot)]

/-- The tags of the operators of `operators` with neither a LibTorch entry nor a generated one. -/
def missing : List String :=
  (operators.filterMap fun ⟨_, _, op⟩ =>
    if (LibTorch.OpKernel.ofOp op).isSome || (LibTorch.OpKernel.generated op).isSome then none
    else some op.tag).eraseDups

/-- The pointwise operators without a CUDA entry are those of `uncovered`. -/
def checkCoverage : IO Unit := do
  let listed := uncovered.map (·.1)
  expect s!"the pointwise operators without a CUDA entry are {missing}, not those of `uncovered`"
    (missing.length == listed.length && missing.all listed.contains)

/-- The checks, at binary64 and at binary32. -/
def run : IO Unit := do
  checkCoverage
  checkAdmission
  run.checkCount
  checkAt (α := Float) "binary64" id id 1e-15
  checkAt (α := Float32) "binary32" Float.toFloat32 Float32.toFloat 1e-6

end TorchLeanTest.CUDA.Generated
