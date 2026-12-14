/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Harness
public import TorchLean.NN.IR.Pointwise
public import TorchLean.NN.IR.Artifact
public import TorchLean.NN.IR.Table
public import TorchLean.Verify.Capture
public meta import TorchLean.NN.IR.Pointwise
public meta import TorchLean.Verify.Capture

/-!
# Pointwise operator execution

Each case is a capture document whose typed artifact (`TorchLean.IR.Artifact`) holds one pointwise
operator, its arguments as exact bit patterns, and the expected result bit patterns. The operator is
built from its form at the operands' element type (`IR.Pointwise.Entry.form?`) or from a registered
operator. The expected results are those eager PyTorch 2.13 returns on CPU for the same arguments,
except where a case states another source (the zero `remainder`, Python's `%`, the tanh GELU, at
TorchLean's constants, and `erf`, the correctly rounded words of 200-digit mpmath).
`TorchLean.Capture.check` loads, type checks and executes the document with the CPU reference
interpreter. A NaN result needs only to be a NaN: the sign and payload of a NaN produced by an
invalid operation are implementation choices, and `compare` lets two NaNs agree for the same reason.

A result also passes where `deviations` lists TorchLean's bit pattern at that position, for the
cases where TorchLean follows IEEE 754 and PyTorch does not. Flooring division gives `-∞` at
`(-∞, 2)`, the floor of the quotient `-∞`, where PyTorch gives a NaN. Truncating division gives `9`
at `(1, 0.1)`, the exact quotient `9.99999985` truncated, where PyTorch truncates the rounded
quotient `10`. `clamp_min` and `clamp_max` are IEEE 754's maximum and minimum, so `clamp_min(-0, 0)`
is `+0` and `clamp_max(0, -0)` is `-0`, where PyTorch keeps the operand.

Integer cases follow PyTorch's integer kernels, including `add`, `sub`, `mul`, `neg` and `pow`
modulo `2 ^ width` and `maximum`, `minimum`, `clamp_min`, `clamp_max`, `div` and `remainder` in the
signed or unsigned order. Conversions of integers and binary64 to bfloat16 and binary16 run as two
casts through binary32, which produce the same bits as PyTorch's `Tensor.to` and XLA's
`convert_element_type`.

The comparison cases check that a mismatch with a reference from eager JAX or `jax.jit` 0.11.2 on
CPU fails. The failure report lists XLA's documented behaviours in `consistent_with` if and only if
re-running the program with XLA's CPU arithmetic reproduces the reference bits. It lists none for a
program with swapped operands (the kind of program an importer bug would produce), or for a
`jax.jit` reference that the IR, evaluated primitive by primitive, does not reproduce. As in the
JAX importer, these documents record the XLA computation each step is compiled in. The emulated
program is queried only for outputs that its step has (`XLA.Emulation.output?`): a broadcast has
one output, so it has no second one.

`runTemplates` checks the op table's templates (`IR.Pointwise.Template`) in the form the captures
use. For each entry at six element types, and with the operand shape set to `[]`, `[0]`, `[2, 3]`
and `[1, 0, 4]` (as `_shaped` in `python/torchlean/_artifact.py` sets it), the table's steps must
be the records of the entry's form at that shape.
-/

@[expose] public section

namespace TorchLeanTest.IR.Pointwise
open TorchLean

open Lean

/-! ## Typed artifacts -/

/-- A step of a test artifact: the program step, the scalar type of its value, frozen and detached
ports, and the bit patterns of a constant. -/
structure Step where
  /-- The program step. -/
  node : IR.Program.Step
  /-- The scalar of its value, frozen and detached ports, where it has one. -/
  dtype : IR.DType := .float32
  /-- The bit patterns of a constant. -/
  words : Option (List Nat) := none

/-- The artifact that runs `steps` in order and returns the first output of the last one, each
step's scalar recorded where the step has a value, frozen or detached port. -/
def artifact (steps : List Step) : IR.Artifact :=
  { nodes := (steps.map fun step => ({
        typed.step := step.node
        typed.scalar := if step.node.ports.any (·.kind.isScalar) then some step.dtype else none
        words := step.words.map List.toArray } : IR.Artifact.Step)).toArray
    outputs := #[⟨steps.length - 1, 0⟩] }

/-- A rank-one tensor of element type `d` in the capture document's encoding. -/
def tensorJson (d : IR.DType) (words : List Nat) : Json :=
  Json.mkObj [("dtype", toJson d), ("shape", toJson [words.length]), ("bits", toJson words)]

/-- The capture document of the artifact of `steps` with `arguments`, each of element type `d`. -/
def document (steps : List Step) (d : IR.DType) (arguments : List (List Nat)) : Json :=
  Json.mkObj [("artifact", (artifact steps).toJson),
    ("arguments", Json.arr (arguments.map (tensorJson d)).toArray)]

/-- The type of a value of element type `d` at the shape `s` (`Program.PortType.ofDType?`). -/
def typed (d : IR.DType) (s : Shape) : Except String IR.Program.PortType :=
  match IR.Program.PortType.ofDType? d s with
  | some t => pure t
  | none => throw s!"pointwise: {d} has no port"

/-- The steps reading arguments `0` to `count - 1`, each of element type `d` at the shape `s`. -/
def inputs (d : IR.DType) (s : Shape) (count : Nat) : Except String (List Step) := do
  let t ← typed d s
  pure ((List.range count).map fun k => ({ node := .node (.input k t.port), dtype := d } : Step))

/-- The entry of the op table that `Entry.describe` writes as `spelling`, such as
`div(rounding_mode=floor)` (`IR.Pointwise.entries`). -/
def entry (spelling : String) : Except String IR.Pointwise.Entry :=
  match IR.Pointwise.entries.find? (·.describe == spelling) with
  | some op => pure op
  | none => throw s!"pointwise: no entry of the op table is {spelling}"

/-- The document of the pointwise operator `spelling` (`entry`) on rank-one operands of element
type `d` holding `arguments`, its result at `d`: the steps of its form
(`IR.Pointwise.Entry.form?`). -/
def formDocument (spelling : String) (d : IR.DType) (arguments : List (List Nat)) :
    Except String Json := do
  let op ← entry spelling
  let s := [(arguments.headD []).length]
  let count := arguments.length
  let some (f, e) := op.form? d d s
    | throw s!"pointwise: {spelling} has no form at {d}"
  if IR.Pointwise.Fragment.isZeroOperandUsed f then
    throw s!"pointwise: the form of {spelling} reads the zero tensor"
  let operands := (List.range count).map fun k => (⟨k, 0⟩ : IR.Ref)
  let some nodes := IR.Pointwise.Fragment.nodes f operands ⟨count, 0⟩ count
    | throw s!"pointwise: {spelling} reads more than {count} operands"
  let steps := nodes.map fun n => ({ node := .node n, dtype := e } : Step)
  pure (document ((← inputs d s count) ++ steps) d arguments)

/-- The document of the registered operator `o s` on rank-one operands of element type `d`
holding `arguments`, at the shape `s` of the operands. -/
def operatorDocument (o : Shape → IR.Operator) (d : IR.DType)
    (arguments : List (List Nat)) : Except String Json := do
  let s := [(arguments.headD []).length]
  let refs := (List.range arguments.length).map fun k => (⟨k, 0⟩ : IR.Ref)
  let step : Step := { node := .node (.op (o s) refs.toArray), dtype := d }
  pure (document ((← inputs d s arguments.length) ++ [step]) d arguments)

/-- Run the type and execution checks on a document. -/
def checkDocument (document : Json) : Json :=
  Capture.check document #["types", "execute"]

/-- The status and message of each requested check, for failure reports. -/
def summary (report : Json) : String :=
  (report.getObjValD "checks").compress

/-- A result where TorchLean departs from the oracle: TorchLean's bit pattern at one position of a
case's result, with the reason. -/
structure Deviation where
  /-- The case. -/
  name : String
  /-- The position in the result. -/
  position : Nat
  /-- TorchLean's bit pattern at that position. -/
  word : Nat
  /-- Why TorchLean's result differs from the oracle's. -/
  reason : String

/-- The results where TorchLean departs from eager PyTorch 2.13. -/
def deviations : List Deviation :=
  [ { name := "div floor", position := 11, word := 4286578688
      reason := "the quotient -∞ / 2 is -∞ and IEEE 754's floor of -∞ is -∞, where PyTorch \
        gives a NaN" }
  , { name := "div trunc", position := 13, word := 1091567616
      reason := "the exact quotient 9.99999985 of 1 / 0.1 truncates to 9, where PyTorch \
        truncates the rounded quotient 10" }
  , { name := "clamp_min at 0", position := 0, word := 0
      reason := "IEEE 754's maximum of -0 and +0 is +0, where PyTorch keeps the operand -0" }
  , { name := "clamp_max at -0", position := 1, word := 2147483648
      reason := "IEEE 754's minimum of +0 and -0 is -0, where PyTorch keeps the operand +0" } ]

-- `clamp_min` and `clamp_max` at the scalar are `Op.clamp` at the one bound below and above, and
-- `clamp` at both, at each tie rule: closed ties without a keyword, interior and split ties at
-- `ties = interior` and `ties = split`, whose gradients `TorchLeanTest.OpTable` checks.
#guard [("clamp_min", Op.ClampBounds.below), ("clamp_max", .above), ("clamp", .both)].all
  fun (name, bounds) => Tensor.ClampTies.all.all fun ties =>
    ((IR.Pointwise.entries.find? fun op =>
        op.name == name && op.keyword == IR.Pointwise.Entry.tiesKeyword ties).bind
        (·.atScalar [2])).map (·.map fun (o, _) => Op.encode o) ==
      some [Op.encode ⟨_, _, Op.clamp (s := [2]) bounds .tensor ties⟩]
#guard [("ties", "interior"), ("ties", "split")].all fun keyword =>
  (IR.Pointwise.entries.filter fun op => op.keyword == some keyword).length == 3

/-- Whether TorchLean's `word` at `position` of case `name` passes against the oracle's `wanted`:
the bit patterns are equal, both are binary32 NaNs when `floating`, or `deviations` lists `word`
there. -/
def isAccepted (name : String) (floating : Bool) (position word wanted : Nat) : Bool :=
  Capture.isWordMatch (!floating) .float32 word wanted ||
    deviations.any fun d => d.name == name && d.position == position && d.word == word

/-- Require the document to load, type check and execute, and each entry of its first result to
pass against `expected` (`isAccepted`), reporting each listed deviation that occurs. -/
def expectWords (name : String) (document : Except String Json) (expected : List Nat)
    (floating : Bool := true) : IO Unit := do
  let document ← IO.ofExcept (document.mapError fun e => s!"pointwise {name}: {e}")
  let report := checkDocument document
  unless report.getObjValD "ok" == .bool true do
    throw <| IO.userError s!"pointwise {name}: checks failed: {summary report}"
  let outputs ← IO.ofExcept ((report.getObjValD "outputs").getArr?)
  let some output := outputs[0]?
    | throw <| IO.userError s!"pointwise {name}: no output"
  let actual ← IO.ofExcept (fromJson? (α := List Nat) (output.getObjValD "bits"))
  unless actual.length == expected.length do
    throw <| IO.userError s!"pointwise {name}: {actual.length} results, expected {expected.length}"
  for (position, word, wanted) in (List.range actual.length).zip (actual.zip expected) do
    unless isAccepted name floating position word wanted do
      throw <| IO.userError s!"pointwise {name}: got words {actual}, expected {expected}"
  let shown := deviations.filter fun d => d.name == name && actual[d.position]? == some d.word
  let notes := shown.map fun d => s!" (TorchLean's word at {d.position}: {d.reason})"
  IO.println s!"  pointwise {name}: ok{String.join notes}"

/-! ## Binary32 cases, from eager PyTorch except where a case says otherwise -/

/-- Dividends: `1, -1, 0, -0, 5, -5, 1, 7, -7, 0.5, -0.5, -∞, 1e30, 1`. -/
def dividends : List Nat :=
  [1065353216, 3212836864, 0, 2147483648, 1084227584, 3231711232, 1065353216, 1088421888,
    3235905536, 1056964608, 3204448256, 4286578688, 1900671690, 1065353216]

/-- Divisors: `0, 0, 0, 5, ∞, ∞, -∞, 2, 2, 1, 1, 2, 3e-10, 0.1`. -/
def divisors : List Nat :=
  [0, 0, 0, 1084227584, 2139095040, 2139095040, 4286578688, 1073741824, 1073741824,
    1065353216, 1065353216, 1073741824, 799337791, 1036831949]

/-- `torch.div` with each rounding mode on `dividends` and `divisors`. -/
def divisionCases : List (String × String × List Nat) :=
  [ ("div", "div",
      [2139095040, 4286578688, 4290772992, 2147483648, 0, 2147483648, 2147483648, 1080033280,
        3227516928, 1056964608, 3204448256, 4286578688, 2139095040, 1092616192])
  , ("div trunc", "div(rounding_mode=trunc)",
      [2139095040, 4286578688, 4290772992, 2147483648, 0, 2147483648, 2147483648, 1077936128,
        3225419776, 0, 2147483648, 4286578688, 2139095040, 1092616192])
  , ("div floor", "div(rounding_mode=floor)",
      [2139095040, 4286578688, 4290772992, 2147483648, 0, 3212836864, 3212836864, 1077936128,
        3229614080, 0, 3212836864, 4290772992, 2139095040, 1091567616]) ]

/-- Run the binary32 cases. -/
def runBinary32 : IO Unit := do
  for (name, op, expected) in divisionCases do
    expectWords name (formDocument op .float32 [dividends, divisors]) expected
  expectWords "neg" (formDocument "neg" .float32
      [[2143289344, 2147483648, 0, 1065353216, 4286578688, 1080033280]])
    [4290772992, 0, 2147483648, 3212836864, 2139095040, 3227516928]
  expectWords "rsqrt" (formDocument "rsqrt" .float32
      [[0, 2147483648, 3212836864, 2139095040, 1082130432, 1048576000, 2143289344]])
    [2139095040, 4286578688, 4290772992, 0, 1056964608, 1073741824, 2143289344]
  -- Bases `nan, 1, -8, 0, -0, -1, 2, -2, 0, -0, ∞, -∞, 3` and exponents
  -- `0, nan, 1/3, -1, -1, ∞, 10, 3, 0, 3, -2, 3, 2`.
  expectWords "pow" (formDocument "pow" .float32
      [[2143289344, 1065353216, 3238002688, 0, 2147483648, 3212836864, 1073741824, 3221225472,
          0, 2147483648, 2139095040, 4286578688, 1077936128],
        [0, 2143289344, 1051372203, 3212836864, 3212836864, 2139095040, 1092616192, 1077936128,
          0, 1077936128, 3221225472, 1077936128, 1073741824]])
    [1065353216, 1065353216, 4290772992, 2139095040, 4286578688, 1065353216, 1149239296,
      3238002688, 1065353216, 2147483648, 0, 4286578688, 1091567616]
  -- The expected GELU words are PyTorch's DEFAULT order with the constants `√(2 / π)` computed in
  -- binary32 and `0.044715` rounded once, each operation rounded in binary32 and `tanh` rounded to
  -- nearest from a 60-digit value (a numerical check, not a proved enclosure). With PyTorch's `β`,
  -- `√(2 / π)` rounded once, and the C library's `tanhf` the same order returns PyTorch's words. At
  -- these inputs `x * sigmoid (2 u)` rounds differently from `x / 2 * (1 + tanh u)` in all but two
  -- places.
  expectWords "gelu tanh in PyTorch's order" (formDocument "gelu(approximate=tanh)" .float32
      [[3205634036, 1075102217, 3221921991, 1071658933, 1067053738, 3207754005, 3219949296,
          1061655685, 3224078953]])
    [3190164966, 1075005690, 3171251813, 1071071604, 1065896304, 3190647840, 3178540319,
      1058805492, 3155804127]
  -- Inputs where the result depends on rounding `κ x³` and `x + κ x³` separately, as PyTorch's
  -- loops do at the DEFAULT capability level. At the AVX2 and AVX-512 levels they fuse the sum,
  -- which gives other words at every one of these inputs.
  expectWords "gelu tanh with the unfused inner sum" (formDocument "gelu(approximate=tanh)" .float32
      [[3213029748, 1073400980, 3218028668, 3217515369, 1070121126, 3222688349]])
    [3189807640, 1072990025, 3182375635, 3183391933, 1069351183, 3165793976]
  -- `clamp_min` and `clamp_max` with the bounds `0`, `-0` and NaN at `-0, 0, NaN, -∞, -1, 1, ∞`:
  -- eager PyTorch keeps the operand at a tie of zeros and returns a NaN for a NaN bound.
  let clampInputs := [2147483648, 0, 2143289344, 4286578688, 3212836864, 1065353216, 2139095040]
  expectWords "clamp_min at 0" (formDocument "clamp_min" .float32 [clampInputs, List.replicate 7 0])
    [2147483648, 0, 2143289344, 0, 0, 1065353216, 2139095040]
  expectWords "clamp_min at -0"
    (formDocument "clamp_min" .float32 [clampInputs, List.replicate 7 2147483648])
    [2147483648, 0, 2143289344, 2147483648, 2147483648, 1065353216, 2139095040]
  expectWords "clamp_min at NaN"
    (formDocument "clamp_min" .float32 [clampInputs, List.replicate 7 2143289344])
    (List.replicate 7 2143289344)
  expectWords "clamp_max at 0" (formDocument "clamp_max" .float32 [clampInputs, List.replicate 7 0])
    [2147483648, 0, 2143289344, 4286578688, 3212836864, 0, 0]
  expectWords "clamp_max at -0"
    (formDocument "clamp_max" .float32 [clampInputs, List.replicate 7 2147483648])
    [2147483648, 0, 2143289344, 4286578688, 3212836864, 2147483648, 2147483648]
  expectWords "clamp_max at NaN"
    (formDocument "clamp_max" .float32 [clampInputs, List.replicate 7 2143289344])
    (List.replicate 7 2143289344)
  -- Python's `%` on `dividends` and `divisors`, as `numpy.remainder` computes it in binary32:
  -- `fmod`, then the divisor added where the remainder is nonzero with the other sign, so
  -- `-5 % ∞` is `∞`, and a zero result with the divisor's sign, so `-0 % 5` is `+0`.
  expectWords "remainder" (formDocument "remainder" .float32 [dividends, divisors])
    [4290772992, 4290772992, 4290772992, 0, 1084227584, 2139095040, 4286578688,
      1065353216, 1065353216, 1056964608, 1056964608, 4290772992, 797290482, 1036831947]
  -- `erf` is FloatLib's `Model.erf` to nearest even, here the correctly rounded words of 200-digit
  -- mpmath, which PyTorch 2.13 also returns at these inputs: `erf` at `0, -0, 0.5, 1, -1, 3, 1e-30,
  -- 0.1, -2.5, 4, 10, ∞, -∞`.
  expectWords "erf" (formDocument "erf" .float32
      [[0, 2147483648, 1056964608, 1065353216, 3212836864, 1077936128, 228737632, 1036831949,
          3223322624, 1082130432, 1092616192, 2139095040, 4286578688]])
    [0, 2147483648, 1057308539, 1062714173, 3210197821, 1065352845, 230102793, 1038504693,
      3212830036, 1065353216, 1065353216, 1065353216, 3212836864]
  -- The inverse trigonometric functions are rounded correctly, and PyTorch returns the same words
  -- at these inputs. `atan` at `0, -0, 1, -1, ∞, -∞, NaN, 0.5, -0.5, 1e-30, 3e38, 7`:
  expectWords "atan" (formDocument "atan" .float32
      [[0, 2147483648, 1065353216, 3212836864, 2139095040, 4286578688, 2143289344, 1056964608,
          3204448256, 228737632, 2137108966, 1088421888]])
    [0, 2147483648, 1061752795, 3209236443, 1070141403, 3217625051, 2143289344, 1055744824,
      3203228472, 228737632, 1070141403, 1068951084]
  -- `asin` and `acos` at `0, -0, 1, -1, 0.5, -0.5, 2, -∞, NaN, 1e-30, 0.9999999, 0.3`:
  let unitInputs := [0, 2147483648, 1065353216, 3212836864, 1056964608, 3204448256, 1073741824,
    4286578688, 2143289344, 228737632, 1065353214, 1050253722]
  expectWords "asin" (formDocument "asin" .float32 [unitInputs])
    [0, 2147483648, 1070141403, 3217625051, 1057360530, 3204844178, 2143289344, 2143289344,
      2143289344, 228737632, 1070137307, 1050411181]
  expectWords "acos" (formDocument "acos" .float32 [unitInputs])
    [1070141403, 1070141403, 0, 1078530011, 1065749138, 1074137746, 2143289344, 2143289344,
      2143289344, 1070141403, 973078528, 1067585455]
  -- `atan2 y x` at `(0, 0), (-0, -0), (0, -0), (-0, -1), (1, -1), (-1, 1), (∞, ∞), (-∞, -∞),
  -- (∞, 2), (1, ∞), (1, -∞), (NaN, 1), (0, -5), (3, 4), (-0, 0), (∞, -∞), (-∞, ∞), (1, NaN),
  -- (-1, -∞), (-0, 1), (-∞, -2), (5, -0)`: the Annex F values at signed zeros, infinities and
  -- NaN.
  expectWords "atan2" (formDocument "atan2" .float32
      [[0, 2147483648, 0, 2147483648, 1065353216, 3212836864, 2139095040, 4286578688, 2139095040,
          1065353216, 1065353216, 2143289344, 0, 1077936128, 2147483648, 2139095040, 4286578688,
          1065353216, 3212836864, 2147483648, 4286578688, 1084227584],
        [0, 2147483648, 2147483648, 3212836864, 3212836864, 1065353216, 2139095040, 4286578688,
          1073741824, 2139095040, 4286578688, 1065353216, 3231711232, 1082130432, 0, 4286578688,
          2139095040, 2143289344, 4286578688, 1065353216, 3221225472, 2147483648]])
    [0, 3226013659, 1078530011, 3226013659, 1075235812, 3209236443, 1061752795, 3222719460,
      1070141403, 0, 1078530011, 2143289344, 1078530011, 1059372157, 2147483648, 1075235812,
      3209236443, 2143289344, 3226013659, 2147483648, 3217625051, 1070141403]

/-! ## Integer cases -/

/-- Two's-complement word of a signed 32-bit integer. -/
def word32 (value : Int) : Nat :=
  (value % 2 ^ 32).toNat

/-- Run the integer cases, including the most negative value. -/
def runInteger : IO Unit := do
  let int8 : IR.DType := .integer true (some 8)
  let int32 : IR.DType := .integer true (some 32)
  let uint8 : IR.DType := .integer false (some 8)
  let a := [7, -7, 7, -7].map word32
  let b := [2, 2, -2, -2].map word32
  expectWords "int32 div trunc" (formDocument "div(rounding_mode=trunc)" int32 [a, b])
    ([3, -3, -3, 3].map word32) (floating := false)
  expectWords "int32 div floor" (formDocument "div(rounding_mode=floor)" int32 [a, b])
    ([3, -4, -4, 3].map word32) (floating := false)
  expectWords "int32 neg" (formDocument "neg" int32 [[-2147483648, 5, 0].map word32])
    ([-2147483648, -5, 0].map word32) (floating := false)
  expectWords "int32 pow" (formDocument "pow" int32
      [[3, -2, 2, 0, 1, -1, -1, 5].map word32, [5, 3, 31, -1, -1, -1, -2, 0].map word32])
    ([243, -8, -2147483648, 0, 1, -1, 1, 1].map word32) (floating := false)
  expectWords "int8 pow wraps" (formDocument "pow" int8 [[3], [5]]) [243] (floating := false)
  expectWords "int32 clamp_min" (formDocument "clamp_min" int32
      [[-5, 0, 7, -2147483648].map word32, [0, 0, 0, -1].map word32])
    ([0, 0, 7, -1].map word32) (floating := false)
  expectWords "int32 clamp_max" (formDocument "clamp_max" int32
      [[-5, 0, 7, -2147483648].map word32, [0, 0, 0, -1].map word32])
    ([-5, 0, 0, -2147483648].map word32) (floating := false)
  let c := [2147483647, -2147483648, 5, -3].map word32
  let d := [1, 1, -7, 4].map word32
  expectWords "int32 add wraps"
    (operatorDocument (fun s => ⟨_, _, Op.add (s := s) (.integer true 32)⟩) int32 [c, d])
    ([-2147483648, -2147483647, -2, 1].map word32) (floating := false)
  expectWords "int32 sub wraps"
    (operatorDocument (fun s => ⟨_, _, Op.sub (s := s) (.integer true 32)⟩) int32 [c, d])
    ([2147483646, 2147483647, 12, -7].map word32) (floating := false)
  expectWords "int8 mul wraps"
    (operatorDocument (fun s => ⟨_, _, Op.mul (s := s) (.integer true 8)⟩) int8
      [[100, 255, 16], [3, 255, 16]])
    [44, 1, 0] (floating := false)
  expectWords "int32 maximum"
    (operatorDocument (fun s => ⟨_, _, Op.maximum (s := s) (.integer true 32)⟩) int32 [c, d])
    ([2147483647, 1, 5, 4].map word32) (floating := false)
  expectWords "int32 minimum"
    (operatorDocument (fun s => ⟨_, _, Op.minimum (s := s) (.integer true 32)⟩) int32 [c, d])
    ([1, -2147483648, -7, -3].map word32) (floating := false)
  expectWords "uint8 maximum in the unsigned order"
    (operatorDocument (fun s => ⟨_, _, Op.maximum (s := s) (.integer false 8)⟩) uint8
      [[255, 0, 128], [1, 1, 127]])
    [255, 1, 128] (floating := false)
  -- Operands at or above `2 ^ (width - 1)` read as unsigned values.
  let p := [200, 255, 128]
  let q := [3, 7, 3]
  let unsignedCases : List (String × String × List (List Nat) × List Nat) := [
    ("uint8 div trunc", "div(rounding_mode=trunc)", [p, q], [66, 36, 42]),
    ("uint8 div floor", "div(rounding_mode=floor)", [p, q], [66, 36, 42]),
    ("uint8 remainder", "remainder", [p, q], [2, 3, 2]),
    ("uint8 pow wraps", "pow", [[3, 2, 255], [200, 7, 2]], [161, 128, 1]),
    ("uint8 neg", "neg", [[200, 0, 128]], [56, 0, 128]),
    ("uint8 clamp_min", "clamp_min", [[200, 3], [100, 255]], [200, 255]),
    ("uint8 clamp_max", "clamp_max", [[200, 3], [100, 255]], [100, 3])]
  for (name, op, arguments, expected) in unsignedCases do
    expectWords name (formDocument op uint8 arguments) expected (floating := false)

/-! ## Conversions to bfloat16 and binary16 -/

/-- The document converting rank-one `words` of element type `source` to each element type of
`targets` in turn, each conversion rounding to nearest with ties to even. -/
def castChain (source : IR.DType) (targets : List IR.DType) (words : List Nat) :
    Except String Json := do
  let s := [words.length]
  let casts ← ((List.range targets.length).zip targets).mapM fun (k, target) => do
    let t ← typed target s
    pure ({ node := .cast .nearest ⟨k, 0⟩ t.port, dtype := target } : Step)
  pure (document ((← inputs source s 1) ++ casts) source [words])

/-- Source words with their bfloat16 and binary16 words through binary32. -/
structure ConversionCase where
  /-- Source dtype name, for reports. -/
  name : String
  /-- Source element type. -/
  source : IR.DType
  /-- Source words. -/
  words : List Nat
  /-- Words of two casts through binary32, eager PyTorch's `Tensor.to` results. -/
  bfloat16 : List Nat
  /-- Binary16 words of two casts through binary32. -/
  float16 : List Nat

/--
The sources are int32 `16842753, -16842753, 3, 65519, 65520`, int64
`16842753, 2^40 + 2^32 + 1, -(2^40 + 2^32 + 1), 2^62 + 2^54 + 1` and binary64
`1 + 2^-8 + 2^-30, -(1 + 2^-8 + 2^-30), 1 + 2^-11 + 2^-40, 0.1`. Binary32 rounds `±16842753`,
`±(2^40 + 2^32 + 1)`, `2^62 + 2^54 + 1` and `±(1 + 2^-8 + 2^-30)` to bfloat16 midpoints and
`1 + 2^-11 + 2^-40` to a binary16 midpoint, and each midpoint then rounds to even. `3` is exact and
binary32 holds the integers `65519` and `65520` exactly. `65519` rounds to binary16's largest
finite value `65504`. `65520` is the tie between `65504` and `2^16`, binary16's overflow threshold,
and rounds to infinity.
-/
def conversionCases : List ConversionCase :=
  [ { name := "int32", source := .integer true (some 32),
      words := [16842753, 4278124543, 3, 65519, 65520],
      bfloat16 := [19328, 52096, 16448, 18304, 18304],
      float16 := [31744, 64512, 16896, 31743, 31744] }
  , { name := "int64", source := .integer true (some 64),
      words := [16842753, 1103806595073, 18446742969902956543, 4629700416936869889],
      bfloat16 := [19328, 21376, 54144, 24192],
      float16 := [31744, 31744, 64512, 31744] }
  , { name := "float64", source := .float64,
      words := [4607200010990256128, 13830572047845031936, 4607184617823277056,
        4591870180066957722],
      bfloat16 := [16256, 49024, 16256, 15821],
      float16 := [15364, 48132, 15360, 11878] } ]

/-- Check conversions to bfloat16 and binary16 through binary32. -/
def runConversions : IO Unit := do
  for case in conversionCases do
    for (target, twice) in [(IR.DType.bfloat16, case.bfloat16), (.float16, case.float16)] do
      expectWords s!"{case.name} to {target} through float32"
        (castChain case.source [.float32, target] case.words) twice (floating := false)

/-! ## Sample comparisons -/

/-- Argument `k` of a JAX program, a rank-one tensor of `n` entries of element type `d`. -/
def inputStep (k n : Nat) (d : IR.DType := .float32) : Step :=
  { node := .node (.input k (.value [n])), dtype := d }

/-- A constant of element type `d` at the shape `s` with the words `words`. -/
def const (s : Shape) (words : List Nat) (d : IR.DType := .float32) : Step :=
  { node := .node (.const (.value s)), dtype := d, words := some words }

/-- The registered operator `o` on the first outputs of the steps `refs`, at the scalar `d`. -/
def operation (o : IR.Operator) (refs : List Nat) (d : IR.DType := .float32) : Step :=
  { node := .node (.op o (refs.map fun j => (⟨j, 0⟩ : IR.Ref)).toArray), dtype := d }

/-- The scalar of step `j` broadcast to the shape `[n]`, as the JAX importer writes a scalar
operand of an elementwise primitive. -/
def broadcast (j n : Nat) (d : IR.DType := .float32) : Step :=
  operation ⟨_, _, Op.broadcast (s := []) (t := [n]) _
    (Shape.BroadcastDims.scalar [n])⟩ [j] d

/-- The conversion of step `j`, of shape `[n]`, to the scalar `d`, rounding to nearest with ties to
even. -/
def convert (j n : Nat) (d : IR.DType) : Step :=
  { node := .cast .nearest ⟨j, 0⟩ (.value [n]), dtype := d }

/-- One entry of a document's `declared_types`: node `node`, held at the step output `ref`, of
element type `d` and shape `s`. -/
def declaredJson (node : Nat) (ref : IR.Ref) (d : IR.DType) (s : Shape) : Json :=
  Json.mkObj [("node", toJson node), ("ref", IR.Ref.toJson ref), ("origin", toJson s!"step {node}"),
    ("source", toJson "capture"), ("dtype", toJson d), ("shape", toJson s)]

/-- The `declared_types` of a capture that declares each value at its type in the program: every
step output that has an element type, with that element type and shape (`Program.typeBefore`). -/
def typesOf (a : IR.Artifact) : Json :=
  let p := a.program
  Json.arr <| ((List.range p.nodes.size).flatMap fun i =>
    (List.range ((p.nodes[i]?.map (·.step.outs.length)).getD 0)).filterMap fun o => do
      let t ← p.typeBefore p.nodes.size ⟨i, o⟩
      pure (declaredJson i ⟨i, o⟩ (← t.dtype?) t.port.shape)).toArray

/-- The capture document of a JAX program of `steps` on `arguments`. Its `computation` field
records, for each step, the XLA computation the step is compiled in (`none` where no equation
produced the step), and its `primitive_index` is null at every step. Its `declared_types` declare
each value at its type in the program (`typesOf`). -/
def jaxProgram (steps : List (Step × Option Nat)) (arguments : List Json) : Json :=
  Json.mkObj [("artifact", (artifact (steps.map (·.1))).toJson),
    ("arguments", Json.arr arguments.toArray), ("frontend", "jaxpr"),
    ("declared_types", typesOf (artifact (steps.map (·.1)))),
    ("reference_execution", "eager"), ("jit_computations", Json.arr #[]),
    ("computation", toJson (steps.map (·.2))),
    ("primitive_index", toJson (steps.map fun _ => (none : Option Nat)))]

/-- A JAX document with the reference outputs `reference`, which XLA's CPU backend computed. -/
def withReference (document : Json) (reference : List Json) : Json :=
  (document.setObjVal! "reference_outputs" (Json.arr reference.toArray)).setObjVal!
    "reference_platform" "cpu"

/-- Record a reference computed one primitive at a time, inside nested `jax.jit` calls too. -/
def withEagerReference (document : Json) (reference : List Json) : Json :=
  document.setObjVal! "eager_reference_outputs" (Json.arr reference.toArray)

/-- Record that the reference came from `jax.jit`. -/
def jitted (document : Json) : Json :=
  document.setObjVal! "reference_execution" "jit"

/-- Binary32 `4.11, 8.22, 15.07`. -/
def jaxDividends : List Nat := [1082361119, 1090749727, 1097932472]

/-- Binary32 `1.3, 2.7, 0.9`. -/
def subtrahends3 : List Nat := [1067869798, 1076677837, 1063675494]

/-- Binary32 `0.7, 3.1, 1.9`. -/
def divisors3 : List Nat := [1060320051, 1078355558, 1072902963]

/-- Binary32 division at the shape `[3]`. -/
def division3 : IR.Operator := ⟨_, _, Op.div (s := [3]) .none⟩

/-- `x / 3.0` as the JAX importer writes it, the divisor a broadcast scalar. -/
def constantDivision : Json :=
  jaxProgram [(inputStep 0 3, none), (const [] [1077936128], some 0), (broadcast 1 3, some 0),
      (operation division3 [0, 2], some 0)]
    [tensorJson .float32 jaxDividends]

/-- XLA's products for `constantDivision`, one ulp above each quotient: eager JAX multiplies by
`0.333333343`, the binary32 reciprocal of `3`. -/
def products : List Nat := [1068457002, 1076845610, 1084276518]

/-- `(x - y) / 3.0` with the operands of the subtraction swapped, as an importer bug would write
it. Each element has the wrong sign, which no documented XLA behaviour explains. -/
def swappedDivision : Json :=
  jaxProgram [(inputStep 0 3, none), (inputStep 1 3, none),
      (operation ⟨_, _, Op.sub (s := [3])⟩ [1, 0], some 0),
      (const [] [1077936128], some 1), (broadcast 3 3, some 1),
      (operation division3 [2, 4], some 1)]
    [tensorJson .float32 jaxDividends, tensorJson .float32 subtrahends3]

/-- XLA's `(x - y) / 3.0` for `swappedDivision`'s arguments. -/
def swappedReference : List Nat := [1064290660, 1072399648, 1083647372]

/-- `x / c` for an array `c` of threes that the function closes over. Eager JAX passes `c` to the
division as a runtime array and returns the IEEE quotients, while `jax.jit` folds it and multiplies
by the reciprocal. -/
def closedDivision : Json :=
  jaxProgram [(inputStep 0 3, none), (const [3] [1077936128, 1077936128, 1077936128], none),
      (operation division3 [0, 1], some 0)]
    [tensorJson .float32 jaxDividends]

/-- `(x / y) / z` as two divisions, which `jax.jit` computes as `x / (y * z)`. -/
def quotientOfQuotient : Json :=
  jaxProgram [(inputStep 0 3, none), (inputStep 1 3, none), (inputStep 2 3, none),
      (operation division3 [0, 1], some 0), (operation division3 [3, 2], some 1)]
    [tensorJson .float32 jaxDividends, tensorJson .float32 subtrahends3,
      tensorJson .float32 divisors3]

/-- `jax.jit`'s words for `quotientOfQuotient`, `x / (y * z)`: the last differs from the IEEE
`(x / y) / z` by one ulp. -/
def jitQuotients : List Nat := [1083213577, 1065052550, 1091371392]

/-- `quotientOfQuotient` with the divisors swapped, as an importer bug would write `(x / y) / z`:
`jax.jit` computes both as `x / (y * z)`. -/
def swappedQuotients : Json :=
  jaxProgram [(inputStep 0 3, none), (inputStep 1 3, none), (inputStep 2 3, none),
      (operation division3 [0, 2], some 0), (operation division3 [3, 1], some 1)]
    [tensorJson .float32 jaxDividends, tensorJson .float32 subtrahends3,
      tensorJson .float32 divisors3]

/-- `quotientOfQuotient`'s IEEE `(x / y) / z`, which eager JAX computes primitive by primitive. -/
def ieeeQuotients : List Nat := [1083213577, 1065052550, 1091371391]

/-- Binary16 `x ** 3.0` under `jax.jit`, as the JAX importer writes it: the power in binary32 of
the widened operands, rounded once to binary16. -/
def halfCube : Json :=
  jaxProgram [(inputStep 0 4 .float16, none), (const [] [16896] .float16, none),
      (broadcast 1 4 .float16, none), (convert 0 4 .float32, none), (convert 2 4 .float32, none),
      (operation ⟨_, _, Op.pow (s := [4]) .scalar .live⟩ [3, 4], none),
      (convert 5 4 .float16, none)]
    [tensorJson .float16 [50601, 16932, 16553, 48916]]

/-- Binary32 `1e-20` and `3e-20` squared: the IR's results are the subnormals `1e-40` and
`9e-40`, which XLA's CPU code flushes to zero. -/
def subnormalSquare : Json :=
  jaxProgram [(inputStep 0 2, none), (operation ⟨_, _, Op.mul (s := [2])⟩ [0, 0], some 0)]
    [tensorJson .float32 [507307272, 520989638]]

/-- `x - y` for `x = [1e-40, 1.5]` and `y = [2, 0.25]`, with the operands swapped. XLA flushes the
subnormal `1e-40` and returns `[-2, 1.25]`. Flushing does not account for the swap. -/
def swappedSubnormal : Json :=
  jaxProgram [(inputStep 0 2, none), (inputStep 1 2, none),
      (operation ⟨_, _, Op.sub (s := [2])⟩ [1, 0], some 0)]
    [tensorJson .float32 [71362, 1069547520], tensorJson .float32 [1073741824, 1048576000]]

/-- Run the comparison and return the report and its finding. -/
def finding (document : Json) : Json × Json :=
  let report := Capture.check document #["types", "compare"]
  (report, ((report.getObjValD "checks").getArrVal? 1).toOption.getD Json.null)

/-- The `kind` fields of a JSON array. -/
def kinds (items : Json) : List String :=
  ((items.getArr?).toOption.getD #[]).toList.map fun item =>
    match item with
    | .str code => code
    | _ => (item.getObjValD "kind").getStr?.toOption.getD ""

/-- Require the comparison to end with `status`, to list `advice` in `consistent_with`, and the
emulation to apply `emulated` to the first result, the window of XLA's own function included when
it holds a differing element. -/
def expectComparison (name : String) (document : Json) (status : String)
    (advice : List String := []) (emulated : List String := advice) : IO Unit := do
  let (report, entry) := finding document
  let actual := (entry.getObjValD "status").getStr?.toOption.getD ""
  let passed := report.getObjValD "ok" == .bool true
  unless actual == status && passed == (status == "compared") do
    throw <| IO.userError s!"comparison {name}: expected {status}, got {summary report}"
  let listed := kinds (entry.getObjValD "consistent_with")
  unless listed == advice do
    throw <| IO.userError s!"comparison {name}: expected consistent_with {advice}, got {listed}"
  let first := ((entry.getObjValD "results").getArrVal? 0).toOption.getD Json.null
  let window := first.getObjValD "window"
  let used := kinds (first.getObjValD "emulated") ++
    (if (window.getObjValD "elements").getNat?.toOption.getD 0 > 0 then kinds (Json.arr #[window])
      else [])
  unless used == emulated do
    throw <| IO.userError s!"comparison {name}: expected emulated {emulated}, got {used}"
  IO.println s!"  comparison {name}: {status} {listed}"

/-- A comparison case: a document, the status the finding must have, the behaviours it must list
in `consistent_with`, and those the emulation must apply to the first result. -/
structure ComparisonCase where
  /-- Name for reports. -/
  name : String
  /-- The capture document, with its reference outputs. -/
  document : Json
  /-- Expected status. -/
  status : String := "failed"
  /-- Expected `consistent_with` codes. -/
  advice : List String := []
  /-- Expected codes of the first result's `emulated` entries and of its window, if it holds a
  differing element. -/
  emulated : List String := advice

/-- Comparisons with recorded XLA output and the emulation of XLA's documented CPU behaviour. Every
mismatch fails, and `consistent_with` lists the behaviours whose emulation reproduces it. -/
def comparisonCases : List ComparisonCase :=
  let xla := tensorJson .float32 products
  [ { name := "x / 3.0, XLA reference", document := withReference constantDivision [xla]
      advice := ["divisor_reciprocal"] }
  , { name := "swapped operands next to a constant divisor"
      document := withReference swappedDivision [tensorJson .float32 swappedReference]
      emulated := ["divisor_reciprocal"] }
  , { name := "closed-over divisor array, jax.jit reference"
      document := jitted (withReference closedDivision [xla])
      advice := ["divisor_reciprocal"] }
  , { name := "quotient of a quotient, jax.jit reference"
      document := jitted (withReference quotientOfQuotient [tensorJson .float32 jitQuotients])
      advice := ["rewritten_division"] }
  -- The primitive-by-primitive reference: the IR's own quotients, or `x / (y * z)` written as
  -- `(x / z) / y`, which `jax.jit` computes as the reference does.
  , { name := "quotient of a quotient, jax.jit and primitive-by-primitive references"
      document := withEagerReference (jitted (withReference quotientOfQuotient
        [tensorJson .float32 jitQuotients])) [tensorJson .float32 ieeeQuotients]
      advice := ["rewritten_division"] }
  , { name := "swapped divisors, jax.jit and primitive-by-primitive references"
      document := withEagerReference (jitted (withReference swappedQuotients
        [tensorJson .float32 jitQuotients])) [tensorJson .float32 ieeeQuotients]
      emulated := ["rewritten_division"] }
  , { name := "flushed subnormals"
      document := withReference subnormalSquare [tensorJson .float32 [0, 0]]
      advice := ["subnormal"] }
  , { name := "one subnormal operand and swapped operands"
      document := withReference swappedSubnormal [tensorJson .float32 [3221225472, 1067450368]]
      emulated := ["subnormal"] }
  -- `jax.jit`'s binary16 cube rounds each product to binary16. Primitive by primitive, XLA's
  -- power returns the IR's words.
  , { name := "binary16 cube, jax.jit reference"
      document := withEagerReference (jitted (withReference halfCube
        [tensorJson .float16 [55722, 20285, 19027, 50570]]))
        [tensorJson .float16 [55723, 20284, 19027, 50570]]
      advice := ["pow_products"] } ]

/-- Run the comparison cases, after checking the IR's words that some of them rely on. -/
def runComparisons : IO Unit := do
  expectWords "binary16 cube" (pure halfCube) [55723, 20284, 19027, 50570] (floating := false)
  for case in comparisonCases do
    expectComparison case.name case.document case.status case.advice case.emulated

/-! ## Capture reports: declared types, conversion status and index results -/

/-- `x * x` on a binary32 argument of shape `[2]`. -/
def square : List Step := [inputStep 0 2, operation ⟨_, _, Op.mul (s := [2])⟩ [0, 0]]

/-- The PyTorch capture document of `square` at `[1, 2]`, with the `declared_types` `types`, and
without the field when `types` is none. -/
def declaredDocument (types : Option Json) : Json :=
  Json.mkObj ([("artifact", (artifact square).toJson), ("frontend", toJson "pytorch"),
    ("arguments", Json.arr #[tensorJson .float32 [1065353216, 1073741824]])] ++
    (types.map fun t => [("declared_types", t)]).getD [])

/-- The status and message of the check `name` of a report. -/
def checkOf (report : Json) (name : String) : String × String :=
  let checks := ((report.getObjValD "checks").getArr?).toOption.getD #[]
  match checks.find? (·.getObjValD "name" == toJson name) with
  | some c => ((c.getObjValD "status").getStr?.toOption.getD "",
      (c.getObjValD "message").getStr?.toOption.getD "")
  | none => ("", "")

/-- Require the check `name` of `report` to end with `status` and a message that contains
`message`. -/
def expectCheck (case : String) (report : Json) (name status message : String) : IO Unit := do
  let (actual, text) := checkOf report name
  unless actual == status && (text.splitOn message).length > 1 do
    throw <| IO.userError s!"report {case}: expected {name} {status} with \"{message}\", got \
      {summary report}"
  IO.println s!"  report {case}: {name} {status}"

/-- A document whose `declared_types` disagree with its program fails to load, with the value, its
step output and both types in the message, and so does a PyTorch document without the field. -/
def runDeclared : IO Unit := do
  let ok := checkDocument (declaredDocument (some (typesOf (artifact square))))
  unless ok.getObjValD "ok" == .bool true do
    throw <| IO.userError s!"report declared types: checks failed: {summary ok}"
  IO.println "  report declared types: every value has its declared type"
  let mismatches : List (String × Json × String) := [
    ("a shape the IR does not compute", Json.arr #[declaredJson 1 ⟨1, 0⟩ .float32 [2, 1]],
      "IR types: node 1 (step 1, step 1 output 0): the IR computes float32 [2], the capture \
        declares float32 [2, 1]"),
    ("an element type the IR does not compute", Json.arr #[declaredJson 1 ⟨1, 0⟩ .float64 [2]],
      "IR types: node 1 (step 1, step 1 output 0): the IR computes float32 [2], the capture \
        declares float64 [2]"),
    ("a value the IR does not hold", Json.arr #[declaredJson 1 ⟨5, 0⟩ .float32 [2]],
      "IR types: node 1 (step 1): no step output 0 of step 5")]
  for (case, types, message) in mismatches do
    let r := checkDocument (declaredDocument (some types))
    expectCheck case r "types" "failed" message
    expectCheck case r "execute" "failed" message
  expectCheck "no declared types" (checkDocument (declaredDocument none)) "types" "failed"
    "IR types: the capture declares no value types (declared_types)"

/-- The JSON of a conversion status with the flags `raised` set, and every other flag clear. -/
def flagsWith (raised : List String) : Json :=
  Json.mkObj (["inexact", "overflow", "underflow", "saturated", "wrapped", "mapped_special",
    "invalid"].map fun flag => (flag, toJson (raised.contains flag)))

/-- A report contains the run's complete conversion status: int16 `256, -1, 7` to uint8 wraps to
`0, 255, 7`, and binary32 `65520` to binary16 overflows to infinity, inexactly. -/
def runFlags : IO Unit := do
  let cases : List (String × Except String Json × List Nat × List String) := [
    ("int16 to uint8", castChain (.integer true (some 16)) [.integer false (some 8)]
      [256, 65535, 7], [0, 255, 7], ["wrapped"]),
    ("float32 to float16", castChain .float32 [.float16] [1199566848], [31744],
      ["inexact", "overflow"])]
  for (name, document, words, raised) in cases do
    expectWords s!"flags {name}" document words (floating := false)
    let document ← IO.ofExcept document
    let flags := (checkDocument document).getObjValD "conversion_flags"
    unless flags == flagsWith raised do
      throw <| IO.userError s!"report flags {name}: expected {(flagsWith raised).compress}, got \
        {flags.compress}"
    IO.println s!"  report flags {name}: {flags.compress}"

/-- `argmax` along the last axis of a binary32 argument of shape `[2, 3]`, holding the rows
`0, 3, 1` and `5, 2, 4`: a raw IR document, with no frontend, whose result is index tuples. -/
def argmaxDocument : Json :=
  let steps : List Step := [{ node := .node (.input 0 (.value [2, 3])) },
    operation ⟨_, _, Op.argmax (s := [2, 3]) ⟨1, by decide⟩ false (by decide)⟩ [0]]
  Json.mkObj [("artifact", (artifact steps).toJson), ("arguments", Json.arr #[Json.mkObj [
    ("dtype", toJson IR.DType.float32), ("shape", toJson [2, 3]),
    ("bits", toJson [0, 1077936128, 1065353216, 1084227584, 1073741824, 1082130432])]])]

/-- A result of index tuples is reported, with its port and components, and comparing index tuples
with a reference tensor fails with a message that says so. -/
def runIndexResults : IO Unit := do
  let r := checkDocument argmaxDocument
  let expected := Json.mkObj [("element_type", toJson "index"), ("dtype", Json.null),
    ("port", Json.mkObj [("index", Json.mkObj [("bounds", toJson [3]), ("shape", toJson [2])])]),
    ("shape", toJson [2]), ("bits", toJson [1, 0])]
  unless r.getObjValD "ok" == .bool true && r.getObjValD "outputs" == Json.arr #[expected] do
    throw <| IO.userError s!"report index result: got {r.compress}"
  IO.println s!"  report index result: {(r.getObjValD "outputs").compress}"
  let compared := argmaxDocument.setObjVal! "reference_outputs" (Json.arr #[Json.mkObj [
    ("dtype", toJson (IR.DType.integer true (some 64))), ("shape", toJson [2]),
    ("bits", toJson [1, 0])]])
  expectCheck "index result against a tensor"
    (Capture.check compared #["types", "execute", "compare"]) "compare" "failed"
    "result 0 has index tuples below [3], and a reference tensor holds no index tuples"

/-- `square` at a NaN of payload 1 and at `1`, a raw IR document. -/
def nanDocument : Json :=
  document square .float32 [[2143289345, 1065353216]]

/-- The NaN policy of `compare`: against the reference NaN of the other sign than the IR's result,
the comparison passes, and fails with `bitwise`; against the IR's own bit pattern it passes with
`bitwise`. -/
def runNaNPolicy : IO Unit := do
  let r := checkDocument nanDocument
  let word := ((r.getObjValD "outputs").getArrVal? 0).toOption.bind fun result =>
    ((result.getObjValD "bits").getArrVal? 0).toOption.bind (·.getNat?.toOption)
  let some w := word | throw <| IO.userError s!"report NaN policy: no result: {summary r}"
  unless w &&& 2139095040 == 2139095040 && w &&& 8388607 != 0 do
    throw <| IO.userError s!"report NaN policy: the square of a NaN is the word {w}"
  let against (first : Nat) : Json :=
    nanDocument.setObjVal! "reference_outputs"
      (Json.arr #[tensorJson .float32 [first, 1065353216]])
  let other := against (w ^^^ 2147483648)
  expectCheck "another NaN" (Capture.check other #["compare"]) "compare" "compared"
    "Two NaN results agree whatever their sign and payload (1 such elements)"
  expectCheck "another NaN, bitwise" (Capture.check other #["compare"] (bitwise := true))
    "compare" "failed" "result 0: 1 of 2 elements differ"
  expectCheck "the IR's NaN, bitwise" (Capture.check (against w) #["compare"] (bitwise := true))
    "compare" "compared" "including NaN signs and payloads"

/-- Run the report cases. -/
def runReports : IO Unit := do
  runDeclared
  runFlags
  runIndexResults
  runNaNPolicy

/-- Check how the Python binding reads the checker's reports, through a stand-in extension and a
stand-in executable, with `scripts/checks/test_python_boundary.py`: a verdict or an exit status
that contradicts the statuses of the checks is rejected. With PyTorch 2.13.0 or JAX 0.12.1, or a
later release, and the built `verify` the script also checks a few live captures of that framework.
It skips them otherwise, or fails them under `TORCHLEAN_REQUIRE_INTEROP=1`. -/
def runReportReading : IO Unit := do
  let out ← IO.Process.output
    { cmd := "python3", args := #["-B", "scripts/checks/test_python_boundary.py"], cwd := some "." }
  unless out.exitCode == 0 do
    throw <| IO.userError s!"the Python reading of checker reports failed:\n{out.stderr}"
  let summary := (out.stderr.splitOn "\n").filter (fun line => line.startsWith "Ran " ||
    line.startsWith "OK")
  IO.println s!"  Python reading of checker reports: {" ".intercalate summary}"

/-! ## The templates of the op table -/

/-- The record of a step of the op table with its operand shape set to `s`, as the Python captures
set it (`_shaped` in `python/torchlean/_artifact.py`). -/
def shapedRecord (record : Json) (s : Shape) : Json :=
  let fields := ((record.getObjValD "fields").getArr?.toOption.getD #[]).map fun field =>
    if field == Json.mkObj [("operand_shape", Json.null)] then Json.mkObj [("shape", toJson s)]
    else field
  record.setObjVal! "fields" (Json.arr fields)

/-- Check that each step of the op table at six element types, its operand shape set to `[]`,
`[0]`, `[2, 3]` or `[1, 0, 4]` as the captures set it, is the record of the step of the entry's
form at that shape (`IR.Pointwise.Entry.form?`, `Json.ofOpRecord`), and that the table has a form
exactly where the entry has one. `IR.Pointwise.Entry.form?_records` proves it at every shape for
the templates; this checks their JSON. -/
def runTemplates : IO Unit := do
  let dtypes := [IR.DType.float32, .float64, IR.DType.bfloat16, .bool, .integer true (some 32),
    .integer false (some 8)]
  let table := IR.opTable dtypes
  let mut count := 0
  for name in IR.opTable.names do
    let written := ((table.getObjValD "pointwise").getObjValD name).getArr?.toOption.getD #[]
    let entries := IR.Pointwise.entries.filter (·.name == name)
    unless entries.length == written.size do
      throw <| IO.userError s!"op table: {name} has {written.size} entries, not {entries.length}"
    for (op, json) in entries.zip written.toList do
      for operand in dtypes do
        for d in dtypes do
          let form := ((json.getObjValD "forms").getObjValD operand.describe).getObjValD
            d.describe
          for s in ([[], [0], [2, 3], [1, 0, 4]] : List Shape) do
            let expected := (op.form? operand d s).map fun (f, _) =>
              f.map fun (o, _) => Json.ofOpRecord (Op.encode o)
            let steps := (form.getObjValD "steps").getArr?.toOption.map fun steps =>
              steps.toList.map fun step => shapedRecord (step.getObjValD "record") s
            unless expected == steps do
              throw <| IO.userError (s!"op table: the steps of {op.describe} from " ++
                s!"{operand.describe} to {d.describe} at {s} are not the records of its form")
            if expected.isSome then count := count + 1
  IO.println s!"  op table templates: {count} forms and shapes"

/-- Run the op table's templates, the pointwise cases, the comparisons and the reading of reports
in Python. -/
def run : IO Unit := do
  IO.println "== pointwise operators through the typed IR checker =="
  -- The captures select an entry by its name and keyword.
  unless (IR.Pointwise.entries.map fun op => (op.name, op.keyword)).Nodup do
    throw (IO.userError "pointwise: two entries of the op table have one name and keyword")
  runTemplates
  runBinary32
  runInteger
  runConversions
  runComparisons
  runReports
  runReportReading

/-- An emulated `jax.jit` program of one step, a broadcast of a scalar to two entries. -/
def broadcastEmulation : XLA.Emulation :=
  { jit := true, steps := #[⟨.node (.op
      ⟨_, _, .broadcast (s := []) (t := [2]) (fun i => i.elim0) (Shape.BroadcastDims.scalar [2])⟩
      #[]), none⟩] }

-- The broadcast's output is its first, and it has no second.
#guard broadcastEmulation.isBroadcastIn none { node := 0 } &&
  (broadcastEmulation.operation? none { node := 0 }).isSome
#guard !broadcastEmulation.isBroadcastIn none { node := 0, out := 1 } &&
  (broadcastEmulation.operation? none { node := 0, out := 1 }).isNone

end TorchLeanTest.IR.Pointwise
