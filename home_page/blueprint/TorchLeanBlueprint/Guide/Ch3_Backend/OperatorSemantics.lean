import VersoManual
-- The operator table, its rules and the reciprocal's equation lemma.
import TorchLean.Tensor.Op.Table.Elementwise
import TorchLean.Tensor.Literal
-- The reciprocal's derivative, forward-mode and enclosure certificates.
import TorchLean.NN.Op.Pointwise.Domain
import TorchLean.NN.Op.Pointwise.ForwardMode
import TorchLean.Verify.NumericalCertificate.Enclosure
-- The CUDA tables, the generated kernels and their emitter.
import TorchLean.NN.LibTorch.Generated
-- The `roundoff` analysis of TorchLean's tensors.
import TorchLean.Verify.RuntimeApprox.Roundoff
-- The `forward` certificate of `matmul`, so that the certificate counts below see every
-- registration of the library.
import TorchLean.NN.Autograd.Frontend
-- The `operators` code block and the `opCount` role.
import TorchLeanBlueprint.OpTable
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
-- Some outputs print wider than this file's 100-column limit, so their `leanOutput` blocks ask for
-- `whitespace := lax` and are wrapped in the source. The rendered page shows each line exactly as
-- Lean printed it.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: the components of an operator's semantics, followed through the reciprocal from
its constructor to its CUDA kernel. -/

#doc (Manual) "Operator Semantics" =>
%%%
tag := "operator-semantics"
file := "Operator-Semantics"
%%%

In most ML frameworks an operator is a collection of artifacts that are maintained separately. In
PyTorch, for example, the schema of `torch.reciprocal` is declared in `native_functions.yaml`, its
derivative formula in `derivatives.yaml`, and its CPU and CUDA kernels in C++ and CUDA sources, and
a verifier that bounds the operator adds an interval rule of its own. These artifacts are related
by the operator's name and by the tests that exercise them together.

TorchLean represents an operator by one Lean value, a constructor of `TorchLean.Op`, and states
every other aspect of the operator as a definition or a theorem about that constructor. This page
describes the components of that representation and then follows one operator, the reciprocal,
through all of them, from its constructor to the CUDA source of its generated kernel.
{ref "registered-operators"}[Registered Operators] describes the table itself and lists all
{opCount}[] operators in generated tables.

# Components Of An Operator

Each component below is a Lean declaration that keys on the constructor, so adding an operator
means adding a constructor and then supplying, or declining to supply, each component:

:::table +header
*
  * Component
  * Declarations
  * What Lean establishes
*
  * Ports and attributes
  * the constructor of `TorchLean.Op` and its type `Op ins outs`; `Op.check`
  * the type checker enforces the shapes and element sorts of the ports; `Op.check` is an
    executable check of the attributes the type cannot express, such as a positive pooling window
*
  * Mathematical semantics
  * `Op.rule?` at `ℝ`, restated by the equation lemma of the constructor
  * a definition: proofs about the operator rewrite with its equation lemma
*
  * Executable semantics
  * the same `Op.rule?` at `Float`, `Float32` or a configured binary format; `Op.invoke`
  * the same definition, evaluated; `Op.invoke_eq_ok` states what a successful invocation returns
*
  * Differentiation
  * the rule's `backward` and `jvp?`; `@[op_cert Op.<operator> derivative]`
  * a theorem that the pullback is the adjoint of the Fréchet derivative, whose statement
    `op_cert` checks when it is registered
*
  * Floating-point error
  * `roundoff` and `#roundoff_coverage`
  * a theorem for each route of the rule, with its premises stated
*
  * Bound propagation
  * `CROWN.Op.ibp?`, `CROWN.Op.cert?`, `CROWN.Op.backwardRule`; `enclosure` certificates
  * soundness theorems for the propagations (`CROWN.Op.ibp?_encloses`,
    `CROWN.Op.backwardRule_sound`), and an enclosure theorem for each operator that has one
*
  * Backend implementations
  * `LibTorch.OpKernel.ofOp`, `LibTorch.OpKernel.generated`, `Backend.KernelContract`
  * a contract with recorded evidence; for a generated kernel, theorems that its expression and
    its emitted statements compute the function it was built from, and for some kernels that this
    function is the rule's
*
  * Serialization
  * `Op.encode`, `Op.decode`
  * `Op.decode_encode`: decoding inverts encoding for every operator
:::

The CPU tape (`Tape.apply`) and the graph evaluator (`Op.invoke`) run an operator through its
rule, and `#roundoff_coverage` analyzes the code of the rule's arm, so a theorem about the arm is a
theorem about what these consumers compute at that scalar. The CUDA entries run foreign or
generated code under a contract instead, and their agreement with the rule rests on the contract's
evidence, which the last section of the example describes.

# The Reciprocal, End To End

We follow `Op.reciprocal` because it has an entry in every component and is small enough to
show each one in full. It also has the two numerical features that recur across ML operators: a
pole, where the real semantics and IEEE arithmetic disagree, and a pullback whose order of
operations decides whether it overflows.

## Ports And Rule

The constructor takes the shape as an implicit attribute and has one value port in and one out, at
that shape. It has no other attributes, so `Op.check` accepts it at every shape:

```lean (name := semPorts)
#check (Op.reciprocal (s := [3]))
#eval (Op.reciprocal (s := [3])).check
```

```leanOutput semPorts (whitespace := lax)
Op.reciprocal : Op [Port.value [3]] [Port.value [3]]
```

```leanOutput semPorts (whitespace := lax)
Except.ok ()
```

Its rule at a scalar type `α` is given by the equation lemma `Op.rule?_reciprocal`:

```lean (name := semRule)
#check @Op.rule?_reciprocal
```

```leanOutput semRule (whitespace := lax)
@Op.rule?_reciprocal : ∀ {α : Type} [inst : Storage α] [inst_1 : Context α]
  [inst_2 : Op.Capabilities α] {s : Shape},
  Op.reciprocal.rule? =
    some
      { forward := fun xs => (Tensor.reciprocal xs.1, ()),
        backward := fun xs g => (Tensor.neg g.1 / xs.1 / xs.1, ()),
        prepare_value := ⋯, prepare_eq := ⋯, check_eq := ⋯, order_perm := ⋯,
        jvp? := some fun xs dxs => (Tensor.neg dxs.1 / xs.1 / xs.1, ()) }
```

The forward map is `Tensor.reciprocal`, which applies the scalar context's `reciprocal`, defined as
`1 / x`, at every coordinate. The pullback of a cotangent `g` is $`(-g/x)/x` and the forward-mode
map sends a tangent `dx` to $`(-dx/x)/x`. The rule reads no optional capability of the scalar
(`Op.need` is `.none`), so every scalar type has it.

At `ℝ` this is the mathematical semantics, with Mathlib's convention that $`1/0 = 0`. At `Float32`
the same definition is IEEE 754 binary32 division, which sends $`\pm 0` to $`\pm\infty`:

```lean (name := semForward)
#eval
  let x : Tensor Float32 [4] := [2, 0, -0, -4]
  let op := Op.reciprocal (s := [4])
  (Op.rule? (α := Float32) op).map fun r =>
    (r.forward (x, ())).1
```

```leanOutput semForward (whitespace := lax)
some [0.500000, inf, -inf, -0.250000]
```

Away from zero the two semantics differ by one rounding; at zero they differ by definition, which
is why the theorems below that relate them carry a premise excluding zero. The rule does not guard
the pole: an operator with another convention, such as `Op.safeInv`, which computes `1 / (x + ε)`
with the scalar's default `ε`, is a separate constructor, because it computes a different
function.

## Derivative Certificates

Three certificates are registered for the reciprocal:

```lean (name := semCerts)
#op_certs Op.reciprocal
```

```leanOutput semCerts (whitespace := lax)
TorchLean.Op.reciprocal: [derivative TorchLean.Op.reciprocal_backward_eq_adjoint,
 algebraic TorchLean.Op.reciprocal_jvp_adjoint,
 enclosure TorchLean.NumericalCertificate.reciprocal_tensorEnclosed]
```

The derivative certificate states that, at a real input with no zero entry, the forward map has the
Fréchet derivative $`\mathrm{diag}(-1/x_c^2)` and the stored pullback is its adjoint applied to the
cotangent:

```lean (name := semDeriv)
#check @Op.reciprocal_backward_eq_adjoint
```

```leanOutput semDeriv (whitespace := lax)
@Op.reciprocal_backward_eq_adjoint : ∀ {s : Shape} (x δ : Tensor ℝ s),
  (∀ (c : s.Coord), x.get c ≠ 0) →
    HasFDerivAt (fun y => ((Op.reciprocal.rule?.get ⋯).forward (y, ())).1)
        (Tensor.slopeCLM fun c => -(x.get c ^ 2)⁻¹) x ∧
      ((Op.reciprocal.rule?.get ⋯).backward (x, ()) (δ, ())).1 =
        (ContinuousLinearMap.adjoint
            (fderiv ℝ (fun y => ((Op.reciprocal.rule?.get ⋯).forward (y, ())).1) x)) δ
```

When the theorem was registered, `op_cert` matched its statement against the canonical
proposition `DerivCert` for this operator and recorded what it found: the input positions that
vary, the names of the domain premises, and whether the statement gives the derivative itself:

```lean (name := semDerivEntry)
#eval show Lean.CoreM _ from do
  let env ← Lean.getEnv
  let name := ``Op.reciprocal_backward_eq_adjoint
  return (Op.derivEntry? env name).map fun e =>
    (e.varying, e.premises, e.givesDerivative)
```

```leanOutput semDerivEntry (whitespace := lax)
some ([0], [`hx], true)
```

The only domain premise is `hx`, the exclusion of zero. The algebraic certificate
`Op.reciprocal_jvp_adjoint` states that the forward-mode map and the pullback are adjoint at every
real input, zero included. It is an identity between the rule's own two maps and makes no claim
that either is a derivative; for this kind `op_cert` checks only that the statement mentions the
operator's rule.

## Floating-Point Behavior

The pullback divides twice, $`(-g/x)/x`, rather than multiplying the cotangent by $`1/x^2`. For
a small input the two orders give different results in binary32. At $`x = 10^{-20}` and
$`g = 10^{-10}` the exact pullback is $`-10^{30}`, within the binary32 range, but $`x^2 = 10^{-40}`
is below the smallest normal binary32 number (about $`1.18 \cdot 10^{-38}`) and its reciprocal is
above the largest finite one (about $`3.40 \cdot 10^{38}`):

```lean (name := semOrder)
-- The rule's pullback, then the cotangent times the
-- reciprocal of the square.
#eval
  let x : Tensor Float32 [1] := [1e-20]
  let g : Tensor Float32 [1] := [1e-10]
  let op := Op.reciprocal (s := [1])
  let rule := (Op.rule? (α := Float32) op).get rfl
  ((rule.backward (x, ()) (g, ())).1,
    Tensor.neg g * Tensor.reciprocal (x * x))
```

```leanOutput semOrder (whitespace := lax)
([-1000000015047466219876688855040.000000], [-inf])
```

The rule's order returns a finite value close to $`-10^{30}`, and the other order overflows to
$`-\infty`. Because the order is part of the rule, it is also what the error analysis reads.
FloatLib's `roundoff` analysis takes the code of an arm and proves a bound for it at every IEEE
binary format at once. Here we run it on the reciprocal's forward map and on its pullback, at one
coordinate of a tensor of any shape, for a mixed relative and absolute bound:

```lean (name := semRoundoff)
namespace OpSemantics

variable {format : FloatFormat}
  {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" =>
  ExecFloat (Configured.Family format code plan)

roundoff mixed theorem reciprocal_forward_mixedError :=
  fun [Storage Value] {s : Shape} (x : Tensor Value s)
      (c : s.Coord) (hformat : format.isIEEE = true) =>
    ExecFloat.Binary.toReal (Tensor.get
      ((((Op.reciprocal (s := s)).rule?
        (α := Value)).get rfl).forward (x, ())).1 c)

roundoff mixed theorem reciprocal_backward_mixedError :=
  fun [Storage Value] {s : Shape} (x g : Tensor Value s)
      (c : s.Coord) (hformat : format.isIEEE = true) =>
    ExecFloat.Binary.toReal (Tensor.get
      ((((Op.reciprocal (s := s)).rule?
        (α := Value)).get rfl).backward
          (x, ()) (g, ())).1 c)

#check @reciprocal_forward_mixedError
#check @reciprocal_backward_mixedError

end OpSemantics
```

```leanOutput semRoundoff (whitespace := lax)
@reciprocal_forward_mixedError : ∀ {format : FloatFormat} {plan : Configured.StoragePlan format}
  {code : Type} [inst : ExecFloat.ModelCodec plan (Model format) code] [inst_1 : Storage Value] {s
  : Shape} (x : Tensor Value s) (c : s.Coord), format.isIEEE = true → have output := Tensor.get
  ((Op.reciprocal.rule?.get ⋯).forward (x, ())).1 c; have reference := 1 / (x.get c).toReal;
  (x.get c).isFinite = true ∧ 0 < |(x.get c).toReal| ∧ |reference| ≤ (Model.posMaxFinite
  format).toReal → output.isFinite = true ∧ FloatLib.Numerics.MixedError output.toReal reference
  (Model.unitRoundoffAt format) (Model.underflowErrorAt format)
```

```leanOutput semRoundoff (whitespace := lax)
@reciprocal_backward_mixedError : ∀ {format : FloatFormat}
  {plan : Configured.StoragePlan format} {code : Type}
  [inst : ExecFloat.ModelCodec plan (Model format) code] [inst_1 : Storage Value] {s : Shape}
  (x g : Tensor Value s) (c : s.Coord),
  format.isIEEE = true →
    have quotient := Model.underflowErrorAt format / |ExecFloat.Binary.toReal (x.get c)|;
    have quotient_2 := -ExecFloat.Binary.toReal (g.get c) / ExecFloat.Binary.toReal (x.get c);
    have output := Tensor.get ((Op.reciprocal.rule?.get ⋯).backward (x, ()) (g, ())).1 c;
    have reference := quotient_2 / ExecFloat.Binary.toReal (x.get c);
    have relative :=
      (1 + Model.unitRoundoffAt format) * Model.unitRoundoffAt format +
        Model.unitRoundoffAt format;
    have absolute :=
      (1 + Model.unitRoundoffAt format) * quotient + Model.underflowErrorAt format;
    ExecFloat.Binary.isFinite (g.get c) = true ∧
        ExecFloat.Binary.isFinite (x.get c) = true ∧
          0 < |ExecFloat.Binary.toReal (x.get c)| ∧
            |quotient_2| ≤ (Model.posMaxFinite format).toReal ∧
              (1 + Model.unitRoundoffAt format) * |reference| + quotient ≤
                (Model.posMaxFinite format).toReal →
      output.isFinite = true ∧
        FloatLib.Numerics.MixedError output.toReal reference relative absolute
```

Write $`u` for the unit roundoff of the format and $`\eta` for its underflow error. The forward
theorem says that at a finite, nonzero input whose exact reciprocal does not overflow, the computed
entry $`\hat y` is finite and within relative error $`u` and absolute error $`\eta` of $`1/x`, that
is, $`|\hat y - 1/x| \le u\,|1/x| + \eta` (`MixedError`). The pullback
theorem has the same shape with the two roundings composed: relative error $`(1+u)u + u` and
absolute error $`(1+u)\eta/|x| + \eta`, under the premises that both inputs are finite, $`x` is
nonzero, and neither the intermediate quotient $`-g/x` nor the result, enlarged by its error,
exceeds the largest finite value. Both theorems hold at every shape and in every configured binary
format that is IEEE, and they concern the rule's computation in that format, not native `Float32`
or a CUDA kernel.

`#roundoff_check` evaluates such a theorem at concrete inputs in binary32. We evaluate the forward
theorem at $`x = 3` and the pullback theorem at the inputs of the example above, $`x = 10^{-20}`
and $`g = 10^{-10}`:

```lean (name := semCheck)
#roundoff_check
  OpSemantics.reciprocal_forward_mixedError (s := [1])
  (x := ([3] : Tensor Binary32 [1]))
  (c := ((⟨0, by decide⟩, PUnit.unit) : Shape.Coord [1]))

#roundoff_check
  OpSemantics.reciprocal_backward_mixedError (s := [1])
  (x := ([1e-20] : Tensor Binary32 [1]))
  (g := ([1e-10] : Tensor Binary32 [1]))
  (c := ((⟨0, by decide⟩, PUnit.unit) : Shape.Coord [1]))
```

```leanOutput semCheck (whitespace := lax)
evaluated at 1 input
  computed value  3.3333334e-1
  reference       3.3333333e-1 (exact)
  error           9.934e-9
  bound           1.987e-8 (bound / error = 2.00)
  premises        2 hold, 0 do not, 0 not evaluated
  bound / |reference| = 5.96e-8: the bound fixes the sign of the result.
  This is a report at the inputs above, not a proof.
```

```leanOutput semCheck (whitespace := lax)
evaluated at 1 input
  computed value  -1.0000000e30
  reference       -1.0000001e30 (exact)
  error           6.177e22
  bound           1.192e23 (bound / error = 1.93)
  premises        2 hold, 0 do not, 0 not evaluated
  bound / |reference| = 1.19e-7: the bound fixes the sign of the result.
  This is a report at the inputs above, not a proof.
```

At the second input the premises of the pullback theorem hold, so the rule's order stays finite
there with a proved bound. Its reference is the exact quotient of the binary32 values nearest
$`10^{-10}` and $`10^{-20}`, which is why it differs from $`-10^{30}` in the eighth digit.

The library runs this analysis on every route of the arm, for absolute and mixed bounds in the
configured formats and for absolute bounds in native `Float32` and in the rounded reals
`Rounded .binary32`:
{src "TorchLean/Verify/Coverage/Elementwise/Arithmetic.lean"}[the coverage module of the
arithmetic operators] lists `Op.reciprocal` in its `#roundoff_coverage` command.
{ref "runtime-approximation"}[Runtime Approximation] explains how the coverage classifies each
route.

## Interval Enclosures

Interval bound propagation {Informal.citep gowal2018}[] needs a transfer function for each operator.
For the reciprocal, `CROWN.FlatBox.reciprocal?` divides the point interval `1` by the interval of
each coordinate, and at the real and native-float backends it returns no box when some interval
contains zero. The soundness theorem `CROWN.Op.ibp?_encloses` covers it with the other operators of
the interval engine: at a lawful scalar, when the box of each of a node's references encloses the
real value it reads and the node evaluates on those values, every box the rule returns encloses the
real value of the node's first output.

The graph numerical certificate has a separate transfer, the outward-rounded interval inverse in a
configured binary format, and the reciprocal's `enclosure` certificate states its soundness:

```lean (name := semEnclosure)
#check @NumericalCertificate.reciprocal_tensorEnclosed
```

```leanOutput semEnclosure (whitespace := lax)
@NumericalCertificate.reciprocal_tensorEnclosed : ∀ {format : FloatFormat}
  {plan : Configured.StoragePlan format} {code : Type}
  [inst : ExecFloat.ModelCodec plan (Model format) code] {shape : Shape} {x : Tensor ℝ shape}
  {a : FloatLib.Numerics.Interval (ExecFloat (Configured.Family format code plan))},
  ExecFloat.Binary.Interval.Valid a →
    (ExecFloat.Binary.Interval.inv a).Valid →
      NumericalCertificate.TensorEnclosed a x →
        autoParam (format.isIEEE = true) NumericalCertificate.reciprocal_tensorEnclosed._auto_1 →
          NumericalCertificate.TensorEnclosed (ExecFloat.Binary.Interval.inv a)
            ((Op.reciprocal.rule?.get ⋯).forward (x, ())).1
```

If a valid interval `a` encloses every entry of the real tensor `x` and its rounded inverse is
valid, the inverse encloses every entry of the real forward value. `op_cert` checked this
statement against the canonical form `TensorEnclosed I y` at registration. The certificate's
reciprocal transfer rejects an interval that contains zero, so the pole is again excluded.

## Backend Implementations

The reciprocal has two CUDA entries, and each comes with a contract that names the evidence for
its claims. LibTorch's entry computes the forward value with the bridge's reciprocal buffer
operation and records the pullback on TorchLean's tape as a negation followed by two divisions, the
rule's order. The second entry is generated from the rule itself. The block prints the name of
each contract, its trust level, its mode of reverse-mode support, and the evidence for the forward
value and for the pullback:

```lean (name := semContracts)
#eval do
  let print (c? : Option Backend.KernelContract) :
      IO Unit := do
    let some c := c? | IO.println "no contract"
    IO.println s!"{c.name}: {repr c.trustLevel}"
    IO.println s!"  {repr c.vjpMode}"
    IO.println s!"  value: {repr c.valueNote.evidence}"
    IO.println s!"  VJP: {repr c.vjpNote.evidence}"
  let op := Op.reciprocal (s := [2])
  let libtorch := LibTorch.OpKernel.ofOp op
  let generated := LibTorch.OpKernel.generated op
  print (libtorch.bind (·.contract?))
  print (generated.bind (·.contract?))
```

```leanOutput semContracts (whitespace := lax)
libtorch.inv: TorchLean.Backend.TrustLevel.checked
  TorchLean.Backend.VJPMode.torchLeanTape
  value: testSuite(TorchLeanTest.CUDA.Elementwise)
  VJP: testSuite(TorchLeanTest.CUDA.Elementwise)
generated.reciprocal: TorchLean.Backend.TrustLevel.checked
  TorchLean.Backend.VJPMode.torchLeanTape
  value: testSuite(TorchLeanTest.CUDA.Generated)
  VJP: testSuite(TorchLeanTest.CUDA.Generated)
```

The trust level `checked` means that the forward value and the pullback each have a retained CUDA
comparison in the named test suite. For LibTorch's entry that is all there is: no theorem relates
ATen's kernel to the rule.

The generated entry has more. `Kernel.Program.of` builds its kernels from the rule's scalar
function, at binary32 and binary64, and the emitter turns them into CUDA or HIP source when the
entry first runs. The binary32 forward kernel is:

```lean (name := semKernel)
#eval do
  let program := LibTorch.Generated.reciprocal.float32
  match Kernel.Launch.ofScalar program.scalar 1
      program.expression with
  | .ok launch => IO.println launch.source
  | .error message => IO.println message
```

```leanOutput semKernel (whitespace := lax)
extern "C" __global__ void torchlean_kernel(const float* input0, unsigned long long size0,
  float* output, unsigned long long* error, unsigned long long count) {
unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
if (index >= count) return;
if (index >= size0) {
if (atomicCAS(error, 0ULL, 1ULL) == 0ULL) {
  error[1] = 0ULL; error[2] = index; error[3] = size0; }
return;
}
float v0 = input0[index];
float v1 = __uint_as_float(1065353216U);
float v2 = __fdiv_rn(v1, v0);
output[index] = v2;
}
```

The constant `1` is written as its bit pattern, and the division is `__fdiv_rn`, correctly rounded
to nearest. An out-of-bounds read records the operand and the index in the error words instead of
reading memory. The pullback kernel is emitted the same way, with a negation and two `__fdiv_rn`
calls. Three theorems relate this kernel to the rule. `LibTorch.Generated.reciprocal_reference`
states that the kernels' reference function, at binary32 and at binary64, is the scalar context's
`reciprocal` of the input:

```lean (name := semReference)
#check @LibTorch.Generated.reciprocal_reference
```

```leanOutput semReference (whitespace := lax)
LibTorch.Generated.reciprocal_reference : (LibTorch.Generated.reciprocal.float64.reference =
      fun read i => do
      let x ← read 0 i
      pure (Context.reciprocal x)) ∧
  LibTorch.Generated.reciprocal.float32.reference = fun read i => do
    let x ← read 0 i
    pure (Context.reciprocal x)
```

`Kernel.Program.evalAt_eq_reference` states that a kernel's expression evaluates to its reference
function at every index, and `Kernel.Program.eval_emitLower_eq_reference` that the statements the
emitter lowers it to compute the same value in the same order. These theorems are about the kernel
language and its lowering. The runtime compiler (NVRTC, or hipRTC in a ROCm build), the device's
arithmetic and the launch are trusted; the test suite `TorchLeanTest.CUDA.Generated` named in the
contract compares every generated entry with the CPU tape. The planner offers LibTorch's entry
first and the generated one where LibTorch has none or where its capsule is refused.
{ref "gpu-and-cuda"}[GPU Execution] describes the contracts and the planner.

## What Is Proved

For the reciprocal, then:

- The forward map, the pullback and the forward-mode map are definitions, one for each scalar
  type, and `Op.rule?_reciprocal` restates them by `rfl`.
- The derivative certificate holds at every shape and at every real input with no zero entry. The
  algebraic certificate holds at every real input.
- The two roundoff theorems of this page hold at every shape and every IEEE configured binary
  format, under the premises they state.
- The enclosure certificate holds at every shape, in every IEEE configured binary format, for valid
  intervals whose inverse is valid. `CROWN.Op.ibp?_encloses` covers the interval rule at every
  lawful scalar.
- The two CUDA entries are covered by contracts whose evidence is a test suite. For the generated
  entry, the expression and the emitted statements of each kernel are proved to compute the
  function the kernel was built from, and `LibTorch.Generated.reciprocal_reference` states that the
  forward kernels' function is the scalar `reciprocal`. The pullback kernel is built from
  `(-g / x) / x`, the rule's order, with no theorem relating it to the rule. The compilation and
  execution of the emitted source are not proved.

# Coverage Across The Table

Most operators have only some of these components. The table below is generated from the library
while this page is built, as the tables of {ref "registered-operators"}[Registered Operators] are,
for operators chosen to show the different patterns. Its columns are the scalar capability the
rule needs (Rule), whether LibTorch has an entry (LibTorch), whether TorchLean generates a kernel
for it (Kernel), the kinds of the certificates for the pullback and the forward mode (Gradient),
the bound propagations with an arm for the operator, with any `enclosure` certificate (Bounds),
and the outcomes of its roundoff analyses (Roundoff):

```operators
reciprocal safeInv div erf special fmax straightThrough custom
```

`safeInv` has a derivative certificate but no forward-mode certificate and no interval rule.
`div` reads the `Rounding` capability for its flooring and truncating modes, and LibTorch's CUDA
table has an entry only for true division. `fmax` has a derivative certificate where its two inputs
differ and a `convention` certificate stating how its pullback routes the cotangent at every real
input, ties included. `erf` and `special` need capabilities that some scalar types lack: `Erf` is
`TorchLean.erf` at the reals and FloatLib's `Model.erf` at the binary formats, `Float` and
`Float32`, and only the reals and their dual numbers have `Special`. `straightThrough` has a
surrogate backward (`Rule.surrogate`), with no certificate for its pullback and a `convention`
certificate for its forward mode, and `custom` takes its meaning from the program of its node
rather than from a rule.

The certificate registry can be queried directly. For each kind, this counts the operators with at
least one certificate of that kind and the certificates themselves, then the derivative
certificates that have no domain premise:

```lean (name := semKinds)
#eval show Lean.CoreM Unit from do
  let env ← Lean.getEnv
  let some (.inductInfo table) := env.find? ``Op
    | throwError "`Op` is not an inductive type"
  let certs := Op.certExtension.getState env
  IO.println s!"{table.ctors.length} operators"
  for kind in Op.certKinds do
    let ops := table.ctors.filter fun c =>
      certs.any fun e => e.operator == c && e.kind == kind
    let n := (certs.filter (·.kind == kind)).size
    IO.println
      s!"{kind}: {ops.length} operators, {n} certificates"
  let bare := table.ctors.filter fun c =>
    !certs.any (·.operator == c)
  IO.println s!"no certificate: {bare.length} operators"
  let derivs := Op.derivExtension.getState env
  let free := derivs.filter (·.premises.isEmpty)
  IO.println s!"{free.size} derivative certificates \
    have no domain premise"
```

```leanOutput semKinds (whitespace := lax)
162 operators
algebraic: 15 operators, 16 certificates
derivative: 125 operators, 170 certificates
convention: 43 operators, 43 certificates
prepared: 2 operators, 2 certificates
roundoff: 0 operators, 0 certificates
enclosure: 9 operators, 9 certificates
forward: 1 operators, 1 certificates
no certificate: 35 operators
69 derivative certificates have no domain premise
```

The kinds differ in what `op_cert` checks. A `derivative` certificate is matched against
`DerivCert` and an `enclosure` certificate against `TensorEnclosed`, so their statements say what
their kind says. For `algebraic`, `convention` and `prepared`, `op_cert` checks only that the
statement mentions the operator's rule, so these registrations are annotations. Most of the 35
operators without a certificate have no value input to differentiate: the comparisons, the
predicates, the logical and bitwise operators, the index operators and the random draws. The others
are `nextafter`, `cast`, `bitcast`, `topkMask` and `custom`, which has no rule. Roundoff theorems
are not registered as certificates; the coverage modules record them instead.
