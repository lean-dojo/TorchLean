/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.RuntimeApprox.Roundoff
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Broadcast -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Convolution -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Elementwise -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Fields -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.InverseTrigonometric -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Literal -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Native -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.OnlineSoftmax -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Power -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Products -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Softmax -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Tensor -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.SoftmaxReplay
public import TorchLean.Verify.RuntimeApprox.Roundoff.Routes
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Composite -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Movement -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Ordering -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.ReduceOrder -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Reduction -- shake: keep
public meta import Lean.Elab.DeclarationRange
public meta import TorchLean.Tensor.Tactic.Init
public import TorchLean.Tensor.Tactic.Init

/-!
# Roundoff coverage of registered operators

`#roundoff_coverage family := operator, ...` runs `roundoff` on every route of the declarations it
is given, as `TorchLean.Verify.RuntimeApprox.Roundoff.Routes` reads them from their code, and
records the outcome of each. A registered operator may also be listed with some attributes fixed, as
`TorchLean.Op.reduce (order := .pairwise)`: it then has its routes once more with those attributes
the given terms, named after them and the route (`order .pairwise sum forward`). An entry may also
name a definition it awaits a numerical rule for, as `TorchLean.Op.mulDivJet (k := 2) awaiting
TorchLean.Numeric.QuotientArithmetic.rational`: while no rule mentions that definition, a route that
applies it, directly or through the definitions it uses, is recorded as unsupported without
being analyzed (`coverOperator.awaitedUnsupported?`), since the analysis could only unfold the
definition. The entry `every M` lists the public definitions of the imported modules `M` and under
it whose value is the scalar or a tensor, and that no earlier coverage has recorded
(`moduleFunctions`). It fails with an error when a module whose source lies under `M` in the
package is not imported (`unimportedModules`). A route that applies an already registered operator
specification to local variables shares that specification's outcome.

Each route is analyzed universally over the declaration's shapes and parameters, at one
coordinate of the tensor or at the scalar it computes, for a configured scalar over an arbitrary
format with the hypothesis that the format is IEEE, once for an absolute bound and once for a
mixed bound. A reduction order is the left fold, unless the entry fixes the attribute. The theorem
keeps an instance or a hypothesis of the route, such as the scalar's storage or the hypothesis that
the format is IEEE, only where its statement or proof uses it (`dropUnused`): one without the IEEE
hypothesis holds at every format, the float8 formats whose encodings are not IEEE included. A
successful analysis is declared as a theorem named after the declaration it bounds,
`TorchLean.Roundoff.<declaration>.<route>_<kind>` (`theoremName`), unless the theorem of an earlier
route, in this module or one it imports, has the same statement: the route then records that
theorem (`sameStatement?`), so identical routes, such as the two gradients of `add` or an operator
and the tensor function it applies, share one theorem. Within one command the analyses are
memoized: a route with the same computation and contracts as an earlier route, at the same scalar
and mode, is not analyzed again and records the earlier outcome (`Analyses`). The premises of a
theorem are classified as finite inputs, finite intermediate values, range conditions on inputs,
conditions on computed values and others. A theorem whose budget or reference decodes a computed
value, or whose proof uses an enclosure in place of a rounding theorem, is recorded with that
caveat: it holds, but it is not an a priori bound.

A route that reads an index, an integer word or a Boolean, such as the indices of a sort or a
comparison (`Observation`), is read exactly instead (`coverDiscrete`). Its theorem,
`TorchLean.Roundoff.<declaration>.<route>_exact`, says that the entry is the one computed from the
real values of the inputs, under the hypothesis that the inputs it reads are finite where the proof
uses it: between finite configured values, between finite native `Float32` values (whose real
values are those of their binary32 imports), and between any rounded reals, a comparison or a
classification is the one of their real values (`Discrete`). The record of the mixed mode is the
absolute one. A selection of two indices that an ordered fold applies partially
(`ReduceOrder.pick`) is read as its definition, so that the reading compares the entries
themselves.

A configured route whose analysis exceeds the heartbeat budget of a declaration is analyzed once
more when the operations its definitions call have propagation theorems. A route whose first
analysis succeeds is not analyzed again and keeps its theorem. A propagation theorem is the analysis
of a route of such an operation, found within two levels of tensor-returning definitions, under the
hypothesis that each input tensor or scalar lies within real budgets of real references, so that its
reference reads those references instead of the input. An input tensor that its statement reads at
one coordinate only, as `TorchLean.Normalization.normalizedFibers` reads its scale and shift at the
broadcast position of the output coordinate, is bounded at that coordinate alone, with a real
reference and real budgets (`localizeBounds`); one read at several coordinates, or otherwise, keeps
its bound at every coordinate. The second analysis applies these
theorems as rules and supplies their hypotheses from the analysis of the arguments. A proof that
takes one of them from its own conditions, as `roundoff` binds the premises it does not discharge,
is rejected. The second analysis and the reading of its proof each have a heartbeat budget of their
own.
The propagation theorems and auxiliary lemmas a proof uses, directly or through those it keeps, are
declared with it. A propagation theorem whose statement an earlier one has, generated in the module
or declared in it or in one it imports, is not declared again: the composite applies the earlier
one (`recordPropagation`), whose own arms and primitive theorems it reads, as the declaring module
recorded them (`propagationExtension`). Its record names the propagation theorems, inherits their
primitive theorems and says whether its reference decodes a computed value.
`#roundoff_propagation mode := operation, ...` declares the propagation theorems of every
configured route of the listed operations in one mode, absolute or mixed, outside any composite,
each unless an earlier one has its statement.

A declaration may take functions over the scalar, such as the fields of the operator specifications
that `TorchLean.VJPOp.compose` composes, or the fields of a capability instance the scalar does not
provide, such as the `InverseTrig` of `TorchLean.Tensor.atan2`. A route that applies one is analyzed
under a contract for it: a real model, a domain on the arguments' real values and budgets, each a
variable of the theorem, and the hypothesis that at finite arguments in the domain its result is
finite with mixed error `(u, η)` against the model, or in absolute analysis differs from the model
by at most `ε`. Its arguments are scalars, tensors, vectors `ι → α` and pairs of these, read at
each coordinate and part, and data without the scalar, such as the exponent of `Frexp.ldexp` or the
function and the derivative orders of `SpecialFunctions.deriv`, which the model and the domain
take unchanged and on which the types of later arguments may depend. Mixed analysis reads the
hypothesis as it reads a generated theorem. The theorem keeps the contracts its proof uses. They
are recorded as the premise class `function contract`, and the conditions on their domains as
`contract domain`. Such a theorem holds for every function that meets its contract and says nothing
about one that does not. A native `Float32` route reads the arguments and results of a contract
through their binary32 imports, and a rounded FP32 route through `NF.val`, with no finiteness
premise: a rounded real is a real number. The functions of Lean's `Float32` that call the host's C
library, such as `Float32.exp`, are opaque constants, and a native route that applies one is
analyzed under its contract too, with the real function it computes as the fixed model
(`hostFunctions`): its domain and budgets stand for the accuracy that the host library documents.

A command first runs without analyzing anything, recording the routes it would analyze, and then
analyzes them in that order (`Prefetch`): a route of a scalar and mode that the command has analyzed
a route of in its own thread takes an analysis started in a task of its own ahead of it, at most
`analysesAhead` at a time, from the environment the command had then. The route adopts the
declarations, messages and traces of that analysis as if it had run in the command's thread
(`adoptAnalysis`). The analyses run in parallel, each counting the recursion depths it caught on
its own, so that what it keeps does not depend on the others; the second analyses of the routes
over the heartbeat budget, and those of native routes without the host contracts, run in the
command's thread.

Each analysis that finds a theorem is recorded for later builds of the module, in the directory
`roundoff-routes` of the build (`saveRecord`): the statement and proof of the theorem with the
declarations of the module that these use and what is found of the theorem but its printed reference
(`Description`). A later build takes the record of a route instead of analyzing it again when the
record has the route's computation and key (`recordKey`): the Lean version, the content hashes of
what the module loads of the imported modules other than TorchLean's and of those of TorchLean
under `TorchLean.Verify.RuntimeApprox` (FloatLib, Mathlib, the rules and this analysis), which an
edit of their documentation keeps, the meaning of the definitions of TorchLean and FloatLib the
computation uses, the rules registered and the options. The kernel checks the theorem of a record,
and a record that no longer checks gives way to an analysis. A simplification lemma or an instance
of TorchLean outside these is not part of the key; with the environment variable
`TORCHLEAN_ROUNDOFF_FRESH` set, every route is analyzed again. A failed analysis is not recorded,
and every build analyzes its route again: nothing checks a failure, and the key leaves out some of
what can decide the route, such as the propagation theorems of the imported modules and the
statements of the rules this module registers. The record of a route that the propagation theorems
of its callees decide keeps those its proof applies: an imported one by name, and one this module
generated with its statement, proof and auxiliary lemmas, which a later build declares before the
route's theorem.

The analysis also uses the rules of thirteen modules in `Rules/`. `Tensor` has the tensor reads and
shape casts, `Softmax` the softmax reads, `OnlineSoftmax` the bounds of the online softmax schedule,
`Products` the replays of scaled products and `Movement` the data-movement reads. `Ordering` has the
cumulative products, extrema and sorts, `Reduction` the reductions and scatters, `Composite` the
composites along any axes and `Broadcast` the bounds on broadcast reductions at each backend.
`Convolution` has the convolution and pooling reads, `Literal` the literals, `Power` the powers and
`Elementwise` the elementwise reads, the exact integral roundings and the reads of the rounded
reals. It also uses the softmax normalization and pullback of
`TorchLean.Verify.RuntimeApprox.Roundoff.SoftmaxReplay`.

Native `Float32`, read into binary32 through `ExecFloat.Binary.ofFloat32`, and the rounded reals
`Rounded .binary32` are analyzed once each, for an absolute bound (`CoverageScalar.modes`).
The entries are stored in an environment extension, which the coverage check of
`scripts/checks/Library.lean` reads.
-/

public section

namespace TorchLean.Roundoff

/-- A bound at `t` on `f` against `r` gives the bound at every point on `f` against `f` updated to
`r` at `t`, within the budget `e` at `t` and `0` elsewhere. -/
theorem abs_sub_update_le {C : Sort*} [DecidableEq C] (f : C → ℝ) (t : C) {r e : ℝ}
    (h : |f t - r| ≤ e) (c : C) :
    |f c - Function.update f t r c| ≤ Function.update (fun _ => (0 : ℝ)) t e c := by
  rcases eq_or_ne c t with rfl | hc
  · simpa using h
  · simp [Function.update_of_ne hc]

/-- A mixed error at `t` of `f` against `r` gives the mixed error at every point of `f` against `f`
updated to `r` at `t`, within the budgets `ρ` and `α` at `t` and `0` elsewhere. -/
theorem mixedError_update {C : Sort*} [DecidableEq C] (f : C → ℝ) (t : C) {r ρ α : ℝ}
    (h : FloatLib.Numerics.MixedError (f t) r ρ α) (c : C) :
    FloatLib.Numerics.MixedError (f c) (Function.update f t r c)
      (Function.update (fun _ => (0 : ℝ)) t ρ c) (Function.update (fun _ => (0 : ℝ)) t α c) := by
  rcases eq_or_ne c t with rfl | hc
  · simpa using h
  · simp [Function.update_of_ne hc]

/-! ### Discrete readings

A discrete route reads its comparisons through these: at finite configured and native `Float32`
values, and at every rounded real, a comparison or a classification is the one of the real
values. -/

namespace Discrete

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Floats.Formats.Flocq

/-- A selection of two indices by `move` is its definition, applied or not, so that the reading of
a fold of `ReduceOrder.pick move value` compares the entries of `value`, which the finiteness
hypotheses read, and not the arguments of `move`. -/
theorem pick_eq {γ : Type*} {n : Nat} (move : γ → γ → Bool) (value : Fin n → γ) :
    Tensor.ReduceOrder.pick move value = fun a b =>
      if a ≤ b then (if move (value a) (value b) then b else a)
      else if move (value b) (value a) then a else b :=
  rfl

section Configured

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- Between finite configured values, `<` is the order of their real values. -/
theorem decide_lt {a b : Value} [Decidable (a < b)] (ha : ExecFloat.Binary.isFinite a = true)
    (hb : ExecFloat.Binary.isFinite b = true) :
    decide (a < b) = decide (ExecFloat.Binary.toReal a < ExecFloat.Binary.toReal b) :=
  decide_eq_decide.mpr (ExecFloat.Binary.lt_iff_toReal_lt ha hb)

/-- Between finite configured values, `≤` is the order of their real values. -/
theorem decide_le {a b : Value} [Decidable (a ≤ b)] (ha : ExecFloat.Binary.isFinite a = true)
    (hb : ExecFloat.Binary.isFinite b = true) :
    decide (a ≤ b) = decide (ExecFloat.Binary.toReal a ≤ ExecFloat.Binary.toReal b) :=
  decide_eq_decide.mpr (ExecFloat.Binary.le_iff_toReal_le ha hb)

/-- Between finite configured values, `==` is the equality of their real values. -/
theorem beq {a b : Value} (ha : ExecFloat.Binary.isFinite a = true)
    (hb : ExecFloat.Binary.isFinite b = true) :
    (a == b) = decide (ExecFloat.Binary.toReal a = ExecFloat.Binary.toReal b) :=
  ExecFloat.Binary.beq_eq_decide_toReal_eq ha hb

/-- A finite configured value is not a NaN (`Roundoff.isNaN_eq_false_of_isFinite`). -/
theorem isNaN {a : Value} (ha : ExecFloat.Binary.isFinite a = true) : Algebraic.isNaN a = false :=
  isNaN_eq_false_of_isFinite ha

/-- A finite configured value is not an infinity (`Roundoff.isInf_eq_false_of_isFinite`). -/
theorem isInf {a : Value} (ha : ExecFloat.Binary.isFinite a = true) : Algebraic.isInf a = false :=
  isInf_eq_false_of_isFinite ha

end Configured

section Native

open ExecFloat.Binary (ofFloat32)

/-- Between finite native `Float32` values, `<` is the order of the real values of their binary32
imports (`lt_iff_toReal_ofFloat32_lt`). -/
theorem decide_lt_native {a b : Float32} [Decidable (a < b)] (ha : a.isFinite = true)
    (hb : b.isFinite = true) :
    decide (a < b) = decide (ExecFloat.Binary.toReal (ofFloat32 a : Binary32) <
      ExecFloat.Binary.toReal (ofFloat32 b : Binary32)) :=
  decide_eq_decide.mpr (lt_iff_toReal_ofFloat32_lt ha hb)

/-- Between finite native `Float32` values, `≤` is the order of the real values of their binary32
imports (`le_iff_toReal_ofFloat32_le`). -/
theorem decide_le_native {a b : Float32} [Decidable (a ≤ b)] (ha : a.isFinite = true)
    (hb : b.isFinite = true) :
    decide (a ≤ b) = decide (ExecFloat.Binary.toReal (ofFloat32 a : Binary32) ≤
      ExecFloat.Binary.toReal (ofFloat32 b : Binary32)) :=
  decide_eq_decide.mpr (le_iff_toReal_ofFloat32_le ha hb)

/-- Between finite native `Float32` values, `==` is the equality of the real values of their
binary32 imports: core's comparison of the unpacked models is the one of the real values
(`compare_toModel_eq`). -/
theorem beq_native {a b : Float32} (ha : a.isFinite = true) (hb : b.isFinite = true) :
    (a == b) = decide (ExecFloat.Binary.toReal (ofFloat32 a : Binary32) =
      ExecFloat.Binary.toReal (ofFloat32 b : Binary32)) := by
  rw [← ExecFloat.Binary.isFinite_ofFloat32] at ha hb
  unfold ExecFloat.Binary.isFinite at ha hb
  unfold ExecFloat.Binary.toReal
  change (a.toModel.unpack.compare b.toModel.unpack == some .eq) = _
  rw [unpack_eq_toModel_ofFloat32, unpack_eq_toModel_ofFloat32,
    compare_toModel_eq (by decide) ha hb, Bool.eq_iff_iff, beq_iff_eq, Option.some.injEq,
    compare_eq_iff_eq, decide_eq_true_iff]

/-- A finite native `Float32` value is not a NaN. -/
theorem isNaN_native {a : Float32} (ha : a.isFinite = true) : Algebraic.isNaN a = false := by
  change a.toModel.unpack.isNaN = false
  change a.toModel.unpack.isFinite = true at ha
  revert ha
  cases a.toModel.unpack <;> simp [Float.Model.UnpackedFloat.isFinite,
    Float.Model.UnpackedFloat.isNaN]

/-- A finite native `Float32` value is not an infinity. -/
theorem isInf_native {a : Float32} (ha : a.isFinite = true) : Algebraic.isInf a = false := by
  change a.toModel.unpack.isInf = false
  change a.toModel.unpack.isFinite = true at ha
  revert ha
  cases a.toModel.unpack <;> simp [Float.Model.UnpackedFloat.isFinite,
    Float.Model.UnpackedFloat.isInf]

end Native

variable {β : FloatLib.Numerics.Radix} {fexp : ℤ → ℤ} {rnd : ℝ → ℤ}

/-- A rounded real is less than another when its value is. -/
theorem decide_lt_val {a b : NF β fexp rnd} [Decidable (a < b)] :
    decide (a < b) = decide (a.val < b.val) :=
  decide_eq_decide.mpr Iff.rfl

/-- A rounded real is at most another when its value is. -/
theorem decide_le_val {a b : NF β fexp rnd} [Decidable (a ≤ b)] :
    decide (a ≤ b) = decide (a.val ≤ b.val) :=
  decide_eq_decide.mpr Iff.rfl

/-- Two rounded reals are equal when their values are. -/
theorem beq_val (a b : NF β fexp rnd) : (a == b) = decide (a.val = b.val) := by
  rw [Bool.eq_iff_iff, beq_iff_eq, decide_eq_true_iff]
  exact ⟨congrArg NF.val, fun h => by cases a; cases b; cases h; rfl⟩

variable [ValidExp fexp]

/-- A rounded real is not a NaN. -/
theorem isNaN_val (a : NF β fexp rnd) : Algebraic.isNaN a = false := by
  simp [Algebraic.isNaN]

/-- A rounded real is not an infinity: `a - a` is the rounded `0`. -/
theorem isInf_val (a : NF β fexp rnd) : Algebraic.isInf a = false := by
  have h : a - a = 0 := congrArg (NF.ofReal (β := β) (fexp := fexp) (rnd := rnd)) (sub_self a.val)
  simp [Algebraic.isInf, h]

end Discrete

end TorchLean.Roundoff

end

public meta section

namespace TorchLean.Roundoff

open Lean Meta Elab Term Command
open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats.Formats.BinaryInterchange.Roundoff
  (caughtDepths conjuncts decodedValue? isFiniteness mentions normalizeRule primitiveRoundings
    primitiveEnclosures roundoffRules Session)

/-- The outcome of analyzing one route. -/
inductive CoverageStatus where
  /-- A theorem without premises whose reference and budget decode inputs only. -/
  | proved
  /-- A theorem with premises or caveats, each recorded. -/
  | conditional
  /-- The analysis found an operation without a numerical rule. -/
  | unsupported
  /-- The analysis stopped for another reason. -/
  | failed
  deriving Inhabited, BEq

/-- The record of one analyzed route. -/
structure CoverageEntry where
  /-- The family the operator is registered in. -/
  family : Name
  /-- The registered declaration. -/
  operator : Name
  /-- The route, or `none` for the outcome of a declaration that has no route analyzed. -/
  route : Option RouteName := none
  /-- The scalar the route was analyzed for. -/
  scalar : String
  /-- `absolute` or `mixed`. -/
  mode : String
  /-- The outcome of the analysis. -/
  status : CoverageStatus
  /-- The generated theorem, or `.anonymous`. -/
  evidence : Name := .anonymous
  /-- The real reference of the generated bound, pretty-printed. -/
  reference : String := ""
  /-- The number of distinct subterms of the generated budgets, or `0` when each is the numeral
  `0`. -/
  budgetSize : Nat := 0
  /-- The number of premises of each class. -/
  premiseCounts : Array (String × Nat) := #[]
  /-- Why the theorem is weaker than an a priori bound. -/
  caveats : Array String := #[]
  /-- The primitive theorems the proof uses: correctly rounded functions and enclosures. -/
  primitives : Array Name := #[]
  /-- Whether the proof uses the hypothesis that the format is IEEE, which the theorem then
  keeps. -/
  usesIEEE : Bool := false
  /-- The functions the declaration takes whose contracts the theorem assumes. -/
  functions : Array String := #[]
  /-- The analysis' message for an unsupported or failed route. -/
  reason : String := ""
  /-- The operator specification and route whose outcome this route shares. -/
  link? : Option (Name × RouteName) := none
  /-- The generated theorems of other routes that the proof applies as rules. -/
  propagations : Array Name := #[]
  deriving Inhabited

/-- The text of the route of `entry` (`RouteName.render`), empty when it has none. -/
def CoverageEntry.routeText (entry : CoverageEntry) : String :=
  (entry.route.map (·.render)).getD ""

/-- The routes analyzed by `#roundoff_coverage`, in the order they were analyzed. -/
initialize coverageExtension :
    SimplePersistentEnvExtension CoverageEntry (Array CoverageEntry) ←
  registerSimplePersistentEnvExtension {
    addEntryFn := Array.push
    addImportedFn := fun modules => modules.foldl (· ++ ·) #[] }

/-! ## Function contracts -/

/-- A value a function variable takes or returns. -/
inductive ValueKind where
  /-- The scalar. -/
  | scalar
  /-- A tensor of `shape` over the scalar. -/
  | tensor (shape : Expr)
  /-- A function from `index`, a type without the scalar, to the scalar, such as `Fin n → α`. -/
  | vector (index : Expr)
  /-- A pair of such values. -/
  | pair (first second : ValueKind)
  /-- A value of a type without the scalar, such as an exponent, the name of a function or the
  orders of a derivative: a contract passes it to the model as it is. -/
  | data
  deriving Inhabited

/-- `kind` with `f` applied to its shapes and index types. -/
def ValueKind.map (f : Expr → Expr) : ValueKind → ValueKind
  | .tensor shape => .tensor (f shape)
  | .vector index => .vector (f index)
  | .pair first second => .pair (first.map f) (second.map f)
  | kind => kind

/-- The kind of the values of `type` over `scalar`, if it has one. -/
partial def valueKind? (scalar type : Expr) : MetaM (Option ValueKind) := do
  if ← withReducible (isDefEq type scalar) then return some .scalar
  let type ← whnfR type
  if type.isAppOfArity ``Tensor 3 then
    if ← withReducible (isDefEq type.getAppArgs[0]! scalar) then
      return some (.tensor type.getAppArgs[1]!)
  if type.isAppOfArity ``Prod 2 then
    let some first ← valueKind? scalar type.appFn!.appArg! | return none
    let some second ← valueKind? scalar type.appArg! | return none
    if first matches .data && second matches .data then return some .data
    return some (.pair first second)
  let holdsScalar (term : Expr) := (term.find? (· == scalar)).isSome
  if let .forallE _ index codomain _ := type then
    if !codomain.hasLooseBVars && !holdsScalar index then
      if ← withReducible (isDefEq codomain scalar) then return some (.vector index)
  return if holdsScalar type then none else some .data

/-- A function that a route may apply and that the declaration takes as a parameter: a variable or
a field of a structure variable, from scalars, tensors and vectors over the scalar, pairs of them
and data to one scalar, tensor or vector, selected by pair projections from its result. -/
structure FunctionComponent where
  /-- The variable, or the field of a structure variable. -/
  function : Expr
  /-- The type and kind of each of its arguments, over the arguments before it as loose bound
  variables: a type may depend on earlier data, as `Fin n → α` on `n`. -/
  parameters : Array (Expr × ValueKind)
  /-- The pair projections selecting the value from its result, the first applied first. -/
  projections : Array Nat
  /-- The kind of the selected value, a scalar, a tensor or a vector, over all the arguments. -/
  resultKind : ValueKind
  /-- The function as the record names it, such as `f`, `g.forward` or `backward.1`. -/
  label : String
  /-- The prefix of the names of its contract's variables. -/
  stem : String

/-- The scalars, tensors and vectors in a result of kind `kind`, with the pair projections that
select them and the suffixes of their labels and stems. -/
private def selections : ValueKind → Array (Array Nat × String × String × ValueKind)
  | .pair first second =>
    (selections first).map (fun (path, label, stem, kind) =>
        (#[0] ++ path, ".1" ++ label, "Fst" ++ stem, kind)) ++
      (selections second).map fun (path, label, stem, kind) =>
        (#[1] ++ path, ".2" ++ label, "Snd" ++ stem, kind)
  | .data => #[]
  | kind => #[(#[], "", "", kind)]

/-- The components of `function` when it maps values of kinds over `scalar`, one of them at least
holding the scalar, to such a value. The type of an argument and of the result may depend on
earlier data only. -/
def functionComponents (scalar function : Expr) (label stem : String) :
    MetaM (Array FunctionComponent) := do
  forallTelescope (← inferType function) fun arguments result => do
    let mut data : Array FVarId := #[]
    let mut parameters := #[]
    for h : index in [:arguments.size] do
      let argument := arguments[index]
      let type ← inferType argument
      let known := data
      if type.hasAnyFVar fun id => arguments.any (·.fvarId! == id) && !known.contains id then
        return #[]
      let some kind ← valueKind? scalar type | return #[]
      if kind matches .data then data := data.push argument.fvarId!
      parameters := parameters.push
        (type.abstractRange index arguments, kind.map (·.abstractRange index arguments))
    if parameters.all (·.2 matches .data) then return #[]
    let known := data
    if result.hasAnyFVar fun id => arguments.any (·.fvarId! == id) && !known.contains id then
      return #[]
    let some kind ← valueKind? scalar result | return #[]
    let kind := kind.map (·.abstract arguments)
    return (selections kind).map fun (projections, labelSuffix, stemSuffix, result) =>
      { function, parameters, projections, resultKind := result, label := label ++ labelSuffix
        stem := stem ++ stemSuffix }

/-- The function components of a variable of the declaration: the variable itself, or the fields
of a structure variable that is not a tensor. A class is taken only when `capability` is set: an
instance of a class of scalar functions, such as `InverseTrig`, that the scalar does not provide is
a variable of the route, and its fields are functions it applies. -/
def variableComponents (scalar parameter : Expr) (capability : Bool := false) :
    MetaM (Array FunctionComponent) := do
  let name := (← parameter.fvarId!.getUserName).eraseMacroScopes.toString
  let direct ← functionComponents scalar parameter name name
  unless direct.isEmpty do return direct
  let type ← whnfR (← inferType parameter)
  if (← valueKind? scalar type).isSome then return #[]
  let some owner := type.getAppFn.constName? | return #[]
  let environment ← getEnv
  unless isStructure environment owner && (capability || !isClass environment owner) do
    return #[]
  (getStructureFields environment owner).mapIdx (·, ·) |>.flatMapM fun (index, field) =>
    functionComponents scalar (.proj owner index parameter) s!"{name}.{field}"
      (name ++ field.toString.capitalize)

/-- Run `k` on new variables `x`, `y`, `z`, `w`, `x5`, … for the arguments of `component`, with
their kinds. -/
private def withParameters {α : Type} (component : FunctionComponent)
    (k : Array Expr → Array ValueKind → TermElabM α) : TermElabM α :=
  go component.parameters.toList #[] #[]
where
  go : List (Expr × ValueKind) → Array Expr → Array ValueKind → TermElabM α
    | [], arguments, kinds => k arguments kinds
    | (type, kind) :: rest, arguments, kinds =>
      let index := arguments.size
      withLocalDeclD (#[`x, `y, `z, `w][index]?.getD (.mkSimple s!"x{index + 1}"))
          (type.instantiateRev arguments) fun argument =>
        go rest (arguments.push argument) (kinds.push (kind.map (·.instantiateRev arguments)))

/-- The finiteness premise and the real value of a scalar of `backend`: the binary value
`CoverageScalar.encode` gives, or a rounded real, which is finite and has no such premise. -/
private def decodeScalar (backend : CoverageScalar) (value : Expr) :
    TermElabM (Option Expr × Expr) := do
  if backend matches .rounded then return (none, ← backend.decode value)
  let binary ← backend.encode value
  return (some (← Roundoff.Tuple.finiteness binary), ← mkAppM ``ExecFloat.Binary.toReal #[binary])

/-- The finiteness premises and the real value of an argument of kind `kind`: for a tensor or a
vector, the finiteness of each coordinate and the function decoding its coordinates, for a pair
those of its parts, and data as it is. -/
private partial def decodeArgument (backend : CoverageScalar) (kind : ValueKind)
    (argument : Expr) : TermElabM (Array Expr × Expr) := do
  let pointwise (index : Expr) (read : Expr → TermElabM Expr) :
      TermElabM (Array Expr × Expr) :=
    withLocalDeclD `j index fun coordinate => do
      let (finite?, value) ← decodeScalar backend (← read coordinate)
      return (← finite?.toArray.mapM (mkForallFVars #[coordinate] ·),
        ← mkLambdaFVars #[coordinate] value)
  match kind with
  | .scalar => do
    let (finite?, value) ← decodeScalar backend argument
    return (finite?.toArray, value)
  | .tensor shape =>
    pointwise (← mkAppM ``Shape.Coord #[shape]) fun coordinate =>
      mkAppM ``Tensor.get #[argument, coordinate]
  | .vector index => pointwise index fun coordinate => pure (mkApp argument coordinate)
  | .pair first second => do
    let (firstPremises, firstValue) ← decodeArgument backend first
      (← mkAppM ``Prod.fst #[argument])
    let (secondPremises, secondValue) ← decodeArgument backend second
      (← mkAppM ``Prod.snd #[argument])
    return (firstPremises ++ secondPremises, ← mkAppM ``Prod.mk #[firstValue, secondValue])
  | .data => return (#[], argument)

/-- The type of the real value of an argument of kind `kind` and type `type`. -/
private partial def realType (kind : ValueKind) (type : Expr) : TermElabM Expr := do
  let real := Lean.mkConst ``Real
  match kind with
  | .scalar => pure real
  | .tensor shape => mkArrow (← mkAppM ``Shape.Coord #[shape]) real
  | .vector index => mkArrow index real
  | .pair first second =>
    let type ← whnfR type
    mkAppM ``Prod #[← realType first type.appFn!.appArg!, ← realType second type.appArg!]
  | .data => pure type

/-- The contract of `component` for its real `model`, its `domain` and its budgets: at finite
arguments whose real values are in the domain, the selected value, at each coordinate of a tensor
or a vector, is finite with mixed error `(u, η)` against the model, or in absolute analysis
differs from it by at most `ε`. A scalar is read as `decodeScalar` reads it, data as it is. -/
private def contractStatement (mixed : Bool) (backend : CoverageScalar)
    (component : FunctionComponent) (model domain : Expr) (budgets : Array Expr) :
    TermElabM Expr := do
  withParameters component fun arguments kinds => do
    let mut premises := #[]
    let mut decoded := #[]
    for argument in arguments, kind in kinds do
      let (finite, value) ← decodeArgument backend kind argument
      premises := premises ++ finite
      decoded := decoded.push value
    let mut result := mkAppN component.function arguments
    for projection in component.projections do
      result ← mkAppM (if projection == 0 then ``Prod.fst else ``Prod.snd) #[result]
    let bound (value reference : Expr) : TermElabM Expr := do
      let (finite?, observed) ← decodeScalar backend value
      if mixed then
        let error ← mkAppM ``FloatLib.Numerics.MixedError
          #[observed, reference, budgets[0]!, budgets[1]!]
        match finite? with
        | some finite => mkAppM ``And #[finite, error]
        | none => pure error
      else
        mkAppM ``LE.le #[← mkAppM ``abs #[← mkAppM ``HSub.hSub #[observed, reference]],
          budgets[0]!]
    let pointwise (index : Expr) (read : Expr → TermElabM Expr) : TermElabM Expr :=
      withLocalDeclD `i index fun coordinate => do
        let value ← read coordinate
        let point := decoded.push coordinate
        mkForallFVars #[coordinate] (← mkArrow (mkAppN domain point).headBeta
          (← bound value (mkAppN model point).headBeta))
    let conclusion ← match component.resultKind.map (·.instantiateRev arguments) with
      | .tensor shape => do
        pointwise (← mkAppM ``Shape.Coord #[shape]) fun coordinate =>
          mkAppM ``Tensor.get #[result, coordinate]
      | .vector index => pointwise index fun coordinate => pure (mkApp result coordinate)
      | _ => do
        mkArrow (mkAppN domain decoded).headBeta (← bound result (mkAppN model decoded).headBeta)
    mkForallFVars arguments (← premises.foldrM (fun premise body => mkArrow premise body)
      conclusion)

/-- Run `k` on the variables of the contract of `component`, its hypothesis last. They are a real
model, unless `model?` fixes it, and a domain over the real values of the arguments, data as they
are, and the coordinate of a tensor or vector result, the mixed budgets `(u, η)` or in absolute
analysis the bound `ε`, and the contract. A scalar is read as `decodeScalar` reads it. -/
def withContract {α : Type} (mixed : Bool) (backend : CoverageScalar)
    (component : FunctionComponent) (model? : Option Expr) (k : Array Expr → TermElabM α) :
    TermElabM α := do
  let real := Lean.mkConst ``Real
  -- The types of the arguments' real values, over the arguments before them as `parameters`.
  let decoded ← withParameters component fun arguments kinds =>
    (Array.range arguments.size).mapM fun index => do
      let type ← realType kinds[index]! (← inferType arguments[index]!)
      return type.abstractRange index arguments
  let over (codomain : Expr) : TermElabM Expr := withParameters component fun arguments kinds => do
    let codomain ← match component.resultKind.map (·.instantiateRev arguments) with
      | .tensor shape => do mkArrow (← mkAppM ``Shape.Coord #[shape]) codomain
      | .vector index => mkArrow index codomain
      | _ => pure codomain
    -- Data that a later type depends on is bound by name, as the function binds it.
    (Array.range arguments.size).foldrM (init := codomain) fun index codomain => do
      let argument := arguments[index]!
      if kinds[index]! matches .data && codomain.containsFVar argument.fvarId! then
        mkForallFVars #[argument] codomain
      else mkArrow (decoded[index]!.instantiateRev (arguments.extract 0 index)) codomain
  let name (suffix : String) : Name := .mkSimple (component.stem ++ suffix)
  let withBudgets (body : Array Expr → TermElabM α) : TermElabM α :=
    if mixed then
      withLocalDeclD (name "Relative") real fun relative =>
        withLocalDeclD (name "Absolute") real fun absolute => body #[relative, absolute]
    else withLocalDeclD (name "Error") real fun error => body #[error]
  let withModel (body : Array Expr → Expr → TermElabM α) : TermElabM α := do
    match model? with
    | some model => body #[] model
    | none => withLocalDeclD (name "Model") (← over real) fun model => body #[model] model
  withModel fun modelBinders model => do
  withLocalDeclD (name "Domain") (← over (mkSort .zero)) fun domain => do
  withBudgets fun budgets => do
  withLocalDeclD (name "Contract")
      (← contractStatement mixed backend component model domain budgets)
    fun contract => k (modelBinders.push domain ++ budgets.push contract)

/-- Bind the contracts of `components`, each with its fixed model if it has one, in turn and run
`k` on their variables. -/
private def bindContracts {α : Type} (mixed : Bool) (backend : CoverageScalar) :
    List (FunctionComponent × Option Expr) → Array (Array Expr) →
      (Array (Array Expr) → TermElabM α) → TermElabM α
  | [], bound, k => k bound
  | (component, model?) :: rest, bound, k =>
    withContract mixed backend component model? fun binders =>
      bindContracts mixed backend rest (bound.push binders) k

/-- Lean's `Float32` functions that call the host's C library, such as `expf`, each with the real
function it computes. In Lean's library they are opaque `extern` constants, which no law reads, so
a native route that applies one is analyzed under its contract against this model: the accuracy
the host library documents, which Lean does not check. `Float32.round` is C's `roundf`, which
rounds half away from zero. -/
def hostFunctions : TermElabM (Array (Name × Expr)) := do
  let models : Array (Name × Term) := #[
    (``Float32.exp, ← `(Real.exp)), (``Float32.exp2, ← `(fun x : ℝ => (2 : ℝ) ^ x)),
    (``Float32.log, ← `(Real.log)), (``Float32.log2, ← `(Real.logb 2)),
    (``Float32.log10, ← `(Real.logb 10)), (``Float32.pow, ← `(fun x y : ℝ => x ^ y)),
    (``Float32.cbrt, ← `(TorchLean.cbrt)), (``Float32.sin, ← `(Real.sin)),
    (``Float32.cos, ← `(Real.cos)), (``Float32.tan, ← `(Real.tan)),
    (``Float32.asin, ← `(Real.arcsin)), (``Float32.acos, ← `(Real.arccos)),
    (``Float32.atan, ← `(Real.arctan)),
    (``Float32.atan2, ← `(fun y x : ℝ => Complex.arg ⟨x, y⟩)),
    (``Float32.sinh, ← `(Real.sinh)), (``Float32.cosh, ← `(Real.cosh)),
    (``Float32.tanh, ← `(Real.tanh)), (``Float32.asinh, ← `(Real.arsinh)),
    (``Float32.acosh, ← `(Real.arcosh)), (``Float32.atanh, ← `(Real.artanh)),
    (``Float32.floor, ← `(fun x : ℝ => (⌊x⌋ : ℝ))), (``Float32.ceil, ← `(fun x : ℝ => (⌈x⌉ : ℝ))),
    (``Float32.round,
      ← `(fun x : ℝ => if x < 0 then -(⌊-x + 1 / 2⌋ : ℝ) else (⌊x + 1 / 2⌋ : ℝ)))]
  models.mapM fun (name, model) => do
    let model ← elabTerm model none
    synthesizeSyntheticMVarsNoPostponing
    return (name, ← instantiateMVars model)

/-- `statement`, built when the next macro scope was `start` and taking `count` of them, with the
macro scopes of its binder names that building it took moved to those building it now would take,
and the next macro scope moved past them: a statement a cache keeps is the one building it again
would give. -/
def takeScopes (statement : Expr) (start count : Nat) : CoreM Expr := do
  let now := (← getThe Core.State).nextMacroScope
  modifyThe Core.State fun state => { state with nextMacroScope := now + count }
  if now == start then return statement
  let move (name : Name) : Name :=
    if !name.hasMacroScopes then name else
      let view := extractMacroScopes name
      { view with scopes := view.scopes.map fun scope =>
          if start ≤ scope && scope < start + count then scope - start + now else scope }.review
  Core.transform statement (post := fun
    | .forallE name type body info => return .done (.forallE (move name) type body info)
    | .lam name type body info => return .done (.lam (move name) type body info)
    | .letE name type value body nondep =>
      return .done (.letE (move name) type value body nondep)
    | e => return .done e)

/-- The contracts of function components that `withCachedContract` built, by mode, backend,
scalar, function type, projections, label and stem: the statement `fun f => ∀ variables, True`,
the number of variables, the macro scope its build started at and the scopes it took. -/
initialize variableContracts :
    IO.Ref (Std.HashMap (Bool × String × Expr × Expr × Array Nat × String × String)
      (Expr × Nat × Nat × Nat)) ← IO.mkRef {}

/-- `withContract mixed backend component none k`, from the statement that `variableContracts`
keeps of the contract of a component of the same type and kind, built once, when the type of its
function is closed. -/
def withCachedContract {α : Type} (mixed : Bool) (backend : CoverageScalar) (scalar : Expr)
    (component : FunctionComponent) (k : Array Expr → TermElabM α) : TermElabM α := do
  let type ← instantiateMVars (← inferType component.function)
  if type.hasFVar || type.hasMVar || type.hasLevelMVar then
    return ← withContract mixed backend component none k
  let key := (mixed, backend.label, scalar, type, component.projections, component.label,
    component.stem)
  let (closed, size) ← match (← variableContracts.get)[key]? with
    | some (closed, size, start, count) => pure (← takeScopes closed start count, size)
    | none => do
      let start := (← getThe Core.State).nextMacroScope
      let (closed, size) ← withLocalDeclD `f type fun function => do
        withContract mixed backend { component with function } none fun binders => do
          let statement ← instantiateMVars (← mkForallFVars binders (mkConst ``True))
          return (← mkLambdaFVars #[function] statement, binders.size)
      let count := (← getThe Core.State).nextMacroScope - start
      unless closed.hasMVar || closed.hasLevelMVar do
        variableContracts.modify (·.insert key (closed, size, start, count))
      pure (closed, size)
  forallBoundedTelescope (mkApp closed component.function).headBeta (some size)
    fun binders _ => k binders

/-- `withCachedContract` for each of `components` in turn. -/
private def bindCachedContracts {α : Type} (mixed : Bool) (backend : CoverageScalar)
    (scalar : Expr) : List FunctionComponent → Array (Array Expr) →
      (Array (Array Expr) → TermElabM α) → TermElabM α
  | [], bound, k => k bound
  | component :: rest, bound, k =>
    withCachedContract mixed backend scalar component fun binders =>
      bindCachedContracts mixed backend scalar rest (bound.push binders) k

/-- The contracts of the `hostFunctions` of native `Float32`, absolute or mixed: the macro scopes
finding their components took, and the statement `∀ variables, True` over the variables of each
contract in turn with the number of variables and the label of each, the macro scope its build
started at and the scopes it took (`withHostContracts`). -/
initialize hostContracts :
    IO.Ref (Std.HashMap Bool (Nat × Expr × Array (Nat × String) × Nat × Nat)) ← IO.mkRef {}

/-- The host contracts of `mixed`: those `hostContracts` keeps, after taking the macro scopes
finding their components took, or their components, found now. -/
def hostComponents (mixed : Bool) :
    TermElabM ((Expr × Array (Nat × String) × Nat × Nat) ⊕
      (Array (FunctionComponent × Option Expr) × Nat)) := do
  let start := (← getThe Core.State).nextMacroScope
  if let some (found, built) := (← hostContracts.get)[mixed]? then
    modifyThe Core.State fun state => { state with nextMacroScope := start + found }
    return .inl built
  let mut owned := #[]
  for (function, model) in ← hostFunctions do
    for component in ← functionComponents (mkConst ``Float32) (mkConst function)
        function.toString function.getString! do
      owned := owned.push (component, some model)
  return .inr (owned, (← getThe Core.State).nextMacroScope - start)

/-- Run `k` on the variables of the host contracts `hostComponents` gave, one array for each, and
their labels: bound now, or introduced again from the statement `hostContracts` keeps. -/
def withHostContracts {α : Type} (mixed : Bool)
    (host : (Expr × Array (Nat × String) × Nat × Nat) ⊕
      (Array (FunctionComponent × Option Expr) × Nat))
    (k : Array (Array Expr) → Array String → TermElabM α) : TermElabM α := do
  let (statement, shapes) : Expr × Array (Nat × String) ← match host with
    | .inl (statement, shapes, start, count) => pure (← takeScopes statement start count, shapes)
    | .inr (owned, found) => do
      let start := (← getThe Core.State).nextMacroScope
      let built ← bindContracts mixed .native owned.toList #[] fun bound => do
        let statement ← instantiateMVars (← mkForallFVars bound.flatten (mkConst ``True))
        return (statement, (owned.zip bound).map fun ((component, _), contract) =>
          (contract.size, component.label))
      let count := (← getThe Core.State).nextMacroScope - start
      unless built.1.hasMVar || built.1.hasLevelMVar do
        hostContracts.modify (·.insert mixed (found, built.1, built.2, start, count))
      pure built
  let count := shapes.foldl (fun count shape => count + shape.1) 0
  forallBoundedTelescope statement (some count) fun introduced _ => do
    let mut bound := #[]
    let mut start := 0
    for (size, _) in shapes do
      bound := bound.push (introduced.extract start (start + size))
      start := start + size
    k bound (shapes.map (·.2))

/-- Run `k` on `computation`, a route of `backend`, with the contracts of the function components of
its variables, each bound after the variable it constrains, and for native `Float32` when `hosted`
those of the `hostFunctions` after all of them, with the positions of the new binders and, for each
contract hypothesis, its position and the function's label. -/
def withContracts {α : Type} (backend : CoverageScalar) (computation : Expr) (mixed : Bool)
    (k : Expr → Array Nat → Array (Nat × String) → TermElabM α) (hosted := true) :
    TermElabM α :=
  lambdaTelescope computation fun arguments body => do
    let scalar ← if backend matches .native then pure (Lean.mkConst ``Float32)
      else inferType body.appArg!
    let mut owned := #[]
    for h : index in [:arguments.size] do
      let argument := arguments[index]
      if ← isProp (← inferType argument) then continue
      let capability := (← argument.fvarId!.getDecl).binderInfo.isInstImplicit
      for component in ← variableComponents scalar argument capability do
        owned := owned.push (index, component)
    -- The host's components are found before the variables' contracts are bound, so that the
    -- macro scopes run as when nothing is cached.
    let host? ← if (backend matches .native) && hosted then some <$> hostComponents mixed
      else pure none
    let withHost (k : Array (Array Expr) → Array String → TermElabM α) : TermElabM α :=
      match host? with
      | some host => withHostContracts mixed host k
      | none => k #[] #[]
    bindCachedContracts mixed backend scalar (owned.toList.map (·.2)) #[] fun bound =>
      withHost fun hostBound hostLabels => do
        let mut binders := #[]
        let mut added := #[]
        let mut hypotheses := #[]
        -- Each contract is bound after the variable it constrains, those of the host after all.
        let place (contract : Array Expr) (label : String) (binders : Array Expr)
            (added : Array Nat) (hypotheses : Array (Nat × String)) :=
          (binders ++ contract, added ++ (Array.range contract.size).map (binders.size + ·),
            hypotheses.push (binders.size + contract.size - 1, label))
        for h : index in [:arguments.size] do
          binders := binders.push arguments[index]
          for ((owner, component), contract) in owned.zip bound do
            if owner != index then continue
            (binders, added, hypotheses) := place contract component.label binders added hypotheses
        for (contract, label) in hostBound.zip hostLabels do
          (binders, added, hypotheses) := place contract label binders added hypotheses
        k (← instantiateMVars (← mkLambdaFVars binders body)) added hypotheses

/-- The positions of the implicit arguments, instances and hypotheses among the local variables
`arguments`, such as the scalar's format, storage plan and storage and the hypothesis that the
format is IEEE: a generated theorem keeps them only where its statement, its proof or the type of
an argument it keeps uses them (`dropUnused`). -/
def optionalArguments (arguments : Array Expr) : MetaM (Array Nat) :=
  (Array.range arguments.size).filterM fun index => do
    let argument := arguments[index]!
    return !(← argument.fvarId!.getDecl).binderInfo.isExplicit ||
      (← isProp (← inferType argument))

/-- `proof` and its type `type`, whose first `arity` binders are the computation's arguments,
without the binders at `optional` that neither uses, with the positions of the binders they keep
and the labels of the contract hypotheses at `hypotheses` among these. -/
def dropUnused (proof type : Expr) (arity : Nat) (optional : Array Nat)
    (hypotheses : Array (Nat × String) := #[]) : MetaM (Expr × Expr × Array Nat × Array String) :=
  lambdaBoundedTelescope proof arity fun arguments body => do
    if arguments.size != arity then
      return (proof, type, Array.range arity, hypotheses.map (·.2))
    let statement ← instantiateForall type arguments
    let mut used := collectFVars (collectFVars {} body) statement
    let mut kept := #[]
    let mut labels := #[]
    for index in (List.range arity).reverse do
      let argument := arguments[index]!
      if optional.contains index && !used.fvarSet.contains argument.fvarId! then continue
      kept := kept.push index
      if let some (_, label) := hypotheses.find? (·.1 == index) then labels := labels.push label
      used := collectFVars used (← instantiateMVars (← inferType argument))
    kept := kept.reverse
    let binders := kept.map (arguments[·]!)
    return (← mkLambdaFVars binders body, ← mkForallFVars binders statement, kept, labels.reverse)

/-! ## Generated statements -/

/-- A local variable, a field or coordinate of one, a literal, the model of one of these, the
binary32 reading `ExecFloat.Binary.ofFloat32` of one of these, or a `match` each of whose
alternatives is one of these, such as a read at an optional source coordinate that is zero in the
padding. The variables an alternative binds are not inputs (`bound`). -/
private partial def isInputRead (value : Expr) (bound : Array Expr := #[]) : MetaM Bool := do
  match value.consumeMData with
  | .fvar id => return !bound.contains (.fvar id) && (← id.getDecl).value?.isNone
  | .proj _ _ source => isInputRead source bound
  | value =>
    if value.isAppOfArity ``Tensor.get 5 then
      return ← isInputRead value.getAppArgs[3]! bound
    if let some app ← matchMatcherApp? value then
      return ← app.alts.allM fun alt =>
        lambdaTelescope alt fun binders body => isInputRead body (bound ++ binders)
    if value.isAppOf ``ExecFloat.Binary.toModel then return ← isInputRead value.appArg! bound
    if value.isAppOfArity ``ExecFloat.Binary.ofFloat32 4 then
      return ← isInputRead value.appFn!.appArg! bound
    if value.isAppOf ``OfNat.ofNat || value.isAppOf ``OfScientific.ofScientific then return true
    let some name := value.getAppFn.constName? | return false
    let some field ← getProjectionFnInfo? name | return false
    if field.fromClass || value.getAppNumArgs != field.numParams + 1 then return false
    isInputRead value.getAppArgs[field.numParams]! bound

/-- The full applications of `heads` in `term` and its projections out of the structures
`structures`, visiting each distinct subterm once. -/
private partial def applicationsOf (heads : Array Name) (term : Expr)
    (structures : Array Name := #[]) : Array Expr :=
  (visit term ({}, #[])).2
where
  visit (term : Expr) : Std.HashSet Expr × Array Expr → Std.HashSet Expr × Array Expr
    | (seen, found) =>
      if seen.contains term then (seen, found) else
      let state := (seen.insert term, found)
      match term with
      | .app .. =>
        let state := if heads.any term.isAppOf then (state.1, state.2.push term) else state
        term.getAppArgs.foldl (fun state argument => visit argument state)
          (visit term.getAppFn state)
      | .lam _ type body _ | .forallE _ type body _ => visit body (visit type state)
      | .letE _ type value body _ => visit body (visit value (visit type state))
      | .proj name _ inner =>
        visit inner (if structures.contains name then (state.1, state.2.push term) else state)
      | .mdata _ inner => visit inner state
      | _ => state

/-- `type` in weak head normal form with the carrier `ExecFloat` of an executable format kept, so
that a configured scalar stays an application of `ExecFloat`. -/
def scalarHead (type : Expr) : MetaM Expr :=
  withCanUnfoldPred (fun config info =>
    if info.name == ``ExecFloat then pure false else canUnfoldDefault config info) (whnfD type)

/-- Whether `type` is a floating-point scalar: of a configured format, `Float32` or rounded. -/
private def isFloatScalar (type : Expr) : MetaM Bool := do
  let scalar ← scalarHead type
  return scalar.isAppOf ``ExecFloat || scalar.isConstOf ``Float32 ||
    scalar.isAppOf ``FloatLib.Floats.Formats.Flocq.NF

/-- Whether `term` passes a function of the statement, such as the model of a contract, data that
holds a floating-point scalar other than an input read, such as an exponent computed from a rounded
value. -/
private def passesComputedData (term : Expr) : MetaM Bool := do
  let computed ← IO.mkRef false
  discard <| Meta.transform term (pre := fun application => do
    if (← computed.get) || !application.getAppFn.isFVar then return .continue
    for argument in application.getAppArgs do
      let type ← inferType argument
      if (type.find? (·.isConstOf ``Real)).isSome || (← isProp type) || (← isType argument) ||
          (← isClass? type).isSome then
        continue
      discard <| Meta.transform argument (pre := fun value => do
        unless ← isFloatScalar (← inferType value) do return .continue
        unless ← isInputRead value do computed.set true
        return .done value)
    return .continue)
  computed.get

/-- Whether `term` reads a computed scalar: a decoding or classification of a scalar that is not
an input read, a comparison of floating-point scalars with an operand that is neither an input read
nor a negated literal, data holding such a scalar that it passes a function of the statement
(`passesComputedData`), or the error of a `TrackedSum` or a `RoundedSum`, which decodes its partial
sums. A reference that branches on such a comparison depends on the rounded computation. -/
def isDependentOnComputedValue (term : Expr) : MetaM Bool := do
  unless (applicationsOf #[``TrackedSum.error, ``RoundedSum.error] term).isEmpty do return true
  let observations := applicationsOf #[``ExecFloat.Binary.toReal, ``ExecFloat.Binary.toModel,
    ``ExecFloat.Binary.isFinite, ``ExecFloat.Binary.isNaN, ``ExecFloat.Binary.isInfinite,
    ``ExecFloat.Binary.isZero, ``FloatLib.Floats.Formats.Flocq.NF.val] term
    (structures := #[``FloatLib.Floats.Formats.Flocq.NF])
  if ← observations.anyM fun
    | .proj _ _ value => return !(← isInputRead value)
    | observation => return !(← isInputRead observation.appArg!) then
    return true
  let comparisons := applicationsOf #[``LT.lt, ``LE.le, ``GT.gt, ``GE.ge, ``BEq.beq, ``bne,
    ``Ord.compare, ``Eq, ``Ne] term
  for comparison in comparisons do
    let arguments := comparison.getAppArgs
    let first := if comparison.isAppOfArity ``Eq 3 || comparison.isAppOfArity ``Ne 3 then 1 else 2
    unless arguments.size == first + 2 do continue
    unless ← isFloatScalar arguments[0]! do continue
    for value in arguments.extract first do
      let negativeLiteral := value.isAppOf ``Neg.neg &&
        (value.appArg!.isAppOf ``OfNat.ofNat || value.appArg!.isAppOf ``OfScientific.ofScientific)
      unless negativeLiteral || (← isInputRead value) do return true
  passesComputedData term

/-- The number of distinct subterms of `terms`. -/
partial def distinctSubterms (terms : Array Expr) : Nat :=
  (terms.foldl (fun seen term => visit term seen) {}).size
where
  visit (term : Expr) (seen : Std.HashSet Expr) : Std.HashSet Expr :=
    if seen.contains term then seen else
    let seen := seen.insert term
    match term with
    | .app function argument => visit argument (visit function seen)
    | .lam _ type body _ | .forallE _ type body _ => visit body (visit type seen)
    | .letE _ type value body _ => visit body (visit value (visit type seen))
    | .mdata _ inner | .proj _ _ inner => visit inner seen
    | _ => seen

/-- The classes of generated premises, the most informative first. The contracts of functions
the declaration takes are counted apart, as the class `function contract`. -/
def premiseClasses : Array String :=
  #["finite intermediate", "computed condition", "other", "contract domain", "range",
    "finite input", "IEEE descriptor"]

/-- The class of a generated premise: the first class in `premiseClasses` of a conjunct of its
conclusion, under its binders and hypotheses. -/
def premiseClass (premise : Expr) : MetaM String :=
  forallTelescope premise fun _ body => do
    let classes ← (conjuncts body).mapM fun fact => do
      if let some (_, left, _) := fact.eq? then
        if left.isAppOf ``FloatFormat.isIEEE then return "IEEE descriptor"
        if left.isAppOf ``ExecFloat.Binary.isFinite || left.isAppOf ``Model.isFinite then
          return if ← isInputRead left.appArg! then "finite input" else "finite intermediate"
      if ← isDependentOnComputedValue fact then return "computed condition"
      -- The domain of a function's contract is a predicate variable of the theorem.
      if fact.getAppFn.isFVar then return "contract domain"
      if fact.isAppOf ``LT.lt || fact.isAppOf ``LE.le then return "range"
      return "other"
    return (premiseClasses.find? classes.contains).getD "other"

/-- The parts of a generated conclusion. -/
structure BoundParts where
  /-- The value the conclusion bounds or reads, computed at the scalar of the route. -/
  computed : Expr
  /-- The reference. -/
  reference : Expr
  /-- `r` and `a` of a mixed bound, `ε` of an absolute one, none of an exact reading. -/
  budgets : Array Expr
  /-- The finiteness of the computed value that the conclusion states before its bound, if any. -/
  finite? : Option Expr := none

/-- The parts of a generated conclusion: an absolute bound `|computed - reference| ≤ ε` or a mixed
bound, alone or after the finiteness `isFinite value = true` of the floating-point value that
`computed` decodes (`decodedValue?`), or the exact reading `computed = reference` of a discrete
route. A bound after any other conjunct, such as `True`, `computed ≠ 0` or the finiteness of
another value, has no parts. -/
def boundParts? (conclusion : Expr) : Option BoundParts := do
  if conclusion.isAppOfArity ``Eq 3 then
    return { computed := conclusion.appFn!.appArg!, reference := conclusion.appArg!,
             budgets := #[] }
  let (finite?, bound) := match conclusion.and? with
    | some (finite, bound) => (some finite, bound)
    | none => (none, conclusion)
  let parts : BoundParts ← if bound.isAppOfArity ``FloatLib.Numerics.MixedError 4 then
      let arguments := bound.getAppArgs
      pure { computed := arguments[0]!, reference := arguments[1]!,
             budgets := #[arguments[2]!, arguments[3]!] }
    else if bound.isAppOfArity ``LE.le 4 && (bound.getArg! 2).isAppOfArity ``abs 4 then
      let difference := (bound.getArg! 2).appArg!
      guard (difference.isAppOfArity ``HSub.hSub 6)
      pure { computed := difference.getArg! 4, reference := difference.appArg!,
             budgets := #[bound.appArg!] }
    else none
  let some finite := finite? | return parts
  guard (isFiniteness finite && decodedValue? parts.computed == some (finite.getArg! 1).appArg!)
  return { parts with finite? }

/-- A propagation theorem generated in a module: its statement and proof, the positions of its
input-bound hypotheses among its binders, and the propagation theorems, auxiliary lemmas and
primitive theorems its proof uses. -/
structure PropagationTheorem where
  /-- The statement. -/
  type : Expr
  /-- The proof. -/
  proof : Expr
  /-- The positions of the input-bound hypotheses among the statement's binders. -/
  bounds : Array Nat
  /-- The propagation theorems the proof applies. -/
  propagations : Array Name
  /-- The auxiliary lemmas the analysis added that the proof uses (`addedDeclarations`). -/
  auxiliary : Array ConstantInfo
  /-- The primitive theorems, correctly rounded functions and enclosures, that the proof and the
  auxiliary lemmas use. -/
  primitives : Array Name

/-- A declared propagation theorem as the modules importing it read it: its name, the positions of
its input-bound hypotheses, the propagation theorems its proof applies and the primitive theorems
its proof and auxiliary lemmas use. Their proofs are not visible to an importing module. -/
structure DeclaredPropagation where
  /-- The theorem. -/
  name : Name
  /-- The positions of the input-bound hypotheses among the statement's binders. -/
  bounds : Array Nat
  /-- The propagation theorems the proof applies. -/
  propagations : Array Name
  /-- The primitive theorems the proof and its auxiliary lemmas use. -/
  primitives : Array Name

/-- The record of `generated` declared as `name`. -/
def PropagationTheorem.toDeclaredPropagation (generated : PropagationTheorem) (name : Name) :
    DeclaredPropagation :=
  { name, bounds := generated.bounds, propagations := generated.propagations,
    primitives := generated.primitives }

/-- The propagation theorems generated in each module, by the name they are applied under: their
own, or that of an earlier propagation theorem with their statement (`recordPropagation`), and the
imported ones the module applies, as their declaring modules recorded them (`recordDeclared`). A
composite that does not prove drops the declarations it made, and a later one declares them again
from here. -/
initialize generatedPropagations : IO.Ref (Std.HashMap (Name × Name) PropagationTheorem) ←
  IO.mkRef {}

/-- Why the propagation theorem of a route was not generated, by module, name and a hash of the
registered rules it was analyzed with, on which the analysis depends. -/
initialize propagationFailures : IO.Ref (Std.HashMap (Name × Name × UInt64) String) ←
  IO.mkRef {}

/-- The propagation theorem `arm` generated in this module. The environment may not hold its proof
yet while the kernel checks it. -/
def propagationTheorem? (arm : Name) : CoreM (Option PropagationTheorem) := do
  return (← generatedPropagations.get).get? (← getMainModule, arm)

/-- The propagation theorems declared by `#roundoff_coverage` and `#roundoff_propagation`, in a
module and the modules it imports. -/
initialize propagationExtension :
    SimplePersistentEnvExtension DeclaredPropagation (Array DeclaredPropagation) ←
  registerSimplePersistentEnvExtension {
    addEntryFn := Array.push
    addImportedFn := fun modules => modules.foldl (· ++ ·) #[] }

/-- The earlier propagation theorem with the same statement that the name of a route's propagation
theorem stands for in each module (`recordPropagation`). -/
initialize propagationAliases : IO.Ref (Std.HashMap (Name × Name) Name) ← IO.mkRef {}

/-- The propagation theorem that `name` stands for in this module: an earlier one with the same
statement (`recordPropagation`), or `name`. -/
def propagationName (name : Name) : CoreM Name := do
  return ((← propagationAliases.get).get? (← getMainModule, name)).getD name

/-- A propagation theorem other than `name` whose statement is `type`: one generated in this module,
or one declared in it or in a module it imports (`propagationExtension`). -/
def samePropagation? (name : Name) (type : Expr) : CoreM (Option Name) := do
  let module ← getMainModule
  let found := (← generatedPropagations.get).toList.find? fun ((owner, arm), generated) =>
    owner == module && arm != name && generated.type == type
  if let some ((_, arm), _) := found then return some arm
  let environment ← getEnv
  return (propagationExtension.getState environment).findSome? fun declared =>
    if declared.name != name && (environment.find? declared.name).any (·.type == type) then
      some declared.name
    else none

/-- Record the declared propagation theorem `name` and those its proof applies, unless this module
generated them, as their declaring modules recorded them (`propagationExtension`): each proved by
its own constant, with no auxiliary lemmas to declare. -/
partial def recordDeclared (name : Name) : CoreM Unit := do
  let module ← getMainModule
  if (← generatedPropagations.get).contains (module, name) then return
  let environment ← getEnv
  let (some declared, some info) :=
      ((propagationExtension.getState environment).find? (·.name == name), environment.find? name) |
    throwError "roundoff: no declared propagation theorem {name}"
  generatedPropagations.modify (·.insert (module, name)
    { type := info.type, proof := mkConst name, bounds := declared.bounds,
      propagations := declared.propagations
      auxiliary := #[], primitives := declared.primitives })
  declared.propagations.forM recordDeclared

/-- Record `generated`, the propagation theorem of a route analyzed for `name` in this module, and
return the name to apply it under: that of an earlier propagation theorem with its statement
(`samePropagation?`), which `name` then stands for, or `name`. The earlier theorem keeps its own
record (`recordDeclared`): its proof may apply other propagation and primitive theorems than
`generated`'s. -/
def recordPropagation (name : Name) (generated : PropagationTheorem) : CoreM Name := do
  let module ← getMainModule
  let some earlier ← samePropagation? name generated.type |
    generatedPropagations.modify (·.insert (module, name) generated)
    return name
  propagationAliases.modify (·.insert (module, name) earlier)
  recordDeclared earlier
  return earlier

/-- The constants of `terms` and of the statements and values of `auxiliary`. -/
def usedConstants (terms : Array Expr) (auxiliary : Array ConstantInfo := #[]) : NameSet :=
  let bodies := auxiliary.foldl (fun bodies info => (bodies.push info.type) ++ info.value?.toArray)
    terms
  bodies.foldl (fun used term => term.getUsedConstants.foldl (·.insert ·) used) {}

/-- The primitive theorems, correctly rounded functions and enclosures, among the constants of
`terms` and of the auxiliary lemmas `auxiliary`. -/
def primitivesOf (terms : Array Expr) (auxiliary : Array ConstantInfo := #[]) : Array Name :=
  let used := usedConstants terms auxiliary
  (primitiveRoundings ++ primitiveEnclosures).filter used.contains

/-- The propagation theorems among the constants of `terms` and of the auxiliary lemmas
`auxiliary`. -/
def usedPropagations (terms : Array Expr) (auxiliary : Array ConstantInfo := #[]) :
    CoreM (Array Name) := do
  let generated ← generatedPropagations.get
  let module ← getMainModule
  return (usedConstants terms auxiliary).foldl (init := #[]) fun arms constant =>
    if generated.contains (module, constant) then arms.push constant else arms

/-- `arm` and the propagation theorems its proof applies, directly or through others, after those
already in `state`, each after the ones its proof applies. -/
private partial def closePropagation (generated : Std.HashMap (Name × Name) PropagationTheorem)
    (module arm : Name) (state : NameSet × Array Name) : NameSet × Array Name :=
  if state.1.contains arm then state else
  let state := (state.1.insert arm, state.2)
  let dependencies := (generated.get? (module, arm)).map (·.propagations) |>.getD #[]
  let (seen, order) := dependencies.foldl
    (fun state arm => closePropagation generated module arm state) state
  (seen, order.push arm)

/-- The propagation theorems that `terms` and the auxiliary lemmas `auxiliary` apply, directly or
through the proofs and auxiliary lemmas of others, each after the ones its own proof applies. -/
def propagationClosure (terms : Array Expr) (auxiliary : Array ConstantInfo := #[]) :
    CoreM (Array Name) := do
  let generated ← generatedPropagations.get
  let module ← getMainModule
  return ((← usedPropagations terms auxiliary).foldl
    (fun state arm => closePropagation generated module arm state) ({}, #[])).2

/-- `term` with each proof in it replaced by `True.intro`, so that a search reads only what the
term computes. -/
def withoutProofs (term : Expr) : MetaM Expr :=
  Meta.transform term (pre := fun e => do
    if ← isProof e then return .done (mkConst ``True.intro) else return .continue)

/-- `k` applied to the premises and the conclusion of `body`, the statement of a generated theorem
after the computation's arguments: the conjuncts of its first binder if that binder is a condition,
one its conclusion reads only inside proofs, such as the bound of a list index, or not at all. -/
def withPremises {α : Type} (body : Expr) (k : Array Expr → Expr → MetaM α) : MetaM α := do
  let .forallE name conditions conclusion info := body | k #[] body
  unless conclusion.hasLooseBVars do return ← k (conjuncts conditions) conclusion
  unless ← isProp conditions do return ← k #[] body
  withLocalDecl name info conditions fun hypothesis => do
    let conclusion := conclusion.instantiate1 hypothesis
    if (← withoutProofs conclusion).containsFVar hypothesis.fvarId! then k #[] body
    else k (conjuncts conditions) conclusion

/-- What `describeTheorem` finds of a generated theorem but its printed reference: these read only
the statement, the proof, the propagation theorems it applies and the names of FloatLib and of the
roundoff analysis, so the record of a route (`RouteRecord`) keeps them for a later build. -/
structure Description where
  /-- `proved` or `conditional`. -/
  status : CoverageStatus
  /-- `CoverageEntry.budgetSize`. -/
  budgetSize : Nat
  /-- `CoverageEntry.premiseCounts`. -/
  premiseCounts : Array (String × Nat)
  /-- `CoverageEntry.caveats`. -/
  caveats : Array String
  /-- `CoverageEntry.primitives`. -/
  primitives : Array Name
  /-- `CoverageEntry.usesIEEE`. -/
  usesIEEE : Bool

/-- The description of the theorem of `entry` but its printed reference. -/
def CoverageEntry.description (entry : CoverageEntry) : Description :=
  { status := entry.status, budgetSize := entry.budgetSize, premiseCounts := entry.premiseCounts,
    caveats := entry.caveats, primitives := entry.primitives, usesIEEE := entry.usesIEEE }

/-- Describe the generated theorem `type`, whose first `arity` binders are the computation's
arguments it keeps, with proof `proof` and the auxiliary lemmas `auxiliary` it keeps. The contracts
of `functions` are among those binders. With `known?`, the description of the same theorem that an
earlier build found, only the reference is printed. -/
def describeTheorem (entry : CoverageEntry) (arity : Nat) (type proof : Expr)
    (functions : Array String) (auxiliary : Array ConstantInfo := #[])
    (known? : Option Description := none) : MetaM CoverageEntry :=
  forallBoundedTelescope type arity fun _ body =>
    withPremises (Tactic.instantiateOuterLets body) fun premises conclusion => do
      let some { reference, budgets, .. } := boundParts? conclusion |
        throwError "#roundoff_coverage: unexpected generated conclusion {conclusion}"
      if let some known := known? then
        return { entry with
          status := known.status, reference := (← ppExpr reference).pretty 1000000,
          budgetSize := known.budgetSize, premiseCounts := known.premiseCounts,
          caveats := known.caveats, primitives := known.primitives, usesIEEE := known.usesIEEE,
          functions }
      let mut classes : Array (String × Nat) :=
        if functions.isEmpty then #[] else #[("function contract", functions.size)]
      for premise in premises do
        let kind ← premiseClass premise
        classes := match classes.findIdx? (·.1 == kind) with
          | some index => classes.modify index fun (kind, count) => (kind, count + 1)
          | none => classes.push (kind, 1)
      -- A composed proof also uses the primitive theorems of the propagation theorems it applies
      -- and of the auxiliary lemmas they keep.
      let mut used := usedConstants #[proof] auxiliary
      for arm in entry.propagations do
        if let some generated ← propagationTheorem? arm then
          used := generated.primitives.foldl (·.insert ·) used
      let contracts := (primitiveRoundings ++ primitiveEnclosures).filter used.contains
      let mut caveats := #[]
      if ← budgets.anyM isDependentOnComputedValue then
        caveats := caveats.push "budget decodes computed values"
      if ← isDependentOnComputedValue reference then
        caveats := caveats.push "reference decodes computed values"
      if primitiveEnclosures.any used.contains then
        caveats := caveats.push "enclosure in place of a rounding theorem"
      let apriori := caveats.isEmpty && classes.isEmpty
      let usesIEEE ← lambdaBoundedTelescope proof arity fun arguments value =>
        arguments.anyM fun argument => do
          let isHypothesis := ((← inferType argument).eq?.map fun (_, left, _) =>
            left.isAppOf ``FloatFormat.isIEEE).getD false
          return isHypothesis && mentions value (· == argument.fvarId!)
      return { entry with
        status := if apriori then .proved else .conditional
        reference := (← ppExpr reference).pretty 1000000
        budgetSize := if budgets.all (·.nat? == some 0) then 0 else distinctSubterms budgets
        premiseCounts := classes, caveats, primitives := contracts, usesIEEE, functions }

/-! ## Analysis -/

/-- The proof `roundoff_proof%` generates for `computation`, in mixed mode or not. The
elaboration records no info trees: nothing in the source corresponds to the generated terms. -/
def generateProof (computation : Expr) (mixed : Bool) : TermElabM Expr :=
  withEnableInfoTree false do
    let term ← exprToSyntax computation
    let generated ← if mixed then `(roundoff_proof% mixed $term) else `(roundoff_proof% $term)
    let proof ← withoutErrToSorry <| elabTerm generated none
    synthesizeSyntheticMVarsNoPostponing
    instantiateMVars proof

/-- The message of a failed analysis on one line. -/
def failureReason (error : Exception) : TermElabM String := do
  if error.isMaxHeartbeat then
    return "the analysis exceeded the default heartbeat budget of a declaration"
  let text ← error.toMessageData.toString
  return " ".intercalate (text.splitOn "\n" |>.map (·.trimAscii.toString) |>.filter (· ≠ ""))

/-- The last component of the name of a route's theorem: `forward_error` and
`forward_mixedError` for the configured scalar, `forward_nativeError` and `forward_roundedError`
for the other scalars, after the route's identifier words (`RouteName.identifierWords`), as
`blocked_forward_error`. -/
def theoremSuffix (route : RouteName) (backend : CoverageScalar) (mixed : Bool) : Name :=
  let kind := match backend, mixed with
    | .configured, false => "error"
    | .configured, true => "mixedError"
    | .native, _ => "nativeError"
    | .rounded, _ => "roundedError"
  .mkSimple ("_".intercalate (route.identifierWords ++ [kind]))

/-- The last component of the name of a discrete route's theorem: `indices_exact` for the
configured scalar, and `indices_nativeExact` and `indices_roundedExact` for the other scalars. -/
def exactSuffix (route : RouteName) (backend : CoverageScalar) : Name :=
  let kind := match backend with
    | .configured => "exact"
    | .native => "nativeExact"
    | .rounded => "roundedExact"
  .mkSimple ("_".intercalate (route.identifierWords ++ [kind]))

/-! ## Composition -/

/-- The name of the propagation theorem of `route` in this mode, with the same kinds as
`theoremSuffix`: `forward_error_of_input_bounds` or `twoPass_mixedError_of_input_bounds`. -/
def propagationSuffix (route : RouteName) (mixed : Bool) : Name :=
  .mkSimple ("_".intercalate (route.identifierWords ++ [if mixed then "mixedError" else "error"]) ++
    "_of_input_bounds")

/-- The name of the theorem `suffix` about `declaration`: `TorchLean.Roundoff`, the name of
`declaration` less its root `TorchLean`, and `suffix`, as `TorchLean.Roundoff.Op.exp.forward_error`
for `forward_error` of `TorchLean.Op.exp`. It depends only on the declaration, never on the module
or namespace that runs `#roundoff_coverage`. -/
def theoremName (declaration suffix : Name) : Name :=
  `TorchLean.Roundoff ++ declaration.replacePrefix `TorchLean .anonymous ++ suffix

/-- The record of the first route recorded by `#roundoff_coverage`, in this module or one it
imports, whose theorem's statement is `type`. -/
def sameStatement? (type : Expr) : CoreM (Option CoverageEntry) := do
  let environment ← getEnv
  return (coverageExtension.getState environment).find? fun entry =>
    (environment.find? entry.evidence).any (·.type == type)

/-- The record of the route `entry` that records the theorem of the earlier route `earlier`: the
operator, route, scalar and mode of `entry` with the theorem of `earlier` and the description
`describeTheorem` gave it from the proof of its declaring module, which a module importing it
cannot read. -/
def CoverageEntry.reusing (entry earlier : CoverageEntry) : CoverageEntry :=
  { earlier with
    family := entry.family, operator := entry.operator, route := entry.route,
    scalar := entry.scalar, mode := entry.mode, link? := entry.link? }

/-- Whether `type`, reduced by `reduce`, may have a part that is `holds`: it has one, it is a
function type whose result may, or it is an inductive type, other than those in `visited`, one of
whose constructors has a field whose type may. A structure `Box` with a field `get : Unit → Sample`
may, where `Sample` has a field `value : Float32`. A proposition has none. A type whose head is a
variable, such as the type `S` of a value `s : S`, may when `unknown`. A definition that does not
reduce, such as `Shape.Coord s` at a variable `s`, is read as having none. -/
private partial def hasFieldOf (reduce : Expr → MetaM Expr) (holds : Expr → Bool) (unknown : Bool)
    (type : Expr) (visited : NameSet := {}) : MetaM Bool := do
  let type ← reduce type
  if (type.find? holds).isSome then return true
  if type.isForall then
    return ← forallTelescope type fun _ result => hasFieldOf reduce holds unknown result visited
  if ← isProp type then return false
  let .const name levels := type.getAppFn |
    return unknown && (type.getAppFn.isFVar || type.getAppFn.isMVar)
  if visited.contains name then return false
  let some (.inductInfo info) := (← getEnv).find? name | return false
  let parameters := type.getAppArgs.extract 0 info.numParams
  info.ctors.anyM fun constructor => do
    let fields ← inferType (mkAppN (mkConst constructor levels) parameters)
    forallTelescopeReducing fields fun fields _ => fields.anyM fun field => do
      hasFieldOf reduce holds unknown (← inferType field) (visited.insert name)

/-- Whether `type` may hold values of `scalar` (`hasFieldOf`, reducing by `whnf`), reading a type
whose head is a variable as holding none. -/
def isScalarContainingType (scalar type : Expr) (visited : NameSet := {}) : MetaM Bool :=
  hasFieldOf whnf (· == scalar) false type visited

/-- `computation` with, after each input that is a tensor over its scalar or a scalar, real
references and budgets (functions of the coordinate for a tensor) and the hypothesis `hinput`
that the input lies within them: `|toReal (input c) - inputReference c| ≤ inputError c` at every
coordinate, or in mixed analysis `MixedError (toReal (input c)) (inputReference c)
(inputRelative c) (inputAbsolute c)`, with the positions of these hypotheses among its binders.
There is none when another argument may hold values of the scalar (`isScalarContainingType`), such
as an optional tensor or a family of tensors, whose error it would not bound. -/
def withInputBounds (computation : Expr) (mixed : Bool) : MetaM (Option (Expr × Array Nat)) :=
  lambdaTelescope computation fun arguments body => do
    let observe := body.appFn!
    let scalar ← inferType body.appArg!
    let rec bind (index : Nat) (binders : Array Expr) (bounds : Array Nat) :
        MetaM (Option (Expr × Array Nat)) := do
      if h : index < arguments.size then
        let input := arguments[index]
        let binders := binders.push input
        let declaration ← input.fvarId!.getDecl
        let type ← instantiateMVars declaration.type
        if declaration.binderInfo.isInstImplicit || (← isProp type) ||
            !(← isScalarContainingType scalar type) then
          return ← bind (index + 1) binders bounds
        let whnfType ← whnfR type
        let tensor := whnfType.isAppOfArity ``Tensor 3 &&
          whnfType.getAppArgs[0]! == scalar
        unless tensor || type == scalar do return none
        -- A tensor is read at a coordinate, with the storage its type names. A scalar is its value.
        let read ← if tensor then do
            let get ← mkConstWithFreshMVarLevels ``Tensor.get
            let (parameters, _, _) ← forallMetaTelescopeReducing (← inferType get) (some 4)
            unless ← isDefEq parameters[3]! input do
              throwError "roundoff: the input {input} is not read as a tensor of its type"
            instantiateMVars (mkAppN get parameters)
          else pure input
        let coordinate? ← if tensor then
            forallTelescope (← inferType read) fun points _ => some <$> inferType points[0]!
          else pure none
        let real ← match coordinate? with
          | some coordinate => mkArrow coordinate (mkConst ``Real)
          | none => pure (mkConst ``Real)
        let stem := declaration.userName.eraseMacroScopes.toString
        let parts := if mixed then #["Reference", "Relative", "Absolute"]
          else #["Reference", "Error"]
        withLocalDeclsDND (parts.map fun part => (.mkSimple (stem ++ part), real)) fun reals => do
          let boundAt (value : Expr) (values : Array Expr) : MetaM Expr := do
            if mixed then
              mkAppM ``FloatLib.Numerics.MixedError #[value, values[0]!, values[1]!, values[2]!]
            else
              let difference ← mkAppM ``HSub.hSub #[value, values[0]!]
              mkAppM ``LE.le #[← mkAppM ``abs #[difference], values[1]!]
          let statement ← match coordinate? with
            | some coordinate => withLocalDeclD `c coordinate fun point => do
                mkForallFVars #[point]
                  (← boundAt (mkApp observe (mkApp read point)) (reals.map (mkApp · point)))
            | none => boundAt (mkApp observe read) reals
          withLocalDeclD (.mkSimple ("h" ++ stem)) statement fun hypothesis =>
            let binders := binders ++ reals
            bind (index + 1) (binders.push hypothesis) (bounds.push binders.size)
      else return some (← mkLambdaFVars binders body, bounds)
    bind 0 #[] #[]

/-- The tensor-returning definitions, other than instances, among the constants of `term`. -/
def tensorDefinitions (term : Expr) : MetaM (Array Name) := do
  let mut found := #[]
  for constant in term.getUsedConstants do
    let some (.defnInfo info) := (← getEnv).find? constant | continue
    if constant.isInternal || (← isInstance constant) then continue
    let returnsTensor ← forallTelescope info.type fun _ result => do
      let result ← whnfR result
      return result.isAppOf ``Tensor || (result.isAppOf ``Prod &&
        (result.find? fun part => part.isConstOf ``Tensor).isSome)
    if returnsTensor then found := found.push constant
  return found

/-- The definition producing the container that the observed value `body` reads, through
projections of a tuple. -/
partial def readProducer? (body : Expr) : Option Name :=
  let rec producer : Expr → Option Name
    | .proj _ _ inner => producer inner.consumeMData
    | term =>
      if term.isAppOf ``Prod.fst || term.isAppOf ``Prod.snd then
        producer term.appArg!.consumeMData
      else term.getAppFn.constName?
  let read := body.appArg!.consumeMData
  if read.isAppOfArity ``Tensor.get 5 then
    producer read.getAppArgs[3]!.consumeMData
  else none

/-- `constant` after the definitions it calls among `calls`, after those already in `state`. -/
private partial def callOrder (calls : Std.HashMap Name (Array Name)) (constant : Name)
    (state : NameSet × Array Name) : NameSet × Array Name :=
  if state.1.contains constant then state else
  let state := (state.1.insert constant, state.2)
  let (seen, order) := ((calls.get? constant).getD #[]).foldl
    (fun state callee => callOrder calls callee state) state
  (seen, order.push constant)

/-- The tensor-returning definitions that the definitions of the observed computation call,
within `depth` levels of their values by the shortest path, each after the ones it calls: the
operations a composite is built from. The search passes through tensor-returning definitions only,
and the definition producing the observed container, the composite itself, is not among them. -/
def callees (computation : Expr) (depth : Nat := 2) : MetaM (Array Name) := do
  let body ← lambdaTelescope computation fun _ body => pure body
  let roots ← tensorDefinitions body
  -- Breadth first, so that each definition is expanded with the most levels left to it.
  let mut queue := roots.map (·, depth)
  let mut reached : NameSet := roots.foldl (·.insert ·) {}
  let mut calls : Std.HashMap Name (Array Name) := {}
  let mut index := 0
  while index < queue.size do
    let (constant, left) := queue[index]!
    index := index + 1
    if left == 0 then continue
    let found ← match (← getEnv).find? constant |>.bind (·.value?) with
      | some value => tensorDefinitions value
      | none => pure #[]
    calls := calls.insert constant found
    for callee in found do
      unless reached.contains callee do
        reached := reached.insert callee
        queue := queue.push (callee, left - 1)
  let order := (roots.foldl (fun state root => callOrder calls root state) ({}, #[])).2
  let own := readProducer? body
  return order.filter (some · != own)

/-- Whether the propagation theorem `name`, read as the analysis indexes it, with the bound of a
mixed statement and its reads normalized by `session`, serves a composite: it bounds a read of a
tensor that an operation produces, not of one of its inputs, which would match every read, and its
reference reads an input reference, unlike that of a constant. -/
def isCompositePropagationRule (session : Session) (name : Name) : MetaM Bool := do
  let rule ← mkConstWithFreshMVarLevels name
  let bound ← forallTelescopeReducing (← inferType rule) fun arguments conclusion => do
    if conclusion.isAppOfArity ``And 2 then
      mkLambdaFVars arguments (← mkAppM ``And.right #[mkAppN rule arguments])
    else pure rule
  let normalized ← normalizeRule session bound
  forallTelescopeReducing (← inferType normalized) fun binders conclusion => do
    let conclusion := Tactic.instantiateOuterLets conclusion
    let some { computed := observed, reference, budgets, .. } := boundParts? conclusion |
      return false
    -- An exact reading has no budgets to compose.
    if budgets.isEmpty then return false
    unless observed.isAppOf ``ExecFloat.Binary.toReal && observed.isApp do return false
    let read := observed.appArg!.consumeMData
    unless read.isAppOfArity ``Tensor.get 5 do return false
    unless read.getAppArgs[3]!.consumeMData.getAppFn.isConst do return false
    let references ← binders.filterM fun binder => do
      return (← binder.fvarId!.getUserName).toString.endsWith "Reference"
    return references.any fun binder => reference.containsFVar binder.fvarId!

/-- `term` without metadata, eta expansion and the transports `Eq.mpr`, `Eq.mp`, `cast` and `id`
around it. -/
partial def stripTransports (term : Expr) : Expr :=
  let term := term.consumeMData.eta
  if term.isAppOfArity ``Eq.mpr 4 || term.isAppOfArity ``Eq.mp 4 || term.isAppOfArity ``cast 4 ||
      term.isAppOfArity ``id 2 then stripTransports term.appArg!
  else term

/-- Whether `term` is one of the conditions a generated theorem binds together, as `roundoff`
binds the premises it does not discharge: up to transports, a left part of a chain of right parts
of their conjunction. -/
partial def isCondition (term : Expr) : Bool :=
  let rec evidence (term : Expr) : Bool :=
    let term := stripTransports term
    if term.isBVar || term.isFVar then true
    else term.isAppOfArity ``And.right 3 && evidence term.appArg!
  let term := stripTransports term
  term.isAppOfArity ``And.left 3 && evidence term.appArg!

/-- The propagation theorems among `generated` whose input-bound hypotheses an application in
`term` takes from conditions (`isCondition`), after those in `state`. -/
private partial def conditionedPropagations
    (generated : Std.HashMap (Name × Name) PropagationTheorem)
    (module : Name) (term : Expr) (state : Std.HashSet Expr × Array Name) :
    Std.HashSet Expr × Array Name :=
  if state.1.contains term then state else
  let found : Bool := match term.getAppFn with
    | .const name _ => (generated.get? (module, name)).any fun arm =>
        !state.2.contains name && arm.bounds.any fun position =>
          (term.getAppArgs[position]?.map isCondition).getD false
    | _ => false
  let state := (state.1.insert term, if found then state.2.push term.getAppFn.constName! else
    state.2)
  match term with
  | .app function argument =>
    conditionedPropagations generated module argument
      (conditionedPropagations generated module function state)
  | .lam _ type body _ | .forallE _ type body _ =>
    conditionedPropagations generated module body
      (conditionedPropagations generated module type state)
  | .letE _ type value body _ =>
    conditionedPropagations generated module body
      (conditionedPropagations generated module value
        (conditionedPropagations generated module type state))
  | .mdata _ inner | .proj _ _ inner => conditionedPropagations generated module inner state
  | _ => state

/-- The propagation theorems whose input-bound hypotheses `proof`, with its `let` bindings
substituted and its applied functions reduced, and the auxiliary lemmas `auxiliary` take from
their conditions instead of an analysis of the input: the bounds they did not supply. -/
def unsuppliedBounds (proof : Expr) (auxiliary : Array ConstantInfo := #[]) :
    MetaM (Array Name) := do
  let generated ← generatedPropagations.get
  let module ← getMainModule
  let bodies := auxiliary.foldl (fun bodies info => bodies ++ info.value?.toArray) #[proof]
  let mut state := ({}, #[])
  for body in bodies do
    let body ← Core.betaReduce (← zetaReduce (← instantiateMVars body))
    state := conditionedPropagations generated module body state
  return state.2

/-- `name` and the declarations its type and value use, after those in `state`, that `environment`
holds and are not `known`, other than the propagation theorems of `generated`, each after the ones
it uses. -/
private partial def addedFrom (environment : Environment) (known : Name → Bool)
    (generated : Std.HashMap (Name × Name) PropagationTheorem) (module name : Name)
    (state : NameSet × Array ConstantInfo) : NameSet × Array ConstantInfo :=
  if state.1.contains name || known name || generated.contains (module, name) then state
  else
    let state := (state.1.insert name, state.2)
    match environment.find? name with
    | none => state
    | some info =>
      let used := info.type.getUsedConstants ++ (info.value?.map (·.getUsedConstants)).getD #[]
      let (seen, order) := used.foldl
        (fun state name => addedFrom environment known generated module name state) state
      (seen, order.push info)

/-- The declarations that the constants of `terms` use, directly or through others, that the
environment holds and are not `known`, other than propagation theorems, each after the ones it
uses. -/
def declarationsUsed (known : Name → Bool) (terms : Array Expr) : CoreM (Array ConstantInfo) := do
  let environment ← getEnv
  let generated ← generatedPropagations.get
  let module ← getMainModule
  return (terms.foldl (fun state term => term.getUsedConstants.foldl
    (fun state name => addedFrom environment known generated module name state) state)
    ({}, #[])).2

/-- The declarations that the constants of `terms` use, directly or through others, that the
environment holds and `base` does not, other than propagation theorems, each after the ones it
uses: the auxiliary lemmas, such as those of simplification sets, that an analysis added. -/
def addedDeclarations (base : Environment) (terms : Array Expr) :
    CoreM (Array ConstantInfo) :=
  declarationsUsed base.contains terms

/-- The matchers whose splitter or equation `name` may be, given the auxiliary lemmas
`declarations`. `Match.getEquationsFor` declares them, when a case analysis splits an application
of the matcher, under the private prefix of the current module after removing the matcher's own
(`mkPrivateName`), so their names do not tell apart private matchers of one name in different
modules. The matcher is the constant of that name, with or without a private prefix, that a
declaration of `declarations` under the same prefix uses: the left side of each equation applies
it, as does the splitter of a matcher without overlapping patterns. When none does, as for the
splitter of a matcher with overlapping patterns alone, they are the matchers of that name under no
private prefix or the private prefix of one of the modules of `environment`. -/
def auxiliaryMatchers (environment : Environment) (declarations : Array ConstantInfo)
    (name : Name) : Array Name :=
  match privateToUserName? name with
  | some (.str matcher suffix) =>
    if suffix == "splitter" || suffix.startsWith "eq_" then
      let used := declarations.foldl (init := #[]) fun used info =>
        if info.name.getPrefix == name.getPrefix then
          used ++ info.type.getUsedConstants ++ (info.value?.map (·.getUsedConstants)).getD #[]
        else used
      match used.find? fun constant =>
          privateToUserName constant == matcher && isMatcherCore environment constant with
      | some found => #[found]
      | none =>
        let candidates := (environment.allImportedModuleNames.push environment.mainModule).map
          (mkPrivateNameCore · matcher)
        (candidates.push matcher).filter (isMatcherCore environment)
    else #[]
  | _ => #[]

/-- Declare again those of the auxiliary lemmas `declarations` that the environment does not hold,
as a restored state lacks them. The splitter and equations of a matcher are realized again
(`Match.getEquationsFor`) instead: declared by `addDecl`, they would be in the environment without
the matcher's entry in the equations' extension, so every later case analysis of the matcher would
fail. Their matcher is the one `auxiliaryMatchers` finds. A reserved name (a `congr_simp` lemma,
say) is realized again by its action: declared by `addDecl`, it would lack its entry in
`congrKindsExt`, and Lean would panic on the next use of the lemma. Each one realized must have the
statement recorded. -/
def restoreDeclarations (declarations : Array ConstantInfo) : CoreM Unit := do
  for declaration in declarations do
    if (← getEnv).contains declaration.name then continue
    match auxiliaryMatchers (← getEnv) declarations declaration.name with
    | #[] =>
      if isReservedName (← getEnv) declaration.name then
        executeReservedNameAction declaration.name
        if let some realized := (← getEnv).find? declaration.name then
          unless realized.type == declaration.type do
            throwError "roundoff: {declaration.name}, realized again as a reserved name, has \
              another statement than the one recorded"
          continue
    | #[matcher] =>
      discard <| (Match.getEquationsFor matcher).run'
      if let some realized := (← getEnv).find? declaration.name then
        unless realized.type == declaration.type do
          throwError "roundoff: {declaration.name}, realized again from {matcher}, has another \
            statement than the one recorded"
        continue
    | matchers =>
      throwError "roundoff: {declaration.name} may be the splitter of any of {matchers}"
    match declaration with
    | .thmInfo value => addDecl (.thmDecl value)
    | .defnInfo value => addDecl (.defnDecl value)
    | _ => throwError "roundoff: {declaration.name} is no theorem or definition to declare again"

/-- Declare the propagation theorems `arms`, in their order, that the environment does not hold,
each after the auxiliary lemmas its proof uses. -/
def restorePropagations (arms : Array Name) : CoreM Unit := do
  for arm in arms do
    if (← getEnv).contains arm then continue
    let some generated ← propagationTheorem? arm |
      throwError "roundoff: no propagation theorem {arm}"
    restoreDeclarations generated.auxiliary
    addDecl (.thmDecl
      { name := arm, levelParams := [], type := generated.type, value := generated.proof })
    modifyEnv (propagationExtension.addEntry · (generated.toDeclaredPropagation arm))
    addDocStringCore arm "Error bound of a route of an operation under the hypothesis that each \
      input lies within real budgets of real references: a propagation theorem generated by \
      `#roundoff_coverage`."

/-- `term`, under binders whose `let` values are `values` (`none` for other binders), with these
values substituted, or `none` when it uses the variable of another binder. -/
def closeTerm (values : Array (Option Expr)) (term : Expr) : Option Expr := Id.run do
  if !term.hasLooseBVars then return some term
  if term.looseBVarRange > values.size then return none
  for index in [0:term.looseBVarRange] do
    if term.hasLooseBVar index && values[values.size - 1 - index]!.isNone then return none
  return some (term.instantiateRev (values.map (·.getD (.sort .zero))))

private partial def readSites.go (targets : Array FVarId) (values : Array (Option Expr))
    (term : Expr) : StateT (Array Expr × Std.HashSet Expr) Option Unit := do
  unless term.hasFVar do return
  if !term.hasLooseBVars then
    if (← get).2.contains term then return
    modify fun (sites, seen) => (sites, seen.insert term)
  if let .fvar id := term.getAppFn then
    if targets.contains id then
      let #[site] := term.getAppArgs | failure
      let some site := closeTerm values site | failure
      modify fun (sites, seen) => (sites.push site, seen)
      return
  match term with
  | .app function argument =>
    readSites.go targets values function
    readSites.go targets values argument
  | .lam _ type body _ | .forallE _ type body _ =>
    readSites.go targets values type
    readSites.go targets (values.push none) body
  | .letE _ type value body _ =>
    readSites.go targets values type
    readSites.go targets values value
    readSites.go targets (values.push (closeTerm values value)) body
  | .mdata _ inner | .proj _ _ inner => readSites.go targets values inner
  | _ => pure ()

/-- The coordinates at which `term` applies the functions `targets`, with its `let` variables
replaced by their values, or `none` when it uses one of them otherwise. -/
def readSites (targets : Array FVarId) (term : Expr) : Option (Array Expr) :=
  ((readSites.go targets #[] term).run (#[], {})).map (·.2.1)

/-- `term` with each application of one of the functions `targets` replaced by the matching entry
of `values`. -/
def replaceReads (targets : Array FVarId) (values : Array Expr) (term : Expr) : Expr :=
  term.replace fun part => match part.getAppFn with
    | .fvar id => if part.isApp then (targets.idxOf? id).map (values[·]!) else none
    | _ => none

/-- The propagation theorem `type`, whose input bounds sit at `bounds` among its first `arity`
binders, with each tensor input that its statement reads at one coordinate only bounded at that
coordinate. That bound, a real reference, real budgets and their hypothesis, comes after the other
binders, and the proof applies `proof` to the input's values updated at the coordinate
(`abs_sub_update_le`, or `mixedError_update` when `mixed`). -/
def localizeBounds (type proof : Expr) (arity : Nat) (bounds : Array Nat) (mixed : Bool) :
    MetaM (Expr × Expr × Array Nat) :=
  forallBoundedTelescope type arity fun binders statement => do
    if binders.size != arity then return (type, proof, bounds)
    let parts := if mixed then 3 else 2
    let mut localized : Array (Nat × Expr) := #[]
    for position in bounds do
      if position < parts then continue
      let hypothesis := binders[position]!
      unless (← inferType hypothesis).isForall do continue
      let functions := (binders.extract (position - parts) position).map (·.fvarId!)
      let some sites := readSites functions statement | continue
      let some site := sites[0]? | continue
      unless ← sites.allM (isDefEq site ·) do continue
      -- Another binder whose type names the input's references keeps them universal.
      let dropped := functions.push hypothesis.fvarId!
      let elsewhere ← binders.anyM fun binder => do
        if dropped.contains binder.fvarId! then return false
        return dropped.any (← inferType binder).containsFVar
      unless elsewhere do localized := localized.push (position, site)
    if localized.isEmpty then return (type, proof, bounds)
    let mut declarations : Array (Name × BinderInfo × (Array Expr → MetaM Expr)) := #[]
    for (position, site) in localized do
      let hypothesis := binders[position]!
      let olds := binders.extract (position - parts) position
      for old in olds do
        declarations := declarations.push (← old.fvarId!.getUserName, .default,
          fun _ => pure (mkConst ``Real))
      let start := declarations.size - parts
      let targets := olds.map (·.fvarId!)
      let body := (← inferType hypothesis).bindingBody!.instantiate1 site
      declarations := declarations.push (← hypothesis.fvarId!.getUserName, .default,
        fun added => pure (replaceReads targets (added.extract start (start + parts)) body))
    let attempt : MetaM (Expr × Expr × Array Nat) := withLocalDecls declarations fun added => do
      let mut reals := #[]
      let mut functions := #[]
      let mut replacements : Array (FVarId × Expr) := #[]
      let mut equations := #[]
      for (position, site) in localized, index in [0:localized.size] do
        let hypothesis := binders[position]!
        let bound ← inferType hypothesis
        let coordinate := bound.bindingDomain!
        let targets := (binders.extract (position - parts) position).map (·.fvarId!)
        let points := added.extract (index * (parts + 1)) (index * (parts + 1) + parts)
        let value ← withLocalDeclD `c coordinate fun c => do
          let some { computed, .. } := boundParts? (bound.bindingBody!.instantiate1 c) |
            throwError "roundoff: the input bound {bound} bounds no value"
          mkLambdaFVars #[c] computed
        let level ← getLevel coordinate
        let decidable := mkApp (mkConst ``Classical.typeDecidableEq [level]) coordinate
        let transfer := if mixed then ``mixedError_update else ``abs_sub_update_le
        let point := added[index * (parts + 1) + parts]!
        let transferred := mkAppN (mkConst transfer [level])
          (#[coordinate, decidable, value, site] ++ points |>.push point)
        let updated ← forallBoundedTelescope (← inferType transferred) (some 1) fun c bound => do
          let some { reference, budgets, .. } := boundParts? bound |
            throwError "roundoff: the transferred bound {bound} has no budgets"
          (#[reference] ++ budgets).mapM fun part => return (← mkLambdaFVars c part).eta
        for function in updated, real in points do
          let arguments := function.getAppArgs
          unless function.isAppOfArity ``Function.update 6 do
            throwError "roundoff: {function} is no update"
          equations := equations.push (mkAppN
            (mkConst ``Function.update_self function.getAppFn.constLevels!)
            #[arguments[0]!, arguments[1]!, arguments[2]!, site, real, arguments[3]!])
        reals := reals ++ points
        functions := functions ++ targets
        replacements := (replacements ++ targets.zip updated).push (hypothesis.fvarId!, transferred)
      let localStatement := replaceReads functions reals statement
      let dropped := replacements.map (·.1)
      if dropped.any localStatement.containsFVar then
        throwError "roundoff: the statement reads a localized input otherwise"
      let arguments := binders.map fun binder =>
        ((replacements.find? (·.1 == binder.fvarId!)).map (·.2)).getD binder
      -- `mkAppN` does not check that the replacements have the types of the binders they fill.
      let mut remaining := type
      for argument in arguments, binder in binders do
        let .forallE _ domain body _ := remaining | throwError "roundoff: too many arguments"
        if dropped.contains binder.fvarId! then
          unless ← isDefEq (← inferType argument) domain do
            throwError "roundoff: {argument} does not fill {binder}"
        remaining := body.instantiate1 argument
      let mut equality ← mkEqRefl (← mkLambdaFVars reals localStatement)
      for equation in equations do
        equality ← mkCongr equality equation
      let value ← mkExpectedTypeHint (← mkEqMP equality (mkAppN proof arguments)) localStatement
      let kept := binders.filter (!dropped.contains ·.fvarId!)
      let positions := bounds.map fun position =>
        match localized.findIdx? (·.1 == position) with
        | some index => kept.size + (index + 1) * (parts + 1) - 1
        | none => (kept.idxOf? binders[position]!).getD position
      let all := kept ++ added
      return (← mkForallFVars all localStatement, ← mkLambdaFVars all value, positions)
    try attempt catch error =>
      if ← isTracingEnabledFor `roundoff then
        addTrace `roundoff m!"the input bounds stay universal: {error.toMessageData}"
      return (type, proof, bounds)

/-- The propagation theorem of the configured route `route` of a callee: the analysis of its
computation under the input bounds of `withInputBounds`, with the lemmas added since `base`. A
route that reads a discrete entry has none. The
analysis must take no function contract and apply the input bounds of the propagation theorems it
uses. The theorem keeps every input bound and, only where its statement or proof uses them, the
other implicit arguments, instances and hypotheses of the route (`dropUnused`); the bounds of inputs
it reads at one coordinate only are taken there (`localizeBounds`). -/
def propagationTheoremOf (base : Environment) (route : Route) (mixed : Bool) :
    TermElabM PropagationTheorem := do
  unless route.observation == .real do
    throwError "roundoff: the route reads a discrete entry exactly, with no error to propagate"
  let (computation, added) ← withContracts .configured route.computation mixed
    fun computation added _ => pure (computation, added)
  unless added.isEmpty do throwError "roundoff: the route applies a function under a contract"
  let some (lifted, bounds) ← withInputBounds computation mixed |
    throwError "roundoff: an argument holds values of the scalar but is no tensor or scalar"
  let proof ← generateProof lifted mixed
  let type ← instantiateMVars (← inferType proof)
  let (arity, optional) ← lambdaTelescope lifted fun binders _ =>
    return (binders.size, (← optionalArguments binders).filter (!bounds.contains ·))
  let (proof, type, kept, _) ← dropUnused proof type arity optional
  let bounds := bounds.filterMap kept.idxOf?
  let auxiliary ← addedDeclarations base #[type, proof]
  let unsupplied ← unsuppliedBounds proof auxiliary
  unless unsupplied.isEmpty do throwError "roundoff: the input bounds of {unsupplied} are premises"
  let arms ← usedPropagations #[type, proof] auxiliary
  let (type, proof, bounds) ← localizeBounds type proof kept.size bounds mixed
  return { type, proof, bounds, propagations := arms, auxiliary,
           primitives := primitivesOf #[proof] auxiliary }

/-- The propagation theorems of the callees of `computation` (`callees`) in this mode, registered
as rules, and why the others are not generated. Each is the propagation theorem
(`propagationTheoremOf`) of a configured route of a callee, analyzed with its own heartbeat budget
and declared under `theoremName` with `propagationSuffix`, or an earlier
one with its statement (`recordPropagation`), or the one that an imported module declared under
that name. A callee contributes when every route of it has one
and serves a composite (`isCompositePropagationRule`). -/
def calleePropagations (base : Environment) (computation : Expr) (mixed : Bool) :
    TermElabM (Array Name × Array String) := do
  let module ← getMainModule
  let reason (error : Exception) : TermElabM String := failureReason error
  -- The search, each callee's routes and each analysis have heartbeat budgets of their own.
  let found ← tryCatchRuntimeEx (Except.ok <$> withCurrHeartbeats (callees computation))
    (pure ∘ Except.error)
  if let .error error := found then return (#[], #[s!"the search for callees: {← reason error}"])
  let .ok found := found | return (#[], #[])
  let mut arms := #[]
  let mut failures := #[]
  for callee in found do
    let routes ← tryCatchRuntimeEx (Except.ok <$> withCurrHeartbeats do
          return (← operatorRoutes .configured callee).filter (!·.isEmpty))
        (pure ∘ Except.error)
    if let .error error := routes then
      failures := failures.push s!"{callee}: {← reason error}"
      continue
    let .ok (some routes) := routes | continue
    -- A rule makes its producer a boundary of normalization, so a callee is an arm only when
    -- every route of it has a propagation theorem: the analysis would not read the others.
    let rules := hash (roundoffRules.getState (← getEnv))
    let mut theorems := #[]
    let mut failure? := none
    for route in routes do
      let mut name ← propagationName
        (theoremName callee (propagationSuffix route.name mixed))
      if (← propagationTheorem? name).isNone then
        if (← getEnv).contains name then
          -- An imported module declared this route's propagation theorem: apply it.
          unless (propagationExtension.getState (← getEnv)).any (·.name == name) do
            failure? := some s!"{name}: declared by other means"
            break
          recordDeclared name
        else
          if let some known := (← propagationFailures.get).get? (module, name, rules) then
            failure? := some known
            break
          match ← tryCatchRuntimeEx (Except.ok <$> withCurrHeartbeats
              (propagationTheoremOf base route mixed))
              (pure ∘ Except.error) with
          | .ok generated => name ← recordPropagation name generated
          | .error error =>
            let known := s!"{name}: {← reason error}"
            propagationFailures.modify (·.insert (module, name, rules) known)
            failure? := some known
            break
      let declared ← tryCatchRuntimeEx (Except.ok <$> withCurrHeartbeats do
          let some generated ← propagationTheorem? name | return
          restorePropagations
            ((← propagationClosure #[generated.proof] generated.auxiliary).push name))
        (pure ∘ Except.error)
      if let .error error := declared then
        failure? := some s!"{name}: {← reason error}"
        break
      theorems := theorems.push name
    if let some failure := failure? then
      failures := failures.push failure
      continue
    -- The analysis indexes a rule by its normalized statement, so that is the one to check.
    let before := roundoffRules.getState (← getEnv)
    modifyEnv (roundoffRules.modifyState · (· ++ theorems))
    let checked ← tryCatchRuntimeEx (Except.ok <$> withCurrHeartbeats do
        let session ← Roundoff.Session.prepare
        theorems.findM? fun name => return !(← isCompositePropagationRule session name))
      (pure ∘ Except.error)
    let rejected? ← match checked with
      | .ok rejected? => pure <| rejected?.map fun name =>
        s!"{name}: its normalized conclusion does not read an operation"
      | .error error => do pure (some s!"{callee}: {← reason error}")
    if let some failure := rejected? then
      modifyEnv (roundoffRules.modifyState · fun _ => before)
      failures := failures.push failure
      continue
    arms := arms ++ theorems
  return (arms, failures)

/-- The analysis of a route: the statement and proof `roundoff_proof%` generates for `computation`
without the binders at `added` and those of `optionalArguments` that neither uses (`dropUnused`),
the number of binders kept and the labels of the contract hypotheses at `hypotheses` among them. -/
def analyzeRoute (computation : Expr) (mixed : Bool) (added : Array Nat)
    (hypotheses : Array (Nat × String)) : TermElabM (Expr × Expr × Nat × Array String) := do
  let proof ← generateProof computation mixed
  let type ← instantiateMVars (← inferType proof)
  let (arity, optional) ← lambdaTelescope computation fun arguments _ =>
    return (arguments.size, added ++ (← optionalArguments arguments))
  let (proof, type, kept, functions) ← dropUnused proof type arity optional hypotheses
  return (type, proof, kept.size, functions)

/-- A route's analysis (`analyzeRoute`) run in a task of its own: its outcome, the declarations
that the proof uses and the analysis added (`addedDeclarations`), and the messages and traces it
logged. -/
structure TaskAnalysis where
  /-- The analysis or the error it stopped at. -/
  outcome : Except Exception (Expr × Expr × Nat × Array String)
  /-- The declarations the analysis added that its statement and proof use. -/
  added : Array ConstantInfo
  /-- The messages it logged. -/
  messages : MessageLog
  /-- The traces it recorded. -/
  traces : PersistentArray TraceElem

/-- Start `analyzeRoute` in a task, from the current environment, with a heartbeat budget of its
own, fresh metavariable and elaboration states and a count of caught recursion depths of its own
(`caughtDepths`), as `coverRoute` analyzes a route. The environment holds that count as a
reference, and FloatLib's memo tables keep a failure only when the count did not change during its
computation, so a count shared with the other tasks and the command would make what an analysis
keeps, and the reason it fails with, depend on their timing. -/
def startAnalysis (computation : Expr) (mixed : Bool) (added : Array Nat)
    (hypotheses : Array (Nat × String)) (ref : Syntax) :
    TermElabM (Task (Except Exception TaskAnalysis)) := do
  let context ← read
  let state ← get
  let metaContext ← readThe Meta.Context
  let metaState ← getThe Meta.State
  let analysis : TermElabM TaskAnalysis := withRef ref do
    let depths ← IO.mkRef 0
    modifyEnv (caughtDepths.setState · (some depths))
    let base ← getEnv
    let outcome ← tryCatchRuntimeEx (Except.ok <$> analyzeRoute computation mixed added hypotheses)
      (pure ∘ Except.error)
    let added ← match outcome with
      | .ok (type, proof, _) => addedDeclarations base #[type, proof]
      | .error _ => pure #[]
    let core ← getThe Core.State
    return { outcome, added, messages := core.messages, traces := core.traceState.traces }
  let run ← withCurrHeartbeats <| Core.wrapAsync (cancelTk? := none) fun () => do
    modify fun core => { core with messages := {}, traceState := {} }
    (analysis.run' context state).run' metaContext metaState
  BaseIO.asTask (run ()).toBaseIO

/-- The outcome of an analysis that `startAnalysis` started, with its traces and, when it
succeeded, its messages and the declarations it added, as if it had run here. -/
def adoptAnalysis (task : Task (Except Exception TaskAnalysis)) :
    TermElabM (Except Exception (Expr × Expr × Nat × Array String)) := do
  match ← IO.wait task with
  | .error error => return .error error
  | .ok analysis =>
    modifyTraceState fun state => { state with traces := state.traces ++ analysis.traces }
    let .ok result := analysis.outcome | return analysis.outcome
    modifyThe Core.State fun state => { state with messages := state.messages ++ analysis.messages }
    tryCatchRuntimeEx (do restoreDeclarations analysis.added; return .ok result)
      (pure ∘ Except.error)

/-! ## Recorded routes -/

namespace Meaning

/-- Whether the constants of the module `module` count as definitions whose meaning
`meaningHash` follows, for the record of a route (`recordKey`): those of TorchLean and FloatLib. -/
def isTrackedModule (module : Name) : Bool :=
  module.getRoot.toString.startsWith "TorchLean" || module.getRoot == `FloatLib

/-- The constants that `terms` use, each once, in the order of their first use. -/
def usedConstantsInOrder (terms : Array Expr) : Array Name :=
  terms.foldl (init := #[]) fun names term =>
    term.getUsedConstants.foldl (init := names) fun names name =>
      if names.contains name then names else names.push name

mutual

/-- The hash of what the constant `name` means: its name, its type, its value when it is a
definition and the types of its constructors when it is an inductive type, mixed by
`mixMeaningHashes` with the meaning of the constants these use. The proofs of theorems are left out.
`cache` holds the meanings computed so far. -/
partial def meaningHash (cache : IO.Ref (Std.HashMap Name UInt64))
    (name : Name) : MetaM UInt64 := do
  if let some hash := (← cache.get)[name]? then return hash
  -- A constant whose meaning uses itself, which only unsafe code does, hashes itself as `0`.
  cache.modify (·.insert name 0)
  let some info := (← getEnv).find? name | return 0
  let (parts, block) : Array Expr × Array Name ← match info with
    | .defnInfo definition => pure (#[info.type, definition.value], #[])
    | .opaqueInfo definition => pure (#[info.type, definition.value], #[])
    | .inductInfo type => do
      let constructors ← type.ctors.toArray.mapM fun c => return (← getConstInfo c).type
      pure (#[info.type] ++ constructors, type.all.toArray)
    | _ => pure (#[info.type], #[])
  let hash ← mixMeaningHashes cache (parts.foldl (mixHash · ·.hash) (Hashable.hash name)) parts
    (block.push name)
  cache.modify (·.insert name hash)
  return hash

/-- `hash` mixed with the `meaning` of each constant that `terms` use, in the order of their first
use, but those of `skip` and those that come neither from a module of TorchLean or FloatLib nor
from the current file. -/
partial def mixMeaningHashes (cache : IO.Ref (Std.HashMap Name UInt64)) (hash : UInt64)
    (terms : Array Expr) (skip : Array Name := #[]) : MetaM UInt64 := do
  let env ← getEnv
  let mut hash := hash
  for used in usedConstantsInOrder terms do
    if skip.contains used then continue
    unless (env.getModuleIdxFor? used).all
        (isTrackedModule env.allImportedModuleNames[·]!) do continue
    hash := mixHash hash (← meaningHash cache used)
  return hash

end


end Meaning

/-- A route's scalar, mode, computation, and the positions and labels of the contracts it is
analyzed under. -/
abbrev AnalysisKey := String × Bool × Expr × Array Nat × Array (Nat × String)

/-- A propagation theorem that the theorem of a composed route applies, as the route's record
keeps it: its name and, unless an imported module declared it, the theorem this module generated
(`PropagationTheorem`). -/
structure RecordedArm where
  /-- The name the theorem is applied under. -/
  name : Name
  /-- The theorem generated in this module, or `none` for an imported one. -/
  generated? : Option PropagationTheorem

/-- The theorem that the analysis of a route found, as `coverRoute` records it for a later build:
its statement and proof, the number of binders it keeps, the labels of the contract hypotheses
among them, the declarations of this module that the statement and proof use, each after the ones
it uses, its description (`Description`) when this route declared it, and the propagation theorems
its proof applies, each after the ones it applies, when its callees' propagation theorems decided
it. A failed analysis has no record. -/
inductive RecordedOutcome where
  /-- The analysis found a theorem. -/
  | analysis (type proof : Expr) (kept : Nat) (functions : Array String)
      (declarations : Array ConstantInfo) (description? : Option Description)
      (arms : Array RecordedArm)

/-- The record of a route's analysis: the key of what the analysis read (`recordKey`), the
computation it analyzed and what it found. -/
structure RouteRecord where
  /-- The key of what the analysis read. -/
  key : UInt64
  /-- The computation analyzed. -/
  computation : Expr
  /-- What the analysis found. -/
  outcome : RecordedOutcome

/-- The meanings (`Meaning.meaningHash`) of the constants that the record keys of this module
have read so far. -/
initialize recordMeanings : IO.Ref (Std.HashMap Name UInt64) ← IO.mkRef {}

/-- The part of the record keys of this module that its imports fix (`importsFingerprint`), once
computed. -/
initialize recordFingerprint : IO.Ref (Option UInt64) ← IO.mkRef none

/-- The part of a record key that the imports of this module fix: the version of Lean, the name of
the module and the content hashes that Lake writes beside the parts of the imported modules that
this module loads, but those of TorchLean outside `TorchLean.Verify.RuntimeApprox`: their exported
data and code (`.olean.hash`, `.ir.hash`), and for an `import all` their private and server data
too (`.olean.private.hash`, `.olean.server.hash`). These hashes cover FloatLib's analysis, Mathlib,
and the rules and routes of the roundoff analysis; an edit of the documentation of an imported
module changes only its private and server data, and keeps the records. -/
def importsFingerprint : CoreM UInt64 := do
  if let some fingerprint ← recordFingerprint.get then return fingerprint
  let environment ← getEnv
  let mut fingerprint := mixHash (hash Lean.githash) (hash environment.mainModule)
  for imported in environment.header.modules do
    let module := imported.module
    if module.getRoot.toString.startsWith "TorchLean" &&
        !(`TorchLean.Verify.RuntimeApprox).isPrefixOf module then
      continue
    let olean ← findOLean module
    let parts := ["olean", "ir"] ++ if imported.importAll then ["olean.private", "olean.server"]
      else []
    for part in parts do
      let path : System.FilePath := s!"{olean.withExtension part}.hash"
      if ← path.pathExists then
        fingerprint := mixHash fingerprint (← IO.FS.readFile path).hash
  recordFingerprint.set (some fingerprint)
  return fingerprint

/-- The key of the record of the route whose analysis key is `key`: the part that the imports fix
(`importsFingerprint`), the route's scalar, mode, computation and contracts, the meaning of the
definitions of TorchLean and FloatLib that the computation uses (`Meaning.mixMeaningHashes`), the
rules registered and the options. -/
def recordKey (key : AnalysisKey) : CoreM UInt64 := do
  let (scalar, mixed, computation, added, hypotheses) := key
  let rules := (roundoffRules.getState (← getEnv)).foldl (mixHash · ·.hash) 0
  let meaning ← (Meaning.mixMeaningHashes recordMeanings 0 #[computation]).run'
  return #[← importsFingerprint, hash scalar, hash mixed, computation.hash, hash added,
    hash hypotheses, meaning, rules, hash (toString (← getOptions))].foldl mixHash 0

/-- The file of the record of the route `name` whose analysis key is `key`: a file of the directory
`roundoff-routes/<module>` of the build that holds the olean of this module, beside its `lib`
directory, or `none` when no directory of the search path holds that olean. -/
def recordFile? (name : Name) (key : AnalysisKey) : CoreM (Option System.FilePath) := do
  let (scalar, mixed, _, added, hypotheses) := key
  for root in ← searchPathRef.get do
    let olean := modToFilePath root `TorchLean.Verify.RuntimeApprox.Roundoff.Coverage "olean"
    if ← olean.pathExists then
      let build := (root.parent.bind (·.parent)).getD root
      let file := hash (name, scalar, mixed, added, hypotheses)
      return some (build / "roundoff-routes" / (← getMainModule).toString / s!"{file}.olean")
  return none

/-- `description` as the arguments of `_route.description`: its status, budget size, whether it
uses the IEEE hypothesis, the number of premise classes and of caveats, each class and its count,
each caveat and each primitive. -/
def encodeDescription (description : Description) : Expr :=
  mkAppN (mkConst `_route.description) (#[
      mkStrLit (if description.status == .proved then "proved" else "conditional"),
      mkRawNatLit description.budgetSize, mkRawNatLit (if description.usesIEEE then 1 else 0),
      mkRawNatLit description.premiseCounts.size, mkRawNatLit description.caveats.size] ++
    description.premiseCounts.flatMap (fun (kind, count) => #[mkStrLit kind, mkRawNatLit count]) ++
    description.caveats.map mkStrLit ++ description.primitives.map (Lean.mkConst ·))

/-- The description that `encodeDescription` wrote as `value`, if it is one. -/
def decodeDescription? (value : Expr) : Option Description := do
  let arguments := value.getAppArgs
  let natural (position : Nat) : Option Nat := match arguments[position]? with
    | some (.lit (.natVal value)) => some value
    | _ => none
  let text (position : Nat) : Option String := match arguments[position]? with
    | some (.lit (.strVal value)) => some value
    | _ => none
  let status ← match ← text 0 with
    | "proved" => some CoverageStatus.proved
    | "conditional" => some .conditional
    | _ => none
  let budgetSize ← natural 1
  let usesIEEE := (← natural 2) == 1
  let classCount ← natural 3
  let caveatCount ← natural 4
  let premiseCounts ← (Array.range classCount).mapM fun index =>
    return (← text (5 + 2 * index), ← natural (6 + 2 * index))
  let start := 5 + 2 * classCount
  let caveats ← (Array.range caveatCount).mapM (text <| start + ·)
  let primitives ← (arguments.extract (start + caveatCount)).mapM fun
    | .const name _ => some name
    | _ => none
  return { status, budgetSize, premiseCounts, caveats, primitives, usesIEEE }

/-- `arms` as the arguments of `_route.arms`: for each, its name and whether this module generated
it, and for a generated one the positions of its input bounds, the propagation theorems and
primitive theorems its proof uses and its auxiliary lemmas, each list after its length. -/
def encodeArms (arms : Array RecordedArm) : Expr :=
  mkAppN (mkConst `_route.arms) <| arms.flatMap fun arm =>
    match arm.generated? with
    | none => #[Lean.mkConst arm.name, mkRawNatLit 0]
    | some generated =>
      #[Lean.mkConst arm.name, mkRawNatLit 1, mkRawNatLit generated.bounds.size] ++
        generated.bounds.map mkRawNatLit ++ #[mkRawNatLit generated.propagations.size] ++
        generated.propagations.map (Lean.mkConst ·) ++ #[mkRawNatLit generated.primitives.size] ++
        generated.primitives.map (Lean.mkConst ·) ++ #[mkRawNatLit generated.auxiliary.size] ++
        generated.auxiliary.map (Lean.mkConst ·.name)

/-- The propagation theorems that `encodeArms` wrote as `value`, each generated one with its
statement, proof and auxiliary lemmas from `constants`, if it is such a value. -/
def decodeArms? (constants : Std.HashMap Name ConstantInfo) (value : Expr) :
    Option (Array RecordedArm) := Id.run do
  let arguments := value.getAppArgs
  let natural (position : Nat) : Option Nat := match arguments[position]? with
    | some (.lit (.natVal value)) => some value
    | _ => none
  let constant (position : Nat) : Option Name := match arguments[position]? with
    | some (.const name _) => some name
    | _ => none
  -- The list of `count` names after the length at `position`, and the position after it.
  let names (position : Nat) : Option (Array Name × Nat) := do
    let count ← natural position
    return (← (Array.range count).mapM (constant <| position + 1 + ·), position + 1 + count)
  let mut position := 0
  let mut arms := #[]
  while position < arguments.size do
    let (some name, some generated) := (constant position, natural (position + 1)) |
      return none
    position := position + 2
    if generated == 0 then
      arms := arms.push { name, generated? := none }
      continue
    let some (.thmInfo statement) := constants[name]? | return none
    let some count := natural position | return none
    let some bounds := (Array.range count).mapM (natural <| position + 1 + ·) | return none
    position := position + 1 + count
    let some (propagations, next) := names position | return none
    let some (primitives, next) := names next | return none
    let some (auxiliary, next) := names next | return none
    position := next
    let some auxiliary := auxiliary.mapM (constants[·]?) | return none
    let generated : PropagationTheorem :=
      { type := statement.type, proof := statement.value, bounds, propagations, auxiliary,
        primitives }
    arms := arms.push { name, generated? := some generated }
  return some arms

/-- The propagation theorems among `arms` that this module generated, each after its auxiliary
lemmas, as the record of a route keeps them: each constant once, and none of `declarations`, as an
auxiliary lemma may serve several of them. -/
def armConstants (declarations : Array ConstantInfo) (arms : Array RecordedArm) :
    Array ConstantInfo := Id.run do
  let mut seen : NameSet := declarations.foldl (·.insert ·.name) {}
  let mut constants := #[]
  for arm in arms do
    let some generated := arm.generated? | continue
    let statement : ConstantInfo := .thmInfo
      { name := arm.name, levelParams := [], type := generated.type, value := generated.proof }
    for info in generated.auxiliary.push statement do
      unless seen.contains info.name do
        seen := seen.insert info.name
        constants := constants.push info
  return constants

/-- Write `record` to `file`, as the constants of an olean: the declarations of its theorem, the
computation as the type of an axiom, the statement and proof as a theorem, its description as the
arguments of a definition (`encodeDescription`), the propagation theorems it applies that this
module generated (`armConstants`), and all it applies as the arguments of a definition
(`encodeArms`), and the key, number of binders, number of declarations and labels as the arguments
of a definition. It is written to a file of its own first and then renamed, so that a record is
read whole or not at all. -/
def saveRecord (file : System.FilePath) (record : RouteRecord) : IO Unit := do
  let .analysis type proof kept functions declarations description? arms := record.outcome
  let statement : Array ConstantInfo :=
    #[.thmInfo { name := `_route.theorem, levelParams := [], type, value := proof }] ++
      (description?.toArray.map fun description => .defnInfo
        { name := `_route.description, levelParams := [], type := .sort .zero,
          hints := .opaque, safety := .safe, value := encodeDescription description }) ++
      armConstants declarations arms ++ (if arms.isEmpty then #[] else #[.defnInfo
        { name := `_route.arms, levelParams := [], type := .sort .zero, hints := .opaque,
          safety := .safe, value := encodeArms arms }])
  let computation : ConstantInfo := .axiomInfo
    { name := `_route.computation, levelParams := [], type := record.computation,
      isUnsafe := false }
  let note : ConstantInfo := .defnInfo
    { name := `_route.note, levelParams := [], type := .sort .zero, hints := .opaque,
      safety := .safe,
      value := mkAppN (mkConst `_route.note) (#[mkRawNatLit record.key.toNat, mkRawNatLit kept,
        mkRawNatLit declarations.size] ++ functions.map mkStrLit) }
  let constants := declarations.push computation ++ statement |>.push note
  if let some directory := file.parent then IO.FS.createDirAll directory
  let written := file.addExtension s!"{← IO.Process.getPID}"
  saveModuleData written `_route
    { isModule := false, imports := #[], constNames := constants.map (·.name), constants,
      extraConstNames := #[], entries := #[] }
  IO.FS.rename written file

/-- The record that `saveRecord` wrote to `file`, if the file holds one. -/
def loadRecord? (file : System.FilePath) : IO (Option RouteRecord) := do
  unless ← file.pathExists do return none
  -- The record's terms stay in the region that holds them, which is never freed.
  let (data, _) ← readModuleData file
  let some (.defnInfo note) := data.constants.back? | return none
  let arguments := note.value.getAppArgs
  let natural (position : Nat) : Option Nat := match arguments[position]? with
    | some (.lit (.natVal value)) => some value
    | _ => none
  let (some key, some kept, some count) := (natural 0, natural 1, natural 2) | return none
  let functions := (arguments.extract 3).filterMap fun
    | .lit (.strVal value) => some value
    | _ => none
  let (some (.axiomInfo computation), some (.thmInfo statement)) :=
    (data.constants[count]?, data.constants[count + 1]?) | return none
  let named : Std.HashMap Name ConstantInfo :=
    data.constants.foldl (fun named info => named.insert info.name info) {}
  let description? := match named[`_route.description]? with
    | some (.defnInfo description) => decodeDescription? description.value
    | _ => none
  let some arms := (match named[`_route.arms]? with
    | some (.defnInfo arms) => decodeArms? named arms.value
    | some _ => none
    | none => some #[]) | return none
  return some { key := key.toUInt64, computation := computation.type,
                outcome := .analysis statement.type statement.value kept functions
                  (data.constants.extract 0 count) description? arms }

/-- Where the record of a route goes, the key it has, and the record an earlier build left there
with that key and the route's computation, if any (`lookupRecord`). -/
structure RecordLookup where
  /-- The file of the record, if there is a build directory for it. -/
  file? : Option System.FilePath
  /-- The key of the record. -/
  key : UInt64
  /-- The record an earlier build left, with this key and computation. -/
  found? : Option RouteRecord

/-- The lookups (`lookupRecord`) of the routes of one `#roundoff_coverage` command, by analysis
key. -/
abbrev Records := IO.Ref (Std.HashMap AnalysisKey RecordLookup)

/-- The lookup of the record of the route `name` whose analysis key is `key`, once per key in
`records`. The record an earlier build left is used only when its key and computation are those of
the route, and not at all while the environment variable `TORCHLEAN_ROUNDOFF_FRESH` is set. -/
def lookupRecord (records : Records) (name : Name) (key : AnalysisKey) : CoreM RecordLookup := do
  if let some lookup := (← records.get)[key]? then return lookup
  let file? ← recordFile? name key
  let recordKey ← recordKey key
  let fresh := (← IO.getEnv "TORCHLEAN_ROUNDOFF_FRESH").isSome
  let record? ← match file? with
    | some file => if fresh then pure none else (do try loadRecord? file catch _ => pure none)
    | none => pure none
  let found? := record?.filter fun record =>
    record.key == recordKey && record.computation == key.2.2.1
  let lookup := { file?, key := recordKey, found? }
  records.modify (·.insert key lookup)
  return lookup

/-- Analyze one route, declare its theorem as `name` when the analysis succeeds, and describe the
outcome. An analysis whose statement the theorem of an earlier route has (`sameStatement?`)
records that theorem, with that route's description of it (`CoverageEntry.reusing`), instead of
declaring another. The theorem keeps the binders at `added`, those of the contracts of functions,
whose hypotheses are at `hypotheses`, and the implicit arguments, instances and hypotheses of the
computation (`optionalArguments`) only where its statement or proof uses them. A configured route
over the heartbeat budget, and only such a route, is analyzed once more when its callees have
propagation theorems (`calleePropagations`), with these as rules, keeping the ones its proof
applies (`propagationClosure`) as its arms, unless an earlier route has its statement. That
analysis and the reading of its proof each have a budget of their own. The first analysis is the
one `started?` runs, if it is given (`adoptAnalysis`). With `recorded?`, the theorem an earlier
build found (`RecordedOutcome`) stands for the analysis: it is declared after the propagation
theorems it applies, the kernel checking them, it and its declarations here, and described as
recorded but for its reference, which is printed again, unless that fails, when the route is
analyzed. The outcome comes with what to record of it: its theorem, and nothing for a recorded
theorem or a failure. -/
def coverRoute (entry : CoverageEntry) (computation : Expr) (mixed : Bool) (name : Name)
    (ref : Syntax) (added : Array Nat := #[]) (hypotheses : Array (Nat × String) := #[])
    (started? : Option (Task (Except Exception TaskAnalysis)) := none)
    (recorded? : Option RecordedOutcome := none) :
    TermElabM (CoverageEntry × Option RecordedOutcome) := do
  let saved ← saveState
  let base ← getEnv
  let analyze := analyzeRoute computation mixed added hypotheses
  let declare (result : Expr × Expr × Nat × Array String) := do
    addDecl (.thmDecl { name, levelParams := [], type := result.1, value := result.2.1 })
    addDocStringCore name s!"Bound on the {entry.mode} error of the `{entry.routeText}` route of \
      `{entry.operator}` against its real reference, for the {entry.scalar} scalar, generated \
      by `#roundoff_coverage`.{(entry.route.map (·.sampleNote)).getD ""}"
    return (name, result)
  let reuse (result : Expr × Expr × Nat × Array String) := do
    match ← sameStatement? result.1 with
    | some earlier => pure (earlier.evidence, result)
    | none => declare result
  let replayed? ← match recorded? with
    | some (.analysis type proof kept functions declarations _ recordedArms) =>
      let known ← generatedPropagations.get
      let replay := withOptions (Elab.async.set · false) do
        -- The propagation theorems this module generated stay its own for the routes after it,
        -- as when they were generated, unless it has generated them again.
        let module ← getMainModule
        for arm in recordedArms do
          match arm.generated? with
          | none => recordDeclared arm.name
          | some generated =>
            unless (← generatedPropagations.get).contains (module, arm.name) do
              generatedPropagations.modify (·.insert (module, arm.name) generated)
        restorePropagations (recordedArms.map (·.name))
        restoreDeclarations declarations
        reuse (type, proof, kept, functions)
      match ← tryCatchRuntimeEx (some <$> replay) fun _ => pure none with
      | some generated => pure (some generated)
      | none => do saved.restore; generatedPropagations.set known; pure none
    | _ => pure none
  let (known?, recordedArms) : Option Description × Array Name := match replayed?, recorded? with
    | some _, some (.analysis _ _ _ _ _ description? arms) => (description?, arms.map (·.name))
    | _, _ => (none, #[])
  let mut generated ← match replayed? with
    | some generated => pure (.ok generated)
    | none => do
      let analyzed ← match started? with
        | some task => adoptAnalysis task
        | none => tryCatchRuntimeEx (Except.ok <$> analyze) (pure ∘ Except.error)
      match analyzed with
      | .ok result => tryCatchRuntimeEx (Except.ok <$> reuse result) (pure ∘ Except.error)
      | .error error => pure (.error error)
  let mut arms := recordedArms
  let mut auxiliary := #[]
  let mut composed := ""
  let mut scope? := none
  if let .error error := generated then
    if error.isMaxHeartbeat && entry.scalar == CoverageScalar.configured.label then
      saved.restore
      -- Later declarations get the macro scopes the first attempt left, as without a second one.
      let scope := (← getThe Core.State).nextMacroScope
      scope? := some scope
      try
        let (candidates, failures) ← calleePropagations base computation mixed
        if ← isTracingEnabledFor `roundoff then
          for failure in failures do
            addTrace `roundoff m!"no propagation theorem for {name}: {failure}"
        let missing := if failures.isEmpty then "" else
          s!" ({failures.size} callees whose propagation theorems failed)"
        if candidates.isEmpty then
          unless failures.isEmpty do
            composed := s!"; no propagation theorem of its callees{missing}"
        else
          -- The propagation theorems and auxiliary lemmas the proof uses are kept, and nothing
          -- else of the attempt.
          let attempt ← tryCatchRuntimeEx (Except.ok <$> do
              let result ← withCurrHeartbeats analyze
              withCurrHeartbeats do
                let kept ← addedDeclarations base #[result.1, result.2.1]
                let unsupplied ← unsuppliedBounds result.2.1 kept
                unless unsupplied.isEmpty do
                  throwError "roundoff: the input bounds of {unsupplied} are premises"
                return (result, ← propagationClosure #[result.1, result.2.1] kept, kept))
            (pure ∘ Except.error)
          saved.restore
          match attempt with
          | .ok (result, used, kept) =>
            match ← sameStatement? result.1 with
            | some earlier => generated := .ok (earlier.evidence, result)
            | none =>
              arms := used
              auxiliary := kept
              generated ← tryCatchRuntimeEx (Except.ok <$> withCurrHeartbeats do
                  restorePropagations used
                  restoreDeclarations kept
                  declare result)
                (pure ∘ Except.error)
          | .error second =>
            composed := s!"; with the propagation theorems of {candidates.size} routes of its \
              callees as rules{missing}: {← failureReason second}"
      finally
        modifyThe Core.State fun state => { state with nextMacroScope := scope }
  let (described, description?) ← match generated with
    | .error error => do
      let reason := (← failureReason error) ++ composed
      saved.restore
      let unsupported := reason.startsWith "roundoff: no numerical rule" ||
        reason.startsWith "roundoff: no proved arithmetic rule"
      pure ({ entry with status := if unsupported then .unsupported else .failed, reason }, none)
    | .ok (evidence, type, proof, arity, functions) => do
      if evidence == name then addDeclarationRangesFromSyntax name ref
      -- A theorem of an earlier route keeps that route's description, not one of this proof.
      match (coverageExtension.getState (← getEnv)).find? (·.evidence == evidence) with
      | some earlier => pure (entry.reusing earlier, none)
      | none =>
        let entry := { entry with evidence, status := .conditional, propagations := arms }
        tryCatchRuntimeEx (do
            let described ← withCurrHeartbeats <|
              describeTheorem entry arity type proof functions auxiliary known?
            pure (described, some described.description))
          fun error => return ({ entry with
            caveats := #[s!"the statement was not classified: {← failureReason error}"] }, none)
  -- Describing a composed theorem prints it, which takes macro scopes too.
  if let some scope := scope? then
    modifyThe Core.State fun state => { state with nextMacroScope := scope }
  if replayed?.isSome then return (described, none)
  match generated with
  | .error _ => return (described, none)
  | .ok (_, type, proof, kept, functions) =>
    let environment ← getEnv
    let declarations ← declarationsUsed (environment.getModuleIdxFor? · |>.isSome) #[type, proof]
    let recordedArms : Array RecordedArm ← arms.mapM fun name => do
      if (environment.getModuleIdxFor? name).isSome then return { name, generated? := none }
      return { name, generated? := ← propagationTheorem? name }
    return (described,
      some (.analysis type proof kept functions declarations description? recordedArms))

/-! ## Discrete routes -/

/-- The rules of a discrete reading (`Discrete`), with `>` and `≥` read as `<` and `≤`, a
selection of two indices as its definition and the reading of a tensor built from its
coordinates. -/
def discreteRules : Array Name :=
  #[``Discrete.decide_lt, ``Discrete.decide_le, ``Discrete.beq, ``Discrete.isNaN,
    ``Discrete.isInf, ``Discrete.decide_lt_val, ``Discrete.decide_le_val, ``Discrete.beq_val,
    ``Discrete.isNaN_val, ``Discrete.isInf_val, ``Discrete.decide_lt_native,
    ``Discrete.decide_le_native, ``Discrete.beq_native, ``Discrete.isNaN_native,
    ``Discrete.isInf_native, ``Discrete.pick_eq, ``gt_iff_lt, ``ge_iff_le, ``Tensor.get_ofCoordFn]

/-- The definitions of TorchLean, other than instances and projections, that compute a Boolean
and that `term` applies to a floating-point scalar, such as the comparisons of `Context` and the
order `Tensor.sortLE` of two entries, with the definitions of TorchLean of a Boolean that their
bodies use. A discrete reading unfolds them, so that its rules read the comparisons they make. -/
def comparisonDefinitions (term : Expr) : MetaM (Array Name) := do
  let environment ← getEnv
  -- A definition of TorchLean of a Boolean, other than an instance or a projection.
  let comparison? (constant : Name) : MetaM (Option DefinitionVal) := do
    unless constant.getRoot == `TorchLean && !constant.isInternal do return none
    let some (.defnInfo info) := environment.find? constant | return none
    if (← isInstance constant) || (← isProjectionFn constant) then return none
    forallTelescope info.type fun _ result => do
      return if (← whnfR result).isConstOf ``Bool then some info else none
  let applied ← IO.mkRef (#[] : Array DefinitionVal)
  discard <| Meta.transform term (pre := fun part => do
    let some constant := part.getAppFn.constName? | return .continue
    if (← applied.get).any (·.name == constant) then return .continue
    let some info ← comparison? constant | return .continue
    if ← part.getAppArgs.anyM fun argument => do isFloatScalar (← inferType argument) then
      applied.modify (·.push info)
    return .continue)
  let mut pending ← applied.get
  let mut found := pending.map (·.name)
  while let some info := pending.back? do
    pending := pending.pop
    for constant in info.value.getUsedConstants do
      if found.contains constant then continue
      let some used ← comparison? constant | continue
      found := found.push constant
      pending := pending.push used
  return found

/-- A comparison or classification of scalars of a backend in `term`, configured, native or
rounded, outside its proofs, or `none`. A proof, such as the bound of a list index, keeps the
comparisons of the term it was elaborated for, which do not change what the term computes. -/
def scalarComparison? (term : Expr) : MetaM (Option Expr) := do
  let term ← withoutProofs term
  let classifications := #[``ExecFloat.Binary.isNaN, ``ExecFloat.Binary.isInfinite,
    ``ExecFloat.Binary.isZero, ``Float32.isNaN, ``Float32.isInf, ``Float32.isFinite]
  let comparisons := #[``LT.lt, ``LE.le, ``GT.gt, ``GE.ge, ``BEq.beq, ``bne, ``Ord.compare, ``Eq,
    ``Ne, ``Algebraic.isNaN, ``Algebraic.isInf, ``Context.isGreater]
  (applicationsOf (classifications ++ comparisons) term).findM? fun application => do
    if classifications.any application.isAppOf then return true
    let some type := application.getAppArgs[0]? | return false
    isFloatScalar type

/-- Whether `type` may hold configured or native floating-point values (`hasFieldOf`): a tensor of
them, a function to them and a structure `Sample` with a field `value : Float32` do, though the
name `Sample` mentions none, and a type whose head is a variable may. A class holds none. -/
private def holdsValues (type : Expr) : MetaM Bool :=
  forallTelescope type fun _ result => do
    let result ← instantiateMVars result
    if (← isClass? result).isSome then return false
    let value (part : Expr) := part.isAppOf ``ExecFloat || part.isConstOf ``Float32
    pure (result.find? value).isSome <||> hasFieldOf scalarHead value true result

/-- The application or abstraction in `term`, outside its proofs, that uses a configured or native
floating-point value other than through its real value, or `none`. The values are those of the
variables `inputs` and of the variables that `term` binds. `ExecFloat.Binary.toReal` reads the
real value of a configured value, and of the binary32 import `ExecFloat.Binary.ofFloat32` of a
native one; a tensor or a structure of values is used through the entries and the fields that
`term` reads of it (`Tensor.get`, `Tensor.getFlat`, projections). A field of a value itself, such
as `Float32.toModel` or the code of a configured value, is its representation, a use other than
through its real value. The two zeros of a format have one real value, so a term with no such use
reads them alike. -/
def nonrealUse? (inputs : Array Expr) (term : Expr) : MetaM (Option Expr) := do
  let context ← getLCtx
  -- Whether `part` depends on a value: on an input or on a variable that `term` binds.
  let dependent (part : Expr) : Bool := part.hasAnyFVar fun id =>
    inputs.contains (.fvar id) || !context.contains id
  -- The argument of `application` whose real value, entry or field it reads.
  let read? (application : Expr) : MetaM (Option Nat) := do
    let some name := application.getAppFn.constName? | return none
    let arity := application.getAppNumArgs
    if name == ``ExecFloat.Binary.toReal then return some (arity - 1)
    if name == ``ExecFloat.Binary.ofFloat32 && arity ≥ 2 then return some (arity - 2)
    if (name == ``Tensor.get || name == ``Tensor.getFlat) && arity == 5 then return some 3
    let some field ← getProjectionFnInfo? name | return none
    if field.fromClass || arity != field.numParams + 1 then return none
    -- A field of a value itself, such as `Float32.toModel`, is its representation.
    let scalar ← scalarHead (← inferType (application.getArg! field.numParams))
    if scalar.isAppOf ``ExecFloat || scalar.isConstOf ``Float32 then return none
    return some field.numParams
  let found ← IO.mkRef none
  discard <| Meta.transform term (pre := fun part => do
    if (← found.get).isSome || !dependent part || (← isProof part) then return .done part
    match part with
    | .lam .. =>
      if ← lambdaTelescope part fun _ body => do
          pure (dependent body) <&&> holdsValues (← inferType body) then
        found.set part
        return .done part
      return .continue
    | .app .. =>
      let read ← read? part
      for position in [:part.getAppNumArgs] do
        let argument := part.getArg! position
        if read == some position || !dependent argument || (← isProof argument) then continue
        if ← holdsValues (← inferType argument) then
          found.set part
          return .done part
      return .continue
    | .proj _ _ record =>
      -- A field of a value itself, as `Float32.toModel` reads it, is its representation.
      let scalar ← scalarHead (← inferType record)
      if scalar.isAppOf ``ExecFloat || scalar.isConstOf ``Float32 then
        found.set part
        return .done part
      return .continue
    | _ => return .continue)
  found.get

/-- The exact reading of the discrete route `computation`: the theorem that the entry it reads is
the one computed from the real values of the inputs, under the hypothesis that each tensor and
scalar input of the configured or native scalar is finite where its proof uses it, with its proof
and the number of binders before that hypothesis. The reading rewrites with `discreteRules` and
unfolds the comparisons (`comparisonDefinitions`) and the tensor definitions it reaches, at most
four levels deep. A comparison or classification of scalars that no rule reads in the reals is the
error, and so is a use of a configured or native input other than through its real value
(`nonrealUse?`), such as its bits or the exponent of `frexp`. -/
def discreteTheorem (computation : Expr) : TermElabM (Except String (Expr × Expr × Nat)) :=
  lambdaTelescope computation fun arguments body => do
    -- The finiteness of a value of the configured or native scalar `type`.
    let finite? (type value : Expr) : MetaM (Option Expr) := do
      if type.isAppOf ``ExecFloat then
        return some (← mkEq (← mkAppM ``ExecFloat.Binary.isFinite #[value]) (mkConst ``Bool.true))
      if type.isConstOf ``Float32 then
        return some (← mkEq (mkApp (mkConst ``Float32.isFinite) value) (mkConst ``Bool.true))
      return none
    let mut premises := #[]
    for argument in arguments do
      let type ← scalarHead (← inferType argument)
      if let some premise ← finite? type argument then
        premises := premises.push premise
      else if type.isAppOfArity ``Tensor 3 then
        let scalar ← scalarHead type.getAppArgs[0]!
        let coordinate ← mkAppM ``Shape.Coord #[type.getAppArgs[1]!]
        let some premise ← withLocalDeclD `index coordinate fun index => do
            let some entry ← finite? scalar (← mkAppM ``Tensor.get #[argument, index]) |
              return none
            return some (← mkForallFVars #[index] entry) | continue
        premises := premises.push premise
    withLocalDeclsDND (premises.map (`hfinite, ·)) fun hypotheses => do
      let mut rules : SimpTheorems := {}
      for rule in discreteRules do rules ← rules.addConst rule
      for hypothesis in hypotheses do
        rules ← rules.add (.fvar hypothesis.fvarId!) #[] hypothesis
      let mut unfolded : NameSet := {}
      let mut result : Simp.Result := { expr := body }
      for round in [:4] do
        let definitions := ((← comparisonDefinitions result.expr) ++
          (← tensorDefinitions result.expr)).filter (!unfolded.contains ·)
        -- The rules apply at least once, also with nothing to unfold, as `beq_native` to `x == y`
        -- of `Float32`.
        if round > 0 && definitions.isEmpty then break
        for definition in definitions do
          rules ← rules.addDeclToUnfold definition
          unfolded := unfolded.insert definition
        let context ← Simp.mkContext (simpTheorems := #[rules, ← getSimpTheorems])
          (congrTheorems := ← getSimpCongrTheorems)
        result ← result.mkEqTrans (← simp result.expr context).1
      if let some residue ← scalarComparison? result.expr then
        return .error s!"roundoff: no exact rule reads `{← ppExpr residue}` in the reals"
      let inputs ← arguments.filterM fun argument => do
        pure !(← argument.fvarId!.getBinderInfo).isInstImplicit <&&>
          holdsValues (← inferType argument)
      if let some use ← nonrealUse? inputs result.expr then
        return .error s!"roundoff: `{← ppExpr use}` uses an input other than through its real value"
      let proof ← instantiateMVars (← result.getProof)
      let conclusion ← mkEq body result.expr
      -- The hypotheses the proof uses are one condition, their conjunction. A proof inside the
      -- reading, such as the bound of a list index, may use them too.
      let used := hypotheses.filter fun hypothesis =>
        proof.containsFVar hypothesis.fvarId! || conclusion.containsFVar hypothesis.fvarId!
      if used.isEmpty then
        return .ok (← mkForallFVars arguments conclusion, ← mkLambdaFVars arguments proof,
          arguments.size)
      let types ← used.mapM fun hypothesis => inferType hypothesis
      let condition := types.pop.foldr mkAnd types.back!
      withLocalDeclD `hfinite condition fun hypothesis => do
        let mut rest := hypothesis
        let mut parts := #[]
        for _ in [:used.size - 1] do
          parts := parts.push (← mkAppM ``And.left #[rest])
          rest ← mkAppM ``And.right #[rest]
        let proof := proof.replaceFVars used (parts.push rest)
        let conclusion := conclusion.replaceFVars used (parts.push rest)
        let binders := arguments.push hypothesis
        return .ok (← mkForallFVars binders conclusion, ← mkLambdaFVars binders proof,
          arguments.size)

/-- Analyze the discrete route `computation` (`discreteTheorem`), declare its theorem as `name`
unless the theorem of an earlier route has its statement (`sameStatement?`), and describe the
outcome. The theorem keeps the implicit arguments, instances and hypotheses of the computation
only where its statement or proof uses them (`dropUnused`), so a theorem whose values are Booleans
or indices takes no format, storage plan or code. -/
def coverDiscrete (entry : CoverageEntry) (computation : Expr) (name : Name) (ref : Syntax) :
    TermElabM CoverageEntry := do
  let saved ← saveState
  let outcome ← tryCatchRuntimeEx (Except.ok <$> do
      match ← discreteTheorem computation with
      | .error reason => return Except.error reason
      | .ok (type, proof, arity) =>
        let optional ← lambdaTelescope computation fun arguments _ =>
          optionalArguments arguments
        let (proof, type, kept, _) ← dropUnused proof type arity optional
        if let some earlier ← sameStatement? type then return .ok (Sum.inl earlier)
        addDecl (.thmDecl { name, levelParams := [], type, value := proof })
        addDocStringCore name s!"Exact reading of the `{entry.routeText}` route of \
          `{entry.operator}` from the real values of its inputs, for the {entry.scalar} scalar, \
          generated by `#roundoff_coverage`.{(entry.route.map (·.sampleNote)).getD ""}"
        addDeclarationRangesFromSyntax name ref
        return .ok (Sum.inr (type, proof, kept.size)))
    (pure ∘ Except.error)
  match outcome with
  | .error error =>
    let reason ← failureReason error
    saved.restore
    return { entry with status := .failed, reason }
  | .ok (.error reason) =>
    saved.restore
    return { entry with status := .unsupported, reason }
  | .ok (.ok (.inl earlier)) => return entry.reusing earlier
  | .ok (.ok (.inr (type, proof, arity))) =>
    describeTheorem { entry with evidence := name, status := .conditional } arity type proof #[]

/-- Whether a numerical rule of the analysis mentions a constant that `p` holds of: a registered
`roundoff_rule`, a rounding law or exact operation of a registered extension, or an import of one
into it. -/
def coverOperator.awaitedUnsupported?.isMentionedByRule (p : Name → Bool) : CoreM Bool := do
  let environment ← getEnv
  let extension ← Roundoff.extension
  let rules := roundoffRules.getState environment ++ extension.roundings.map (·.2) ++
    extension.exactOperations.map (·.1)
  return extension.imports.any (p ·.target) || rules.any fun rule =>
    (environment.find? rule).any fun info => (info.type.find? (·.constName?.any p)).isSome

/-- The outcomes of the routes one `#roundoff_coverage` command has analyzed, by `AnalysisKey`. -/
abbrev Analyses := IO.Ref (Std.HashMap AnalysisKey CoverageEntry)

/-- A route that a `#roundoff_coverage` command analyzes: its key, the arguments of `coverRoute`
its analysis reads, and the syntax it is reported at. -/
structure PlannedAnalysis where
  /-- The route's key in `Analyses`. -/
  key : AnalysisKey
  /-- The computation, under its contracts. -/
  computation : Expr
  /-- Whether the analysis is mixed. -/
  mixed : Bool
  /-- The positions of the contract binders. -/
  added : Array Nat
  /-- The positions and labels of the contract hypotheses. -/
  hypotheses : Array (Nat × String)
  /-- The syntax of the command's entry. -/
  ref : Syntax
  /-- The name of the route's theorem. -/
  name : Name

/-- The number of analyses that a `#roundoff_coverage` command runs in tasks of their own ahead of
its routes. It is fixed, as the environment each one starts from depends on it. -/
def analysesAhead : Nat := 8

/-- The analyses of one `#roundoff_coverage` command that run in tasks of their own ahead of their
routes: those not started yet, in the command's order, and those started and not yet taken by
their route, by key. An analysis starts once the command has analyzed a route of its scalar and
mode in its own thread, so that it finds the rules that analysis prepared (`Session.prepare`) and
the equations it realized, and at most `analysesAhead` are started at a time. -/
structure Prefetch where
  /-- The analyses not started yet, in the command's order. -/
  pending : Array PlannedAnalysis := #[]
  /-- The analyses started and not yet taken by their route. -/
  started : Std.HashMap AnalysisKey (Task (Except Exception TaskAnalysis)) := {}
  /-- The scalars and modes of the routes analyzed in the command's own thread. -/
  prepared : Array (String × Bool) := #[]

/-- Record that the command analyzed a route of the scalar and mode `inline?`, if any, in its own
thread, and start (`startAnalysis`) the first pending analyses of scalars and modes so analyzed
whose outcomes neither `analyses` holds nor an earlier build recorded (`lookupRecord`), while fewer
than `analysesAhead` are started. -/
def startAnalyses (prefetch : IO.Ref Prefetch) (analyses : Analyses) (records : Records)
    (inline? : Option (String × Bool)) : CommandElabM Unit := do
  let state ← prefetch.get
  let state := match inline? with
    | some kind => if state.prepared.contains kind then state
      else { state with prepared := state.prepared.push kind }
    | none => state
  let done ← analyses.get
  let (started, pending) ← liftTermElabM <| state.pending.foldlM (init := (state.started, #[]))
    fun (started, pending) planned => do
      if done.contains planned.key || started.contains planned.key then
        return (started, pending)
      if (← lookupRecord records planned.name planned.key).found?.isSome then
        return (started, pending)
      let prepared := state.prepared.contains (planned.key.1, planned.mixed)
      unless prepared && started.size < analysesAhead do return (started, pending.push planned)
      return (started.insert planned.key (← startAnalysis planned.computation planned.mixed
        planned.added planned.hypotheses planned.ref), pending)
  prefetch.set { state with pending, started }

/-- Whether `computation` uses the constant `awaited`, directly or through the values of the
definitions it uses. The search is breadth first, so that a near use is found before the
definitions of the scalar's arithmetic are expanded. -/
def coverOperator.awaitedUnsupported?.isConstantUsed (computation : Expr) (awaited : Name) :
    CoreM Bool := do
  let environment ← getEnv
  let mut queue := computation.getUsedConstants
  let mut reached : NameSet := queue.foldl (·.insert ·) {}
  let mut index := 0
  while index < queue.size do
    let constant := queue[index]!
    index := index + 1
    if constant == awaited then return true
    let some (.defnInfo info) := environment.find? constant | continue
    for used in info.value.getUsedConstants do
      unless reached.contains used do
        reached := reached.insert used
        queue := queue.push used
  return false

/-- The reason the route `computation` of an entry awaiting a numerical rule for `awaited` is
unsupported, without its analysis: no numerical rule mentions `awaited`
(`coverOperator.awaitedUnsupported?.isMentionedByRule`), and the route applies it
(`coverOperator.awaitedUnsupported?.isConstantUsed`), so the analysis could read it only by
unfolding it. -/
def coverOperator.awaitedUnsupported? (awaited : Name) (computation : Expr) :
    CoreM (Option String) := do
  if ← coverOperator.awaitedUnsupported?.isMentionedByRule (· == awaited) then return none
  unless ← coverOperator.awaitedUnsupported?.isConstantUsed computation awaited do return none
  return some s!"roundoff: not analyzed: the route applies `{awaited}`, which no numerical rule \
    mentions, and its `#roundoff_coverage` entry awaits a rule for it"

/-- Analyze every route of `operator` for every backend and mode, and record each. A route that
applies a registered operator specification to local variables is recorded with that
specification's outcome instead of being analyzed again, and so is one whose computation is that of
a route in `analyses`, with that route's outcome. Every route is analyzed under the contracts of
the functions its variables supply, and a native route also under those of the `hostFunctions`,
unless it fails under them only. A route that applies `awaited?` is recorded unsupported without an
analysis while no rule mentions it (`coverOperator.awaitedUnsupported?`). A discrete route is read
exactly (`coverDiscrete`), once for both modes. The attributes in `fixed` are the given terms. A
route takes the analysis that `prefetch` started for it, if any, and otherwise the outcome that an
earlier build recorded for it (`lookupRecord`), if any; it records the outcome of its analysis.
With `plan?`, no route is analyzed or read: each is recorded as conditional, and pushed to `plan?`
unless it is discrete or recorded unsupported for `awaited?`. -/
def coverOperator (family operator : Name) (ref : Syntax) (analyses : Analyses)
    (records : Records) (prefetch : IO.Ref Prefetch)
    (plan? : Option (IO.Ref (Array PlannedAnalysis)))
    (fixed : Array (Name × Term) := #[]) (awaited? : Option Name := none) :
    CommandElabM Unit := do
  let record (entry : CoverageEntry) := modifyEnv (coverageExtension.addEntry · entry)
  for backend in #[CoverageScalar.configured, .native, .rounded] do
    let base : CoverageEntry :=
      { family, operator, scalar := backend.label, mode := "", status := .unsupported }
    let outcome ← liftTermElabM <|
      tryCatchRuntimeEx (Except.ok <$> operatorRoutes backend operator fixed)
        (pure ∘ Except.error)
    match outcome with
    | .error error =>
      record { base with status := .failed, reason := ← liftTermElabM (failureReason error) }
    | .ok none => record { base with reason := "the scalar type is fixed" }
    | .ok (some #[]) => record { base with reason := "its definition records no readable tensor" }
    | .ok (some routes) =>
      for route in routes do
        -- Each route is analyzed in a metavariable context of its own, so a universe that the
        -- route leaves open, as one of a type other than the scalar's, is fixed at 0.
        let route := { route with
          computation := route.computation.replaceLevel fun | .mvar _ => some .zero | _ => none }
        let awaitedReason? ← match awaited? with
          | some awaited =>
            liftCoreM (coverOperator.awaitedUnsupported? awaited route.computation)
          | none => pure none
        for mixed in backend.modes do
          let mode := if mixed then "mixed" else "absolute"
          let entry := { base with route := some route.name, mode }
          let recorded := coverageExtension.getState (← getEnv)
          let link? := route.link?.filter (·.1 != operator)
          let linked := link?.bind fun (target, targetRoute) =>
            recorded.find? fun previous =>
              previous.operator == target && previous.route == some targetRoute &&
                previous.scalar == entry.scalar && previous.mode == entry.mode
          match linked, awaitedReason? with
          | some previous, _ =>
            record { previous with family, operator, route := some route.name, link? }
          | none, some reason => record { entry with reason }
          | none, none =>
            if route.observation != .real then
              -- The exact reading does not depend on the mode: the mixed one is the absolute one.
              if mixed then
                if let some absolute := recorded.findRev? fun previous =>
                    previous.operator == operator && previous.route == some route.name &&
                      previous.scalar == entry.scalar && previous.mode == "absolute" then
                  record { absolute with mode }
                  continue
              if plan?.isSome then
                record { entry with status := .conditional }
                continue
              record (← liftTermElabM <| withRef ref <| coverDiscrete entry route.computation
                (theoremName operator (exactSuffix route.name backend)) ref)
              continue
            let name :=
              theoremName operator (theoremSuffix route.name backend mixed)
            let cover (hosted : Bool) := do
              -- The contracts are bound apart, so that the analysis keeps its own heartbeat budget.
              let (computation, added, hypotheses) ← liftTermElabM <|
                withContracts backend route.computation mixed
                  (fun computation added hypotheses => pure (computation, added, hypotheses)) hosted
              let key := (entry.scalar, mixed, computation, added, hypotheses)
              if let some earlier := (← analyses.get)[key]? then return entry.reusing earlier
              if let some plan := plan? then
                plan.modify (·.push { key, computation, mixed, added, hypotheses, ref, name })
                let planned := { entry with status := .conditional }
                analyses.modify (·.insert key planned)
                return planned
              let started? ← prefetch.modifyGet fun state =>
                (state.started[key]?, { state with started := state.started.erase key })
              let lookup ← liftCoreM <| lookupRecord records name key
              let recorded? := if started?.isSome then none else lookup.found?.map (·.outcome)
              let (covered, recording?) ← liftTermElabM <| withRef ref <|
                coverRoute entry computation mixed name ref added hypotheses started? recorded?
              if let (some file, some outcome) := (lookup.file?, recording?) then
                try saveRecord file { key := lookup.key, computation, outcome } catch _ => pure ()
              analyses.modify (·.insert key covered)
              -- A recorded route prepares nothing for the analyses started after it.
              startAnalyses prefetch analyses records
                (if started?.isNone && recorded?.isNone then some (entry.scalar, mixed) else none)
              return covered
            let covered ← cover true
            -- A native route that the host contracts take past an unread host function to a
            -- failure, such as the heartbeat budget, keeps its outcome without those contracts.
            if (backend matches .native) && covered.status == .failed then
              let bare ← cover false
              if bare.status != .failed then
                record { bare with reason := s!"{bare.reason}; under the contracts of the \
                  host functions: {covered.reason}" }
                continue
            record covered

/-- The public definitions of the imported modules `root` and under it that return a tensor or a
value of one of their type parameters, as the scalar of a generic function is (`isValueFunction`,
which selects their value routes), in name order. Instances, projections, auxiliary declarations
and the declarations that an earlier `#roundoff_coverage` has recorded, in this module or one it
imports, are left out. -/
def moduleFunctions (root : Name) : CommandElabM (Array Name) := do
  let env ← getEnv
  let recorded := coverageExtension.getState env
  let mut found := #[]
  for (name, info) in env.constants.map₁.toList do
    unless info matches .defnInfo _ do continue
    let some index := env.getModuleIdxFor? name | continue
    unless root.isPrefixOf env.header.moduleNames[index.toNat]! do continue
    if isPrivateName name || name.isInternalDetail || isAuxRecursor env name ||
        isNoConfusion env name || isInstanceCore env name ||
        (env.getProjectionFnInfo? name).isSome || recorded.any (·.operator == name) then
      continue
    if ← liftTermElabM <| isValueFunction name then found := found.push name
  return found.qsort (·.toString < ·.toString)

/-- The modules `root` and under it whose sources lie in the package of the file being elaborated,
named by their paths, or none when that file's path does not end in its module's path, as for an
anonymous input. The package directory is that path without its module's path. -/
def sourceModules (root : Name) : CommandElabM (Option (Array Name)) := do
  let file ← getFileName
  let modulePath := System.mkFilePath ((← getMainModule).components.map (·.toString))
  let suffix := (modulePath.addExtension "lean").toString
  unless file.endsWith suffix do return none
  let directory := System.FilePath.mk (file.dropEnd suffix.length).toString /
    System.mkFilePath (root.components.map (·.toString))
  let mut modules := #[]
  if ← (directory.addExtension "lean").pathExists then modules := modules.push root
  if ← directory.isDir then
    for path in ← directory.walkDir do
      if path.extension == some "lean" then
        let relative := System.FilePath.mk
          ((path.withExtension "").toString.drop (directory.toString.length + 1)).toString
        modules := modules.push (relative.components.foldl Name.str root)
  return some (modules.qsort Name.lt)

/-- The modules under `root` with sources in the package of the file being elaborated
(`sourceModules`) that it does not import, directly or not. `every root` fails with an error
while there is one, since `moduleFunctions` sees the imported modules only. -/
def unimportedModules (root : Name) : CommandElabM (Array Name) := do
  let imported := (← getEnv).header.moduleNames
  return ((← sourceModules root).getD #[]).filter (!imported.contains ·)

/-- An entry of `#roundoff_coverage`: a declaration or a registered operator with some attributes
fixed, as `Op.reduce (order := .pairwise)`, either of them awaiting a numerical rule for a
definition, as `Op.mulDivJet (k := 2) awaiting Numeric.QuotientArithmetic.rational`, or `every M`,
the declarations `moduleFunctions M` finds. -/
syntax roundoffCoverageTargetStx := (&"every " ident) <|>
  (ident (" (" ident " := " term ")")* (&" awaiting " ident)?)

/-- `#roundoff_coverage family := operator, ...` analyzes every route of each registered operator
with `roundoff` and records the outcome, by family. An operator listed with fixed attributes has
those routes again with the attributes fixed, one awaiting a numerical rule for a definition records
the routes that apply it unsupported, without their analysis, while no rule mentions it
(`coverOperator.awaitedUnsupported?`), and `every M` stands for each scalar or tensor function of
the modules `M` and those under it (`moduleFunctions`), which must all be imported
(`unimportedModules`). -/
syntax (name := roundoffCoverageStx) "#roundoff_coverage"
    (ppLine ident " := " roundoffCoverageTargetStx,+)+ :
  command

@[command_elab roundoffCoverageStx, inherit_doc roundoffCoverageStx]
def elabCoverage : CommandElab
  | `(#roundoff_coverage $[$families := $entries,*]*) => do
    let prefetch ← IO.mkRef ({} : Prefetch)
    let records ← IO.mkRef {}
    let run (plan? : Option (IO.Ref (Array PlannedAnalysis))) : CommandElabM Unit := do
      let analyses ← IO.mkRef {}
      for family in families, group in entries do
        for entry in group.getElems do
          -- One `if let` for each alternative of `roundoffCoverageTargetStx`: a `match` over the
          -- two quotations recognises the first alternative only.
          if let `(roundoffCoverageTargetStx| every $root:ident) := entry then
            let unimported ← unimportedModules root.getId
            unless unimported.isEmpty do
              throwErrorAt root "`every {root.getId}` sees the imported modules only, and these \
                modules under it are not imported: {unimported}"
            let names ← moduleFunctions root.getId
            if names.isEmpty then
              throwErrorAt root "no imported module under {root.getId} has such a function"
            for name in names do
              coverOperator family.getId name entry analyses records prefetch plan?
          else if let `(roundoffCoverageTargetStx| $operator:ident $[ ($names := $values)]*
              $[awaiting $awaited?]?) := entry then
            let name ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo operator
            let awaited? ← awaited?.mapM (liftCoreM <| realizeGlobalConstNoOverloadWithInfo ·)
            coverOperator family.getId name entry analyses records prefetch plan?
              (names.map (·.getId) |>.zip values) awaited?
          else throwUnsupportedSyntax
    -- The command runs once without analyses, recording the routes it would analyze and leaving
    -- nothing else behind, and then with them, started ahead of their routes (`Prefetch`).
    let plan ← IO.mkRef #[]
    let saved ← get
    run plan
    set saved
    prefetch.set { pending := ← plan.get }
    run none
  | _ => throwUnsupportedSyntax

/-- Declare, as `TorchLean.Roundoff.<callee>.<route>_<kind>_of_input_bounds`, the propagation
theorem (`propagationTheoremOf`) of every configured route of `callee` in this mode, after the
propagation theorems its proof applies, unless an earlier one has its statement
(`recordPropagation`), which is declared instead if it is not yet, and then nothing the analysis
added is kept. A route whose theorem an analysis earlier in this module generated, as an arm of a
composite, is not analyzed again: that theorem is declared if it is not yet. Nor is one whose
theorem an imported module declared: that theorem is applied (`recordDeclared`), as the analysis of
a composite applies it (`calleePropagations`). Each analysis has a heartbeat budget of its own, and
one that fails is an error. -/
def declarePropagations (callee : Name) (mixed : Bool) (ref : Syntax) : TermElabM Unit := do
  let routes ← withCurrHeartbeats do
    return (← operatorRoutes .configured callee).filter (!·.isEmpty)
  let some routes := routes | throwError "roundoff: {callee} has no configured routes"
  for route in routes do
    let name := theoremName callee (propagationSuffix route.name mixed)
    -- The analysis of a composite earlier in this module may have generated it as an arm.
    if let some earlier ← propagationTheorem? name then
      restorePropagations ((← propagationClosure #[earlier.proof] earlier.auxiliary).push name)
      continue
    if (← getEnv).contains name then
      -- An imported module declared this route's propagation theorem: apply it.
      unless (propagationExtension.getState (← getEnv)).any (·.name == name) do
        throwErrorAt ref "roundoff: {name} is declared, but not as a propagation theorem"
      recordDeclared name
      continue
    let base ← getEnv
    let generated ← withCurrHeartbeats <|
      propagationTheoremOf base route mixed
    let applied ← recordPropagation name generated
    if applied != name then
      -- The earlier theorem is applied instead, so nothing this analysis added is kept.
      setEnv base
      let some earlier ← propagationTheorem? applied |
        throwError "roundoff: no propagation theorem {applied}"
      restorePropagations ((← propagationClosure #[earlier.proof] earlier.auxiliary).push applied)
      continue
    restorePropagations (← propagationClosure #[generated.proof] generated.auxiliary)
    restoreDeclarations generated.auxiliary
    addDecl (.thmDecl { name, levelParams := [], type := generated.type, value := generated.proof })
    modifyEnv (propagationExtension.addEntry · (generated.toDeclaredPropagation name))
    addDocStringCore name "Error bound of a route of an operation under the hypothesis that each \
      input lies within real budgets of real references: a propagation theorem declared by \
      `#roundoff_propagation`."
    addDeclarationRangesFromSyntax name ref

/-- `#roundoff_propagation mode := operation, ...` declares, under `TorchLean.Roundoff.<operation>`,
the propagation theorems of every configured route of each operation in `mode`, `absolute` or
`mixed`, as the second analysis of a composite declares those of its callees
(`calleePropagations`), each unless an earlier one has its statement. -/
syntax (name := roundoffPropagationStx) "#roundoff_propagation"
    (ppLine ident " := " ident,+)+ : command

@[command_elab roundoffPropagationStx, inherit_doc roundoffPropagationStx]
def elabPropagation : CommandElab
  | `(#roundoff_propagation $[$modes := $groups,*]*) => do
    for mode in modes, group in groups do
      let mixed ← match mode.getId with
        | `absolute => pure false
        | `mixed => pure true
        | _ => throwErrorAt mode "#roundoff_propagation: the mode is `absolute` or `mixed`"
      for operation in group.getElems do
        let callee ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo operation
        liftTermElabM <| withRef operation <| declarePropagations callee mixed operation
  | _ => throwUnsupportedSyntax

end TorchLean.Roundoff
