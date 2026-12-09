/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import FloatLib.Tactic.Roundoff
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Transcendentals
public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Tensor.SomeTensor
public import TorchLean.Tensor.Reduce.Backward
public import TorchLean.Tensor.Contract
public import TorchLean.Tensor.Cumulative
public import TorchLean.Tensor.Layers.Activation
public import TorchLean.Tensor.Reduce.Fold
public import TorchLean.Tensor.Reduce.Order
public import TorchLean.Verify.RuntimeApprox.Rounding
public import TorchLean.Verify.RuntimeApprox.Roundoff.Recovery
public import Mathlib.Data.Rat.Cast.Lemmas
public import TorchLean.Verify.RuntimeApprox.Roundoff.Fold
public import TorchLean.Verify.RuntimeApprox.Roundoff.Mixed
public import TorchLean.Tensor.List
public meta import Mathlib.Util.Qq
public meta import Lean.Meta.Match.MatcherInfo
public meta import TorchLean.Verify.RuntimeApprox.Roundoff.Rules
public import FloatLib.Tactic.Roundoff.Extension
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules

/-!
# Tensors in `roundoff`

FloatLib's `roundoff` analysis constructs numerical proofs from configured floating-point code
(`FloatLib.Tactic.Roundoff`), and TorchLean's tensors join it as one `Extension`. Tensors and their
storage stay folded during program normalization, an entry is read by `Tensor.get` at a coordinate,
and the coordinate laws read it through the specification operation that computes it. Tensor folds
and finite index loops reuse one scalar invariant theorem through the coordinates (`fold_error`,
`fold_mixedError`), without unrolling their elements, and operations on several tensors reduce over
their shared coordinates. Sums are `Tensor.sum` and the entries of `reduce .sum` and `cumsum`.
`Tensor.sum` and a sum over every axis are the flat fold of the input, a sum over one axis cast to
the shape without it is the fold of the vector along that axis, and an entry of `cumsum` is the fold
of its prefix. Other entries of `reduce .sum` are read by the rule `reduce_sum_apply`. These reads
are of the left fold, the default reduction order. An entry of `reduce`, `contract`,
`matmulCommonBatch`, `cumprod` or a sum or average `pool` in another order is read as that order's
fold by the program rewrites of `TorchLean.Verify.RuntimeApprox.Roundoff.Rules.ReduceOrder`, one
priority below the registered rules, which they would otherwise match in the left fold too. A
transpose, such as `(Shape.scalar ++ [k, w]).swapAdjacentAtDepth 0`, has its output shape reduced to
its extents, so that matching a rule stated at literal extents against the transposed operand stays
within the matcher's budget. A shape cast whose equality states its source at another spelling, such
as an equality from `s.eraseAxes axes` for a cast from `s.reduce axes false`, has it restated at the
cast's own shapes once its arguments are simplified, so that the cast laws apply to it.

A pattern match on a length `k` that is not a literal, such as the length of a vector softmax, is
read at `k - 1 + 1` when the read coordinate or a hypothesis shows `0 < k`, and the tensors it
matches on are cast to that length. In the same way a rule stated at a successor length `n + 1`,
such as a vector theorem, applies to a tensor whose outer extent `k` is not literal, read at
`k - 1 + 1`, and with `Roundoff/Rules/ImportedReads.lean` also through an import of the read into
another carrier where its producer does not unfold. A producer with a `roundoff_read` stays
folded where its shape is not literal, and its read applies, except where the entry it exposes
reads that producer again at a shape with the same axes, such as a row read of a vector.

A contraction is read as one fold for each output entry. Matrix-vector, vector-matrix and matrix
products are read before that, as their loops over the shared axis, so a layer that
multiplies by a matrix is analyzed as the loop it computes. A concatenation is read at the tensor
whose block holds the coordinate, and a two-block concatenation as its two branches. An index
selection, the gather that batches every axis but the selected one, is read at its selected index,
and a permutation by `Shape.adjacentSwap` at the coordinate with the two swapped indices exchanged.

On an IEEE descriptor, the `exp` and `log` of the configured `MathFunctions` TorchLean selects and
the scalar context's `expm1`, `log1p` and `Context.expMul` are registered as FloatLib's correctly
rounded `exp`, `log`, `expm1`, `logp1` and `expMul`. The theorems below give the real value of a
max-absolute reduction of finite values, bound every entry of a finite vector by its entry at
`argmax` or at `Softmax.pivot`, and decode tensor folds through the codecs around their steps.

An IEEE `maximum`, `minimum`, `fmax`, `fmin` or `clamp` of exact data, such as inputs, their
entries, numerals and selections among them, is read through its definition outside loop steps,
so that its cases are analyzed exactly. A loop step, an extremum of computed values and a maximum
against zero keep the finite-operand rules (`toReal_maximum`).

## Using it

To bound the rounding error of a function of your own, write it over any scalar `α` with the
operations it uses, state its bound at a configured binary value with `roundoff mixed theorem`
(`roundoff theorem` for an absolute bound), and evaluate the theorem at concrete inputs with
`#roundoff_check`:

```lean
import TorchLean.Tensor.Literal
import TorchLean.Verify.RuntimeApprox.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open TorchLean

namespace MyModel

/-- The squared distance between two tensors of one shape. -/
def sqDist {α : Type} [Storage α] [Add α] [Sub α] [Mul α] [Zero α] {s : Shape}
    (x y : Tensor α s) : α :=
  Tensor.sum (Tensor.square (x - y))

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

roundoff mixed theorem sqDist_mixedError :=
  fun [Storage Value] {s : Shape} (x y : Tensor Value s) (hformat : format.isIEEE = true) =>
    ExecFloat.Binary.toReal (sqDist x y)

#roundoff_check sqDist_mixedError (s := [3]) (x := ([0.1, 0.2, 0.3] : Tensor Binary32 [3]))
  (y := ([0.3, 0.1, 0.25] : Tensor Binary32 [3]))

end MyModel
```

The check prints:

```text
evaluated at 1 input
  computed value  5.2500010e-2
  reference       5.2500006e-2 (exact)
  error           3.874e-9
  bound           1.788e-8 (bound / error = 4.62)
  premises        1 hold, 0 do not, 1 not evaluated
  bound / |reference| = 3.41e-7: the bound fixes the sign of the result where the premises hold.
  This is a report at the inputs above, not a proof.
```

The theorem holds at every shape `s`. The premise that holds is `format.isIEEE = true`. The other
asks of each step of the sum that both entries are finite, that the magnitude of the difference of
their decoded values is at most the largest finite value, and that the square and the partial sum,
each enlarged by its error bound, are at most the largest finite value; the check evaluates no
condition on every step of a loop. A `roundoff` theorem bounds one function; TorchLean does not
compose such theorems into a bound of a whole model.
-/

public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange

/-- `Tensor.maxAbs` read through an observation `obs` of the scalar, on values with a property
`ok` that zero and every entry have and `abs` and `max` keep: when each such value equals itself,
`obs` reads its absolute value as `absObs` and the `max` of two of them as the `max` of their
observations, the observation of `maxAbs` is the left fold of `max` over `absObs` of the entries,
from `obs 0`. The configured instance is `toReal_maxAbs`, the rounded one `val_maxAbs_rounded`. -/
theorem Roundoff.obs_maxAbs {α β : Type} [Storage α] [MathFunctions α] [BEq α] [Max α] [Zero α]
    [Max β] {shape : Shape} (obs absObs : α → β) (ok : α → Prop) (input : Tensor α shape)
    (zero : ok 0) (self : ∀ x, ok x → (x == x) = true)
    (abs : ∀ x, ok x → ok (MathFunctions.abs x) ∧ obs (MathFunctions.abs x) = absObs x)
    (max : ∀ a b, ok a → ok b → ok (Max.max a b) ∧ obs (Max.max a b) = Max.max (obs a) (obs b))
    (entries : ∀ coordinate, ok (input coordinate)) :
    obs (Tensor.maxAbs input) =
      input.foldl (fun (largest : β) value => Max.max largest (absObs value)) (obs 0) := by
  have related := Tensor.foldl_rel input input
    (fun largest value : α =>
      if !(largest == largest) then largest
      else if !(value == value) then value
      else Max.max largest (MathFunctions.abs value))
    (fun (largest : β) value => Max.max largest (absObs value))
    (fun (largest : α) (reference : β) => ok largest ∧ obs largest = reference)
    0 (obs 0) ⟨zero, rfl⟩ (by
      intro coordinate largest reference ⟨largestOk, observed⟩
      simp only [self _ largestOk, self _ (entries coordinate), Bool.not_true,
        Bool.false_eq_true, reduceIte]
      obtain ⟨absoluteOk, observedAbsolute⟩ := abs _ (entries coordinate)
      obtain ⟨largerOk, observedLarger⟩ := max _ _ largestOk absoluteOk
      exact ⟨largerOk, observedLarger.trans (by rw [observed, observedAbsolute])⟩)
  simpa only [Tensor.maxAbs] using related.2

section Configured

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- On finite configured values, in a format with signed zeros, `Tensor.maxAbs` is exact: its real
value is the left fold of `max` over the absolute real values of the entries, from `0`. -/
theorem Roundoff.toReal_maxAbs [Storage Value] {shape : Shape} (input : Tensor Value shape)
    (signedZero : format.supportsSignedZero = true)
    (finite : ∀ coordinate, ExecFloat.Binary.isFinite (input coordinate) = true) :
    ExecFloat.Binary.toReal (Tensor.maxAbs input) =
      input.foldl (fun (largest : ℝ) value => max largest |ExecFloat.Binary.toReal value|) 0 := by
  rw [Roundoff.obs_maxAbs ExecFloat.Binary.toReal (|ExecFloat.Binary.toReal ·|)
    (ExecFloat.Binary.isFinite · = true) input ExecFloat.Binary.isFinite_zero
    (fun _ finite => (ExecFloat.Binary.beq_eq_decide_toReal_eq finite finite).trans
      (decide_eq_true rfl))
    (fun value finite => ⟨by exact ExecFloat.Binary.isFinite_abs finite, by
      change Model.toReal (ExecFloat.Binary.toModel (ExecFloat.Binary.abs value)) =
        |Model.toReal (ExecFloat.Binary.toModel value)|
      rw [ExecFloat.Binary.toModel_abs]
      exact Model.toReal_abs_of_isFinite _ signedZero finite⟩)
    (fun a b finiteA finiteB => ⟨by
      change Model.isFinite (ExecFloat.Binary.toModel (max a b)) = true
      rw [ExecFloat.Binary.toModel_max]
      exact Model.isFinite_maximum _ _ finiteA finiteB, by
      change Model.toReal (ExecFloat.Binary.toModel (max a b)) =
        max (Model.toReal (ExecFloat.Binary.toModel a))
          (Model.toReal (ExecFloat.Binary.toModel b))
      rw [ExecFloat.Binary.toModel_max]
      exact Model.toReal_maximum_eq_max_of_isFinite _ _ finiteA finiteB⟩) finite,
    ExecFloat.Binary.toReal_zero]

/-- The entry a vector of finite configured values holds at its `argmax` has the largest real
value. -/
theorem Roundoff.toReal_le_argmax [Storage Value] {n : Nat} (input : Tensor Value [n]) (h : 0 < n)
    (finite : ∀ index, ExecFloat.Binary.isFinite (input.getScalar index) = true) (index : Fin n) :
    ExecFloat.Binary.toReal (input.getScalar index) ≤
      ExecFloat.Binary.toReal
        (input.getScalar (Tensor.argmax input ⟨0, Nat.one_pos⟩ false h).item) := by
  refine Tensor.le_getScalar_argmax input h ExecFloat.Binary.toReal
    (fun j => (ExecFloat.Binary.beq_eq_decide_toReal_eq (finite j) (finite j)).trans
      (decide_eq_true rfl)) (fun i j => ?_) index
  exact ExecFloat.Binary.lt_iff_compare_eq_lt.trans
    (Model.compare_eq_some_lt_iff_toReal_lt_of_isFinite _ _ (finite j) (finite i))

/-- At a vector of finite configured values, the entry at `Softmax.pivot` has the largest real
value. Log-softmax and `logsumexp` shift by this entry, so every shifted value is nonpositive. -/
theorem Roundoff.toReal_le_pivot [Storage Value] {n : Nat} (input : Tensor Value [n]) (h : 0 < n)
    (finite : ∀ index, ExecFloat.Binary.isFinite (input.getScalar index) = true) (index : Fin n) :
    ExecFloat.Binary.toReal (input.getScalar index) ≤
      ExecFloat.Binary.toReal (input.getScalar (Softmax.pivot input h)) := by
  rw [Softmax.pivot_eq_argmax input h fun j =>
    (ExecFloat.Binary.beq_eq_decide_toReal_eq (finite j) (finite j)).trans (decide_eq_true rfl)]
  exact toReal_le_argmax input h finite index

end Configured

/-- For input and accumulator formats that may differ, the model value of a tensor fold is the fold
of the model values with the step conjugated by the codecs. -/
theorem Roundoff.toModel_foldl {inputFormat stateFormat : FloatFormat}
    {inputPlan : Configured.StoragePlan inputFormat}
    {statePlan : Configured.StoragePlan stateFormat} {inputCode stateCode : Type}
    [ExecFloat.ModelCodec inputPlan (Model inputFormat) inputCode]
    [ExecFloat.ModelCodec statePlan (Model stateFormat) stateCode]
    [Storage (ExecFloat (Configured.Family inputFormat inputCode inputPlan))]
    [Storage (Model inputFormat)]
    {shape : Shape}
    (input : Tensor (ExecFloat (Configured.Family inputFormat inputCode inputPlan)) shape)
    (step : ExecFloat (Configured.Family stateFormat stateCode statePlan) →
      ExecFloat (Configured.Family inputFormat inputCode inputPlan) →
      ExecFloat (Configured.Family stateFormat stateCode statePlan))
    (initial : ExecFloat (Configured.Family stateFormat stateCode statePlan)) :
    ExecFloat.Binary.toModel (Tensor.foldl step initial input) =
      Tensor.foldl
        (fun state value => ExecFloat.Binary.toModel
          (step (ExecFloat.Binary.ofModel state) (ExecFloat.Binary.ofModel value)))
        (ExecFloat.Binary.toModel initial)
        (Tensor.map ExecFloat.Binary.toModel input) := by
  apply Tensor.map_foldl
  intro accumulator value
  simp only [ExecFloat.Binary.ofModel_toModel]

/-- An entry of a tensor computed from an outer extent `k` is the entry of the same computation
at an equal extent `j`, at the coordinate with its outer index cast. -/
theorem Tensor.get_eq_of_length_eq {α : Type} [Storage α] {k j : Nat} {inner : Shape}
    (program : (j : Nat) → k = j → Tensor α (.dim j inner)) (h : k = j)
    (c : Shape.Coord (.dim k inner)) :
    program k rfl c = program j h (Fin.cast h c.1, c.2) := by
  cases h
  rfl

/-- A tensor computed from a length `k` is the same computation at an equal length `j`, cast back
along its shape. -/
theorem Tensor.eq_castShape_of_length_eq {α : Type} [Storage α] {k j : Nat} (shape : Nat → Shape)
    (program : (j : Nat) → k = j → Tensor α (shape j)) (h : k = j) :
    program k rfl = Tensor.castShape (program j h) (congrArg shape h).symm := by
  cases h
  rfl

end TorchLean

public meta section

namespace TorchLean.Roundoff

open Lean Meta Qq
open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats.Formats.BinaryInterchange.Roundoff (Extension importedSource)
open Tensor (foldl_coordinates_add_pos foldl_fst)

-- TorchLean's tensor reads, coefficient decoding and tensor observations.
attribute [roundoff_rule]
  configured_decode
  Numeric.CoefficientTree.primal_add
  Numeric.CoefficientTree.primal_sub
  Numeric.CoefficientTree.primal_mul
  Numeric.CoefficientTree.primal_div
  Numeric.CoefficientTree.primal_map
  Tensor.eq_mp_apply
  SomeTensor.cast_apply
  Tensor.matmulCommonBatch_apply
  Tensor.matmul_apply
  Tensor.contract_apply
  Tensor.contract_eq_contractFast
  Tensor.permute_eq_permuteFast
  Tensor.cat_apply
  Tensor.reduceOuterAxis_apply
  Tensor.broadcastBackward_self
  Tensor.reduceAxisWith_apply
  Tensor.ofFun_broadcast_eraseIdx
  Shape.swapAdjacentAtDepth_append_rank
  toReal_maxAbs
  enclosedSlope_get_error

-- Casts into the format, divisions by a count, `argmax` and pivot reads, mean denominators and
-- the default safeguard. Rules of one conclusion are tried in this order: the finiteness of a
-- quotient by a count from the operand's enclosure before the operand alone, and its rounding
-- exact at the count one, then at a positive count, then under `u * |n| < |n|`.
attribute [roundoff_rule]
  natCast_rounding isFinite_natCast_of_le toReal_le_argmax toReal_le_pivot
      cast_axisMeanDenominator_pos
  isFinite_defaultEpsilon isFinite_divNat_of_mixedError isFinite_divNat abs_toReal_divNat_sub_le
  divNat_one_rounding divNat_axisMeanDenominator_rounding divNat_rounding
  isFinite_divNat_and_rounding cast_ite_eq_zero_one_pos cast_meanDenominator_pos cast_axisSize_pos

/-- A proof that `length` is positive: from the outer component of `coordinate` when it lies in
`Fin length`, or from a coordinate in `Fin length`, a hypothesis `0 < length` or a hypothesis
`length ≠ 0` in context. -/
private def positiveLength? (length coordinate : Expr) : MetaM (Option Expr) := do
  let same (other : Expr) : MetaM Bool := withNewMCtxDepth <| withReducible <| isDefEq other length
  -- Test the head before `appArg!`: the coordinate type of a rank-zero tensor is not an
  -- application.
  let isFin (type : Expr) : MetaM Bool := do
    let type ← whnfR type
    unless type.isAppOfArity ``Fin 1 do return false
    same type.appArg!
  let type ← whnfR (← inferType coordinate)
  if type.isAppOfArity ``Prod 2 then
    if ← isFin type.appFn!.appArg! then
      let outer ← mkAppOptM ``Prod.fst #[type.getArg! 0, type.getArg! 1, coordinate]
      return some (← mkAppM ``Fin.pos #[outer])
  for declaration in ← getLCtx do
    if declaration.isImplementationDetail then continue
    let type ← instantiateMVars declaration.type
    if ← isFin type then return some (← mkAppM ``Fin.pos #[declaration.toExpr])
    if type.isAppOfArity ``LT.lt 4 && (type.getArg! 2).nat? == some 0 then
      if ← same (type.getArg! 3) then return some declaration.toExpr
    if type.isAppOfArity ``Ne 3 && (type.getArg! 2).nat? == some 0 then
      if ← same (type.getArg! 1) then
        return some (← mkAppM ``Nat.pos_of_ne_zero #[declaration.toExpr])
  return none

/-- `head` applied to `arguments`, as a function of a length `j` and a proof `length = j`. At each
of `positions`, a tensor whose type mentions `length` is cast to the shape at `j`, and an argument
whose type does not mention it gets `j` in place of `length`. There is none when an argument
elsewhere mentions `length`, when the result does not depend on `j` (as for a variable or a
projection whose type alone carries `length`), when an argument at `positions` whose type mentions
`length` is not a tensor, or when the result does not typecheck. -/
private def lengthProgram? (head : Expr) (arguments : Array Expr) (positions : Array Nat)
    (length : Expr) : MetaM (Option Expr) := do
  let independent ← arguments.zipIdx.allM fun (argument, index) => do
    return positions.contains index || !(← kabstract argument length).hasLooseBVars
  unless independent do return none
  withLocalDeclD `j (mkConst ``Nat) fun j => do
    withLocalDeclD `h (← mkEq length j) fun h => do
      let mut generalized := arguments
      for position in positions do
        let argument := arguments[position]!
        let type ← inferType argument
        unless (← kabstract type length).hasLooseBVars do
          generalized := generalized.set! position ((← kabstract argument length).instantiate1 j)
          continue
        let tensorType ← whnfR type
        unless tensorType.isAppOfArity ``Tensor 3 do return none
        let source := tensorType.getArg! 1
        let family := Lean.mkLambda `j .default (mkConst ``Nat) (← kabstract source length)
        let target := family.beta #[j]
        let shapeEquality ← mkExpectedTypeHint (← mkCongrArg family h) (← mkEq source target)
        generalized := generalized.set! position (← mkAppOptM ``Tensor.castShape
          #[tensorType.getArg! 0, tensorType.getArg! 2, source, target, argument,
            shapeEquality])
      let body := mkAppN head generalized
      unless body.containsFVar j.fvarId! do return none
      try check body catch error =>
        if error.isInterrupt || error.isRuntime then throw error
        return none
      return some (← mkLambdaFVars #[j, h] body)

/-- Rewrite a tensor producer whose pattern match is stuck on a length `k` (a discriminant, or the
outer extent of a discriminant shape) at `k - 1 + 1`, where the match reduces. Either the read
coordinate `coordinate` or a hypothesis shows `0 < k` (`positiveLength?`). The discriminant
tensors are cast to the extent `k - 1 + 1`, and the result is cast back to its original shape. -/
private def splitLength? (tensor coordinate : Expr) : MetaM (Option (Expr × Expr)) := withDefault do
  let tensor ← instantiateMVars tensor
  if tensor.hasExprMVar then return none
  let some name := tensor.getAppFn.constName? | return none
  let some info ← getMatcherInfo? name | return none
  let arguments := tensor.getAppArgs
  unless arguments.size == info.arity do return none
  let resultType ← whnfR (← inferType tensor)
  unless resultType.isAppOfArity ``Tensor 3 do return none
  unless (← reduceMatcher? tensor) matches .stuck _ do return none
  let positions := (Array.range info.numDiscrs).map (info.getFirstDiscrPos + ·)
  let mut lengths := #[]
  for position in positions do
    let discriminant := arguments[position]!
    let type ← whnfR (← inferType discriminant)
    if type.isConstOf ``Nat then lengths := lengths.push discriminant
    else if type.isAppOfArity ``List 1 then
      let shape ← whnfR discriminant
      if shape.isAppOfArity ``List.cons 3 then lengths := lengths.push (shape.getArg! 1)
  for length in lengths do
    if length.nat?.isSome then continue
    let some positive ← positiveLength? length coordinate | continue
    -- Only the discriminants may mention the length.
    let some program ← lengthProgram? tensor.getAppFn arguments positions length | continue
    unless ← isDefEq (program.beta #[length, ← mkEqRefl length]) tensor do continue
    let successor ← mkAppM ``HAdd.hAdd #[← mkAppM ``HSub.hSub #[length, mkNatLit 1], mkNatLit 1]
    let equality ← mkEqSymm (← mkAppM ``Nat.sub_one_add_one_eq_of_pos #[positive])
    let split := program.beta #[successor, equality]
    unless (← reduceMatcher? split) matches .reduced _ do continue
    let shape := resultType.getArg! 1
    let family := Lean.mkLambda `j .default (mkConst ``Nat) (← kabstract shape length)
    let splitShape := family.beta #[successor]
    let back ← mkExpectedTypeHint (← mkEqSymm (← mkCongrArg family equality))
      (← mkEq splitShape shape)
    let result ← mkAppOptM ``Tensor.castShape
      #[resultType.getArg! 0, resultType.getArg! 2, splitShape, shape, split, back]
    let proof ← mkAppOptM ``Tensor.eq_castShape_of_length_eq #[resultType.getArg! 0,
      resultType.getArg! 2, length, successor, family, program, equality]
    return some (result, ← mkExpectedTypeHint proof (← mkEq tensor result))
  return none

/-- Restate a read `observe (t c)` of a tensor whose outer extent `k` is neither a numeral nor a
successor at `k - 1 + 1`, where the outer index of `c` or a hypothesis shows `0 < k`
(`positiveLength?`). The producer of `t` is computed at that extent from its inputs cast to it
(`get_eq_of_length_eq`), so that rules stated at a successor length, such as vector theorems,
apply. With `imports`, so is a read imported into another carrier first, as in
`observe (ofFloat32 (t c))` (`importedSource`), when the producer of `t` does not unfold, so that a
producer that unfolds is still analyzed as it was. Returns the restated read, the observation it
applies and a proof that the original read equals the restated one. -/
def splitRead? (imports : Bool) (actual : Expr) :
    MetaM (Option (Expr × Expr × Expr)) := withDefault do
  let some value := actual.getAppArgs.back? | return none
  let observe ← withLocalDeclD `value (← inferType value) fun value =>
    mkLambdaFVars #[value] (mkAppN actual.getAppFn (actual.getAppArgs.pop.push value))
  let (observe, source) ← importedSource observe value
  unless source.isAppOfArity ``Tensor.get 5 do return none
  if (← instantiateMVars source).hasExprMVar then return none
  let arguments := source.getAppArgs
  let (tensor, coordinate) := (arguments[3]!, arguments[4]!)
  if source != value then
    unless imports do return none
    if (← unfoldDefinition? tensor).isSome then return none
  let shape ← whnfR arguments[2]!
  unless shape.isAppOfArity ``List.cons 3 do return none
  let (length, inner) := (shape.getArg! 1, shape.getArg! 2)
  if length.nat?.isSome || length.isAppOfArity ``Nat.succ 1 ||
      (length.isAppOfArity ``HAdd.hAdd 6 && (length.getArg! 5).nat? == some 1) then
    return none
  if (← kabstract inner length).hasLooseBVars then return none
  let some positive ← positiveLength? length coordinate | return none
  let some program ← lengthProgram? tensor.getAppFn tensor.getAppArgs
      (Array.range tensor.getAppNumArgs) length | return none
  unless ← isDefEq (program.beta #[length, ← mkEqRefl length]) tensor do return none
  let successor ← mkAppM ``HAdd.hAdd #[← mkAppM ``HSub.hSub #[length, mkNatLit 1], mkNatLit 1]
  let equality ← mkEqSymm (← mkAppM ``Nat.sub_one_add_one_eq_of_pos #[positive])
  let (outer, rest) ← if coordinate.isAppOfArity ``Prod.mk 4 then
      pure (coordinate.getArg! 2, coordinate.getArg! 3)
    else pure (← mkAppM ``Prod.fst #[coordinate], ← mkAppM ``Prod.snd #[coordinate])
  let read ← mkAppOptM ``Tensor.get #[arguments[0]!, arguments[1]!,
    ← mkAppM ``List.cons #[successor, inner], program.beta #[successor, equality],
    ← mkAppM ``Prod.mk #[← mkAppM ``Fin.cast #[equality, outer], rest]]
  let proof ← mkAppOptM ``Tensor.get_eq_of_length_eq
    #[arguments[0]!, arguments[1]!, length, successor, inner, program, equality, coordinate]
  let proof ← mkExpectedTypeHint proof (← mkEq source read)
  return some ((mkApp observe read).headBeta, observe, proof)

/-- The number of axes `shape` lists and whether the list ends there. A shape that does not end
is symbolic, such as a shape variable or a shape computed from one. -/
private partial def shapeSkeleton (shape : Expr) : MetaM (Nat × Bool) := do
  let shape ← whnf shape
  if shape.isAppOfArity ``List.cons 3 then
    let (axes, literal) ← shapeSkeleton shape.appArg!
    return (axes + 1, literal)
  return (0, shape.isAppOfArity ``List.nil 1)

/-- The skeleton of the shape of the tensor `value` (`shapeSkeleton`). -/
private def tensorSkeleton (value : Expr) : MetaM (Option (Nat × Bool)) := do
  let type ← whnfR (← inferType value)
  unless type.isAppOfArity ``Tensor 3 do return none
  shapeSkeleton (type.getArg! 1)

/-- Whether the tensor `value` or a tensor argument of its producer has a shape that is not
literal (`tensorSkeleton`). -/
private def hasSymbolicShape (value : Expr) : MetaM Bool :=
  (value.getAppArgs.push value).anyM fun term => do return (← tensorSkeleton term).any (!·.2)

/-- Read a tensor whose pattern match is stuck on a positive length at the successor length,
through `splitLength?`. -/
private def observeLength : Simp.Simproc := fun expression => do
  unless expression.isAppOfArity ``Tensor.get 5 do return .continue
  let arguments := expression.getAppArgs
  let some (tensor, equality) ← splitLength? arguments[3]! arguments[4]! | return .continue
  let observe ← withLocalDeclD `tensor (← inferType arguments[3]!) fun tensor =>
    mkLambdaFVars #[tensor] (mkAppN expression.getAppFn (arguments.set! 3 tensor))
  let read := mkAppN expression.getAppFn (arguments.set! 3 tensor)
  return .visit { expr := read, proof? := some (← mkCongrArg observe equality) }

/-- The numeral a closed count computes to, such as the number of slices of a concrete shape. A
count with free variables is not reduced: the slice count of a vector of any length has its own
rule (`divNat_axisMeanDenominator_rounding`), and reducing a count of variables could unfold the
definitions they appear in without end. -/
private def countNumeral? (count : Expr) : MetaM (Option Nat) := do
  if count.hasFVar || count.hasMVar then return none
  let value ← withDefault (whnf count)
  return value.rawNatLit? <|> value.nat?

/-- Read a division by a count that computes to a numeral at that numeral, where the exact rules
apply, as the analysis reads a cast count. -/
private def reduceDivNatCount : Simp.DSimproc := fun expression => do
  unless expression.isAppOfArity ``Algebraic.divNat 4 do return .continue
  let count := expression.appArg!
  if count.nat?.isSome || count.rawNatLit?.isSome then return .continue
  let some numeral ← countNumeral? count | return .continue
  return .done (mkApp expression.appFn! (mkNatLit numeral))

/-- The number of arguments of an IEEE extremum of `Context`, or `none` for another constant. -/
private def extremumArity? (name : Name) : Option Nat :=
  if name == ``Context.maximum || name == ``Context.minimum || name == ``Context.fmax ||
      name == ``Context.fmin then some 4
  else if name == ``Context.clamp then some 5
  else none

/-- Whether `operand` is the numeral zero. -/
private def isZeroNumeral (operand : Expr) : Bool :=
  let operand := operand.consumeMData
  (operand.isAppOfArity ``OfNat.ofNat 3 && operand.appFn!.appArg!.rawNatLit? == some 0) ||
    operand.isAppOfArity ``Zero.zero 2

/-- Whether `operand` is exact data: a variable, a numeral or its negation, an entry of a variable,
or a selection among exact data, such as an IEEE extremum of exact data or its cases. -/
private partial def isExactOperand (operand : Expr) : Bool :=
  let operand := operand.consumeMData
  if operand.isFVar || operand.isAppOfArity ``OfNat.ofNat 3 ||
      operand.isAppOfArity ``Zero.zero 2 || operand.isAppOfArity ``One.one 2 then true
  else if operand.isAppOfArity ``Neg.neg 3 || operand.isAppOfArity ``Algebraic.quietNaN 3 ||
      operand.isAppOfArity ``Algebraic.extremaTie 5 then isExactOperand operand.appArg!
  else if operand.isAppOfArity ``Tensor.get 5 then
    operand.appFn!.appArg!.consumeMData.isFVar
  else if operand.isAppOfArity ``ite 5 then
    isExactOperand operand.appFn!.appArg! && isExactOperand operand.appArg!
  else if operand.isAppOfArity ``dite 5 then
    let branch := fun | .lam _ _ body _ => isExactOperand body | _ => false
    branch operand.appFn!.appArg! && branch operand.appArg!
  else match operand.getAppFn.constName? >>= extremumArity? with
    | some arity => operand.getAppNumArgs == arity &&
        (operand.getAppArgs.extract 2 arity).all isExactOperand
    | none => false

/-- Read an IEEE extremum of exact data outside a loop step through its definition, so that the
analysis reads its cases exactly. An extremum of computed values keeps the finite-operand rules
(`toReal_maximum`), and so do a fold step, whose operands are bound in the simplified term or are
the accumulator of the loop step under analysis, and a maximum against zero. -/
private def unfoldExtremum : Simp.DSimproc := fun expression => do
  let some name := expression.getAppFn.constName? | return .continue
  let some arity := extremumArity? name | return .continue
  unless expression.getAppNumArgs == arity do return .continue
  let operands := expression.getAppArgs.extract 2 arity
  if name == ``Context.maximum && isZeroNumeral operands[1]! then return .continue
  unless operands.all isExactOperand do return .continue
  let initial := (← Simp.getContext).lctxInitIndices
  let context ← getLCtx
  let inLoop := operands.any fun operand => (operand.find? fun child => child.isFVar &&
    (context.find? child.fvarId!).any fun declaration =>
      initial ≤ declaration.index || declaration.userName == `accumulator).isSome
  if inLoop then return .continue
  let some unfolded ← delta? expression | return .continue
  return .visit unfolded

/-- Whether every extent of `shape` is a numeral, as in `[2, 3]`. -/
private partial def numeralShape (shape : Expr) : MetaM Bool := do
  let shape ← whnf shape
  unless shape.isAppOfArity ``List.cons 3 do return shape.isAppOfArity ``List.nil 1
  let extent ← instantiateMVars shape.appFn!.appArg!
  unless extent.nat?.isSome || extent.rawNatLit?.isSome do return false
  numeralShape shape.appArg!

/-- Whether `shape` is a literal list whose extents after the first are numerals, as in `[n, 2, 3]`,
so that its flat index mentions no symbolic extent. -/
private def numeralStrides (shape : Expr) : MetaM Bool := do
  let shape ← whnf shape
  unless shape.isAppOfArity ``List.cons 3 do return shape.isAppOfArity ``List.nil 1
  numeralShape shape.appArg!

/-- Compute the flat index of a coordinate of a literal shape whose extents after the first are
numerals, axis by axis through `linearizeFast`, in the normal forms that unfold `linearizeFast`. At
any other shape the index stays `linearize`, the form its laws state. -/
private def linearizeLiteral : Simp.Simproc := fun expression => do
  unless expression.isAppOfArity ``Shape.Coord.linearize 2 do
    return .continue
  let fast := ``Shape.Coord.linearizeFast
  unless (← Simp.getContext).isDeclToUnfold fast do return .continue
  let shape := expression.appFn!.appArg!
  unless (← numeralStrides shape) do return .continue
  let law := mkConst ``Shape.Coord.linearize_eq_linearizeFast
  let equality ← mkCongrFun (← mkCongrFun law shape) expression.appArg!
  return .visit { expr := mkAppN (mkConst fast) expression.getAppArgs, proof? := some equality }

/-- The shape cast `value` with its equality restated at the cast's own shapes, where the proof
states its source at another spelling that only unfolding shows equal: `BatchNorm.runningBackward`
casts from `s.reduce axes false` along an equality from `s.eraseAxes axes`. A cast whose equality
states only its target otherwise is kept: the laws of the cast of a reduction state the target as
`s.eraseIdx axis`, and `Linear.batchBackwardBias` casts `[n, m].reduce [0] false` to `[m]` along
`Shape.reduce_singleton`, which a sum law reads as the fold over the `n` rows. -/
private def restatedCast? (value : Expr) : MetaM (Option Expr) := do
  unless value.isAppOfArity ``Tensor.castShape 6 do return none
  let arguments := value.getAppArgs
  let proof := arguments[5]!
  let some (_, source, _) := (← whnfR (← inferType proof)).eq? | return none
  if ← withNewMCtxDepth (withReducibleAndInstances (isDefEq source arguments[2]!)) then
    return none
  let stated ← mkEq arguments[2]! arguments[3]!
  return some (mkAppN value.getAppFn (arguments.set! 5 (← mkExpectedTypeHint proof stated)))

/-- Restate the equalities of the shape casts among the arguments of an expression at the casts'
own shapes (`restatedCast?`), so that the cast laws, such as `Tensor.castShape_apply`, which `simp`
matches up to instances, apply. It runs once the arguments are simplified, where it meets a cast
that unfolding a program exposes, before the reads of the expression are tried again: a sum law
whose axes do not match fails quickly against a restated cast, and only by unfolding the reduction
against the other. -/
private def restateCasts : Simp.DSimproc := fun expression => do
  unless expression.isApp do return .continue
  let arguments := expression.getAppArgs
  let mut changed := false
  let mut restated := arguments
  for h : index in [:arguments.size] do
    if let some cast ← restatedCast? arguments[index] then
      restated := restated.set! index cast
      changed := true
  return if changed then .visit (mkAppN expression.getAppFn restated) else .continue

/-- TorchLean's tensors: their reads, folds, coordinate and fold laws, the successor-length reads of
shape-recursive producers, the cases of the extrema of exact data, and the correctly rounded
functions of the scalars it selects. -/
def tensors : Extension where
  containers := #[``Tensor]
  -- The tensor structure with its buffer reads, instances, reindexing, fiber and pointwise
  -- definitions, and the public operations from `full` on, are never unfolded. The
  -- definitions after `cast` are in modules that import this one.
  storage := #[``Tensor.mk, ``Tensor.buffer, ``Tensor.rec, ``Tensor.casesOn, ``Tensor.recOn,
    ``Tensor.noConfusion, ``Tensor.noConfusionType, ``Tensor.ctorIdx, ``Tensor.concatAxis,
    ``Tensor.coordinates, ``Tensor.dotProduct, ``Tensor.format, ``Tensor.fullFast,
    ``Tensor.get, ``Tensor.getFlat, ``Tensor.getFlatUSize, ``Tensor.instAdd,
    ``Tensor.instAddCommGroup, ``Tensor.instAddCommMonoid, ``Tensor.instCoeFunForallCoord,
    ``Tensor.instDecidableEq, ``Tensor.instHAddOfPointwiseAdd, ``Tensor.instHDivOfPointwiseDiv,
    ``Tensor.instHMulOfPointwiseMul, ``Tensor.instHSubOfPointwiseSub, ``Tensor.instModule,
    ``Tensor.instNeg, ``Tensor.instPointwiseFloat, ``Tensor.instPointwiseFloatUInt8,
    ``Tensor.instPointwiseOfElementPromotionOfScalar, ``Tensor.instPointwiseUInt8Float,
    ``Tensor.instRepr, ``Tensor.instReprForall, ``Tensor.instSMul, ``Tensor.instSub,
    ``Tensor.instToStringOfRepr, ``Tensor.instZero, ``Tensor.mapFast, ``Tensor.ofArray,
    ``Tensor.ofCoordFn, ``Tensor.ofFlatFn, ``Tensor.ofFlatNativeFn, ``Tensor.ofList, ``Tensor.pull,
    ``Tensor.pullFlat, ``Tensor.reindex, ``Tensor.reshape, ``Tensor.setFlat, ``Tensor.sliceBuffer,
    ``Tensor.splitAxis, ``Tensor.stackLeadingFast, ``Tensor.stackList, ``Tensor.toArray,
    ``Tensor.unstackFast, ``Tensor.zipWith3Fast, ``Tensor.zipWithFast, ``Tensor.full, ``Tensor.map,
    ``Tensor.zipWith, ``Tensor.zipWith3, ``Tensor.stackLeading, ``Tensor.unstack, ``Tensor.set,
    ``Tensor.modify, ``Tensor.foldl, ``Tensor.cast, `TorchLean.Tensor.Fiber,
    `TorchLean.Tensor.matrixEquiv, `TorchLean.Tensor.Mean.backward,
    `TorchLean.Tensor.Product.backward, `TorchLean.Tensor.Product.differential,
    `TorchLean.Tensor.pullCLM, `TorchLean.Tensor.push, `TorchLean.Tensor.reduceFibers,
    `TorchLean.Tensor.reduceFibersNonempty, `TorchLean.Tensor.sumFibers,
    `TorchLean.Tensor.Tie.backward, `TorchLean.Tensor.Tie.differential,
    `TorchLean.Tensor.Tie.weight]
  reads := #[
    { head := ``Tensor.get, arity := 5,
      types := #[``Tensor], trusts := #[``Storage],
      observers := #[``Storage.toArray],
      laws := #[``Storage.toArray_injective, ``Storage.toArray_size,
        ``Storage.get_eq_toArray_getElem, ``Storage.uget_eq_toArray_uget,
        ``Storage.toArray_emptyWithCapacity, ``Storage.toArray_push,
        ``Storage.copyAt_eq_push_uget, ``Storage.toArray_appendSlice,
        ``Storage.toArray_foldl, ``Storage.toArray_ofArray,
        ``Storage.gather_eq_finFoldl, ``Storage.toArray_transpose2D],
      selection := some ``Tensor.get_eq_toArray_getElem },
    { head := ``Tensor.getScalar, arity := 5, canonical := false,
      types := #[``Tensor],
      selection := some ``Tensor.getScalar_eq_apply }]
  observations := #[``Tensor.get2, ``Tensor.getScalar, ``Tensor.item,
    ``Tensor.zipWith, ``Tensor.get,
    ``Tensor.getFlat, ``Shape.Coord.linearize]
  surfaces := #[``Tensor.getScalar, ``Tensor.get2, ``Tensor.item]
  loops := #[{
    fold := ``Tensor.foldl, arity := 7, element := 0, state := 1, step := 4,
    initial := 5, input := 6, foldStep := ``List.foldStep, allSteps := ``AllSteps,
    allStepsOfMap := ``AllSteps.of_map, allStepsOfForall := ``AllSteps.of_forall,
    foldError := ``foldError, foldErrorIdentity := ``foldError_identity,
    errorBound := ``fold_error, mixedFoldStep := ``List.mixedFoldStep,
    foldRelative := ``foldRelative, foldAbsolute := ``foldAbsolute,
    mixedBound := ``fold_mixedError,
    induction := ``Tensor.foldl_induction,
    coordinates := some (``Tensor.coordinates,
      ``Tensor.foldl_eq_coordinates),
    single := some ``fold_eq_of_single, positiveSum := some ``foldl_coordinates_add_pos,
    projection := some ``foldl_fst }]
  loopHeads := #[``Tensor.dot]
  -- `Tensor.sum` and a sum over every axis are the flat fold of the input, and a sum over one
  -- axis, read without that axis at plain coordinate pairs over the outer axis, is the flat fold
  -- of the vector along it. The rule `reduce_sum_apply` reads the other entries of a sum, and an
  -- entry of `cumsum` is the flat fold of its prefix.
  sums := #[
    { head := ``Tensor.sum, laws := #[(``Tensor.sum_eq_foldl, false)] },
    { head := ``Tensor.reduce, entries := true,
      laws := #[(``Tensor.castShape_reduce_sum_zero_apply, false),
        (``Tensor.reduce_sum_finRange_apply, false),
        (``Tensor.castShape_reduce_sum_singleton_mk_apply, false),
        (``Tensor.castShape_reduce_sum_singleton_apply_of_lt, false),
        (``Tensor.castShape_reduce_sum_singleton_apply, false)] },
    { head := ``Tensor.cumsum, entries := true,
      laws := #[(``Tensor.cumsum_apply, false)] }]
  coordinateUnfold := #[``Tensor.scale,
    ``Tensor.square, ``Tensor.neg,
    ``Tensor.exp, ``Tensor.log, ``Tensor.item,
    ``Tensor.ofFn, ``Tensor.coordinates,
    ``Shape.Coord.linearizeFast,
    ``Shape.Coord.hornerIndex,
    -- A transposed operand has the type of its computed output shape, and reducing that shape
    -- keeps the matching of a rule whose operand has literal extents within the matcher's budget.
    ``Shape.swapAdjacentAtDepth]
  readRewrites := #[``Tensor.get2_eq_apply,
    ``Tensor.getScalar_eq_apply, ``Tensor.get_ofCoordFn,
    ``Tensor.full_apply, ``Tensor.map_apply,
    ``Tensor.zipWith_apply, ``Tensor.pull_apply,
    ``Tensor.stackLeading_apply, ``Tensor.unstack_apply]
  -- Tensor `+`, `-`, `*` and `/` on one element type are read through their `zipWith`.
  coordinateRewrites := #[``Tensor.add_def, ``Tensor.sub_def,
    ``Tensor.mul_def, ``Tensor.div_def, ``Tensor.scalar_apply,
    ``Tensor.getFlat_eq_get, ``Tensor.get_ofFlatFn,
    ``Tensor.broadcastSource_self,
    ``Tensor.reshape_apply,
    ``Tensor.reduceOuterAxis_vector,
    ``Tensor.reduceAxisWith_dim_zero,
    ``Tensor.reduceAxisWith_dim_succ,
    -- Converse slice laws keep checked backward slices at the level of their scalar reads.
    `TorchLean.Tensor.sliceBackward_apply_sliceAxisSource,
    `TorchLean.Tensor.sliceBackward_apply_eq_zero]
  foldUnfold := #[``Tensor.dot,
    ``Tensor.ofFn, ``Tensor.scale,
    ``Tensor.square, ``Tensor.neg,
    ``Tensor.exp, ``Tensor.log,
    ``Tensor.pull]
  -- A loop over `Fin n` is the fold over the coordinates of a vector.
  foldRewrites := #[(``Tensor.add_def, false), (``Tensor.sub_def, false),
    (``Tensor.mul_def, false), (``Tensor.div_def, false),
    (``Tensor.ofCoordFn_eq_map_coordinates, false),
    (``Tensor.zipWith_eq_map_coordinates, false),
    (``Tensor.foldl_map, false), (``AllSteps.map, false),
    (``foldError_map, false), (``Fin.foldl_eq_foldl_finRange, true),
    (``Tensor.fin_foldl_eq_coordinates, false)]
  -- A shape cast of a nonempty shape is read one axis at a time, before the registered general cast
  -- read, so that facts stated at coordinate pairs apply to the cast tensor. A sum over one axis
  -- cast to the shape without it is first written as the sums along that axis, so that the cast
  -- read cannot separate it from its law where the shapes are literal, at plain coordinate pairs
  -- over the outer axis. Ahead of the general contraction, gather and permutation reads, the
  -- matrix products are read as their loops over the shared axis, an index selection at its
  -- selected index and an adjacent swap at the coordinate with the two indices exchanged. A
  -- two-block `cat` is read as its two branches, and a `cat` of more blocks as its first block and
  -- the `cat` of the others (of one block as that block). `maximum` and `minimum` are read as their
  -- `zipWith`, and a policy argument of an elementwise operator as the branch it selects.
  programRewrites := #[(``Tensor.maximum_def, eval_prio high),
    (``Tensor.minimum_def, eval_prio high),
    (``Tensor.sqrt_unclamped, eval_prio high),
    (``Tensor.sqrt_clampNegative, eval_prio high),
    (``Tensor.clamp_propagate, eval_prio high),
    (``Tensor.clamp_interior, eval_prio high),
    (``Tensor.clampDerivative_interior, eval_prio high),
    (``Tensor.clampDerivative_closed, eval_prio high),
    (``Tensor.clampBelowDerivative_interior, eval_prio high),
    (``Tensor.clampBelowDerivative_closed, eval_prio high),
    (``Tensor.clampAboveDerivative_interior, eval_prio high),
    (``Tensor.clampAboveDerivative_closed, eval_prio high),
    (``Tensor.broadcast_self, eval_prio default),
    (``Tensor.castShape_self, eval_prio default),
    (``Tensor.castShape_stackLeading_apply, eval_prio high),
    (``Tensor.castShape_reduce_sum_zero, eval_prio high + 1),
    (``Tensor.castShape_reduce_sum_singleton_mk, eval_prio high),
    (``Tensor.castShape_reduce_sum_singleton, eval_prio high - 1),
    (``Tensor.contract_matvec_apply, eval_prio high),
    (``Tensor.contract_vecmat_apply, eval_prio high),
    (``Tensor.contract_matmul_apply, eval_prio high),
    (``Tensor.cat_one_apply, eval_prio high + 1),
    (``Tensor.cat_two_apply, eval_prio high),
    (``Tensor.cat_cons_apply, eval_prio high),
    (``Tensor.cat_succ_apply, eval_prio high - 1),
    (``Tensor.gather_select_apply, eval_prio high),
    (``Tensor.permute_swapAdjacentAtDepth_apply, eval_prio high + 1),
    (``Tensor.permute_adjacentSwap_zero_apply, eval_prio high + 1),
    (``Tensor.permute_adjacentSwap_apply, eval_prio high),
    (``Tensor.unstack_apply, eval_prio default)]
  decodeLemmas := #[``toModel_foldl,
    ``Tensor.foldl_map, ``Tensor.item,
    ``Tensor.reshape_apply, ``Tensor.castShape_apply,
    ``Tensor.reduce_sum_finRange_apply]
  -- A generated callback may use the flat getter.
  readRecoveries := #[(``Tensor.getFlat, 5,
    ``Tensor.getFlat_eq_get)]
  readFallbacks := #[``Tensor.get_ofFlatFn]
  bridges := #[
    (``ExecFloat.Binary.CorrectlyRounded.exp,
      ``ExecFloat.Binary.CorrectlyRounded.mathFunctions_exp_of_isIEEE),
    (``ExecFloat.Binary.CorrectlyRounded.log,
      ``ExecFloat.Binary.CorrectlyRounded.mathFunctions_log_of_isIEEE),
    (``ExecFloat.Binary.CorrectlyRounded.expm1, ``ConfiguredBinary.expm1_of_isIEEE),
    (``ExecFloat.Binary.CorrectlyRounded.logp1, ``ConfiguredBinary.log1p_of_isIEEE),
    (``ExecFloat.Binary.CorrectlyRounded.expMul, ``ConfiguredBinary.expMul_of_isIEEE)]
  exactOperations := #[(``toReal_natCast_one, none)]
  roundings := #[(``Nat.cast, ``natCast_rounding)]
  procedures := #[(``observeLength, true, .inl observeLength),
    (``reduceDivNatCount, true, .inr reduceDivNatCount),
    (``unfoldExtremum, true, .inr unfoldExtremum),
    (``linearizeLiteral, true, .inl linearizeLiteral),
    (``restateCasts, true, .inr restateCasts)]
  restate := #[splitRead? false]
  symbolic := #[hasSymbolicShape]
  skeleton := #[tensorSkeleton]
  readRules := #[readExtension.getState]

attribute [roundoff_extension] tensors

end TorchLean.Roundoff
