/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Capability
public import TorchLean.Tensor.Op.Codec
public import TorchLean.Tensor.Op.Table.Rule

/-!
# The capability an operator needs, and random keys

`Op.need op` is the optional capability of the scalar (`Op.Capabilities`) that `Op.rule?` uses for
`op`: `Rounding` for the roundings and for the rounded divisions, `fmod` and `remainder` at the
scalar, `Erf` for `erf` and the exact GELU, `InverseTrig` for the inverse trigonometric functions
and `atan2`, `Cbrt` for `cbrt`, `NextAfter` for `nextafter`, `Bits` of the operator's width for a
`bitcast` with a scalar side, `SpecialFunctions` for `special`, `Frexp` for `frexp`, `FMA` for
`fma`, `ComplexFunctions` for `complexUnary` and `complexPow`, and none for every other operator. An
instance of `Op.Need.Supplied α n` is a capability record that holds `n`, found from `Rounding α`,
`Erf α`, `InverseTrig α`, `Cbrt α`, `NextAfter α`, `Bits α`, `SpecialFunctions α`, `Frexp α`,
`FMA α` or `ComplexFunctions α`, so `Op.Supported α op` is synthesized at a call site that names the
operator when the scalar has an instance of what it needs. A scalar can have a capability only under
a condition, as a configured format has `Frexp` (`configuredBinaryFrexpCapability`): a call site
then passes the record `Op.Capabilities α` with `decide`'s proof that it holds the capability. The
eager CPU tape and the typed graph run `Op.rule?` with that record, the eager CUDA tape runs the
operator's LibTorch entry, and the verifier recorder reads no record: it lowers only operators whose
lowering reads no optional capability. `Op.isSome_rule?_iff` states that the classification agrees
with the whole table: `Op.rule?` has a rule at a capability record exactly when the operator has one
in the table (`Op.isRuleAdmissible`: all but `custom`, an integer true division and a Boolean
scatter other than a replacement) and the record holds the capability the operator needs. These are
three different conditions on a call: `Op.Supported` supplies the capability, `Op.isRuleAdmissible`
admits the operator with its attributes, and the rule's value-domain check (`Op.isValueChecked`)
accepts its inputs or not.

`Op.Random ins outs` is a random operator of the table without its key (`rand`, `randn`,
`bernoulli`), and `r.at key` is the operator at `key`. It needs no capability (`Op.Random.need_at`),
so `Op.Random.supported` supplies it at every key, and its wire tag is the same at every key
(`Op.Random.encode_at_tag`).
-/

@[expose] public section

namespace TorchLean

/-- An optional capability of the scalar that the rule of an operator reads. -/
inductive Op.Need where
  /-- No capability. -/
  | none
  /-- The integral roundings, `Rounding`. -/
  | rounding
  /-- The error function, `Erf`. -/
  | erf
  /-- The inverse trigonometric functions, `InverseTrig`. -/
  | inverseTrig
  /-- The cube root, `Cbrt`. -/
  | cbrt
  /-- C's `nextafter`, `NextAfter`. -/
  | nextafter
  /-- The interchange word of `width` bits: `Bits α` with `Numeric.Word.width α = width`. -/
  | bits (width : Nat)
  /-- The special functions, `SpecialFunctions`. -/
  | special
  /-- C's `frexp` and `ldexp`, `Frexp`. -/
  | frexp
  /-- The fused multiply-add, `FMA`. -/
  | fma
  /-- The complex functions, `ComplexFunctions`. -/
  | complex
  deriving DecidableEq, Repr, Inhabited

/-- The capability `Op.rule?` reads for `op`, `.none` for an operator that reads none. -/
@[reducible] def Op.need : {ins outs : List Port} → Op ins outs → Op.Need
  | _, _, .div .trunc | _, _, .div .floor => .rounding
  | _, _, .floor | _, _, .ceil | _, _, .round | _, _, .trunc | _, _, .frac => .rounding
  | _, _, .fmod | _, _, .remainder => .rounding
  | _, _, .atan | _, _, .asin | _, _, .acos | _, _, .atan2 => .inverseTrig
  | _, _, .erf | _, _, .gelu .none => .erf
  | _, _, .cbrt => .cbrt
  | _, _, .nextafter => .nextafter
  | _, _, .special _ _ => .special
  | _, _, .frexp => .frexp
  | _, _, .fma => .fma
  | _, _, .complexUnary _ | _, _, .complexPow => .complex
  | _, _, .bitcast width .scalar _ | _, _, .bitcast width _ .scalar => .bits width
  | _, _, _ => .none

/-- Whether the capability record `caps` holds the capability `n`. -/
def Op.Need.Available {α : Type} (n : Op.Need) (caps : Op.Capabilities α) : Prop :=
  match n with
  | .none => True
  | .rounding => caps.rounding?.isSome = true
  | .erf => caps.erf?.isSome = true
  | .inverseTrig => caps.inverseTrig?.isSome = true
  | .cbrt => caps.cbrt?.isSome = true
  | .nextafter => caps.nextafter?.isSome = true
  | .bits width => (caps.bits?.any fun b => decide (b.width = width)) = true
  | .special => caps.special?.isSome = true
  | .frexp => caps.frexp?.isSome = true
  | .fma => caps.fma?.isSome = true
  | .complex => caps.complex?.isSome = true

/-- Whether a capability record holds a capability is decided from its options. -/
instance Op.Need.decidableAvailable {α : Type} (n : Op.Need) (caps : Op.Capabilities α) :
    Decidable (n.Available caps) := by
  cases n <;> dsimp only [Op.Need.Available] <;> infer_instance

/-- A capability record of the scalar `α` that holds the capability `n`. The eager CPU tape and
the typed graph run `Op.rule?` with `caps`, and the eager CUDA tape and the verifier recorder never
read it. -/
class Op.Need.Supplied (α : Type) (n : Op.Need) where
  /-- The capability record. -/
  caps : Op.Capabilities α
  /-- The record holds `n`. -/
  available : n.Available caps

/-- The record without capabilities, for an operator that needs none. -/
instance Op.Need.Supplied.empty {α : Type} : Op.Need.Supplied α .none :=
  ⟨⟨Option.none, Option.none, Option.none, Option.none, Option.none, Option.none, Option.none,
    Option.none, Option.none, Option.none⟩, trivial⟩

/-- `supplied_instances (n : C)*` declares, for each capability `n` read from the class `C`, the
instance `Op.Need.Supplied.n`: the record holding the scalar's `C α`. -/
local syntax "supplied_instances" ("(" ident " : " ident ")")* : command

set_option hygiene false in
macro_rules
  | `(supplied_instances $[($needs : $classes)]*) => do
    let commands ← (needs.zip classes).mapM fun (need, class_) =>
      `(/-- The record holding the scalar's instance of a capability class. -/
        instance $(Lean.mkIdent (`Op.Need.Supplied ++ need.getId)):ident {α : Type}
            [instance_ : $class_ α] : Op.Need.Supplied α $(Lean.mkIdent (`Op.Need ++ need.getId)) :=
          ⟨Op.Capabilities.ofCapability, rfl⟩)
    return Lean.mkNullNode commands

supplied_instances (rounding : Rounding) (erf : Erf) (inverseTrig : InverseTrig) (cbrt : Cbrt)
  (nextafter : NextAfter) (special : SpecialFunctions) (frexp : Frexp) (fma : FMA)
  (complex : ComplexFunctions)

/-- The record holding the scalar's `Bits`, for the width of its words. -/
instance Op.Need.Supplied.bits {α : Type} [instance_ : Bits α] :
    Op.Need.Supplied α (.bits (Numeric.Word.width α)) :=
  ⟨Op.Capabilities.ofCapability, decide_eq_true rfl⟩

/-- A capability record holding what `op` needs at the scalar `α`. -/
abbrev Op.Supported (α : Type) {ins outs : List Port} (op : Op ins outs) :=
  Op.Need.Supplied α op.need

/-- Whether `Op.rule?` can give `op` a rule: not for a custom node, whose rule is the checked
program of its node, nor for an integer true division or a Boolean scatter other than a replacement,
which have no meaning. -/
def Op.isRuleAdmissible : {ins outs : List Port} → Op ins outs → Bool
  | _, _, .custom .. => false
  | _, _, .div .none (.integer ..) => false
  | _, _, .scatter rule _ _ .bool => decide (rule = .replace)
  | _, _, _ => true

/-- A random operator of the table without its key. -/
inductive Op.Random : List Port → List Port → Type
  /-- `Op.rand`. -/
  | rand {s : Shape} : Op.Random [] [.value s]
  /-- `Op.randn`. -/
  | randn {s : Shape} : Op.Random [] [.value s]
  /-- `Op.bernoulli`. -/
  | bernoulli {s : Shape} : Op.Random [.frozen []] [.value s]

/-- The random operator `r` at the key `key`. -/
def Op.Random.at : {ins outs : List Port} → Op.Random ins outs → UInt64 → Op ins outs
  | _, _, .rand, key => .rand key
  | _, _, .randn, key => .randn key
  | _, _, .bernoulli, key => .bernoulli key

/-- A random operator needs no capability at any key. -/
theorem Op.Random.need_at {ins outs : List Port} (r : Op.Random ins outs) (key : UInt64) :
    (r.at key).need = .none := by
  cases r <;> rfl

/-- A random operator has one wire tag at every key, so a session can name the operator by its tag
at one key and run it at another. -/
theorem Op.Random.encode_at_tag {ins outs : List Port} (r : Op.Random ins outs)
    (key key' : UInt64) :
    (Op.encode ⟨ins, outs, r.at key⟩).tag = (Op.encode ⟨ins, outs, r.at key'⟩).tag := by
  cases r <;> rfl

/-- The record without capabilities supplies a random operator at every key. -/
instance Op.Random.supported {α : Type} {ins outs : List Port} (r : Op.Random ins outs)
    (key : UInt64) : Op.Supported α (r.at key) :=
  ⟨Op.Need.Supplied.empty.caps, by rw [Op.Random.need_at]; trivial⟩

namespace Op

variable {α : Type} [Storage α] [Context α]

/-- An operator for which `Op.isRuleAdmissible` holds has a rule at the capability record `caps`
exactly when `caps` holds what it needs. -/
private theorem isSome_rule?_iff_of_isRuleAdmissible (caps : Op.Capabilities α)
    {ins outs : List Port} (op : Op ins outs) (h : op.isRuleAdmissible = true) :
    (@Op.rule? α _ _ caps ins outs op).isSome = true ↔ op.need.Available caps := by
  obtain ⟨rounding, erf, inverseTrig, cbrt, nextafter, bits, special, frexp, fma, complex⟩ := caps
  cases op
  case div mode e => cases mode <;> cases e <;> first
    | exact iff_of_true rfl trivial
    | cases rounding <;> rfl
    | simp [Op.isRuleAdmissible] at h
  case gelu mode => cases mode <;> first | exact iff_of_true rfl trivial | cases erf <;> rfl
  case linear lead _ _ => exact iff_of_true (by cases lead <;> rfl) trivial
  case cast source => exact iff_of_true (by cases source <;> rfl) trivial
  case sqrt policy => exact iff_of_true (by cases policy <;> rfl) trivial
  case softplus tail => exact iff_of_true (by cases tail <;> rfl) trivial
  case clamp bounds bound _ =>
    exact iff_of_true (by cases bounds <;> cases bound <;> rfl) trivial
  case custom => cases h
  case scatter r _ _ e => cases e <;> (try cases ‹Op.NumericElement›) <;> cases r <;> first
    | exact iff_of_true rfl trivial
    | simp [Op.isRuleAdmissible] at h
  case bitcast width source target =>
    cases source <;> cases target <;> first
      | exact iff_of_true rfl trivial
      | cases bits with
        | none => rfl
        | some b => exact Option.isSome_dite.trans decide_eq_true_iff.symm
  all_goals (try cases ‹Op.Element›) <;> (try cases ‹Op.NumericElement›) <;>
    (try cases ‹Tensor.ReduceOrder›) <;> (try cases ‹Op.PowExponent›) <;>
    (try cases ‹Op.Weighting›) <;>
    (try cases ‹Op.CrossEntropyInput›) <;> first
    | exact iff_of_true rfl trivial
    | cases rounding <;> rfl
    | cases erf <;> rfl
    | cases inverseTrig <;> rfl
    | cases cbrt <;> rfl
    | cases nextafter <;> rfl
    | cases special <;> rfl
    | cases frexp <;> rfl
    | cases fma <;> rfl
    | cases complex <;> rfl

/-- An operator for which `Op.isRuleAdmissible` fails has no rule at any capability record. -/
theorem rule?_eq_none_of_isRuleAdmissible_eq_false (caps : Op.Capabilities α) {ins outs : List Port}
    (op : Op ins outs) (h : op.isRuleAdmissible = false) :
    @Op.rule? α _ _ caps ins outs op = none := by
  cases op
  case custom => rfl
  case div mode e => cases mode <;> cases e <;> first | rfl | cases h
  case scatter r _ _ e => cases e <;> (try cases ‹Op.NumericElement›) <;> cases r <;> first
    | rfl
    | cases h
  all_goals cases h

/-- The capability classification agrees with the table: `Op.rule?` at the capability record
`caps` has a rule exactly when the operator has one in the table (`Op.isRuleAdmissible`) and `caps`
holds what it needs. -/
theorem isSome_rule?_iff (caps : Op.Capabilities α) {ins outs : List Port} (op : Op ins outs) :
    (@Op.rule? α _ _ caps ins outs op).isSome = true ↔
      op.isRuleAdmissible = true ∧ op.need.Available caps := by
  cases h : op.isRuleAdmissible
  · simp [rule?_eq_none_of_isRuleAdmissible_eq_false caps op h]
  · simpa using isSome_rule?_iff_of_isRuleAdmissible caps op h

end Op

end TorchLean
