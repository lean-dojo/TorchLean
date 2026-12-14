/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import FloatLib.Floats.Formats.IEEE754.Native.Roundoff
public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Elementwise
public import TorchLean.Verify.RuntimeApprox.Roundoff.Mixed
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.ReduceOrder
public meta import TorchLean.Verify.RuntimeApprox.Roundoff.Rules
public import FloatLib.Tactic.Roundoff.Extension
public meta import FloatLib.Tactic.Roundoff.Index

/-!
# Native operations through FloatLib's model for `roundoff`

`TorchLean.Numeric.HostFloat` defines some operations of Lean's native `Float32` through FloatLib's
model: C's `hypot` is `HostFloat.ofModel (Model.hypot (toModel x) (toModel y))`, and `copysign`
equals `HostFloat.ofModel (Model.copySign (toModel x) (toModel y))` (`HostFloat.copysign_eq`). The
model of a native value is the model of its import by definition, and the import of
`HostFloat.ofModel m` is `m` with its NaN canonicalized, which keeps its real value and its
finiteness (`toReal_ofFloat32_hostOfModel`). So the import of such an operation is the configured
binary32 operation of the imports whose model is the same model operation
(`toReal_ofFloat32_hostOfModel₂`), for every input, and the configured operation then gets its
usual rounding rule. `toReal_ofFloat32_hypot` and `toReal_ofFloat32_copysign` are its instances.

Core defines `Float32.maximum` and `Float32.minimum` through Lean's unpacked model, which orders
signs, exponents and mantissas. Over every IEEE format the comparison of the unpacked models of
finite words is the comparison of their real values, and their order is the order of the real values
(`compare_toModel_eq` and `le_toModel_iff` of `Rules.Elementwise`). Core's native `==` of finite
imports is then equality of their real values (`beq_eq_decide_toReal_eq_ofFloat32`), and the
unpacked maximum and minimum return the word of the larger and of the smaller value
(`maximum_toModel_eq`, `minimum_toModel_eq`). The import of a native `maximum` of finite imports
therefore has the real value of the configured `maximum` of the imports
(`toReal_ofFloat32_maximum`), and likewise for `minimum`. TorchLean's `Context.maximum` and
`Context.minimum` test `isNaN`, false at a finite import, and core's `<`, the order of the real
values of finite imports (`lt_iff_toReal_ofFloat32_lt`), so of finite imports they import with the
larger and the smaller real value (`toReal_ofFloat32_contextMaximum`,
`toReal_ofFloat32_contextMinimum`): a law for each step of a native extremum loop. The
`Context.isFinite` of a native value is Lean's test (`context_isFinite_float32`). On entries whose
imports are finite, a native maximum or minimum folded without a start value, in any order that
covers the entries, imports with the real value of the left-fold loop from the first entry through
the others (`toReal_ofFloat32_ordered_maximum`, `toReal_ofFloat32_ordered_minimum`), as the
configured one does (`toReal_ordered_maximum` of `Rules.ReduceOrder`). Lean's comparison of the
unpacked values of native values that are not NaNs is the comparison of their extended reals
(`unpackedToEReal`, `compare_unpack_float32`), so core's `<` and `==` satisfy `ExtremumOrder` of
`Rules.Reduction` (`extremumOrder_float32`), and the tie test of an entry against a native maximum
or minimum fold is core's `==` and `<` tests of the entry against the folded entries
(`isExtremumTie_foldl_maximum_float32` and its minimum and scatter forms), program rewrites of
`nativeTieReads`.

C's `fmod` runs the same schedule, `fmodSchedule`, natively and in the configured format, over the
IEEE remainder, the zero and sign tests, `copysign` and addition. A finite word is canonical, so the
import of a native operation through a finite model word is that word
(`toModel_ofFloat32_hostOfModel`). At finite operands and a nonzero divisor the remainder and
`copysign` are finite, native `==` with zero is the configured zero test, the native sign bit is
the sign bit of the import, and core's sum of finite values imports as the configured sum; a map
with those properties takes the schedule to the schedule (`fmodSchedule_map`). So the import of a
native `fmod` is the configured `fmod` of the imports (`ofFloat32_fmod`).

Core's `Float32.fma` packs Lean's unpacked fused multiply-add, which adds the exact product of the
first two operands to the third and rounds once, as FloatLib's fused multiply-add does with
dyadics. Over every IEEE format the two give the same word at finite operands, signed zeros
included (`fma_eq_ofModel_fma_of_isFinite`): a nonzero product and a nonzero addend are a sum of
two finite unpacked values (`round_addDyadic_eq_ofModel_add_finite`), a zero product and a nonzero
addend give the addend, a nonzero product and a zero addend give the product rounded at an exponent
no finer than the format's, and two zeros give the zero of IEEE 754's sign rule. So the import of a
native `fma` of finite imports is the configured `fma` of the imports (`ofFloat32_fma`).

Lean's `Float32` and `Float` take their `NatCast` from core's `ofNat`, which FloatLib reads as the
configured conversion of the natural, and their `RatCast` from `HostFloat.ofRat`. For a rational
whose numerator and denominator have magnitude at most `2 ^ p`, for the precision `p`, that divides
the cast numerator by the cast denominator and negates the quotient of a negative rational;
otherwise it rounds the rational through the model. Over every IEEE format whose largest finite
value is at least `2 ^ p`, such naturals convert exactly and their quotient rounds the rational
once (`ofRat_eq_quotient`), so the import of a native rational cast is the configured conversion
of the rational (`ofFloat32_hostOfRat`, `ofFloat_hostOfRat`). The analysis reads a native cast of
index data as core's `ofNat` of it (`nativeNatCast`), whose import it decodes as the configured
conversion of the natural (FloatLib's `ofFloat32_ofNat` and `ofFloat_ofNat`); a count that compares
values stays a cast, since FloatLib's `indexClosed` trusts only FloatLib's comparisons.

A `Context`'s quotient by a count, as means, average pools, mean losses and the inverse real
transform take, is `HostFloat.divNat` natively and `Algebraic.divNat` in a configured format. Up to
`2 ^ p` both divide by the converted count, which converts exactly, so that both round the exact
quotient once (`div_ofRat_count`); above it both round the rational value of the operand divided
by the count through the model, or keep a zero. So the import of a native quotient by a nonzero
count is the configured quotient of the import by the count where that is finite
(`ofFloat32_divNat`, `ofFloat_divNat`), and the configured quotient then gets its rounding rule.

The checked native arithmetic encodes a finite value as its exact rational and decodes a rational
with `HostFloat.ofRat`. `Numeric.log1p` takes the logarithm of the exact sum `1 + x` with
`enclosedLog?`, which returns the decoded lower endpoint of a certified enclosure of the logarithm
when it encodes as the decoded upper endpoint does. Over every IEEE host format that result is
finite and is the logarithm rounded once (`hostFloat_enclosedLog`; `ofFloat32_enclosedLog` and
`ofFloat_enclosedLog`), so it lies within half a unit in the last place of the logarithm of the sum
of the imports (`abs_enclosedLog_ofFloat32_sub_le`). An exact recovery of a derivative
(`QuotientArithmetic.recover`) reads the rationals of the entries of a vector of its inputs: the
rational of a native value is the real value of its import (`cast_toRat_hostToModel_float32`), the
model of a native value has that real value too (`toReal_hostToModel_float32`), a present option
with a default is its value (`toReal_ofFloat32_getD_some`), and an entry at a literal index, which
unfolds to `Fin.cases`, is the entry that the index selects (`toReal_ofFloat32_cases`). A native
value that eliminates an option, such as an optional dropout weight times a value, imports as the
elimination of the imports (`toReal_ofFloat32_elim`): `Option.elim` computes no float, but the
analysis does not open a core constant at a native carrier.

`Algebraic.mulDiv` runs `Numeric.mulDiv` natively and in the configured format: it chooses its
factors by comparing absolute values, takes a quotient and a product in checked arithmetic, and
where a flag is raised rounds the exact `a * b / c` once through `QuotientArithmetic.recover`. The
comparisons of finite native values are those of their imports. The native flags of a product or a
quotient of finite values come from core's comparisons with the least normal value and with zero,
and they are the configured flags of the product or quotient of the imports: one where it is not
finite, is subnormal, or is a zero from nonzero operands. The native `recover` decodes the exact
rational with `HostFloat.ofRat`, which imports as the configured rounding of the rational where
that is finite. So the import of a native `mulDiv` of finite values is the configured `mulDiv` of
the imports wherever that is finite (`ofFloat32_mulDiv`), and the analysis reads it by the
configured rule through `toReal_ofFloat32_mulDiv` and `isFinite_ofFloat32_mulDiv`.

Most of these laws hold at both native carriers with the same proof. `with_float_twin` states such
a law once, at `Float32`, and elaborates it again with `Float32`, `Binary32`, `binary32` and
`float32` spelled `Float`, `Binary64`, `binary64` and `float` in its names, terms and
documentation, so that `ofFloat32_hostOfRat` also gives `ofFloat_hostOfRat`. It checks first that
each identifier of the twin names the respelled declarations of the identifier it comes from, so a
twin refers to the binary64 declarations throughout, and after it that the statement of the twin, as
Lean elaborated it, names no binary32 declaration, an abbreviation or a type defined as one
included.
-/

public meta section

namespace TorchLean.Roundoff

open Lean Elab Command

/-- `s` with `Float32`, `Binary32`, `binary32` and `float32` spelled `Float`, `Binary64`,
`binary64` and `float`. -/
private def binary64Spelling (s : String) : String :=
  let s := (s.replace "Float32" "Float").replace "Binary32" "Binary64"
  (s.replace "binary32" "binary64").replace "float32" "float"

/-- `n` with each string component respelled by `binary64Spelling`. -/
private def binary64Name.components : Name → Name
  | .str p s => .str (binary64Name.components p) (binary64Spelling s)
  | .num p k => .num (binary64Name.components p) k
  | .anonymous => .anonymous

/-- `n` with the components of its name respelled by `binary64Spelling`, its macro scopes and the
module of a private name kept. -/
private def binary64Name (n : Name) : Name :=
  let view := extractMacroScopes n
  let name := match privatePrefix? view.name with
    | some pre => pre ++ binary64Name.components (privateToUserName view.name)
    | none => binary64Name.components view.name
  { view with name }.review

/-- `stx` with each identifier and token respelled by `binary64Spelling`, and the declarations and
namespaces that Lean resolved an identifier to in advance respelled by `binary64Name`. -/
private partial def binary64Syntax : Syntax → Syntax
  | .node info kind args => .node info kind (args.map binary64Syntax)
  | .atom info value => .atom info (binary64Spelling value)
  | .ident info raw value preresolved =>
    .ident info (binary64Spelling raw.toString).toRawSubstring (binary64Name value)
      (preresolved.map fun
        | .decl n fields => .decl (binary64Name n) (fields.map binary64Spelling)
        | .namespace ns => .namespace (binary64Name ns))
  | .missing => .missing

/-- The declarations, each with the fields it is followed by, that the identifier `stx` names:
those that Lean resolved it to in advance, as in a syntax quotation, or else those that its name
resolves to in the current scope. -/
private def elabWithFloatTwin.checkNames.declarationsOf (stx : Syntax) :
    CommandElabM (List (Name × List String)) :=
  match stx with
  | .ident _ _ n preresolved =>
    match preresolved.filterMap fun | .decl c fields => some (c, fields) | .namespace _ => none with
    | [] => resolveGlobalName n
    | declarations => pure declarations
  | _ => pure []

/-- Declarations with the fields that follow them, as in `` `Float` and then `.toBits` ``. -/
private def elabWithFloatTwin.checkNames.describe (declarations : List (Name × List String)) :
    MessageData :=
  .joinSep (declarations.map fun (c, fields) =>
    fields.foldl (fun m field => m!"{m} and then `.{field}`") m!"`{c}`") ", "

/-- Throw unless each identifier of `stx` names in `binary64Syntax stx` the declarations it names
with each respelled by `binary64Name`, and each of them is declared. -/
private partial def elabWithFloatTwin.checkNames (stx : Syntax) : CommandElabM Unit := do
  match stx with
  | .node _ _ args => args.forM checkNames
  | .ident .. =>
    let expected := (← checkNames.declarationsOf stx).map fun (c, fields) =>
      (binary64Name c, fields.map binary64Spelling)
    let twin := binary64Syntax stx
    let found ← checkNames.declarationsOf twin
    if let some (c, _) := found.find? (!(← getEnv).contains ·.1) then
      throwErrorAt stx "with_float_twin: `{twin}` names `{c}`, which is not declared"
    unless expected.all found.contains && found.all expected.contains do
      throwErrorAt stx "with_float_twin: `{twin}` names {checkNames.describe found} where `{stx}` \
        names {checkNames.describe expected} respelled"
  | _ => pure ()

/-- The first declaration of `pending`, or of the definitions other than instances that they
unfold to, reducible ones and those of types, whose name `binary64Name` respells: a declaration at
binary32, or an abbreviation or a type defined as one. A definition is of a type when its declared
type reduces to a sort under its binders, as `Type` itself or a definition of `Type` does. -/
private partial def elabWithFloatTwin.checkStatement.binary32Declaration? (visited : NameSet) :
    List Name → MetaM (Option Name)
  | [] => pure none
  | c :: pending => do
    if visited.contains c then return ← binary32Declaration? visited pending
    if binary64Name c != c then return some c
    let env ← getEnv
    let unfolded ← match env.find? c with
      | some (.defnInfo d) =>
        if Meta.isInstanceCore env c then pure []
        else if getReducibilityStatusCore env c matches .reducible then
          pure d.value.getUsedConstants.toList
        else do
          let ofType ← Meta.withTransparency .all <| Meta.forallTelescopeReducing d.type
            fun _ body => do return (← Meta.whnf body).isSort
          pure (if ofType then d.value.getUsedConstants.toList else [])
      | _ => pure []
    binary32Declaration? (visited.insert c) (unfolded ++ pending)

/-- Throw unless the statement of the declaration that the command `stx` declares names no binary32
declaration (`checkStatement.binary32Declaration?`). -/
private def elabWithFloatTwin.checkStatement (stx : Syntax) : CommandElabM Unit := do
  let some declId := stx.find? (·.isOfKind ``Parser.Command.declId)
    | throwErrorAt stx "with_float_twin: the command declares no named declaration"
  let name ← resolveGlobalConstNoOverload declId[0]
  let some info := (← getEnv).find? name | return
  for c in info.type.getUsedConstants do
    if let some d ← liftTermElabM (checkStatement.binary32Declaration? {} [c]) then
      if d == c then
        throwErrorAt stx m!"with_float_twin: the statement of the twin names `{.ofConstName c}`, a \
          declaration at binary32"
      throwErrorAt stx m!"with_float_twin: the statement of the twin names `{.ofConstName c}`, \
        which unfolds to `{.ofConstName d}`"

/-- `with_float_twin d` elaborates the declaration `d`, written at the native `Float32`, and then
`d` with `Float32`, `Binary32`, `binary32` and `float32` spelled `Float`, `Binary64`, `binary64`
and `float` in each identifier and token and in each declaration that Lean resolved an identifier
to in advance, as in a syntax quotation: the same declaration at the native `Float`, its
documentation included. Before either, it checks that each identifier of the second names the
declarations that the identifier of `d` names, each so respelled, and fails otherwise: when a
respelled identifier names another declaration in scope, or no declaration where the identifier of
`d` names one. A command that mentions none of the four spellings fails too. After both, it fails
when the statement of the second, as Lean elaborated it, names a declaration whose name would be
respelled, or a definition other than an instance, reducible or of a type (one whose declared type
reduces to a sort), that unfolds to one: an abbreviation of `Float32`, or a type defined as
`Float32`, at `Type` or at a definition of it, gives no twin at binary32. Numerals are not
respelled, and Lean checks the proof of the twin as it is stated. The command is scoped to
`TorchLean.Roundoff`. -/
scoped syntax (name := withFloatTwin) "with_float_twin" ppLine command : command

@[command_elab withFloatTwin, inherit_doc withFloatTwin]
def elabWithFloatTwin : CommandElab := fun stx => do
  let twin := binary64Syntax stx[1]
  if twin.structEq stx[1] then
    throwError "with_float_twin: the command mentions none of Float32, Binary32, binary32 and \
      float32"
  elabWithFloatTwin.checkNames stx[1]
  elabCommand stx[1]
  elabCommand twin
  elabWithFloatTwin.checkStatement twin

end TorchLean.Roundoff

end

public section

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open ExecFloat.Binary (toModel toReal isFinite ofFloat32 ofFloat ofRat)
open Numeric (HostFloat NativeFormat QuotientArithmetic CoefficientTree Coefficients enclosedLog?)
open Float.Model (UnpackedFloat)

set_option hygiene false in
/-- The tie test of `a` against an entry of `scatter (.reduce extremum includeSelf)` over the
entries `g i` with `p i` of the list `l` and the base `b`, as `Tensor.scatter_apply` gives the
entry, read through `==` and the tests `beatsBase` and `beatsEntry` that `b` and `g i` beat `a`.
Each scalar's instance is stated at that scalar, so that its comparisons are the scalar's own,
which the analysis reads: at `Float32`, `a < b` is that of `instLTFloat32`, while the generic
theorem at `Float32` compares through `Algebraic.toLT` of its `Context` argument, which the
analysis does not match. -/
local macro "scatter_tie% " extremum:term:max l:term:max beatsBase:term:max
    beatsEntry:term:max : term =>
  `(isExtremumTie a (if (ScatterOp.reduce $extremum includeSelf).includesSelf = true then
        ($l).foldl (fun acc i =>
          if p i then ScatterOp.Scalar.combine (op := .reduce $extremum includeSelf) acc (g i)
          else acc) b
      else
        ($l).foldl (fun acc i =>
          if p i ∧ ($l).find? (fun j => decide (p j)) ≠ some i then
            ScatterOp.Scalar.combine (op := .reduce $extremum includeSelf) acc (g i) else acc)
          (($l).foldl (fun acc i =>
            if ($l).find? (fun j => decide (p j)) = some i then
              ScatterOp.Scalar.start (op := .reduce $extremum includeSelf) (g i) else acc) b)) =
      if (includeSelf || !(($l).any fun i => decide (p i))) then
        (if (!(b == b) || ($l).any fun i => decide (p i) && !(g i == g i)) then !(a == a)
        else ((!decide $beatsBase && ($l).all fun i => !decide (p i) || !decide $beatsEntry) &&
          (a == b || ($l).any fun i => decide (p i) && (a == g i))))
      else
        (if (($l).any fun i => decide (p i) && !(g i == g i)) then !(a == a)
        else ((($l).all fun i => !decide (p i) || !decide $beatsEntry) &&
          ($l).any fun i => decide (p i) && (a == g i))))

with_float_twin
/-- The import of the native binary32 value of a model word has the real value of the word. -/
theorem toReal_ofFloat32_hostOfModel (m : Model FloatFormat.binary32) :
    toReal (ofFloat32 (HostFloat.ofModel m : Float32) : Binary32) = Model.toReal m :=
  Model.toReal_canonicalizeModel (fmt := FloatFormat.binary32) (by decide) m

with_float_twin
/-- The import of the native binary32 value of a model word is finite when the word is. -/
theorem isFinite_ofFloat32_hostOfModel (m : Model FloatFormat.binary32) :
    isFinite (ofFloat32 (HostFloat.ofModel m : Float32) : Binary32) = Model.isFinite m :=
  Model.isFinite_canonicalizeModel (fmt := FloatFormat.binary32) (by decide) m

/-- A native binary32 operation defined as the model operation `f` of the models of its operands
imports as a configured binary32 operation `op` whose model is `f` of the models, for every
input. -/
theorem toReal_ofFloat32_hostOfModel₂
    (f : Model FloatFormat.binary32 → Model FloatFormat.binary32 → Model FloatFormat.binary32)
    (op : Binary32 → Binary32 → Binary32)
    (hop : ∀ a b, toModel (op a b) = f (toModel a) (toModel b))
    (x y : Float32) :
    toReal (ofFloat32 (HostFloat.ofModel (f (HostFloat.toModel x) (HostFloat.toModel y)) :
      Float32) : Binary32) = toReal (op (ofFloat32 x) (ofFloat32 y)) := by
  rw [toReal_ofFloat32_hostOfModel]
  exact congrArg Model.toReal (hop (ofFloat32 x) (ofFloat32 y)).symm

/-- `toReal_ofFloat32_hostOfModel₂` for finiteness. -/
theorem isFinite_ofFloat32_hostOfModel₂
    (f : Model FloatFormat.binary32 → Model FloatFormat.binary32 → Model FloatFormat.binary32)
    (op : Binary32 → Binary32 → Binary32)
    (hop : ∀ a b, toModel (op a b) = f (toModel a) (toModel b))
    (x y : Float32) :
    isFinite (ofFloat32 (HostFloat.ofModel (f (HostFloat.toModel x) (HostFloat.toModel y)) :
      Float32) : Binary32) = isFinite (op (ofFloat32 x) (ofFloat32 y)) := by
  rw [isFinite_ofFloat32_hostOfModel]
  exact congrArg Model.isFinite (hop (ofFloat32 x) (ofFloat32 y)).symm

/-- The import of a native binary32 `hypot` has the real value of the configured `hypot` of the
imports. -/
@[roundoff_rule] theorem toReal_ofFloat32_hypot (x y : Float32) :
    toReal (ofFloat32 (Context.hypot x y) : Binary32) =
      toReal (Context.hypot (ofFloat32 x : Binary32) (ofFloat32 y)) :=
  toReal_ofFloat32_hostOfModel₂ Model.hypot _ ExecFloat.Binary.toModel_hypot x y

/-- The import of a native binary32 `hypot` is finite when the configured `hypot` of the imports
is. -/
@[roundoff_rule] theorem isFinite_ofFloat32_hypot {x y : Float32}
    (hresult : isFinite (Context.hypot (ofFloat32 x : Binary32) (ofFloat32 y)) = true) :
    isFinite (ofFloat32 (Context.hypot x y) : Binary32) = true :=
  (isFinite_ofFloat32_hostOfModel₂ Model.hypot _ ExecFloat.Binary.toModel_hypot x y).trans hresult

/-- The import of a native binary32 `copysign` has the real value of the configured `copysign` of
the imports. -/
@[roundoff_rule] theorem toReal_ofFloat32_copysign (x y : Float32) :
    toReal (ofFloat32 (Algebraic.copysign x y) : Binary32) =
      toReal (Algebraic.copysign (ofFloat32 x : Binary32) (ofFloat32 y)) := by
  change toReal (ofFloat32 (HostFloat.copysign x y) : Binary32) = _
  rw [HostFloat.copysign_eq]
  exact toReal_ofFloat32_hostOfModel₂ Model.copySign _ ExecFloat.Binary.toModel_copySign x y

/-- The import of a native binary32 `copysign` is finite when the configured `copysign` of the
imports is. -/
@[roundoff_rule] theorem isFinite_ofFloat32_copysign {x y : Float32}
    (hresult : isFinite (Algebraic.copysign (ofFloat32 x : Binary32) (ofFloat32 y)) = true) :
    isFinite (ofFloat32 (Algebraic.copysign x y) : Binary32) = true := by
  change isFinite (ofFloat32 (HostFloat.copysign x y) : Binary32) = _
  rw [HostFloat.copysign_eq]
  exact (isFinite_ofFloat32_hostOfModel₂ Model.copySign _ ExecFloat.Binary.toModel_copySign
    x y).trans hresult

/-- A comparison in a linear order reads as equality. -/
private theorem compare_beq_eq {γ : Type} [LinearOrder γ] {a b : γ} :
    (some (compare a b) == some Ordering.eq) = decide (a = b) := by
  rcases lt_trichotomy a b with h | h | h
  · rw [compare_lt_iff_lt.mpr h]; simp [h.ne]
  · rw [compare_eq_iff_eq.mpr h]; simp [h]
  · rw [compare_gt_iff_gt.mpr h]; simp [h.ne']

/-- Core's IEEE equality of native binary32 values imports as equality of real values at finite
operands. -/
theorem beq_eq_decide_toReal_eq_ofFloat32 {x y : Float32}
    (hx : isFinite (ofFloat32 x : Binary32) = true)
    (hy : isFinite (ofFloat32 y : Binary32) = true) :
    (x == y) = decide (toReal (ofFloat32 x : Binary32) = toReal (ofFloat32 y : Binary32)) := by
  unfold isFinite at hx hy
  unfold toReal
  change x.toModel.unpack.beq y.toModel.unpack = _
  rw [unpack_eq_toModel_ofFloat32, unpack_eq_toModel_ofFloat32]
  unfold UnpackedFloat.beq
  rw [compare_toModel_eq (by decide) hx hy]
  exact compare_beq_eq

/-- Core's IEEE `maximum` of the unpacked models of finite words returns one of them, the one of
the larger real value. -/
theorem maximum_toModel_eq {fmt : FloatFormat} (hfmt : fmt.isIEEE = true) {x y : Model fmt}
    (hx : Model.isFinite x = true) (hy : Model.isFinite y = true) :
    (Model.toModel x).maximum (Model.toModel y) = Model.toModel x ∧
        Model.toReal y ≤ Model.toReal x ∨
      (Model.toModel x).maximum (Model.toModel y) = Model.toModel y ∧
        Model.toReal x ≤ Model.toReal y := by
  have hle := le_toModel_iff hfmt hx hy
  have hfx := (Model.isFinite_toModel hfmt x).trans hx
  have hfy := (Model.isFinite_toModel hfmt y).trans hy
  rw [Model.toReal_eq_unpackedToReal_toModel hfmt x,
    Model.toReal_eq_unpackedToReal_toModel hfmt y] at hle ⊢
  generalize Model.toModel x = a at hfx hle ⊢
  generalize Model.toModel y = b at hfy hle ⊢
  rcases a with s₁ | _ | s₁ | ⟨s₁, m₁, e₁, hm₁⟩ <;> simp only [UnpackedFloat.isFinite,
    Bool.false_eq_true] at hfx <;>
  rcases b with s₂ | _ | s₂ | ⟨s₂, m₂, e₂, hm₂⟩ <;> simp only [UnpackedFloat.isFinite,
    Bool.false_eq_true] at hfy <;>
  cases s₁ <;> cases s₂ <;> simp only [UnpackedFloat.maximum] <;>
  first
  | (simp; done)
  | (split_ifs with h
     · exact Or.inr ⟨rfl, hle.1 h⟩
     · exact Or.inl ⟨rfl, (not_le.1 (mt hle.2 h)).le⟩)

/-- Core's IEEE `minimum` of the unpacked models of finite words returns one of them, the one of
the smaller real value. -/
theorem minimum_toModel_eq {fmt : FloatFormat} (hfmt : fmt.isIEEE = true) {x y : Model fmt}
    (hx : Model.isFinite x = true) (hy : Model.isFinite y = true) :
    (Model.toModel x).minimum (Model.toModel y) = Model.toModel x ∧
        Model.toReal x ≤ Model.toReal y ∨
      (Model.toModel x).minimum (Model.toModel y) = Model.toModel y ∧
        Model.toReal y ≤ Model.toReal x := by
  have hle := le_toModel_iff hfmt hx hy
  have hfx := (Model.isFinite_toModel hfmt x).trans hx
  have hfy := (Model.isFinite_toModel hfmt y).trans hy
  rw [Model.toReal_eq_unpackedToReal_toModel hfmt x,
    Model.toReal_eq_unpackedToReal_toModel hfmt y] at hle ⊢
  generalize Model.toModel x = a at hfx hle ⊢
  generalize Model.toModel y = b at hfy hle ⊢
  rcases a with s₁ | _ | s₁ | ⟨s₁, m₁, e₁, hm₁⟩ <;> simp only [UnpackedFloat.isFinite,
    Bool.false_eq_true] at hfx <;>
  rcases b with s₂ | _ | s₂ | ⟨s₂, m₂, e₂, hm₂⟩ <;> simp only [UnpackedFloat.isFinite,
    Bool.false_eq_true] at hfy <;>
  cases s₁ <;> cases s₂ <;> simp only [UnpackedFloat.minimum] <;>
  first
  | (simp; done)
  | (split_ifs with h
     · exact Or.inl ⟨rfl, hle.1 h⟩
     · exact Or.inr ⟨rfl, (not_le.1 (mt hle.2 h)).le⟩)

/-- A word of the unpacked model packed back is the canonical form of the word. -/
private theorem ofModel_toModel {fmt : FloatFormat} (m : Model fmt) :
    Model.ofModel fmt (Model.toModel m) = Model.canonicalizeModel m := rfl

/-- The import of a native binary32 `maximum` is core's unpacked maximum of the models of the
imports, packed. -/
theorem toModel_ofFloat32_maximum (x y : Float32) :
    toModel (ofFloat32 (Float32.maximum x y) : Binary32) =
      Model.ofModel _ ((Model.toModel (toModel (ofFloat32 x : Binary32))).maximum
        (Model.toModel (toModel (ofFloat32 y : Binary32)))) := by
  rw [ExecFloat.Binary.toModel_ofFloat32, ExecFloat.Binary.toModel_ofFloat32,
    ExecFloat.Binary.toModel_ofFloat32]
  change Model.ofFloat32Model (Float32.Model.maximum x.toModel y.toModel) =
    Model.ofModel FloatFormat.binary32 ((Model.toModel (Model.ofFloat32Model x.toModel)).maximum
      (Model.toModel (Model.ofFloat32Model y.toModel)))
  rw [Float32.Model.maximum, Model.ofFloat32Model_pack, Model.toModel_ofFloat32Model,
    Model.toModel_ofFloat32Model]

/-- The import of a native binary32 `minimum` is core's unpacked minimum of the models of the
imports, packed. -/
theorem toModel_ofFloat32_minimum (x y : Float32) :
    toModel (ofFloat32 (Float32.minimum x y) : Binary32) =
      Model.ofModel _ ((Model.toModel (toModel (ofFloat32 x : Binary32))).minimum
        (Model.toModel (toModel (ofFloat32 y : Binary32)))) := by
  rw [ExecFloat.Binary.toModel_ofFloat32, ExecFloat.Binary.toModel_ofFloat32,
    ExecFloat.Binary.toModel_ofFloat32]
  change Model.ofFloat32Model (Float32.Model.minimum x.toModel y.toModel) =
    Model.ofModel FloatFormat.binary32 ((Model.toModel (Model.ofFloat32Model x.toModel)).minimum
      (Model.toModel (Model.ofFloat32Model y.toModel)))
  rw [Float32.Model.minimum, Model.ofFloat32Model_pack, Model.toModel_ofFloat32Model,
    Model.toModel_ofFloat32Model]

/-- The import of a native binary32 `maximum` of finite imports has the real value of the
configured `maximum` of the imports. -/
@[roundoff_rule] theorem toReal_ofFloat32_maximum {x y : Float32}
    (hx : isFinite (ofFloat32 x : Binary32) = true)
    (hy : isFinite (ofFloat32 y : Binary32) = true) :
    toReal (ofFloat32 (Float32.maximum x y) : Binary32) =
      toReal (Context.maximum (ofFloat32 x : Binary32) (ofFloat32 y)) := by
  rw [toReal_maximum hx hy]
  unfold toReal
  rw [toModel_ofFloat32_maximum]
  rcases maximum_toModel_eq (by decide) hx hy with ⟨h, hle⟩ | ⟨h, hle⟩ <;>
    rw [h, ofModel_toModel, Model.toReal_canonicalizeModel (by decide)]
  · exact (max_eq_left hle).symm
  · exact (max_eq_right hle).symm

/-- The import of a native binary32 `maximum` of finite imports is finite. -/
@[roundoff_rule] theorem isFinite_ofFloat32_maximum {x y : Float32}
    (hx : isFinite (ofFloat32 x : Binary32) = true)
    (hy : isFinite (ofFloat32 y : Binary32) = true) :
    isFinite (ofFloat32 (Float32.maximum x y) : Binary32) = true := by
  unfold isFinite at hx hy ⊢
  rw [toModel_ofFloat32_maximum]
  rcases maximum_toModel_eq (by decide) hx hy with ⟨h, -⟩ | ⟨h, -⟩ <;>
    rw [h, ofModel_toModel, Model.isFinite_canonicalizeModel (by decide)] <;> assumption

/-- The import of a native binary32 `minimum` of finite imports has the real value of the
configured `minimum` of the imports. -/
@[roundoff_rule] theorem toReal_ofFloat32_minimum {x y : Float32}
    (hx : isFinite (ofFloat32 x : Binary32) = true)
    (hy : isFinite (ofFloat32 y : Binary32) = true) :
    toReal (ofFloat32 (Float32.minimum x y) : Binary32) =
      toReal (Context.minimum (ofFloat32 x : Binary32) (ofFloat32 y)) := by
  rw [toReal_minimum hx hy]
  unfold toReal
  rw [toModel_ofFloat32_minimum]
  rcases minimum_toModel_eq (by decide) hx hy with ⟨h, hle⟩ | ⟨h, hle⟩ <;>
    rw [h, ofModel_toModel, Model.toReal_canonicalizeModel (by decide)]
  · exact (min_eq_left hle).symm
  · exact (min_eq_right hle).symm

/-- The import of a native binary32 `minimum` of finite imports is finite. -/
@[roundoff_rule] theorem isFinite_ofFloat32_minimum {x y : Float32}
    (hx : isFinite (ofFloat32 x : Binary32) = true)
    (hy : isFinite (ofFloat32 y : Binary32) = true) :
    isFinite (ofFloat32 (Float32.minimum x y) : Binary32) = true := by
  unfold isFinite at hx hy ⊢
  rw [toModel_ofFloat32_minimum]
  rcases minimum_toModel_eq (by decide) hx hy with ⟨h, -⟩ | ⟨h, -⟩ <;>
    rw [h, ofModel_toModel, Model.isFinite_canonicalizeModel (by decide)] <;> assumption

/-- A native binary32 value of finite import is not a NaN. -/
theorem isNaN_eq_false_of_isFinite_ofFloat32 {x : Float32}
    (hx : isFinite (ofFloat32 x : Binary32) = true) : Algebraic.isNaN x = false := by
  rw [ExecFloat.Binary.isFinite_ofFloat32] at hx
  change x.toModel.unpack.isNaN = false
  change x.toModel.unpack.isFinite = true at hx
  revert hx
  cases x.toModel.unpack <;> simp [UnpackedFloat.isFinite, UnpackedFloat.isNaN]

/-- A native binary32 value is finite in its context exactly where Lean's test says it is. -/
theorem context_isFinite_float32 (a : Float32) : Context.isFinite a = a.isFinite := by
  change (!Float32.isNaN a && !Float32.isInf a) = Float32.isFinite a
  unfold Float32.isNaN Float32.isInf Float32.isFinite Float32.Model.isNaN Float32.Model.isInf
    Float32.Model.isFinite
  cases a.toModel.unpack <;> rfl

/-- The import of a native binary32 `Context.maximum` of finite imports has the larger real value
of the imports. -/
@[roundoff_rule] theorem toReal_ofFloat32_contextMaximum {x y : Float32}
    (hx : isFinite (ofFloat32 x : Binary32) = true)
    (hy : isFinite (ofFloat32 y : Binary32) = true) :
    toReal (ofFloat32 (Context.maximum x y) : Binary32) =
      max (toReal (ofFloat32 x : Binary32)) (toReal (ofFloat32 y : Binary32)) := by
  have hlt := lt_iff_toReal_ofFloat32_lt ((ExecFloat.Binary.isFinite_ofFloat32 x).symm.trans hx)
    ((ExecFloat.Binary.isFinite_ofFloat32 y).symm.trans hy)
  have hgt := lt_iff_toReal_ofFloat32_lt ((ExecFloat.Binary.isFinite_ofFloat32 y).symm.trans hy)
    ((ExecFloat.Binary.isFinite_ofFloat32 x).symm.trans hx)
  unfold Context.maximum
  rw [isNaN_eq_false_of_isFinite_ofFloat32 hx, isNaN_eq_false_of_isFinite_ofFloat32 hy]
  simp only [Bool.false_eq_true, ite_false, gt_iff_lt]
  split_ifs with h₁ h₂ h₃
  · exact (max_eq_right (hlt.mp h₁).le).symm
  · exact (max_eq_left (hgt.mp h₂).le).symm
  all_goals
    have heq := le_antisymm (not_lt.mp (hgt.not.mp h₂)) (not_lt.mp (hlt.not.mp h₁))
  · show toReal (ofFloat32 y : Binary32) = _
    rw [heq, max_self]
  · show toReal (ofFloat32 x : Binary32) = _
    rw [heq, max_self]

/-- The import of a native binary32 `Context.maximum` of finite imports is finite. -/
@[roundoff_rule] theorem isFinite_ofFloat32_contextMaximum {x y : Float32}
    (hx : isFinite (ofFloat32 x : Binary32) = true)
    (hy : isFinite (ofFloat32 y : Binary32) = true) :
    isFinite (ofFloat32 (Context.maximum x y) : Binary32) = true := by
  unfold Context.maximum
  rw [isNaN_eq_false_of_isFinite_ofFloat32 hx, isNaN_eq_false_of_isFinite_ofFloat32 hy]
  simp only [Bool.false_eq_true, ite_false]
  split_ifs
  exacts [hy, hx, hy, hx]

/-- The import of a native binary32 `Context.minimum` of finite imports has the smaller real value
of the imports. -/
@[roundoff_rule] theorem toReal_ofFloat32_contextMinimum {x y : Float32}
    (hx : isFinite (ofFloat32 x : Binary32) = true)
    (hy : isFinite (ofFloat32 y : Binary32) = true) :
    toReal (ofFloat32 (Context.minimum x y) : Binary32) =
      min (toReal (ofFloat32 x : Binary32)) (toReal (ofFloat32 y : Binary32)) := by
  have hlt := lt_iff_toReal_ofFloat32_lt ((ExecFloat.Binary.isFinite_ofFloat32 x).symm.trans hx)
    ((ExecFloat.Binary.isFinite_ofFloat32 y).symm.trans hy)
  have hgt := lt_iff_toReal_ofFloat32_lt ((ExecFloat.Binary.isFinite_ofFloat32 y).symm.trans hy)
    ((ExecFloat.Binary.isFinite_ofFloat32 x).symm.trans hx)
  unfold Context.minimum
  rw [isNaN_eq_false_of_isFinite_ofFloat32 hx, isNaN_eq_false_of_isFinite_ofFloat32 hy]
  simp only [Bool.false_eq_true, ite_false, gt_iff_lt]
  split_ifs with h₁ h₂ h₃
  · exact (min_eq_right (hgt.mp h₁).le).symm
  · exact (min_eq_left (hlt.mp h₂).le).symm
  all_goals
    have heq := le_antisymm (not_lt.mp (hgt.not.mp h₁)) (not_lt.mp (hlt.not.mp h₂))
  · show toReal (ofFloat32 y : Binary32) = _
    rw [heq, min_self]
  · show toReal (ofFloat32 x : Binary32) = _
    rw [heq, min_self]

/-- The import of a native binary32 `Context.minimum` of finite imports is finite. -/
@[roundoff_rule] theorem isFinite_ofFloat32_contextMinimum {x y : Float32}
    (hx : isFinite (ofFloat32 x : Binary32) = true)
    (hy : isFinite (ofFloat32 y : Binary32) = true) :
    isFinite (ofFloat32 (Context.minimum x y) : Binary32) = true := by
  unfold Context.minimum
  rw [isNaN_eq_false_of_isFinite_ofFloat32 hx, isNaN_eq_false_of_isFinite_ofFloat32 hy]
  simp only [Bool.false_eq_true, ite_false]
  split_ifs
  exacts [hy, hx, hy, hx]

section Ordered

open TorchLean.Tensor (ReduceOrder)

/-- On entries of finite import the native IEEE maximum of `n > 0` entries in an order that covers
them, folded from no start value, imports with the real value of the loop from the first entry
through the others. -/
@[roundoff_rule] theorem toReal_ofFloat32_ordered_maximum {order : ReduceOrder} {n : Nat}
    (hcov : order.isCover n = true) (hn : 0 < n) (value : Fin n → Float32)
    (hvalue : ∀ i, isFinite (ofFloat32 (value i) : Binary32) = true) :
    toReal (ofFloat32 ((order.fold n (Option.merge Context.maximum) none
        fun i => some (value i)).getD (value ⟨0, hn⟩)) : Binary32) =
      toReal (ofFloat32 ((List.finRange (n - 1)).foldl
        (fun acc (i : Fin (n - 1)) =>
          Context.maximum acc (value ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩))
        (value ⟨0, hn⟩)) : Binary32) :=
  ReduceOrder.map_fold_merge_eq_leftFold
    (p := fun v : Float32 => isFinite (ofFloat32 v : Binary32) = true) (step := Context.maximum)
    (step' := max) (ReduceOrder.covers_of_isCover hcov) (fun v => toReal (ofFloat32 v : Binary32))
    (fun _ _ => isFinite_ofFloat32_contextMaximum) (fun _ _ => toReal_ofFloat32_contextMaximum)
    max_assoc max_comm hn value hvalue

/-- On entries of finite import the native IEEE minimum of `n > 0` entries in an order that covers
them, folded from no start value, imports with the real value of the loop from the first entry
through the others. -/
@[roundoff_rule] theorem toReal_ofFloat32_ordered_minimum {order : ReduceOrder} {n : Nat}
    (hcov : order.isCover n = true) (hn : 0 < n) (value : Fin n → Float32)
    (hvalue : ∀ i, isFinite (ofFloat32 (value i) : Binary32) = true) :
    toReal (ofFloat32 ((order.fold n (Option.merge Context.minimum) none
        fun i => some (value i)).getD (value ⟨0, hn⟩)) : Binary32) =
      toReal (ofFloat32 ((List.finRange (n - 1)).foldl
        (fun acc (i : Fin (n - 1)) =>
          Context.minimum acc (value ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩))
        (value ⟨0, hn⟩)) : Binary32) :=
  ReduceOrder.map_fold_merge_eq_leftFold
    (p := fun v : Float32 => isFinite (ofFloat32 v : Binary32) = true) (step := Context.minimum)
    (step' := min) (ReduceOrder.covers_of_isCover hcov) (fun v => toReal (ofFloat32 v : Binary32))
    (fun _ _ => isFinite_ofFloat32_contextMinimum) (fun _ _ => toReal_ofFloat32_contextMinimum)
    min_assoc min_comm hn value hvalue

end Ordered

section Ties

open TorchLean.Tensor (isExtremumTie ScatterOp)

/-- The extended real of an unpacked value of Lean's model: `⊤` or `⊥` at an infinity, by its sign,
and otherwise its real value (`Model.unpackedToReal`, `0` at a NaN). -/
noncomputable def unpackedToEReal : UnpackedFloat → EReal
  | .infinity .positive => ⊤
  | .infinity .negative => ⊥
  | .notANumber => 0
  | .zero _ => 0
  | u@(.finite ..) => (Model.unpackedToReal u : EReal)

/-- Lean's comparison of unpacked values is unordered when one is a NaN. -/
theorem compare_unpacked_eq_none_of_isNaN {u v : UnpackedFloat}
    (h : u.isNaN = true ∨ v.isNaN = true) : u.compare v = none := by
  rcases u with (_ | _) | _ | (_ | _) | ⟨(_ | _), m₁, e₁, hm₁⟩ <;>
  rcases v with (_ | _) | _ | (_ | _) | ⟨(_ | _), m₂, e₂, hm₂⟩ <;>
    simp_all [UnpackedFloat.isNaN, UnpackedFloat.compare]

/-- Lean's comparison of the unpacked values of native binary32 values that are not NaNs is the
comparison of their extended reals. -/
theorem compare_unpack_float32 {x y : Float32} (hx : Algebraic.isNaN x = false)
    (hy : Algebraic.isNaN y = false) :
    x.toModel.unpack.compare y.toModel.unpack =
      some (compare (unpackedToEReal x.toModel.unpack) (unpackedToEReal y.toModel.unpack)) := by
  change x.toModel.unpack.isNaN = false at hx
  change y.toModel.unpack.isNaN = false at hy
  by_cases fx : x.toModel.unpack.isFinite = true <;> by_cases fy : y.toModel.unpack.isFinite = true
  · have hfin : ∀ z : Float32, z.toModel.unpack.isFinite = true →
        unpackedToEReal z.toModel.unpack =
          (Model.toReal (toModel (ofFloat32 z : Binary32)) : EReal) ∧
          Model.isFinite (toModel (ofFloat32 z : Binary32)) = true := by
      intro z hz
      rw [unpack_eq_toModel_ofFloat32] at hz ⊢
      refine ⟨?_, (Model.isFinite_toModel (by decide) _).symm.trans hz⟩
      rw [Model.toReal_eq_unpackedToReal_toModel (by decide)]
      revert hz
      cases Model.toModel (toModel (ofFloat32 z : Binary32)) <;>
        simp [UnpackedFloat.isFinite, unpackedToEReal]
    obtain ⟨ex, mx⟩ := hfin x fx
    obtain ⟨ey, my⟩ := hfin y fy
    rw [ex, ey, unpack_eq_toModel_ofFloat32 x, unpack_eq_toModel_ofFloat32 y,
      compare_toModel_eq (by decide) mx my, ← cmp_eq_compare, ← cmp_eq_compare,
      EReal.coe_strictMono.cmp_map_eq]
  all_goals
    revert hx hy fx fy
    generalize x.toModel.unpack = u
    generalize y.toModel.unpack = v
    intro hx hy fx fy
    rcases u with (_ | _) | _ | (_ | _) | ⟨(_ | _), m₁, e₁, hm₁⟩ <;>
    rcases v with (_ | _) | _ | (_ | _) | ⟨(_ | _), m₂, e₂, hm₂⟩ <;>
      simp only [UnpackedFloat.isNaN, UnpackedFloat.isFinite, Bool.false_eq_true,
        Bool.true_eq_false, not_true_eq_false, not_false_eq_true] at hx hy fx fy <;>
      simp only [UnpackedFloat.compare, unpackedToEReal, Option.some.injEq] <;>
      rfl

/-- Native binary32 values order and compare as the extended reals of their unpacked values. -/
theorem extremumOrder_float32 :
    ExtremumOrder fun x : Float32 => unpackedToEReal x.toModel.unpack where
  lt_iff hv hw := by
    change (_ == some Ordering.lt) = true ↔ _
    rw [compare_unpack_float32 hv hw, beq_iff_eq, Option.some.injEq, compare_lt_iff_lt]
  beq_eq hv hw := by
    change UnpackedFloat.beq _ _ = _
    unfold UnpackedFloat.beq
    rw [compare_unpack_float32 hv hw]
    exact compare_beq_eq
  beq_of_isNaN h := by
    change UnpackedFloat.beq _ _ = false
    unfold UnpackedFloat.beq
    rw [compare_unpacked_eq_none_of_isNaN h]
    rfl
  not_lt_of_isNaN h := by
    change ¬ (_ == some Ordering.lt) = true
    rw [compare_unpacked_eq_none_of_isNaN h]
    decide
  isNaN_quietNaN _ := rfl
  extremaTie _ _ _ := rfl

/-- The native binary32 instance of `ExtremumOrder.isExtremumTie_foldl_maximum`, a program rewrite
of the `reduce .max` backward and jvp sites. -/
theorem isExtremumTie_foldl_maximum_float32 {ι : Type} (a b : Float32) (g : ι → Float32)
    (l : List ι) :
    isExtremumTie a (l.foldl (fun acc i => Context.maximum acc (g i)) b) =
      if (!(b == b) || l.any fun i => !(g i == g i)) then !(a == a)
      else ((!decide (a < b) && l.all fun i => !decide (a < g i)) &&
        (a == b || l.any fun i => a == g i)) :=
  extremumOrder_float32.isExtremumTie_foldl_maximum a b g l

/-- The native binary32 instance of `ExtremumOrder.isExtremumTie_foldl_minimum`, a program rewrite
of the `reduce .min` backward and jvp sites. -/
theorem isExtremumTie_foldl_minimum_float32 {ι : Type} (a b : Float32) (g : ι → Float32)
    (l : List ι) :
    isExtremumTie a (l.foldl (fun acc i => Context.minimum acc (g i)) b) =
      if (!(b == b) || l.any fun i => !(g i == g i)) then !(a == a)
      else ((!decide (b < a) && l.all fun i => !decide (g i < a)) &&
        (a == b || l.any fun i => a == g i)) :=
  extremumOrder_float32.isExtremumTie_foldl_minimum a b g l

/-- The native binary32 instance of `ExtremumOrder.isExtremumTie_scatterMax`, a program
rewrite of the `scatter (.reduce .max includeSelf)` backward sites. -/
theorem isExtremumTie_scatterMax_float32 {n : Nat} {includeSelf : Bool} (a b : Float32)
    (p : Fin n → Prop) [DecidablePred p] (g : Fin n → Float32) :
    scatter_tie% .max (List.finRange n) (a < b) (a < g i) :=
  extremumOrder_float32.isExtremumTie_scatterMax (fun _ => rfl) a b p g _
    (List.nodup_finRange n)

/-- The native binary32 instance of `ExtremumOrder.isExtremumTie_scatterMin`, a program
rewrite of the `scatter (.reduce .min includeSelf)` backward sites. -/
theorem isExtremumTie_scatterMin_float32 {n : Nat} {includeSelf : Bool} (a b : Float32)
    (p : Fin n → Prop) [DecidablePred p] (g : Fin n → Float32) :
    scatter_tie% .min (List.finRange n) (b < a) (g i < a) :=
  extremumOrder_float32.isExtremumTie_scatterMin (fun _ => rfl) a b p g _
    (List.nodup_finRange n)

end Ties

/-- A finite word of an IEEE format satisfies Lean's canonical-NaN invariant. -/
theorem isModelCanonical_of_isFinite {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {m : Model fmt} (hm : Model.isFinite m = true) : Model.IsModelCanonical m := by
  refine ⟨fun hexp hmant => absurd ((Model.isFinite_toModel hfmt m).trans hm) ?_⟩
  unfold Model.toModel UnpackedFloat.unpack
  simp [hexp, hmant, UnpackedFloat.isFinite]

/-- The import of the native binary32 value of a finite model word is the word. -/
theorem toModel_ofFloat32_hostOfModel {m : Model FloatFormat.binary32}
    (hm : Model.isFinite m = true) :
    toModel (ofFloat32 (HostFloat.ofModel m : Float32) : Binary32) = m :=
  Model.canonicalizeModel_eq_self m (isModelCanonical_of_isFinite (by decide) hm)

/-- A map that commutes with the remainder, the zero and sign tests, and the corrected sum of
the remainder takes C's `fmod` schedule to C's `fmod` schedule. -/
theorem fmodSchedule_map {α β : Type} [Add α] [Add β] (f : α → β) {remainderα : α → α → α}
    {isZeroα signBitα : α → Bool} {copysignα : α → α → α} {remainderβ : β → β → β}
    {isZeroβ signBitβ : β → Bool} {copysignβ : β → β → β} (a b : α)
    (hr : f (remainderα a b) = remainderβ (f a) (f b))
    (hz : isZeroα (remainderα a b) = isZeroβ (remainderβ (f a) (f b)))
    (hs : signBitα (remainderα a b) = signBitβ (remainderβ (f a) (f b)))
    (hsa : signBitα a = signBitβ (f a))
    (hadd : f (remainderα a b + copysignα b a) = remainderβ (f a) (f b) + copysignβ (f b) (f a)) :
    f (fmodSchedule remainderα isZeroα signBitα copysignα a b) =
      fmodSchedule remainderβ isZeroβ signBitβ copysignβ (f a) (f b) := by
  unfold fmodSchedule
  dsimp only
  rw [hz, hs, hsa]
  by_cases h : (!isZeroβ (remainderβ (f a) (f b)) &&
      signBitβ (remainderβ (f a) (f b)) != signBitβ (f a)) = true
  · simp only [h, ↓reduceIte]; exact hadd
  · simp only [h, Bool.false_eq_true, ↓reduceIte]; exact hr

/-- The import of a native binary32 `fmod` of finite imports with a nonzero divisor is the
configured `fmod` of the imports. -/
theorem ofFloat32_fmod {x y : Float32} (hx : isFinite (ofFloat32 x : Binary32) = true)
    (hy : isFinite (ofFloat32 y : Binary32) = true)
    (hy0 : ExecFloat.Binary.isZero (ofFloat32 y : Binary32) = false) :
    (ofFloat32 (Rounding.fmod x y) : Binary32) =
      Rounding.fmod (ofFloat32 x : Binary32) (ofFloat32 y) := by
  have hrfin := isFinite_remainder (by decide) hx hy hy0
  have hr : (ofFloat32 (HostFloat.remainder x y) : Binary32) =
      ExecFloat.Binary.remainder (ofFloat32 x : Binary32) (ofFloat32 y) := by
    apply Configured.Family.toModel_injective
    change toModel (ofFloat32 (HostFloat.ofModel (Model.remainder (HostFloat.toModel x)
      (HostFloat.toModel y)) : Float32) : Binary32) =
        toModel (ExecFloat.Binary.remainder (ofFloat32 x : Binary32) (ofFloat32 y))
    unfold isFinite at hrfin
    rw [ExecFloat.Binary.toModel_remainder] at hrfin ⊢
    exact toModel_ofFloat32_hostOfModel hrfin
  have hc : (ofFloat32 (HostFloat.copysign y x) : Binary32) =
      ExecFloat.Binary.copySign (ofFloat32 y : Binary32) (ofFloat32 x) := by
    apply Configured.Family.toModel_injective
    rw [HostFloat.copysign_eq]
    change toModel (ofFloat32 (HostFloat.ofModel (Model.copySign (HostFloat.toModel y)
      (HostFloat.toModel x)) : Float32) : Binary32) =
        toModel (ExecFloat.Binary.copySign (ofFloat32 y : Binary32) (ofFloat32 x))
    rw [ExecFloat.Binary.toModel_copySign]
    exact toModel_ofFloat32_hostOfModel (by rw [Model.isFinite_copySign]; exact hy)
  have hbeq : (HostFloat.remainder x y == 0) = ExecFloat.Binary.isZero
      (ExecFloat.Binary.remainder (ofFloat32 x : Binary32) (ofFloat32 y)) := by
    rw [beq_eq_decide_toReal_eq_ofFloat32 (hr ▸ hrfin)
      (by rw [ofFloat32_zero]; exact ExecFloat.Binary.isFinite_zero), hr, ofFloat32_zero,
      ExecFloat.Binary.toReal_zero]
    exact Bool.eq_iff_iff.mpr (by
      simpa using (ExecFloat.Binary.isZero_eq_true_iff_toReal_eq_zero hrfin).symm)
  have hsign : ∀ a : Float32,
      HostFloat.signBit a = ExecFloat.Binary.signBit (ofFloat32 a : Binary32) :=
    fun a => (HostFloat.signBit_eq a).trans rfl
  have hrf : (HostFloat.remainder x y).isFinite = true :=
    (ExecFloat.Binary.isFinite_ofFloat32 _).symm.trans (hr ▸ hrfin)
  have hcf : (HostFloat.copysign y x).isFinite = true :=
    (ExecFloat.Binary.isFinite_ofFloat32 _).symm.trans (by
      rw [hc]; unfold isFinite; rw [ExecFloat.Binary.toModel_copySign, Model.isFinite_copySign]
      exact hy)
  change (ofFloat32 (fmodSchedule HostFloat.remainder (· == 0) HostFloat.signBit
      HostFloat.copysign x y) : Binary32) = fmodSchedule (ExecFloat.Binary.remainder · ·)
    ExecFloat.Binary.isZero ExecFloat.Binary.signBit ExecFloat.Binary.copySign (ofFloat32 x)
      (ofFloat32 y)
  refine fmodSchedule_map (fun a => (ofFloat32 a : Binary32)) x y hr hbeq ?_ (hsign x) ?_
  · rw [hsign, hr]
  · rw [ExecFloat.Binary.ofFloat32_add_of_isFinite _ _ hrf hcf, hr, hc]

/-- The import of a native binary32 `fmod` of finite imports with a nonzero divisor has the real
value of the configured `fmod` of the imports. -/
@[roundoff_rule] theorem toReal_ofFloat32_fmod {x y : Float32}
    (hx : isFinite (ofFloat32 x : Binary32) = true)
    (hy : isFinite (ofFloat32 y : Binary32) = true)
    (hy0 : ExecFloat.Binary.isZero (ofFloat32 y : Binary32) = false) :
    toReal (ofFloat32 (Rounding.fmod x y) : Binary32) =
      toReal (Rounding.fmod (ofFloat32 x : Binary32) (ofFloat32 y)) := by
  rw [ofFloat32_fmod hx hy hy0]

/-- The import of a native binary32 `fmod` of finite imports with a nonzero divisor is finite. -/
@[roundoff_rule] theorem isFinite_ofFloat32_fmod {x y : Float32}
    (hx : isFinite (ofFloat32 x : Binary32) = true)
    (hy : isFinite (ofFloat32 y : Binary32) = true)
    (hy0 : ExecFloat.Binary.isZero (ofFloat32 y : Binary32) = false) :
    isFinite (ofFloat32 (Rounding.fmod x y) : Binary32) = true := by
  rw [ofFloat32_fmod hx hy hy0]; exact isFinite_fmod (by decide) hx hy hy0

section FmaModel

open Model (modelSign modelSignBit roundDyadic ieeeRoundDyadic addDyadic ofModel)
open Float.Model.UnpackedFloat (Sign)

/-- FloatLib's rounding of a signed natural magnitude is Lean's normalization of the signed
integer. -/
private theorem round_natAbs_eq_normalize (spec : Float.Model.Format)
    (mantissa exponent : Int) :
    UnpackedFloat.round spec (modelSign (mantissa < 0)) mantissa.natAbs exponent =
      UnpackedFloat.normalize spec mantissa exponent .positive := by
  unfold UnpackedFloat.normalize
  split <;> rename_i hcompare
  · have hnegative := Int.compare_eq_lt.mp hcompare
    have habs : mantissa.natAbs = (-mantissa).toNat := by omega
    simp [modelSign, hnegative, habs]
  · have hzero := Int.compare_eq_eq.mp hcompare
    subst mantissa
    simp [modelSign]
  · have hpositive := Int.compare_eq_gt.mp hcompare
    have habs : mantissa.natAbs = mantissa.toNat := by omega
    simp [modelSign, not_lt.mpr hpositive.le, habs]

/-- FloatLib's rounding of a sum of two positive magnitudes at one exponent is Lean's
normalization of the signed sum. -/
private theorem round_addFields_eq_normalize
    (fmt : FloatFormat) (hfmt : fmt.isIEEE = true)
    (sign₁ sign₂ : Bool) (mantissa₁ mantissa₂ : Nat) (exponent : Int)
    (hmantissa₁ : 0 < mantissa₁) (hmantissa₂ : 0 < mantissa₂) :
    roundDyadic fmt
        (FloatLib.Numerics.Dyadic.addFields
          sign₁ mantissa₁ exponent sign₂ mantissa₂ exponent) =
      ofModel fmt
        (UnpackedFloat.normalize (FloatFormat.toModel fmt)
          ((modelSign sign₁).apply mantissa₁ + (modelSign sign₂).apply mantissa₂)
          exponent .positive) := by
  unfold FloatLib.Numerics.Dyadic.addFields
  simp only [beq_iff_eq, hmantissa₁.ne', hmantissa₂.ne', ite_false,
    le_refl, ite_true, sub_self, Int.toNat_zero]
  cases sign₁ <;> cases sign₂ <;>
    simp only [Bool.false_eq_true, eq_self, ite_false, ite_true,
      Model.modelSign_false, Model.modelSign_true, Sign.apply]
  all_goals
    split_ifs with hzero
    · simp only [roundDyadic, hfmt, ite_true, ieeeRoundDyadic,
        Bool.false_and, Bool.true_and, Model.modelSign_false, Model.modelSign_true,
        Model.round_exact_zero]
      first
        | (simp_all only [Int.ofNat_eq_natCast, Nat.shiftLeft_eq', Nat.shiftLeft_zero,
            UnpackedFloat.normalize, Std.compare_self]; done)
        | (simp_all only [Int.ofNat_eq_natCast, Nat.shiftLeft_eq', Nat.shiftLeft_zero,
            UnpackedFloat.normalize, Std.compare_self]; omega)
    · simp only [roundDyadic, hfmt, ite_true, ieeeRoundDyadic]
      rw [← round_natAbs_eq_normalize]
      rfl

/-- FloatLib's rounded sum of two nonzero dyadics is Lean's unpacked sum of the finite values with
their fields, packed. FloatLib proves this privately for the fields of format words; a product of
two words' mantissas is not one. -/
theorem round_addDyadic_eq_ofModel_add_finite
    (fmt : FloatFormat) (hfmt : fmt.isIEEE = true)
    (sign₁ sign₂ : Sign) (mantissa₁ mantissa₂ : Nat) (exponent₁ exponent₂ : Int)
    (hmantissa₁ : 0 < mantissa₁) (hmantissa₂ : 0 < mantissa₂) :
    roundDyadic fmt
        (addDyadic
          ⟨modelSignBit sign₁, mantissa₁, exponent₁⟩
          ⟨modelSignBit sign₂, mantissa₂, exponent₂⟩) =
      ofModel fmt
        (UnpackedFloat.add (FloatFormat.toModel fmt)
          (.finite sign₁ mantissa₁ exponent₁ hmantissa₁)
          (.finite sign₂ mantissa₂ exponent₂ hmantissa₂)) := by
  have hsign (sign : Sign) : modelSign (modelSignBit sign) = sign := by
    cases sign <;> rfl
  by_cases hexponents : exponent₁ ≤ exponent₂
  · rw [addDyadic, FloatLib.Numerics.Dyadic.add_align_right_to_left_exponent
      _ _ _ _ _ _ hmantissa₁.ne' hexponents]
    have hshifted : 0 < mantissa₂ <<< (exponent₂ - exponent₁).toNat :=
      Nat.shiftLeft_pos_iff.mpr hmantissa₂
    simpa only [FloatLib.Numerics.Dyadic.add, UnpackedFloat.add,
      min_eq_left hexponents, UnpackedFloat.decreaseExponent,
      sub_self, Int.toNat_zero, Nat.shiftLeft_eq', Nat.shiftLeft_zero, hsign] using
      round_addFields_eq_normalize fmt hfmt (modelSignBit sign₁) (modelSignBit sign₂)
        mantissa₁ (mantissa₂ <<< (exponent₂ - exponent₁).toNat) exponent₁
        hmantissa₁ hshifted
  · have hlt : exponent₂ < exponent₁ := lt_of_not_ge hexponents
    rw [addDyadic, FloatLib.Numerics.Dyadic.add_align_left_to_right_exponent
      _ _ _ _ _ _ hmantissa₂.ne' hlt]
    have hshifted : 0 < mantissa₁ <<< (exponent₁ - exponent₂).toNat :=
      Nat.shiftLeft_pos_iff.mpr hmantissa₁
    simpa only [FloatLib.Numerics.Dyadic.add, UnpackedFloat.add,
      min_eq_right hlt.le, UnpackedFloat.decreaseExponent,
      sub_self, Int.toNat_zero, Nat.shiftLeft_eq', Nat.shiftLeft_zero, hsign] using
      round_addFields_eq_normalize fmt hfmt (modelSignBit sign₁) (modelSignBit sign₂)
        (mantissa₁ <<< (exponent₁ - exponent₂).toNat) mantissa₂ exponent₂
        hshifted hmantissa₂

/-- FloatLib's rounding of the dyadic of a word is the word packed back from its unpacked model. -/
private theorem round_decoded_eq_ofModel {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (x : Model fmt) {d : FloatLib.Numerics.Dyadic} (hd : Model.toDyadic? x = some d) :
    roundDyadic fmt d = ofModel fmt (Model.toModel x) := by
  have hcanonical : Model.IsModelCanonical x := by
    constructor
    intro he hm
    have hnan : Model.toModel x = .notANumber := by
      simp only [Model.toModel, UnpackedFloat.unpack, he, hm, ite_true, ite_false]
    rw [Model.toDyadic?_ieee_eq_model fmt hfmt x, hnan] at hd
    cases hd
  change Model.Internal.Directed.roundDyadic fmt .nearest d = Model.canonicalizeModel x
  rw [Model.Internal.Directed.roundDyadic_toDyadic? hfmt .nearest hd,
    Model.canonicalizeModel_eq_self x hcanonical]

/-- For finite operands of an IEEE format, signed zeros included, FloatLib's fused multiply-add
gives the word that Lean's unpacked model gets by its fused multiply-add and packing: both add the
exact product to the addend and round once. The result may be zero or infinite. -/
theorem fma_eq_ofModel_fma_of_isFinite {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (x y z : Model fmt) (hx : (Model.toModel x).isFinite = true)
    (hy : (Model.toModel y).isFinite = true) (hz : (Model.toModel z).isFinite = true) :
    Model.Spec.fma x y z =
      ofModel fmt (UnpackedFloat.fma (FloatFormat.toModel fmt) (Model.toModel x)
        (Model.toModel y) (Model.toModel z)) := by
  have hfx := (Model.isFinite_toModel hfmt x).symm.trans hx
  have hfy := (Model.isFinite_toModel hfmt y).symm.trans hy
  have hfz := (Model.isFinite_toModel hfmt z).symm.trans hz
  have hnan : Model.chooseNaN3 x y z = none :=
    (Model.chooseNaN3_eq_none_iff x y z).mpr ⟨Model.isNaN_eq_false_of_isFinite_eq_true x hfx,
      Model.isNaN_eq_false_of_isFinite_eq_true y hfy,
      Model.isNaN_eq_false_of_isFinite_eq_true z hfz⟩
  have hxle := @Model.le_targetExponent_totalExponent_of_toModel_eq_finite fmt x
  have hyle := @Model.le_targetExponent_totalExponent_of_toModel_eq_finite fmt y
  have hsign (sign : Sign) : modelSign (modelSignBit sign) = sign := by
    cases sign <;> rfl
  have hxor (s₁ s₂ : Sign) :
      Bool.xor (modelSignBit s₁) (modelSignBit s₂) = modelSignBit (s₁ * s₂) := by
    cases s₁ <;> cases s₂ <;> rfl
  have hnp : Sign.negative * Sign.positive = .negative := rfl
  have hpn : Sign.positive * Sign.negative = .negative := rfl
  have hdz (sign : Sign) (mantissa : Nat) (exponent : Int) (hmantissa : 0 < mantissa)
      (hzmodel : Model.toModel z = .finite sign mantissa exponent hmantissa) :
      roundDyadic fmt ⟨modelSignBit sign, mantissa, exponent⟩ =
        ofModel fmt (.finite sign mantissa exponent hmantissa) := by
    have hd : Model.toDyadic? z = some ⟨modelSignBit sign, mantissa, exponent⟩ := by
      rw [Model.toDyadic?_ieee_eq_model fmt hfmt z, hzmodel]; rfl
    rw [← hzmodel]
    exact round_decoded_eq_ofModel hfmt z hd
  simp only [Model.Spec.fma, hnan, Model.isInfinite_eq_false_of_isFinite_eq_true x hfx,
    Model.isInfinite_eq_false_of_isFinite_eq_true y hfy,
    Model.isInfinite_eq_false_of_isFinite_eq_true z hfz, Bool.false_or, Bool.false_eq_true,
    ite_false, Model.toDyadic?_ieee_eq_model fmt hfmt x, Model.toDyadic?_ieee_eq_model fmt hfmt y,
    Model.toDyadic?_ieee_eq_model fmt hfmt z]
  cases hxmodel : Model.toModel x <;> cases hymodel : Model.toModel y <;>
    cases hzmodel : Model.toModel z <;>
    simp only [hxmodel, hymodel, hzmodel, UnpackedFloat.isFinite, Bool.false_eq_true] at hx hy hz
  case zero.zero.zero s₁ s₂ s₃ =>
    cases s₁ <;> cases s₂ <;> cases s₃ <;>
      simp [Model.unpackedToDyadic?, addDyadic, roundDyadic, hfmt, ieeeRoundDyadic,
        UnpackedFloat.fma, modelSignBit, modelSign, hnp, hpn]
  case zero.finite.zero s₁ s₂ m₂ e₂ hm₂ s₃ =>
    cases s₁ <;> cases s₂ <;> cases s₃ <;>
      simp [Model.unpackedToDyadic?, addDyadic, roundDyadic, hfmt, ieeeRoundDyadic,
        UnpackedFloat.fma, modelSignBit, modelSign, hnp, hpn]
  case finite.zero.zero s₁ m₁ e₁ hm₁ s₂ s₃ =>
    cases s₁ <;> cases s₂ <;> cases s₃ <;>
      simp [Model.unpackedToDyadic?, addDyadic, roundDyadic, hfmt, ieeeRoundDyadic,
        UnpackedFloat.fma, modelSignBit, modelSign, hnp, hpn]
  case zero.zero.finite s₁ s₂ s₃ m₃ e₃ hm₃ =>
    simp only [Model.unpackedToDyadic?, addDyadic, UnpackedFloat.fma]
    rw [FloatLib.Numerics.Dyadic.add_of_left_significand_eq_zero _ _ (by simp)]
    simpa only [hm₃.ne', ite_false] using hdz s₃ m₃ e₃ hm₃ hzmodel
  case zero.finite.finite s₁ s₂ m₂ e₂ hm₂ s₃ m₃ e₃ hm₃ =>
    simp only [Model.unpackedToDyadic?, addDyadic, UnpackedFloat.fma]
    rw [FloatLib.Numerics.Dyadic.add_of_left_significand_eq_zero _ _ (by simp)]
    simpa only [hm₃.ne', ite_false] using hdz s₃ m₃ e₃ hm₃ hzmodel
  case finite.zero.finite s₁ m₁ e₁ hm₁ s₂ s₃ m₃ e₃ hm₃ =>
    simp only [Model.unpackedToDyadic?, addDyadic, UnpackedFloat.fma]
    rw [FloatLib.Numerics.Dyadic.add_of_left_significand_eq_zero _ _ (by simp)]
    simpa only [hm₃.ne', ite_false] using hdz s₃ m₃ e₃ hm₃ hzmodel
  case finite.finite.zero s₁ m₁ e₁ hm₁ s₂ m₂ e₂ hm₂ s₃ =>
    simp only [Model.unpackedToDyadic?, addDyadic, UnpackedFloat.fma]
    rw [FloatLib.Numerics.Dyadic.add_of_right_significand_eq_zero _ _ rfl]
    simp only [(Nat.mul_pos hm₁ hm₂).ne', ite_false, roundDyadic, hfmt, ite_true,
      ieeeRoundDyadic, hxor, hsign]
    rw [Model.roundWithAccuracy_exact_eq_round_of_le_targetExponent _ _ _ _
      (Model.add_le_targetExponent_totalExponent_mul _ hm₁ hm₂ (hxle hxmodel) (hyle hymodel))]
  case finite.finite.finite s₁ m₁ e₁ hm₁ s₂ m₂ e₂ hm₂ s₃ m₃ e₃ hm₃ =>
    simp only [Model.unpackedToDyadic?, hxor]
    exact round_addDyadic_eq_ofModel_add_finite fmt hfmt (s₁ * s₂) s₃ (m₁ * m₂) m₃ (e₁ + e₂)
      e₃ (Nat.mul_pos hm₁ hm₂) hm₃

end FmaModel

/-- The import of a native binary32 fused multiply-add of finite imports is FloatLib's fused
multiply-add of the imports' words. -/
theorem toModel_ofFloat32_fma {x y z : Float32} (hx : isFinite (ofFloat32 x : Binary32) = true)
    (hy : isFinite (ofFloat32 y : Binary32) = true)
    (hz : isFinite (ofFloat32 z : Binary32) = true) :
    toModel (ofFloat32 (Float32.fma x y z) : Binary32) =
      Model.Spec.fma (toModel (ofFloat32 x : Binary32)) (toModel (ofFloat32 y : Binary32))
        (toModel (ofFloat32 z : Binary32)) := by
  rw [ExecFloat.Binary.toModel_ofFloat32, ExecFloat.Binary.toModel_ofFloat32,
    ExecFloat.Binary.toModel_ofFloat32, ExecFloat.Binary.toModel_ofFloat32]
  change Model.ofFloat32Model (Float32.Model.fma x.toModel y.toModel z.toModel) = _
  rw [Float32.Model.fma, Model.ofFloat32Model_pack]
  have h := fma_eq_ofModel_fma_of_isFinite (fmt := FloatFormat.binary32) (by decide)
    (Model.ofFloat32Model x.toModel) (Model.ofFloat32Model y.toModel)
    (Model.ofFloat32Model z.toModel)
    (ExecFloat.Binary.isFinite_toModel_ofFloat32Model
      ((ExecFloat.Binary.isFinite_ofFloat32 x).symm.trans hx))
    (ExecFloat.Binary.isFinite_toModel_ofFloat32Model
      ((ExecFloat.Binary.isFinite_ofFloat32 y).symm.trans hy))
    (ExecFloat.Binary.isFinite_toModel_ofFloat32Model
      ((ExecFloat.Binary.isFinite_ofFloat32 z).symm.trans hz))
  rw [Model.toModel_ofFloat32Model, Model.toModel_ofFloat32Model,
    Model.toModel_ofFloat32Model] at h
  exact h.symm

/-- The import of a native binary32 fused multiply-add of finite imports is the configured fused
multiply-add of the imports. -/
theorem ofFloat32_fma {x y z : Float32} (hx : isFinite (ofFloat32 x : Binary32) = true)
    (hy : isFinite (ofFloat32 y : Binary32) = true)
    (hz : isFinite (ofFloat32 z : Binary32) = true) :
    (ofFloat32 (Float32.fma x y z) : Binary32) =
      Configured.Spec.fma (ofFloat32 x : Binary32) (ofFloat32 y) (ofFloat32 z) := by
  rw [configuredSpecFma_eq_fma]
  apply Configured.Family.toModel_injective
  change toModel (ofFloat32 (Float32.fma x y z) : Binary32) =
    toModel (FMA.fma (ofFloat32 x : Binary32) (ofFloat32 y) (ofFloat32 z))
  rw [toModel_ofFloat32_fma hx hy hz, ConfiguredBinary.toModel_fma]

/-- The import of a native binary32 fused multiply-add of finite imports has the real value of
the configured fused multiply-add of the imports. -/
@[roundoff_rule] theorem toReal_ofFloat32_fma {x y z : Float32}
    (hx : isFinite (ofFloat32 x : Binary32) = true)
    (hy : isFinite (ofFloat32 y : Binary32) = true)
    (hz : isFinite (ofFloat32 z : Binary32) = true) :
    toReal (ofFloat32 (Float32.fma x y z) : Binary32) =
      toReal (Configured.Spec.fma (ofFloat32 x : Binary32) (ofFloat32 y) (ofFloat32 z)) := by
  rw [ofFloat32_fma hx hy hz]

/-- The import of a native binary32 fused multiply-add of finite imports is finite when the
configured fused multiply-add of the imports is. -/
@[roundoff_rule] theorem isFinite_ofFloat32_fma {x y z : Float32}
    (hx : isFinite (ofFloat32 x : Binary32) = true)
    (hy : isFinite (ofFloat32 y : Binary32) = true)
    (hz : isFinite (ofFloat32 z : Binary32) = true)
    (hresult : isFinite (Configured.Spec.fma (ofFloat32 x : Binary32) (ofFloat32 y)
      (ofFloat32 z)) = true) :
    isFinite (ofFloat32 (Float32.fma x y z) : Binary32) = true := by
  rw [ofFloat32_fma hx hy hz]; exact hresult

/-- Over every IEEE format whose largest finite value is at least `2 ^ p`, for the precision
`p = fracWidth + 1`, a natural of magnitude at most `2 ^ p` converts exactly and finitely. -/
theorem ofRat_natCast_exact {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (hmax : (2 : ℝ) ^ (fmt.fracWidth + 1) ≤ Model.toReal (Model.posMaxFinite fmt))
    {n : ℕ} (hn : n ≤ 2 ^ (fmt.fracWidth + 1)) :
    Model.isFinite (Model.ofRat fmt (n : ℚ)) = true ∧
      Model.toReal (Model.ofRat fmt (n : ℚ)) = n := by
  have hn' : (n : ℝ) ≤ 2 ^ (fmt.fracWidth + 1) := by exact_mod_cast hn
  have hfin : Model.isFinite (Model.ofRat fmt (n : ℚ)) = true :=
    Model.isFinite_ofRat _ hfmt (by
      rw [Rat.cast_natCast, abs_of_nonneg (Nat.cast_nonneg n)]; exact hn'.trans hmax)
  refine ⟨hfin, ?_⟩
  rw [Model.toReal_ofRat_eq_roundAt _ hfmt hfin, Rat.cast_natCast]
  have h := Model.roundAt_intCast_of_abs_le fmt (n := (n : ℤ))
    (by rw [Int.cast_natCast, abs_of_nonneg (Nat.cast_nonneg n)]; exact hn')
  simpa using h

/-- Over every IEEE format whose largest finite value is at least `2 ^ p`, for the precision
`p = fracWidth + 1`, a finite value divided by a nonzero natural of magnitude at most `2 ^ p`
converted to the format is finite and rounds the exact quotient once. -/
theorem div_ofRat_count {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (hmax : (2 : ℝ) ^ (fmt.fracWidth + 1) ≤ Model.toReal (Model.posMaxFinite fmt))
    {x : Model fmt} (hx : Model.isFinite x = true) {d : ℕ} (hd : d ≤ 2 ^ (fmt.fracWidth + 1))
    (hd0 : d ≠ 0) :
    Model.isFinite (Model.div x (Model.ofRat fmt (d : ℚ))) = true ∧
      Model.toReal (Model.div x (Model.ofRat fmt (d : ℚ))) =
        Model.roundAt fmt (Model.toReal x / d) := by
  obtain ⟨hfd, hrd⟩ := ofRat_natCast_exact hfmt hmax hd
  have hd1 : (1 : ℝ) ≤ d := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr hd0
  have hzero : Model.isZero (Model.ofRat fmt (d : ℚ)) = false := by
    cases h : Model.isZero (Model.ofRat fmt (d : ℚ)) with
    | false => rfl
    | true =>
      have := Model.toReal_eq_zero_of_isZero _ h
      rw [hrd] at this
      linarith
  have hbound : |Model.toReal x / Model.toReal (Model.ofRat fmt (d : ℚ))| ≤
      Model.toReal (Model.posMaxFinite fmt) := by
    rw [hrd, abs_div, Nat.abs_cast]
    exact (div_le_self (abs_nonneg _) hd1).trans
      (Model.abs_toReal_le_posMaxFinite_of_isFinite _ hx)
  refine ⟨Model.isFinite_div_of_abs_div_le_posMaxFinite _ _ hfmt hx hfd hzero hbound, ?_⟩
  rw [Model.toReal_div_eq_roundAt_of_abs_div_le_posMaxFinite _ _ hfmt hx hfd hzero hbound, hrd]

/-- `div_ofRat_count` at a numerator converted exactly: the quotient of two naturals of magnitude
at most `2 ^ p` with a nonzero divisor is finite and rounds the exact quotient once. -/
theorem div_ofRat_natCast {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (hmax : (2 : ℝ) ^ (fmt.fracWidth + 1) ≤ Model.toReal (Model.posMaxFinite fmt))
    {a d : ℕ} (ha : a ≤ 2 ^ (fmt.fracWidth + 1)) (hd : d ≤ 2 ^ (fmt.fracWidth + 1))
    (hd0 : d ≠ 0) :
    Model.isFinite (Model.div (Model.ofRat fmt (a : ℚ)) (Model.ofRat fmt (d : ℚ))) = true ∧
      Model.toReal (Model.div (Model.ofRat fmt (a : ℚ)) (Model.ofRat fmt (d : ℚ))) =
        Model.roundAt fmt ((a : ℝ) / d) := by
  obtain ⟨hfa, hra⟩ := ofRat_natCast_exact hfmt hmax ha
  rw [← hra]
  exact div_ofRat_count hfmt hmax hfa hd hd0

/-- The largest finite binary32 value is at least `2 ^ 24`. -/
theorem two_pow_precision_le_posMaxFinite_binary32 :
    (2 : ℝ) ^ (FloatFormat.binary32.fracWidth + 1) ≤
      Model.toReal (Model.posMaxFinite FloatFormat.binary32) := by
  rw [Model.toReal_posMaxFinite]
  have hexp : FloatFormat.binary32.maxFiniteExpField = 254 := by decide
  have hmask : FloatFormat.binary32.fracMaskNat = 8388607 := by decide
  have hfrac : FloatFormat.binary32.fracWidth = 23 := rfl
  have hbias : FloatFormat.binary32.exponentBias = 127 := rfl
  have henc : FloatFormat.binary32.encoding = FloatFormat.Encoding.ieee := rfl
  norm_num [hfrac, hbias, henc, Model.bpow, FloatFormat.maxNormalExponent,
    FloatFormat.maxFiniteFracField, Model.pow2_eq_two_pow, hexp, hmask, Formats.Flocq.bpow,
    FloatLib.Numerics.binaryRadix, FloatLib.Numerics.Radix.toReal]

/-- The largest finite binary64 value is at least `2 ^ 53`. -/
theorem two_pow_precision_le_posMaxFinite_binary64 :
    (2 : ℝ) ^ (FloatFormat.binary64.fracWidth + 1) ≤
      Model.toReal (Model.posMaxFinite FloatFormat.binary64) := by
  rw [Model.toReal_posMaxFinite]
  have hexp : FloatFormat.binary64.maxFiniteExpField = 2046 := by decide
  have hmask : FloatFormat.binary64.fracMaskNat = 4503599627370495 := by decide
  have hfrac : FloatFormat.binary64.fracWidth = 52 := rfl
  have hbias : FloatFormat.binary64.exponentBias = 1023 := rfl
  have henc : FloatFormat.binary64.encoding = FloatFormat.Encoding.ieee := rfl
  norm_num [hfrac, hbias, henc, Model.bpow, FloatFormat.maxNormalExponent,
    FloatFormat.maxFiniteFracField, Model.pow2_eq_two_pow, hexp, hmask, Formats.Flocq.bpow,
    FloatLib.Numerics.binaryRadix, FloatLib.Numerics.Radix.toReal]
  have h : (2 : ℝ) ≤ 2 ^ 971 :=
    (pow_one (2 : ℝ)).symm.le.trans (pow_le_pow_right₀ (by norm_num) (by norm_num))
  exact le_trans (by norm_num) (mul_le_mul_of_nonneg_left h (by norm_num))

/-- Over every IEEE format whose largest finite value is at least `2 ^ p`, for the precision
`p = fracWidth + 1`, a rational whose numerator and denominator have magnitude at most `2 ^ p`
converts as the quotient of the two converted, negated for a negative rational: the word
`HostFloat.ofRat` computes for such a rational has the real value and the finiteness of the
conversion of the rational. -/
theorem ofRat_eq_quotient {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (hmax : (2 : ℝ) ^ (fmt.fracWidth + 1) ≤ Model.toReal (Model.posMaxFinite fmt)) {q : ℚ}
    (ha : q.num.natAbs ≤ 2 ^ (fmt.fracWidth + 1)) (hd : q.den ≤ 2 ^ (fmt.fracWidth + 1))
    {word : Model fmt}
    (hword : word = if q.num < 0 then Model.canonicalizeModel (Model.neg
        (Model.div (Model.ofRat fmt (q.num.natAbs : ℚ)) (Model.ofRat fmt (q.den : ℚ))))
      else Model.div (Model.ofRat fmt (q.num.natAbs : ℚ)) (Model.ofRat fmt (q.den : ℚ))) :
    Model.isFinite word = Model.isFinite (Model.ofRat fmt q) ∧
      Model.toReal word = Model.toReal (Model.ofRat fmt q) := by
  obtain ⟨hfin, hdiv⟩ := div_ofRat_natCast hfmt hmax ha hd q.den_nz
  have hq : (q : ℝ) = (if q.num < 0 then -1 else 1) * ((q.num.natAbs : ℝ) / q.den) := by
    rw [Rat.cast_def, Nat.cast_natAbs, Int.cast_abs]
    split_ifs with h
    · rw [abs_of_neg (by exact_mod_cast h)]; ring
    · rw [abs_of_nonneg (by exact_mod_cast not_lt.mp h)]; ring
  have habs : |(q : ℝ)| ≤ 2 ^ (fmt.fracWidth + 1) := by
    have hden : (1 : ℝ) ≤ q.den := by exact_mod_cast q.pos
    have hle : (q.num.natAbs : ℝ) / q.den ≤ 2 ^ (fmt.fracWidth + 1) :=
      (div_le_self (Nat.cast_nonneg _) hden).trans (by exact_mod_cast ha)
    rw [hq, abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ (q.num.natAbs : ℝ) / q.den)]
    split_ifs <;> simpa using hle
  have hfq : Model.isFinite (Model.ofRat fmt q) = true :=
    Model.isFinite_ofRat _ hfmt (habs.trans hmax)
  rw [Model.toReal_ofRat_eq_roundAt _ hfmt hfq, hfq, hword, hq]
  by_cases hnegative : q.num < 0
  · rw [ite_eq_left hnegative, ite_eq_left hnegative, Model.isFinite_canonicalizeModel hfmt,
      Model.toReal_canonicalizeModel hfmt, Model.isFinite_neg, Model.toReal_neg _ hfin, hfin, hdiv,
      neg_one_mul, Model.roundAt_neg]
    exact ⟨rfl, rfl⟩
  · rw [ite_eq_right hnegative, ite_eq_right hnegative, hfin, hdiv, one_mul]
    exact ⟨rfl, rfl⟩

with_float_twin
/-- `HostFloat.ofRat` at binary32 imports as the configured conversion of the rational. -/
theorem ofFloat32_hostOfRat (q : ℚ) :
    isFinite (ofFloat32 (HostFloat.ofRat q : Float32) : Binary32) =
        isFinite (ofRat q : Binary32) ∧
      toReal (ofFloat32 (HostFloat.ofRat q : Float32) : Binary32) =
        toReal (ofRat q : Binary32) := by
  unfold isFinite toReal
  rw [ExecFloat.Binary.toModel_ofRat]
  unfold HostFloat.ofRat
  dsimp only
  split
  · rename_i hsmall
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hsmall
    obtain ⟨ha, hd⟩ := hsmall
    replace ha : q.num.natAbs ≤ 2 ^ (FloatFormat.binary32.fracWidth + 1) := ha
    replace hd : q.den ≤ 2 ^ (FloatFormat.binary32.fracWidth + 1) := hd
    have hmax := two_pow_precision_le_posMaxFinite_binary32
    have hnative : ∀ n : ℕ, Model.isFinite (Model.ofRat FloatFormat.binary32 (n : ℚ)) = true →
        (Float32.ofNat n).isFinite = true := fun n h => by
      rw [← ExecFloat.Binary.isFinite_ofFloat32]
      unfold isFinite
      rw [ExecFloat.Binary.ofFloat32_ofNat, ExecFloat.Binary.toModel_ofRat]
      exact h
    have hquot : toModel (ofFloat32 ((q.num.natAbs : Float32) / (q.den : Float32)) : Binary32) =
        Model.div (toModel (ofRat (q.num.natAbs : ℚ) : Binary32))
          (toModel (ofRat (q.den : ℚ) : Binary32)) := by
      change toModel (ofFloat32 (Float32.ofNat q.num.natAbs / Float32.ofNat q.den) : Binary32) = _
      rw [ExecFloat.Binary.toModel_ofFloat32_div_of_isFinite _ _
        (hnative _ (ofRat_natCast_exact (by decide) hmax ha).1)
        (hnative _ (ofRat_natCast_exact (by decide) hmax hd).1),
        ExecFloat.Binary.ofFloat32_ofNat, ExecFloat.Binary.ofFloat32_ofNat]
    rw [ExecFloat.Binary.toModel_ofRat, ExecFloat.Binary.toModel_ofRat] at hquot
    refine ofRat_eq_quotient (by decide) (by exact hmax) (by exact ha) (by exact hd) ?_
    by_cases hnegative : q.num < 0
    · rw [ite_eq_left hnegative, ite_eq_left hnegative, ExecFloat.Binary.toModel_ofFloat32_neg,
        hquot]
    · rw [ite_eq_right hnegative, ite_eq_right hnegative, hquot]
  · exact ⟨isFinite_ofFloat32_hostOfModel _,
      toReal_ofFloat32_hostOfModel _⟩

with_float_twin
/-- The import of a native binary32 `HostFloat.ofRat` has the real value of the configured
conversion of the rational. -/
@[roundoff_rule] theorem toReal_ofFloat32_hostOfRat (q : ℚ) :
    toReal (ofFloat32 (HostFloat.ofRat q : Float32) : Binary32) = toReal (ofRat q : Binary32) :=
  (ofFloat32_hostOfRat q).2

with_float_twin
/-- The import of a native binary32 `HostFloat.ofRat` is finite when the configured conversion
of the rational is. -/
@[roundoff_rule] theorem isFinite_ofFloat32_hostOfRat {q : ℚ}
    (hresult : isFinite (ofRat q : Binary32) = true) :
    isFinite (ofFloat32 (HostFloat.ofRat q : Float32) : Binary32) = true :=
  (ofFloat32_hostOfRat q).1.trans hresult

with_float_twin
/-- The import of a native binary32 rational cast has the real value of the configured
conversion of the rational. -/
@[roundoff_rule] theorem toReal_ofFloat32_ratCast (q : ℚ) :
    toReal (ofFloat32 (q : Float32) : Binary32) = toReal (ofRat q : Binary32) :=
  toReal_ofFloat32_hostOfRat q

with_float_twin
/-- The import of a native binary32 rational cast is finite when the configured conversion of the
rational is. -/
@[roundoff_rule] theorem isFinite_ofFloat32_ratCast {q : ℚ}
    (hresult : isFinite (ofRat q : Binary32) = true) :
    isFinite (ofFloat32 (q : Float32) : Binary32) = true :=
  isFinite_ofFloat32_hostOfRat hresult

section NativeChecked

open FloatLib.Numerics (MathFunctions)
open Numeric (Flagged Exact)

/-- A finite native `Float32` product has finite factors. -/
private theorem isFinite_of_isFinite_mul_float32 {x y : Float32} (h : (x * y).isFinite = true) :
    x.isFinite = true ∧ y.isFinite = true := by
  change (Float32.Model.pack (UnpackedFloat.mul _ x.toModel.unpack
    y.toModel.unpack)).unpack.isFinite = true at h
  change x.toModel.unpack.isFinite = true ∧ y.toModel.unpack.isFinite = true
  generalize x.toModel.unpack = u at h ⊢
  generalize y.toModel.unpack = v at h ⊢
  cases u <;> cases v <;> simp only [UnpackedFloat.mul] at h <;>
    simp_all [UnpackedFloat.isFinite, Float32.Model.unpack, Float32.Model.pack]

/-- A finite native `Float32` quotient has a finite dividend. -/
private theorem isFinite_left_of_isFinite_div_float32 {x y : Float32}
    (h : (x / y).isFinite = true) : x.isFinite = true := by
  change (Float32.Model.pack (UnpackedFloat.div _ x.toModel.unpack
    y.toModel.unpack)).unpack.isFinite = true at h
  change x.toModel.unpack.isFinite = true
  generalize x.toModel.unpack = u at h ⊢
  generalize y.toModel.unpack = v at h
  cases u <;> cases v <;> simp only [UnpackedFloat.div] at h <;>
    simp_all [UnpackedFloat.isFinite, Float32.Model.unpack, Float32.Model.pack]

/-- The native least positive normal `Float32` imports as `2 ^ -126`. -/
private theorem toReal_ofFloat32_minNormal :
    toReal (ofFloat32 (NativeFormat.minNormal : Float32) : Binary32) =
      2 ^ FloatFormat.binary32.minNormalExponent := by
  have h : toModel (ofFloat32 (NativeFormat.minNormal : Float32) : Binary32) =
      Model.ofFields FloatFormat.binary32 false 1 0 := by
    rw [ExecFloat.Binary.toModel_ofFloat32]
    rfl
  unfold toReal
  refine (congrArg _ h).trans ?_
  show Model.toReal (Model.ofFields FloatFormat.binary32 false 1 0) = _
  rw [Model.toReal_ofFields_normal _ _ _ _ (by decide) (by decide) (by decide)]
  have hfrac : FloatFormat.binary32.fracWidth = 23 := rfl
  have hbias : FloatFormat.binary32.exponentBias = 127 := rfl
  norm_num [hfrac, hbias, FloatFormat.minNormalExponent, Model.pow2_eq_two_pow, Formats.Flocq.bpow,
    FloatLib.Numerics.binaryRadix, FloatLib.Numerics.Radix.toReal]

/-- The negated native least positive normal `Float32` imports as `-2 ^ -126`. -/
private theorem toReal_ofFloat32_negMinNormal :
    toReal (ofFloat32 (NativeFormat.negMinNormal : Float32) : Binary32) =
      -2 ^ FloatFormat.binary32.minNormalExponent := by
  have h : toModel (ofFloat32 (NativeFormat.negMinNormal : Float32) : Binary32) =
      Model.ofFields FloatFormat.binary32 true 1 0 := by
    rw [ExecFloat.Binary.toModel_ofFloat32]
    rfl
  unfold toReal
  refine (congrArg _ h).trans ?_
  show Model.toReal (Model.ofFields FloatFormat.binary32 true 1 0) = _
  rw [Model.toReal_ofFields_normal _ _ _ _ (by decide) (by decide) (by decide)]
  have hfrac : FloatFormat.binary32.fracWidth = 23 := rfl
  have hbias : FloatFormat.binary32.exponentBias = 127 := rfl
  norm_num [hfrac, hbias, FloatFormat.minNormalExponent, Model.pow2_eq_two_pow, Formats.Flocq.bpow,
    FloatLib.Numerics.binaryRadix, FloatLib.Numerics.Radix.toReal]

/-- A native `Float32` strictly between the negated and the positive least normal is finite. -/
private theorem isFinite_of_lt_minNormal_float32 {z : Float32} (hgt : NativeFormat.negMinNormal < z)
    (hlt : z < NativeFormat.minNormal) : z.isFinite = true := by
  have hm : (NativeFormat.minNormal : Float32).toModel.unpack.isFinite = true := by decide
  have hn : (NativeFormat.negMinNormal : Float32).toModel.unpack.isFinite = true := by decide
  replace hlt : (z.toModel.unpack.compare (NativeFormat.minNormal : Float32).toModel.unpack ==
    some .lt) = true := hlt
  replace hgt : ((NativeFormat.negMinNormal : Float32).toModel.unpack.compare z.toModel.unpack ==
    some .lt) = true := hgt
  change z.toModel.unpack.isFinite = true
  generalize (NativeFormat.minNormal : Float32).toModel.unpack = m at hm hlt
  generalize (NativeFormat.negMinNormal : Float32).toModel.unpack = n at hn hgt
  generalize z.toModel.unpack = u at hlt hgt ⊢
  cases u with
  | infinity sign =>
      cases sign <;> cases m <;> cases n <;>
        simp_all [UnpackedFloat.isFinite, UnpackedFloat.compare]
  | notANumber => simp [UnpackedFloat.compare] at hlt
  | _ => rfl

/-- The range test of the native flags: a native `Float32` is strictly between the negated and the
positive least normal exactly where its import is finite and below `2 ^ -126` in magnitude. -/
private theorem nativeRange_float32 (z : Float32) :
    (((decide (NativeFormat.negMinNormal < z)).toNat &&&
        (decide (z < NativeFormat.minNormal)).toNat) == 1) =
      (isFinite (ofFloat32 z : Binary32) && decide (|toReal (ofFloat32 z : Binary32)| <
        2 ^ FloatFormat.binary32.minNormalExponent)) := by
  have hbits : ∀ a b : Bool, ((a.toNat &&& b.toNat) == 1) = (a && b) := by decide
  rw [hbits, ExecFloat.Binary.isFinite_ofFloat32]
  cases hz : z.isFinite
  · rw [Bool.false_and]
    cases hgt : decide (NativeFormat.negMinNormal < z)
    · rfl
    · cases hlt : decide (z < NativeFormat.minNormal)
      · rfl
      · rw [isFinite_of_lt_minNormal_float32 (of_decide_eq_true hgt) (of_decide_eq_true hlt)] at hz
        cases hz
  · have hm : (NativeFormat.minNormal : Float32).isFinite = true := by
      change (NativeFormat.minNormal : Float32).toModel.unpack.isFinite = true
      decide
    have hn : (NativeFormat.negMinNormal : Float32).isFinite = true := by
      change (NativeFormat.negMinNormal : Float32).toModel.unpack.isFinite = true
      decide
    have hlt := lt_iff_toReal_ofFloat32_lt hz hm
    have hgt := lt_iff_toReal_ofFloat32_lt hn hz
    rw [toReal_ofFloat32_minNormal] at hlt
    rw [toReal_ofFloat32_negMinNormal] at hgt
    generalize (2 : ℝ) ^ FloatFormat.binary32.minNormalExponent = least at hlt hgt ⊢
    generalize (NativeFormat.minNormal : Float32) = m at hlt ⊢
    generalize (NativeFormat.negMinNormal : Float32) = n at hgt ⊢
    rw [Bool.true_and, Bool.eq_iff_iff]
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    exact (and_congr hgt hlt).trans abs_lt.symm

/-- The native nonfinite flag of a `Float32` is one exactly where it is not finite. -/
private theorem nonfiniteFlag_float32 (x : Float32) :
    NativeFormat.nonfiniteFlag x = (!x.isFinite).toNat := by
  unfold NativeFormat.nonfiniteFlag
  cases hx : x.isFinite
  · have hbeq : ((x - x) == (x - x)) = false := by
      change (Float32.Model.pack (UnpackedFloat.sub _ x.toModel.unpack
        x.toModel.unpack)).unpack.beq (Float32.Model.pack (UnpackedFloat.sub _ x.toModel.unpack
          x.toModel.unpack)).unpack = false
      change x.toModel.unpack.isFinite = false at hx
      generalize x.toModel.unpack = u at hx ⊢
      cases u with
      | infinity sign =>
          cases sign <;> simp_all [UnpackedFloat.sub, Float32.Model.unpack, Float32.Model.pack,
            UnpackedFloat.beq, UnpackedFloat.compare]
      | notANumber =>
          simp_all [UnpackedFloat.sub, Float32.Model.unpack, Float32.Model.pack,
            UnpackedFloat.beq, UnpackedFloat.compare]
      | _ => simp [UnpackedFloat.isFinite] at hx
    simp [hbeq]
  · have hx' : isFinite (ofFloat32 x : Binary32) = true := by
      rwa [ExecFloat.Binary.isFinite_ofFloat32]
    have hd : isFinite (ofFloat32 (x - x) : Binary32) = true := by
      rw [ExecFloat.Binary.ofFloat32_sub_of_isFinite x x hx hx]
      exact ExecFloat.Binary.isFinite_sub_self hx'
    simp [beq_eq_decide_toReal_eq_ofFloat32 hd hd]

/-- The native zero flag of a finite `Float32` is one exactly where its import is a zero. -/
private theorem zeroFlag_float32 {x : Float32} (hx : x.isFinite = true) :
    NativeFormat.zeroFlag x = (ExecFloat.Binary.isZero (ofFloat32 x : Binary32)).toNat := by
  have hx' : isFinite (ofFloat32 x : Binary32) = true := by
    rwa [ExecFloat.Binary.isFinite_ofFloat32]
  have hm : toModel (ofFloat32 (NativeFormat.zero : Float32) : Binary32) =
      Model.ofFields FloatFormat.binary32 false 0 0 := by
    rw [ExecFloat.Binary.toModel_ofFloat32]
    rfl
  have hzero : isFinite (ofFloat32 (NativeFormat.zero : Float32) : Binary32) = true := by
    unfold isFinite
    exact (congrArg _ hm).trans (by decide)
  have hzero' : toReal (ofFloat32 (NativeFormat.zero : Float32) : Binary32) = 0 := by
    refine (ExecFloat.Binary.isZero_eq_true_iff_toReal_eq_zero hzero).mp ?_
    unfold ExecFloat.Binary.isZero
    exact (congrArg _ hm).trans (by decide)
  have h := ExecFloat.Binary.isZero_eq_true_iff_toReal_eq_zero hx'
  unfold NativeFormat.zeroFlag
  rw [beq_eq_decide_toReal_eq_ofFloat32 hx' hzero, hzero']
  by_cases h0 : toReal (ofFloat32 x : Binary32) = 0
  · simp [h0, h.mpr h0]
  · have hnz : ExecFloat.Binary.isZero (ofFloat32 x : Binary32) = false := by
      cases hz : ExecFloat.Binary.isZero (ofFloat32 x : Binary32)
      · rfl
      · exact absurd (h.mp hz) h0
    simp [h0, hnz]

private theorem toNat_xor_one (a : Bool) : a.toNat ^^^ 1 = (!a).toNat := by cases a <;> rfl

private theorem toNat_and_toNat (a b : Bool) : a.toNat &&& b.toNat = (a && b).toNat := by
  cases a <;> cases b <;> rfl

private theorem toNat_or_toNat (a b : Bool) : a.toNat ||| b.toNat = (a || b).toNat := by
  cases a <;> cases b <;> rfl

/-- The configured flags of a binary32 value, read through its real value. -/
private theorem configuredFlags_binary32 (z : Binary32) :
    QuotientArithmetic.configuredFlags z = (!isFinite z || isFinite z &&
      decide (0 < |toReal z|) &&
        decide (|toReal z| < 2 ^ FloatFormat.binary32.minNormalExponent)).toNat := by
  unfold QuotientArithmetic.configuredFlags
  congr 1
  cases hz : isFinite z
  · rfl
  · have h := Model.isSubnormal_iff_abs_toReal (toModel z)
    change ExecFloat.Binary.isSubnormal z = true ↔ isFinite z = true ∧ 0 < |toReal z| ∧
      |toReal z| < 2 ^ FloatFormat.binary32.minNormalExponent at h
    rw [hz] at h
    cases hs : ExecFloat.Binary.isSubnormal z <;> simp_all

/-- At finite native factors the native product flags are the configured flags of the product of
the imports. -/
private theorem productFlags_float32 {x y : Float32} (hx : x.isFinite = true)
    (hy : y.isFinite = true) :
    NativeFormat.productFlags NativeFormat.zeroFlag x y (x * y) =
      (QuotientArithmetic.mulWithFlags (ofFloat32 x : Binary32) (ofFloat32 y)).2 := by
  have hx' : isFinite (ofFloat32 x : Binary32) = true := by
    rwa [ExecFloat.Binary.isFinite_ofFloat32]
  have hy' : isFinite (ofFloat32 y : Binary32) = true := by
    rwa [ExecFloat.Binary.isFinite_ofFloat32]
  have hmul := ExecFloat.Binary.ofFloat32_mul_of_isFinite x y hx hy
  have hsnd : (QuotientArithmetic.mulWithFlags (ofFloat32 x : Binary32) (ofFloat32 y)).2 =
      QuotientArithmetic.configuredFlags (ofFloat32 (x * y) : Binary32) |||
        (ExecFloat.Binary.isZero (ofFloat32 (x * y) : Binary32) &&
          !ExecFloat.Binary.isZero (ofFloat32 x : Binary32) &&
          !ExecFloat.Binary.isZero (ofFloat32 y : Binary32)).toNat := by
    rw [hmul, ← configured_mulWithFlags_fst]
    rfl
  rw [hsnd, configuredFlags_binary32]
  unfold NativeFormat.productFlags
  rw [nativeRange_float32, zeroFlag_float32 hx, zeroFlag_float32 hy, nonfiniteFlag_float32,
    toNat_xor_one, toNat_xor_one, toNat_and_toNat, toNat_or_toNat,
    ← ExecFloat.Binary.isFinite_ofFloat32]
  cases hfin : isFinite (ofFloat32 (x * y) : Binary32)
  · simp
  have hzero := ExecFloat.Binary.isZero_eq_true_iff_toReal_eq_zero hfin
  generalize hleast : (2 : ℝ) ^ FloatFormat.binary32.minNormalExponent = least
  have hpos : 0 < least := by
    rw [← hleast]
    positivity
  by_cases hsmall : |toReal (ofFloat32 (x * y) : Binary32)| < least
  · by_cases h0 : toReal (ofFloat32 (x * y) : Binary32) = 0
    · simp [h0, hzero.mpr h0, hpos]
    · have hnx : ExecFloat.Binary.isZero (ofFloat32 x : Binary32) = false := by
        cases hz : ExecFloat.Binary.isZero (ofFloat32 x : Binary32)
        · rfl
        · rw [hmul, ExecFloat.Binary.toReal_mul_of_isZero_left hz hy'] at h0
          exact absurd rfl h0
      have hny : ExecFloat.Binary.isZero (ofFloat32 y : Binary32) = false := by
        cases hz : ExecFloat.Binary.isZero (ofFloat32 y : Binary32)
        · rfl
        · rw [hmul, ExecFloat.Binary.toReal_mul_of_isZero_right hx' hz] at h0
          exact absurd rfl h0
      simp [hsmall, hnx, hny, abs_pos.mpr h0]
  · have h0 : toReal (ofFloat32 (x * y) : Binary32) ≠ 0 := fun h0 => hsmall (by
      rw [h0, abs_zero]; positivity)
    have hnz : ExecFloat.Binary.isZero (ofFloat32 (x * y) : Binary32) = false := by
      cases hz : ExecFloat.Binary.isZero (ofFloat32 (x * y) : Binary32)
      · rfl
      · exact absurd (hzero.mp hz) h0
    simp [hsmall, hnz]

/-- At a finite native dividend and divisor the native quotient flags are the configured flags of
the quotient of the imports. -/
private theorem quotientFlags_float32 {x y : Float32} (hx : x.isFinite = true)
    (hy : y.isFinite = true) :
    NativeFormat.quotientFlags NativeFormat.zeroFlag x (x / y) =
      (QuotientArithmetic.divWithFlags (ofFloat32 x : Binary32) (ofFloat32 y)).2 := by
  have hx' : isFinite (ofFloat32 x : Binary32) = true := by
    rwa [ExecFloat.Binary.isFinite_ofFloat32]
  have hy' : isFinite (ofFloat32 y : Binary32) = true := by
    rwa [ExecFloat.Binary.isFinite_ofFloat32]
  have hdiv := ExecFloat.Binary.ofFloat32_div_of_isFinite x y hx hy
  have hsnd : (QuotientArithmetic.divWithFlags (ofFloat32 x : Binary32) (ofFloat32 y)).2 =
      QuotientArithmetic.configuredFlags (ofFloat32 (x / y) : Binary32) |||
        (ExecFloat.Binary.isZero (ofFloat32 (x / y) : Binary32) &&
          !ExecFloat.Binary.isZero (ofFloat32 x : Binary32)).toNat := by
    rw [hdiv, ← configured_divWithFlags_fst]
    rfl
  rw [hsnd, configuredFlags_binary32]
  unfold NativeFormat.quotientFlags
  rw [nativeRange_float32, zeroFlag_float32 hx, nonfiniteFlag_float32, toNat_xor_one,
    toNat_or_toNat, ← ExecFloat.Binary.isFinite_ofFloat32]
  cases hfin : isFinite (ofFloat32 (x / y) : Binary32)
  · simp
  have hzero := ExecFloat.Binary.isZero_eq_true_iff_toReal_eq_zero hfin
  generalize hleast : (2 : ℝ) ^ FloatFormat.binary32.minNormalExponent = least
  have hpos : 0 < least := by
    rw [← hleast]
    positivity
  by_cases hsmall : |toReal (ofFloat32 (x / y) : Binary32)| < least
  · by_cases h0 : toReal (ofFloat32 (x / y) : Binary32) = 0
    · simp [h0, hzero.mpr h0, hpos]
    · have hnx : ExecFloat.Binary.isZero (ofFloat32 x : Binary32) = false := by
        cases hz : ExecFloat.Binary.isZero (ofFloat32 x : Binary32)
        · rfl
        · rw [hdiv] at h0 hfin
          rw [ExecFloat.Binary.toReal_div_eq_roundAt hy' hfin,
            (ExecFloat.Binary.isZero_eq_true_iff_toReal_eq_zero hx').mp hz, zero_div,
            Model.roundAt_zero] at h0
          exact absurd rfl h0
      simp [hsmall, hnx, abs_pos.mpr h0]
  · have h0 : toReal (ofFloat32 (x / y) : Binary32) ≠ 0 := fun h0 => hsmall (by
      rw [h0, abs_zero]; positivity)
    have hnz : ExecFloat.Binary.isZero (ofFloat32 (x / y) : Binary32) = false := by
      cases hz : ExecFloat.Binary.isZero (ofFloat32 (x / y) : Binary32)
      · rfl
      · exact absurd (hzero.mp hz) h0
    simp [hsmall, hnz]

/-- A native `Float32` value `v` follows a binary32 value `w` when both are finite or neither is,
and a finite `v` imports as `w`. -/
private def Follows (v : Float32) (w : Binary32) : Prop :=
  isFinite w = v.isFinite ∧ (v.isFinite = true → ofFloat32 v = w)

private theorem follows_ofFloat32 (v : Float32) : Follows v (ofFloat32 v) :=
  ⟨ExecFloat.Binary.isFinite_ofFloat32 v, fun _ => rfl⟩

private theorem Follows.eq {v : Float32} {w : Binary32} (h : Follows v w)
    (hw : isFinite w = true) : ofFloat32 v = w :=
  h.2 (h.1.symm.trans hw)

private theorem follows_of_not_isFinite {v : Float32} {w : Binary32} (hv : v.isFinite = false)
    (hw : isFinite w = false) : Follows v w :=
  ⟨hw.trans hv.symm, fun h => by rw [hv] at h; cases h⟩

private theorem one_or_toNat (b : Bool) : true.toNat ||| b.toNat = 1 := by cases b <;> rfl

private theorem productFlags_of_not_isFinite {x y : Float32} (h : (x * y).isFinite = false) :
    NativeFormat.productFlags NativeFormat.zeroFlag x y (x * y) = 1 := by
  unfold NativeFormat.productFlags
  rw [nativeRange_float32, ExecFloat.Binary.isFinite_ofFloat32, h, Bool.false_and,
    ite_eq_right Bool.false_ne_true, nonfiniteFlag_float32, h]
  rfl

private theorem quotientFlags_of_not_isFinite {x y : Float32} (h : (x / y).isFinite = false) :
    NativeFormat.quotientFlags NativeFormat.zeroFlag x (x / y) = 1 := by
  unfold NativeFormat.quotientFlags
  rw [nativeRange_float32, ExecFloat.Binary.isFinite_ofFloat32, h, Bool.false_and,
    ite_eq_right Bool.false_ne_true, nonfiniteFlag_float32, h]
  rfl

private theorem configured_mulFlags_of_not_isFinite {x y : Binary32}
    (h : isFinite (x * y) = false) : (QuotientArithmetic.mulWithFlags x y).2 = 1 := by
  have hsnd : (QuotientArithmetic.mulWithFlags x y).2 =
      QuotientArithmetic.configuredFlags (x * y) |||
        (ExecFloat.Binary.isZero (x * y) && !ExecFloat.Binary.isZero x &&
          !ExecFloat.Binary.isZero y).toNat := by
    rw [← configured_mulWithFlags_fst]
    rfl
  rw [hsnd]
  unfold QuotientArithmetic.configuredFlags
  rw [h, Bool.not_false, Bool.true_or, one_or_toNat]

private theorem configured_divFlags_of_not_isFinite {x y : Binary32}
    (h : isFinite (x / y) = false) : (QuotientArithmetic.divWithFlags x y).2 = 1 := by
  have hsnd : (QuotientArithmetic.divWithFlags x y).2 =
      QuotientArithmetic.configuredFlags (x / y) |||
        (ExecFloat.Binary.isZero (x / y) && !ExecFloat.Binary.isZero x).toNat := by
    rw [← configured_divWithFlags_fst]
    rfl
  rw [hsnd]
  unfold QuotientArithmetic.configuredFlags
  rw [h, Bool.not_false, Bool.true_or, one_or_toNat]

/-- The checked native product of values that follow binary32 values has the flags of the checked
binary32 product and follows its value. -/
private theorem follows_mulWithFlags {x y : Float32} {x' y' : Binary32} (hx : Follows x x')
    (hy : Follows y y') :
    (QuotientArithmetic.mulWithFlags x y).2 = (QuotientArithmetic.mulWithFlags x' y').2 ∧
      Follows (QuotientArithmetic.mulWithFlags x y).1
        (QuotientArithmetic.mulWithFlags x' y').1 := by
  change NativeFormat.productFlags NativeFormat.zeroFlag x y (x * y) = _ ∧ Follows (x * y) _
  rw [configured_mulWithFlags_fst]
  have hnonfinite (hn : (x * y).isFinite = false) (hn' : isFinite (x' * y') = false) :
      NativeFormat.productFlags NativeFormat.zeroFlag x y (x * y) =
          (QuotientArithmetic.mulWithFlags x' y').2 ∧ Follows (x * y) (x' * y') :=
    ⟨(productFlags_of_not_isFinite hn).trans (configured_mulFlags_of_not_isFinite hn').symm,
      follows_of_not_isFinite hn hn'⟩
  cases hxf : x.isFinite
  · have hx' : isFinite x' = false := hx.1.trans hxf
    refine hnonfinite ?_ ?_
    · cases h : (x * y).isFinite
      · rfl
      · rw [(isFinite_of_isFinite_mul_float32 h).1] at hxf
        cases hxf
    · cases h : isFinite (x' * y')
      · rfl
      · rw [(ExecFloat.Binary.isFinite_of_isFinite_mul h).1] at hx'
        cases hx'
  cases hyf : y.isFinite
  · have hy' : isFinite y' = false := hy.1.trans hyf
    refine hnonfinite ?_ ?_
    · cases h : (x * y).isFinite
      · rfl
      · rw [(isFinite_of_isFinite_mul_float32 h).2] at hyf
        cases hyf
    · cases h : isFinite (x' * y')
      · rfl
      · rw [(ExecFloat.Binary.isFinite_of_isFinite_mul h).2] at hy'
        cases hy'
  obtain rfl := hx.2 hxf
  obtain rfl := hy.2 hyf
  refine ⟨productFlags_float32 hxf hyf, ?_⟩
  rw [← ExecFloat.Binary.ofFloat32_mul_of_isFinite x y hxf hyf]
  exact follows_ofFloat32 _

/-- The checked native quotient of values that follow binary32 values, the divisor finite, has the
flags of the checked binary32 quotient and follows its value. -/
private theorem follows_divWithFlags {x y : Float32} {x' y' : Binary32} (hx : Follows x x')
    (hy : Follows y y') (hyf : y.isFinite = true) :
    (QuotientArithmetic.divWithFlags x y).2 = (QuotientArithmetic.divWithFlags x' y').2 ∧
      Follows (QuotientArithmetic.divWithFlags x y).1
        (QuotientArithmetic.divWithFlags x' y').1 := by
  change NativeFormat.quotientFlags NativeFormat.zeroFlag x (x / y) = _ ∧ Follows (x / y) _
  rw [configured_divWithFlags_fst]
  obtain rfl := hy.2 hyf
  cases hxf : x.isFinite
  · have hx' : isFinite x' = false := hx.1.trans hxf
    have hn : (x / y).isFinite = false := by
      cases h : (x / y).isFinite
      · rfl
      · rw [isFinite_left_of_isFinite_div_float32 h] at hxf
        cases hxf
    have hn' : isFinite (x' / ofFloat32 y) = false := by
      cases h : isFinite (x' / ofFloat32 y)
      · rfl
      · rw [ExecFloat.Binary.isFinite_left_of_isFinite_div h] at hx'
        cases hx'
    exact ⟨(quotientFlags_of_not_isFinite hn).trans (configured_divFlags_of_not_isFinite hn').symm,
      follows_of_not_isFinite hn hn'⟩
  obtain rfl := hx.2 hxf
  refine ⟨quotientFlags_float32 hxf hyf, ?_⟩
  rw [← ExecFloat.Binary.ofFloat32_div_of_isFinite x y hxf hyf]
  exact follows_ofFloat32 _

/-- A checked native `Float32` value follows a checked binary32 value when their flags are equal
and their values follow. -/
private def FlaggedFollows (v : Flagged Float32) (w : Flagged Binary32) : Prop :=
  v.flags = w.flags ∧ Follows v.value w.value

private theorem flaggedFollows_input (v : Float32) :
    FlaggedFollows ⟨v, 0⟩ ⟨ofFloat32 v, 0⟩ :=
  ⟨rfl, follows_ofFloat32 v⟩

private theorem flaggedFollows_mul {x y : Flagged Float32} {x' y' : Flagged Binary32}
    (hx : FlaggedFollows x x') (hy : FlaggedFollows y y') : FlaggedFollows (x * y) (x' * y') := by
  rw [flagged_mul x y, flagged_mul x' y']
  obtain ⟨hflags, hvalue⟩ := follows_mulWithFlags hx.2 hy.2
  exact ⟨by rw [hx.1, hy.1, hflags], hvalue⟩

private theorem flaggedFollows_div {x y : Flagged Float32} {x' y' : Flagged Binary32}
    (hx : FlaggedFollows x x') (hy : FlaggedFollows y y') (hyf : y.value.isFinite = true) :
    FlaggedFollows (x / y) (x' / y') := by
  rw [flagged_div x y, flagged_div x' y']
  obtain ⟨hflags, hvalue⟩ := follows_divWithFlags hx.2 hy.2 hyf
  exact ⟨by rw [hx.1, hy.1, hflags], hvalue⟩

private theorem toRat?_eq_none_of_not_isFinite {x : Binary32} (hx : isFinite x = false) :
    ExecFloat.Binary.toRat? x = none := by
  have h : (ExecFloat.Binary.toRat? x).isSome = isFinite x :=
    Model.Algebraic.toRat?_isSome_eq_isFinite _
  rw [hx] at h
  exact Option.not_isSome_iff_eq_none.mp (by simp [h])

/-- The native `recover` returns `ordinary` at zero flags, at an input that is not finite, and
where `exact` at the rationals of the inputs is not defined. Otherwise it returns `ordinary` where
both it and that exact value are zero, and `HostFloat.ofRat` of the exact value elsewhere. -/
private theorem native_recover_eq {α : Type} [NativeFormat α] [HostFloat α] [BEq α] [LT α]
    [DecidableLT α] [Add α] [Sub α] [Mul α] [Div α] [NatCast α] [Neg α] {n : Nat} (flags : Nat)
    (inputs : Fin n → α) (exact : {d : Nat} → (Fin n → Exact d) → Exact d) (ordinary : α) :
    @QuotientArithmetic.recover α QuotientArithmetic.native n flags inputs exact ordinary =
      if flags == 0 then ordinary
      else if (List.finRange n).all (fun i => Model.isFinite (HostFloat.toModel (inputs i))) then
        if (exact fun i =>
            (⟨.scalar ((Model.toRat? (HostFloat.toModel (inputs i))).getD 0), true⟩ :
              Exact 0)).defined
        then
          if (Model.toRat? (HostFloat.toModel ordinary)).any (· == 0) &&
              (exact fun i => (⟨.scalar ((Model.toRat? (HostFloat.toModel (inputs i))).getD 0),
                true⟩ : Exact 0)).tree.primal == 0 then ordinary
          else HostFloat.ofRat (exact fun i =>
            (⟨.scalar ((Model.toRat? (HostFloat.toModel (inputs i))).getD 0), true⟩ :
              Exact 0)).tree.primal
        else ordinary
      else ordinary := by
  show (if flags == 0 then ordinary else if h : _ then _ else ordinary) = _
  beta_reduce
  by_cases hflags : flags == 0
  · simp only [hflags, ite_true]
  simp only [hflags, Bool.false_eq_true, ite_false]
  have hsome : ∀ i, ((Model.toRat? (HostFloat.toModel (inputs i))).map
      Coefficients.scalar).isSome = Model.isFinite (HostFloat.toModel (inputs i)) := fun i => by
    rw [Option.isSome_map]
    exact Model.Algebraic.toRat?_isSome_eq_isFinite _
  by_cases hinputs : (List.finRange n).all
      (fun i => Model.isFinite (HostFloat.toModel (inputs i))) = true
  · have hfinite : ∀ i, Model.isFinite (HostFloat.toModel (inputs i)) = true := by
      simpa [List.all_eq_true] using hinputs
    have hget : ∀ i (h : ((Model.toRat? (HostFloat.toModel (inputs i))).map
          Coefficients.scalar).isSome),
        ((Model.toRat? (HostFloat.toModel (inputs i))).map Coefficients.scalar).get h =
          .scalar ((Model.toRat? (HostFloat.toModel (inputs i))).getD 0) := fun i h => by
      revert h
      cases Model.toRat? (HostFloat.toModel (inputs i)) <;> intro h
      · simp at h
      · rfl
    rw [dite_eq_left_of_eq_true (eq_true fun i => (hsome i).trans (hfinite i)),
      ite_eq_left hinputs]
    simp only [hget]
    generalize (exact fun i =>
      (⟨.scalar ((Model.toRat? (HostFloat.toModel (inputs i))).getD 0), true⟩ : Exact 0)) = value
    obtain ⟨⟨q⟩, defined⟩ := value
    cases defined
    · rfl
    · cases Model.toRat? (HostFloat.toModel ordinary) <;>
        simp [CoefficientTree.primal, Bool.and_comm]
  · have hnot : ¬ ∀ i, ((Model.toRat? (HostFloat.toModel (inputs i))).map
        Coefficients.scalar).isSome = true := fun h =>
      hinputs (by simpa [List.all_eq_true, hsome] using h)
    rw [dite_eq_right_of_eq_false (eq_false hnot), ite_eq_right hinputs]

private theorem isFinite_hostToModel_float32 (v : Float32) :
    Model.isFinite (HostFloat.toModel v) = isFinite (ofFloat32 v : Binary32) := rfl

private theorem toRat?_hostToModel_float32 (v : Float32) :
    Model.toRat? (HostFloat.toModel v) = ExecFloat.Binary.toRat? (ofFloat32 v : Binary32) := rfl

private theorem toRat?_ofRat_natCast_binary32 {n : ℕ}
    (hn : n ≤ 2 ^ (FloatFormat.binary32.fracWidth + 1)) :
    Model.toRat? (Model.ofRat FloatFormat.binary32 (n : ℚ)) = some (n : ℚ) := by
  obtain ⟨hfinite, hreal⟩ :=
    ofRat_natCast_exact (by decide) two_pow_precision_le_posMaxFinite_binary32 hn
  obtain ⟨r, hr⟩ := Option.isSome_iff_exists.mp
    ((Model.Algebraic.toRat?_isSome_eq_isFinite _).trans hfinite)
  have hvalue := Model.Algebraic.toReal_of_toRat?_eq_some hr
  rw [hreal] at hvalue
  rw [hr]
  exact congrArg some (by exact_mod_cast hvalue.symm)

private theorem isFinite_ofNat_of_toRat? {n : ℕ} {q : ℚ}
    (h : Model.toRat? (Model.ofRat FloatFormat.binary32 (n : ℚ)) = some q) :
    (Float32.ofNat n).isFinite = true := by
  rw [← ExecFloat.Binary.isFinite_ofFloat32]
  unfold isFinite
  rw [ExecFloat.Binary.ofFloat32_ofNat, ExecFloat.Binary.toModel_ofRat]
  exact Model.Algebraic.isFinite_of_toRat?_eq_some h

private theorem toModel_ofModel_binary32 (m : Model FloatFormat.binary32) :
    toModel (ExecFloat.Binary.ofModel m : Binary32) = m :=
  ExecFloat.Binary.toModel_ofModel _

/-- `HostFloat.ofRat` at binary32 imports as the word of the configured conversion of the rational,
signed zeros included, wherever that is finite. -/
private theorem ofFloat32_hostOfRat_eq {q : ℚ}
    (hresult : isFinite (ExecFloat.Binary.ofModel (Model.ofRat FloatFormat.binary32 q) :
      Binary32) = true) :
    (ofFloat32 (HostFloat.ofRat q : Float32) : Binary32) =
      ExecFloat.Binary.ofModel (Model.ofRat FloatFormat.binary32 q) := by
  have hfinite : Model.isFinite (Model.ofRat FloatFormat.binary32 q) = true := by
    unfold isFinite at hresult
    rwa [toModel_ofModel_binary32] at hresult
  apply Configured.Family.toModel_injective
  change toModel (ofFloat32 (HostFloat.ofRat q : Float32) : Binary32) =
    toModel (ExecFloat.Binary.ofModel (Model.ofRat FloatFormat.binary32 q) : Binary32)
  rw [toModel_ofModel_binary32]
  have h := ofFloat32_hostOfRat q
  unfold isFinite toReal at h
  rw [ExecFloat.Binary.toModel_ofRat] at h
  refine Model.eq_of_toReal_eq (h.1.trans hfinite) hfinite h.2 fun hzero => ?_
  rw [h.2] at hzero
  unfold HostFloat.ofRat
  dsimp only
  split
  · rename_i hsmall
    by_cases hq : q = 0
    · subst hq
      have h0 := toRat?_ofRat_natCast_binary32 (n := 0) (Nat.zero_le _)
      have h1 := toRat?_ofRat_natCast_binary32 (n := 1) Nat.one_le_two_pow
      change Model.signBit (toModel (ofFloat32 (Float32.ofNat 0 / Float32.ofNat 1) :
        Binary32)) = _
      rw [ExecFloat.Binary.toModel_ofFloat32_div_of_isFinite _ _
          (isFinite_ofNat_of_toRat? h0) (isFinite_ofNat_of_toRat? h1),
        ExecFloat.Binary.ofFloat32_ofNat, ExecFloat.Binary.ofFloat32_ofNat,
        ExecFloat.Binary.toModel_ofRat, ExecFloat.Binary.toModel_ofRat]
      refine (congrArg Model.signBit (Model.div_eq_ofRat (fmt := FloatFormat.binary32)
        (by decide) h0 h1 one_ne_zero fun _ => ?_)).trans ?_
      · rw [Model.signBit_ofRat (by decide), Model.signBit_ofRat (by decide)]
        decide
      · refine Eq.trans ?_ (Model.signBit_ofRat (fmt := FloatFormat.binary32) (by decide) 0).symm
        rw [Model.signBit_ofRat (by decide)]
        simp
    · exfalso
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hsmall
      have hd : (q.den : ℝ) ≤ 2 ^ 24 := by exact_mod_cast hsmall.2
      have hround : Model.roundAt FloatFormat.binary32 (q : ℝ) = 0 :=
        (Model.toReal_ofRat_eq_roundAt q (by decide) hfinite).symm.trans hzero
      have hle := Model.abs_le_underflowErrorAt_of_roundAt_eq_zero _ hround
      rw [Model.underflowErrorAt_eq] at hle
      generalize hleast : (2 : ℝ) ^ (FloatFormat.minSubnormalExponent FloatFormat.binary32 - 1) =
        least at hle
      have hleast' : least < 1 / 2 ^ 24 := by
        rw [← hleast, show FloatFormat.minSubnormalExponent FloatFormat.binary32 - 1 = -150 by
          decide]
        norm_num
      have hnum : (1 : ℝ) ≤ |(q.num : ℝ)| := by
        exact_mod_cast Int.one_le_abs (Rat.num_ne_zero.mpr hq)
      have hpos : (0 : ℝ) < q.den := by exact_mod_cast q.pos
      have habs : |(q : ℝ)| = |(q.num : ℝ)| / q.den := by
        rw [Rat.cast_def, abs_div, Nat.abs_cast]
      have hlower : (1 : ℝ) / 2 ^ 24 ≤ |(q : ℝ)| := by
        rw [habs]
        calc (1 : ℝ) / 2 ^ 24 ≤ 1 / q.den := one_div_le_one_div_of_le hpos hd
          _ ≤ |(q.num : ℝ)| / q.den := by gcongr
      linarith
  · exact congrArg Model.signBit (toModel_ofFloat32_hostOfModel hfinite)

/-- The native `recover` imports as the configured `recover` of the imports wherever that is
finite, when its ordinary value follows the configured one. -/
private theorem ofFloat32_recover {n : Nat} {flags : Nat} {inputs : Fin n → Float32}
    {exact : {d : Nat} → (Fin n → Exact d) → Exact d} {ordinary : Float32}
    {ordinary' : Binary32} (h : Follows ordinary ordinary')
    (finite : isFinite (QuotientArithmetic.recover flags (fun i => (ofFloat32 (inputs i) :
      Binary32)) exact ordinary') = true) :
    (ofFloat32 (QuotientArithmetic.recover flags inputs exact ordinary) : Binary32) =
      QuotientArithmetic.recover flags (fun i => (ofFloat32 (inputs i) : Binary32)) exact
        ordinary' := by
  rw [configured_recover_eq] at finite ⊢
  rw [native_recover_eq]
  simp only [isFinite_hostToModel_float32, toRat?_hostToModel_float32]
  have hzero : (ExecFloat.Binary.toRat? (ofFloat32 ordinary : Binary32)).any (· == 0) =
      (ExecFloat.Binary.toRat? ordinary').any (· == 0) := by
    cases hf : ordinary.isFinite
    · rw [toRat?_eq_none_of_not_isFinite ((ExecFloat.Binary.isFinite_ofFloat32 _).trans hf),
        toRat?_eq_none_of_not_isFinite (h.1.trans hf)]
    · rw [h.2 hf]
  conv_lhs => simp only [hzero]
  generalize (exact fun i => (⟨.scalar ((ExecFloat.Binary.toRat? (ofFloat32 (inputs i) :
    Binary32)).getD 0), true⟩ : Exact 0)) = value at finite ⊢
  split_ifs at finite ⊢
  all_goals first
    | exact h.eq finite
    | exact ofFloat32_hostOfRat_eq finite

/-- `rational` of a carrier with checked arithmetic is its checked computation, recovered where a
flag is raised. -/
private theorem rational_eq_of_supported {α : Type} [ops : QuotientArithmetic α] {n : Nat}
    (hsupported : ops.supported = true)
    (f : {β : Type} → [Add β] → [Sub β] → [Mul β] → [Div β] → (Fin n → β) → β)
    (x : Fin n → α) (ordinary : Unit → α) :
    QuotientArithmetic.rational f x ordinary =
      if (f fun i => (⟨x i, 0⟩ : Flagged α)).flags == 0 then
        (f fun i => (⟨x i, 0⟩ : Flagged α)).value
      else ops.recover (f fun i => (⟨x i, 0⟩ : Flagged α)).flags x (fun inputs => f inputs)
        (f fun i => (⟨x i, 0⟩ : Flagged α)).value := by
  unfold QuotientArithmetic.rational
  rw [hsupported]
  rfl

/-- The last step of native `rational` imports as that of configured `rational` wherever that is
finite, when the checked values follow. -/
private theorem ofFloat32_rational_step {n : Nat} {inputs : Fin n → Float32}
    {exact : {d : Nat} → (Fin n → Exact d) → Exact d} {checked : Flagged Float32}
    {checked' : Flagged Binary32} (h : FlaggedFollows checked checked')
    (finite : isFinite (if checked'.flags == 0 then checked'.value
      else QuotientArithmetic.recover checked'.flags (fun i => (ofFloat32 (inputs i) : Binary32))
        exact checked'.value) = true) :
    (ofFloat32 (if checked.flags == 0 then checked.value
      else QuotientArithmetic.recover checked.flags inputs exact checked.value) : Binary32) =
      if checked'.flags == 0 then checked'.value
      else QuotientArithmetic.recover checked'.flags (fun i => (ofFloat32 (inputs i) : Binary32))
        exact checked'.value := by
  obtain ⟨hflags, hvalue⟩ := h
  rw [← hflags] at finite ⊢
  by_cases h0 : checked.flags == 0
  · simp only [h0, ↓reduceIte] at finite ⊢
    exact hvalue.eq finite
  · simp only [h0, Bool.false_eq_true, ↓reduceIte] at finite ⊢
    exact ofFloat32_recover hvalue finite

/-- Native `Algebraic.mulDiv` of finite values imports as the configured `Algebraic.mulDiv` of the
imports wherever that is finite: the factor choice imports, and so does each checked step, its
flags and, where a flag is raised, the single rounding of the exact `a * b / c`. -/
theorem ofFloat32_mulDiv {a b c : Float32} (ha : a.isFinite = true) (hb : b.isFinite = true)
    (hc : c.isFinite = true)
    (finite : isFinite (Algebraic.mulDiv (ofFloat32 a) (ofFloat32 b) (ofFloat32 c) : Binary32) =
      true) :
    (ofFloat32 (Algebraic.mulDiv a b c) : Binary32) =
      Algebraic.mulDiv (ofFloat32 a) (ofFloat32 b) (ofFloat32 c) := by
  change isFinite (Numeric.mulDiv (ofFloat32 a) (ofFloat32 b) (ofFloat32 c) : Binary32) = true
    at finite
  change (ofFloat32 (Numeric.mulDiv a b c) : Binary32) =
    Numeric.mulDiv (ofFloat32 a) (ofFloat32 b) (ofFloat32 c)
  have ha' : isFinite (ofFloat32 a : Binary32) = true := by
    rw [ExecFloat.Binary.isFinite_ofFloat32]
    exact ha
  have hb' : isFinite (ofFloat32 b : Binary32) = true := by
    rw [ExecFloat.Binary.isFinite_ofFloat32]
    exact hb
  have hc' : isFinite (ofFloat32 c : Binary32) = true := by
    rw [ExecFloat.Binary.isFinite_ofFloat32]
    exact hc
  have habs {v : Float32} (hv : v.isFinite = true)
      (hv' : isFinite (ofFloat32 v : Binary32) = true) :
      toReal (ofFloat32 (MathFunctions.abs v) : Binary32) =
        toReal (MathFunctions.abs (ofFloat32 v : Binary32)) := by
    rw [toReal_ofFloat32_abs hv, (isFinite_and_toReal_abs (by decide) hv').2]
  have hone' : (1 : Binary32) < MathFunctions.abs (ofFloat32 c : Binary32) ↔
      toReal (1 : Binary32) < toReal (MathFunctions.abs (ofFloat32 c : Binary32)) :=
    ExecFloat.Binary.lt_iff_toReal_lt ExecFloat.Binary.isFinite_one
      (ExecFloat.Binary.isFinite_abs hc')
  have hone : 1 < MathFunctions.abs c ↔ (1 : Binary32) < MathFunctions.abs (ofFloat32 c) := by
    rw [lt_iff_toReal_ofFloat32_lt (by decide)
        ((ExecFloat.Binary.isFinite_ofFloat32 _).symm.trans (isFinite_ofFloat32_abs hc)),
      habs hc hc', ofFloat32_one, hone']
  have hlarger' : MathFunctions.abs (ofFloat32 b : Binary32) < MathFunctions.abs (ofFloat32 a) ↔
      toReal (MathFunctions.abs (ofFloat32 b : Binary32)) <
        toReal (MathFunctions.abs (ofFloat32 a : Binary32)) :=
    ExecFloat.Binary.lt_iff_toReal_lt (ExecFloat.Binary.isFinite_abs hb')
      (ExecFloat.Binary.isFinite_abs ha')
  have hlarger : MathFunctions.abs b < MathFunctions.abs a ↔
      MathFunctions.abs (ofFloat32 b : Binary32) < MathFunctions.abs (ofFloat32 a) := by
    rw [lt_iff_toReal_ofFloat32_lt
        ((ExecFloat.Binary.isFinite_ofFloat32 _).symm.trans (isFinite_ofFloat32_abs hb))
        ((ExecFloat.Binary.isFinite_ofFloat32 _).symm.trans (isFinite_ofFloat32_abs ha)),
      habs ha ha', habs hb hb', hlarger']
  have hselect : Numeric.mulDivDividesFirst MathFunctions.abs a b c =
      Numeric.mulDivDividesFirst MathFunctions.abs (ofFloat32 a : Binary32) (ofFloat32 b)
        (ofFloat32 c) := by
    unfold Numeric.mulDivDividesFirst
    rw [decide_eq_decide.mpr hone, decide_eq_decide.mpr hlarger]
  have hinputs : (![ofFloat32 a, ofFloat32 b, ofFloat32 c] : Fin 3 → Binary32) =
      fun i => ofFloat32 (![a, b, c] i) := by
    funext i
    fin_cases i <;> rfl
  unfold Numeric.mulDiv at finite ⊢
  dsimp only at finite ⊢
  rw [hselect]
  rw [hinputs] at finite ⊢
  rw [rational_eq_of_supported (α := Float32) rfl]
  rw [rational_eq_of_supported (α := Binary32) (configured_supported (by decide))] at finite ⊢
  generalize Numeric.mulDivDividesFirst MathFunctions.abs (ofFloat32 a : Binary32) (ofFloat32 b)
    (ofFloat32 c) = divideFirst at finite ⊢
  cases divideFirst
  · exact ofFloat32_rational_step (flaggedFollows_mul (flaggedFollows_input a)
      (flaggedFollows_div (flaggedFollows_input b) (flaggedFollows_input c) hc)) finite
  · exact ofFloat32_rational_step (flaggedFollows_mul (flaggedFollows_div
      (flaggedFollows_input a) (flaggedFollows_input c) hc) (flaggedFollows_input b)) finite

/-- `ofFloat32_mulDiv`, read by its real value: native `Algebraic.mulDiv` of values with finite
imports has the real value of the configured `Algebraic.mulDiv` of the imports where that is
finite. -/
@[roundoff_rule] theorem toReal_ofFloat32_mulDiv {a b c : Float32}
    (ha : isFinite (ofFloat32 a : Binary32) = true)
    (hb : isFinite (ofFloat32 b : Binary32) = true) (hc : isFinite (ofFloat32 c : Binary32) = true)
    (hresult : isFinite (Algebraic.mulDiv (ofFloat32 a) (ofFloat32 b) (ofFloat32 c) : Binary32) =
      true) :
    toReal (ofFloat32 (Algebraic.mulDiv a b c) : Binary32) =
      toReal (Algebraic.mulDiv (ofFloat32 a) (ofFloat32 b) (ofFloat32 c) : Binary32) := by
  rw [ExecFloat.Binary.isFinite_ofFloat32] at ha hb hc
  rw [ofFloat32_mulDiv ha hb hc hresult]

/-- `ofFloat32_mulDiv`, read by its finiteness. -/
@[roundoff_rule] theorem isFinite_ofFloat32_mulDiv {a b c : Float32}
    (ha : isFinite (ofFloat32 a : Binary32) = true)
    (hb : isFinite (ofFloat32 b : Binary32) = true) (hc : isFinite (ofFloat32 c : Binary32) = true)
    (hresult : isFinite (Algebraic.mulDiv (ofFloat32 a) (ofFloat32 b) (ofFloat32 c) : Binary32) =
      true) :
    isFinite (ofFloat32 (Algebraic.mulDiv a b c) : Binary32) = true := by
  rw [ExecFloat.Binary.isFinite_ofFloat32] at ha hb hc
  rwa [ofFloat32_mulDiv ha hb hc hresult]

end NativeChecked

/-- A logarithm that the checked native arithmetic of a host format computes is finite and is the
logarithm of its argument rounded once in that format, when the host's conversion of a rational
has the model's real value and finiteness. -/
theorem hostFloat_enclosedLog {α : Type} [NativeFormat α] [HostFloat α] [BEq α] [LT α]
    [DecidableLT α] [Add α] [Sub α] [Mul α] [Div α] [NatCast α] [Neg α]
    (hformat : (HostFloat.format α).isIEEE = true)
    (hofRat : ∀ q : ℚ, Model.isFinite (HostFloat.toModel (HostFloat.ofRat q : α)) =
        Model.isFinite (Model.ofRat (HostFloat.format α) q) ∧
      Model.toReal (HostFloat.toModel (HostFloat.ofRat q : α)) =
        Model.toReal (Model.ofRat (HostFloat.format α) q))
    (input : CoefficientTree 0) {result : α}
    (accepted : enclosedLog? (ops := QuotientArithmetic.native) input = some result) :
    Model.isFinite (HostFloat.toModel result) = true ∧ Model.toReal (HostFloat.toModel result) =
      Model.roundAt (HostFloat.format α) (Real.log (input.primal : ℝ)) := by
  obtain ⟨bounds, contained, lowerDecoded, upper, shared, upperDecoded, resultEncoded,
    upperEncoded⟩ := Numeric.enclosedLog?_eq_some (ops := QuotientArithmetic.native) input accepted
  cases input with | scalar q => ?_
  cases bounds with | scalar I => ?_
  change some (HostFloat.ofRat I.lo) = some result at lowerDecoded
  change some (HostFloat.ofRat I.hi) = some upper at upperDecoded
  cases Option.some.inj lowerDecoded
  cases Option.some.inj upperDecoded
  change (Model.toRat? (HostFloat.toModel (HostFloat.ofRat I.lo : α))).map
    Coefficients.scalar = some shared at resultEncoded
  change (Model.toRat? (HostFloat.toModel (HostFloat.ofRat I.hi : α))).map
    Coefficients.scalar = some shared at upperEncoded
  cases shared with | scalar s => ?_
  obtain ⟨lo, hlo, hlos⟩ := Option.map_eq_some_iff.mp resultEncoded
  obtain ⟨hi, hhi, hhis⟩ := Option.map_eq_some_iff.mp upperEncoded
  cases Coefficients.scalar.inj hlos
  cases Coefficients.scalar.inj hhis
  have hbounds : (I.lo : ℝ) ≤ Real.log (q : ℝ) ∧ Real.log (q : ℝ) ≤ (I.hi : ℝ) :=
    (FloatLib.Numerics.Interval.containsReal_some_iff I _).mp contained
  obtain ⟨sameFiniteLo, sameRealLo⟩ := hofRat I.lo
  obtain ⟨sameFiniteHi, sameRealHi⟩ := hofRat I.hi
  have finiteLo := sameFiniteLo ▸ Model.Algebraic.isFinite_of_toRat?_eq_some hlo
  have finiteHi := sameFiniteHi ▸ Model.Algebraic.isFinite_of_toRat?_eq_some hhi
  have realLo := sameRealLo ▸ Model.Algebraic.toReal_of_toRat?_eq_some hlo
  have realHi := sameRealHi ▸ Model.Algebraic.toReal_of_toRat?_eq_some hhi
  refine ⟨sameFiniteLo.trans finiteLo, sameRealLo.trans ?_⟩
  exact model_endpoint_rounding hformat hbounds.1 hbounds.2 finiteLo finiteHi
    (realLo.trans realHi.symm)

with_float_twin
/-- A logarithm that native `Float32` arithmetic computes imports as a finite binary32 value, the
logarithm of its argument rounded once. -/
theorem ofFloat32_enclosedLog (input : CoefficientTree 0) {result : Float32}
    (accepted : enclosedLog? (α := Float32) input = some result) :
    isFinite (ofFloat32 result : Binary32) = true ∧ toReal (ofFloat32 result : Binary32) =
      Model.roundAt FloatFormat.binary32 (Real.log (input.primal : ℝ)) :=
  hostFloat_enclosedLog (by decide) (fun q => by
    have h := ofFloat32_hostOfRat q
    unfold isFinite toReal at h
    rw [ExecFloat.Binary.toModel_ofRat] at h
    exact h) input accepted

with_float_twin
/-- The rational of a finite native `Float32` value, or `0`, as a real: the real value of its
import. -/
@[roundoff_rule] theorem cast_toRat_hostToModel_float32 (x : Float32) :
    (((Model.toRat? (HostFloat.toModel x)).getD 0 : ℚ) : ℝ) = toReal (ofFloat32 x : Binary32) :=
  Model.cast_toRat_eq_toReal _

with_float_twin
/-- The model of a native `Float32` value has the real value of its import. -/
@[roundoff_rule] theorem toReal_hostToModel_float32 (x : Float32) :
    Model.toReal (HostFloat.toModel x) = toReal (ofFloat32 x : Binary32) := rfl

with_float_twin
/-- `log1p` of native `Float32` values, as their exact sum's logarithm computes it, imports within
half a unit in the last place of the logarithm of the sum of their imports. -/
@[roundoff_rule] theorem abs_enclosedLog_ofFloat32_sub_le (x y : Float32)
    (found : (enclosedLog? (α := Float32) (CoefficientTree.add
      (.scalar ((Model.toRat? (HostFloat.toModel x)).getD 0))
      (.scalar ((Model.toRat? (HostFloat.toModel y)).getD 0)))).isSome) :
    |toReal (ofFloat32 ((enclosedLog? (α := Float32) (CoefficientTree.add
        (.scalar ((Model.toRat? (HostFloat.toModel x)).getD 0))
        (.scalar ((Model.toRat? (HostFloat.toModel y)).getD 0)))).get found) : Binary32) -
      Real.log (toReal (ofFloat32 x : Binary32) + toReal (ofFloat32 y : Binary32))| ≤
      Model.halfUlpAt FloatFormat.binary32
        (Real.log (toReal (ofFloat32 x : Binary32) + toReal (ofFloat32 y : Binary32))) := by
  rw [(ofFloat32_enclosedLog _ (Option.eq_some_of_isSome found)).2]
  change |Model.roundAt FloatFormat.binary32 (Real.log
      (((((Model.toRat? (HostFloat.toModel x)).getD 0) +
        (Model.toRat? (HostFloat.toModel y)).getD 0 : ℚ)) : ℝ)) - _| ≤ _
  rw [Rat.cast_add, cast_toRat_hostToModel_float32, cast_toRat_hostToModel_float32]
  exact Model.abs_roundAt_sub_le _ _

with_float_twin
/-- A logarithm that native `Float32` arithmetic computes imports as a finite value. -/
@[roundoff_rule] theorem isFinite_enclosedLog_ofFloat32 (input : CoefficientTree 0)
    (found : (enclosedLog? (α := Float32) input).isSome) :
    isFinite (ofFloat32 ((enclosedLog? (α := Float32) input).get found) : Binary32) = true :=
  (ofFloat32_enclosedLog _ (Option.eq_some_of_isSome found)).1

/-- A native `Float32` value that eliminates an option imports as the elimination of the imports,
whose cases the analysis then reads as it reads those of binary32 values. -/
@[roundoff_rule] theorem toReal_ofFloat32_elim {α : Type*} (o : Option α) (a : Float32)
    (f : α → Float32) :
    toReal (ofFloat32 (o.elim a f) : Binary32) =
      toReal (o.elim (ofFloat32 a : Binary32) fun m => ofFloat32 (f m) : Binary32) := by
  cases o <;> rfl

with_float_twin
/-- A present native `Float32` value with a default imports as the value. -/
@[roundoff_rule] theorem toReal_ofFloat32_getD_some (v d : Float32) :
    toReal (ofFloat32 ((some v).getD d) : Binary32) = toReal (ofFloat32 v : Binary32) := rfl

with_float_twin
/-- A present finite native `Float32` value with a default imports as a finite value. -/
@[roundoff_rule] theorem isFinite_ofFloat32_getD_some {v d : Float32}
    (hv : isFinite (ofFloat32 v : Binary32) = true) :
    isFinite (ofFloat32 ((some v).getD d) : Binary32) = true := hv

with_float_twin
/-- An entry of a native `Float32` vector imports as its first entry at index `0` and as the entry
of its tail below the index otherwise, so that an entry at a literal index is that entry. -/
@[roundoff_rule] theorem toReal_ofFloat32_cases {n : Nat} (a : Float32) (f : Fin n → Float32)
    (i : Fin (n + 1)) :
    toReal (ofFloat32 (Fin.cases (motive := fun _ => Float32) a f i) : Binary32) =
      if h : i = 0 then toReal (ofFloat32 a : Binary32)
      else toReal (ofFloat32 (f (i.pred h)) : Binary32) := by
  split
  · subst_vars; rfl
  · rename_i h
    conv_lhs => rw [← Fin.succ_pred i h]
    rfl

with_float_twin
/-- A native binary32 quotient by a nonzero count imports as the configured quotient of the
import by the count where that is finite: up to `2 ^ p`, for the precision `p`, the count converts
exactly and the host division rounds the exact quotient once, as the configured quotient does, and
above it both round the rational value of the operand divided by the count, or keep a zero. -/
theorem ofFloat32_divNat {x : Float32} {n : ℕ} (hn : (n : ℝ) ≠ 0)
    (hresult : isFinite (Algebraic.divNat (ofFloat32 x : Binary32) n) = true) :
    isFinite (ofFloat32 (Algebraic.divNat x n) : Binary32) = true ∧
      toReal (ofFloat32 (Algebraic.divNat x n) : Binary32) =
        toReal (Algebraic.divNat (ofFloat32 x : Binary32) n) := by
  have hformat : FloatFormat.binary32.isIEEE = true := by decide
  have hx := isFinite_of_isFinite_divNat hformat hn hresult
  have hn0 : n ≠ 0 := Nat.cast_ne_zero.mp hn
  change isFinite (ofFloat32 (HostFloat.divNat x n) : Binary32) = true ∧
    toReal (ofFloat32 (HostFloat.divNat x n) : Binary32) = _
  unfold HostFloat.divNat
  split
  · rename_i hsmall
    replace hsmall : n ≤ 2 ^ (FloatFormat.binary32.fracWidth + 1) := hsmall
    have hnative : (Float32.ofNat n).isFinite = true := by
      rw [← ExecFloat.Binary.isFinite_ofFloat32]
      unfold isFinite
      rw [ExecFloat.Binary.ofFloat32_ofNat, ExecFloat.Binary.toModel_ofRat]
      exact (ofRat_natCast_exact hformat two_pow_precision_le_posMaxFinite_binary32 hsmall).1
    obtain ⟨hfinite, hvalue⟩ := div_ofRat_count hformat
      two_pow_precision_le_posMaxFinite_binary32 hx hsmall hn0
    have hdiv : toReal (Algebraic.divNat (ofFloat32 x : Binary32) n) =
        Model.roundAt FloatFormat.binary32 (toReal (ofFloat32 x : Binary32) / n) :=
      toReal_divNat hformat hn hx
    rw [hdiv]
    change isFinite (ofFloat32 (x / Float32.ofNat n) : Binary32) = true ∧
      toReal (ofFloat32 (x / Float32.ofNat n) : Binary32) = _
    unfold isFinite toReal
    rw [ExecFloat.Binary.toModel_ofFloat32_div_of_isFinite _ _
      ((ExecFloat.Binary.isFinite_ofFloat32 x).symm.trans hx) hnative,
      ExecFloat.Binary.ofFloat32_ofNat, ExecFloat.Binary.toModel_ofRat]
    exact ⟨hfinite, hvalue⟩
  · obtain ⟨q, hq, -⟩ := Model.Algebraic.exists_toRat?_of_isFinite hx
    have heq : Algebraic.divNat (ofFloat32 x : Binary32) n =
        if q = 0 then (ofFloat32 x : Binary32) else ofRat (q / n) := divNat_eq_of_toRat? hn0 hq
    rw [heq] at hresult ⊢
    rw [show Model.toRat? (HostFloat.toModel x) = some q from hq]
    by_cases hzero : q = 0
    · simp only [hzero, ↓reduceIte, and_true]
      exact hx
    · simp only [hzero, ↓reduceIte] at hresult ⊢
      unfold isFinite at hresult
      rw [ExecFloat.Binary.toModel_ofRat] at hresult
      refine ⟨(isFinite_ofFloat32_hostOfModel _).trans hresult,
        (toReal_ofFloat32_hostOfModel _).trans ?_⟩
      unfold toReal
      rw [ExecFloat.Binary.toModel_ofRat]
      rfl

with_float_twin
/-- The import of a native binary32 quotient by a nonzero count has the real value of the
configured quotient of the import by the count, where that is finite. -/
@[roundoff_rule] theorem toReal_ofFloat32_divNat {x : Float32} {n : ℕ} (hn : (n : ℝ) ≠ 0)
    (hresult : isFinite (Algebraic.divNat (ofFloat32 x : Binary32) n) = true) :
    toReal (ofFloat32 (Algebraic.divNat x n) : Binary32) =
      toReal (Algebraic.divNat (ofFloat32 x : Binary32) n) :=
  (ofFloat32_divNat hn hresult).2

with_float_twin
/-- The import of a native binary32 quotient by a nonzero count is finite when the configured
quotient of the import by the count is. -/
@[roundoff_rule] theorem isFinite_ofFloat32_divNat {x : Float32} {n : ℕ} (hn : (n : ℝ) ≠ 0)
    (hresult : isFinite (Algebraic.divNat (ofFloat32 x : Binary32) n) = true) :
    isFinite (ofFloat32 (Algebraic.divNat x n) : Binary32) = true :=
  (ofFloat32_divNat hn hresult).1

end TorchLean.Roundoff

end

public meta section

namespace TorchLean.Roundoff

open Lean Meta
open FloatLib.Floats.Formats.BinaryInterchange.Roundoff

/-- A native `Float32` or `Float` cast of index data (`indexClosed`) is core's `Float32.ofNat` or
`Float.ofNat` of it, which FloatLib reads as the configured conversion of the natural. The cast
must be the one of `Numeric/Quotient.lean`, as a `Context`'s is; a count that compares values
stays a cast, since FloatLib trusts only its own comparisons. -/
def nativeNatCast : Simp.DSimproc := fun expression => do
  unless expression.isAppOfArity ``Nat.cast 3 do return .continue
  let some (ofNat, canonical) := if (expression.getArg! 0).isConstOf ``Float32 then
      some (``Float32.ofNat, ``TorchLean.instNatCastFloat32)
    else if (expression.getArg! 0).isConstOf ``Float then
      some (``Float.ofNat, ``TorchLean.instNatCastFloat)
    else none | return .continue
  unless ← withReducibleAndInstances (isDefEq (expression.getArg! 1) (mkConst canonical)) do
    return .continue
  let count := expression.appArg!
  unless ← indexClosed count do return .continue
  return .done (mkApp (mkConst ofNat) count)

/-- The native casts of index data for `roundoff`: `nativeNatCast` reads such a cast as core's
`ofNat`, and FloatLib's `ofFloat32_ofNat` and `ofFloat_ofNat` decode the import of an `ofNat` as
the configured conversion of the natural. -/
def nativeNatCasts : Extension where
  procedures := #[(``nativeNatCast, true, .inr nativeNatCast)]
  decodingRewrites := #[``FloatLib.Floats.ExecFloat.Binary.ofFloat32_ofNat,
    ``FloatLib.Floats.ExecFloat.Binary.ofFloat_ofNat]

attribute [roundoff_extension] nativeNatCasts

/-- The tie tests of the maximum and minimum folds of `reduce` and `scatter` in native `Float32` as
core's `==` and `<` tests of the folded entries, program rewrites at the default priority. -/
def nativeTieReads : Extension where
  programRewrites := #[(``isExtremumTie_foldl_maximum_float32, eval_prio default),
    (``isExtremumTie_foldl_minimum_float32, eval_prio default),
    (``isExtremumTie_scatterMax_float32, eval_prio default),
    (``isExtremumTie_scatterMin_float32, eval_prio default)]

attribute [roundoff_extension] nativeTieReads

end TorchLean.Roundoff
