/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Json
public import TorchLean.Tensor.Constructors.Checked
public import TorchLean.Verify.CROWN.BoundOps
public import TorchLean.Verify.CROWN.FlatBox
public import TorchLean.Verify.Certificate.DecimalJSON
public import TorchLean.Verify.DecimalRounding

/-!
# JSON of verification certificates

The verification tools share these certificate readers: rationals, boxes and schema strings, read
from the exact-decimal JSON values of `TorchLean.Certificate.DecimalJson`, and checked documents of
Lean's `Json`. A reader with a `ctx` argument starts its errors with it, the path of the value read,
such as `leaf.lb[0]`.

- `Value.rat` reads a JSON decimal as the exact rational it denotes, `Value.rats` an
  array of JSON decimals, and `parseRatString` a rational written `n` or `n/d`.
- `CROWN.FlatBox.parse` reads a finite box in endpoint (`lo`, `hi`) or center-radius (`center`,
  `eps`) notation as a flat box of binary64 values, each endpoint rounded once outward, and
  `FlatBox.parseEndpoints` reads endpoint notation only, as exact rationals. Both check the
  lengths and the order of the endpoints once, in `FlatBox.ofEndpoints`.
- `expectFormat` checks the `format` string of an artifact.
- `isAccepted` accepts a document that decodes to a value passing a check. `readText` reads JSON
  text once, with `Certificate.DecimalJson.parse`, as a Lean document (`ofValue`, numbers by
  `ofDecimal`), and `checkText` decodes and checks it, returning the value or why the text is
  rejected. `isAccepted_sound` and `checkText_sound` prove that the value has the checked property.
-/

@[expose] public section

namespace TorchLean

open Lean
open Lean.Json
open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)
open FloatLib.Floats.Formats.BinaryInterchange.Model (IEEERoundingMode)
open Certificate.DecimalJson (Value)
open FloatLib.Numerics.DecimalText (Decimal)

namespace Certificate.DecimalJson.Value

/-- The exact rational of a JSON number, or of a string holding one. As in
`Certificate.DecimalJson.Decimal.toRat?`, a nonzero decimal `m * 10 ^ e` with
`|e| > 2 ^ 11 + Nat.log2 m` is an error: its magnitude is below `10 ^ (-2048)` or above `10 ^ 2048`.
-/
def rat (ctx : String) (v : Value) : Except String Rat :=
  match v.decimal? with
  | none => .error s!"{ctx}: expected a number"
  | some d =>
      match Certificate.DecimalJson.Decimal.toRat? d with
      | some q => .ok q
      | none => .error s!"{ctx}: decimal exponent out of range"

/-- `Value.rat` returns `q` exactly when `v` holds a decimal whose `Decimal.toRat?` is `q`. -/
theorem rat_eq_ok_iff (ctx : String) {v : Value} {q : Rat} :
    Certificate.DecimalJson.Value.rat ctx v = .ok q ↔
      ∃ d, v.decimal? = some d ∧ Certificate.DecimalJson.Decimal.toRat? d = some q := by
  unfold Certificate.DecimalJson.Value.rat
  split
  · simp_all
  · split <;> simp_all

/-- The exact rationals of a JSON array of numbers, or of strings holding numbers, each read by
`Value.rat`. -/
def rats (ctx : String) (v : Value) : Except String (Array Rat) := do
  (← v.array ctx).mapIdxM fun i x => Certificate.DecimalJson.Value.rat s!"{ctx}[{i}]" x

end Certificate.DecimalJson.Value

namespace Json

/--
Parse an exact rational from its JSON string form, an integer or a fraction:

- integer: `"5"`, `"-3"`
- fraction: `"5/2"`, `"-7/10"`

The text holds only decimal digits, `-` and `/`, and the denominator must be a nonzero natural
number. Fractions carry any rational without a floating-point conversion, including values such as
`1/3` that have no finite decimal form.
-/
def parseRatString (s : String) : Except String Rat := do
  if s.isEmpty then
    throw "empty rational string"
  unless s.all fun c => c.isDigit || c == '-' || c == '/' do
    throw s!"invalid rational (expected n or n/d): '{s}'"
  match s.splitOn "/" with
  | [numStr] =>
      match numStr.toInt? with
      | some n => pure (Rat.ofInt n)
      | none => throw s!"invalid integer rational: '{s}'"
  | [numStr, denStr] =>
      let n ←
        match numStr.toInt? with
        | some n => pure n
        | none => throw s!"invalid numerator: '{numStr}'"
      let d ←
        match denStr.toNat? with
        | some d => pure d
        | none => throw s!"invalid denominator (expected Nat): '{denStr}'"
      if d = 0 then
        throw "invalid rational: denominator is 0"
      pure (mkRat n d)
  | _ =>
      throw s!"invalid rational (expected n or n/d): '{s}'"

end Json

namespace CROWN.FlatBox

/-- The flat box of length `dim` with the endpoint arrays `lo` and `hi`. Refused when an array does
not have `dim` entries, or when `ordered` fails at a coordinate. -/
def ofEndpoints {α : Type} [Storage α] [ToString α] (ctx : String) (dim : Nat) (lo hi : Array α)
    (ordered : α → α → Bool) : Except String (FlatBox α) := do
  let (some lo', some hi') := (Tensor.ofArray? [dim] lo, Tensor.ofArray? [dim] hi)
    | throw <| s!"{ctx}: dimension {dim} does not match endpoint lengths " ++
        s!"{lo.size} and {hi.size}"
  for i in List.finRange dim do
    unless ordered (lo'.getScalar i) (hi'.getScalar i) do
      throw s!"{ctx}: invalid interval at coordinate {i}: [{lo'.getScalar i}, {hi'.getScalar i}]"
  pure ⟨dim, lo', hi'⟩

/--
Parse a finite axis-aligned region written as `{lo, hi}` or as `{center, eps}`.

An absent `dim` is inferred from the endpoint or center array, and a present one must be a natural
number equal to the endpoint lengths. Each endpoint is rounded once outward into host binary64.
Endpoint notation rounds `lo` down and `hi` up with `DecimalRounding.float`, and `{center, eps}`
forms `center - eps` and `center + eps` exactly from the decimals and rounds them down and up with
`Model.ofRat`. The box read therefore contains the decimal box the artifact states
(`DecimalRounding.toEReal_convertDecimalText_down_le`, `Model.toEReal_ofRat_down_le` and their
upward forms). The parser rejects negative radii, endpoints that round to non-finite values, mixed
or incomplete schemas, and coordinates whose lower decimal exceeds the upper one, compared exactly
before rounding, so that `lo = [1.0000000000000001]` and `hi = [1]` are not read as the point `1`.
Every box it returns has passed `FlatBox.ofEndpoints`. `FlatBox.parseEndpoints` reads the endpoint
schema as exact rationals instead.
-/
def parse (ctx : String) (v : Value) : Except String (FlatBox Float) := do
  let decimals (ctx : String) (v : Value) : Except String (Array Decimal) := do
    (← v.array ctx).mapIdxM fun i x =>
      match x.decimal? with
      | some d => .ok d
      | none => .error s!"{ctx}[{i}]: expected a decimal"
  let endpoints (ctx : String) (mode : IEEERoundingMode) (ds : Array Decimal) :
      Except String (Array Float) :=
    ds.mapIdxM fun i d =>
      let f := DecimalRounding.float mode d
      if f.isFinite then .ok f else .error s!"{ctx}[{i}]: expected finite float"
  let toBinary64 (mode : IEEERoundingMode) (q : Rat) : Float :=
    ExecFloat.Binary.toFloat (ExecFloat.Binary.ofModel
      (Model.ofRat FloatFormat.binary64 q (mode := mode)) : FloatLib.Floats.Binary64)
  let declaredDim? ← (← v.field? "dim" ctx).mapM (·.nat s!"{ctx}.dim")
  let lo? ← v.field? "lo" ctx
  let hi? ← v.field? "hi" ctx
  let center? ← v.field? "center" ctx
  let eps? ← v.field? "eps" ctx
  let (dim, lo, hi) ← match lo?, hi?, center?, eps? with
  | some loV, some hiV, none, none =>
      let loDecimals ← decimals s!"{ctx}.lo" loV
      let hiDecimals ← decimals s!"{ctx}.hi" hiV
      if let some i := (loDecimals.zip hiDecimals).findIdx? fun (l, h) =>
          !Certificate.DecimalJson.Decimal.isLE l h then
        throw s!"{ctx}: coordinate {i} has its lower endpoint above its upper endpoint"
      let lo ← endpoints s!"{ctx}.lo" .down loDecimals
      let hi ← endpoints s!"{ctx}.hi" .up hiDecimals
      pure (declaredDim?.getD lo.size, lo, hi)
  | none, none, some centerV, some epsV =>
      let center ← Certificate.DecimalJson.Value.rats s!"{ctx}.center" centerV
      let radius ← Certificate.DecimalJson.Value.rat s!"{ctx}.eps" epsV
      unless 0 ≤ radius do
        throw s!"{ctx}.eps: expected a nonnegative radius, got {radius}"
      pure
        (declaredDim?.getD center.size,
          center.map fun c => toBinary64 .down (c - radius),
          center.map fun c => toBinary64 .up (c + radius))
  | some _, none, _, _ =>
      throw s!"{ctx}: field `lo` requires a matching `hi` field"
  | none, some _, _, _ =>
      throw s!"{ctx}: field `hi` requires a matching `lo` field"
  | some _, some _, _, _ =>
      throw s!"{ctx}: endpoint fields (`lo`, `hi`) cannot be combined with `center` or `eps`"
  | none, none, some _, none =>
      throw s!"{ctx}: field `center` requires a matching `eps` field"
  | none, none, none, some _ =>
      throw s!"{ctx}: field `eps` requires either `center` or endpoint fields"
  | none, none, none, none =>
      throw s!"{ctx}: expected either (`lo`, `hi`) or (`center`, `eps`)"
  ofEndpoints ctx dim lo hi fun lo hi => lo.isFinite && hi.isFinite && lo <= hi

/--
Parse the endpoint-only schema `{lo, hi}`, with an optional matching `dim` field, keeping each
endpoint as the exact rational its JSON decimal denotes.
-/
def parseEndpoints (ctx : String) (v : Value) : Except String (FlatBox Rat) := do
  if (← v.field? "center" ctx).isSome || (← v.field? "eps" ctx).isSome then
    throw s!"{ctx}: expected endpoint fields (`lo`, `hi`), not `center` or `eps`"
  let declaredDim? ← (← v.field? "dim" ctx).mapM (·.nat s!"{ctx}.dim")
  let lo ← Certificate.DecimalJson.Value.rats s!"{ctx}.lo" (← v.field "lo" ctx)
  let hi ← Certificate.DecimalJson.Value.rats s!"{ctx}.hi" (← v.field "hi" ctx)
  ofEndpoints ctx (declaredDim?.getD lo.size) lo hi fun lo hi => decide (lo ≤ hi)

end CROWN.FlatBox

namespace Json

/-- Require the `format` string of an artifact to be the schema string `expected`, naming the
artifact by `ctx` in the error. -/
def expectFormat (format expected : String) (ctx : String := "top-level") : Except String Unit :=
  if format = expected then .ok ()
  else .error s!"{ctx}.format: unsupported format `{format}` (expected `{expected}`)"

/-- `expectFormat` accepts exactly the format string `expected`. -/
theorem expectFormat_eq_ok_iff {format expected : String} (ctx : String) :
    expectFormat format expected ctx = .ok () ↔ format = expected := by
  unfold expectFormat
  split <;> simp_all

/-! ## Checked documents -/

/-- `isAccepted decode check j` decodes `j` and runs `check` on the value. A document that fails
to decode is rejected. -/
def isAccepted {β : Type} (decode : Json → Except String β) (check : β → Bool) (j : Json) :
    Bool :=
  match decode j with
  | .error _ => false
  | .ok value => check value

/-- If `check` is sound for `P`, every document accepted by `isAccepted decode check` decodes to
a value satisfying `P`. -/
theorem isAccepted_sound {β : Type} {decode : Json → Except String β} {check : β → Bool}
    {P : β → Prop} (check_sound : ∀ value, check value = true → P value) {j : Json}
    (h : isAccepted decode check j = true) : ∃ value, decode j = .ok value ∧ P value := by
  unfold isAccepted at h
  cases hd : decode j with
  | error error => simp [hd] at h
  | ok value => exact ⟨value, rfl, check_sound value (by simpa [hd] using h)⟩

/-- The Lean JSON number of the decimal `d`, built as `Lean.Json.parse` builds the number of a
literal: its mantissa is an integer, so `-0` is `0`, and a positive exponent is multiplied into it,
rejected above `100000` as `Lean.Json.parse` rejects a written exponent above it. No theorem states
that the two agree. `Certificate.DecimalJson.parse` rejects a written exponent above `100000`, so
the decimals it reads have no larger exponent. -/
def ofDecimal (d : Decimal) : Except String JsonNumber :=
  let mantissa : Int := if d.negative then -(d.significand : Int) else d.significand
  if d.exponent ≤ 0 then pure ⟨mantissa, d.exponent.natAbs⟩
  else if 100000 < d.exponent then throw "exponent too large"
  else pure ⟨mantissa * (10 ^ d.exponent.toNat : Nat), 0⟩

/-- The Lean JSON document of the exact tree `v`, built as `Lean.Json.parse` builds the document of
text that `Certificate.DecimalJson.parse` reads as `v`: each number by `ofDecimal`, and each object
with its fields, whose keys the exact tree holds once each, in a map. That the two agree is a
property of this construction, neither proved nor tested: the loops of `Lean.Json.parse` are
`partial` definitions, which have no equations, so no theorem can state what it returns. -/
def ofValue : Certificate.DecimalJson.Value → Except String Json
  | .null => pure .null
  | .bool b => pure (.bool b)
  | .num d => .num <$> ofDecimal d
  | .str s => pure (.str s)
  | .arr xs => .arr <$> xs.mapM ofValue
  | .obj fields => do
      let fields ← fields.mapM fun field => do pure (field.1, ← ofValue field.2)
      pure (Json.mkObj fields.toList)
decreasing_by
  all_goals simp_wf
  · have := Array.sizeOf_lt_of_mem ‹_ ∈ xs›
    omega
  · have := Array.sizeOf_lt_of_mem ‹field ∈ fields›
    cases field
    simp only [Prod.mk.sizeOf_spec] at this ⊢
    omega

/-- JSON text read once, by `Certificate.DecimalJson.parse`, which rejects a syntax error, a
repeated object key and a written exponent above `100000`, as a Lean JSON document (`ofValue`).
The theorems on text, such as `checkText_sound`, state `readText source = .ok j`, not
`Lean.Json.parse source = .ok j`. -/
def readText (source : String) : Except String Json := do
  ofValue (← Certificate.DecimalJson.parse source)

/-- Read JSON text (`readText`), decode it and check the value: the value when `check` accepts it,
or why the text is rejected, which is the reading error after `invalid JSON: `, the decoding error,
or `reason value` for a decoded value that `check` rejects. -/
def checkText {β : Type} (decode : Json → Except String β) (check : β → Bool)
    (reason : β → String) (source : String) : Except String β := do
  let value ← decode (← (readText source).mapError (s!"invalid JSON: {·}"))
  unless check value do throw (reason value)
  pure value

/-- If `check` is sound for `P`, a value that `checkText` accepts is decoded from the document read
from the text and satisfies `P`. -/
theorem checkText_sound {β : Type} {decode : Json → Except String β} {check : β → Bool}
    {reason : β → String} {P : β → Prop} (check_sound : ∀ value, check value = true → P value)
    {source : String} {value : β} (h : checkText decode check reason source = .ok value) :
    ∃ j, readText source = .ok j ∧ decode j = .ok value ∧ P value := by
  unfold checkText at h
  cases hr : readText source with
  | error e => simp [hr, Except.mapError, bind, Except.bind] at h
  | ok j =>
      simp only [hr, Except.mapError, bind, Except.bind] at h
      cases hd : decode j with
      | error e => simp [hd] at h
      | ok v =>
          simp only [hd] at h
          by_cases hc : check v = true
          · simp [hc, pure, Except.pure] at h
            subst h
            exact ⟨j, rfl, hd, check_sound v hc⟩
          · simp [hc, throw, throwThe, MonadExceptOf.throw] at h

/-- If `check` is sound for `P` and `checkText` accepts the text (`Except.isOk`), the text reads to
a document that decodes to a value satisfying `P` (`checkText_sound`). -/
theorem checkText_isOk_sound {β : Type} {decode : Json → Except String β} {check : β → Bool}
    {reason : β → String} {P : β → Prop} (check_sound : ∀ value, check value = true → P value)
    {source : String} (h : (checkText decode check reason source).isOk = true) :
    ∃ j value, readText source = .ok j ∧ decode j = .ok value ∧ P value := by
  cases hc : checkText decode check reason source with
  | error e => simp [hc, Except.isOk, Except.toBool] at h
  | ok value =>
      obtain ⟨j, hr, hd, hp⟩ := checkText_sound check_sound hc
      exact ⟨j, value, hr, hd, hp⟩

end Json

end TorchLean
