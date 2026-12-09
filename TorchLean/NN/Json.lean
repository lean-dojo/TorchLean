/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Constructors
public import FloatLib.Floats.Formats.BinaryInterchange.Rounding.Mode
public import Lean.Data.Json.FromToJson.Basic
public import Lean.Data.Json.Parser
import all Lean.Data.Json.Basic
import Std.Data.TreeMap.Raw.Lemmas
import all Lean.Data.Json.FromToJson.Basic

/-!
# JSON of artifacts

The JSON readers that the artifact importers, certificate checkers, training logs and RL bridges
share, and the JSON writer of rounding directions. A reader's error messages name its `ctx`
argument, the caller's prefix if any and the path of the value read, such as
`"RL boundary: transition.action"`.

`nat`, `string`, `array`, `object`, `field`, `nats`, `shape`, `shapes` and the `...Field` forms
read naturals, strings, arrays, objects, fields and shapes and name the JSON they rejected, and
`exactObject` reads an object with exactly the given keys. A `NatPolicy` says which spellings of a
natural number `nat` reads (`3.0`, `"3"`) and which values (below a bound, exact in binary64); the
default reads every JSON number whose value is a natural number. `asFloat?` reads a float from a
number or a numeric string, `finiteFloat` and its array and matrix forms require it finite, `float`
also reads the strings `NaN`, `Infinity` and `-Infinity`, `floatNumber` reads only a number, and
`floatField` reads a number field. `tensorOf` reads a tensor of a given shape from nested arrays,
each scalar with a given reader, such as `floatNumber`.
`readFile` reads and parses a JSON file with Lean's `Json.parse`, which rejects an object that
repeats a key. `rounding` reads the rounding direction of a conversion, every `IEEERoundingMode`
constructor by its name in `ofRounding`.

`rounding_ofRounding` proves that `rounding` returns what `ofRounding` wrote, and `nat_toJson`
(under every policy that admits the natural), `nats_toJson` and `shape_toJson` prove the same for
the Lean JSON of naturals and shapes. The round
trips are stated for JSON values, not for their text.
-/

@[expose] public section

namespace TorchLean.Json

open Lean
open FloatLib.Floats.Formats.BinaryInterchange

/-- A uniform "wrong JSON shape" error, so import failures all read the same way. -/
def typeError {α : Type} (ctx expected : String) (j : Json) : Except String α :=
  .error s!"JSON: {ctx}: expected {expected}, got {j}"

/-- Which JSON values `nat` reads as natural numbers. Every policy reads a number without decimal
places whose value is a natural number, such as `3` or `1e3`, and rejects fractions and negative
numbers. The fields add the other spellings and restrict the values. -/
structure NatPolicy where
  /-- Also read a number written with decimal places whose value is a natural number, such as `3.0`
  (a nonzero `JsonNumber.exponent`). -/
  decimalPlaces : Bool := true
  /-- Also read a string that `String.toNat?` reads, such as `"3"`. -/
  digitString : Bool := false
  /-- Read only the naturals below this bound. -/
  bound : Option Nat := none
  /-- Read only the naturals that binary64 represents exactly (`binary64Exact`). -/
  binary64 : Bool := false

/-- Whether binary64 represents the natural number `value` exactly: `value` is below `2 ^ 1024`
and holds at most 53 significant bits, so its bits below the top 53 are zero. -/
def binary64Exact (value : Nat) : Bool :=
  value < 2 ^ 1024 && value % 2 ^ (value.log2 - 52) == 0

namespace NatPolicy

/-- The natural number that `j` spells under `policy`, before its bound and representation are
checked. -/
def read? (policy : NatPolicy) : Json → Option Nat
  | .num n =>
      let rec
        /-- `some (value / 10 ^ k)` for the second argument `k` when `10 ^ k` divides `value`, and
        `none` otherwise. -/
        integral (value : Nat) : Nat → Option Nat
          | 0 => some value
          | places + 1 =>
              if value = 0 then some 0
              else if value % 10 = 0 then integral (value / 10) places
              else none
      if n.mantissa < 0 || (!policy.decimalPlaces && n.exponent != 0) then none
      else integral n.mantissa.toNat n.exponent
  | .str text => if policy.digitString then text.toNat? else none
  | _ => none

/-- Whether `policy` reads the natural number `value` once spelled: below its bound, and exactly
representable in binary64 when it asks so. -/
def admits (policy : NatPolicy) (value : Nat) : Bool :=
  policy.bound.all (value < ·) && (!policy.binary64 || binary64Exact value)

/-- The default policy reads every natural number. -/
@[simp] theorem admits_default (value : Nat) : ({} : NatPolicy).admits value = true := rfl

/-- The values `policy` reads, as its errors name them. -/
def describe (policy : NatPolicy) : String :=
  "natural number" ++ (policy.bound.map fun bound => s!" below {bound}").getD "" ++
    (if policy.binary64 then " that binary64 represents exactly" else "")

end NatPolicy

/-- Read a natural number from a JSON value under `policy`, by default from any JSON number whose
value is a natural number, such as `3` or `3.0`. -/
def nat (ctx : String) (j : Json) (policy : NatPolicy := {}) : Except String Nat :=
  match (policy.read? j).filter policy.admits with
  | some value => .ok value
  | none => typeError ctx policy.describe j

/-- Decode a JSON value as a string, reporting the importing context on mismatch. -/
def string (ctx : String) : Json → Except String String
  | .str s => .ok s
  | j => typeError ctx "string" j

/-- Decode a JSON value as an array, reporting the importing context on mismatch. -/
def array (ctx : String) : Json → Except String (Array Json)
  | .arr xs => .ok xs
  | j => typeError ctx "array" j

/-- Decode a JSON value as an object. -/
def object (ctx : String) : Json → Except String (Std.TreeMap.Raw String Json)
  | .obj o => .ok o
  | j => typeError ctx "object" j

/-- Read a required object field. -/
def field (ctx key : String) (o : Std.TreeMap.Raw String Json) : Except String Json :=
  match o.get? key with
  | some j => .ok j
  | none => .error s!"JSON: {ctx}: missing field `{key}`"

/-- Parse a JSON array of natural numbers. -/
def nats (ctx : String) (j : Json) : Except String (Array Nat) := do
  let xs ← array ctx j
  xs.mapM (nat ctx)

/--
Parse a shape encoded as a dimension list.

Examples:
- `[]` means scalar,
- `[4]` means `Shape.dim 4 Shape.scalar`,
- `[2, 3]` means `Shape.dim 2 (Shape.dim 3 Shape.scalar)`.
-/
def shape (ctx : String) (j : Json) : Except String Shape := do
  pure (← nats ctx j).toList

/-- Read a natural-number field of an object. -/
def natField (ctx key : String) (o : Std.TreeMap.Raw String Json) :
    Except String Nat := do
  nat s!"{ctx}.{key}" (← field ctx key o)

/-- Read a Boolean field of an object. -/
def boolField (ctx key : String) (o : Std.TreeMap.Raw String Json) :
    Except String Bool := do
  match ← field ctx key o with
  | .bool b => pure b
  | bad => typeError s!"{ctx}.{key}" "boolean" bad

/-- Read a shape-valued field of an object. -/
def shapeField (ctx key : String) (o : Std.TreeMap.Raw String Json) :
    Except String Shape := do
  shape s!"{ctx}.{key}" (← field ctx key o)

/-- Read a natural-number array field of an object. -/
def natArrayField (ctx key : String) (o : Std.TreeMap.Raw String Json) :
    Except String (Array Nat) := do
  nats s!"{ctx}.{key}" (← field ctx key o)

/-- Read a `Float` from a JSON number with `JsonNumber.toFloat`, so the read is not guaranteed to
be bit-exact, and a negative zero (`-0.0` or `-0`) reads as `+0.0`. -/
def floatNumber (ctx : String) : Json → Except String Float
  | .num value => .ok value.toFloat
  | j => typeError ctx "number" j

/-- Read a number field of an object as a `Float` (`floatNumber`). -/
def floatField (ctx key : String) (o : Std.TreeMap.Raw String Json) : Except String Float := do
  floatNumber s!"{ctx}.{key}" (← field ctx key o)

/-- Parse a JSON array whose elements are shape arrays. -/
def shapes (ctx : String) (j : Json) : Except String (Array Shape) := do
  let xs ← array ctx j
  xs.mapM (shape ctx)

/-- Decode a JSON object whose keys are exactly the keys `keys`, which must be distinct. -/
def exactObject (ctx : String) (keys : List String) (json : Json) :
    Except String (Std.TreeMap.Raw String Json) := do
  let o ← object ctx json
  unless keys.Nodup && o.size = keys.length && keys.all o.contains do
    throw s!"IR import: {ctx}: expected exactly the keys {keys}, got {json.compress}"
  pure o

/-- The `Float` of a JSON number, or of a string holding a JSON number. A negative zero reads as
`+0.0` (`Lean.JsonNumber` stores an `Int` mantissa). -/
def asFloat? : Json → Option Float
  | .num n => some n.toFloat
  | .str s =>
      match Json.parse s with
      | .ok (.num n) => some n.toFloat
      | _ => none
  | _ => none

/-- Read a finite `Float` from a JSON number or a string holding one (`asFloat?`). -/
def finiteFloat (ctx : String) (j : Json) : Except String Float :=
  match (asFloat? j).filter Float.isFinite with
  | some x => .ok x
  | none => .error s!"JSON: {ctx}: expected finite float"

/-- Read an array of finite floats (`finiteFloat`), naming each entry's index in errors. -/
def finiteFloats (ctx : String) (j : Json) : Except String (Array Float) := do
  (← array ctx j).mapIdxM fun i x => finiteFloat s!"{ctx}[{i}]" x

/-- Read an array of rows of finite floats (`finiteFloats`). -/
def finiteFloatMatrix (ctx : String) (j : Json) : Except String (Array (Array Float)) := do
  (← array ctx j).mapIdxM fun i row => finiteFloats s!"{ctx}[{i}]" row

/-- Read a `Float` from a JSON number, a string holding a JSON number (`asFloat?`), or one of the
strings `"NaN"`, `"Infinity"` and `"-Infinity"`. -/
def float (ctx : String) (j : Json) : Except String Float :=
  match j, asFloat? j with
  | .str "NaN", _ => .ok (0.0 / 0.0)
  | .str "Infinity", _ => .ok (1.0 / 0.0)
  | .str "-Infinity", _ => .ok (-1.0 / 0.0)
  | _, some x => .ok x
  | _, none => typeError ctx "number" j

/-- Read a tensor of shape `s` from nested JSON arrays, each scalar with `read`: a scalar is a
value that `read` accepts, and `Shape.dim n s` an array of `n` entries that each encode `s`. An
error names the index path of the value it rejects, such as `ctx[1][0]`, the context that `read`
receives for that entry. `tensorOf floatNumber` reads a `Float` tensor from JSON numbers, and
`tensorOf finiteFloat` a finite one from numbers or numeric strings. -/
def tensorOf {α : Type} [Storage α] (read : String → Json → Except String α) (ctx : String) :
    (s : Shape) → Json → Except String (Tensor α s)
  | .scalar, j => Tensor.scalar <$> read ctx j
  | .dim n s, .arr xs =>
      if h : xs.size = n then
        Tensor.stackLeadingM fun i : Fin n =>
          tensorOf read s!"{ctx}[{i}]" s (xs[i.val]'(by simpa only [h] using i.isLt))
      else
        .error s!"JSON: {ctx}: expected an array of {n} entries, got {xs.size}"
  | .dim n _, j => typeError ctx s!"array of {n} entries" j

/-- Read and parse the JSON file at `path`. -/
def readFile (path : System.FilePath) : IO Json := do
  match Json.parse (← IO.FS.readFile path) with
  | .ok j => pure j
  | .error message => throw <| IO.userError s!"{path}: invalid JSON: {message}"

/-- The artifact name of a rounding direction: `nearestEven`, `nearestAway`, `towardZero`,
`towardPositiveInfinity` and `towardNegativeInfinity` for IEEE 754's rounding-direction attributes,
and `awayFromZero` for `away`, which is MPFR's `MPFR_RNDA` and has no IEEE 754 attribute. -/
def ofRounding : Model.IEEERoundingMode → Json
  | .nearest => "nearestEven"
  | .nearestAway => "nearestAway"
  | .towardZero => "towardZero"
  | .up => "towardPositiveInfinity"
  | .down => "towardNegativeInfinity"
  | .away => "awayFromZero"

/-- Read a rounding direction by its `ofRounding` name. Any other value fails, so an unknown
direction never falls back to a default. -/
def rounding (value : Json) : Except String Model.IEEERoundingMode := do
  match ← value.getStr? with
  | "nearestEven" => pure .nearest
  | "nearestAway" => pure .nearestAway
  | "towardZero" => pure .towardZero
  | "towardPositiveInfinity" => pure .up
  | "towardNegativeInfinity" => pure .down
  | "awayFromZero" => pure .away
  | name => throw s!"IR import: unsupported rounding direction {name}"

/-- Every rounding direction reads back from its name. -/
theorem rounding_ofRounding (mode : Model.IEEERoundingMode) :
    rounding (ofRounding mode) = .ok mode := by
  cases mode <;> rfl

/-- A field of an object built from a list with distinct keys is its value in the list. -/
theorem field_ofList {ctx k : String} {l : List (String × Json)} {v : Json}
    (distinct : l.Pairwise (fun a b => ¬ compare a.1 b.1 = .eq)) (mem : (k, v) ∈ l) :
    field ctx k (Std.TreeMap.Raw.ofList l compare) = .ok v := by
  unfold field
  rw [Std.TreeMap.Raw.get?_eq_getElem?,
    Std.TreeMap.Raw.getElem?_ofList_of_mem (k := k) (Std.ReflCmp.compare_self) distinct mem]

/-- An object built from a list with distinct keys has exactly the keys of the list. -/
theorem exactObject_ofList {ctx : String} {l : List (String × Json)} {keys : List String}
    (distinct : l.Pairwise (fun a b => ¬ compare a.1 b.1 = .eq)) (hkeys : l.map Prod.fst = keys) :
    exactObject ctx keys (.obj (Std.TreeMap.Raw.ofList l compare)) =
      .ok (Std.TreeMap.Raw.ofList l compare) := by
  subst hkeys
  have hnodup : (l.map Prod.fst).Nodup := by
    rw [List.Nodup, List.pairwise_map]
    exact distinct.imp fun h heq => h (by rw [heq]; exact Std.ReflCmp.compare_self)
  have hsize := Std.TreeMap.Raw.size_ofList distinct
  have hall : ((l.map Prod.fst).all fun k => (Std.TreeMap.Raw.ofList l compare).contains k) =
      true := by
    simp only [List.all_eq_true, Std.TreeMap.Raw.contains_ofList]
    intro k hk
    simpa using hk
  simp [exactObject, object, hnodup, hsize, hall, bind, Except.bind, pure, Except.pure]

/-- A natural number reads back from its JSON under every policy that admits it, the default one
included. -/
theorem nat_toJson (ctx : String) (n : Nat) (policy : NatPolicy := {})
    (h : policy.admits n := by rfl) : nat ctx (toJson n) policy = .ok n := by
  have hn : ¬ ((n : Int) < 0) := by omega
  simp [nat, NatPolicy.read?, toJson, JsonNumber.fromNat, NatPolicy.read?.integral, Option.filter,
    hn, h]

/-- The JSON of a list is the array of its entries' JSON. -/
theorem toJson_list {β : Type} [ToJson β] (l : List β) :
    toJson l = Json.arr (l.map toJson).toArray := by
  simp [toJson, Lean.List.toJson, Lean.Array.toJson]

/-- A list of naturals reads back from its JSON. -/
theorem nats_toJson (ctx : String) (l : List Nat) : nats ctx (toJson l) = .ok l.toArray := by
  rw [toJson_list]
  simp only [nats, array, bind, Except.bind, List.mapM_toArray, List.mapM_map]
  rw [show nat ctx ∘ toJson = (pure ·) from funext (nat_toJson ctx), List.mapM_pure]
  simp [Functor.map, Except.map, pure, Except.pure]

/-- A shape reads back from the JSON of its extents. -/
theorem shape_toJson (ctx : String) (s : Shape) : shape ctx (toJson s) = .ok s := by
  simp only [shape, bind, Except.bind]
  rw [nats_toJson]
  simp [pure, Except.pure]

/-- A one-key object lists its one entry. -/
theorem toList_ofList_singleton (k : String) (v : Json) :
    (Std.TreeMap.Raw.ofList [(k, v)] compare).toList = [(k, v)] := rfl

end TorchLean.Json
