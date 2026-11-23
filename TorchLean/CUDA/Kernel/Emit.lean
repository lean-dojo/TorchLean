/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import Batteries.Data.List.Basic
public import TorchLean.CUDA.Kernel.Target
public import Mathlib.Logic.Function.Basic
import Batteries.Data.List.Lemmas
import FloatLib.Floats.Formats.IEEE754.Native.Representation
import Std.Data.String.ToNat

/-!
# CUDA emission for custom operations

Each output element is computed by its own thread. Inputs are immutable and a thread writes only
its own output. Temporaries fix the order of the arithmetic, and branches and folds become
structured CUDA control flow. Scalar operations render as round-to-nearest intrinsics such as
`__fadd_rn`. Native compilation must use `--fmad=false` and `--ftz=false`, without fast math.

`emit` allocates the scoped target blocks into named `Statement`s and renders them.
`Target.eval_lower` certifies the scoped lowering, and the named evaluator models mutable storage
and control flow. Checked literal words retain the supplied bits, including NaN payloads. A native
value round-trips through its literal word in Lean's float model. `Kernel.CUDA.eval_lower` in
`Emit.Correctness` certifies the named allocation. Reads are checked against their input's length
(`emit`), or direct (`TorchLean.Kernel.CUDA.Thread.render`) for a thread program with a certificate
(`TorchLean.Kernel.Thread.Program.Fits`) that no read leaves its input; each thread of a direct
kernel checks the launch and input extents before its body. The lowering theorems say nothing about
the rendered text itself: how CUDA reads it, how NVIDIA compiles it and how the device runs it need
evidence of their own.

See NVIDIA's NVRTC manual and CUDA Math API for round-to-nearest arithmetic intrinsics:
https://docs.nvidia.com/cuda/nvrtc/index.html
https://docs.nvidia.com/cuda/cuda-math-api/index.html
-/

@[expose] public section

namespace TorchLean.Kernel.CUDA

open Kernel

/-- The two native Lean scalar formats. Configured binary values go through their own
complete-word emitter, `emitBinary`. -/
inductive Format where
  /-- Single precision, with values in `Float32`. -/
  | binary32
  /-- Double precision, with values in `Float`. -/
  | binary64
  deriving Repr, DecidableEq

/-- The native Lean scalar corresponding to a CUDA format. -/
abbrev Format.Value : Format → Type
  | .binary32 => Float32
  | .binary64 => Float

/-- A literal stores the interchange word of its format, so the renderer never casts it. -/
inductive Literal : Format → Type where
  /-- A binary32 literal, stored as its 32-bit word. -/
  | binary32 (bits : UInt32) : Literal .binary32
  /-- A binary64 literal, stored as its 64-bit word. -/
  | binary64 (bits : UInt64) : Literal .binary64

/-- The literal's word, zero-extended to `UInt64` without changing its bits. -/
def Literal.bits {format : Format} : Literal format → UInt64
  | .binary32 bits => bits.toUInt64
  | .binary64 bits => bits

/-- Interpret a word in Lean's native float model, which canonicalizes NaN payloads. -/
def Literal.value {format : Format} : Literal format → format.Value
  | .binary32 bits => Float32.ofBits bits
  | .binary64 bits => Float.ofBits bits

/-- Reject an oversized binary32 encoding before narrowing it to the format's word type. -/
def Literal.ofBits (format : Format) (bits : UInt64) : Except String (Literal format) :=
  match format with
  | .binary32 =>
      if bits.toNat < 2 ^ 32 then .ok (.binary32 bits.toUInt32)
      else .error "kernel: binary32 literal has more than 32 bits"
  | .binary64 => .ok (.binary64 bits)

/-- Obtain the exact interchange word of a native value. -/
def Literal.ofValue : (format : Format) → format.Value → Literal format
  | .binary32, value => .binary32 value.toBits
  | .binary64, value => .binary64 value.toBits

/-- Every accepted encoding retains all the supplied bits. -/
theorem Literal.bits_ofBits {format : Format} {bits : UInt64} {literal : Literal format}
    (h : Literal.ofBits format bits = .ok literal) : literal.bits = bits := by
  cases format with
  | binary32 =>
      by_cases hWidth : bits.toNat < 2 ^ 32
      · simp only [ofBits, hWidth, ↓reduceIte, Except.ok.injEq] at h
        cases h
        apply UInt64.toNat.inj
        simp only [Literal.bits, UInt32.toNat_toUInt64, UInt64.toNat_toUInt32,
          Nat.mod_eq_of_lt hWidth]
      · simp only [ofBits, hWidth, ↓reduceIte] at h
        cases h
  | binary64 => cases h; rfl

/-- Reconstructing the native value from its encoded word is exact in Lean's float model. -/
theorem Literal.value_ofValue (format : Format) (value : format.Value) :
    (Literal.ofValue format value).value = value := by
  cases format with
  | binary32 => exact FloatLib.Floats.ExecFloat.Binary.toFloat32_ofFloat32 value
  | binary64 => exact FloatLib.Floats.ExecFloat.Binary.toFloat_ofFloat value

/-- Native-value encodings always pass the word-width check. -/
theorem Literal.ofBits_ofValue (format : Format) (value : format.Value) :
    Literal.ofBits format (Literal.ofValue format value).bits =
      .ok (Literal.ofValue format value) := by
  cases format with
  | binary32 =>
      simp only [ofBits, ofValue, bits, UInt32.toNat_toUInt64,
        UInt32.toNat_lt, ↓reduceIte, UInt32.toUInt32_toUInt64]
  | binary64 => rfl

/-- Render a checked word as a CUDA bit reinterpretation such as `__uint_as_float(1065353216U)`
(the binary32 word of `1.0`), never as a decimal float approximation. -/
def Literal.render {format : Format} : Literal format → String
  | .binary32 bits => s!"__uint_as_float({bits.toNat}U)"
  | .binary64 bits => s!"__longlong_as_double((long long){bits.toNat}ULL)"

/-- How an emitter spells scalars: the type name, literals, the four binary operations, the
single-rounding fused multiply-add and the two conversions between scalars and indices. A dialect
without such an FMA gives an error for it, never a product followed by a sum. The native and
configured binary emitters each supply one. -/
structure Dialect (α : Type) where
  /-- The scalar type name, such as `float`. -/
  scalar : String
  /-- The text of a scalar literal, or an error when its encoding is rejected. -/
  literal : α → Except String String
  /-- The intrinsic name of each binary scalar operation, such as `__fadd_rn`. -/
  binary : ScalarOp → String
  /-- The intrinsic name of the single-rounding fused multiply-add, such as `__fmaf_rn`, or an
  error for a dialect without one. -/
  fma : Except String String
  /-- The text of the conversion of the scalar atom with the given text to an index. -/
  toIndex : String → String
  /-- The function name of the conversion of an index to a scalar, such as `__ull2float_rn`. -/
  ofIndex : String

/-- Remove an exact prefix and suffix, rejecting mismatched emitted syntax. -/
def unframe (first last text : String) : Option String := do
  let rest ← text.toList.dropPrefix? first.toList
  let middle ← rest.dropSuffix? last.toList
  pure (String.ofList middle)

/-- Unframing `first ++ text ++ last` with the same `first` and `last` gives back `text`. -/
theorem unframe_append (first last text : String) :
    unframe first last (first ++ text ++ last) = some text := by
  have hsuffix : (text.toList ++ last.toList).dropSuffix? last.toList = some text.toList :=
    List.dropSuffix?_eq_some_iff.mpr ⟨last.toList, rfl, beq_self_eq_true _⟩
  simp [unframe, String.toList_append, List.append_assoc,
    List.dropPrefix?_append_of_beq _ (beq_self_eq_true first.toList), hsuffix]

/-- A successful `Kernel.CUDA.unframe` accounts for the whole text, so
`text = first ++ middle ++ last`. -/
theorem unframe_eq_some {first last text middle : String}
    (h : unframe first last text = some middle) : text = first ++ middle ++ last := by
  simp only [unframe, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
    Option.some.injEq] at h
  obtain ⟨rest, hrest, inner, hinner, rfl⟩ := h
  obtain ⟨framePrefix, htext, hprefix⟩ := List.dropPrefix?_eq_some_iff.mp hrest
  obtain ⟨frameSuffix, rfl, hsuffix⟩ := List.dropSuffix?_eq_some_iff.mp hinner
  rw [beq_iff_eq] at hprefix hsuffix
  subst hprefix hsuffix
  apply String.toList_injective
  simp [String.toList_append, htext]

/-- Decode the emitted bit-reinterpretation syntax, rejecting invalid or oversized words.

Only literal text is recognized, never general CUDA expressions. The word is range-checked before
any narrowing, so an out-of-range decimal integer cannot wrap silently. Only canonical decimal
spelling is accepted, because a leading zero would make CUDA read the integer as octal.
-/
def Literal.parse : (format : Format) → String → Option (Literal format)
  | .binary32, text => do
      let digits ← unframe "__uint_as_float(" "U)" text
      let value ← digits.toNat?
      if digits != Nat.repr value then none else
      if value < 2 ^ 32 then some (.binary32 value.toUInt32) else none
  | .binary64, text => do
      let digits ← unframe "__longlong_as_double((long long)" "ULL)" text
      let value ← digits.toNat?
      if digits != Nat.repr value then none else
      if value < 2 ^ 64 then some (.binary64 value.toUInt64) else none

/-- Parsing a rendered literal gives the literal back, in either format. -/
theorem Literal.parse_render {format : Format} (literal : Literal format) :
    Literal.parse format literal.render = some literal := by
  cases literal with
  | binary32 bits =>
      have hWidth : bits.toNat < 4294967296 := UInt32.toNat_lt bits
      simp only [Literal.render, Literal.parse]
      change (unframe "__uint_as_float(" "U)"
        ("__uint_as_float(" ++ Nat.repr bits.toNat ++ "U)") >>= _) = _
      rw [unframe_append]
      simp [Nat.toNat?_repr, hWidth]
  | binary64 bits =>
      have hWidth : bits.toNat < 18446744073709551616 := UInt64.toNat_lt bits
      simp only [Literal.render, Literal.parse]
      change (unframe "__longlong_as_double((long long)" "ULL)"
        ("__longlong_as_double((long long)" ++ Nat.repr bits.toNat ++ "ULL)") >>= _) = _
      rw [unframe_append]
      simp [Nat.toNat?_repr, hWidth]

/-- Literal text preserves a native value in Lean's float model, including signed zeros.

As with `value_ofValue`, this concerns the model's NaN value, not native NaN payload preservation.
-/
theorem Literal.value_parse_render (format : Format) (value : format.Value) :
    (Literal.parse format (Literal.ofValue format value).render).map Literal.value =
      some value := by
  rw [Literal.parse_render]
  simp [Literal.value_ofValue]

/-- Unsigned CUDA expressions over already-evaluated operands.

Raw division and remainder have no defined result at a zero denominator. The lowering inserts a
lazy conditional instead of relying on Lean's total unsigned operations to model that case.
-/
inductive Unsigned (ν : Type) where
  /-- An unsigned 64-bit constant. -/
  | literal (value : UInt64)
  /-- A named operand. -/
  | var (name : ν)
  /-- A raw unsigned operation, undefined at a zero divisor. -/
  | binary (op : IndexOp) (x y : Unsigned ν)
  /-- `yes` when `test` is zero and `no` otherwise, evaluating only the selected arm. -/
  | ifZero (test yes no : Unsigned ν)

/-- Interpret an unsigned expression. `none` marks a raw division or remainder by zero. -/
def Unsigned.eval {ν : Type} (values : ν → UInt64) : Unsigned ν → Option UInt64
  | .literal value => some value
  | .var name => some (values name)
  | .binary op x y => do
      let x ← x.eval values
      let y ← y.eval values
      match op with
      | .div | .mod => if y == 0 then none else some (op.eval x y)
      | .add | .sub | .mul => some (op.eval x y)
  | .ifZero test yes no => do
      let test ← test.eval values
      if test == 0 then yes.eval values else no.eval values

/-- Lower an index operation on named values. Division and remainder get a zero guard matching
Lean's `UInt64`: a zero divisor gives `0` for division and `x` for remainder. -/
def Unsigned.lower {ν : Type} (op : IndexOp) (x y : ν) : Unsigned ν :=
  let x := Unsigned.var x
  let y := Unsigned.var y
  match op with
  | .div => .ifZero y (.literal 0) (.binary .div x y)
  | .mod => .ifZero y x (.binary .mod x y)
  | .add | .sub | .mul => .binary op x y

/-- Guarded native operations are defined and retain Lean's unsigned result for every operand. -/
theorem Unsigned.eval_lower {ν : Type} (op : IndexOp) (x y : ν) (values : ν → UInt64) :
    (Unsigned.lower op x y).eval values = some (op.eval (values x) (values y)) := by
  cases op <;> simp [lower, eval, IndexOp.eval]
  all_goals by_cases h : values y = 0 <;> simp [h]

/-- Render an unsigned expression, with each zero guard as a lazy conditional expression. -/
def Unsigned.render {ν : Type} {m : Type → Type} [Monad m]
    (names : ν → m String) : Unsigned ν → m String
  | .literal value => pure s!"{value.toNat}ULL"
  | .var name => names name
  | .binary op x y => do
      let symbol := match op with
        | .add => "+" | .sub => "-" | .mul => "*" | .div => "/" | .mod => "%"
      return s!"({← x.render names} {symbol} {← y.render names})"
  | .ifZero test yes no => do
      return s!"({← test.render names} == 0ULL ? {← yes.render names} : {← no.render names})"

/-- Typed CUDA primitives, with the guards that unsigned arithmetic needs.

Scalar operations use the supplied arithmetic contract. A read goes through the reader. In CUDA
it is an assignment of its own (`Assignment.render`), never part of a larger expression: a
bounds check followed by the load with checked reads (`Loads.checked`), the load alone with direct
reads (`Loads.direct`).
-/
inductive Primitive (α : Type) (ν : Ty → Type) : Ty → Type where
  /-- The value of an atom. -/
  | copy {t : Ty} (atom : Atom α ν t) : Primitive α ν t
  /-- A read of input `operand` at `index` through the reader, rendered as a checked or a direct
  load. -/
  | load (operand : Nat) (index : Atom α ν .index) : Primitive α ν .scalar
  /-- A binary scalar operation of the arithmetic contract. -/
  | binary (op : ScalarOp) (x y : Atom α ν .scalar) : Primitive α ν .scalar
  /-- Scalar negation of the arithmetic contract. -/
  | neg (x : Atom α ν .scalar) : Primitive α ν .scalar
  /-- A single-rounding fused multiply-add `x * y + z` of the arithmetic contract. -/
  | fma (x y z : Atom α ν .scalar) : Primitive α ν .scalar
  /-- Unsigned arithmetic on index atoms. -/
  | unsigned (value : Unsigned (Atom α ν .index)) : Primitive α ν .index
  /-- The index of a scalar atom, by the arithmetic contract. -/
  | toIndex (x : Atom α ν .scalar) : Primitive α ν .index
  /-- The scalar of an index atom, by the arithmetic contract. -/
  | ofIndex (x : Atom α ν .index) : Primitive α ν .scalar
  /-- A comparison of two scalar atoms. -/
  | compare (op : Compare) (x y : Atom α ν .scalar) : Primitive α ν .predicate
  /-- A comparison of two index atoms. -/
  | indexCompare (op : Compare) (x y : Atom α ν .index) : Primitive α ν .predicate

/-- Interpret a primitive. `none` means undefined unsigned arithmetic, while a failed read is an
`Except.error`. -/
def Primitive.eval {α : Type} (arithmetic : Arithmetic α) (read : Reader α)
    {ν : Ty → Type} {t : Ty} (values : {s : Ty} → ν s → s.Value α) :
    Primitive α ν t → Option (Except Error (t.Value α))
  | .copy atom => some (.ok (atom.eval values))
  | .load operand i => some (read operand (i.eval values))
  | .binary op x y => some (.ok (arithmetic.binary op (x.eval values) (y.eval values)))
  | .neg x => some (.ok (arithmetic.neg (x.eval values)))
  | .fma x y z => some (.ok (arithmetic.fma (x.eval values) (y.eval values) (z.eval values)))
  | .unsigned value => (value.eval (fun x => x.eval values)).map Except.ok
  | .toIndex x => some (.ok (arithmetic.toIndex (x.eval values)))
  | .ofIndex x => some (.ok (arithmetic.ofIndex (x.eval values)))
  | .compare op x y => some (.ok (arithmetic.compare op (x.eval values) (y.eval values)))
  | .indexCompare op x y => some (.ok (op.isTrueForIndices (x.eval values) (y.eval values)))

/-- Lower a target primitive, inserting native unsigned guards before rendering. -/
def Primitive.lower {α : Type} {Γ : List Ty} {ν : Ty → Type} {t : Ty}
    (names : {s : Ty} → Var Γ s → ν s) : Target.Primitive α Γ t → Primitive α ν t
  | .load operand i => .load operand (Atom.map names i)
  | .binary op x y => .binary op (Atom.map names x) (Atom.map names y)
  | .neg x => .neg (Atom.map names x)
  | .fma x y z => .fma (Atom.map names x) (Atom.map names y) (Atom.map names z)
  | .indexBinary op x y => .unsigned (Unsigned.lower op (Atom.map names x) (Atom.map names y))
  | .toIndex x => .toIndex (Atom.map names x)
  | .ofIndex x => .ofIndex (Atom.map names x)
  | .compare op x y => .compare op (Atom.map names x) (Atom.map names y)
  | .indexCompare op x y => .indexCompare op (Atom.map names x) (Atom.map names y)

/-- Lowering introduces no undefined operation and preserves both values and input errors.

Both sides use the same arithmetic contract. Whether NVIDIA's intrinsics, the renderer and the
native compiler implement that contract is outside this theorem.
-/
theorem Primitive.eval_lower {α : Type} (arithmetic : Arithmetic α) (read : Reader α)
    {Γ : List Ty} {ν : Ty → Type} {t : Ty}
    (names : {s : Ty} → Var Γ s → ν s) (values : {s : Ty} → ν s → s.Value α)
    (env : Env α Γ) (h : ∀ {s : Ty} (v : Var Γ s), values (names v) = env.get v)
    (operation : Target.Primitive α Γ t) :
    (Primitive.lower names operation).eval arithmetic read values =
      some (operation.eval arithmetic read env) := by
  cases operation <;> simp [lower, eval, Target.Primitive.eval, Unsigned.eval_lower,
    Atom.eval_map names values env.get h]

/-- The output index and generated temporaries form the only local-variable name space. -/
inductive Name : Ty → Type where
  /-- The output index of the thread, rendered as `index`. -/
  | index : Name .index
  /-- A generated temporary, rendered as the letter of its type (`Name.letter`) followed by
  `number`. -/
  | temporary {t : Ty} (number : Nat) : Name t
  deriving DecidableEq

/-- The letter a temporary's spelling starts with: its type, so that a spelling has one type. -/
def Name.letter : Ty → String
  | .scalar => "v"
  | .index => "u"
  | .predicate => "p"

/-- Render a local name without admitting arbitrary identifier text. -/
def Name.render {t : Ty} : Name t → String
  | .index => "index"
  | .temporary number => Name.letter t ++ Nat.repr number

/-- Decode a generated local name at its declared type. Arbitrary identifiers are rejected.

`index` parses only at index type, and a temporary only at the type its letter spells
(`Name.letter`). A temporary is its letter followed by its number in canonical decimal, so leading
zeros, trailing text and a missing number are all rejected.
-/
def Name.parse (t : Ty) (text : String) : Option (Name t) :=
  match unframe (Name.letter t) "" text with
  | some digits => do
      let number ← digits.toNat?
      if digits = Nat.repr number then some (.temporary number) else none
  | none =>
      if text = "index" then
        match t with
        | .index => some .index
        | .scalar | .predicate => none
      else none

/-- Decoding an emitted local name recovers the same typed address and allocation number. -/
theorem Name.parse_render {t : Ty} (name : Name t) :
    Name.parse t name.render = some name := by
  cases name with
  | index => simp [Name.parse, Name.render, Name.letter, unframe, List.dropPrefix?]
  | temporary number =>
      have hframe : unframe (Name.letter t) "" (Name.letter t ++ Nat.repr number) =
          some (Nat.repr number) := by
        simpa using unframe_append (Name.letter t) "" (Nat.repr number)
      simp [Name.render, Name.parse, hframe, Nat.toNat?_repr]

/-- Accepted identifier text is exactly the canonical spelling of the decoded name. -/
theorem Name.render_parse {t : Ty} {text : String} {name : Name t}
    (h : Name.parse t text = some name) : name.render = text := by
  simp only [Name.parse] at h
  split at h
  · next digits hframe =>
    cases hnumber : digits.toNat? with
    | none => simp [hnumber] at h
    | some number =>
      by_cases hdigits : digits = Nat.repr number
      · simp [hdigits, Nat.toNat?_repr] at h
        subst name
        simpa [Name.render, hdigits] using (unframe_eq_some hframe).symm
      · simp [hnumber, hdigits] at h
  · by_cases htext : text = "index"
    · cases t with
      | index =>
        simp only [htext, ↓reduceIte, Option.some.injEq] at h
        cases h
        exact htext.symm
      | scalar => simp [htext] at h
      | predicate => simp [htext] at h
    · simp [htext] at h

/-- Two temporaries with one spelling have one allocation number and one type. -/
theorem Name.temporary_render_eq {s t : Ty} {m n : Nat}
    (h : (Name.temporary (t := s) m).render = (Name.temporary (t := t) n).render) :
    s = t ∧ m = n := by
  have hFirst := congrArg (fun text : String => text.toList.head?) h
  cases s <;> cases t <;>
    simp [render, letter, String.toList_append] at hFirst ⊢ <;>
    exact Nat.repr_inj.mp ((String.append_right_inj _).mp h)

/-- Two temporaries of one type have one spelling exactly when they have one allocation number.
Temporaries of different types never share a spelling (`Name.temporary_render_eq`). -/
theorem Name.temporary_render_inj {t : Ty} {m n : Nat} :
    (Name.temporary (t := t) m).render = (Name.temporary (t := t) n).render ↔ m = n :=
  ⟨fun h => (Name.temporary_render_eq h).2, fun h => h ▸ rfl⟩

/-- Generated temporaries cannot shadow the output index. -/
theorem Name.index_ne_temporary {t : Ty} (n : Nat) :
    Name.index.render ≠ (Name.temporary (t := t) n).render := by
  intro h
  have hFirst := congrArg (fun text : String => text.toList.head?) h
  cases t <;> simp [render, letter, String.toList_append] at hFirst

/-- A name is the output index or a temporary numbered below `next`. -/
def Name.Before {t : Ty} (next : Nat) : Name t → Prop
  | .index => True
  | .temporary number => number < next

/-- A typed valuation of named locals. Values outside the current scope are unconstrained. -/
abbrev Locals (α : Type) := (address : (t : Ty) × Name t) → address.1.Value α

/-- Read a named local at its declared type. -/
def Locals.get {α : Type} (locals : Locals α) {t : Ty} (name : Name t) : t.Value α :=
  locals ⟨t, name⟩

/-- Replace one local value using mathlib's dependent function update. -/
def Locals.set {α : Type} (locals : Locals α) {t : Ty} (name : Name t)
    (value : t.Value α) : Locals α := Function.update locals ⟨t, name⟩ value

/-- A write returns the assigned value when read at the same typed address. -/
theorem Locals.get_set {α : Type} (locals : Locals α) {t : Ty} (name : Name t)
    (value : t.Value α) : (locals.set name value).get name = value :=
  Function.update_self _ _ _

/-- A write cannot change a local with a different CUDA spelling, regardless of its type. -/
theorem Locals.get_set_of_ne {α : Type} (locals : Locals α) {s t : Ty}
    (name : Name t) (value : t.Value α) (other : Name s)
    (h : other.render ≠ name.render) : (locals.set name value).get other = locals.get other := by
  apply Function.update_of_ne
  intro hAddress
  exact h (congrArg (fun address : (t : Ty) × Name t => address.2.render) hAddress)

/-- Allocating the next temporary leaves every earlier local unchanged. -/
theorem Locals.get_set_before {α : Type} (locals : Locals α) {s t : Ty}
    (next : Nat) (value : t.Value α) (other : Name s) (h : other.Before next) :
    (locals.set (.temporary next) value).get other = locals.get other := by
  apply get_set_of_ne
  cases other with
  | index => exact Name.index_ne_temporary next
  | temporary number =>
      intro hName
      exact (Nat.ne_of_lt h) (Name.temporary_render_eq hName).2

/-- One named assignment, including the checked read of a primitive's inputs. -/
structure Assignment (α : Type) (t : Ty) where
  /-- The local that receives the result. -/
  name : Name t
  /-- The primitive that computes the result. -/
  operation : Primitive α Name t

/-- Execute the assignment in its local valuation. Failed reads never supply a stored value. -/
def Assignment.eval {α : Type} {t : Ty} (assignment : Assignment α t)
    (arithmetic : Arithmetic α) (read : Reader α) (locals : Locals α) :
    Option (Except Error (Locals α)) :=
  (assignment.operation.eval arithmetic read locals.get).map fun result =>
    result.map fun value => locals.set assignment.name value

/-- A lowered primitive writes exactly its source result and retains the source read errors. -/
theorem Assignment.eval_lower {α : Type} {Γ : List Ty} {t : Ty}
    (names : {s : Ty} → Var Γ s → Name s) (locals : Locals α) (env : Env α Γ)
    (h : ∀ {s : Ty} (v : Var Γ s), locals.get (names v) = env.get v)
    (name : Name t) (operation : Target.Primitive α Γ t)
    (arithmetic : Arithmetic α) (read : Reader α) :
    (Assignment.mk name (Primitive.lower names operation)).eval arithmetic read locals =
      some ((operation.eval arithmetic read env).map fun value => locals.set name value) := by
  simp [eval, Primitive.eval_lower arithmetic read names locals.get env h]

/-- Successfully assigning a local spelled differently from every scope name preserves every
represented source variable. -/
theorem Assignment.eval_preserves_scope {α : Type} {Γ : List Ty} {t : Ty}
    (assignment : Assignment α t) (names : {s : Ty} → Var Γ s → Name s)
    (locals after : Locals α) (env : Env α Γ)
    (hScope : ∀ {s : Ty} (v : Var Γ s), locals.get (names v) = env.get v)
    (hFresh : ∀ {s : Ty} (v : Var Γ s), (names v).render ≠ assignment.name.render)
    (arithmetic : Arithmetic α) (read : Reader α)
    (hResult : assignment.eval arithmetic read locals = some (.ok after)) :
    ∀ {s : Ty} (v : Var Γ s), after.get (names v) = env.get v := by
  cases hEval : assignment.operation.eval arithmetic read locals.get with
  | none => simp [eval, hEval] at hResult
  | some result =>
      cases result with
      | error error => simp [eval, hEval, Except.map] at hResult
      | ok value =>
          simp only [eval, hEval, Option.map_some, Except.map, Option.some.injEq,
            Except.ok.injEq] at hResult
          subst after
          intro s v
          rw [Locals.get_set_of_ne _ _ _ _ (hFresh v)]
          exact hScope v

/-- Named statements used by both the CUDA renderer and the mutable-local evaluator.

Branch results are copied into their destination only after the selected arm finishes. Loop bodies
read the current counter and state locals, then copy their results back into the state locals.
-/
inductive Statement (α : Type) where
  /-- No statement. -/
  | skip
  /-- One named assignment. -/
  | assign {t : Ty} (assignment : Assignment α t)
  /-- `first`, then `second`. -/
  | seq (first second : Statement α)
  /-- Run the arm that `condition` selects, then copy the result of that arm into `name`. -/
  | branch {t : Ty} (name : Name t) (condition : Atom α Name .predicate)
      (yes : Statement α) (yesResult : Name t) (no : Statement α) (noResult : Name t)
  /-- A loop over scalar state locals: each `(state, value)` of `initial` assigns its state local,
  and each step runs `body`, then each `(state, next)` of `copies` copies its next value into its
  state local, one after the other. -/
  | loop (counter : Name .index) (count : Atom α Name .index)
      (initial : List (Name .scalar × Atom α Name .scalar)) (body : Statement α)
      (copies : List (Name .scalar × Name .scalar))

namespace Statement

/-- Execute at most the remaining bounded steps, stopping on the unsigned guard or an error. Each
successful step ends with `copy`. -/
def steps {α : Type} (body : Locals α → ExceptT Error Option (Locals α))
    (copy : Locals α → Locals α) (counter : Name .index) (count : UInt64) :
    Nat → UInt64 → Locals α → ExceptT Error Option (Locals α)
  | 0, _, locals => pure locals
  | n + 1, i, locals => do
      if i < count then
        let after ← body (locals.set counter i)
        steps body copy counter count n (i + 1) (copy after)
      else pure locals

/-- The assignments of a loop's copies, each state local from its next value. -/
def copying {α : Type} (copies : List (Name .scalar × Name .scalar)) :
    List (Name .scalar × Atom α Name .scalar) :=
  copies.map fun copy => (copy.1, .var copy.2)

/-- Assign each name its atom's value, one after the other. -/
def assignAll {α : Type} (locals : Locals α) : List (Name .scalar × Atom α Name .scalar) →
    Locals α
  | [] => locals
  | (name, atom) :: rest => assignAll (locals.set name (atom.eval locals.get)) rest

/-- Evaluate the same named assignments and control flow that the renderer consumes.

`none` denotes undefined raw unsigned arithmetic, and checked input failures stay `Except.error`.
The loop's fuel is its unsigned bound, so it cannot cut short a counter that climbs from zero.
-/
def eval {α : Type} (arithmetic : Arithmetic α) (read : Reader α) :
    Statement α → Locals α → ExceptT Error Option (Locals α)
  | .skip, locals => pure locals
  | .assign assignment, locals => ExceptT.mk (assignment.eval arithmetic read locals)
  | .seq first second, locals => do
      let after ← first.eval arithmetic read locals
      second.eval arithmetic read after
  | .branch name condition yes y no n, locals => do
      if condition.eval locals.get then
        let after ← yes.eval arithmetic read locals
        pure (after.set name (after.get y))
      else
        let after ← no.eval arithmetic read locals
        pure (after.set name (after.get n))
  | .loop counter count initial body copies, locals =>
      let count := count.eval locals.get
      steps (body.eval arithmetic read) (fun after => assignAll after (copying copies))
        counter count count.toNat 0 (assignAll locals initial)

end Statement

/-- How emitted code reads an input. `checked` compares the address with the input's length first,
recording an error and returning when it is outside; `direct` reads at once, so an address outside
the input is undefined behavior. Only `TorchLean.Kernel.CUDA.Thread.render` and
`TorchLean.Kernel.CUDA.Block.render` emit direct reads, and each requires a proof
(`TorchLean.Kernel.Thread.Program.Fits`, `TorchLean.Kernel.Block.Program.Fits`) that no read leaves
its input. Their launch builders into a fresh output (`TorchLean.Kernel.CUDA.Thread.source`,
`TorchLean.Kernel.CUDA.Block.source`) also require one (`TorchLean.Kernel.Thread.Program.Owns`,
`TorchLean.Kernel.Block.Program.Owns`) that the threads store every entry of that output once.
-/
inductive Loads where
  /-- Each read compares its address with the input's length first. -/
  | checked
  /-- Each read is a direct load. -/
  | direct
  deriving DecidableEq, Repr

/-- What a thread executes when reads are emitted in mode `loads`, given the checked execution:
with checked reads the same result, and with direct reads the same successful result, while a
failed checked read becomes undefined behavior (`none`). -/
def Loads.observe {β : Type} : Loads → Option (Except Error β) → Option (Except Error β)
  | .checked, x => x
  | .direct, x => x.bind fun result => match result with
      | .ok value => some (.ok value)
      | .error _ => none

/-- Checked reads observe the checked execution itself. -/
@[simp] theorem Loads.observe_checked {β : Type} (x : Option (Except Error β)) :
    Loads.checked.observe x = x := rfl

/-- Both modes keep a successful execution. -/
@[simp] theorem Loads.observe_ok {β : Type} (loads : Loads) (value : β) :
    loads.observe (some (.ok value)) = some (.ok value) := by
  cases loads <;> rfl

/-- Both modes keep undefined behavior. -/
@[simp] theorem Loads.observe_none {β : Type} (loads : Loads) :
    loads.observe (none : Option (Except Error β)) = none := by
  cases loads <;> rfl

/-- Generated CUDA source with its format, input count and launch layout. The native bridge fixes
the floating-point policy when it compiles the text. -/
structure Source where
  /-- The scalar format of the inputs and the output. -/
  format : Format
  /-- The number of input buffers. -/
  inputs : Nat
  /-- The CUDA source text. -/
  text : String
  /-- The threads of a block the kernel is launched with, blocks of `lanes × 1 × 1`. A thread
  kernel computes its index from `blockDim.x` and runs under any; a block kernel's guard requires
  its program's lanes (`TorchLean.Kernel.Block.Program.lanes`). -/
  lanes : Nat := 256
  deriving Repr

/-- The CUDA type name of the scalars of a format. -/
def Format.typeName : Format → String
  | .binary32 => "float"
  | .binary64 => "double"

/-- The round-to-nearest intrinsic name of a scalar operation, such as `__fadd_rn`. -/
def Format.intrinsic (format : Format) (op : ScalarOp) : String :=
  let start := match format with | .binary32 => "__f" | .binary64 => "__d"
  let name := match op with | .add => "add" | .sub => "sub" | .mul => "mul" | .div => "div"
  start ++ name ++ "_rn"

/-- The CUDA text converting the scalar atom `x` of `format` to an index, as Lean's
`lean_float32_to_uint64` and `lean_float_to_uint64` convert:
`0 <= x ? (x < 2^64 ? trunc(x) : 2^64 - 1) : 0`. The guards give `0` at a NaN and below zero and
saturate at `2^64` and above, so the truncating intrinsic `__float2ull_rz` or `__double2ull_rz`
only sees values in `[0, 2^64)`, where its result is the truncation. The constants are exact
words, as literals are. -/
def Format.toIndex (format : Format) (x : String) : String :=
  let (zero, limit, convert) := match format with
    | .binary32 => ("__uint_as_float(0U)", "__uint_as_float(1602224128U)", "__float2ull_rz")
    | .binary64 => ("__longlong_as_double((long long)0ULL)",
        "__longlong_as_double((long long)4895412794951729152ULL)", "__double2ull_rz")
  s!"({zero} <= {x} ? ({x} < {limit} ? {convert}({x}) : 18446744073709551615ULL) : 0ULL)"

/-- The CUDA intrinsic that rounds an index to the nearest scalar of `format`, ties to even. -/
def Format.ofIndex : Format → String
  | .binary32 => "__ull2float_rn"
  | .binary64 => "__ull2double_rn"

/-- The round-to-nearest fused multiply-add intrinsic of each native format. -/
def Format.fma : Format → String
  | .binary32 => "__fmaf_rn"
  | .binary64 => "__fma_rn"

end TorchLean.Kernel.CUDA

namespace TorchLean.Kernel.Compare
open TorchLean.Kernel

/-- The CUDA symbol of a comparison. -/
def render : Compare → String
  | .eq => "=="
  | .lt => "<"
  | .le => "<="

end TorchLean.Kernel.Compare

namespace TorchLean.Kernel.CUDA
open Kernel

/-- A local name for every variable in scope `Γ`. -/
structure Names (Γ : List Ty) where
  /-- The name of each variable. -/
  get : {t : Ty} → Var Γ t → Name t

/-- Name the newest variable `name` and keep the names of the others. -/
def Names.push {Γ : List Ty} {t : Ty} (name : Name t)
    (names : Names Γ) : Names (t :: Γ) :=
  ⟨fun v => match v with | .zero => name | .succ v => names.get v⟩

/-- Bind the sole free output coordinate to the kernel entry point's index local. -/
def Names.output : Names [.index] := ⟨fun v => match v with
  | .zero => .index
  | .succ v => nomatch v⟩

/-- The output scope names only the index local, which no allocation writes. -/
theorem Names.output_before (next : Nat) {t : Ty} (v : Var [.index] t) :
    (Names.output.get v).Before next := by
  cases v with
  | zero => trivial
  | succ v => nomatch v

/-- Locals whose index local holds `index` represent the scope of output index `index`. -/
theorem Names.output_scope {α : Type} {locals : Locals α} {index : UInt64}
    (h : locals.get .index = index) {t : Ty} (v : Var [.index] t) :
    locals.get (Names.output.get v) = (Env.output (α := α) index).get v := by
  cases v with
  | zero => exact h
  | succ v => nomatch v

/-- Temporary allocation, with the next unused temporary number as its state. -/
abbrev Allocate := StateM Nat

/-- Allocate the next temporary. -/
def fresh (t : Ty) : Allocate (Name t) := do
  let n ← get
  set (n + 1)
  return .temporary n

/-- Render an atom: scalars as literals of the dialect, indices with a `ULL` suffix and Booleans
as `true` or `false`. -/
@[reducible] def Atom.render {α : Type} (dialect : Dialect α)
    {t : Ty} : Atom α Name t → Except String String
  | .scalar value => dialect.literal value
  | .index value => pure s!"{value.toNat}ULL"
  | .predicate value => pure (if value then "true" else "false")
  | .var name => pure name.render

/-- The dialect of a native format, which renders each literal from its checked word. -/
abbrev Dialect.native {α : Type} (format : Format) (bits : α → UInt64) : Dialect α :=
  ⟨Format.typeName format, fun value => (Literal.ofBits format (bits value)).map Literal.render,
    Format.intrinsic format, .ok (Format.fma format), Format.toIndex format, Format.ofIndex format⟩

/-- Emit a primitive expression. A load is a statement of its own (`Assignment.render`),
checked or direct. -/
@[reducible] def Primitive.render {α : Type} (dialect : Dialect α)
    {t : Ty} : Primitive α Name t → Except String String
  | .copy value => Atom.render dialect value
  | .load _ _ => .error "kernel: an input read is a statement of its own"
  | .binary op x y => do
      let x ← Atom.render dialect x
      let y ← Atom.render dialect y
      return s!"{dialect.binary op}({x}, {y})"
  | .neg x => do
      let x ← Atom.render dialect x
      return s!"(-{x})"
  | .fma x y z => do
      let name ← dialect.fma
      let x ← Atom.render dialect x
      let y ← Atom.render dialect y
      let z ← Atom.render dialect z
      return s!"{name}({x}, {y}, {z})"
  | .unsigned value =>
      value.render (Atom.render dialect)
  | .toIndex x => do
      let x ← Atom.render dialect x
      return dialect.toIndex x
  | .ofIndex x => do
      let x ← Atom.render dialect x
      return s!"{dialect.ofIndex}({x})"
  | .compare op x y => do
      let x ← Atom.render dialect x
      let y ← Atom.render dialect y
      return s!"({x} {Compare.render op} {y})"
  | .indexCompare op x y => do
      let x ← Atom.render dialect x
      let y ← Atom.render dialect y
      return s!"({x} {Compare.render op} {y})"

/-- The C type name of a kernel type: the dialect's scalar type, `unsigned long long` for an
index and `bool` for a predicate. -/
@[reducible] def Dialect.typeName {α : Type} (dialect : Dialect α) : Ty → String
  | .scalar => dialect.scalar
  | .index => "unsigned long long"
  | .predicate => "bool"

/-- Render an assignment as a declaration. A load of an undeclared input fails. With checked reads
(`Loads.checked`, the default) a load comes after its bounds check; with direct reads
(`Loads.direct`) it is the load alone. -/
@[reducible] def Assignment.render {α : Type} (dialect : Dialect α) (inputs : Nat)
    {t : Ty} (statement : Assignment α t) (loads : Loads := .checked) :
    Except String String := do
  let declaration (rhs : String) : String :=
    s!"{dialect.typeName t} {statement.name.render} = {rhs};\n"
  match t, statement.operation with
  | .scalar, .load operand index => do
      if operand ≥ inputs then throw s!"kernel: input {operand} is not declared"
      let i ← Atom.render dialect index
      match loads with
      | .checked =>
          let check := s!"if ({i} >= size{operand}) \{\n" ++
            s!"if (atomicCAS(error, 0ULL, 1ULL) == 0ULL) \{ " ++
            s!"error[1] = {operand}ULL; error[2] = {i}; error[3] = size{operand}; }\n" ++
            "return;\n}\n"
          return check ++ declaration s!"input{operand}[{i}]"
      | .direct => return declaration s!"input{operand}[{i}]"
  | _, operation => return declaration (← Primitive.render dialect operation)

/-- Allocate named statements for a scoped target block, with the name that holds its result. -/
def lower {α : Type} {Γ : List Ty} {t : Ty} (names : Names Γ) :
    Target.Block α Γ t → Allocate (Statement α × Name t)
  | .result value => do
      let value := Atom.map names.get value
      match value with
      | .var name => pure (.skip, name)
      | _ =>
          let name ← fresh t
          return (.assign ⟨name, .copy value⟩, name)
  | .compute operation => do
      let name ← fresh t
      return (.assign ⟨name, Primitive.lower names.get operation⟩, name)
  | .branch p yes no => do
      let name ← fresh t
      let (yc, y) ← lower names yes
      let (nc, n) ← lower names no
      return (.branch name (Atom.map names.get p) yc y nc n, name)
  | .bind value body => do
      let (vc, v) ← lower names value
      let (bc, b) ← lower (names.push v) body
      return (.seq vc bc, b)
  | .loop count initial body => do
      let acc ← fresh .scalar
      let i ← fresh .index
      let (bc, next) ← lower
        (Names.push (t := .scalar) acc (Names.push (t := .index) i names)) body
      return (.loop i (Atom.map names.get count) [(acc, Atom.map names.get initial)] bc
        [(acc, next)], acc)

/-- The declarations of a loop's state locals, `T name = value;` lines. -/
def declarationsWith {α : Type} (dialect : Dialect α) :
    List (Name .scalar × Atom α Name .scalar) → Except String String
  | [] => pure ""
  | (name, atom) :: rest => do
      let value ← Atom.render dialect atom
      return s!"{dialect.scalar} {name.render} = {value};\n" ++ (← declarationsWith dialect rest)

/-- The copies ending a loop's step, `name = next;` lines. -/
def copyLines : List (Name .scalar × Name .scalar) → String
  | [] => ""
  | (name, next) :: rest => s!"{name.render} = {next.render};\n" ++ copyLines rest

/-- Render a statement: sequences in order, branches as `if` statements and loops as unsigned
`for` loops, with the reads of mode `loads`, checked by default. -/
@[reducible] def Statement.render {α : Type} (dialect : Dialect α) (inputs : Nat)
    (statement : Statement α) (loads : Loads := .checked) : Except String String :=
  match statement with
  | .skip => pure ""
  | .assign value => Assignment.render dialect inputs value loads
  | .seq first second => do
      return (← render dialect inputs first loads) ++ (← render dialect inputs second loads)
  | .branch (t := t) name condition yes y no n => do
      let p ← Atom.render dialect condition
      let yc ← render dialect inputs yes loads
      let nc ← render dialect inputs no loads
      return s!"{dialect.typeName t} {name.render};\nif ({p}) \{\n" ++ yc ++
        s!"{name.render} = {y.render};\n} else \{\n" ++ nc ++
        s!"{name.render} = {n.render};\n}\n"
  | .loop i count initial body copies => do
      let count ← Atom.render dialect count
      let declarations ← declarationsWith dialect initial
      let bc ← render dialect inputs body loads
      return declarations ++
        s!"for (unsigned long long {i.render} = 0ULL; {i.render} < {count}; " ++
        s!"++{i.render}) \{\n" ++ bc ++ copyLines copies ++ "}\n"

/-- The signature, thread index and index guard every generated kernel starts with. -/
def header (scalar : String) (inputs : Nat) : String :=
  let arguments := (List.range inputs).map fun i =>
    s!"const {scalar}* input{i}, unsigned long long size{i}"
  let arguments := String.intercalate ", "
    (arguments ++ [s!"{scalar}* output", "unsigned long long* error", "unsigned long long count"])
  s!"extern \"C\" __global__ void torchlean_kernel({arguments}) \{\n" ++
    "unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n" ++
    "if (index >= count) return;\n"

/-- Shared signature, output guard and write for native and configured scalar arithmetic. -/
def entrypoint (scalar : String) (inputs : Nat) (body : String) (result : Name .scalar) :
    String :=
  header scalar inputs ++ body ++ s!"output[index] = {result.render};\n}\n"

open Statement

/-- Emit one independent output calculation with exact bit-pattern scalar literals.

The expression's only free variable is its row-major output index. Each input has its own pointer
and length argument. A four-word error record holds one observed invalid read, and callers must
check it after execution, before exposing the output. No caller-provided text enters the source.
-/
def emit {α : Type} (format : Format) (bits : α → UInt64) (inputs : Nat)
    (expr : Expr α [.index] .scalar) : Except String Source := do
  let ((statement, result), _) := (lower Names.output (Target.lower expr)).run 0
  let body ← render (.native format bits) inputs statement
  let text := entrypoint (Format.typeName format) inputs body result
  return { format, inputs, text }

end TorchLean.Kernel.CUDA

namespace TorchLean.Kernel.Expr
open TorchLean.Kernel.CUDA
open TorchLean.Kernel

/-- **A certificate for direct reads.** With inputs of at least `need[i]` scalars, read through a
checked reader, the expression evaluates without a failed read at every output index below `bound`,
for every arithmetic and all input values. -/
def Fits {format : Format} (expr : Expr format.Value [.index] .scalar) (bound : UInt64)
    (need : Array UInt64) : Prop :=
  ∀ (arithmetic : Arithmetic format.Value) (read : Reader format.Value) (size : Nat → UInt64)
    (load : Nat → UInt64 → format.Value),
    read.Checked need size load →
    ∀ index < bound, ∃ value, expr.eval arithmetic read (Env.output index) = .ok value

end TorchLean.Kernel.Expr

namespace TorchLean.Kernel.CUDA
open Kernel
open Statement

/-- Whether every checked input of lengths `size` holds its scalars. -/
def Guard.isSatisfied (checks : List (Nat × UInt64)) (size : Nat → UInt64) : Bool :=
  checks.all fun (operand, n) => decide (n ≤ size operand)

/-- Whether a guard lets a launch with logical output count `count` and inputs of lengths `size`
through: the count is at most `bound` and every checked input holds its scalars. -/
def Guard.isAccepted (bound : UInt64) (checks : List (Nat × UInt64)) (size : Nat → UInt64)
    (count : UInt64) : Bool :=
  decide (count ≤ bound) && Guard.isSatisfied checks size

/-- Whether a launch with logical output count `count` and inputs of lengths `size` is one that a
direct-read kernel for at most `bound` outputs and inputs of at least `need` scalars covers: the
guard that checks input `i` for `need[i]` scalars lets it through. -/
def isWithinExtents (bound : UInt64) (need : Array UInt64) (size : Nat → UInt64) (count : UInt64) :
    Bool :=
  Guard.isAccepted bound (need.toList.zipIdx.map fun (n, i) => (i, n)) size count

/-- The checks of `need` hold exactly when every input `operand` with an entry `n` in `need` has
length at least `n`. -/
theorem Guard.isSatisfied_extentChecks (need : Array UInt64) (size : Nat → UInt64) :
    Guard.isSatisfied (need.toList.zipIdx.map fun (n, i) => (i, n)) size = true ↔
      ∀ operand n, need[operand]? = some n → n ≤ size operand := by
  simp only [Guard.isSatisfied, List.all_map, Function.comp_def, List.all_eq_true,
    List.mem_zipIdx_iff_getElem?, ← Array.getElem?_toList]
  constructor
  · intro hAll operand n h
    simpa using hAll (n, operand) (by simpa using h)
  · intro hAll pair hi
    obtain ⟨n, i⟩ := pair
    simpa using hAll i n (by simpa using hi)

/-- `isWithinExtents` holds exactly when the count is at most `bound` and every input `operand` with
an entry `n` in `need` has length at least `n`. -/
theorem isWithinExtents_iff (bound : UInt64) (need : Array UInt64) (size : Nat → UInt64)
    (count : UInt64) :
    isWithinExtents bound need size count = true ↔
      count ≤ bound ∧ ∀ operand n, need[operand]? = some n → n ≤ size operand := by
  rw [isWithinExtents, Guard.isAccepted, Bool.and_eq_true, decide_eq_true_eq,
      Guard.isSatisfied_extentChecks]

/-- An unsigned literal, as `Atom.render` renders an index. -/
def indexLiteral (n : UInt64) : String := s!"{n.toNat}ULL"

/-- The size checks of `extentGuard`, one per input. -/
def extentChecks (need : Array UInt64) : String :=
  String.join (need.toList.zipIdx.map fun (n, i) => s!" || size{i} < {indexLiteral n}")

/-- The guard of a direct-read kernel, run once by each active thread before its body: the thread
returns unless the logical output count is at most `bound` and input `i` holds at least `need[i]`
scalars. -/
def extentGuard (bound : UInt64) (need : Array UInt64) : String :=
  s!"if (count > {indexLiteral bound}" ++ extentChecks need ++ ") return;\n"


end TorchLean.Kernel.CUDA
