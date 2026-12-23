/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import Mathlib.Init

/-!
# Computations inside custom tensor operations

An `Expr` computes one output element of a custom tensor operation, while the surrounding tensor
graph records how operations depend on each other. Variables are typed, inputs are read-only,
branches are lazy and folds accumulate in increasing index order. The scalar `Arithmetic` is a
parameter of `Expr.eval`, and no field laws or floating-point reassociation are assumed.

Indices are `UInt64` values with wraparound arithmetic, so an unbounded natural number is never
compiled silently to a machine integer, and the frontend rejects constants outside that range. A
failed tensor read returns an `Error` instead of inventing a value for the bad address, as the
reader of arrays `Reader.ofArrays` does at an address past the end of its input.

A scalar becomes an index and an index a scalar only through the conversions of `IndexCast`, which
the arithmetic fixes like its operations. `Float32` and `Float` use Lean's own `toUInt64` and
`UInt64.toFloat32`/`UInt64.toFloat`: a scalar is truncated toward zero and saturated to the `UInt64`
range, with `0` at a NaN, and an index is rounded once to the nearest scalar, ties to even. A
kernel can then address an input at a position it computes, such as the segment of a table that a
coordinate falls in.
-/

@[expose] public section

namespace TorchLean.Nat

/-! ## Index literals below `2 ^ 64`

Below `2 ^ 64` the conversion `Nat.toUInt64` does not wrap, so it commutes with division, remainder
and comparison and is injective. Kernel proofs use these lemmas to read unsigned index arithmetic
as arithmetic on natural numbers. -/

/-- A number below `2 ^ 64` converts to `UInt64` and back unchanged. -/
theorem toNat_toUInt64_of_lt {n : Nat} (h : n < 2 ^ 64) : n.toUInt64.toNat = n := by
  simpa [Nat.toUInt64_eq] using UInt64.toNat_ofNat_of_lt' (n := n) h

/-- For numbers below `2 ^ 64`, unsigned division is the conversion of natural division. -/
theorem toUInt64_div {a b : Nat} (ha : a < 2 ^ 64) (hb : b < 2 ^ 64) :
    a.toUInt64 / b.toUInt64 = (a / b).toUInt64 :=
  (UInt64.ofNat_div ha hb).symm

/-- For numbers below `2 ^ 64`, the unsigned remainder is the conversion of the natural
remainder. -/
theorem toUInt64_mod {a b : Nat} (ha : a < 2 ^ 64) (hb : b < 2 ^ 64) :
    a.toUInt64 % b.toUInt64 = (a % b).toUInt64 :=
  (UInt64.ofNat_mod ha hb).symm

/-- For numbers below `2 ^ 64`, the unsigned order is the order of the natural numbers. -/
theorem toUInt64_lt_iff {a b : Nat} (ha : a < 2 ^ 64) (hb : b < 2 ^ 64) :
    a.toUInt64 < b.toUInt64 ↔ a < b :=
  UInt64.ofNat_lt_iff_lt ha hb

/-- Two numbers below `2 ^ 64` with the same `UInt64` are equal. -/
theorem toUInt64_inj {a b : Nat} (ha : a < 2 ^ 64) (hb : b < 2 ^ 64)
    (h : a.toUInt64 = b.toUInt64) : a = b := by
  rw [← Nat.toNat_toUInt64_of_lt ha, ← Nat.toNat_toUInt64_of_lt hb, h]

end TorchLean.Nat

namespace TorchLean.Kernel

/-- The three runtime value types supported inside a kernel. -/
inductive Ty where
  /-- Scalars of the arithmetic type `α`. -/
  | scalar
  /-- Unsigned 64-bit indices. -/
  | index
  /-- Booleans. -/
  | predicate
  deriving DecidableEq, Repr

/-- Values of each type: the scalar type `α`, `UInt64` indices and `Bool` predicates. -/
abbrev Ty.Value (α : Type) : Ty → Type
  | .scalar => α
  | .index => UInt64
  | .predicate => Bool

/-- A typed de Bruijn index: a variable can only refer to a value of its declared type. -/
inductive Var : List Ty → Ty → Type where
  /-- The newest variable. -/
  | zero {t : Ty} {Γ : List Ty} : Var (t :: Γ) t
  /-- A variable of the enclosing scope, under one more binding. -/
  | succ {Γ : List Ty} {t s : Ty} : Var Γ t → Var (s :: Γ) t

/-- Values for the variables in scope `Γ`. -/
structure Env (α : Type) (Γ : List Ty) where
  /-- The value of each variable. -/
  get : {t : Ty} → Var Γ t → t.Value α

/-- Bind `value` as the newest variable, leaving every existing variable unchanged. -/
def Env.push {α : Type} {Γ : List Ty} {t : Ty}
    (value : t.Value α) (env : Env α Γ) : Env α (t :: Γ) :=
  ⟨fun v => match v with
    | .zero => value
    | .succ v => env.get v⟩

/-- The newest variable reads the value just bound. -/
@[simp] theorem Env.get_push_zero {α : Type} {Γ : List Ty} {t : Ty}
    (value : t.Value α) (env : Env α Γ) :
    (env.push value).get Var.zero = value := rfl

/-- Pushing a value leaves every existing variable unchanged. -/
@[simp] theorem Env.get_push_succ {α : Type} {Γ : List Ty} {s t : Ty}
    (value : s.Value α) (env : Env α Γ) (v : Var Γ t) :
    (env.push value).get v.succ = env.get v := rfl

/-- Bind the single free variable to the row-major output index. -/
def Env.output {α : Type} (index : UInt64) : Env α [.index] :=
  ⟨fun v => match v with | .zero => index | .succ v => nomatch v⟩

/-- The output environment binds its only variable to the output index. -/
@[simp] theorem Env.get_output {α : Type} (index : UInt64) :
    (Env.output (α := α) index).get Var.zero = index := rfl

/-- Floating-point operations are kept separate: multiplication followed by addition is not FMA,
which is its own expression (`Expr.fma`). -/
inductive ScalarOp where
  /-- Addition. -/
  | add
  /-- Subtraction. -/
  | sub
  /-- Multiplication. -/
  | mul
  /-- Division. -/
  | div
  deriving Repr, DecidableEq

/-- Index operations follow Lean's `UInt64` semantics, including wraparound. -/
inductive IndexOp where
  /-- Wrapping addition. -/
  | add
  /-- Wrapping subtraction. -/
  | sub
  /-- Wrapping multiplication. -/
  | mul
  /-- Division, zero at a zero divisor. -/
  | div
  /-- Remainder, the dividend at a zero divisor. -/
  | mod
  deriving Repr, DecidableEq

/-- The comparisons `==`, `<` and `<=`, each producing a `Bool` predicate. -/
inductive Compare where
  /-- Equality, `==`. -/
  | eq
  /-- Strict order, `<`. -/
  | lt
  /-- Order, `<=`. -/
  | le
  deriving Repr, DecidableEq

/-- The conversions between a scalar type and `UInt64` indices that `Arithmetic.ofOps` uses. -/
class IndexCast (α : Type) where
  /-- The index of a scalar. -/
  toIndex : α → UInt64
  /-- The scalar of an index. -/
  ofIndex : UInt64 → α

/-- `Float32` truncates toward zero and saturates (`Float32.toUInt64`: `0` at a NaN or below zero,
`2^64 - 1` at or above `2^64`), and rounds an index to nearest even (`UInt64.toFloat32`). -/
instance instIndexCastFloat32 : IndexCast Float32 where
  toIndex := Float32.toUInt64
  ofIndex := UInt64.toFloat32

/-- `Float` converts as `Float32` does, in binary64 (`Float.toUInt64`, `UInt64.toFloat`). -/
instance instIndexCastFloat : IndexCast Float where
  toIndex := Float.toUInt64
  ofIndex := UInt64.toFloat

/-- An arithmetic implementation fixes scalar operations, comparisons and the conversions between
scalars and indices for the whole kernel. -/
structure Arithmetic (α : Type) where
  /-- Each binary scalar operation. -/
  binary : ScalarOp → α → α → α
  /-- Scalar negation. -/
  neg : α → α
  /-- Each scalar comparison. -/
  compare : Compare → α → α → Bool
  /-- `fma x y z` is `x * y + z` with one rounding. -/
  fma : α → α → α → α
  /-- The index of a scalar. -/
  toIndex : α → UInt64
  /-- The scalar of an index. -/
  ofIndex : UInt64 → α

/-- The arithmetic `A` of `β` carried to `α` along `decode` and `encode`: an operation, the fused
multiply-add included, decodes its operands, computes with `A` and encodes the result, a
comparison compares the decoded operands, and the conversions to and from indices decode their
scalar operand or encode their scalar result. -/
def Arithmetic.transfer {α β : Type} (A : Arithmetic β) (decode : α → β) (encode : β → α) :
    Arithmetic α where
  binary op x y := encode (A.binary op (decode x) (decode y))
  neg x := encode (A.neg (decode x))
  compare op x y := A.compare op (decode x) (decode y)
  fma x y z := encode (A.fma (decode x) (decode y) (decode z))
  toIndex x := A.toIndex (decode x)
  ofIndex i := encode (A.ofIndex i)

/-- `f` carries the arithmetic `A` to `B`: it commutes with every operation, the fused
multiply-add included, every comparison of `A` is the comparison of `B` of the images, the index
of a scalar is the index of its image, and `f` commutes with the scalar of an index. -/
structure Arithmetic.IsHom {α β : Type} (A : Arithmetic α) (B : Arithmetic β) (f : α → β) :
    Prop where
  /-- `f` commutes with every binary operation. -/
  map_binary : ∀ op x y, f (A.binary op x y) = B.binary op (f x) (f y)
  /-- `f` commutes with negation. -/
  map_neg : ∀ x, f (A.neg x) = B.neg (f x)
  /-- Every comparison is the comparison of the images. -/
  compare_eq : ∀ op x y, A.compare op x y = B.compare op (f x) (f y)
  /-- `f` commutes with the fused multiply-add. -/
  map_fma : ∀ x y z, f (A.fma x y z) = B.fma (f x) (f y) (f z)
  /-- The index of a scalar is the index of its image. -/
  toIndex_eq : ∀ x, A.toIndex x = B.toIndex (f x)
  /-- `f` commutes with the scalar of an index. -/
  map_ofIndex : ∀ i, f (A.ofIndex i) = B.ofIndex i

/-- When `decode` undoes `encode`, `decode` carries `Arithmetic.transfer A decode encode` to `A`. -/
theorem Arithmetic.isHom_transfer {α β : Type} {A : Arithmetic β} {decode : α → β}
    {encode : β → α} (h : ∀ y, decode (encode y) = y) :
    (A.transfer decode encode).IsHom A decode where
  map_binary _ _ _ := h _
  map_neg _ := h _
  compare_eq _ _ _ := rfl
  map_fma _ _ _ := h _
  toIndex_eq _ := rfl
  map_ofIndex _ := h _

/-- Homomorphisms of arithmetic compose. -/
theorem Arithmetic.IsHom.comp {α β γ : Type} {A : Arithmetic α} {B : Arithmetic β}
    {C : Arithmetic γ} {f : α → β} {g : β → γ} (hg : B.IsHom C g) (hf : A.IsHom B f) :
    A.IsHom C (g ∘ f) where
  map_binary op x y := by simp only [Function.comp, hf.map_binary, hg.map_binary]
  map_neg x := by simp only [Function.comp, hf.map_neg, hg.map_neg]
  compare_eq op x y := by simp only [Function.comp, hf.compare_eq, hg.compare_eq]
  map_fma x y z := by simp only [Function.comp, hf.map_fma, hg.map_fma]
  toIndex_eq x := by simp only [Function.comp, hf.toIndex_eq, hg.toIndex_eq]
  map_ofIndex i := by simp only [Function.comp, hf.map_ofIndex, hg.map_ofIndex]

/-- A function that fixes every value carries every arithmetic to itself. -/
theorem Arithmetic.isHom_of_eq_id {α : Type} {A : Arithmetic α} {f : α → α}
    (h : ∀ x, f x = x) : A.IsHom A f where
  map_binary _ _ _ := by simp only [h]
  map_neg _ := by simp only [h]
  compare_eq _ _ _ := by simp only [h]
  map_fma _ _ _ := by simp only [h]
  toIndex_eq _ := by simp only [h]
  map_ofIndex _ := by simp only [h]

/-- Evaluation failures retain the offending input, address, or unsupported output size. -/
inductive Error where
  /-- A read of input `operand`, which does not exist. -/
  | missingInput (operand : Nat)
  /-- A read of input `operand` at `index`, outside its `size` entries. -/
  | bounds (operand : Nat) (index : UInt64) (size : Nat)
  /-- An output of `count` entries, more than `UInt64.size`. -/
  | size (count : Nat)
  deriving Repr, DecidableEq

/-- An input reader: given an input number and an index it returns the element or an `Error`.
Reference execution and lowered execution use the same reader. -/
abbrev Reader (α : Type) := Nat → UInt64 → Except Error α

/-- The reader of the array `a` as input `op`: entry `i`, or a failed read at or past the end. -/
def Reader.ofArray {α : Type} (a : Array α) (op : Nat) (i : UInt64) : Except Error α :=
  if h : i.toNat < a.size then .ok a[i.toNat] else .error (.bounds op i a.size)

/-- The reader of the arrays `inputs`: input `op` is `inputs[op]` read by `Reader.ofArray`, and an
input that is not there is empty, so a read past the end of an array, or of an input that is not
there, fails. -/
def Reader.ofArrays {α : Type} (inputs : Array (Array α)) : Reader α := fun op =>
  Reader.ofArray (inputs[op]?.getD #[]) op

/-- Reader `R` holds the array `a` as input `op`: every entry of `a` reads back unchanged. -/
def Reader.Holds {α : Type} (R : Reader α) (op : Nat) (a : Array α) : Prop :=
  ∀ (i : UInt64) (h : i.toNat < a.size), R op i = .ok a[i.toNat]

/-- The reader of the arrays `inputs` holds each of them as its input. -/
theorem Reader.Holds.ofArrays {α : Type} {inputs : Array (Array α)} {op : Nat} {a : Array α}
    (h : inputs[op]? = some a) : (Reader.ofArrays inputs).Holds op a := fun i hi => by
  simp only [Reader.ofArrays, Reader.ofArray, h, Option.getD_some, hi, ↓reduceDIte]

/-- A reader that holds `a` as input `op` reads what the reader of `a` reads wherever that read
succeeds. -/
theorem Reader.Holds.eq_ok_of_reader {α : Type} {R : Reader α} {op : Nat} {a : Array α}
    (h : R.Holds op a) (op' : Nat) (i : UInt64) (y : α) (hy : Reader.ofArray a op' i = .ok y) :
    R op i = .ok y := by
  unfold Reader.ofArray at hy
  split at hy
  · cases hy
    exact h i ‹_›
  · cases hy

/-- Input `i` holds at least `need[i]` scalars, and `read` is the checked reader of inputs of
lengths `size` and contents `load`: a read at or past an input's length fails. This is what a
certificate for direct reads assumes of the inputs (`Kernel.Expr.Fits`). -/
def Reader.Checked {α : Type} (read : Reader α) (need : Array UInt64) (size : Nat → UInt64)
    (load : Nat → UInt64 → α) : Prop :=
  ∀ operand n, need[operand]? = some n → n ≤ size operand ∧ ∀ index,
    read operand index = if index ≥ size operand then
      .error (.bounds operand index (size operand).toNat) else .ok (load operand index)

/-- The checked reader of inputs at least as long as `need` requires. -/
theorem Reader.Checked.of {α : Type} {read : Reader α} {need : Array UInt64}
    {size : Nat → UInt64} {load : Nat → UInt64 → α}
    (hRead : ∀ operand, operand < need.size → ∀ index,
      read operand index = if index ≥ size operand then
        .error (.bounds operand index (size operand).toNat) else .ok (load operand index))
    (hNeed : ∀ operand n, need[operand]? = some n → n ≤ size operand) :
    read.Checked need size load :=
  fun operand n h => ⟨hNeed operand n h, hRead operand (Array.getElem?_eq_some_iff.mp h).1⟩

/-- A typed kernel expression: scalar and index arithmetic in a fixed order, single-rounding
fused multiply-adds, lazy conditionals, `let` bindings and bounded sequential folds.

In a fold body the accumulator is the newest variable and the iteration index the one before it.
A count of zero leaves the initial value unchanged.
-/
inductive Expr (α : Type) : List Ty → Ty → Type where
  /-- A scalar constant. -/
  | scalar {Γ : List Ty} (value : α) : Expr α Γ .scalar
  /-- An index constant. -/
  | index {Γ : List Ty} (value : UInt64) : Expr α Γ .index
  /-- A Boolean constant. -/
  | predicate {Γ : List Ty} (value : Bool) : Expr α Γ .predicate
  /-- A variable in scope. -/
  | var {Γ : List Ty} {t : Ty} (v : Var Γ t) : Expr α Γ t
  /-- The entry of input `operand` at `index`. -/
  | load {Γ : List Ty} (operand : Nat) (index : Expr α Γ .index) : Expr α Γ .scalar
  /-- A binary scalar operation. -/
  | binary {Γ : List Ty} (op : ScalarOp) (x y : Expr α Γ .scalar) : Expr α Γ .scalar
  /-- Scalar negation. -/
  | neg {Γ : List Ty} (x : Expr α Γ .scalar) : Expr α Γ .scalar
  /-- `x * y + z` with one rounding. -/
  | fma {Γ : List Ty} (x y z : Expr α Γ .scalar) : Expr α Γ .scalar
  /-- A binary index operation. -/
  | indexBinary {Γ : List Ty} (op : IndexOp) (x y : Expr α Γ .index) : Expr α Γ .index
  /-- The index of a scalar, by the arithmetic's `toIndex`. -/
  | toIndex {Γ : List Ty} (x : Expr α Γ .scalar) : Expr α Γ .index
  /-- The scalar of an index, by the arithmetic's `ofIndex`. -/
  | ofIndex {Γ : List Ty} (x : Expr α Γ .index) : Expr α Γ .scalar
  /-- A comparison of two scalars. -/
  | compare {Γ : List Ty} (op : Compare) (x y : Expr α Γ .scalar) : Expr α Γ .predicate
  /-- A comparison of two indices. -/
  | indexCompare {Γ : List Ty} (op : Compare) (x y : Expr α Γ .index) : Expr α Γ .predicate
  /-- `yes` when `p` holds and `no` otherwise, evaluating only the selected arm. -/
  | cond {Γ : List Ty} {t : Ty} (p : Expr α Γ .predicate) (yes no : Expr α Γ t) : Expr α Γ t
  /-- `body` with `value` bound as its newest variable. -/
  | letIn {Γ : List Ty} {s t : Ty} (value : Expr α Γ s) (body : Expr α (s :: Γ) t) : Expr α Γ t
  /-- Fold `body` over the indices below `count` in increasing order, starting from `initial`. -/
  | fold {Γ : List Ty} (count : Expr α Γ .index) (initial : Expr α Γ .scalar)
      (body : Expr α (.scalar :: .index :: Γ) .scalar) : Expr α Γ .scalar

/-- Index arithmetic with Lean's `UInt64` semantics, so `x / 0 = 0` and `x % 0 = x`. -/
def IndexOp.eval : IndexOp → UInt64 → UInt64 → UInt64
  | .add, x, y => x + y
  | .sub, x, y => x - y
  | .mul, x, y => x * y
  | .div, x, y => x / y
  | .mod, x, y => x % y

/-- Unsigned comparisons do not reinterpret indices as signed integers. -/
def Compare.isTrueForIndices : Compare → UInt64 → UInt64 → Bool
  | .eq, x, y => x == y
  | .lt, x, y => x < y
  | .le, x, y => x ≤ y

/-- Apply `step` a fixed number of times at consecutive indices, stopping at the first error. -/
def iterate {α : Type} (step : UInt64 → α → Except Error α) :
    Nat → UInt64 → α → Except Error α
  | 0, _, acc => .ok acc
  | n + 1, i, acc => do
      let acc ← step i acc
      iterate step n (i + 1) acc

/-- Pointwise equal step functions give equal folds, failures included. -/
@[congr] theorem iterate_congr {α : Type} {f g : UInt64 → α → Except Error α}
    (h : ∀ i acc, f i acc = g i acc) (n : Nat) (i : UInt64) (acc : α) :
    iterate f n i acc = iterate g n i acc := by
  have : f = g := funext fun i => funext (h i)
  subst g
  rfl

/-- Running `n + 1` steps is running `n` steps and then one more at index `i + n.toUInt64`, so the
order of reads and arithmetic is kept. `n.toUInt64` wraps like the counter of `iterate`. -/
theorem iterate_succ {α : Type} (step : UInt64 → α → Except Error α)
    (n : Nat) (i : UInt64) (acc : α) :
    iterate step (n + 1) i acc = (do
      let value ← iterate step n i acc
      step (i + n.toUInt64) value) := by
  induction n generalizing i acc with
  | zero =>
      change (step i acc >>= fun value => Except.ok value) = step (i + 0) acc
      rw [UInt64.add_zero]
      simp only [Bind.bind, Except.bind]
      cases step i acc <;> rfl
  | succ n ih =>
      change (step i acc >>= fun value => iterate step (n + 1) (i + 1) value) =
        ((step i acc >>= fun value => iterate step n (i + 1) value) >>=
          fun value => step (i + (n + 1).toUInt64) value)
      cases h : step i acc with
      | error e => simp [Bind.bind, Except.bind]
      | ok value =>
          simp only [Bind.bind, Except.bind]
          rw [ih]
          have hIndex : (i + 1) + n.toUInt64 = i + (n + 1).toUInt64 := by
            simp only [Nat.toUInt64, UInt64.ofNat_add, UInt64.ofNat_one]
            rw [UInt64.add_assoc, UInt64.add_comm 1]
          rw [hIndex]
          rfl

/-- If `f 0 = initial` and `f (n + 1)` applies `step n.toUInt64` to `f n`, then the loop
`iterate step n 0` started from `initial` computes `f n`.

Recursive calculations reach the loop backend through this theorem. Errors keep their order (no
later step or final result masks an earlier failed read), and nothing is assumed about the scalar
arithmetic or the grouping of its operations.
-/
theorem iterate_eq_recurrence {α : Type} (f : Nat → Except Error α)
    (step : UInt64 → α → Except Error α) (initial : Except Error α)
    (hzero : f 0 = initial)
    (hsucc : ∀ n, f (n + 1) = (do
      let previous ← f n
      step n.toUInt64 previous)) (n : Nat) :
    (do let value ← initial; iterate step n 0 value) = f n := by
  induction n with
  | zero => cases initial <;> simp [iterate, hzero, Bind.bind, Except.bind]
  | succ n ih =>
      rw [hsucc, ← ih]
      cases initial <;> simp [iterate_succ, Bind.bind, Except.bind]

/-- Reference semantics: operands are evaluated left to right and folds are never reassociated. -/
def Expr.eval {α : Type} (arithmetic : Arithmetic α) (read : Reader α)
    {Γ : List Ty} {t : Ty} (env : Env α Γ) : Expr α Γ t → Except Error (t.Value α)
  | .scalar x => .ok x
  | .index i => .ok i
  | .predicate p => .ok p
  | .var v => .ok (env.get v)
  | .load operand i => do read operand (← i.eval arithmetic read env)
  | .binary op x y => do
      let x ← x.eval arithmetic read env
      let y ← y.eval arithmetic read env
      return arithmetic.binary op x y
  | .neg x => do return arithmetic.neg (← x.eval arithmetic read env)
  | .fma x y z => do
      let x ← x.eval arithmetic read env
      let y ← y.eval arithmetic read env
      let z ← z.eval arithmetic read env
      return arithmetic.fma x y z
  | .indexBinary op x y => do
      let x ← x.eval arithmetic read env
      let y ← y.eval arithmetic read env
      return op.eval x y
  | .toIndex x => do return arithmetic.toIndex (← x.eval arithmetic read env)
  | .ofIndex x => do return arithmetic.ofIndex (← x.eval arithmetic read env)
  | .compare op x y => do
      let x ← x.eval arithmetic read env
      let y ← y.eval arithmetic read env
      return arithmetic.compare op x y
  | .indexCompare op x y => do
      let x ← x.eval arithmetic read env
      let y ← y.eval arithmetic read env
      return op.isTrueForIndices x y
  | .cond p yes no => do
      let p ← p.eval arithmetic read env
      bif p then yes.eval arithmetic read env else no.eval arithmetic read env
  | .letIn value body => do
      let value ← value.eval arithmetic read env
      body.eval arithmetic read (env.push value)
  | .fold count initial body => do
      let count ← count.eval arithmetic read env
      let initial ← initial.eval arithmetic read env
      iterate (fun i acc => body.eval arithmetic read
        (Env.push (t := .scalar) acc (Env.push (t := .index) i env)))
        count.toNat 0 initial

/-- Whether `e` has a fused multiply-add, which a format without one on the device
(`ScalarFormat.supportsFma`) cannot run. -/
def Expr.usesFma {α : Type} {Γ : List Ty} {t : Ty} : Expr α Γ t → Bool
  | .scalar _ | .index _ | .predicate _ | .var _ => false
  | .load _ i => i.usesFma
  | .binary _ x y | .compare _ x y => x.usesFma || y.usesFma
  | .indexBinary _ x y | .indexCompare _ x y => x.usesFma || y.usesFma
  | .neg x => x.usesFma
  | .toIndex x | .ofIndex x => x.usesFma
  | .fma .. => true
  | .cond p yes no => p.usesFma || yes.usesFma || no.usesFma
  | .letIn value body => value.usesFma || body.usesFma
  | .fold count initial body => count.usesFma || initial.usesFma || body.usesFma

/-- Whether every load of `e` reads an input below `n`. -/
def Expr.isWithinInputBound {α : Type} {Γ : List Ty} {t : Ty} (n : Nat) : Expr α Γ t → Bool
  | .scalar _ | .index _ | .predicate _ | .var _ => true
  | .load operand i => decide (operand < n) && i.isWithinInputBound n
  | .binary _ x y => x.isWithinInputBound n && y.isWithinInputBound n
  | .neg x => x.isWithinInputBound n
  | .fma x y z => x.isWithinInputBound n && y.isWithinInputBound n && z.isWithinInputBound n
  | .indexBinary _ x y => x.isWithinInputBound n && y.isWithinInputBound n
  | .toIndex x => x.isWithinInputBound n
  | .ofIndex x => x.isWithinInputBound n
  | .compare _ x y => x.isWithinInputBound n && y.isWithinInputBound n
  | .indexCompare _ x y => x.isWithinInputBound n && y.isWithinInputBound n
  | .cond p yes no => p.isWithinInputBound n && yes.isWithinInputBound n && no.isWithinInputBound n
  | .letIn value body => value.isWithinInputBound n && body.isWithinInputBound n
  | .fold count initial body =>
      count.isWithinInputBound n && initial.isWithinInputBound n && body.isWithinInputBound n

/-- An expression whose loads read inputs below `n` has the same value under readers that agree
below `n`. -/
theorem Expr.eval_eq_of_isWithinInputBound {α : Type} {Γ : List Ty} {t : Ty} {n : Nat}
    (arithmetic : Arithmetic α) {read R : Reader α} (hR : ∀ op < n, R op = read op)
    (e : Expr α Γ t) :
    e.isWithinInputBound n → ∀ env :
        Env α Γ, e.eval arithmetic R env = e.eval arithmetic read env := by
  induction e with
  | scalar | index | predicate | var => intro _ _; rfl
  | load operand i ih =>
    intro h env
    simp only [isWithinInputBound, Bool.and_eq_true, decide_eq_true_eq] at h
    simp only [Expr.eval, ih h.2 env, hR operand h.1]
  | binary op x y hx hy =>
    intro h env
    simp only [isWithinInputBound, Bool.and_eq_true] at h
    simp only [Expr.eval, hx h.1 env, hy h.2 env]
  | neg x hx =>
    intro h env
    simp only [isWithinInputBound] at h
    simp only [Expr.eval, hx h env]
  | fma x y z hx hy hz =>
    intro h env
    simp only [isWithinInputBound, Bool.and_eq_true] at h
    simp only [Expr.eval, hx h.1.1 env, hy h.1.2 env, hz h.2 env]
  | indexBinary op x y hx hy =>
    intro h env
    simp only [isWithinInputBound, Bool.and_eq_true] at h
    simp only [Expr.eval, hx h.1 env, hy h.2 env]
  | toIndex x hx =>
    intro h env
    simp only [isWithinInputBound] at h
    simp only [Expr.eval, hx h env]
  | ofIndex x hx =>
    intro h env
    simp only [isWithinInputBound] at h
    simp only [Expr.eval, hx h env]
  | compare op x y hx hy =>
    intro h env
    simp only [isWithinInputBound, Bool.and_eq_true] at h
    simp only [Expr.eval, hx h.1 env, hy h.2 env]
  | indexCompare op x y hx hy =>
    intro h env
    simp only [isWithinInputBound, Bool.and_eq_true] at h
    simp only [Expr.eval, hx h.1 env, hy h.2 env]
  | cond p yes no hp hy hn =>
    intro h env
    simp only [isWithinInputBound, Bool.and_eq_true] at h
    simp only [Expr.eval, hp h.1.1 env, hy h.1.2 env, hn h.2 env]
  | letIn value body hv hb =>
    intro h env
    simp only [isWithinInputBound, Bool.and_eq_true] at h
    simp only [Expr.eval, hv h.1 env, hb h.2]
  | fold count initial body hc hi hb =>
    intro h env
    simp only [isWithinInputBound, Bool.and_eq_true] at h
    simp only [Expr.eval, hc h.1.1 env, hi h.1.2 env, hb h.2]

/-- The position of a variable in its scope, the newest variable at `0`. -/
def Var.position {Γ : List Ty} {t : Ty} : Var Γ t → Nat
  | .zero => 0
  | .succ v => v.position + 1

/-- Whether the index expression `e` is the variable at position `k` of its scope. -/
def Expr.isVarAt {α : Type} {Γ : List Ty} {t : Ty} (k : Nat) : Expr α Γ t → Bool
  | .var v => v.position == k
  | _ => false

/-- Whether every load of `e` reads its input at the variable at position `k` of the scope, and
nowhere else: under a `let` the variable is one position further, under a fold two. A kernel body
(scope `[.index]`) with `readsAt 0` reads each input only at the output index
(`eval_eq_of_readsAt`), so inputs of the output's size keep its reads in bounds. -/
def Expr.readsAt {α : Type} {Γ : List Ty} {t : Ty} (k : Nat) : Expr α Γ t → Bool
  | .scalar _ | .index _ | .predicate _ | .var _ => true
  | .load _ i => i.isVarAt k
  | .binary _ x y => x.readsAt k && y.readsAt k
  | .neg x => x.readsAt k
  | .fma x y z => x.readsAt k && y.readsAt k && z.readsAt k
  | .indexBinary _ x y => x.readsAt k && y.readsAt k
  | .toIndex x => x.readsAt k
  | .ofIndex x => x.readsAt k
  | .compare _ x y => x.readsAt k && y.readsAt k
  | .indexCompare _ x y => x.readsAt k && y.readsAt k
  | .cond p yes no => p.readsAt k && yes.readsAt k && no.readsAt k
  | .letIn value body => value.readsAt k && body.readsAt (k + 1)
  | .fold count initial body => count.readsAt k && initial.readsAt k && body.readsAt (k + 2)

/-- An index expression that is the variable at position `k` evaluates to that variable's value. -/
theorem Expr.eval_of_isVarAt {α : Type} (arithmetic : Arithmetic α) (read : Reader α)
    {Γ : List Ty} {k : Nat} {i : UInt64} {env : Env α Γ}
    (hEnv : ∀ v : Var Γ .index, v.position = k → env.get v = i) :
    ∀ e : Expr α Γ .index, e.isVarAt k → e.eval arithmetic read env = .ok i := by
  intro e h
  cases e with
  | var v =>
    simp only [isVarAt, beq_iff_eq] at h
    simp only [Expr.eval, hEnv v h]
  | _ => simp [isVarAt] at h

/-- An expression that reads its inputs only at the variable at position `k`, whose value is `i`,
has the same value under readers that agree at `i`: it reads no other entry of any input. -/
theorem Expr.eval_eq_of_readsAt {α : Type} (arithmetic : Arithmetic α) {read R : Reader α}
    {i : UInt64} (hR : ∀ operand, R operand i = read operand i)
    {Γ : List Ty} {t : Ty} (e : Expr α Γ t) :
    ∀ {k : Nat}, e.readsAt k → ∀ env : Env α Γ,
      (∀ v : Var Γ .index, v.position = k → env.get v = i) →
      e.eval arithmetic R env = e.eval arithmetic read env := by
  induction e with
  | scalar | index | predicate | var => intro _ _ _ _; rfl
  | load operand idx _ =>
    intro k h env hEnv
    simp only [readsAt] at h
    simp only [Expr.eval, Expr.eval_of_isVarAt arithmetic R hEnv idx h,
      Expr.eval_of_isVarAt arithmetic read hEnv idx h]
    exact hR operand
  | binary op x y hx hy =>
    intro k h env hEnv
    simp only [readsAt, Bool.and_eq_true] at h
    simp only [Expr.eval, hx h.1 env hEnv, hy h.2 env hEnv]
  | neg x hx =>
    intro k h env hEnv
    simp only [readsAt] at h
    simp only [Expr.eval, hx h env hEnv]
  | fma x y z hx hy hz =>
    intro k h env hEnv
    simp only [readsAt, Bool.and_eq_true] at h
    simp only [Expr.eval, hx h.1.1 env hEnv, hy h.1.2 env hEnv, hz h.2 env hEnv]
  | indexBinary op x y hx hy =>
    intro k h env hEnv
    simp only [readsAt, Bool.and_eq_true] at h
    simp only [Expr.eval, hx h.1 env hEnv, hy h.2 env hEnv]
  | toIndex x hx =>
    intro k h env hEnv
    simp only [readsAt] at h
    simp only [Expr.eval, hx h env hEnv]
  | ofIndex x hx =>
    intro k h env hEnv
    simp only [readsAt] at h
    simp only [Expr.eval, hx h env hEnv]
  | compare op x y hx hy =>
    intro k h env hEnv
    simp only [readsAt, Bool.and_eq_true] at h
    simp only [Expr.eval, hx h.1 env hEnv, hy h.2 env hEnv]
  | indexCompare op x y hx hy =>
    intro k h env hEnv
    simp only [readsAt, Bool.and_eq_true] at h
    simp only [Expr.eval, hx h.1 env hEnv, hy h.2 env hEnv]
  | cond p yes no hp hy hn =>
    intro k h env hEnv
    simp only [readsAt, Bool.and_eq_true] at h
    simp only [Expr.eval, hp h.1.1 env hEnv, hy h.1.2 env hEnv, hn h.2 env hEnv]
  | letIn value body hv hb =>
    intro k h env hEnv
    simp only [readsAt, Bool.and_eq_true] at h
    simp only [Expr.eval, hv h.1 env hEnv]
    cases value.eval arithmetic read env with
    | error => rfl
    | ok x =>
      refine hb h.2 _ fun v hv' => ?_
      cases v with
      | zero => simp [Var.position] at hv'
      | succ v => exact hEnv v (by simpa [Var.position] using hv')
  | fold count initial body hc hi hb =>
    intro k h env hEnv
    simp only [readsAt, Bool.and_eq_true] at h
    have hPush : ∀ (n : UInt64) (acc : α), ∀ v : Var _ .index, v.position = k + 2 →
        (Env.push (t := .scalar) acc (Env.push (t := .index) n env)).get v = i := by
      intro n acc v hv'
      cases v with
      | succ v =>
        cases v with
        | zero => simp [Var.position] at hv'
        | succ v => exact hEnv v (by simpa [Var.position] using hv')
    simp only [Expr.eval, hc h.1.1 env hEnv, hi h.1.2 env hEnv]
    have hStep : (fun n acc => body.eval arithmetic R
          (Env.push (t := .scalar) acc (Env.push (t := .index) n env))) =
        (fun n acc => body.eval arithmetic read
          (Env.push (t := .scalar) acc (Env.push (t := .index) n env))) := by
      funext n acc
      exact hb h.2 _ (hPush n acc)
    rw [hStep]

/-- A type-preserving change of variable addresses. -/
abbrev Renaming (Γ Δ : List Ty) := {t : Ty} → Var Γ t → Var Δ t

/-- Extend a renaming under a binder, mapping the bound variable to itself. -/
def Renaming.lift {Γ Δ : List Ty} {s : Ty} (ρ : Renaming Γ Δ) :
    Renaming (s :: Γ) (s :: Δ)
  | _, .zero => .zero
  | _, .succ v => .succ (ρ v)

/-- Rename local variables without changing the expression's operation order. -/
def Expr.rename {α : Type} {Γ Δ : List Ty} {t : Ty} (ρ : Renaming Γ Δ) :
    Expr α Γ t → Expr α Δ t
  | .scalar x => .scalar x
  | .index i => .index i
  | .predicate p => .predicate p
  | .var v => .var (ρ v)
  | .load operand i => .load operand (i.rename ρ)
  | .binary op x y => .binary op (x.rename ρ) (y.rename ρ)
  | .neg x => .neg (x.rename ρ)
  | .fma x y z => .fma (x.rename ρ) (y.rename ρ) (z.rename ρ)
  | .indexBinary op x y => .indexBinary op (x.rename ρ) (y.rename ρ)
  | .toIndex x => .toIndex (x.rename ρ)
  | .ofIndex x => .ofIndex (x.rename ρ)
  | .compare op x y => .compare op (x.rename ρ) (y.rename ρ)
  | .indexCompare op x y => .indexCompare op (x.rename ρ) (y.rename ρ)
  | .cond p yes no => .cond (p.rename ρ) (yes.rename ρ) (no.rename ρ)
  | .letIn value body => .letIn (value.rename ρ) (body.rename ρ.lift)
  | .fold count initial body =>
      .fold (count.rename ρ) (initial.rename ρ)
        (body.rename (Renaming.lift (s := .scalar) (Renaming.lift (s := .index) ρ)))

/-- Pull an environment back along a renaming: variable `v` gets the value of `ρ v`. -/
def Env.pull {α : Type} {Γ Δ : List Ty} (ρ : Renaming Γ Δ) (env : Env α Δ) : Env α Γ :=
  ⟨fun v => env.get (ρ v)⟩

/-- Pulling back along a lifted renaming commutes with pushing a value: the newest variable keeps
`value`, and the others are pulled back along `ρ`. -/
theorem Env.pull_push {α : Type} {Γ Δ : List Ty} {s : Ty}
    (ρ : Renaming Γ Δ) (env : Env α Δ) (value : s.Value α) :
    (Env.pull (Renaming.lift ρ) (Env.push value env) : Env α (s :: Γ)) =
      (Env.push value (Env.pull ρ env) : Env α (s :: Γ)) := by
  apply congrArg (@Env.mk α (s :: Γ))
  funext t v
  cases v <;> rfl

/-- Pulling an environment back along the shift past its newest variable drops that variable. -/
@[simp] theorem Env.pull_succ_push {α : Type} {Γ : List Ty} {s : Ty} (value : s.Value α)
    (env : Env α Γ) : Env.pull (fun v => Var.succ v) (env.push value) = env := rfl

/-- Moving local variables is valid for arbitrary scalar arithmetic and failing input reads. -/
theorem Expr.eval_rename {α : Type} {Γ : List Ty} {t : Ty} (expr : Expr α Γ t)
    (arithmetic : Arithmetic α) (read : Reader α) {Δ : List Ty}
    (ρ : Renaming Γ Δ) (env : Env α Δ) :
    (expr.rename ρ).eval arithmetic read env = expr.eval arithmetic read (env.pull ρ) := by
  induction expr generalizing Δ with
  | scalar | index | predicate | var => rfl
  | load operand i ih => simp only [rename, eval, ih]
  | binary op x y hx hy => simp only [rename, eval, hx, hy]
  | neg x hx => simp only [rename, eval, hx]
  | fma x y z hx hy hz => simp only [rename, eval, hx, hy, hz]
  | indexBinary op x y hx hy => simp only [rename, eval, hx, hy]
  | toIndex x hx => simp only [rename, eval, hx]
  | ofIndex x hx => simp only [rename, eval, hx]
  | compare op x y hx hy => simp only [rename, eval, hx, hy]
  | indexCompare op x y hx hy => simp only [rename, eval, hx, hy]
  | cond p yes no hp hy hn => simp only [rename, eval, hp, hy, hn]
  | letIn value body hv hb => simp only [rename, eval, hv, hb, Env.pull_push]
  | fold count initial body hc hi hb =>
      simp only [rename, eval, hc, hi]
      congr 1
      funext n
      congr 1
      funext acc
      apply iterate_congr
      intro i value
      rw [hb, Env.pull_push, Env.pull_push]

/-! ## Variables bound in groups

`Env.slots` binds `n` values of one type in front of a scope, `Var.slot n i` is value `i` of them
and `Var.skip n v` is the variable `v` behind them. A `Var` stores the scope of every successor
step, so the recursive `Var.slot` and `Var.skip`, which build each step's scope
`List.replicate k t ++ Γ` afresh, allocate quadratically many list cells, and a tiled product with
hundreds of accumulators needs tens of gigabytes to generate. Compiled code runs `Var.slotFast`
and `Var.skipFast` instead (`@[csimp]`), which build the same variables on the tails of one
scope. -/

/-- Bind `n` values of type `t` in front of `env`, the newest to `value 0` and the oldest to
`value (n - 1)`. -/
def Env.slots {α : Type} {t : Ty} : (n : Nat) → {Γ : List Ty} → (Fin n → t.Value α) →
    Env α Γ → Env α (List.replicate n t ++ Γ)
  | 0, _, _, env => env
  | n + 1, _, value, env => (Env.slots n (fun i => value i.succ) env).push (t := t) (value 0)

/-- Variable `i` of `n` variables of type `t` bound in front of `Γ`, as `Env.slots` binds them. -/
def Var.slot {t : Ty} {Γ : List Ty} : (n : Nat) → Fin n → Var (List.replicate n t ++ Γ) t
  | _ + 1, ⟨0, _⟩ => .zero
  | n + 1, ⟨i + 1, h⟩ => .succ (Var.slot n ⟨i, Nat.lt_of_succ_lt_succ h⟩)

/-- The variable `v` of `Γ` behind `n` variables of type `s`. -/
def Var.skip {s t : Ty} {Γ : List Ty} : (n : Nat) → Var Γ t → Var (List.replicate n s ++ Γ) t
  | 0, v => v
  | n + 1, v => .succ (Var.skip n v)

/-- Variable `i` of the variables that `Env.slots` binds holds `value i`. -/
@[simp] theorem Env.get_slots_slot {α : Type} {Γ : List Ty} {t : Ty} (env : Env α Γ) :
    ∀ (n : Nat) (value : Fin n → t.Value α) (i : Fin n),
      (Env.slots n value env).get (Var.slot n i) = value i
  | _ + 1, _, ⟨0, _⟩ => rfl
  | n + 1, value, ⟨i + 1, h⟩ =>
      Env.get_slots_slot env n (fun i => value i.succ) ⟨i, Nat.lt_of_succ_lt_succ h⟩

/-- The variables that `Env.slots` binds hide none of the variables behind them. -/
@[simp] theorem Env.get_slots_skip {α : Type} {Γ : List Ty} {s t : Ty} (env : Env α Γ)
    (v : Var Γ t) : ∀ (n : Nat) (value : Fin n → s.Value α),
      (Env.slots n value env).get (Var.skip n v) = env.get v
  | 0, _ => rfl
  | n + 1, value => Env.get_slots_skip env v n (fun i => value i.succ)

/-- Pulling an environment back past the variables that `Env.slots` binds recovers the
environment behind them. -/
@[simp] theorem Env.pull_slots_skip {α : Type} {s : Ty} {n : Nat} {Γ : List Ty}
    (value : Fin n → s.Value α) (env : Env α Γ) :
    (Env.slots n value env).pull (Var.skip n) = env := by
  apply congrArg (@Env.mk α Γ)
  funext t v
  exact Env.get_slots_skip env v n value

/-- Variable `i` of a scope `L` whose entry `i` has type `t`, with every stored scope a tail of
`L`. -/
def Var.ofIndex {t : Ty} : (L : List Ty) → (i : Nat) → L[i]? = some t → Var L t
  | s :: _, 0, h => (Option.some.inj h : s = t) ▸ .zero
  | _ :: L, i + 1, h => .succ (Var.ofIndex L i h)

/-- The variable `v` of the scope `L.drop k` under the first `k` entries of `L`, with every stored
scope a tail of `L`. -/
def Var.lift {t : Ty} : (k : Nat) → (L : List Ty) → Var (L.drop k) t → Var L t
  | 0, _, v => v
  | k + 1, _ :: L, v => .succ (Var.lift k L v)
  | _ + 1, [], v => v

/-- Entry `i` of a scope under `n` variables of type `t` has type `t`, for `i < n`. -/
theorem getElem?_replicate_append {t : Ty} {n : Nat} {Γ : List Ty} (i : Fin n) :
    (List.replicate n t ++ Γ)[(i : Nat)]? = some t := by
  simp [List.getElem?_append_left (by simp : (i : Nat) < (List.replicate n t).length)]

/-- Dropping the `n` variables bound in front of a scope recovers the scope. -/
theorem drop_replicate_append {s : Ty} {n : Nat} {Γ : List Ty} :
    (List.replicate n s ++ Γ).drop n = Γ := by
  simp

/-- `Var.slot` built on the tails of one scope. -/
def Var.slotFast {t : Ty} {Γ : List Ty} (n : Nat) (i : Fin n) :
    Var (List.replicate n t ++ Γ) t :=
  Var.ofIndex (List.replicate n t ++ Γ) i (getElem?_replicate_append i)

/-- `Var.skip` built on the tails of one scope. -/
def Var.skipFast {s t : Ty} {Γ : List Ty} (n : Nat) (v : Var Γ t) :
    Var (List.replicate n s ++ Γ) t :=
  Var.lift n (List.replicate n s ++ Γ) (cast (by rw [drop_replicate_append]) v)

/-- `Var.slot n i` is variable `i` of its scope, built by `Var.ofIndex`. -/
theorem Var.slot_eq_ofIndex {t : Ty} {Γ : List Ty} : ∀ (n : Nat) (i : Fin n)
    (h : (List.replicate n t ++ Γ)[(i : Nat)]? = some t),
    Var.slot n i = Var.ofIndex (List.replicate n t ++ Γ) i h
  | _ + 1, ⟨0, _⟩, _ => rfl
  | n + 1, ⟨i + 1, hi⟩, h => by
      show Var.succ _ = Var.succ _
      rw [Var.slot_eq_ofIndex n ⟨i, Nat.lt_of_succ_lt_succ hi⟩ h]
      rfl

/-- Compiled code runs `Var.slot` as `Var.slotFast`. -/
@[csimp] theorem Var.slot_eq_slotFast : @Var.slot = @Var.slotFast := by
  funext t Γ n i
  exact Var.slot_eq_ofIndex n i _

/-- `Var.skip n v` is `v` lifted under the `n` bound variables by `Var.lift`. -/
theorem Var.skip_eq_lift {s t : Ty} {Γ : List Ty} : ∀ (n : Nat) (v : Var Γ t)
    (h : Var Γ t = Var ((List.replicate n s ++ Γ).drop n) t),
    Var.skip n v = Var.lift n (List.replicate n s ++ Γ) (cast h v)
  | 0, v, h => (cast_eq h v).symm
  | n + 1, v, h => by
      show Var.succ _ = Var.succ _
      rw [Var.skip_eq_lift n v h]
      rfl

/-- Compiled code runs `Var.skip` as `Var.skipFast`. -/
@[csimp] theorem Var.skip_eq_skipFast : @Var.skip = @Var.skipFast := by
  funext s t Γ n v
  exact Var.skip_eq_lift n v _

/-- A checked read at an address below what `need` requires of its input gives the input's value. -/
theorem Reader.Checked.read_lt {α : Type} {read : Reader α} {need : Array UInt64}
    {size : Nat → UInt64} {load : Nat → UInt64 → α} (h : read.Checked need size load)
    {operand n x : Nat} (hn : need[operand]? = some n.toUInt64) (hx : x < n) (hnb : n < 2 ^ 64) :
    read operand x.toUInt64 = .ok (load operand x.toUInt64) := by
  obtain ⟨hle, hr⟩ := h operand _ hn
  rw [hr, ite_eq_right_iff.mpr fun h' => absurd h' (by
    rw [ge_iff_le, UInt64.not_le]
    exact UInt64.lt_of_lt_of_le ((Nat.toUInt64_lt_iff (by omega) hnb).mpr hx) hle)]

end TorchLean.Kernel
