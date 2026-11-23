/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Emit
import Std.Data.String.ToNat

/-!
# CUDA operand decoding and checked assignment semantics

`Atom.parse` decodes an atomic operand at its declared type: scalar constants are checked
bit-pattern literals, unsigned constants keep their width and decimal spelling, and variable names
keep their typed addresses. `Unsigned.Denotes` and `Primitive.Denotes` give meaning to the emitted
scalar intrinsics, comparisons, unsigned arithmetic and lazy guards. `Assignment.Denotes` covers
declaration and checked-load text, with its local writes and bounds errors, under the buffer
contract given by `size` and `load`, and direct-read text, where a read outside its input is
undefined behavior. `Statement.Denotes` extends these results to sequences,
branches and unsigned loops, and `Source.Denotes` to the emitted entry point.

The grammar covers the emitter's own output only. Atomic error recording, physical memory and
NVIDIA's compiler are external boundaries.
-/

@[expose] public section

namespace TorchLean.Kernel.CUDA

open Kernel

/-- Decode an atomic operand in the emitter's grammar, rejecting malformed or oversized constants.

Scalar values use the selected native float model, including its canonicalized NaN value. Index
constants need the `ULL` suffix and canonical decimal spelling, and a value of $2^{64}$ or more is
rejected before conversion, so it never wraps. Predicate constants are `true` and `false`.
Variables are decoded at their declared type by `Name.parse`.
-/
def Atom.parse (format : Format) : (t : Ty) → String → Option (Atom format.Value Name t)
  | t, text =>
    match Name.parse t text with
    | some name => some (.var name)
    | none =>
      match t with
      | .scalar => (Literal.parse format text).map fun literal => .scalar literal.value
      | .index => do
          let digits ← unframe "" "ULL" text
          let number ← digits.toNat?
          if digits = Nat.repr number && number < 2 ^ 64 then
            some (.index number.toUInt64)
          else none
      | .predicate =>
          if text = "true" then some (.predicate true)
          else if text = "false" then some (.predicate false) else none

private theorem name_parse_indexLiteral (number : UInt64) :
    Name.parse .index (Nat.repr number.toNat ++ "ULL") = none := by
  cases hparse : Name.parse .index (Nat.repr number.toNat ++ "ULL") with
  | none => rfl
  | some name =>
    have htext := Name.render_parse hparse
    have hdigit : ∀ c ∈ (Nat.repr number.toNat).toList, c.isDigit = true := by
      intro c hc
      exact Nat.isDigit_of_mem_toDigits (b := 10) (n := number.toNat) (by decide) (by decide)
        (by simpa only [Nat.toList_repr] using hc)
    cases name with
    | index =>
      have hmem : 'i' ∈ (Nat.repr number.toNat).toList := by
        have : 'i' ∈ (Nat.repr number.toNat ++ "ULL").toList := by
          rw [← htext]
          simp [Name.render]
        simpa using this
      have := hdigit 'i' hmem
      contradiction
    | temporary n =>
      have hmem : 'u' ∈ (Nat.repr number.toNat).toList := by
        have : 'u' ∈ (Nat.repr number.toNat ++ "ULL").toList := by
          rw [← htext]
          simp [Name.render, Name.letter, String.toList_append]
        simpa using this
      have := hdigit 'u' hmem
      contradiction

/-- Every operand the native emitter renders decodes back to the same value or typed variable.

Scalars travel as their native interchange word, so the decoded value equals the original in
Lean's float model, where NaN payloads are canonical. The statement concerns text only and assumes
nothing about NVIDIA's intrinsics.
-/
theorem Atom.parse_render (format : Format) {t : Ty} (value : Atom format.Value Name t) :
    (render (.native format (fun x => (Literal.ofValue format x).bits)) value).toOption.bind
      (Atom.parse format t) = some value := by
  cases value with
  | var name =>
      change Atom.parse format t name.render = some (.var name)
      simp [Atom.parse, Name.parse_render]
  | index number =>
      have hwidth : number.toNat < 18446744073709551616 := UInt64.toNat_lt number
      have hframe : unframe "" "ULL" (Nat.repr number.toNat ++ "ULL") =
          some (Nat.repr number.toNat) := by
        simpa using unframe_append "" "ULL" (Nat.repr number.toNat)
      change Atom.parse format .index (Nat.repr number.toNat ++ "ULL") = some (.index number)
      simp [Atom.parse, name_parse_indexLiteral, hframe, Nat.toNat?_repr, hwidth]
  | predicate value =>
      change Atom.parse format .predicate (if value then "true" else "false") =
        some (.predicate value)
      cases value <;> simp [Atom.parse, Name.parse, Name.letter, unframe, List.dropPrefix?]
  | scalar value =>
      simp only [render]
      rw [Literal.ofBits_ofValue]
      change Atom.parse format .scalar (Literal.ofValue format value).render = some (.scalar value)
      have hname : Name.parse .scalar (Literal.ofValue format value).render = none := by
        cases hparse : Name.parse .scalar (Literal.ofValue format value).render with
        | none => rfl
        | some name =>
          have htext := Name.render_parse hparse
          cases name with
          | temporary number =>
            have hfirst := congrArg (fun text : String => text.toList.head?) htext
            cases format <;>
              simp [Name.render, Name.letter, Literal.ofValue, Literal.render, toString,
                String.toList_append] at hfirst
      simp [Atom.parse, hname, Literal.parse_render, Literal.value_ofValue]

namespace Unsigned

/-- Semantics of the emitted unsigned-expression grammar.

The leaves are canonical names and `ULL` literals. Arithmetic is unsigned with wraparound, a raw
division or remainder by zero is undefined (`none`), and a conditional's result comes from the
selected arm alone, so an undefined value in the other arm has no effect. The relation describes
the CUDA text and makes no assumption about NVIDIA's implementation.
-/
inductive Denotes (values : Name .index → UInt64) : String → Option UInt64 → Prop where
  /-- A `ULL` literal denotes its value. -/
  | literal (value : UInt64) : Denotes values s!"{value.toNat}ULL" (some value)
  /-- A canonical index name denotes its value under `values`. -/
  | var (name : Name .index) : Denotes values name.render (some (values name))
  /-- `(x + y)` denotes the wrapping sum, undefined when either operand is. -/
  | add {x y : String} {a b : Option UInt64}
      (hx : Denotes values x a) (hy : Denotes values y b) :
      Denotes values s!"({x} + {y})" (a.bind fun a => b.map (a + ·))
  /-- `(x - y)` denotes the wrapping difference, undefined when either operand is. -/
  | sub {x y : String} {a b : Option UInt64}
      (hx : Denotes values x a) (hy : Denotes values y b) :
      Denotes values s!"({x} - {y})" (a.bind fun a => b.map (a - ·))
  /-- `(x * y)` denotes the wrapping product, undefined when either operand is. -/
  | mul {x y : String} {a b : Option UInt64}
      (hx : Denotes values x a) (hy : Denotes values y b) :
      Denotes values s!"({x} * {y})" (a.bind fun a => b.map (a * ·))
  /-- `(x / y)` denotes the quotient, undefined when an operand is or the divisor is zero. -/
  | div {x y : String} {a b : Option UInt64}
      (hx : Denotes values x a) (hy : Denotes values y b) :
      Denotes values s!"({x} / {y})"
        (a.bind fun a => b.bind fun b => if b == 0 then none else some (a / b))
  /-- `(x % y)` denotes the remainder, undefined when an operand is or the divisor is zero. -/
  | mod {x y : String} {a b : Option UInt64}
      (hx : Denotes values x a) (hy : Denotes values y b) :
      Denotes values s!"({x} % {y})"
        (a.bind fun a => b.bind fun b => if b == 0 then none else some (a % b))
  /-- `(test == 0ULL ? yes : no)` denotes the selected arm, undefined when the test is. -/
  | ifZero {test yes no : String} {t a b : Option UInt64}
      (ht : Denotes values test t)
      (ha : Denotes values yes a) (hb : Denotes values no b) :
      Denotes values s!"({test} == 0ULL ? {yes} : {no})"
        (t.bind fun t => if t == 0 then a else b)

/-- Rendered unsigned text denotes the typed expression's result, including `none` for a raw
division by zero and the lazy zero guards. -/
theorem denotes_render (format : Format)
    (values : {t : Ty} → Name t → t.Value format.Value)
    (expression : Unsigned (Atom format.Value Name .index)) {text : String}
    (h : expression.render
      (Atom.render (.native format (fun x => (Literal.ofValue format x).bits))) = Except.ok text) :
    Denotes (fun name => values name) text
      (expression.eval (fun value => value.eval values)) := by
  induction expression generalizing text with
  | literal value =>
      change Except.ok s!"{value.toNat}ULL" = Except.ok text at h
      cases h
      exact Denotes.literal value
  | var value =>
      change Atom.render (.native format (fun x => (Literal.ofValue format x).bits)) value =
        .ok text at h
      cases value with
      | index value =>
          change Except.ok s!"{value.toNat}ULL" = Except.ok text at h
          cases h
          exact Denotes.literal value
      | var name =>
          change Except.ok name.render = Except.ok text at h
          cases h
          exact Denotes.var name
  | binary op x y ihx ihy =>
      cases hx : x.render
          (Atom.render (.native format (fun x => (Literal.ofValue format x).bits))) with
      | error error =>
          simp only [Unsigned.render, hx] at h
          change Except.error error = Except.ok text at h
          contradiction
      | ok xt =>
        cases hy : y.render
            (Atom.render (.native format (fun x => (Literal.ofValue format x).bits))) with
        | error error =>
            simp only [Unsigned.render, hx, hy] at h
            change Except.error error = Except.ok text at h
            contradiction
        | ok yt =>
          have hdx := ihx hx
          have hdy := ihy hy
          simp only [Unsigned.render, hx, hy] at h
          dsimp only [bind, Functor.map, Except.instMonad, Except.bind, Except.map,
            Except.pure] at h
          injection h with htext
          subst text
          cases op
          · simpa [Unsigned.eval, IndexOp.eval, Option.map_eq_bind, Function.comp_def,
              toString, String.append_assoc] using Denotes.add hdx hdy
          · simpa [Unsigned.eval, IndexOp.eval, Option.map_eq_bind, Function.comp_def,
              toString, String.append_assoc] using Denotes.sub hdx hdy
          · simpa [Unsigned.eval, IndexOp.eval, Option.map_eq_bind, Function.comp_def,
              toString, String.append_assoc] using Denotes.mul hdx hdy
          · simpa [Unsigned.eval, IndexOp.eval, toString, String.append_assoc]
              using Denotes.div hdx hdy
          · simpa [Unsigned.eval, IndexOp.eval, toString, String.append_assoc]
              using Denotes.mod hdx hdy
  | ifZero test yes no iht ihy ihn =>
      cases ht : test.render
          (Atom.render (.native format (fun x => (Literal.ofValue format x).bits))) with
      | error error =>
          simp only [Unsigned.render, ht] at h
          change Except.error error = Except.ok text at h
          contradiction
      | ok tt =>
        cases hy : yes.render
            (Atom.render (.native format (fun x => (Literal.ofValue format x).bits))) with
        | error error =>
            simp only [Unsigned.render, ht, hy] at h
            change Except.error error = Except.ok text at h
            contradiction
        | ok yt =>
          cases hn : no.render
              (Atom.render (.native format (fun x => (Literal.ofValue format x).bits))) with
          | error error =>
              simp only [Unsigned.render, ht, hy, hn] at h
              change Except.error error = Except.ok text at h
              contradiction
          | ok nt =>
            simp only [Unsigned.render, ht, hy, hn] at h
            dsimp only [bind, Functor.map, Except.instMonad, Except.bind, Except.map,
              Except.pure] at h
            injection h with htext
            subst text
            exact Denotes.ifZero (iht ht) (ihy hy) (ihn hn)

/-- Rendering a lowered unsigned operation retains Lean's total result, including division and
remainder at zero. The raw undefined operations occur only in the unselected conditional arm. -/
theorem denotes_lower (format : Format)
    (values : {t : Ty} → Name t → t.Value format.Value) (op : IndexOp)
    (x y : Atom format.Value Name .index) {text : String}
    (h : (Unsigned.lower op x y).render
      (Atom.render (.native format (fun x => (Literal.ofValue format x).bits))) = Except.ok text) :
    Denotes (fun name => values name) text (some (op.eval (x.eval values) (y.eval values))) := by
  simpa only [Unsigned.eval_lower] using denotes_render format values (Unsigned.lower op x y) h

end Unsigned

/-- Decode the round-to-nearest intrinsic names used by the native scalar formats. -/
def Format.parseIntrinsic : Format → String → Option ScalarOp
  | .binary32, "__fadd_rn" => some .add
  | .binary32, "__fsub_rn" => some .sub
  | .binary32, "__fmul_rn" => some .mul
  | .binary32, "__fdiv_rn" => some .div
  | .binary64, "__dadd_rn" => some .add
  | .binary64, "__dsub_rn" => some .sub
  | .binary64, "__dmul_rn" => some .mul
  | .binary64, "__ddiv_rn" => some .div
  | _, _ => none

/-- Decode the round-to-nearest fused multiply-add intrinsic of each native format. -/
def Format.isFMA : Format → String → Bool
  | .binary32, "__fmaf_rn" => true
  | .binary64, "__fma_rn" => true
  | _, _ => false

end TorchLean.Kernel.CUDA

namespace TorchLean.Kernel.Compare
open TorchLean.Kernel

/-- Decode the comparison tokens `==`, `<` and `<=`. Assignments and reversed inequalities are
rejected. -/
def parse : String → Option Compare
  | "==" => some .eq
  | "<" => some .lt
  | "<=" => some .le
  | _ => none

end TorchLean.Kernel.Compare

namespace TorchLean.Kernel.CUDA
open Kernel

/-- `Format.parseIntrinsic` decodes the intrinsic name `Format.intrinsic format op` to `op`. -/
theorem Format.parseIntrinsic_intrinsic (format : Format) (op : ScalarOp) :
    parseIntrinsic format (Format.intrinsic format op) = some op := by
  cases format <;> cases op <;> rfl

/-- `Format.isFMA` decodes the intrinsic name `Format.fma format`. -/
theorem Format.isFMA_fma (format : Format) : isFMA format (Format.fma format) = true := by
  cases format <;> rfl

end TorchLean.Kernel.CUDA

namespace TorchLean.Kernel.Compare
open TorchLean.Kernel

/-- `Compare.parse` decodes the symbol `comparison op` to `op`. -/
theorem parse_render (op : Compare) : Compare.parse (Compare.render op) = some op := by
  cases op <;> rfl

end TorchLean.Kernel.Compare

namespace TorchLean.Kernel.CUDA
open Kernel

/-- Semantics of the emitted primitive-expression fragment.

Operands are decoded at their declared types, and intrinsic names and comparison symbols are
decoded independently of the emitter. `arithmetic` models the result of each scalar intrinsic,
and agreement with NVIDIA's implementation is a separate assumption. Checked loads belong to the
statement grammar, because a bare pointer expression cannot report a read error.
-/
inductive Primitive.Denotes (format : Format) (arithmetic : Arithmetic format.Value)
    (locals : Locals format.Value) :
    (t : Ty) → String → Option (Except Error (t.Value format.Value)) → Prop where
  /-- An atom denotes its value in the locals. -/
  | copy {t : Ty} {text : String} (value : Atom format.Value Name t)
      (h : Atom.parse format t text = some value) :
      Primitive.Denotes format arithmetic locals t text (some (.ok (value.eval locals.get)))
  /-- `name(x, y)` denotes the scalar intrinsic that `name` decodes to, at two scalar atoms. -/
  | binary {name xtext ytext : String} (op : ScalarOp)
      (x y : Atom format.Value Name .scalar)
      (hn : Format.parseIntrinsic format name = some op)
      (hx : Atom.parse format .scalar xtext = some x)
      (hy : Atom.parse format .scalar ytext = some y) :
      Primitive.Denotes format arithmetic locals .scalar s!"{name}({xtext}, {ytext})"
        (some (.ok (arithmetic.binary op (x.eval locals.get) (y.eval locals.get))))
  /-- `(-x)` denotes the negation of a scalar atom. -/
  | neg {text : String} (x : Atom format.Value Name .scalar)
      (hx : Atom.parse format .scalar text = some x) :
      Primitive.Denotes format arithmetic locals .scalar s!"(-{text})"
        (some (.ok (arithmetic.neg (x.eval locals.get))))
  /-- `name(x, y, z)` denotes the single-rounding fused multiply-add that `name` decodes to, at
  three scalar atoms. -/
  | fma {name xtext ytext ztext : String} (x y z : Atom format.Value Name .scalar)
      (hn : Format.isFMA format name = true)
      (hx : Atom.parse format .scalar xtext = some x)
      (hy : Atom.parse format .scalar ytext = some y)
      (hz : Atom.parse format .scalar ztext = some z) :
      Primitive.Denotes format arithmetic locals .scalar s!"{name}({xtext}, {ytext}, {ztext})"
        (some (.ok (arithmetic.fma (x.eval locals.get) (y.eval locals.get) (z.eval locals.get))))
  /-- The guarded conversion text `Format.toIndex format x` denotes the conversion of a scalar
  atom to an index. -/
  | toIndex {text : String} (x : Atom format.Value Name .scalar)
      (hx : Atom.parse format .scalar text = some x) :
      Primitive.Denotes format arithmetic locals .index (Format.toIndex format text)
        (some (.ok (arithmetic.toIndex (x.eval locals.get))))
  /-- `name(x)` denotes the conversion of an index atom to a scalar, where `name` is the format's
  conversion intrinsic `Format.ofIndex format`. -/
  | ofIndex {text : String} (x : Atom format.Value Name .index)
      (hx : Atom.parse format .index text = some x) :
      Primitive.Denotes format arithmetic locals .scalar s!"{Format.ofIndex format}({text})"
        (some (.ok (arithmetic.ofIndex (x.eval locals.get))))
  /-- Index text denotes its `Unsigned.Denotes` value, with names read from the locals. -/
  | unsigned {text : String} {result : Option UInt64}
      (h : Unsigned.Denotes (fun name => locals.get name) text result) :
      Primitive.Denotes format arithmetic locals .index text (result.map Except.ok)
  /-- `(x symbol y)` denotes the comparison that `symbol` decodes to, at two scalar atoms. -/
  | compare {symbol xtext ytext : String} (op : Compare)
      (x y : Atom format.Value Name .scalar)
      (hs : Compare.parse symbol = some op)
      (hx : Atom.parse format .scalar xtext = some x)
      (hy : Atom.parse format .scalar ytext = some y) :
      Primitive.Denotes format arithmetic locals .predicate s!"({xtext} {symbol} {ytext})"
        (some (.ok (arithmetic.compare op (x.eval locals.get) (y.eval locals.get))))
  /-- `(x symbol y)` denotes the comparison that `symbol` decodes to, at two index atoms. -/
  | indexCompare {symbol xtext ytext : String} (op : Compare)
      (x y : Atom format.Value Name .index)
      (hs : Compare.parse symbol = some op)
      (hx : Atom.parse format .index xtext = some x)
      (hy : Atom.parse format .index ytext = some y) :
      Primitive.Denotes format arithmetic locals .predicate s!"({xtext} {symbol} {ytext})"
        (some (.ok (op.isTrueForIndices (x.eval locals.get) (y.eval locals.get))))

private theorem Atom.parse_of_render (format : Format) {t : Ty}
    (value : Atom format.Value Name t) {text : String}
    (h : render (.native format (fun x => (Literal.ofValue format x).bits)) value = .ok text) :
    Atom.parse format t text = some value := by
  have hp := Atom.parse_render format value
  simpa only [h, Except.toOption, Option.bind_some] using hp

/-- Every successfully rendered primitive expression denotes its typed result in the text grammar.

The theorem keeps the supplied scalar contract and evaluation order and assumes nothing about
NVIDIA's implementation. Loads never reach it, because the expression renderer rejects them: a
load is an assignment of its own, checked or direct (`Assignment.denotes_render`).
-/
theorem Primitive.denotes_render (format : Format) (arithmetic : Arithmetic format.Value)
    (read : Reader format.Value) (locals : Locals format.Value) {t : Ty}
    (operation : Primitive format.Value Name t) {text : String}
    (h : render (.native format (fun x => (Literal.ofValue format x).bits)) operation =
      Except.ok text) :
    Primitive.Denotes format arithmetic locals t text
      (operation.eval arithmetic read locals.get) := by
  cases operation with
  | copy value =>
      exact Primitive.Denotes.copy value (Atom.parse_of_render format value h)
  | load operand index =>
      simp [render] at h
  | binary op x y =>
      cases hx : Atom.render (.native format (fun x => (Literal.ofValue format x).bits)) x with
      | error error =>
          simp only [render, hx] at h
          change Except.error error = Except.ok text at h
          contradiction
      | ok xt =>
        cases hy : Atom.render (.native format (fun x => (Literal.ofValue format x).bits)) y with
        | error error =>
            simp only [render, hx, hy] at h
            change Except.error error = Except.ok text at h
            contradiction
        | ok yt =>
          simp only [render, hx, hy] at h
          dsimp only [bind, Functor.map, Except.instMonad, Except.bind, Except.map,
            Except.pure] at h
          injection h with htext
          subst text
          exact Primitive.Denotes.binary op x y (Format.parseIntrinsic_intrinsic format op)
            (Atom.parse_of_render format x hx) (Atom.parse_of_render format y hy)
  | neg x =>
      cases hx : Atom.render (.native format (fun x => (Literal.ofValue format x).bits)) x with
      | error error =>
          simp only [render, hx] at h
          change Except.error error = Except.ok text at h
          contradiction
      | ok xt =>
          simp only [render, hx] at h
          change Except.ok s!"(-{xt})" = Except.ok text at h
          injection h with htext
          subst text
          exact Primitive.Denotes.neg x (Atom.parse_of_render format x hx)
  | fma x y z =>
      cases hx : Atom.render (.native format (fun x => (Literal.ofValue format x).bits)) x with
      | error error =>
          simp only [Primitive.render, hx] at h
          change Except.error error = Except.ok text at h
          contradiction
      | ok xt =>
        cases hy : Atom.render (.native format (fun x => (Literal.ofValue format x).bits)) y with
        | error error =>
            simp only [Primitive.render, hx, hy] at h
            change Except.error error = Except.ok text at h
            contradiction
        | ok yt =>
          cases hz : Atom.render (.native format (fun x => (Literal.ofValue format x).bits)) z with
          | error error =>
              simp only [Primitive.render, hx, hy, hz] at h
              change Except.error error = Except.ok text at h
              contradiction
          | ok zt =>
            simp only [Primitive.render, hx, hy, hz] at h
            dsimp only [bind, Functor.map, Except.instMonad, Except.bind, Except.map,
              Except.pure] at h
            injection h with htext
            subst text
            exact Primitive.Denotes.fma x y z (Format.isFMA_fma format)
              (Atom.parse_of_render format x hx) (Atom.parse_of_render format y hy)
              (Atom.parse_of_render format z hz)
  | unsigned expression =>
      exact Primitive.Denotes.unsigned (Unsigned.denotes_render format locals.get expression h)
  | toIndex x =>
      cases hx : Atom.render (.native format (fun x => (Literal.ofValue format x).bits)) x with
      | error error =>
          simp only [render, hx] at h
          change Except.error error = Except.ok text at h
          contradiction
      | ok xt =>
          simp only [render, hx] at h
          change Except.ok (Format.toIndex format xt) = Except.ok text at h
          injection h with htext
          subst text
          exact Primitive.Denotes.toIndex x (Atom.parse_of_render format x hx)
  | ofIndex x =>
      cases hx : Atom.render (.native format (fun x => (Literal.ofValue format x).bits)) x with
      | error error =>
          simp only [render, hx] at h
          change Except.error error = Except.ok text at h
          contradiction
      | ok xt =>
          simp only [render, hx] at h
          change Except.ok s!"{Format.ofIndex format}({xt})" = Except.ok text at h
          injection h with htext
          subst text
          exact Primitive.Denotes.ofIndex x (Atom.parse_of_render format x hx)
  | compare op x y =>
      cases hx : Atom.render (.native format (fun x => (Literal.ofValue format x).bits)) x with
      | error error =>
          simp only [render, hx] at h
          change Except.error error = Except.ok text at h
          contradiction
      | ok xt =>
        cases hy : Atom.render (.native format (fun x => (Literal.ofValue format x).bits)) y with
        | error error =>
            simp only [render, hx, hy] at h
            change Except.error error = Except.ok text at h
            contradiction
        | ok yt =>
          simp only [render, hx, hy] at h
          dsimp only [bind, Functor.map, Except.instMonad, Except.bind, Except.map,
            Except.pure] at h
          injection h with htext
          subst text
          exact Primitive.Denotes.compare op x y (Compare.parse_render op)
            (Atom.parse_of_render format x hx) (Atom.parse_of_render format y hy)
  | indexCompare op x y =>
      cases hx : Atom.render (.native format (fun x => (Literal.ofValue format x).bits)) x with
      | error error =>
          simp only [render, hx] at h
          change Except.error error = Except.ok text at h
          contradiction
      | ok xt =>
        cases hy : Atom.render (.native format (fun x => (Literal.ofValue format x).bits)) y with
        | error error =>
            simp only [render, hx, hy] at h
            change Except.error error = Except.ok text at h
            contradiction
        | ok yt =>
          simp only [render, hx, hy] at h
          dsimp only [bind, Functor.map, Except.instMonad, Except.bind, Except.map,
            Except.pure] at h
          injection h with htext
          subst text
          exact Primitive.Denotes.indexCompare op x y (Compare.parse_render op)
            (Atom.parse_of_render format x hx) (Atom.parse_of_render format y hy)

/-- The emitted expression of a lowered target primitive retains its source result under a
valuation representing the source scope. Loads are excluded by the renderer, not by an axiom. -/
theorem Primitive.denotes_lower (format : Format) (arithmetic : Arithmetic format.Value)
    (read : Reader format.Value) {Γ : List Ty} {t : Ty}
    (names : {s : Ty} → Var Γ s → Name s) (locals : Locals format.Value)
    (env : Env format.Value Γ)
    (hScope : ∀ {s : Ty} (v : Var Γ s), locals.get (names v) = env.get v)
    (operation : Target.Primitive format.Value Γ t) {text : String}
    (h : render (.native format (fun x => (Literal.ofValue format x).bits))
      (Primitive.lower names operation) = Except.ok text) :
    Primitive.Denotes format arithmetic locals t text
      (some (operation.eval arithmetic read env)) := by
  simpa only [Primitive.eval_lower arithmetic read names locals.get env hScope] using
    Primitive.denotes_render format arithmetic read locals (Primitive.lower names operation) h

/-- Decode a declaration type: the format's own scalar type, `unsigned long long` or `bool`. Other
scalar widths and signed indices are rejected. -/
def Format.parseType : Format → String → Option Ty
  | .binary32, "float" => some .scalar
  | .binary64, "double" => some .scalar
  | _, "unsigned long long" => some .index
  | _, "bool" => some .predicate
  | _, _ => none

/-- `Format.parseType` decodes the declaration type `(Dialect.native format bits).typeName t` to
`t`. -/
theorem Format.parseType_typeName {α : Type} (format : Format) (bits : α → UInt64) (t : Ty) :
    parseType format ((Dialect.native format bits).typeName t) = some t := by
  cases format <;> cases t <;> rfl

/-- Semantics of declaration and checked-load statement text for one output thread.

`size` and `load` describe the declared native buffers: their unsigned lengths and the scalar at
each in-bounds address. A failed check returns before any load or local write. The relation keeps
the error-record text but leaves the atomic operations, the choice among concurrent errors and the
physical buffers to the native runtime.
-/
inductive Assignment.Denotes (format : Format) (arithmetic : Arithmetic format.Value)
    (inputs : Nat) (size : Nat → UInt64) (load : Nat → UInt64 → format.Value)
    (locals : Locals format.Value) :
    String → Option (Except Error (Locals format.Value)) → Prop where
  /-- A declaration `type name = rhs;` sets `name` to the value of `rhs`, and passes an error or
  an undefined `rhs` through. -/
  | declaration {t : Ty} {typeText nameText rhs : String}
      {result : Option (Except Error (t.Value format.Value))} (name : Name t)
      (ht : Format.parseType format typeText = some t)
      (hn : Name.parse t nameText = some name)
      (hr : Primitive.Denotes format arithmetic locals t rhs result) :
      Assignment.Denotes format arithmetic inputs size load locals
        s!"{typeText} {nameText} = {rhs};\n"
        (result.map fun result => result.map fun value => locals.set name value)
  /-- A checked load of `input{operand}[index]` sets the scalar local to the loaded entry, and
  reports a bounds error when `index` is at least `size{operand}`. -/
  | checkedLoad {typeText nameText indexText : String} (operand : Nat)
      (name : Name .scalar) (index : Atom format.Value Name .index)
      (hOperand : operand < inputs)
      (ht : Format.parseType format typeText = some .scalar)
      (hn : Name.parse .scalar nameText = some name)
      (hi : Atom.parse format .index indexText = some index) :
      Assignment.Denotes format arithmetic inputs size load locals
        (s!"if ({indexText} >= size{operand}) \{\n" ++
          s!"if (atomicCAS(error, 0ULL, 1ULL) == 0ULL) \{ " ++
          s!"error[1] = {operand}ULL; error[2] = {indexText}; error[3] = size{operand}; }\n" ++
          "return;\n}\n" ++
          (s!"{typeText} {nameText} = " ++ s!"input{operand}[{indexText}]" ++ ";\n"))
        (some ((show Except Error format.Value from if index.eval locals.get ≥ size operand then
            .error (.bounds operand (index.eval locals.get) (size operand).toNat)
          else .ok (load operand (index.eval locals.get))).map fun value => locals.set name value))
  /-- A direct read has no check: outside its input it is undefined behavior. -/
  | directLoad {typeText nameText indexText : String} (operand : Nat)
      (name : Name .scalar) (index : Atom format.Value Name .index)
      (hOperand : operand < inputs)
      (ht : Format.parseType format typeText = some .scalar)
      (hn : Name.parse .scalar nameText = some name)
      (hi : Atom.parse format .index indexText = some index) :
      Assignment.Denotes format arithmetic inputs size load locals
        (s!"{typeText} {nameText} = " ++ s!"input{operand}[{indexText}]" ++ ";\n")
        (if index.eval locals.get ≥ size operand then none
          else some (.ok (locals.set name (load operand (index.eval locals.get)))))

/-- A primitive with an expression form is not a read, so it never fails a check and both read
modes observe its execution unchanged. -/
theorem Loads.observe_eval_of_render {α : Type} (format : Format) (bits : α → UInt64)
    (arithmetic : Arithmetic α) (read : Reader α) (loads : Loads) (locals : Locals α) {t : Ty}
    (name : Name t) (operation : Primitive α Name t) {rhs : String}
    (h : Primitive.render (.native format bits) operation = Except.ok rhs) :
    loads.observe ((Assignment.mk name operation).eval arithmetic read locals) =
      (Assignment.mk name operation).eval arithmetic read locals := by
  cases operation with
  | load operand index => simp [Primitive.render] at h
  | unsigned value =>
      simp only [Assignment.eval, Primitive.eval]
      cases value.eval (fun x => x.eval locals.get) <;> simp [Except.map]
  | _ => simp [Assignment.eval, Primitive.eval, Except.map]

private theorem denotes_declaration (format : Format) (arithmetic : Arithmetic format.Value)
    (read : Reader format.Value) (inputs : Nat) (loads : Loads) (size : Nat → UInt64)
    (load : Nat → UInt64 → format.Value) (locals : Locals format.Value) {t : Ty}
    (name : Name t) (operation : Primitive format.Value Name t) {text : String}
    (hForm : Assignment.render (.native format (fun x => (Literal.ofValue format x).bits)) inputs
        ⟨name, operation⟩ loads =
      (Primitive.render (.native format (fun x => (Literal.ofValue format x).bits)) operation).map
        (fun rhs =>
          s!"{(Dialect.native format fun x => (Literal.ofValue format x).bits).typeName t} \
            {name.render} = {rhs};\n"))
    (h : Assignment.render (.native format (fun x => (Literal.ofValue format x).bits)) inputs
        ⟨name, operation⟩ loads =
      Except.ok text) :
    Assignment.Denotes format arithmetic inputs size load locals text
      (loads.observe ((Assignment.mk name operation).eval arithmetic read locals)) := by
  rw [hForm] at h
  cases he : Primitive.render (.native format (fun x => (Literal.ofValue format x).bits))
      operation with
  | error error => simp [he, Except.map] at h
  | ok rhs =>
      simp only [he, Except.map, Except.ok.injEq] at h
      subst text
      rw [Loads.observe_eval_of_render format _ arithmetic read loads locals name operation he]
      exact Assignment.Denotes.declaration name
        (Format.parseType_typeName format (fun x => (Literal.ofValue format x).bits) t)
        (Name.parse_render name)
        (Primitive.denotes_render format arithmetic read locals operation he)

/-- Emitted assignment text agrees with the named evaluator when the reader matches the declared
buffers. The contract `hRead` fixes both the successful reads and the exact bounds errors. Source
generation rejects an undeclared operand before any native pointer is used. With direct reads
(`Loads.direct`), a read outside its input is undefined behavior instead of an error. -/
theorem Assignment.denotes_render (format : Format) (arithmetic : Arithmetic format.Value)
    (read : Reader format.Value) (inputs : Nat) (loads : Loads) (size : Nat → UInt64)
    (load : Nat → UInt64 → format.Value)
    (hRead : ∀ operand, operand < inputs → ∀ index,
      read operand index = if index ≥ size operand then
        .error (.bounds operand index (size operand).toNat) else .ok (load operand index))
    (locals : Locals format.Value) {t : Ty} (statement : Assignment format.Value t)
    {text : String}
    (h : render (.native format (fun x => (Literal.ofValue format x).bits)) inputs statement loads =
      Except.ok text) :
    Assignment.Denotes format arithmetic inputs size load locals text
      (loads.observe (statement.eval arithmetic read locals)) := by
  rcases statement with ⟨name, operation⟩
  cases operation with
  | load operand index =>
      by_cases hOperand : operand ≥ inputs
      · simp only [render, hOperand, ↓reduceIte] at h
        change Except.error s!"kernel: input {operand} is not declared" = Except.ok text at h
        contradiction
      · have hDeclared : operand < inputs := Nat.lt_of_not_ge hOperand
        cases hi : Atom.render (.native format (fun x => (Literal.ofValue format x).bits))
            index with
        | error error =>
            simp only [render, hOperand, ↓reduceIte, hi] at h
            change Except.error error = Except.ok text at h
            contradiction
        | ok it =>
            cases loads with
            | checked =>
                simp only [Assignment.render, hOperand, ↓reduceIte,
                  hi] at h
                dsimp only [bind, Functor.map, Except.instMonad, Except.bind, Except.map,
                  Except.pure] at h
                injection h with htext
                subst text
                simpa [Assignment.eval, Primitive.eval, hRead operand hDeclared,
                  toString, String.append_assoc, Dialect.typeName, Dialect.native] using
                  Assignment.Denotes.checkedLoad (format := format) (arithmetic := arithmetic)
                    (size := size) (load := load) (locals := locals) operand name index hDeclared
                    (Format.parseType_typeName format
                        (fun x => (Literal.ofValue format x).bits) .scalar)
                    (Name.parse_render name) (Atom.parse_of_render format index hi)
            | direct =>
                simp only [Assignment.render, hOperand, ↓reduceIte,
                  hi] at h
                dsimp only [bind, Functor.map, Except.instMonad, Except.bind, Except.map,
                  Except.pure] at h
                injection h with htext
                subst text
                have hD := Assignment.Denotes.directLoad (format := format)
                  (arithmetic := arithmetic) (size := size) (load := load) (locals := locals)
                  operand name index hDeclared
                  (Format.parseType_typeName format
                      (fun x => (Literal.ofValue format x).bits) .scalar)
                  (Name.parse_render name) (Atom.parse_of_render format index hi)
                have hObserve : Loads.direct.observe
                    ((Assignment.mk name (Primitive.load operand index)).eval arithmetic read
                      locals) =
                    if index.eval locals.get ≥ size operand then none
                    else some (.ok (locals.set name (load operand (index.eval locals.get)))) := by
                  simp only [Assignment.eval, Primitive.eval, hRead operand hDeclared]
                  split <;> rfl
                rw [hObserve]
                simpa [toString, String.append_assoc, Dialect.typeName, Dialect.native] using hD
  | copy value =>
      apply denotes_declaration format arithmetic read inputs loads size load locals
        name (.copy value) _ h
      cases t <;> rfl
  | binary op x y =>
      exact denotes_declaration format arithmetic read inputs loads size load locals
        name (.binary op x y) rfl h
  | neg x =>
      exact denotes_declaration format arithmetic read inputs loads size load locals
        name (.neg x) rfl h
  | fma x y z =>
      exact denotes_declaration format arithmetic read inputs loads size load locals
        name (.fma x y z) rfl h
  | unsigned value =>
      exact denotes_declaration format arithmetic read inputs loads size load locals
        name (.unsigned value) rfl h
  | toIndex x =>
      exact denotes_declaration format arithmetic read inputs loads size load locals
        name (.toIndex x) rfl h
  | ofIndex x =>
      exact denotes_declaration format arithmetic read inputs loads size load locals
        name (.ofIndex x) rfl h
  | compare op x y =>
      exact denotes_declaration format arithmetic read inputs loads size load locals
        name (.compare op x y) rfl h
  | indexCompare op x y =>
      exact denotes_declaration format arithmetic read inputs loads size load locals
        name (.indexCompare op x y) rfl h

end TorchLean.Kernel.CUDA
