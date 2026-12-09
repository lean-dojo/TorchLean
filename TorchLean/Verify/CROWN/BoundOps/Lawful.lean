/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Analysis.SpecialFunctions.Sigmoid
public import TorchLean.Verify.CROWN.BoundOps
public import TorchLean.Tensor.Elementwise.Real

/-!
# Real-number laws for directed endpoint arithmetic

`TorchLean.CROWN.BoundOps` says what a scalar backend computes. This module says what those
computations mean: each endpoint is read as a real number, and each directed operation is compared
with exact real arithmetic. CROWN theorems ask for that guarantee through `LawfulBoundOps`,
`LawfulNonlinearBoundOps` and the enclosure predicates `UnaryEnclosure`, `BinaryEnclosure` and
`TernaryEnclosure`. Over `ℝ` the guarantee holds trivially, since nothing rounds
(`instLawfulBoundOpsReal`).

The enclosure predicates and `NonlinearBoundOps.Encloses` take the containment relation of an
interval as a parameter. `LawfulBoundOps.Contains` reads both endpoints as reals, and a format read
by a partial decoder uses FloatLib's `Interval.ContainsReal decode`, under which an interval with a
NaN endpoint contains no real (`NonlinearBoundOps.rational_encloses`).

The real-analysis dependencies belong to the soundness proofs. Certificate replay, the graph checker
and the trainer run on the executable `BoundOps` interface and need no `LawfulBoundOps` instance.
-/

@[expose] public section

open FloatLib.Numerics (Interval)

namespace TorchLean.CROWN

/--
Soundness of a unary interval transfer for the containment relation `mem`.

Returning `none` is always permitted. If the transfer returns an interval, it contains the image of
every real that the input interval contains.
-/
def UnaryEnclosure {α : Type} (mem : Interval α → ℝ → Prop) (f : ℝ → ℝ)
    (transfer : Interval α → Option (Interval α)) : Prop :=
  ∀ {I J : Interval α} {x : ℝ}, transfer I = some J → mem I x → mem J (f x)

/-- Soundness of a binary interval transfer for the containment relation `mem`. -/
def BinaryEnclosure {α : Type} (mem : Interval α → ℝ → Prop) (f : ℝ → ℝ → ℝ)
    (transfer : Interval α → Interval α → Option (Interval α)) : Prop :=
  ∀ {I₁ I₂ J : Interval α} {x y : ℝ}, transfer I₁ I₂ = some J → mem I₁ x → mem I₂ y →
    mem J (f x y)

/-- Soundness of a ternary interval transfer for the containment relation `mem`. -/
def TernaryEnclosure {α : Type} (mem : Interval α → ℝ → Prop) (f : ℝ → ℝ → ℝ → ℝ)
    (transfer : Interval α → Interval α → Interval α → Option (Interval α)) : Prop :=
  ∀ {I₁ I₂ I₃ J : Interval α} {x y z : ℝ}, transfer I₁ I₂ I₃ = some J → mem I₁ x → mem I₂ y →
    mem I₃ z → mem J (f x y z)

variable {α : Type} [Storage α] [Context α]

/--
Real-number laws for `BoundOps`.

`BoundOps` is usable without this class, so a backend can serve diagnostics before its arithmetic
is connected to a proof. Sound CROWN theorems require `LawfulBoundOps` as well. `toReal` says which
real number an endpoint denotes, and the laws compare each directed operation with exact
arithmetic on those reals, which demands more than bounding the backend's ordinary rounded result.
The laws also require the context's `max` and `min`, and its IEEE `Context.maximum` and
`Context.minimum`, to be exact on the reals. Negation and absolute value may round on a backend,
so the class assumes nothing about them.

The global instances are for `ℝ` and the rounded reals `Rounded format`. There is none for Lean
`Float`, which is a trusted run-time boundary. Nor is there one for every bit pattern of
`ExecFloat.Binary 8 23`: NaNs, infinities and overflow need finite-path hypotheses, which the IEEE
semantics layer states instead of hiding them in an invalid ordered-ring instance.
-/
class LawfulBoundOps (α : Type) [Storage α] [Context α] [BoundOps α] where
  /-- Mathematical value represented by an endpoint. -/
  toReal : α → ℝ
  /-- Executable endpoint comparisons agree with the mathematical order. -/
  lt_iff (a b : α) : a < b ↔ toReal a < toReal b
  /-- The endpoint `0` means the real number `0`. -/
  toReal_zero : toReal 0 = 0
  /-- The endpoint `1` means the real number `1`. -/
  toReal_one : toReal 1 = 1
  /-- The backend maximum is the real maximum. -/
  toReal_max (a b : α) : toReal (max a b) = max (toReal a) (toReal b)
  /-- The backend minimum is the real minimum. -/
  toReal_min (a b : α) : toReal (min a b) = min (toReal a) (toReal b)
  /-- The IEEE maximum `Context.maximum` is the real maximum. -/
  toReal_maximum (a b : α) : toReal (Context.maximum a b) = max (toReal a) (toReal b)
  /-- The IEEE minimum `Context.minimum` is the real minimum. -/
  toReal_minimum (a b : α) : toReal (Context.minimum a b) = min (toReal a) (toReal b)
  /-- Endpoints that test equal denote the same real number. -/
  toReal_eq_of_beq {a b : α} : (a == b) = true → toReal a = toReal b
  /-- `addDown` is at most the real sum. -/
  addDown_le (a b : α) : toReal (BoundOps.addDown a b) ≤ toReal a + toReal b
  /-- `addUp` is at least the real sum. -/
  le_addUp (a b : α) : toReal a + toReal b ≤ toReal (BoundOps.addUp a b)
  /-- `subDown` is at most the real difference. -/
  subDown_le (a b : α) : toReal (BoundOps.subDown a b) ≤ toReal a - toReal b
  /-- `subUp` is at least the real difference. -/
  le_subUp (a b : α) : toReal a - toReal b ≤ toReal (BoundOps.subUp a b)
  /-- `mulDown` is at most the real product. -/
  mulDown_le (a b : α) : toReal (BoundOps.mulDown a b) ≤ toReal a * toReal b
  /-- `mulUp` is at least the real product. -/
  le_mulUp (a b : α) : toReal a * toReal b ≤ toReal (BoundOps.mulUp a b)

/-- The real reading of an interval: `x` lies between its endpoints read by `toReal`. -/
abbrev LawfulBoundOps.Contains [BoundOps α] [LawfulBoundOps α] (I : Interval α) (x : ℝ) : Prop :=
  LawfulBoundOps.toReal I.lo ≤ x ∧ x ≤ LawfulBoundOps.toReal I.hi

/-- The nonlinear transfers of a backend enclose their real functions for the containment relation
`mem`, each in the sense of `UnaryEnclosure` or `BinaryEnclosure`, and a returned bound
`layerNormAbsBound n = some r` gives an interval `[0, r]` containing `Real.sqrt n`. -/
structure NonlinearBoundOps.Encloses [NonlinearBoundOps α] (mem : Interval α → ℝ → Prop) :
    Prop where
  /-- `divBounds` encloses real division. -/
  div : BinaryEnclosure mem (· / ·) (NonlinearBoundOps.divBounds (α := α))
  /-- `expBounds` encloses `Real.exp`. -/
  exp : UnaryEnclosure mem Real.exp (NonlinearBoundOps.expBounds (α := α))
  /-- `logBounds` encloses `Real.log`. -/
  log : UnaryEnclosure mem Real.log (NonlinearBoundOps.logBounds (α := α))
  /-- `sqrtBounds` encloses `Real.sqrt`. -/
  sqrt : UnaryEnclosure mem Real.sqrt (NonlinearBoundOps.sqrtBounds (α := α))
  /-- `sigmoidBounds` encloses `Real.sigmoid`. -/
  sigmoid : UnaryEnclosure mem Real.sigmoid (NonlinearBoundOps.sigmoidBounds (α := α))
  /-- `tanhBounds` encloses `Real.tanh`. -/
  tanh : UnaryEnclosure mem Real.tanh (NonlinearBoundOps.tanhBounds (α := α))
  /-- `sinBounds` encloses `Real.sin`. -/
  sin : UnaryEnclosure mem Real.sin (NonlinearBoundOps.sinBounds (α := α))
  /-- `cosBounds` encloses `Real.cos`. -/
  cos : UnaryEnclosure mem Real.cos (NonlinearBoundOps.cosBounds (α := α))
  /-- A returned bound `layerNormAbsBound n = some r` gives `[0, r]` containing `Real.sqrt n`. -/
  layerNormAbsBound {n : Nat} {r : α} :
    NonlinearBoundOps.layerNormAbsBound (α := α) n = some r → mem ⟨0, r⟩ (Real.sqrt n)

/--
Real-number laws for `NonlinearBoundOps`: the transfers enclose their real functions at the real
reading `LawfulBoundOps.Contains` (`NonlinearBoundOps.Encloses`).

The class is kept apart from the executable transfer table, so a backend can implement a transfer
for testing before proving it. Sound verification entry points can require this class, and then
an unchecked implementation cannot be promoted into a theorem unnoticed.
-/
class LawfulNonlinearBoundOps (α : Type) [Storage α] [Context α] [BoundOps α]
    [LawfulBoundOps α] [NonlinearBoundOps α] : Prop where
  /-- The transfers enclose their real functions at the real reading of the endpoints. -/
  encloses : NonlinearBoundOps.Encloses (α := α) LawfulBoundOps.Contains

/-- Endpoint arithmetic for `ℝ`, `BoundOps.exact`. Exact real arithmetic needs no rounding, so its
lower and upper operations coincide. -/
noncomputable instance instBoundOpsReal : BoundOps ℝ := .exact ℝ

/-- Exact real endpoint arithmetic satisfies the directed-operation enclosure laws. -/
noncomputable instance instLawfulBoundOpsReal : LawfulBoundOps ℝ where
  toReal := id
  lt_iff _ _ := Iff.rfl
  toReal_zero := rfl
  toReal_one := rfl
  toReal_max _ _ := rfl
  toReal_min _ _ := rfl
  toReal_maximum := Context.maximum_real
  toReal_minimum := Context.minimum_real
  toReal_eq_of_beq h := beq_iff_eq.mp h
  addDown_le _ _ := le_rfl
  le_addUp _ _ := le_rfl
  subDown_le _ _ := le_rfl
  le_subUp _ _ := le_rfl
  mulDown_le _ _ := le_rfl
  le_mulUp _ _ := le_rfl

/-- Nonlinear interval transfers over `ℝ`, computed without rounding. Monotone functions map the
endpoints, and sine and cosine get the range `[-1, 1]`. -/
noncomputable instance instNonlinearBoundOpsReal : NonlinearBoundOps ℝ where
  divBounds a b :=
    if b.lo > 0 || 0 > b.hi then
      let p1 := a.lo / b.lo
      let p2 := a.lo / b.hi
      let p3 := a.hi / b.lo
      let p4 := a.hi / b.hi
      some ⟨min (min p1 p2) (min p3 p4), max (max p1 p2) (max p3 p4)⟩
    else
      none
  expBounds I := some (I.map Real.exp)
  logBounds I :=
    if I.lo > 0 then some (I.map Real.log) else none
  sqrtBounds I :=
    if I.hi < 0 then none else some ⟨Real.sqrt (max I.lo 0), Real.sqrt I.hi⟩
  sigmoidBounds I := some (I.map Real.sigmoid)
  tanhBounds I := some (I.map Real.tanh)
  sinBounds := fun _ => some ⟨-1, 1⟩
  cosBounds := fun _ => some ⟨-1, 1⟩
  layerNormAbsBound n := some (Real.sqrt n)

end TorchLean.CROWN
