/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Algebra
public import TorchLean.NN.Sequential
public import TorchLean.NN.Layer.Activation
public import TorchLean.NN.Layer.Recurrent
public import TorchLean.NN.Sequential.Composition
public import TorchLean.Tensor.Context.Rational
public import TorchLean.Tensor.Context.Real
public import TorchLean.Tensor.Contract

/-!
# Exact monotonicity certificates

A certificate records linear and ReLU layers using exact rational parameters. Its model is an
`nn.Sequential` evaluated by `nn.Sequential.forwardState` under the pure interpreter over any
linearly ordered field with a lawful `Context`, such as the reals and the rationals. Nonnegative
weights are a sufficient but incomplete test for global componentwise monotonicity, and biases are
unrestricted.

Monotonicity relates pairs of inputs (a hyperproperty), and `check_sound` proves it for every pair
in exact arithmetic, which leaves floating-point evaluation outside its scope. The check reads only
the weights, so it enumerates no activation regions and builds no CROWN certificate.

The same layers, annotated at each layer (`Certificate.Annotated`), are the network of
`CROWNQuery` (with ReLU slopes) and the program of `Certificate.FiniteArtifact` (with graph ids and
supplied bounds).
-/

@[expose] public section

open scoped TorchLean.nn.Sequential

namespace TorchLean.Monotonicity

open Tensor
open nn
open scoped RationalAlgebraic

/-- Componentwise order preservation for a tensor map. -/
def PreservesOrder {α : Type} [Storage α] [LE α] {s t : Shape}
    (f : Tensor α s → Tensor α t) : Prop :=
  ∀ x y, Tensor.Forall₂ (· ≤ ·) x y → Tensor.Forall₂ (· ≤ ·) (f x) (f y)

/-- A composition of exact linear and ReLU layers, the layer language of the exact certificates:
monotonicity checks it, and `Certificate.FiniteArtifact` and `CROWNQuery` annotate it
(`Certificate.Annotated`) with graph ids, slopes or supplied bounds. -/
inductive Certificate : Shape → Shape → Type where
  /-- The identity, which leaves its input unchanged. -/
  | id (s : Shape) : Certificate s s
  /-- A dense layer. -/
  | linear {n m : Nat} (layer : Linear ℚ n m) : Certificate [n] [m]
  /-- A ReLU. -/
  | relu (s : Shape) : Certificate s s
  /-- One certificate after another. -/
  | comp {s t u : Shape} : Certificate s t → Certificate t u → Certificate s u

/-- The certificate's model: its linear and ReLU layers in sequence. -/
def Certificate.model {s t : Shape} : Certificate s t → nn.Sequential s t
  | .id s => .id s
  | @Certificate.linear n m _ => .fromLayer (Layer.linear n m)
  | .relu _ => .fromLayer (Layer.op .relu)
  | .comp a b => a.model >>> b.model

/-- The certificate's parameters at the scalar `α`, each rational cast to `α`. -/
def Certificate.params {α : Type} [Storage α] [RatCast α] {s t : Shape} :
    (cert : Certificate s t) → TensorPack α (nn.Sequential.stateShapes cert.model)
  | .id _ => .nil
  | .linear layer => .cons (Tensor.map (fun q : ℚ => (q : α)) layer.weight)
      (.cons (Tensor.map (fun q : ℚ => (q : α)) layer.bias) .nil)
  | .relu _ => .nil
  | .comp a b => (nn.Sequential.stateShapes_comp a.model b.model).symm ▸ a.params.append b.params

/-- A composed certificate runs its second part on the first part's output. -/
theorem Certificate.forwardState_comp {α : Type} [Storage α] [Context α]
    {s t u : Shape} (first : Certificate s t) (rest : Certificate t u) (x : Tensor α s) :
    (first.comp rest).model.forwardState (m := Id) .eval ((first.comp rest).params (α := α)) x =
      rest.model.forwardState (m := Id) .eval rest.params
        (first.model.forwardState (m := Id) .eval first.params x) :=
  nn.Sequential.forwardState_comp (m := Id) first.model rest.model .eval first.params rest.params x

/-- Data attached to each layer of a certificate: `I s` at an identity on `s`, `L n m` at a dense
layer from `n` to `m` and `R s` at a ReLU on `s`. Slopes, supplied bounds and graph ids are
annotations, and `Unit` annotates nothing. -/
inductive Certificate.Annotated (I : Shape → Type) (L : Nat → Nat → Type) (R : Shape → Type) :
    {s t : Shape} → Certificate s t → Type where
  /-- The identity's annotation. -/
  | id {s : Shape} (a : I s) : Annotated I L R (.id s)
  /-- A dense layer's annotation. -/
  | linear {n m : Nat} {layer : Linear ℚ n m} (a : L n m) : Annotated I L R (.linear layer)
  /-- A ReLU's annotation. -/
  | relu {s : Shape} (a : R s) : Annotated I L R (.relu s)
  /-- The annotations of both parts. -/
  | comp {s t u : Shape} {first : Certificate s t} {rest : Certificate t u} :
      Annotated I L R first → Annotated I L R rest → Annotated I L R (.comp first rest)

/-- Exact executable nonnegativity check for a weight matrix. -/
def checkWeights {n m : Nat} (weights : Tensor ℚ [m, n]) : Bool :=
  (List.finRange m).all fun i =>
    (List.finRange n).all fun j => decide (0 ≤ get2 weights i j)

/-- Accept only certificates whose linear layers have nonnegative weights. -/
def Certificate.check {s t : Shape} : Certificate s t → Bool
  | .id _ => true
  | .linear layer => checkWeights layer.weight
  | .relu _ => true
  | .comp a b => check a && check b

private theorem vector_order_iff {α : Type} [Storage α] [LE α] {n : Nat} {x y : Tensor α [n]} :
    Tensor.Forall₂ (· ≤ ·) x y ↔ ∀ i, x.getScalar i ≤ y.getScalar i :=
  Tensor.forall₂_iff.trans ⟨fun h i => h (i, PUnit.unit), fun h ⟨i, ⟨⟩⟩ => h i⟩

/-- A successful exact weight check certifies that every rational entry is nonnegative. -/
theorem checkWeights_sound {n m : Nat} {weights : Tensor ℚ [m, n]}
    (h : checkWeights weights = true) (i : Fin m) (j : Fin n) : 0 ≤ get2 weights i j := by
  simp only [checkWeights, List.all_eq_true] at h
  exact of_decide_eq_true (h i (List.mem_finRange i) j (List.mem_finRange j))

/-- A linear layer with nonnegative weights preserves componentwise order. -/
theorem preservesOrder_linear {α : Type} [Storage α] [CommRing α] [LinearOrder α]
    [IsStrictOrderedRing α] {n m : Nat} (layer : Linear α n m)
    (hw : ∀ i j, 0 ≤ get2 layer.weight i j) :
    PreservesOrder (Linear.forward layer) := by
  intro x y hxy
  apply vector_order_iff.mpr
  intro i
  simp only [Linear.forward, Tensor.add_def, Tensor.getScalar_zipWith,
    Tensor.getScalar_contract_matvec_eq_sum]
  refine add_le_add ?_ le_rfl
  exact Finset.sum_le_sum fun j _ =>
    mul_le_mul_of_nonneg_left (vector_order_iff.mp hxy j) (hw i j)

/-- ReLU preserves componentwise order at every tensor rank. -/
theorem preservesOrder_relu {α : Type} [Storage α] [LinearOrder α] [Zero α] (s : Shape) :
    PreservesOrder (Tensor.relu (α := α) (s := s)) := by
  intro x y hxy
  induction s with
  | scalar =>
      simpa [Tensor.Forall₂, Tensor.relu,
        Activation.relu_eq_max] using max_le_max hxy (le_refl (0 : α))
  | dim n s ih =>
      intro i
      simpa [Tensor.relu] using
        ih (x.unstack i) (y.unstack i) (hxy i)

/-
The pure interpreter computes with the `Context` operations. In a lawful context these are the
ordered field operations, so `check_sound` rewrites the instances with `LawfulContext.toLE_eq` and
its companions (`TorchLean/Tensor/Context.lean`) before applying the two lemmas above.
-/

/-- Acceptance proves global monotonicity of the recorded TorchLean model over any linearly
ordered field with a lawful `Context`, such as `ℝ`, or `ℚ` with `RationalAlgebraic` open. -/
theorem Certificate.check_sound {α : Type} [Storage α] [Field α] [LinearOrder α]
    [IsStrictOrderedRing α]
    {context : Context α} [@LawfulContext α context.toAlgebraic _ _ _] {s t : Shape}
    (cert : Certificate s t) (h : check cert = true) :
    PreservesOrder (fun x => cert.model.forwardState (m := Id) .eval (cert.params (α := α)) x) := by
  induction cert with
  | id s => exact fun _ _ h => h
  | @linear n m layer =>
      change @PreservesOrder α _ context.toLE [n] [m]
        (@Linear.forward α _ context.toAdd context.toMul context.toZero n m
          ⟨Tensor.map (fun q : ℚ => @Rat.cast α context.toRatCast q) layer.weight,
            Tensor.map (fun q : ℚ => @Rat.cast α context.toRatCast q) layer.bias⟩)
      rw [LawfulContext.toLE_eq (context := context), LawfulContext.toAdd_eq (context := context),
        LawfulContext.toMul_eq (context := context), LawfulContext.toZero_eq (context := context),
        LawfulContext.toRatCast_eq (context := context)]
      refine preservesOrder_linear _ fun i j => ?_
      simpa [get2_eq_getScalar_unstack, Tensor.unstack_map] using
        (Rat.cast_nonneg (K := α)).mpr (checkWeights_sound h i j)
  | relu s =>
      change @PreservesOrder α _ context.toLE s s
        (@Tensor.relu α _ context.toZero context.toMax context.toBEq s)
      rw [LawfulContext.toLE_eq (context := context), LawfulContext.toMax_eq (context := context),
        LawfulContext.toBEq_eq (context := context)]
      exact preservesOrder_relu s
  | comp a b ha hb =>
      simp only [check, Bool.and_eq_true] at h
      intro x y hxy
      simp only [Certificate.model, Certificate.params, nn.Sequential.forwardState_comp (m := Id)]
      exact hb h.2 _ _ (ha h.1 x y hxy)

end TorchLean.Monotonicity
