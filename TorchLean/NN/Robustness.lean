/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.List
public import TorchLean.Tensor.Reduce

/-!
# Robustness definitions

Scalar-polymorphic definitions of distances and basic robustness vocabulary on TorchLean's
shape-indexed tensors, and the laws of their L∞ norm `Tensor.maxAbs`.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean.Robustness

/-!
# Robustness specifications (polymorphic)

This module defines robustness properties of tensor-valued functions: distances and balls for any
tensor norm, Lipschitz, adversarial-robustness, certified-robustness and contraction predicates,
and a sensitivity ratio.

Each norm argument is a function on the one shape it measures, so a norm defined only on `[2]`
(say `|x₀| + 2 |x₁|`) can be passed, and the universal norms `Tensor.maxAbs` and `‖·‖`
specialize to the shape at hand. A classifier may return labels of any type (`Nat`, `Fin n`,
`Bool`), compared by equality.

Every definition is scalar-polymorphic in `α` via `[TorchLean.Storage α] [Context α]`, so the
same spec can be instantiated for:

- `ℝ` (paper-style theorems),
- `Float` (fast, executable consistency checks),
- executable IEEE-754 backends (bit-level runtime semantics).

The L∞ norm is the executable reduction `Tensor.maxAbs`, the largest absolute entry and zero for a
tensor without entries. Its laws hold for every linearly ordered scalar whose `==` is reflexive
(`ReflBEq`), `ℝ` among them: `Tensor.maxAbs_eq_foldl` reads it as a fold of `max` from
zero, `Tensor.maxAbs_scalar` and `Tensor.maxAbs_dim` compute it on a scalar and over the slices of
a leading dimension, and it is nonnegative, at least each slice's and each entry's absolute value,
and at most every nonnegative common bound of those (`Tensor.maxAbs_nonneg`,
`Tensor.maxAbs_unstack_le`, `Tensor.abs_apply_le_maxAbs`, `Tensor.maxAbs_le_of_abs_le`). A
binary floating-point format satisfies neither hypothesis: at `Float` the result is the first
NaN entry, as `Tensor.maxAbs` documents. Lipschitz bounds are proved in
`TorchLean.NN.Lipschitz.Network` and certified robustness procedures in `CROWN`.

## References

- Adversarial examples and threat models: Szegedy et al. (2013/2014), Goodfellow, Shlens & Szegedy
  (2015, FGSM) and Madry et al. (2017).
- Certified robustness / verification: Wong & Kolter (2018) and Cohen, Rosenfeld & Kolter (2019).
- Lipschitz-based viewpoints (one entry point): Hein & Andriushchenko (2017).
-/

universe u

variable {α : Type} [Storage α] [Context α]

/-! ## Distances and balls -/

/--
Distance induced by a tensor norm:

$$
\operatorname{dist}(t_1,t_2)=\lVert t_1-t_2\rVert.
$$
-/
def distance {s : Shape} (norm : Tensor α s → α) (t1 t2 : Tensor α s) : α :=
  norm (t1 - t2)

/--
Distance is the norm of the library difference `t1 - t2`, the form downstream robustness proofs
rewrite to.
-/
@[simp] theorem distance_eq_norm_sub {s : Shape} (norm : Tensor α s → α) (t1 t2 : Tensor α s) :
    distance (α := α) norm t1 t2 = norm (t1 - t2) := by
  rfl

/--
Closed $\varepsilon$-ball around `center` for the given norm:

$$
\{t\mid \operatorname{dist}(\mathrm{center},t)\leq\varepsilon\}.
$$
-/
def closedBall {s : Shape} (norm : Tensor α s → α) (center : Tensor α s) (ε : α) :
    Set (Tensor α s) :=
  {t | distance norm center t ≤ ε}

/-! ## Continuity / robustness specifications -/

/--
Global Lipschitz continuity under `distance`: $d_2(f(x),f(y))\leq L\,d_1(x,y)$ for all $x$
and $y$.

For real scalars and $L\geq 0$, it follows that $d_1(x_0,x)\leq\varepsilon$ implies
$d_2(f(x_0),f(x))\leq L\varepsilon$.
-/
def IsLipschitzContinuous {s₁ s₂ : Shape}
    (f : Tensor α s₁ → Tensor α s₂) (norm₁ : Tensor α s₁ → α) (norm₂ : Tensor α s₂ → α)
    (L : α) : Prop :=
  ∀ x y : Tensor α s₁,
    distance norm₂ (f x) (f y) ≤ L * distance norm₁ x y

/--
Adversarial robustness at a point $x_0$.

$f$ is $(\varepsilon,\delta)$-robust at $x_0$ if every input within distance $\varepsilon$ of
$x_0$ maps to an output within distance $\delta$ of $f(x_0)$.
-/
def IsAdversariallyRobust {s₁ s₂ : Shape}
    (f : Tensor α s₁ → Tensor α s₂) (norm₁ : Tensor α s₁ → α) (norm₂ : Tensor α s₂ → α)
    (x₀ : Tensor α s₁) (ε δ : α) : Prop :=
  ∀ x : Tensor α s₁,
    distance norm₁ x₀ x ≤ ε →
    distance norm₂ (f x₀) (f x) ≤ δ

/--
Certified robustness for a classifier at a nonnegative radius: the prediction is constant on the
$\varepsilon$-ball around $x_0$ in the input norm `norm`.

The radius $\varepsilon$ bounds the input perturbation, not the distance between logits. The labels
are of any type `β`, compared by equality. For neural networks, `classifier` is typically `argmax`
on a logits tensor.
-/
def IsCertifiedRobust {β : Sort u} {s : Shape} (classifier : Tensor α s → β)
    (norm : Tensor α s → α) (x₀ : Tensor α s) (ε : α) : Prop :=
  0 ≤ ε ∧
    ∀ x : Tensor α s,
      x ∈ closedBall norm x₀ ε →
      classifier x = classifier x₀

/--
Contraction mapping under a norm: $f$ is `IsLipschitzContinuous` with a factor $c<1$, so it
shrinks distances.

Contractions are the standard sufficient condition for convergence of iterated dynamics and for
robustness of fixed points.
-/
def IsContractive {s : Shape} (f : Tensor α s → Tensor α s) (norm : Tensor α s → α)
    (contractionFactor : α) : Prop :=
  contractionFactor < 1 ∧
  IsLipschitzContinuous f norm norm contractionFactor

/--
Sensitivity ratio for a specific additive perturbation, the local “output change divided by input
change” quantity:

$$
\frac{\lVert f(x)-f(x+\mathrm{perturbation})\rVert}
     {\lVert\mathrm{perturbation}\rVert}.
$$
-/
def sensitivity {s₁ s₂ : Shape}
    (f : Tensor α s₁ → Tensor α s₂) (norm₁ : Tensor α s₁ → α) (norm₂ : Tensor α s₂ → α)
    (x : Tensor α s₁) (perturbation : Tensor α s₁) : α :=
  let outputChange := distance norm₂ (f x) (f (x + perturbation))
  let inputChange := norm₁ perturbation
  outputChange / inputChange

end TorchLean.Robustness

namespace TorchLean.Tensor

/-! ## The L∞ norm `maxAbs` over ordered scalars -/

section MaxAbsLaws

variable {α : Type} [Storage α] [MathFunctions α] [BEq α] [ReflBEq α] [LinearOrder α] [Zero α]

/-- Where every value equals itself under `==` (no NaN), `maxAbs` is the left fold of `max` with
the absolute values from zero. -/
theorem maxAbs_eq_foldl {s : Shape} (t : Tensor α s) :
    maxAbs t = foldl (fun largest value => max largest (MathFunctions.abs value)) 0 t := by
  simp only [maxAbs, beq_self_eq_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte]

omit [BEq α] [ReflBEq α] in
/-- From a nonnegative accumulator, the fold of `max` with the absolute values is the larger of
the accumulator and the fold from zero. -/
private theorem foldl_max_abs_of_nonneg {s : Shape} (t : Tensor α s) {acc : α} (hacc : 0 ≤ acc) :
    foldl (fun largest value => max largest (MathFunctions.abs value)) acc t =
      max acc (foldl (fun largest value => max largest (MathFunctions.abs value)) 0 t) := by
  rw [Tensor.foldl_eq_toArray_foldl, Tensor.foldl_eq_toArray_foldl, ← Array.foldl_toList,
    ← Array.foldl_toList]
  generalize (Tensor.toArray t).toList = values
  induction values generalizing acc with
  | nil => exact (max_eq_left hacc).symm
  | cons value values ih =>
    simp only [List.foldl_cons]
    rw [ih (le_max_of_le_left hacc), ih (le_max_left 0 _), max_assoc, max_assoc,
      ← max_assoc acc 0, max_eq_left hacc]

/-- A scalar tensor's `maxAbs` is the larger of zero and the absolute value of its entry. -/
theorem maxAbs_scalar (t : Tensor α .scalar) : maxAbs t = max 0 (MathFunctions.abs t.item) := by
  rw [maxAbs_eq_foldl, ← Tensor.scalar_item t, foldl_scalar, Tensor.item_scalar]

/-- Where the absolute value of its entry is nonnegative, a scalar tensor's `maxAbs` is that
absolute value. -/
theorem maxAbs_scalar_of_nonneg (t : Tensor α .scalar) (h : 0 ≤ MathFunctions.abs t.item) :
    maxAbs t = MathFunctions.abs t.item := by
  rw [maxAbs_scalar, max_eq_right h]

/-- Over the slices `u`, from a nonnegative accumulator, folding each slice's entries in turn is
the fold of `max` over the slices' `maxAbs`. -/
private theorem foldl_slices_max_abs {n : Nat} {s : Shape} (u : Fin n → Tensor α s)
    (l : List (Fin n)) {acc : α} (hacc : 0 ≤ acc) :
    l.foldl (fun value component =>
        foldl (fun largest value => max largest (MathFunctions.abs value)) value (u component))
        acc =
      l.foldl (fun acc i => max acc (maxAbs (u i))) acc := by
  induction l generalizing acc with
  | nil => rfl
  | cons i l ih =>
    rw [List.foldl_cons, List.foldl_cons, foldl_max_abs_of_nonneg _ hacc, ← maxAbs_eq_foldl]
    exact ih (le_max_of_le_left hacc)

/-- `maxAbs` of a tensor with a leading dimension is the fold of `max` from zero over the
`maxAbs` of its slices, so zero for a tensor without slices. -/
theorem maxAbs_dim {n : Nat} {s : Shape} (t : Tensor α (.dim n s)) :
    maxAbs t = (List.finRange n).foldl (fun acc i => max acc (maxAbs (t.unstack i))) 0 := by
  conv_lhs => rw [← Tensor.stackLeading_unstack t]
  rw [maxAbs_eq_foldl, foldl_stackLeading, foldlSlices_zero_eq_fin_foldl,
    Fin.foldl_eq_foldl_finRange]
  exact foldl_slices_max_abs t.unstack _ le_rfl

/-- `maxAbs` is nonnegative. -/
theorem maxAbs_nonneg {s : Shape} (t : Tensor α s) : 0 ≤ maxAbs t := by
  rw [maxAbs_eq_foldl, Tensor.foldl_eq_toArray_foldl, ← Array.foldl_toList]
  exact TorchLean.List.le_foldl_max_init _ _ 0

/-- Each slice's `maxAbs` is at most the whole tensor's. -/
theorem maxAbs_unstack_le {n : Nat} {s : Shape} (t : Tensor α (.dim n s)) (i : Fin n) :
    maxAbs (t.unstack i) ≤ maxAbs t := by
  rw [maxAbs_dim t]
  exact TorchLean.List.le_foldl_max_of_mem _ (fun j => maxAbs (t.unstack j)) (List.mem_finRange i)

/-- Each entry's absolute value is at most `maxAbs`. -/
theorem abs_apply_le_maxAbs {s : Shape} (t : Tensor α s) (index : s.Coord) :
    MathFunctions.abs (t index) ≤ maxAbs t := by
  induction s with
  | scalar =>
    cases index
    rw [maxAbs_scalar]
    exact le_max_right _ _
  | dim n s ih =>
    simpa only [Tensor.unstack_apply] using
      (ih (t.unstack index.1) index.2).trans (maxAbs_unstack_le t index.1)

/-- `maxAbs` is at most every nonnegative common bound of the entries' absolute values. -/
theorem maxAbs_le_of_abs_le {c : α} (hc : 0 ≤ c) :
    ∀ {s : Shape} {t : Tensor α s}, (∀ index : s.Coord, MathFunctions.abs (t index) ≤ c) →
      maxAbs t ≤ c := by
  intro s
  induction s with
  | scalar =>
    intro t h
    rw [maxAbs_scalar]
    exact max_le hc (h PUnit.unit)
  | dim n s ih =>
    intro t h
    rw [maxAbs_dim]
    exact TorchLean.List.foldl_max_le_of_le _ _ hc fun i _ =>
      ih fun j => by simpa only [Tensor.unstack_apply] using h (i, j)

end MaxAbsLaws

end TorchLean.Tensor
