/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Floats.IEEE754
public import FloatLib.Numerics.Reduction.Error
import FloatLib.Floats.Formats.BinaryInterchange.Configured.Reduction.Tree

/-!
# Reductions

Deployment-aware reduction semantics for configured IEEE formats such as `ExecFloat.Binary 8 23`.

A deployed reduction (a sum, a dot product or a matmul accumulation) may use any valid
parenthesization and, depending on the implementation, any leaf order. Floating-point addition is
not associative, so different reduction schedules can produce different results.

We model a reduction as any result of a valid FloatLib `ReductionTree` schedule over the same
leaves. A standard forward-error enclosure holds uniformly over all such trees. A leaf map
computes the value of each leaf: the identity for a sum of values and `mulLeaf`, the executable
product of an operand pair, for a dot product. The permutation witness is on the original leaves,
and the dot product enclosure is relative to the exact sum of the rounded products;
`SumResult.enclosure_of_leaf` adds the errors of the leaf values, given as hypotheses, to reach
another reference such as the real dot product.

We stated these by hand over FloatLib's trees, which in any leaf order are the general class (3.1)
of Higham (1993): `n - 1` additions $T_k = T_{k_1} + T_{k_2}$ of two earlier terms, inputs or
partial sums. That class holds recursive summation in every order, pairwise summation, the
insertion method and the method that sums the positive and the negative terms apart. Kahan's
compensated summation, the last method the paper examines, falls outside it and outside our trees.

### What this file proves

For a schedule that stays finite, we bound the distance to the exact real sum by an enclosure
whose parameters depend only on:

- the depth `d` of the tree, at most `n - 1` for `n` leaves, and
- $A=\sum_i|\mathtt{leaf}_i|$ (a scale factor).

`evalSum_enclosure_depth` bounds it by the geometric factor $(1+u)^d-1$, not the rational
$\gamma_k$ bound, with the format's unit roundoff `u = Model.unitRoundoffAt format` (`2⁻²⁴` for
binary32). A tree with $n$ leaves performs `t.nodeCount = n - 1` additions, so `evalSum_enclosure`
and `SumResult.enclosure`, which hold for every tree of the leaves, write the factor as
`(1 + u) ^ t.nodeCount - 1`. The bound comes from FloatLib's
`Model.ReductionTree.abs_toReal_eval_sub_sum_le_depth`, which bounds each addition on the
tree's own representable operands. The enclosure therefore covers subnormal sums under the
finite-execution hypothesis alone. These are mathematical enclosures, not native-kernel checks.

Higham (1993) proves his (2.6), $|\hat S_n - S_n| \le \gamma_{n-1}\sum_i|x_i|$ with
$\gamma_k = ku/(1-ku)$, for recursive summation in any order, from the standard model (1.2) with
no underflow, and the paper says every method it examines meets it. We chose the geometric factor
because it's never above $\gamma_{n-1}$ and needs no $(n-1)u < 1$.

The bridge lemma relates the executable `add` to the real model `Model.roundAt format (a + b)` only
on the *finite* branch. Where `Inf`, `NaN` or overflow can occur, the right semantics is FloatLib's
special-value semantics, and the `FiniteEval*` hypotheses keep those cases out of scope. In an IEEE
format a finite result already evaluates on the finite branch (`finiteSum_of_isFinite_evalSum`).

### Inspiration and related work

The enclosures formalize standard numerical-analysis results for parallel sums:

- David Goldberg, “What Every Computer Scientist Should Know About Floating-Point Arithmetic”
  (1991). DOI: 10.1145/103162.103163
- Nicholas J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM (2002),
  especially Chapter 4 (Summation) and the $\gamma_k$-style bounds. DOI: 10.1137/1.9780898718027
- Nicholas J. Higham, “The Accuracy of Floating Point Summation”, SIAM J. Sci. Comput. 14(4),
  783-799 (1993). DOI: 10.1137/0914050
- Sylvie Boldo and Guillaume Melquiond, “Flocq: A Unified Library for Proving Floating-Point
  Algorithms in Coq” (ARITH 2011). DOI: 10.1109/ARITH.2011.40

A different design removes the nondeterminism with reproducible accumulators or binned sums. That
literature complements this file:

- James Demmel and Hong Diep Nguyen, “Fast Reproducible Floating-Point Summation” (ARITH 2013).
  DOI: 10.1109/ARITH.2013.9
- Willow Ahrens, James Demmel, and Hong Diep Nguyen, “Algorithms for Efficient Reproducible Floating
  Point Summation” (ACM TOMS 2020). DOI: 10.1145/3389360
- ReproBLAS (binned reproducible BLAS): https://bebop.cs.berkeley.edu/reproblas/
- ExBLAS (reproducible BLAS kernels): https://github.com/riakymch/exblas
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat.Binary (isFinite toModel)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

namespace TorchLean.IEEE754

open FloatLib.Numerics FloatLib.Floats.Formats.Flocq
open FloatLib.Floats.Formats.BinaryInterchange

/-! ## Configured formats: evaluation + nondeterminism (expression tree + permutation) -/

noncomputable section

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code] {α : Type*}

local notation "Value" => ExecFloat (Configured.Family format code plan)

/--
Evaluate a reduction schedule: `leaf` computes the value of each leaf and the executable
`ExecFloat.add` combines them. A sum of values has `leaf = id`, and a dot product has the
executable product of each operand pair, `mulLeaf`.

This is the “concrete” semantics: it includes IEEE special values, finite rounding, etc.
On a finite execution, `toReal_evalSum` identifies its
decoded value with the real-valued model that computes `Model.roundAt format (a + b)` at each node.
-/
def evalSum [ExecFloat.Add (Configured.Family format code plan)] (leaf : α → Value)
    (t : ReductionTree α) : Value :=
  t.eval ExecFloat.add leaf

omit [ExecFloat.ModelCodec plan (Model format) code] in
/-- Mapping the leaves of a schedule composes the map into the leaf map. -/
theorem evalSum_map [ExecFloat.Add (Configured.Family format code plan)] {β : Type*}
    (leaf : α → Value) (f : β → α) (t : ReductionTree β) :
    evalSum leaf (t.map f) = evalSum (leaf ∘ f) t :=
  ReductionTree.eval_map t f ExecFloat.add leaf

/-- The leaf map of a dot product: the executable product of an operand pair. -/
def mulLeaf [ExecFloat.Mul (Configured.Family format code plan)] (p : Value × Value) : Value :=
  ExecFloat.mul p.1 p.2

/--
`FiniteSum leaf t` means:

- every leaf value is finite (for `mulLeaf`, every computed product), and
- every internal `add` evaluates on the finite branch (no `Inf`/`NaN` result).

Relating the executable semantics to the real model `Model.roundAt format (toReal a + toReal b)`
needs this hypothesis, because an `add` that overflows to `Inf` or produces a NaN falls under
FloatLib's special-value semantics, where no small-error enclosure holds. The predicate puts no
condition on the leaves themselves, only on their values: the operands of a finite product may be
anything.
-/
def FiniteSum [ExecFloat.Add (Configured.Family format code plan)] (leaf : α → Value) :
    ReductionTree α → Prop
  | .leaf x => isFinite (leaf x) = true
  | .node a b =>
      FiniteSum leaf a ∧ FiniteSum leaf b ∧
        isFinite (ExecFloat.add (evalSum leaf a) (evalSum leaf b)) = true

variable {leaf : α → ExecFloat (Configured.Family format code plan)}

/--
If the whole reduction evaluates on the finite branch, then the final result is finite.
-/
theorem isFinite_evalSum
    [ExecFloat.Add (Configured.Family format code plan)] :
    ∀ t : ReductionTree α, FiniteSum leaf t → isFinite (evalSum leaf t) = true
  | .leaf _, hx => hx
  | .node _ _, hx => hx.2.2

/-- A finite schedule has a finite value at each of its leaves. -/
theorem FiniteSum.isFinite_leaf [ExecFloat.Add (Configured.Family format code plan)]
    {t : ReductionTree α} (finite : FiniteSum leaf t) {x : α} (hx : x ∈ t.leaves) :
    isFinite (leaf x) = true := by
  induction t with
  | leaf y =>
    simp only [ReductionTree.leaves, List.mem_singleton] at hx
    subst hx
    exact finite
  | node a b ha hb =>
    simp only [ReductionTree.leaves, List.mem_append] at hx
    rcases hx with hx | hx
    exacts [ha finite.1 hx, hb finite.2.1 hx]

/-- In an IEEE format a sum schedule with a finite result evaluates on the finite branch: an
addition with a NaN or an infinite operand has no finite result. -/
theorem finiteSum_of_isFinite_evalSum [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add] (t : ReductionTree α)
    (hresult : isFinite (evalSum leaf t) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    FiniteSum leaf t := by
  induction t with
  | leaf x => exact hresult
  | node a b ha hb =>
    have hmodel : Model.isFinite
        (Model.add (toModel (evalSum leaf a)) (toModel (evalSum leaf b))) = true := by
      rw [← ExecFloat.Binary.toModel_add (evalSum leaf a) (evalSum leaf b) .nearest]
      exact hresult
    obtain ⟨hfa, hfb⟩ := Model.isFinite_of_isFinite_add hformat hmodel
    exact ⟨ha hfa, hb hfb, hresult⟩

/--
Nondeterministic reduction result relation.

`SumResult leaf xs r` means: there exists a reduction tree `t` whose leaves are a permutation of
`xs` and such that evaluating `t` with `leaf` at the leaves and executable `add` at the nodes
produces `r` *and* stays finite throughout. `SumResult id xs r` is a sum of the values `xs`, and
`SumResult mulLeaf xs r` a dot product of the operand pairs `xs`.
-/
def SumResult [ExecFloat.Add (Configured.Family format code plan)] (leaf : α → Value)
    (xs : Array α) (r : Value) : Prop :=
  ∃ t : ReductionTree α, t.leaves.Perm xs.toList ∧ evalSum leaf t = r ∧ FiniteSum leaf t

/-- Exact real sum of the decoded leaf values. For `mulLeaf` it is the exact sum of the
already-rounded products, which differs from the exact dot product of the operands by the
multiplication errors. -/
def exactSum (leaf : α → Value) (t : ReductionTree α) : ℝ :=
  t.eval (· + ·) (Model.toReal ∘ toModel ∘ leaf)

/-- Leaf scale: `Σ |toReal (leaf x)|`, the “A” term of the forward-error bound for reductions. -/
def sumAbs (leaf : α → Value) (t : ReductionTree α) : ℝ :=
  t.sumAbs (Model.toReal ∘ toModel ∘ leaf)

/-- Decoding commutes with executable evaluation. -/
private theorem toModel_evalSum [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add] (t : ReductionTree α) :
    toModel (evalSum leaf t) = (t.map (toModel ∘ leaf)).eval Model.add id := by
  induction t with
  | leaf x => rfl
  | node a b ha hb =>
    change toModel (ExecFloat.add (evalSum leaf a) (evalSum leaf b)) =
      Model.add ((a.map (toModel ∘ leaf)).eval Model.add id)
        ((b.map (toModel ∘ leaf)).eval Model.add id)
    rw [← ha, ← hb]
    exact ExecFloat.Binary.toModel_add (evalSum leaf a) (evalSum leaf b) .nearest

/-- A finite executable schedule is a finite execution of the decoded model tree of its leaf
values. -/
private theorem finiteEval_map_toModel [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add] (t : ReductionTree α)
    (finite : FiniteSum leaf t) : Model.ReductionTree.FiniteEval (t.map (toModel ∘ leaf)) := by
  induction t with
  | leaf x => exact finite
  | node a b ha hb =>
    refine ⟨ha finite.1, hb finite.2.1, ?_⟩
    change Model.isFinite
      (((ReductionTree.node a b).map (toModel ∘ leaf)).eval Model.add id) = true
    rw [← toModel_evalSum (leaf := leaf) (.node a b)]
    exact finite.2.2

/-- Under `FiniteSum`, the decoded executable schedule equals the real-valued rounding model of
its decoded leaf values, which computes `Model.roundAt format (a + b)` at each node. -/
theorem toReal_evalSum
    [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add]
    (t : ReductionTree α) (finite : FiniteSum leaf t)
    (hformat : format.isIEEE = true := by ieee_format) :
    (toModel (evalSum leaf t)).toReal =
      t.eval (fun a b => Model.roundAt format (a + b)) (Model.toReal ∘ toModel ∘ leaf) := by
  rw [toModel_evalSum, Model.ReductionTree.toReal_eval _ hformat (finiteEval_map_toModel t finite),
    ReductionTree.eval_map]

/-- A finite schedule has the unit-roundoff enclosure of its format in the depth of its tree,
including subnormal sums.

FloatLib bounds addition on this tree's own representable operands, so the result needs no
rounding assumption beyond finiteness.
-/
theorem evalSum_enclosure_depth
    [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add] (t : ReductionTree α)
    (finite : FiniteSum leaf t) (hformat : format.isIEEE = true := by ieee_format) :
    |(toModel (evalSum leaf t)).toReal - exactSum leaf t| ≤
      ((1 + Model.unitRoundoffAt format) ^ t.depth - 1) * sumAbs leaf t := by
  have bound := Model.ReductionTree.abs_toReal_eval_sub_sum_le_depth
    (t.map (toModel ∘ leaf)) hformat (finiteEval_map_toModel t finite)
  rw [← toModel_evalSum t, ReductionTree.leaves_map, List.map_map,
    ← ReductionTree.eval_add_eq_sum, ReductionTree.depth_map, ReductionTree.sumAbs,
    ReductionTree.eval_map] at bound
  exact bound

/-- A finite schedule has the unit-roundoff enclosure of its format in its number of additions. -/
theorem evalSum_enclosure
    [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add] (t : ReductionTree α)
    (finite : FiniteSum leaf t) (hformat : format.isIEEE = true := by ieee_format) :
    |(toModel (evalSum leaf t)).toReal - exactSum leaf t| ≤
      ((1 + Model.unitRoundoffAt format) ^ t.nodeCount - 1) * sumAbs leaf t :=
  (evalSum_enclosure_depth t finite hformat).trans
    (t.depth_factor_le _ _ (Model.unitRoundoffAt_pos format).le)

/-- Every finite schedule has the tree-local unit-roundoff enclosure of its format. For `mulLeaf`
the reference value `exactSum mulLeaf t` is the exact sum of the already-rounded products, and the
bound needs only finite products and finite intermediate sums. The model has no fused multiply-add
and says nothing about which schedule a native matmul, convolution or attention kernel uses. -/
theorem SumResult.enclosure
    [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add]
    (xs : Array α) (r : Value) (result : SumResult leaf xs r)
    (hformat : format.isIEEE = true := by ieee_format) :
    ∃ t : ReductionTree α,
      t.leaves.Perm xs.toList ∧ evalSum leaf t = r ∧
      |(toModel r).toReal - exactSum leaf t| ≤
        ((1 + Model.unitRoundoffAt format) ^ t.nodeCount - 1) * sumAbs leaf t := by
  obtain ⟨t, permutation, rfl, finite⟩ := result
  exact ⟨t, permutation, rfl, evalSum_enclosure t finite hformat⟩

/-- Two exact sums over one tree differ by at most the sum of their leafwise distances. -/
private theorem abs_eval_add_sub_le (t : ReductionTree α) (f g e : α → ℝ)
    (h : ∀ x ∈ t.leaves, |f x - g x| ≤ e x) :
    |t.eval (· + ·) f - t.eval (· + ·) g| ≤ t.eval (· + ·) e := by
  induction t with
  | leaf x => exact h x (List.mem_singleton_self x)
  | node a b ha hb =>
    change |a.eval (· + ·) f + b.eval (· + ·) f - (a.eval (· + ·) g + b.eval (· + ·) g)| ≤
      a.eval (· + ·) e + b.eval (· + ·) e
    rw [add_sub_add_comm]
    exact (abs_add_le _ _).trans (add_le_add
      (ha fun x hx => h x (List.mem_append_left _ hx))
      (hb fun x hx => h x (List.mem_append_right _ hx)))

/-- A finite schedule whose finite leaf values are each within `leafError x` of a real `exact x` is
within its accumulation enclosure plus the sum of those leaf errors of the exact sum of `exact`.

The leaf bounds are hypotheses. For `mulLeaf`, `exact (x, y)` can be the real product of the
operands and `leafError` a bound on the rounding error of the executed product, which turns the
enclosure of `SumResult.enclosure` into one against the real dot product of the operands.
-/
theorem SumResult.enclosure_of_leaf
    [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add]
    {xs : Array α} {r : Value} (result : SumResult leaf xs r) (exact leafError : α → ℝ)
    (hleaf : ∀ x ∈ xs.toList, isFinite (leaf x) = true →
      |(toModel (leaf x)).toReal - exact x| ≤ leafError x)
    (hformat : format.isIEEE = true := by ieee_format) :
    ∃ t : ReductionTree α,
      t.leaves.Perm xs.toList ∧ evalSum leaf t = r ∧
      |(toModel r).toReal - t.eval (· + ·) exact| ≤
        ((1 + Model.unitRoundoffAt format) ^ t.nodeCount - 1) * sumAbs leaf t +
          t.eval (· + ·) leafError := by
  obtain ⟨t, permutation, rfl, finite⟩ := result
  refine ⟨t, permutation, rfl, ?_⟩
  have hleaves : ∀ x ∈ t.leaves, |(Model.toReal ∘ toModel ∘ leaf) x - exact x| ≤ leafError x :=
    fun x hx => hleaf x (permutation.subset hx) (finite.isFinite_leaf hx)
  calc |(toModel (evalSum leaf t)).toReal - t.eval (· + ·) exact|
      ≤ |(toModel (evalSum leaf t)).toReal - exactSum leaf t| +
          |exactSum leaf t - t.eval (· + ·) exact| := abs_sub_le _ _ _
    _ ≤ _ := add_le_add (evalSum_enclosure t finite hformat)
          (abs_eval_add_sub_le t _ _ _ hleaves)

end

end TorchLean.IEEE754
