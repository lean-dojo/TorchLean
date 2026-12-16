/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.Backup
public import TorchLean.NN.FinsetSup
public import TorchLean.NN.RL.MDP
public import Mathlib.Analysis.Normed.Lp.lpSpace
public import Mathlib.MeasureTheory.Constructions.BorelSpace.Metrizable
public import Mathlib.MeasureTheory.Order.Lattice
public import Mathlib.Probability.Kernel.MeasurableIntegral
public import Mathlib.Topology.MetricSpace.Contracting

/-!
# Bellman Theory of Discounted MDPs

The discounted Bellman facts for `RL.MDP` at `ℝ`, proved once for every transition law. They
follow the standard argument of dynamic programming:

- if two bounded measurable value functions are uniformly close, so are their Bellman backups,
- in particular, the Bellman expectation operator for a fixed deterministic policy is Lipschitz
  with constant `γ` in the sup metric on bounded measurable value functions, a contraction when
  `γ < 1`,
- for finite action spaces, so is Bellman optimality, and both operators are monotone,
- with bounded rewards, both operators have exactly one bounded measurable fixed point (policy
  evaluation also needs a measurable policy), and value iteration for Bellman optimality
  converges to it,
- over a finite action space the greedy policy's backup is Bellman optimality, a policy's value
  lies below the optimal value, the greedy policy of a policy's value improves on it, and a
  policy greedy for its own value is optimal.

The one-step bounds take `MDP.LawfulTransition`, Blackwell's conditions on bounded measurable
value functions: the expected next value is monotone, zero at zero and shifted by a constant
shift. Monotonicity and the shift alone give the one-step bound, so no theorem looks at the law
itself, and with a nonnegative discount the bounds hold at every discount, `1` included. The
fixed-point and convergence theorems take `MDP.Valid`, which adds a discount below `1` and
measurability. `lawfulTransition_of_deterministic`, `lawfulTransition_of_rows` and
`lawfulTransition_of_measure` prove `LawfulTransition`, and `valid_of_deterministic`,
`valid_of_rows` and `valid_of_measure` prove `Valid`, for the three laws of `TorchLean.NN.RL.MDP`.
`toMeasures` reads the rows of an MDP on `Fin n` as their weighted Dirac measures
(`rowMeasure`), with the same expected next values, Bellman operators and validity.

The fixed-point theory is proved once, by Banach's fixed-point theorem, for any operator that
keeps bounded measurable value functions bounded and measurable and contracts their sup distance
by a factor in `[0, 1)` (`BoundedContraction`). On a finite state space every value function is
bounded and measurable, and the value tables of `valueIteration` and `policyEvaluation` hold the
iterates of the operators (`getScalar_valueIteration`, `getScalar_policyEvaluation`), so the
convergence theorems apply to the executable algorithms.

We proved all of it by hand. Banach's theorem is mathlib's `ContractingWith.fixedPoint`, and
`apriori_error` reads back `ContractingWith.apriori_dist_iterate_fixedPoint_le`. At γ = 0.9 that
bound puts a start whose first step moves it by 1 in sup distance within $10 \cdot 0.9^k$ of the
fixed point after `k` steps, under 0.01 from `k = 66` on. The contraction needs `γ < 1`: at
γ = 1 the one-state MDP with reward 1 moves every value up by 1 and has no fixed point.

References:

- Blackwell, "Discounted Dynamic Programming", *Ann. Math. Statist.* 36 (1965), for the
  monotonicity and discounting conditions: https://doi.org/10.1214/aoms/1177700285
- Puterman, *Markov Decision Processes: Discrete Stochastic Dynamic Programming* (Wiley, 1994),
  Chapter 6, "Discounted Markov Decision Problems": https://doi.org/10.1002/9780470316887
- Bertsekas, *Dynamic Programming and Optimal Control*, Vol. II (4th ed., Athena Scientific,
  2012), Chapter 1, section "The Role of Contraction Mappings":
  https://www.mit.edu/~dimitrib/dpbook.html
- Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., MIT Press, 2018),
  eqs. (3.14) and (3.19) for the Bellman equations, (4.5) for iterative policy evaluation,
  Section 4.2 for policy improvement and (4.10) for value iteration:
  http://incompleteideas.net/book/the-book-2nd.html
- mathlib: `ProbabilityTheory.Kernel` and `MeasureTheory` integration lemmas such as
  `integral_mono` and `StronglyMeasurable.integral_kernel`.
  Docs entry point:
  https://leanprover-community.github.io/mathlib4_docs/Mathlib/Probability/Kernel/Basic.html
-/

@[expose] public section

namespace TorchLean
namespace RL
namespace MDP

open MeasureTheory ProbabilityTheory
open Filter Topology

open RL (discountedBackup_abs_sub_le discountedBackup_mono eq_zero_of_le_mul)

universe u v w

section SupDist

variable {S : Type u}

/-- Sup distance on value functions, using `sSup` over pointwise absolute differences. -/
noncomputable def valueSupDist (values₁ values₂ : S → ℝ) : ℝ :=
  sSup (Set.range fun s => |values₁ s - values₂ s|)

/-- If the pointwise absolute differences are bounded above, each is at most the sup distance. -/
theorem abs_sub_le_valueSupDist
    (values₁ values₂ : S → ℝ)
    (hBdd : BddAbove (Set.range fun s => |values₁ s - values₂ s|))
    (state : S) :
    |values₁ state - values₂ state| ≤ valueSupDist values₁ values₂ :=
  le_csSup hBdd ⟨state, rfl⟩

/-- The sup distance is nonnegative. -/
theorem valueSupDist_nonneg (values₁ values₂ : S → ℝ) :
    0 ≤ valueSupDist values₁ values₂ :=
  Real.sSup_nonneg (Set.forall_mem_range.2 fun _ => abs_nonneg _)

/-- A nonnegative uniform bound on pointwise differences bounds the sup distance. -/
theorem valueSupDist_le {values₁ values₂ : S → ℝ} {bound : ℝ}
    (h : ∀ state, |values₁ state - values₂ state| ≤ bound) (hbound : 0 ≤ bound) :
    valueSupDist values₁ values₂ ≤ bound :=
  Real.sSup_le (Set.forall_mem_range.2 h) hbound

/-- On a finite state space `valueSupDist` is Mathlib's sup distance on `S → ℝ`. -/
theorem valueSupDist_eq_dist [Fintype S] (values₁ values₂ : S → ℝ) :
    valueSupDist values₁ values₂ = dist values₁ values₂ :=
  le_antisymm (valueSupDist_le (fun state => dist_le_pi_dist values₁ values₂ state) dist_nonneg)
    ((dist_pi_le_iff (valueSupDist_nonneg values₁ values₂)).2 fun state =>
      abs_sub_le_valueSupDist values₁ values₂ (Set.finite_range _).bddAbove state)

/-- If both functions are bounded in absolute value, so is their difference. -/
theorem bddAbove_abs_sub
    (values₁ values₂ : S → ℝ)
    (h₁ : BddAbove (Set.range fun s => |values₁ s|))
    (h₂ : BddAbove (Set.range fun s => |values₂ s|)) :
    BddAbove (Set.range fun s => |values₁ s - values₂ s|) := by
  rcases h₁ with ⟨B₁, hB₁⟩
  rcases h₂ with ⟨B₂, hB₂⟩
  refine ⟨B₁ + B₂, Set.forall_mem_range.2 fun s => (abs_sub _ _).trans ?_⟩
  exact add_le_add (hB₁ ⟨s, rfl⟩) (hB₂ ⟨s, rfl⟩)

/--
For bounded value functions, `valueSupDist = 0` iff they are equal.

The boundedness hypotheses matter because `valueSupDist` is an `sSup`: in Mathlib the `sSup` of a
set of reals that is not bounded above is `0`, so without them the forward direction fails.
-/
theorem valueSupDist_eq_zero_iff {values₁ values₂ : S → ℝ}
    (hBdd₁ : BddAbove (Set.range fun s => |values₁ s|))
    (hBdd₂ : BddAbove (Set.range fun s => |values₂ s|)) :
    valueSupDist values₁ values₂ = 0 ↔ values₁ = values₂ := by
  refine ⟨fun h0 => funext fun state => sub_eq_zero.mp (abs_nonpos_iff.mp ?_), fun h => ?_⟩
  · simpa [h0] using abs_sub_le_valueSupDist values₁ values₂
      (bddAbove_abs_sub values₁ values₂ hBdd₁ hBdd₂) state
  · subst h
    exact le_antisymm (Real.sSup_nonpos (Set.forall_mem_range.2 fun _ => by simp))
      (valueSupDist_nonneg _ _)

/-- Two bounded fixed points of `T` are equal when `T` shrinks their `valueSupDist` by a factor
`γ < 1`. -/
private theorem fixedPoint_unique {T : (S → ℝ) → S → ℝ} {γ : ℝ}
    (hγ : γ < 1) {v w : S → ℝ} (hv : T v = v) (hw : T w = w)
    (hBddV : BddAbove (Set.range fun s => |v s|))
    (hBddW : BddAbove (Set.range fun s => |w s|))
    (hT : valueSupDist (T v) (T w) ≤ γ * valueSupDist v w) :
    v = w := by
  rw [hv, hw] at hT
  exact (valueSupDist_eq_zero_iff hBddV hBddW).1
    (eq_zero_of_le_mul hγ (valueSupDist_nonneg v w) hT)

end SupDist

/-!
## Contractions on Bounded Measurable Value Functions

Bounded measurable value functions, with the sup distance, form a complete metric space: they are
the measurable elements of Mathlib's `lp (fun _ : S => ℝ) ∞`, and a sup-norm limit of measurable
functions is measurable. Banach's fixed-point theorem on that space gives every `BoundedContraction`
exactly one bounded measurable fixed point, which its iterates reach from every bounded measurable
start.
-/

section BoundedContraction

variable {S : Type u} [MeasurableSpace S]

/-- `v` is measurable and `|v|` is bounded above. -/
def IsBoundedMeasurable (v : S → ℝ) : Prop :=
  Measurable v ∧ BddAbove (Set.range fun s => |v s|)

/-- On a finite state space with measurable singletons, every value function is bounded and
measurable. -/
theorem isBoundedMeasurable_of_finite [Finite S] [MeasurableSingletonClass S]
    (v : S → ℝ) :
    IsBoundedMeasurable v :=
  ⟨measurable_of_finite v, (Set.finite_range _).bddAbove⟩

/-- A constant value function is bounded and measurable. -/
theorem isBoundedMeasurable_const (c : ℝ) : IsBoundedMeasurable fun _ : S => c :=
  ⟨measurable_const, ⟨|c|, Set.forall_mem_range.2 fun _ => le_rfl⟩⟩

/-- A bounded measurable value function shifted by a constant is bounded and measurable. -/
theorem IsBoundedMeasurable.add_const {v : S → ℝ} (hv : IsBoundedMeasurable v) (c : ℝ) :
    IsBoundedMeasurable fun s => v s + c := by
  obtain ⟨B, hB⟩ := hv.2
  exact ⟨hv.1.add_const c, ⟨B + |c|, Set.forall_mem_range.2 fun s =>
    (abs_add_le _ _).trans (add_le_add (hB ⟨s, rfl⟩) le_rfl)⟩⟩

/-- A finite measure integrates every bounded measurable value function. -/
theorem IsBoundedMeasurable.integrable {v : S → ℝ} (hv : IsBoundedMeasurable v) (μ : Measure S)
    [IsFiniteMeasure μ] : Integrable v μ := by
  obtain ⟨B, hB⟩ := hv.2
  exact Integrable.of_bound hv.1.aestronglyMeasurable B
    (ae_of_all _ fun s => (Real.norm_eq_abs _).trans_le (hB ⟨s, rfl⟩))

/-- Bounded measurable value functions, as a subtype of `ℓ^∞(S)`. -/
private abbrev BoundedMeasurable (S : Type u) [MeasurableSpace S] :=
  {f : lp (fun _ : S => ℝ) ⊤ // Measurable (f : S → ℝ)}

private theorem isClosed_measurable :
    IsClosed {f : lp (fun _ : S => ℝ) ⊤ | Measurable (f : S → ℝ)} :=
  IsSeqClosed.isClosed fun _ _ hu hlim =>
    measurable_of_tendsto_metrizable hu <| tendsto_pi_nhds.2 fun s =>
      ((lp.lipschitzWith_one_eval ⊤ s).continuous.tendsto _).comp hlim

private instance : CompleteSpace (BoundedMeasurable S) :=
    isClosed_measurable.isComplete.completeSpace_coe

private instance : Nonempty (BoundedMeasurable S) :=
    ⟨⟨0, by rw [FunLike.coe_zero]; exact measurable_const⟩⟩

private theorem dist_eq_valueSupDist (f g : BoundedMeasurable S) :
    dist f g = valueSupDist (f.1 : S → ℝ) g.1 := by
  simp [Subtype.dist_eq, dist_eq_norm, lp.norm_eq_ciSup, valueSupDist, iSup, Real.norm_eq_abs]

private theorem isBoundedMeasurable_val (f : BoundedMeasurable S) :
    IsBoundedMeasurable (f.1 : S → ℝ) :=
  ⟨f.2, by simpa [Real.norm_eq_abs] using memℓp_infty_iff.1 f.1.2⟩

/-- A bounded measurable function as an element of `BoundedMeasurable S`. -/
private def BoundedMeasurable.mk (v : S → ℝ) (hv : IsBoundedMeasurable v) :
    BoundedMeasurable S :=
  ⟨⟨v, memℓp_infty_iff.2 (by simpa [Real.norm_eq_abs] using hv.2)⟩, hv.1⟩

/-- `T` keeps bounded measurable value functions bounded and measurable and, on them, contracts
`valueSupDist` by the factor `γ ∈ [0, 1)`. -/
structure BoundedContraction (γ : ℝ) (T : (S → ℝ) → S → ℝ) :
    Prop where
  /-- The factor is nonnegative. -/
  nonneg : 0 ≤ γ
  /-- The factor is strictly below one. -/
  lt_one : γ < 1
  /-- `T` maps bounded measurable value functions to bounded measurable value functions. -/
  isBoundedMeasurable_apply : ∀ v, IsBoundedMeasurable v → IsBoundedMeasurable (T v)
  /-- On bounded measurable value functions, one application of `T` shrinks `valueSupDist` by
  `γ`. -/
  dist_le : ∀ v w, IsBoundedMeasurable v → IsBoundedMeasurable w → valueSupDist (T v) (T w) ≤
      γ * valueSupDist v w

namespace BoundedContraction

variable {γ : ℝ} {T : (S → ℝ) → S → ℝ}

/-- `T` on `BoundedMeasurable S`. -/
private def onBoundedMeasurable (h : BoundedContraction γ T) (f : BoundedMeasurable S) :
    BoundedMeasurable S :=
  BoundedMeasurable.mk (T f.1) (h.isBoundedMeasurable_apply _ (isBoundedMeasurable_val f))

private theorem contractingWith (h : BoundedContraction γ T) :
    ContractingWith γ.toNNReal (onBoundedMeasurable h) := by
  refine ⟨Real.toNNReal_lt_one.mpr h.lt_one, LipschitzWith.of_dist_le_mul fun f g => ?_⟩
  simpa [dist_eq_valueSupDist, h.nonneg, onBoundedMeasurable, BoundedMeasurable.mk] using
    h.dist_le _ _ (isBoundedMeasurable_val f) (isBoundedMeasurable_val g)

private theorem iterate_val (h : BoundedContraction γ T) (k : Nat) (f : BoundedMeasurable S) :
    (((onBoundedMeasurable h)^[k] f).1 : S → ℝ) = T^[k] f.1 :=
  (Function.Semiconj.iterate_right (f := fun f : BoundedMeasurable S => (f.1 : S → ℝ))
    (ga := onBoundedMeasurable h) (gb := T) (fun _ => rfl) k) f

/-- `T` has a bounded measurable fixed point, and from every bounded measurable start its iterates
converge to it in `valueSupDist`. -/
theorem exists_fixedPoint (h : BoundedContraction γ T) :
    ∃ vStar : S → ℝ, IsBoundedMeasurable vStar ∧ T vStar = vStar ∧
      ∀ v, IsBoundedMeasurable v → Tendsto (fun k => valueSupDist (T^[k] v) vStar) atTop (𝓝 0) := by
  have hF := contractingWith h
  let p := ContractingWith.fixedPoint (onBoundedMeasurable h) hF
  refine ⟨p.1, isBoundedMeasurable_val p, ?_, fun v hv => ?_⟩
  · exact congrArg (fun f : BoundedMeasurable S => (f.1 : S → ℝ))
      (ContractingWith.fixedPoint_isFixedPt hF)
  · have := tendsto_iff_dist_tendsto_zero.mp
      (ContractingWith.tendsto_iterate_fixedPoint hF (BoundedMeasurable.mk v hv))
    simpa [dist_eq_valueSupDist, iterate_val, BoundedMeasurable.mk] using this

/-- A bounded measurable fixed point of `T`, chosen by `exists_fixedPoint`. By `eq_fixedPoint` it
is the only one. -/
noncomputable def fixedPoint (h : BoundedContraction γ T) : S → ℝ :=
  Classical.choose h.exists_fixedPoint

/-- `fixedPoint` is bounded and measurable. -/
theorem fixedPoint_isBoundedMeasurable (h : BoundedContraction γ T) :
    IsBoundedMeasurable h.fixedPoint :=
  (Classical.choose_spec h.exists_fixedPoint).1

/-- `fixedPoint` is a fixed point of `T`. -/
theorem map_fixedPoint (h : BoundedContraction γ T) : T h.fixedPoint = h.fixedPoint :=
  (Classical.choose_spec h.exists_fixedPoint).2.1

/-- From every bounded measurable start, the iterates of `T` converge to `fixedPoint` in
`valueSupDist`. -/
theorem tendsto_iterate (h : BoundedContraction γ T) {v : S → ℝ}
    (hv : IsBoundedMeasurable v) :
    Tendsto (fun k => valueSupDist (T^[k] v) h.fixedPoint) atTop (𝓝 0) :=
  (Classical.choose_spec h.exists_fixedPoint).2.2 v hv

/-- Every bounded measurable fixed point of `T` is `fixedPoint`. -/
theorem eq_fixedPoint (h : BoundedContraction γ T) {v : S → ℝ}
    (hv : IsBoundedMeasurable v)
    (hfix : T v = v) : v = h.fixedPoint :=
  fixedPoint_unique h.lt_one hfix h.map_fixedPoint hv.2 h.fixedPoint_isBoundedMeasurable.2
    (h.dist_le _ _ hv h.fixedPoint_isBoundedMeasurable)

/-- `T` has exactly one bounded measurable fixed point. -/
theorem existsUnique_fixedPoint (h : BoundedContraction γ T) :
    ∃! v : S → ℝ, IsBoundedMeasurable v ∧ T v = v :=
  ⟨h.fixedPoint, ⟨h.fixedPoint_isBoundedMeasurable, h.map_fixedPoint⟩,
    fun _ hv => h.eq_fixedPoint hv.1 hv.2⟩

/-- The iterates of `T` keep a value function bounded and measurable. -/
theorem iterate_isBoundedMeasurable (h : BoundedContraction γ T) {v : S → ℝ}
    (hv : IsBoundedMeasurable v)
    (k : Nat) : IsBoundedMeasurable (T^[k] v) := by
  induction k with
  | zero => exact hv
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    exact h.isBoundedMeasurable_apply _ ih

/-- On bounded measurable value functions, `k` applications of `T` shrink `valueSupDist` by
`γ ^ k`. -/
theorem iterate_le (h : BoundedContraction γ T) (k : Nat) {v w : S → ℝ}
    (hv : IsBoundedMeasurable v) (hw : IsBoundedMeasurable w) :
    valueSupDist (T^[k] v) (T^[k] w) ≤ γ ^ k * valueSupDist v w := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', pow_succ', mul_assoc]
    exact (h.dist_le _ _ (h.iterate_isBoundedMeasurable hv k)
        (h.iterate_isBoundedMeasurable hw k)).trans
      (mul_le_mul_of_nonneg_left ih h.nonneg)

/-- From a bounded measurable start, the distance from the `k`-th iterate of `T` to a bounded
measurable fixed point is at most `γ ^ k` times the starting distance. -/
theorem iterate_error (h : BoundedContraction γ T) {v vStar : S → ℝ}
    (hv : IsBoundedMeasurable v)
    (hvStar : IsBoundedMeasurable vStar) (hfix : T vStar = vStar) (k : Nat) :
    valueSupDist (T^[k] v) vStar ≤ γ ^ k * valueSupDist v vStar := by
  simpa [Function.iterate_fixed hfix k] using h.iterate_le k hv hvStar

/-- A priori error bound for iterating `T` from a bounded measurable start, computable from the
first step alone. -/
theorem apriori_error (h : BoundedContraction γ T) {v : S → ℝ}
    (hv : IsBoundedMeasurable v)
    (k : Nat) :
    valueSupDist (T^[k] v) h.fixedPoint ≤ valueSupDist v (T v) * γ ^ k / (1 - γ) := by
  have hF := contractingWith h
  have hp : ((ContractingWith.fixedPoint (onBoundedMeasurable h) hF).1 : S → ℝ) = h.fixedPoint :=
    h.eq_fixedPoint (isBoundedMeasurable_val _)
      (congrArg (fun f : BoundedMeasurable S => (f.1 : S → ℝ))
          (ContractingWith.fixedPoint_isFixedPt hF))
  have := hF.apriori_dist_iterate_fixedPoint_le (BoundedMeasurable.mk v hv) k
  rw [dist_eq_valueSupDist, dist_eq_valueSupDist, iterate_val, hp] at this
  simpa [h.nonneg, onBoundedMeasurable, BoundedMeasurable.mk] using this

/-- If `T` is monotone on bounded measurable value functions, its fixed point lies above every
bounded measurable `v` that `T` raises: monotonicity gives `v ≤ T^[k] v` for every `k`, and the
iterates converge to the fixed point. -/
theorem le_fixedPoint_of_le_map (h : BoundedContraction γ T)
    (hmono : ∀ v w, IsBoundedMeasurable v → IsBoundedMeasurable w → (∀ s, v s ≤ w s) →
      ∀ s, T v s ≤ T w s)
    {v : S → ℝ} (hv : IsBoundedMeasurable v) (hle : ∀ s, v s ≤ T v s) (s : S) :
    v s ≤ h.fixedPoint s := by
  have hiter : ∀ k s, v s ≤ (T^[k] v) s := by
    intro k
    induction k with
    | zero => exact fun _ => le_rfl
    | succ k ih =>
      intro s
      rw [Function.iterate_succ_apply']
      exact (hle s).trans (hmono _ _ hv (h.iterate_isBoundedMeasurable hv k) ih s)
  have hbound : ∀ k, v s ≤ h.fixedPoint s + valueSupDist (T^[k] v) h.fixedPoint := fun k => by
    have := abs_sub_le_valueSupDist _ _ (bddAbove_abs_sub _ _
      (h.iterate_isBoundedMeasurable hv k).2 h.fixedPoint_isBoundedMeasurable.2) s
    linarith [hiter k s, le_abs_self ((T^[k] v) s - h.fixedPoint s)]
  have hlim : Tendsto (fun k => h.fixedPoint s + valueSupDist (T^[k] v) h.fixedPoint) atTop
      (𝓝 (h.fixedPoint s)) := by
    simpa using tendsto_const_nhds.add (h.tendsto_iterate hv)
  exact ge_of_tendsto' hlim hbound

end BoundedContraction

end BoundedContraction


/-!
## Valid MDPs

`LawfulTransition` asks the transition law to be a probability expectation on bounded measurable
value functions: monotone, zero at zero, and moved by a constant shift by that constant.
Monotonicity and the shift give the one-step bound `|E v - E w| ≤ valueSupDist v w` (Blackwell's
argument). `Valid`, the hypothesis of the fixed-point and convergence theorems, extends it with a
discount in `[0, 1)` and a reward, terminal flag and expected next value measurable in `(s, a)`.
The three laws of `TorchLean.NN.RL.MDP` are lawful under their own conditions: a successor always
(`lawfulTransition_of_deterministic`), nonnegative rows that sum to 1
(`lawfulTransition_of_rows`), and probability measures (`lawfulTransition_of_measure`); they are
valid when the discount lies in `[0, 1)` and the successor (`valid_of_deterministic`), the reward,
the terminal flag and the measures (`valid_of_measure`) are measurable, which on `Fin n` with
finitely many actions they are (`valid_of_rows`), as are the one-hot rows of a deterministic MDP
there (`valid_toRows`). Monotonicity needs every row entry nonnegative: with the row `(-1, 2)`,
raising the first state's value by 1 lowers the expected next value by 1.
-/

section Valid

variable {S : Type u} {A : Type v} {T : Type w} [MeasurableSpace S]

/-- The transitions of a real MDP are lawful when their law is a probability expectation on bounded
measurable value functions: the expected next value is monotone, moved by a constant shift by that
constant, and zero at zero. -/
structure LawfulTransition [TransitionLaw T S ℝ] (mdp : MDP ℝ S A T) : Prop where
  /-- The expected next value is monotone. -/
  expectedNextValue_mono : ∀ {v w : S → ℝ}, IsBoundedMeasurable v → IsBoundedMeasurable w →
    (∀ s, v s ≤ w s) → ∀ s a, mdp.expectedNextValue v s a ≤ mdp.expectedNextValue w s a
  /-- Shifting the values by a constant shifts the expected next value by it. -/
  expectedNextValue_add_const : ∀ {v : S → ℝ}, IsBoundedMeasurable v → ∀ (c : ℝ) s a,
    mdp.expectedNextValue (fun x => v x + c) s a = mdp.expectedNextValue v s a + c
  /-- The expected next value of zero is zero. -/
  expectedNextValue_zero : ∀ s a, mdp.expectedNextValue (fun _ => 0) s a = 0

/-- The transitions of a deterministic MDP are lawful. -/
theorem lawfulTransition_of_deterministic (mdp : MDP ℝ S A S) : mdp.LawfulTransition where
  expectedNextValue_mono _ _ h s a := h (mdp.transition s a)
  expectedNextValue_add_const _ _ _ _ := rfl
  expectedNextValue_zero _ _ := rfl

/-- The transitions of an MDP on `Fin n` whose transition rows are nonnegative and sum to `1` are
lawful. -/
theorem lawfulTransition_of_rows {n : Nat} (mdp : MDP ℝ (Fin n) A (Tensor ℝ [n]))
    (hNonneg : ∀ s a next, 0 ≤ Tensor.getScalar (mdp.transition s a) next)
    (hSum : ∀ s a, ∑ next, Tensor.getScalar (mdp.transition s a) next = 1) :
    mdp.LawfulTransition where
  expectedNextValue_mono _ _ h s a := by
    simp only [expectedNextValue_row]
    exact Finset.sum_le_sum fun next _ => mul_le_mul_of_nonneg_left (h next) (hNonneg s a next)
  expectedNextValue_add_const _ c s a := by
    simp only [expectedNextValue_row, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hSum,
      one_mul]
  expectedNextValue_zero s a := by simp

/-- The transitions of an MDP whose transitions are probability measures are lawful. -/
theorem lawfulTransition_of_measure (mdp : MDP ℝ S A (Measure S))
    (hProbability : ∀ s a, IsProbabilityMeasure (mdp.transition s a)) :
    mdp.LawfulTransition where
  expectedNextValue_mono hv hw h s a := by
    have := hProbability s a
    exact integral_mono (hv.integrable _) (hw.integrable _) h
  expectedNextValue_add_const hv c s a := by
    have := hProbability s a
    simp only [expectedNextValue_measure]
    rw [integral_add (hv.integrable _) (integrable_const c)]
    simp [integral_const, MeasureTheory.probReal_univ, smul_eq_mul]
  expectedNextValue_zero _ _ := integral_zero _ _

section Measurable

variable [MeasurableSpace A]

/-- Well-formedness of a real MDP: lawful transitions, a discount in `[0, 1)`, and a reward,
terminal flag and expected next value measurable in `(s, a)`. -/
structure Valid [TransitionLaw T S ℝ] (mdp : MDP ℝ S A T) : Prop
    extends LawfulTransition mdp where
  /-- Discount factor is nonnegative. -/
  discount_nonneg : 0 ≤ mdp.discount
  /-- Discount factor is strictly less than `1`. -/
  discount_lt_one : mdp.discount < 1
  /-- Reward is measurable as a function of `(s, a)`. -/
  measurable_reward : Measurable fun sa : S × A => mdp.reward sa.1 sa.2
  /-- Terminal flag is measurable as a function of `(s, a)`. -/
  measurable_terminated : Measurable fun sa : S × A => mdp.terminated sa.1 sa.2
  /-- The expected next value is measurable as a function of `(s, a)`. -/
  measurable_expectedNextValue : ∀ {v : S → ℝ}, IsBoundedMeasurable v →
    Measurable fun sa : S × A => mdp.expectedNextValue v sa.1 sa.2

/-- A deterministic MDP with a measurable successor, reward and terminal flag and a discount in
`[0, 1)` is valid. -/
theorem valid_of_deterministic (mdp : MDP ℝ S A S)
    (hTransition : Measurable fun sa : S × A => mdp.transition sa.1 sa.2)
    (hReward : Measurable fun sa : S × A => mdp.reward sa.1 sa.2)
    (hTerminated : Measurable fun sa : S × A => mdp.terminated sa.1 sa.2)
    (hγ₀ : 0 ≤ mdp.discount) (hγ₁ : mdp.discount < 1) : mdp.Valid where
  toLawfulTransition := lawfulTransition_of_deterministic mdp
  discount_nonneg := hγ₀
  discount_lt_one := hγ₁
  measurable_reward := hReward
  measurable_terminated := hTerminated
  measurable_expectedNextValue hv := hv.1.comp hTransition

/-- An MDP on `Fin n` with finitely many actions whose transition rows are nonnegative and sum to
`1`, with a discount in `[0, 1)`, is valid. -/
theorem valid_of_rows {n : Nat} [Finite A] [MeasurableSingletonClass A]
    (mdp : MDP ℝ (Fin n) A (Tensor ℝ [n]))
    (hNonneg : ∀ s a next, 0 ≤ Tensor.getScalar (mdp.transition s a) next)
    (hSum : ∀ s a, ∑ next, Tensor.getScalar (mdp.transition s a) next = 1)
    (hγ₀ : 0 ≤ mdp.discount) (hγ₁ : mdp.discount < 1) : mdp.Valid where
  toLawfulTransition := lawfulTransition_of_rows mdp hNonneg hSum
  discount_nonneg := hγ₀
  discount_lt_one := hγ₁
  measurable_reward := measurable_of_finite _
  measurable_terminated := measurable_of_finite _
  measurable_expectedNextValue _ := measurable_of_finite _

/-- A deterministic MDP on `Fin n` with finitely many actions and a discount in `[0, 1)`, written
with one-hot rows by `toRows`, is valid: its rows are nonnegative and sum to `1`. -/
theorem valid_toRows {n : Nat} [Finite A] [MeasurableSingletonClass A]
    (mdp : MDP ℝ (Fin n) A (Fin n)) (hγ₀ : 0 ≤ mdp.discount) (hγ₁ : mdp.discount < 1) :
    mdp.toRows.Valid :=
  valid_of_rows _ (fun _ _ _ => by rw [getScalar_toRows_transition]; split <;> norm_num)
    (fun _ _ => by simp) hγ₀ hγ₁

/-- An MDP whose transitions are probability measures, measurable in `(s, a)`, with a measurable
reward and terminal flag and a discount in `[0, 1)`, is valid. -/
theorem valid_of_measure (mdp : MDP ℝ S A (Measure S))
    (hTransition : Measurable fun sa : S × A => mdp.transition sa.1 sa.2)
    (hProbability : ∀ s a, IsProbabilityMeasure (mdp.transition s a))
    (hReward : Measurable fun sa : S × A => mdp.reward sa.1 sa.2)
    (hTerminated : Measurable fun sa : S × A => mdp.terminated sa.1 sa.2)
    (hγ₀ : 0 ≤ mdp.discount) (hγ₁ : mdp.discount < 1) : mdp.Valid where
  toLawfulTransition := lawfulTransition_of_measure mdp hProbability
  discount_nonneg := hγ₀
  discount_lt_one := hγ₁
  measurable_reward := hReward
  measurable_terminated := hTerminated
  measurable_expectedNextValue hv :=
    (hv.1.stronglyMeasurable.integral_kernel
      (κ := (⟨_, hTransition⟩ : Kernel (S × A) S))).measurable

end Measurable

variable [TransitionLaw T S ℝ] {mdp : MDP ℝ S A T}

/-- The expected next value of a constant is that constant. -/
theorem LawfulTransition.expectedNextValue_const (law : mdp.LawfulTransition) (c : ℝ) (s : S)
    (a : A) : mdp.expectedNextValue (fun _ => c) s a = c := by
  simpa [law.expectedNextValue_zero] using
    law.expectedNextValue_add_const (isBoundedMeasurable_const 0) c s a

/-- The expected next values of two bounded measurable value functions differ by at most their
sup distance. -/
theorem LawfulTransition.expectedNextValue_abs_sub_le (law : mdp.LawfulTransition)
    {v w : S → ℝ} (hv : IsBoundedMeasurable v) (hw : IsBoundedMeasurable w) (s : S) (a : A) :
    |mdp.expectedNextValue v s a - mdp.expectedNextValue w s a| ≤ valueSupDist v w := by
  have hd := abs_sub_le_valueSupDist v w (bddAbove_abs_sub v w hv.2 hw.2)
  have h₁ : mdp.expectedNextValue v s a ≤ mdp.expectedNextValue w s a + valueSupDist v w := by
    rw [← law.expectedNextValue_add_const hw (valueSupDist v w) s a]
    exact law.expectedNextValue_mono hv (hw.add_const _)
      (fun x => by linarith [le_abs_self (v x - w x), hd x]) s a
  have h₂ : mdp.expectedNextValue w s a ≤ mdp.expectedNextValue v s a + valueSupDist v w := by
    rw [← law.expectedNextValue_add_const hv (valueSupDist v w) s a]
    exact law.expectedNextValue_mono hw (hv.add_const _)
      (fun x => by linarith [neg_abs_le (v x - w x), hd x]) s a
  exact abs_sub_le_iff.2 ⟨by linarith, by linarith⟩

/-- The expected next value of a bounded measurable value function is bounded by its bound. -/
theorem LawfulTransition.abs_expectedNextValue_le (law : mdp.LawfulTransition) {v : S → ℝ}
    (hv : IsBoundedMeasurable v) {B : ℝ} (hB : ∀ s, |v s| ≤ B) (s : S) (a : A) :
    |mdp.expectedNextValue v s a| ≤ B := by
  have h := law.expectedNextValue_abs_sub_le hv (isBoundedMeasurable_const 0) s a
  rw [law.expectedNextValue_zero, sub_zero] at h
  exact h.trans (valueSupDist_le (fun x => by simpa using hB x) ((abs_nonneg _).trans (hB s)))

end Valid

/-!
## Rows as measures

`rowMeasure row` is the sum over the next states of the Dirac measure at each, weighted by its
entry of `row` clipped below at `0`. Against the measure of a nonnegative row, a value function
integrates to the row's weighted sum (`integral_rowMeasure`), and a nonnegative row that sums to
`1` gives a probability measure (`isProbabilityMeasure_rowMeasure`). `toMeasures` reads each row
of an MDP on `Fin n` as its measure. With nonnegative rows, its expected next values, action
values and Bellman operators are those of the rows at every value function
(`expectedNextValue_toMeasures`, `actionValue_toMeasures`, `bellmanPolicy_toMeasures`,
`bellmanMax_toMeasures`), and with rows that also sum to `1` it is valid (`valid_toMeasures`).
-/

section RowMeasure

variable {A : Type v} {n : Nat}

/-- The measure of a row over `Fin n`: the sum of the Dirac measures at the next states, each
weighted by its entry clipped below at `0`. -/
noncomputable def rowMeasure (row : Tensor ℝ [n]) : Measure (Fin n) :=
  ∑ next, (Tensor.getScalar row next).toNNReal • Measure.dirac next

/-- Against the measure of a nonnegative row, a value function integrates to the sum of the
entries times the values. -/
theorem integral_rowMeasure {row : Tensor ℝ [n]} (hNonneg : ∀ next, 0 ≤ Tensor.getScalar row next)
    (values : Fin n → ℝ) :
    ∫ next, values next ∂(rowMeasure row) = ∑ next, Tensor.getScalar row next * values next := by
  rw [rowMeasure, integral_finsetSum_measure fun _ _ => Integrable.of_finite]
  simp only [integral_smul_nnreal_measure, integral_dirac]
  refine Finset.sum_congr rfl fun next _ => ?_
  rw [NNReal.smul_def, smul_eq_mul, Real.coe_toNNReal _ (hNonneg next)]

/-- The measure of a nonnegative row that sums to `1` is a probability measure. -/
theorem isProbabilityMeasure_rowMeasure {row : Tensor ℝ [n]}
    (hNonneg : ∀ next, 0 ≤ Tensor.getScalar row next)
    (hSum : ∑ next, Tensor.getScalar row next = 1) : IsProbabilityMeasure (rowMeasure row) := by
  refine ⟨?_⟩
  simp only [rowMeasure, FunLike.coe_sum, Finset.sum_apply, IsSMulApply.smul_apply, measure_univ,
    ENNReal.smul_one]
  rw [← ENNReal.ofNNReal_finsetSum, ← Real.toNNReal_sum_of_nonneg fun next _ => hNonneg next, hSum]
  simp

/-- An MDP on `Fin n` with each row read as its measure (`rowMeasure`). -/
noncomputable def toMeasures (mdp : MDP ℝ (Fin n) A (Tensor ℝ [n])) :
    MDP ℝ (Fin n) A (Measure (Fin n)) :=
  { mdp with transition := fun s a => rowMeasure (mdp.transition s a) }

variable {mdp : MDP ℝ (Fin n) A (Tensor ℝ [n])}

/-- With nonnegative rows, the expected next value of `toMeasures mdp` is that of `mdp`. -/
theorem expectedNextValue_toMeasures
    (hNonneg : ∀ s a next, 0 ≤ Tensor.getScalar (mdp.transition s a) next) (values : Fin n → ℝ)
    (s : Fin n) (a : A) :
    mdp.toMeasures.expectedNextValue values s a = mdp.expectedNextValue values s a :=
  integral_rowMeasure (hNonneg s a) values

/-- With nonnegative rows, the action values of `toMeasures mdp` are those of `mdp`. -/
theorem actionValue_toMeasures
    (hNonneg : ∀ s a next, 0 ≤ Tensor.getScalar (mdp.transition s a) next) (values : Fin n → ℝ)
    (s : Fin n) (a : A) :
    mdp.toMeasures.actionValue values s a = mdp.actionValue values s a := by
  rw [actionValue, actionValue, expectedNextValue_toMeasures hNonneg]
  rfl

/-- With nonnegative rows, the Bellman operator of a policy for `toMeasures mdp` is that for
`mdp`. -/
theorem bellmanPolicy_toMeasures
    (hNonneg : ∀ s a next, 0 ≤ Tensor.getScalar (mdp.transition s a) next) (policy : Fin n → A)
    (values : Fin n → ℝ) :
    mdp.toMeasures.bellmanPolicy policy values = mdp.bellmanPolicy policy values :=
  funext fun s => actionValue_toMeasures hNonneg values s (policy s)

/-- With nonnegative rows, Bellman optimality for `toMeasures mdp` is that for `mdp`. -/
theorem bellmanMax_toMeasures [Fintype A] [Nonempty A]
    (hNonneg : ∀ s a next, 0 ≤ Tensor.getScalar (mdp.transition s a) next) (values : Fin n → ℝ) :
    mdp.toMeasures.bellmanMax values = mdp.bellmanMax values := by
  funext s
  simp only [bellmanMax, actionValue_toMeasures hNonneg]

/-- With finitely many actions, nonnegative rows that sum to `1` and a discount in `[0, 1)`,
`toMeasures mdp` is valid. -/
theorem valid_toMeasures [MeasurableSpace A] [Finite A] [MeasurableSingletonClass A]
    (hNonneg : ∀ s a next, 0 ≤ Tensor.getScalar (mdp.transition s a) next)
    (hSum : ∀ s a, ∑ next, Tensor.getScalar (mdp.transition s a) next = 1)
    (hγ₀ : 0 ≤ mdp.discount) (hγ₁ : mdp.discount < 1) : mdp.toMeasures.Valid :=
  valid_of_measure _ (measurable_of_finite _)
    (fun s a => isProbabilityMeasure_rowMeasure (hNonneg s a) (hSum s a))
    (measurable_of_finite _) (measurable_of_finite _) hγ₀ hγ₁

end RowMeasure

/-!
## One-Step Bounds

For an MDP with lawful transitions and a nonnegative discount, if two bounded measurable value
functions are uniformly close, so are their Bellman backups: both Bellman operators are
Lipschitz with constant `γ` in the sup metric, so contractions when `γ < 1`, and both are
monotone. Bellman optimality dominates every Bellman policy operator.
-/

section Bounds

variable {S : Type u} {A : Type v} {T : Type w} [MeasurableSpace S] [TransitionLaw T S ℝ]
  {mdp : MDP ℝ S A T}

/-- Bellman state-action values are Lipschitz with constant `γ` in the sup metric. -/
theorem actionValue_abs_sub_le (law : mdp.LawfulTransition) (hγ : 0 ≤ mdp.discount)
    {values₁ values₂ : S → ℝ} (h₁ : IsBoundedMeasurable values₁)
    (h₂ : IsBoundedMeasurable values₂) (state : S) (action : A) :
    |mdp.actionValue values₁ state action - mdp.actionValue values₂ state action|
      ≤ mdp.discount * valueSupDist values₁ values₂ :=
  discountedBackup_abs_sub_le _ hγ (law.expectedNextValue_abs_sub_le h₁ h₂ state action)

/-- Bellman expectation for a deterministic policy is Lipschitz with constant `γ` in the sup
metric, so a `γ`-contraction when `γ < 1`:

`valueSupDist (T^π values₁) (T^π values₂) ≤ γ * valueSupDist values₁ values₂`. -/
theorem bellmanPolicy_contraction (law : mdp.LawfulTransition) (hγ : 0 ≤ mdp.discount)
    (policy : S → A) {values₁ values₂ : S → ℝ} (h₁ : IsBoundedMeasurable values₁)
    (h₂ : IsBoundedMeasurable values₂) :
    valueSupDist (mdp.bellmanPolicy policy values₁) (mdp.bellmanPolicy policy values₂)
      ≤ mdp.discount * valueSupDist values₁ values₂ :=
  valueSupDist_le (fun state => actionValue_abs_sub_le law hγ h₁ h₂ state (policy state))
    (mul_nonneg hγ (valueSupDist_nonneg _ _))

/-- At a fixed state, Bellman optimality is Lipschitz with constant `γ` in the sup metric. -/
theorem bellmanMax_abs_sub_le [Fintype A] [Nonempty A] (law : mdp.LawfulTransition)
    (hγ : 0 ≤ mdp.discount) {values₁ values₂ : S → ℝ} (h₁ : IsBoundedMeasurable values₁)
    (h₂ : IsBoundedMeasurable values₂) (state : S) :
    |mdp.bellmanMax values₁ state - mdp.bellmanMax values₂ state|
      ≤ mdp.discount * valueSupDist values₁ values₂ :=
  Finset.abs_sup'_sub_sup'_le _ _ _ _ _ fun action _ =>
      actionValue_abs_sub_le law hγ h₁ h₂ state action

/-- Bellman optimality is Lipschitz with constant `γ` in the sup metric, so a `γ`-contraction
when `γ < 1`:

`valueSupDist (T* values₁) (T* values₂) ≤ γ * valueSupDist values₁ values₂`. -/
theorem bellmanMax_contraction [Fintype A] [Nonempty A] (law : mdp.LawfulTransition)
    (hγ : 0 ≤ mdp.discount) {values₁ values₂ : S → ℝ} (h₁ : IsBoundedMeasurable values₁)
    (h₂ : IsBoundedMeasurable values₂) :
    valueSupDist (mdp.bellmanMax values₁) (mdp.bellmanMax values₂)
      ≤ mdp.discount * valueSupDist values₁ values₂ :=
  valueSupDist_le (bellmanMax_abs_sub_le law hγ h₁ h₂) (mul_nonneg hγ (valueSupDist_nonneg _ _))

/-- A Bellman state-action value is monotone in the candidate value function. -/
theorem actionValue_mono (law : mdp.LawfulTransition) (hγ : 0 ≤ mdp.discount)
    {values₁ values₂ : S → ℝ} (h₁ : IsBoundedMeasurable values₁)
    (h₂ : IsBoundedMeasurable values₂) (hle : ∀ state, values₁ state ≤ values₂ state) (state : S)
    (action : A) :
    mdp.actionValue values₁ state action ≤ mdp.actionValue values₂ state action :=
  discountedBackup_mono _ hγ (law.expectedNextValue_mono h₁ h₂ hle state action)

/-- Bellman policy operators are monotone. -/
theorem bellmanPolicy_mono (law : mdp.LawfulTransition) (hγ : 0 ≤ mdp.discount)
    (policy : S → A) {values₁ values₂ : S → ℝ} (h₁ : IsBoundedMeasurable values₁)
    (h₂ : IsBoundedMeasurable values₂) (hle : ∀ state, values₁ state ≤ values₂ state)
    (state : S) :
    mdp.bellmanPolicy policy values₁ state ≤ mdp.bellmanPolicy policy values₂ state :=
  actionValue_mono law hγ h₁ h₂ hle state (policy state)

/-- Bellman optimality is monotone. -/
theorem bellmanMax_mono [Fintype A] [Nonempty A] (law : mdp.LawfulTransition)
    (hγ : 0 ≤ mdp.discount) {values₁ values₂ : S → ℝ} (h₁ : IsBoundedMeasurable values₁)
    (h₂ : IsBoundedMeasurable values₂) (hle : ∀ state, values₁ state ≤ values₂ state)
    (state : S) :
    mdp.bellmanMax values₁ state ≤ mdp.bellmanMax values₂ state :=
  Finset.sup'_mono_fun fun action _ => actionValue_mono law hγ h₁ h₂ hle state action

omit [MeasurableSpace S] in
/-- Bellman optimality dominates the state-action value of every action. -/
theorem actionValue_le_bellmanMax [Fintype A] [Nonempty A] (mdp : MDP ℝ S A T)
    (values : S → ℝ) (state : S) (action : A) :
    mdp.actionValue values state action ≤ mdp.bellmanMax values state :=
  Finset.le_sup' (mdp.actionValue values state) (Finset.mem_univ action)

omit [MeasurableSpace S] in
/-- Bellman optimality dominates Bellman evaluation under every deterministic policy. -/
theorem bellmanPolicy_le_bellmanMax [Fintype A] [Nonempty A] (mdp : MDP ℝ S A T)
    (policy : S → A) (values : S → ℝ) (state : S) :
    mdp.bellmanPolicy policy values state ≤ mdp.bellmanMax values state :=
  actionValue_le_bellmanMax mdp values state (policy state)

end Bounds

/-!
## Fixed Point Uniqueness

For a valid MDP, each Bellman operator has at most one fixed point among bounded measurable
value functions. The proof is the standard one of discounted dynamic programming: a contraction has
at most one fixed point.
-/

section Uniqueness

variable {S : Type u} {A : Type v} {T : Type w} [MeasurableSpace S] [MeasurableSpace A]
  [TransitionLaw T S ℝ] {mdp : MDP ℝ S A T}

/-- The Bellman expectation operator of a deterministic policy has at most one bounded measurable
fixed point. -/
theorem bellmanPolicy_fixedPoint_unique (valid : mdp.Valid) (policy : S → A) {v w : S → ℝ}
    (hv : IsBoundedMeasurable v) (hw : IsBoundedMeasurable w)
    (hvFix : mdp.bellmanPolicy policy v = v) (hwFix : mdp.bellmanPolicy policy w = w) :
    v = w :=
  fixedPoint_unique valid.discount_lt_one hvFix hwFix hv.2 hw.2
    (bellmanPolicy_contraction valid.toLawfulTransition valid.discount_nonneg policy hv hw)

/-- Bellman optimality has at most one bounded measurable fixed point. -/
theorem bellmanMax_fixedPoint_unique [Fintype A] [Nonempty A] (valid : mdp.Valid) {v w : S → ℝ}
    (hv : IsBoundedMeasurable v) (hw : IsBoundedMeasurable w)
    (hvFix : mdp.bellmanMax v = v) (hwFix : mdp.bellmanMax w = w) : v = w :=
  fixedPoint_unique valid.discount_lt_one hvFix hwFix hv.2 hw.2
    (bellmanMax_contraction valid.toLawfulTransition valid.discount_nonneg hv hw)

end Uniqueness

/-!
## Existence and Value Iteration

Both Bellman operators of a valid MDP are `BoundedContraction`s when the rewards are bounded,
which they are on a finite state and action space; otherwise a backup of a bounded function need
not be bounded. Policy evaluation also needs a measurable policy, otherwise a backup of a
measurable function need not be measurable.
-/

section Existence

variable {S : Type u} {A : Type v} {T : Type w} [MeasurableSpace S] [MeasurableSpace A]
  [TransitionLaw T S ℝ] {mdp : MDP ℝ S A T}

private theorem measurable_actionValue (valid : mdp.Valid) {v : S → ℝ}
    (hv : IsBoundedMeasurable v) :
    Measurable fun sa : S × A => mdp.actionValue v sa.1 sa.2 := by
  have hTerminal : MeasurableSet {sa : S × A | mdp.terminated sa.1 sa.2 = true} :=
    valid.measurable_terminated (measurableSet_singleton true)
  exact Measurable.ite hTerminal valid.measurable_reward
    (valid.measurable_reward.add (measurable_const.mul (valid.measurable_expectedNextValue hv)))

private theorem abs_actionValue_le (valid : mdp.Valid) {v : S → ℝ} (hv : IsBoundedMeasurable v)
    {R B : ℝ} (hR : ∀ s a, |mdp.reward s a| ≤ R) (hB : ∀ s, |v s| ≤ B) (s : S) (a : A) :
    |mdp.actionValue v s a| ≤ R + mdp.discount * B := by
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB s)
  have hE := valid.abs_expectedNextValue_le hv hB s a
  have hγB : 0 ≤ mdp.discount * B := mul_nonneg valid.discount_nonneg hB0
  cases hdone : mdp.terminated s a
  · simp only [actionValue, discountedBackup, hdone, Bool.false_eq_true, ite_false]
    refine (abs_add_le _ _).trans (add_le_add (hR s a) ?_)
    rw [abs_mul, abs_of_nonneg valid.discount_nonneg]
    exact mul_le_mul_of_nonneg_left hE valid.discount_nonneg
  · simpa [actionValue, discountedBackup, hdone] using
      (hR s a).trans (le_add_of_nonneg_right hγB)

/-- For bounded rewards and a measurable policy, policy evaluation is a `BoundedContraction` with
factor `γ`. -/
theorem bellmanPolicy_boundedContraction (valid : mdp.Valid) {policy : S → A}
    (hPolicy : Measurable policy)
    {R : ℝ} (hR : ∀ s a, |mdp.reward s a| ≤ R) :
    BoundedContraction mdp.discount (mdp.bellmanPolicy policy) := by
  refine ⟨valid.discount_nonneg, valid.discount_lt_one, fun v hv => ⟨?_, ?_⟩,
    fun v w hv hw =>
      bellmanPolicy_contraction valid.toLawfulTransition valid.discount_nonneg policy hv hw⟩
  · exact (measurable_actionValue valid hv).comp (measurable_id.prodMk hPolicy)
  · obtain ⟨B, hB⟩ := hv.2
    exact ⟨_, Set.forall_mem_range.2 fun s =>
      abs_actionValue_le valid hv hR (fun s => hB ⟨s, rfl⟩) s (policy s)⟩

/-- For bounded rewards and a nonempty finite action space, Bellman optimality is a
`BoundedContraction` with factor `γ`. -/
theorem bellmanMax_boundedContraction [Fintype A] [Nonempty A] (valid : mdp.Valid)
    {R : ℝ} (hR : ∀ s a, |mdp.reward s a| ≤ R) :
    BoundedContraction mdp.discount mdp.bellmanMax := by
  refine ⟨valid.discount_nonneg, valid.discount_lt_one, fun v hv => ⟨?_, ?_⟩,
    fun v w hv hw => bellmanMax_contraction valid.toLawfulTransition valid.discount_nonneg hv hw⟩
  · have h := measurable_actionValue valid hv
    convert Finset.measurable_sup' (f := fun a s => mdp.actionValue v s a)
      Finset.univ_nonempty fun a _ => h.comp (measurable_id.prodMk measurable_const) using 1
    funext s
    rw [Finset.sup'_apply]
    rfl
  · obtain ⟨B, hB⟩ := hv.2
    have hB' : ∀ s, |v s| ≤ B := fun s => hB ⟨s, rfl⟩
    exact ⟨_, Set.forall_mem_range.2 fun s => abs_le.2
      ⟨(neg_le_of_abs_le (abs_actionValue_le valid hv hR hB' s (Classical.arbitrary A))).trans
          (Finset.le_sup' _ (Finset.mem_univ _)),
        Finset.sup'_le _ _ fun a _ => le_of_abs_le (abs_actionValue_le valid hv hR hB' s a)⟩⟩

/-- For bounded rewards and a measurable policy, policy evaluation has exactly one bounded
measurable fixed point. -/
theorem bellmanPolicy_existsUnique_fixedPoint (valid : mdp.Valid) {policy : S → A}
    (hPolicy : Measurable policy)
    {R : ℝ} (hR : ∀ s a, |mdp.reward s a| ≤ R) :
    ∃! v : S → ℝ, IsBoundedMeasurable v ∧ mdp.bellmanPolicy policy v = v :=
  (bellmanPolicy_boundedContraction valid hPolicy hR).existsUnique_fixedPoint

/-- For bounded rewards and a nonempty finite action space, Bellman optimality has exactly one
bounded measurable fixed point. -/
theorem bellmanMax_existsUnique_fixedPoint [Fintype A] [Nonempty A] (valid : mdp.Valid)
    {R : ℝ} (hR : ∀ s a, |mdp.reward s a| ≤ R) :
    ∃! v : S → ℝ, IsBoundedMeasurable v ∧ mdp.bellmanMax v = v :=
  (bellmanMax_boundedContraction valid hR).existsUnique_fixedPoint

/-- For bounded rewards and a nonempty finite action space, value iteration converges to the
bounded measurable fixed point of Bellman optimality from every bounded measurable start. -/
theorem tendsto_iterate_bellmanMax [Fintype A] [Nonempty A] (valid : mdp.Valid)
    {R : ℝ} (hR : ∀ s a, |mdp.reward s a| ≤ R)
    {vStar : S → ℝ} (hvStar : IsBoundedMeasurable vStar) (hfix : mdp.bellmanMax vStar = vStar)
    {v : S → ℝ} (hv : IsBoundedMeasurable v) :
    Tendsto (fun k => valueSupDist (mdp.bellmanMax^[k] v) vStar) atTop (𝓝 0) := by
  have h := bellmanMax_boundedContraction valid hR
  rw [h.eq_fixedPoint hvStar hfix]
  exact h.tendsto_iterate hv

end Existence

/-!
## Greedy Policies and Policy Iteration

Over a finite action space `Fin m`, the backup of the greedy policy is Bellman optimality. The
value of a policy lies below the optimal value, the greedy policy of a policy's value is at least
as good as the policy (policy improvement), and a policy greedy for its own value is optimal,
which is where policy iteration stops. The comparisons need only lawful transitions and a
nonnegative discount beside the contractions that give the values. A measurable policy has a value
by `bellmanPolicy_boundedContraction`, and every policy on a finite state space is measurable.
-/

section Greedy

variable {S : Type u} {T : Type w} [MeasurableSpace S] [TransitionLaw T S ℝ] {m : Nat} [NeZero m]
  {mdp : MDP ℝ S (Fin m) T}

omit [MeasurableSpace S] in
/-- The backup of the greedy policy is Bellman optimality. -/
theorem bellmanPolicy_greedyPolicy (mdp : MDP ℝ S (Fin m) T) (values : S → ℝ) :
    mdp.bellmanPolicy (mdp.greedyPolicy values) values = mdp.bellmanMax values := by
  funext state
  refine le_antisymm (bellmanPolicy_le_bellmanMax mdp _ values state) ?_
  refine Finset.sup'_le _ _ fun action _ => ?_
  exact (Tensor.getScalar_ofFn _ _).symm.trans_le
    ((Tensor.le_getScalar_argmax (Tensor.ofFn (mdp.actionValue values state))
      (Nat.pos_of_neZero m) id (fun _ => beq_self_eq_true _) (fun _ _ => Iff.rfl) action).trans_eq
        (Tensor.getScalar_ofFn _ _))

/-- For an MDP with lawful transitions and a nonnegative discount, the value of every policy lies
below the optimal value. -/
theorem fixedPoint_le_fixedPoint_bellmanMax (law : mdp.LawfulTransition) (hγ : 0 ≤ mdp.discount)
    {policy : S → Fin m} {γ γ' : ℝ} (hPolicy : BoundedContraction γ (mdp.bellmanPolicy policy))
    (hMax : BoundedContraction γ' mdp.bellmanMax) (state : S) :
    hPolicy.fixedPoint state ≤ hMax.fixedPoint state :=
  hMax.le_fixedPoint_of_le_map (fun _ _ h₁ h₂ hle => bellmanMax_mono law hγ h₁ h₂ hle)
    hPolicy.fixedPoint_isBoundedMeasurable (fun state =>
      (congrFun hPolicy.map_fixedPoint state).ge.trans
        (bellmanPolicy_le_bellmanMax mdp policy _ state)) state

/-- Policy improvement, Sutton and Barto Section 4.2: for an MDP with lawful transitions and a
nonnegative discount, the greedy policy of a policy's value is at least as good as the policy at
every state. -/
theorem fixedPoint_le_fixedPoint_greedyPolicy (law : mdp.LawfulTransition)
    (hγ : 0 ≤ mdp.discount) {policy : S → Fin m} {γ γ' : ℝ}
    (hPolicy : BoundedContraction γ (mdp.bellmanPolicy policy))
    (hGreedy : BoundedContraction γ' (mdp.bellmanPolicy (mdp.greedyPolicy hPolicy.fixedPoint)))
    (state : S) :
    hPolicy.fixedPoint state ≤ hGreedy.fixedPoint state :=
  hGreedy.le_fixedPoint_of_le_map
    (fun _ _ h₁ h₂ hle => bellmanPolicy_mono law hγ _ h₁ h₂ hle)
    hPolicy.fixedPoint_isBoundedMeasurable (fun state => by
      rw [bellmanPolicy_greedyPolicy]
      exact (congrFun hPolicy.map_fixedPoint state).ge.trans
        (bellmanPolicy_le_bellmanMax mdp policy _ state)) state

omit [MeasurableSpace S] in
/-- A fixed point of a policy's Bellman operator whose greedy policy is that policy is a fixed
point of Bellman optimality. -/
theorem bellmanMax_eq_of_greedyPolicy_eq (mdp : MDP ℝ S (Fin m) T) {policy : S → Fin m}
    {values : S → ℝ} (hfix : mdp.bellmanPolicy policy values = values)
    (hgreedy : mdp.greedyPolicy values = policy) : mdp.bellmanMax values = values := by
  rw [← bellmanPolicy_greedyPolicy, hgreedy, hfix]

/-- Policy iteration stops at an optimal policy: a bounded measurable fixed point of a policy's
Bellman operator whose greedy policy is that policy is the optimal value. -/
theorem eq_fixedPoint_of_greedyPolicy_eq {γ : ℝ} (hMax : BoundedContraction γ mdp.bellmanMax)
    {policy : S → Fin m} {values : S → ℝ} (hValues : IsBoundedMeasurable values)
    (hfix : mdp.bellmanPolicy policy values = values)
    (hgreedy : mdp.greedyPolicy values = policy) :
    values = hMax.fixedPoint :=
  hMax.eq_fixedPoint hValues (bellmanMax_eq_of_greedyPolicy_eq mdp hfix hgreedy)

end Greedy

/-!
## Value Tables

`valueIteration` and `policyEvaluation` iterate an operator read on value tables (`onTable`), so
their tables hold the iterates of `bellmanMax` and of `bellmanPolicy`, and the convergence
theorems of `BoundedContraction` apply to them. On `Fin n` every value function is bounded and
measurable and every policy is measurable.
-/

section Tables

variable {T : Type w} {A : Type v} {n : Nat}

/-- A table read through `onTable` holds the values of the operator. -/
@[simp] theorem getScalar_onTable (op : (Fin n → ℝ) → Fin n → ℝ)
    (values : ValueFunction ℝ n) :
    Tensor.getScalar (onTable op values) = op (Tensor.getScalar values) := by
  funext state
  simp [onTable]

/-- Iterating an operator on tables iterates it on value functions. -/
theorem getScalar_iterate_onTable (op : (Fin n → ℝ) → Fin n → ℝ) (values : ValueFunction ℝ n)
    (k : Nat) : Tensor.getScalar ((onTable op)^[k] values) = op^[k] (Tensor.getScalar values) :=
  ((Function.Semiconj.iterate_right (f := Tensor.getScalar) (ga := onTable op) (gb := op)
    (fun values => getScalar_onTable op values) k) values)

variable [TransitionLaw T (Fin n) ℝ]

/-- Value iteration is iteration of Bellman optimality. -/
theorem getScalar_valueIteration {m : Nat} [NeZero m] (mdp : MDP ℝ (Fin n) (Fin m) T)
    (values : ValueFunction ℝ n) (iterations : Nat) :
    Tensor.getScalar (mdp.valueIteration values iterations) =
      mdp.bellmanMax^[iterations] (Tensor.getScalar values) := by
  rw [valueIteration, getScalar_iterate_onTable]
  simp only [bellmanPolicy_greedyPolicy]

/-- Policy evaluation is iteration of the policy's Bellman operator. -/
theorem getScalar_policyEvaluation (mdp : MDP ℝ (Fin n) A T) (policy : Fin n → A)
    (values : ValueFunction ℝ n) (iterations : Nat) :
    Tensor.getScalar (mdp.policyEvaluation policy values iterations) =
      (mdp.bellmanPolicy policy)^[iterations] (Tensor.getScalar values) :=
  getScalar_iterate_onTable _ values iterations

/-- Value iteration converges to the optimal value from every table. -/
theorem tendsto_valueIteration {m : Nat} [NeZero m] {mdp : MDP ℝ (Fin n) (Fin m) T} {γ : ℝ}
    (hMax : BoundedContraction γ mdp.bellmanMax) (values : ValueFunction ℝ n) :
    Tendsto (fun k => valueSupDist (Tensor.getScalar (mdp.valueIteration values k))
      hMax.fixedPoint) atTop (𝓝 0) := by
  simpa only [getScalar_valueIteration] using
    hMax.tendsto_iterate (isBoundedMeasurable_of_finite _)

/-- `k` steps of value iteration end within `d γ ^ k / (1 - γ)` of the optimal value, where `d`
is the sup distance that the first step moves. -/
theorem valueSupDist_valueIteration_le {m : Nat} [NeZero m] {mdp : MDP ℝ (Fin n) (Fin m) T}
    {γ : ℝ} (hMax : BoundedContraction γ mdp.bellmanMax) (values : ValueFunction ℝ n) (k : Nat) :
    valueSupDist (Tensor.getScalar (mdp.valueIteration values k)) hMax.fixedPoint ≤
      valueSupDist (Tensor.getScalar values) (mdp.bellmanMax (Tensor.getScalar values)) *
        γ ^ k / (1 - γ) := by
  rw [getScalar_valueIteration]
  exact hMax.apriori_error (isBoundedMeasurable_of_finite _) k

/-- Iterative policy evaluation converges to the policy's value from every table. -/
theorem tendsto_policyEvaluation {mdp : MDP ℝ (Fin n) A T} {policy : Fin n → A} {γ : ℝ}
    (hPolicy : BoundedContraction γ (mdp.bellmanPolicy policy)) (values : ValueFunction ℝ n) :
    Tendsto (fun k => valueSupDist (Tensor.getScalar (mdp.policyEvaluation policy values k))
      hPolicy.fixedPoint) atTop (𝓝 0) := by
  simpa only [getScalar_policyEvaluation] using
    hPolicy.tendsto_iterate (isBoundedMeasurable_of_finite _)

end Tables

end MDP
end RL
end TorchLean
