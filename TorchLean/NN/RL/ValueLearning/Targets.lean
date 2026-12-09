/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.Backup
public import TorchLean.NN.RL.ValueLearning
public import TorchLean.Tensor.Elementwise.Real

/-!
# The DDPG, TD3 and SAC Targets

`ValueLearning.criticTarget` and `ValueLearning.actorObjective` serve DDPG, TD3 and SAC through
the number of critics and the entropy option. This module proves that they are the targets and
objectives of the three papers:

- with one critic the target is the DDPG backup of eq. (5) of Lillicrap et al.
  (`criticTarget_one`) and the actor loss the negated critic (`actorObjective_one`), at every
  scalar type;
- with two critics, over `ℝ`, the target backs up the `min` of eq. (10) of Fujimoto et al.
  (`criticTarget_two`), less `α log π` with the entropy term, eq. (6) of the second Haarnoja et
  al. paper (`criticTarget_two_some`).

Over `ℝ`, `minimum` is below every critic (`minimum_le`), so for `0 ≤ γ` the clipped target is at
most the target of any one critic (`criticTarget_le`): the clipped double-Q target of Fujimoto et
al., Section 4.2, can underestimate but not overestimate a critic's own target. Without a
termination the entropy term lowers the target by `γ α log π` (`criticTarget_some`) and raises the
actor loss by `α log π` (`actorObjective_some`).

We proved these by hand: the fold of `min` is bounded by its seed and by every value it visits, and
the rest is `discountedBackup_mono` and `ring`.

References:
- Lillicrap et al., "Continuous Control with Deep Reinforcement Learning" (2015), ICLR 2016,
  eq. (5): https://arxiv.org/abs/1509.02971
- Fujimoto et al., "Addressing Function Approximation Error in Actor-Critic Methods" (2018),
  ICML 2018, Section 4.2 and eq. (10): https://arxiv.org/abs/1802.09477
- Haarnoja et al., "Soft Actor-Critic Algorithms and Applications" (2018), arXiv:1812.05905,
  eqs. (6) and (7): https://arxiv.org/abs/1812.05905
-/

@[expose] public section

namespace TorchLean
namespace RL
namespace ValueLearning

open TorchLean.Tensor

/-- A left fold of `min` is at most its initial accumulator. -/
private theorem foldl_min_le_init {ι : Type} (l : List ι) (f : ι → ℝ) (acc : ℝ) :
    l.foldl (fun a i => min a (f i)) acc ≤ acc :=
  List.foldlRecOn (motive := fun a => a ≤ acc) l _ (le_refl acc)
    fun a h i _ => (min_le_left a (f i)).trans h

/-- A left fold of `min` over `l` is at most `f i` for every `i ∈ l`. -/
private theorem foldl_min_le_of_mem {ι : Type} (l : List ι) (f : ι → ℝ) {acc : ℝ} {i : ι}
    (hi : i ∈ l) : l.foldl (fun a j => min a (f j)) acc ≤ f i := by
  induction l generalizing acc with
  | nil => cases hi
  | cons hd tl ih =>
      rw [List.foldl_cons]
      rcases List.mem_cons.1 hi with rfl | hiTail
      · exact (foldl_min_le_init tl f _).trans (min_le_right _ _)
      · exact ih hiTail

/-- With one critic the target is the DDPG backup of that critic. -/
theorem criticTarget_one {α : Type} [Storage α] [Context α] (reward gamma : α)
    (nextCritic : Tensor α [1]) (done : Bool) :
    criticTarget reward gamma nextCritic (done := done) =
      discountedBackup reward gamma (nextCritic.getScalar 0) done := by
  simp [criticTarget, minimum]

/-- With one critic the actor loss is the negated critic. -/
theorem actorObjective_one {α : Type} [Storage α] [Context α] (critic : Tensor α [1]) :
    actorObjective critic = -critic.getScalar 0 := by
  simp [actorObjective, minimum]

/-- Over `ℝ`, `minimum` is the smallest critic: at most every one of them. -/
theorem minimum_le {n : Nat} (critics : Tensor ℝ [n + 1]) (i : Fin (n + 1)) :
    minimum critics ≤ critics.getScalar i := by
  simp only [minimum, Context.minimum_real]
  refine Fin.cases ?_ (fun j => ?_) i
  · exact foldl_min_le_init _ _ _
  · exact foldl_min_le_of_mem (List.finRange n) (fun j => critics.getScalar j.succ)
      (List.mem_finRange j)

/-- With two critics the target backs up their `min`, TD3's clipped double-Q target. -/
theorem criticTarget_two (reward gamma : ℝ) (nextCritics : Tensor ℝ [2]) (done : Bool) :
    criticTarget reward gamma nextCritics (done := done) =
      discountedBackup reward gamma
        (min (nextCritics.getScalar 0) (nextCritics.getScalar 1)) done := by
  simp [criticTarget, minimum, List.finRange_succ, Context.minimum_real]

/-- With two critics and the entropy term the target backs up `min Q'_i - α log π`, the soft
target of SAC. -/
theorem criticTarget_two_some (reward gamma temperature logProb : ℝ)
    (nextCritics : Tensor ℝ [2]) (done : Bool) :
    criticTarget reward gamma nextCritics (some (temperature, logProb)) done =
      discountedBackup reward gamma
        (min (nextCritics.getScalar 0) (nextCritics.getScalar 1) - temperature * logProb)
        done := by
  simp [criticTarget, minimum, List.finRange_succ, Context.minimum_real]

/-- For `0 ≤ γ` the clipped target is at most the target of the one critic `i`, with or without
the entropy term. -/
theorem criticTarget_le {n : Nat} {reward gamma : ℝ} (hγ : 0 ≤ gamma)
    (nextCritics : Tensor ℝ [n + 1]) (entropy : Option (ℝ × ℝ)) (done : Bool)
    (i : Fin (n + 1)) :
    criticTarget reward gamma nextCritics entropy done ≤
      criticTarget reward gamma (Tensor.ofFn fun _ : Fin 1 => nextCritics.getScalar i)
        entropy done := by
  have hsingle : minimum (Tensor.ofFn fun _ : Fin 1 => nextCritics.getScalar i) =
      nextCritics.getScalar i := by
    simp [minimum]
  simp only [criticTarget]
  apply discountedBackup_mono done hγ
  rcases entropy with _ | ⟨temperature, logProb⟩
  · simpa [hsingle] using minimum_le nextCritics i
  · simpa [hsingle] using sub_le_sub_right (minimum_le nextCritics i) (temperature * logProb)

/-- Without a termination, the entropy term lowers the target by `γ α log π`. -/
theorem criticTarget_some {n : Nat} (reward gamma temperature logProb : ℝ)
    (nextCritics : Tensor ℝ [n + 1]) :
    criticTarget reward gamma nextCritics (some (temperature, logProb)) =
      criticTarget reward gamma nextCritics - gamma * (temperature * logProb) := by
  simp only [criticTarget, discountedBackup, Bool.false_eq_true, ↓reduceIte]
  ring

/-- The entropy term adds `α log π` to the actor loss. -/
theorem actorObjective_some {n : Nat} (critics : Tensor ℝ [n + 1]) (temperature logProb : ℝ) :
    actorObjective critics (some (temperature, logProb)) =
      temperature * logProb + actorObjective critics := by
  simp only [actorObjective]
  ring

end ValueLearning
end RL
end TorchLean
