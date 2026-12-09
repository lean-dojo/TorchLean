/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.Environment
public import TorchLean.Tensor.Reduce

/-!
# RL Trust Boundary (External Rollouts)

TorchLean's RL update rules (Bellman backups, returns and GAE, PPO objectives) are Lean definitions,
so they can be reasoned about and proved correct inside Lean. Experience collected from an external
environment such as Python Gymnasium crosses a trust boundary. TorchLean does not, and in general
cannot, prove that the environment satisfies Markov, measurability or boundedness assumptions, or
that its runtime returns numerically well-behaved floating-point values.

TorchLean instead states a strict contract for externally provided rollouts (`Contract`), with a
checker that turns those assumptions into checked preconditions. A transition that passes the check
is a `CheckedTransition c`: a `TorchLean.RL.ObservedTransition`, the type `TorchLean.RL.Env.rollout`
produces for Lean-native environments, with the proof `holds` that it meets the contract `c`.
Downstream training code reads one transition type from both sources, and proofs about it can use
the contract.

We wrote the contract by hand from the `(observation, reward, terminated, truncated, info)` tuple
of Gymnasium's `Env.step`, leaving out `info`. `requireExclusiveDoneFlags` is off by default
because Gymnasium's `TimeLimit` wrapper sets `truncated` at the step limit whatever `terminated`
says, so an episode that terminates on its last allowed step reports both flags. A range check
rejects a NaN even with the matching finiteness check off, since every comparison with NaN is
false.

## References

- Gymnasium API (`reset`/`step`, `terminated` vs `truncated`): https://gymnasium.farama.org/
- Towers et al., "Gymnasium: A Standard Interface for Reinforcement Learning Environments" (2024),
  NeurIPS Datasets and Benchmarks 2025, arXiv:2407.17032, Section 4.2 and eqs. (1) and (2) in
  arXiv v4: https://arxiv.org/abs/2407.17032
- Gymnasium v1.0.0, `TimeLimit.step` in `gymnasium/wrappers/common.py`:
  https://raw.githubusercontent.com/Farama-Foundation/Gymnasium/v1.0.0/gymnasium/wrappers/common.py
- Brockman et al., "OpenAI Gym" (2016), arXiv:1606.01540, background on the env interface:
  https://arxiv.org/abs/1606.01540
- Meyer, *Object-Oriented Software Construction* (2nd ed., Prentice Hall, 1997): "Design by
  Contract" as a general specification pattern at software boundaries.
- Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., MIT Press, 2018),
  Sections 3.3 and 3.4, on episodes and the absorbing terminal state:
  http://incompleteideas.net/book/the-book-2nd.html
- Schulman et al., "Proximal Policy Optimization Algorithms" (2017):
  https://arxiv.org/abs/1707.06347
-/

@[expose] public section

namespace TorchLean
namespace RL
namespace Boundary

open TorchLean.Tensor

/-!
## Contract for external discrete-action rollouts

The contract leaves the environment dynamics unverified. It checks the syntactic and numeric
properties that can be validated locally and fails fast with a clear error.
-/

/-- Contract for validating externally provided Gym-style transitions. -/
structure Contract (observationShape : Shape) (nActions : Nat) where
  /-- Check that observations contain no NaNs/Infs. -/
  checkObservationFinite : Bool := true
  /-- Check that rewards contain no NaNs/Infs. -/
  checkRewardFinite : Bool := true
  /-- Optional observation range check `[lo, hi]`. -/
  observationRange? : Option (Float × Float) := none
  /-- Optional reward range check `[lo, hi]`. -/
  rewardRange? : Option (Float × Float) := none
  /-- Optional strictness: reject steps with both `terminated=true` and `truncated=true`. -/
  requireExclusiveDoneFlags : Bool := false
  deriving Repr

/-!
## Checkers
-/

/-- Convert a raw action index into `Fin nActions` with a range check. -/
def checkAction (nActions : Nat) (action : Nat) : Except String (Fin nActions) :=
  if h : action < nActions then
    .ok ⟨action, h⟩
  else
    .error s!"RL boundary: action out of range: {action} (nActions={nActions})."

/--
Validate one observation tensor against the observation-related part of a `Contract`.

`checkTransitionFin` runs it on both observations of a transition, and the Gymnasium client runs it
on every `reset` observation.
-/
def checkObservation {observationShape : Shape} {nActions : Nat}
    (c : Contract observationShape nActions)
    (field : String := "observation")
    (obs : Tensor Float observationShape) :
    Except String Unit := do
  if c.checkObservationFinite then
    unless obs.all Context.isFinite do
      throw s!"RL boundary: expected finite {field} tensor (no NaNs/Infs)."
  match c.observationRange? with
  | none => pure ()
  | some (lo, hi) =>
      unless obs.all (fun x => lo ≤ x && x ≤ hi) do
        throw s!"RL boundary: {field} tensor out of range: expected all entries in [{lo}, {hi}]."

/-- Validate one reward against the reward-related part of a `Contract`. -/
def checkReward {observationShape : Shape} {nActions : Nat}
    (c : Contract observationShape nActions)
    (reward : Float) :
    Except String Unit := do
  if c.checkRewardFinite then
    Context.requireWithin "RL boundary: reward" none none reward
  match c.rewardRange? with
  | none => pure ()
  | some (lo, hi) => Context.requireWithin "RL boundary: reward" (some lo) (some hi) reward

/-- Validate the Gymnasium-style done flags against a `Contract`. -/
def checkDoneFlags {observationShape : Shape} {nActions : Nat}
    (c : Contract observationShape nActions)
    (terminated truncated : Bool) :
    Except String Unit := do
  if c.requireExclusiveDoneFlags && terminated && truncated then
    throw ("RL boundary: both `terminated` and `truncated` are true "
      ++ "(contract requires exclusivity).")

/-!
## Proposition-level contract

The checkers above run as programs and return `Except String ...` with runtime error messages. For
formal reasoning, `ObservationHolds`, `RewardHolds`, `DoneFlagsHolds` and `ContractHolds` state the
same conditions as propositions, and each `_sound` lemma below turns a successful check into its
proposition. `checkTransitionFin` returns their conjunction with the transition, as a
`CheckedTransition`.
-/

section PropContract

variable {observationShape : Shape} {nActions : Nat}

/--
Proposition-level version of the observation checks performed by `checkObservation`.

It covers the finiteness and range conditions on the tensor itself. The environment dynamics are
outside the contract.
-/
def ObservationHolds (c : Contract observationShape nActions)
    (obs : Tensor Float observationShape) : Prop :=
  (c.checkObservationFinite = true → obs.all Context.isFinite = true) ∧
    match c.observationRange? with
    | none => True
    | some (lo, hi) => obs.all (fun x => lo ≤ x && x ≤ hi) = true

/--
Proposition-level version of the reward checks performed by `checkReward`.
-/
def RewardHolds (c : Contract observationShape nActions) (reward : Float) : Prop :=
  (c.checkRewardFinite = true → Context.isFinite reward = true) ∧
    match c.rewardRange? with
    | none => True
    | some (lo, hi) => lo ≤ reward ∧ reward ≤ hi

/--
Proposition-level version of the done-flag check performed by `checkDoneFlags`.

`terminated` and `truncated` follow Gymnasium's API: `terminated` means the environment reached a
terminal state, while `truncated` marks an external truncation such as a time limit. See the
Gymnasium `Env.step` documentation:
- https://gymnasium.farama.org/api/env/#gymnasium.Env.step
-/
def DoneFlagsHolds (c : Contract observationShape nActions) (terminated truncated : Bool) : Prop :=
  c.requireExclusiveDoneFlags = true → ¬ (terminated = true ∧ truncated = true)

/--
`ContractHolds c t` states that the transition `t` meets the contract `c`: its done flags, its
reward and both of its observations satisfy the corresponding `Holds` predicates.
-/
structure ContractHolds (c : Contract observationShape nActions)
    (t : RL.ObservedTransition (Tensor Float observationShape) (Fin nActions) Float) : Prop where
  /-- The done flags meet the contract. -/
  doneFlags : DoneFlagsHolds c t.terminated t.truncated
  /-- The reward meets the contract. -/
  reward : RewardHolds c t.reward
  /-- The observation before the step meets the contract. -/
  observation : ObservationHolds c t.observation
  /-- The observation after the step meets the contract. -/
  nextObservation : ObservationHolds c t.nextObservation

end PropContract

/--
A transition of a discrete-action rollout that passed the contract `c`, with the proof `holds`.

`checkTransitionFin` and `checkTransition` build it, and a checked session (`RL.CheckedSession`)
returns it from every step. Code that does not need the proof reads the fields directly or takes
the `toObservedTransition`.
-/
structure CheckedTransition {observationShape : Shape} {nActions : Nat}
    (c : Contract observationShape nActions) extends
    RL.ObservedTransition (Tensor Float observationShape) (Fin nActions) Float where
  /-- The transition meets the contract. -/
  holds : ContractHolds c toObservedTransition

/-!
## Bridge lemmas: executable checks -> Prop contract

We proved them by hand by unfolding the checkers.
-/

/-- If the executable checker `checkDoneFlags` succeeds, then the Prop-level done-flag contract
holds. -/
theorem checkDoneFlags_sound {observationShape : Shape} {nActions : Nat}
    (c : Contract observationShape nActions) (terminated truncated : Bool)
    (h : checkDoneFlags c terminated truncated = .ok ()) :
    DoneFlagsHolds c terminated truncated := by
  intro hReq hBoth
  -- Under these hypotheses, the boolean guard in `checkDoneFlags` is true, so the checker
  -- cannot be `.ok ()`.
  have hNe : checkDoneFlags c terminated truncated ≠ .ok () := by
    simp [checkDoneFlags, hReq, hBoth.1, hBoth.2]
  exact hNe h

/-- If the executable checker `checkObservation` succeeds, then the Prop-level observation
contract holds. -/
theorem checkObservation_sound {observationShape : Shape} {nActions : Nat}
    (c : Contract observationShape nActions) (field : String) (obs : Tensor Float observationShape)
    (h : checkObservation c (field := field) (obs := obs) = .ok ()) :
    ObservationHolds c obs := by
  constructor
  · intro hFiniteSwitch
    cases hFinite : obs.all Context.isFinite with
    | false =>
        simp [checkObservation, hFiniteSwitch, hFinite] at h
        cases h
    | true => rfl
  · cases hRange : c.observationRange? with
    | none => trivial
    | some lohi =>
        obtain ⟨lo, hi⟩ := lohi
        cases hIn : obs.all (fun x => lo ≤ x && x ≤ hi) with
        | true => exact hIn
        | false =>
            cases hCF : c.checkObservationFinite
            · simp [checkObservation, hCF, hRange, hIn] at h
            · cases hFinite : obs.all Context.isFinite
              · simp [checkObservation, hCF, hFinite] at h
                cases h
              · simp [checkObservation, hCF, hFinite, hRange, hIn] at h

/-- If the executable checker `checkReward` succeeds, then the Prop-level reward contract holds. -/
theorem checkReward_sound {observationShape : Shape} {nActions : Nat}
    (c : Contract observationShape nActions) (reward : Float)
    (h : checkReward c reward = .ok ()) :
    RewardHolds c reward := by
  constructor
  · intro hFiniteSwitch
    cases hFinite : Context.requireWithin "RL boundary: reward" none none reward with
    | error e =>
        simp [checkReward, hFiniteSwitch, hFinite] at h
        cases h
    | ok u => simpa using Context.requireWithin_eq_ok_iff.mp hFinite
  · cases hRange : c.rewardRange? with
    | none => trivial
    | some lohi =>
        obtain ⟨lo, hi⟩ := lohi
        show lo ≤ reward ∧ reward ≤ hi
        cases hIn : Context.requireWithin "RL boundary: reward" (some lo) (some hi) reward with
        | ok u => simpa using Context.requireWithin_eq_ok_iff.mp hIn
        | error e =>
            cases hCF : c.checkRewardFinite <;>
              cases hFinite : Context.requireWithin "RL boundary: reward" none none reward <;>
              simp [checkReward, hCF, hFinite, hRange, hIn] at h <;> cases h

/--
Validate a transition whose action is already a `Fin nActions`, skipping the action range check,
and return it with the proof that it meets `c`.

The done flags, the reward, `observation` and `nextObservation` are checked in that order, and the
first failure is the error returned.
-/
def checkTransitionFin {observationShape : Shape} {nActions : Nat}
    (c : Contract observationShape nActions)
    (observation nextObservation : Tensor Float observationShape)
    (action : Fin nActions)
    (reward : Float)
    (terminated truncated : Bool) :
    Except String (CheckedTransition c) :=
  match hDone : checkDoneFlags c terminated truncated with
  | .error e => .error e
  | .ok () =>
    match hReward : checkReward c reward with
    | .error e => .error e
    | .ok () =>
      match hObservation : checkObservation c "observation" observation with
      | .error e => .error e
      | .ok () =>
        match hNext : checkObservation c "nextObservation" nextObservation with
        | .error e => .error e
        | .ok () =>
          .ok
            { observation, action, reward, nextObservation, terminated, truncated
              holds :=
                { doneFlags := checkDoneFlags_sound c terminated truncated hDone
                  reward := checkReward_sound c reward hReward
                  observation := checkObservation_sound c _ observation hObservation
                  nextObservation := checkObservation_sound c _ nextObservation hNext } }

/-- A transition passes `checkTransitionFin` unchanged, so the `holds` of the result is the
contract for the values given. -/
theorem checkTransitionFin_toObservedTransition {observationShape : Shape} {nActions : Nat}
    {c : Contract observationShape nActions}
    {observation nextObservation : Tensor Float observationShape} {action : Fin nActions}
    {reward : Float} {terminated truncated : Bool} {t : CheckedTransition c}
    (h : checkTransitionFin c observation nextObservation action reward terminated truncated =
      .ok t) :
    t.toObservedTransition =
      { observation, action, reward, nextObservation, terminated, truncated } := by
  unfold checkTransitionFin at h
  repeat' split at h
  all_goals cases h
  rfl

/--
One checked environment step: run `step`, validate its transition against `c` with
`checkTransitionFin`, taking the observation before the step, and replace the next state by
`reset` of it when `resetOnDone` is set and the transition ends its episode
(`EpisodeBoundary.isDone`).
-/
def stepChecked {State : Type} {observationShape : Shape} {nActions : Nat}
    (c : Contract observationShape nActions)
    (observe : State → Tensor Float observationShape)
    (step : State → Fin nActions → IO (Tensor Float observationShape × Float × Bool × Bool × State))
    (reset : State → IO State) (resetOnDone : Bool)
    (state : State) (action : Fin nActions) : IO (CheckedTransition c × State) := do
  let (nextObservation, reward, terminated, truncated, next) ← step state action
  let checked ← IO.ofExcept
    (checkTransitionFin c (observe state) nextObservation action reward terminated truncated)
  let next ← if resetOnDone && checked.isDone then reset next else pure next
  pure (checked, next)

/-- Validate one observed transition with a raw `Nat` action against a `Contract`: `checkAction`
range-checks the action, then `checkTransitionFin` checks the rest. -/
def checkTransition {observationShape : Shape} {nActions : Nat}
    (c : Contract observationShape nActions)
    (observation nextObservation : Tensor Float observationShape)
    (action : Nat)
    (reward : Float)
    (terminated truncated : Bool) :
    Except String (CheckedTransition c) := do
  let action ← checkAction nActions action
  checkTransitionFin c observation nextObservation action reward terminated truncated

end Boundary
end RL
end TorchLean
