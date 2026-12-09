/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.Gymnasium.Session

/-!
# Checked RL Sessions (Unified Runtime Interface)

Experience comes from two kinds of source: external samplers such as Python Gymnasium
(`TorchLean.NN.RL.Gymnasium.Session`), and Lean-native environments (`RL.Env`), whose dynamics are
Lean definitions that proofs can reason about. `CheckedSession` is one interface over both. A
session has a state type `State`, exposes the current observation, and steps with a `Fin nActions`
action to a fully observed `RL.Boundary.CheckedTransition` of the session's contract, which carries
the proof that it meets the contract. Rollout and collection code (PPO, DQN-style collection)
written against it runs unchanged on either source.

References:
- Gymnasium API reference (reset/step, `terminated` vs `truncated`): https://gymnasium.farama.org/
- Trust-boundary contract: `TorchLean.NN.RL.Boundary`.
-/

@[expose] public section

namespace TorchLean
namespace RL

open TorchLean.Tensor

/-!
## Checked session interface
-/

/--
A stateful environment session whose steps return fully observed transitions checked against
`contract`.

Each transition carries the proof that it meets `contract`. By convention `step s a` uses
`observe s` as the transition's `observation`; the fields carry no proof of that.
-/
structure CheckedSession (observationShape : Shape) (nActions : Nat) where
  /-- Session state type. -/
  State : Type
  /-- The contract every step checks. -/
  contract : Boundary.Contract observationShape nActions
  /-- Initialize a fresh session (typically a reset). -/
  start : IO State
  /-- Read the current observation (before taking an action). -/
  observe : State → Tensor Float observationShape
  /-- Take one action and return the checked transition with the next session state. -/
  step : State → Fin nActions → IO (Boundary.CheckedTransition contract × State)

namespace CheckedSession

/-!
## Constructors
-/

/--
A `CheckedSession` over an external Gymnasium client, backed by `RL.Gymnasium.Session`.

The session's state is the previous observation, so each step yields a fully observed transition,
and every step goes through `gym`, checked against its contract. `seed?` seeds the reset of every
`start`, and the resets after `done` send no seed. With `resetOnDone` (the default), a step
that ends an episode resets the environment.
-/
def ofGymnasium {observationShape : Shape} {nActions : Nat}
    (gym : Gymnasium.Client observationShape nActions)
    (seed? : Option Nat := none)
    (resetOnDone : Bool := true) :
    CheckedSession observationShape nActions :=
  { State := Tensor Float observationShape
    contract := gym.contract
    start := Gymnasium.Session.observation <$> Gymnasium.Session.start gym (seed? := seed?)
    observe := id
    step := fun observation a => do
      let (checked, next) ←
        Gymnasium.Session.stepChecked { client := gym, observation } a (resetOnDone := resetOnDone)
      pure (checked, next.observation) }

/--
A `CheckedSession` over a pure Lean-native environment (`RL.Env`).

The dynamics are Lean code, but every step goes through the same contract checker as an
external rollout, so training consumes the same `RL.ObservedTransition` data from both
kinds of environment. A reset on `done` returns to `env.initialState`.
-/
def ofEnv {State : Type} {observationShape : Shape} {nActions : Nat}
    (env : RL.Env State (Fin nActions) (Tensor Float observationShape) Float)
    (contract : Boundary.Contract observationShape nActions)
    (resetOnDone : Bool := true) :
    CheckedSession observationShape nActions :=
  { State := State
    contract := contract
    start := pure env.initialState
    observe := env.observe
    step :=
      Boundary.stepChecked contract env.observe
        (fun st a =>
          let out := env.step st a
          pure (env.observe out.state, out.reward, out.terminated, out.truncated, out.state))
        (fun _ => pure env.initialState) resetOnDone }

end CheckedSession

end RL
end TorchLean
