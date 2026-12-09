/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.Session
public import TorchLean.Tensor.Literal
public import TorchLean.Tensor.Random

/-!
# CartPole in Lean

The cart-pole of Barto, Sutton and Anderson with the constants, the operation order and the
episode rules of Gymnasium's `CartPole-v1`, as an `RL.Env`. A pole of half-length `0.5` and mass
`0.1` is hinged on a cart of mass `1`; each step pushes the cart with a force of `10` to the left
(action `0`) or to the right (action `1`) and integrates the equations of motion with one Euler
step of `0.02` s. Every step pays `1`, the one that ends the episode included. The episode
terminates once the cart leaves `[-2.4, 2.4]` or the pole leans more than `12°`, and is truncated
after `500` steps, as Gymnasium's `TimeLimit` does; a step can be both.

`euler` is the integration step for any scalar, given the sine and cosine of the angle, so
`TorchLeanTest.RL.CartPole` checks it exactly over `ℚ` at a Pythagorean angle; `step` runs it on
`Float` with `Float.sin` and `Float.cos`. The observation is the four state variables in binary64,
where Gymnasium returns them rounded to binary32. Gymnasium draws the start from its own NumPy
generator, `initialState` from `Random.uniform`, both uniform on `[-0.05, 0.05)` in each variable,
so a seed gives different starts in the two environments.

References:
- Barto, Sutton and Anderson, "Neuronlike adaptive elements that can solve difficult learning
  control problems" (1983), IEEE Transactions on Systems, Man, and Cybernetics 13(5):
  https://doi.org/10.1109/TSMC.1983.6313077
- Florian, "Correct equations for the dynamics of the cart-pole system" (2007):
  https://coneural.org/florian/papers/05_cart_pole.pdf
- Gymnasium `CartPole-v1`: https://gymnasium.farama.org/environments/classic_control/cart_pole/
-/

@[expose] public section

namespace TorchLeanExamples.Models.RL.CartPole
open TorchLean TorchLean.RL

/-- The cart position and velocity and the pole angle and angular velocity, in Gymnasium's
order. -/
structure Kinematics (α : Type) where
  /-- The cart position. -/
  position : α
  /-- The cart velocity. -/
  velocity : α
  /-- The pole angle from the vertical, in radians. -/
  angle : α
  /-- The pole angular velocity. -/
  angularVelocity : α
deriving Repr, Inhabited, BEq

section Dynamics

variable {α : Type} [Context α]

/-- Gravity, `9.8`. -/
def gravity : α := ((49 / 5 : ℚ) : α)

/-- The mass of the cart, `1`. -/
def cartMass : α := 1

/-- The mass of the pole, `0.1`. -/
def poleMass : α := ((1 / 10 : ℚ) : α)

/-- The mass of cart and pole, `poleMass + cartMass` rounded as Gymnasium rounds it. -/
def totalMass : α := poleMass + cartMass

/-- Half the length of the pole, `0.5`. -/
def halfLength : α := ((1 / 2 : ℚ) : α)

/-- `poleMass * halfLength`. -/
def poleMassLength : α := poleMass * halfLength

/-- The magnitude of the force of a push, `10`. -/
def forceMagnitude : α := 10

/-- The time step, `0.02`. -/
def tau : α := ((1 / 50 : ℚ) : α)

/-- One Euler step under the horizontal force `force`, given `sin` and `cos` of the angle:

`temp = (force + poleMassLength · ω² · sin) / totalMass`,
`angularAcceleration = (gravity · sin - cos · temp) / (halfLength · (4/3 - poleMass · cos² /
totalMass))`, `acceleration = temp - poleMassLength · angularAcceleration · cos / totalMass`,

after which each variable advances by `tau` times its derivative at the start of the step. The
operations are those of Gymnasium's `CartPoleEnv.step`, in its order. -/
def euler (force sin cos : α) (state : Kinematics α) : Kinematics α :=
  let temp :=
    (force + poleMassLength * (state.angularVelocity * state.angularVelocity) * sin) / totalMass
  let angularAcceleration :=
    (gravity * sin - cos * temp) /
      (halfLength * (((4 / 3 : ℚ) : α) - poleMass * (cos * cos) / totalMass))
  let acceleration := temp - poleMassLength * angularAcceleration * cos / totalMass
  { position := state.position + tau * state.velocity
    velocity := state.velocity + tau * acceleration
    angle := state.angle + tau * state.angularVelocity
    angularVelocity := state.angularVelocity + tau * angularAcceleration }

end Dynamics

/-- The cart leaves the track at `|position| > 2.4`. -/
def positionThreshold : Float := 2.4

/-- The pole falls at `|angle| > 12°`, computed as Gymnasium's `12 * 2 * math.pi / 360`. -/
def angleThreshold : Float := 12 * 2 * 3.141592653589793 / 360

/-- Gymnasium's `TimeLimit` for `CartPole-v1`: an episode is truncated at step `500`. -/
def maxEpisodeSteps : Nat := 500

/-- The kinematics and the steps taken in the episode. -/
structure State where
  /-- Cart and pole. -/
  kinematics : Kinematics Float
  /-- Steps since the start of the episode. -/
  steps : Nat := 0
deriving Repr, Inhabited

/-- The observation: position, velocity, angle and angular velocity. -/
def observe (state : State) : Tensor Float [4] :=
  let k := state.kinematics
  [k.position, k.velocity, k.angle, k.angularVelocity]

/-- Whether the cart has left the track or the pole has fallen. -/
def fallen (k : Kinematics Float) : Bool :=
  k.position < -positionThreshold || k.position > positionThreshold ||
    k.angle < -angleThreshold || k.angle > angleThreshold

/-- Push left (`0`) or right (`1`) for one step; the reward is `1`. -/
def step (state : State) (action : Fin 2) : StepResult State Float :=
  let force : Float := if action = 1 then forceMagnitude else -forceMagnitude
  let angle := state.kinematics.angle
  let kinematics := euler force (Float.sin angle) (Float.cos angle) state.kinematics
  let steps := state.steps + 1
  { state := { kinematics, steps }
    reward := 1
    terminated := fallen kinematics
    truncated := decide (maxEpisodeSteps ≤ steps) }

/-- The start of seed `seed`: each variable `u / 10 - 1 / 20` for the draws `u ∈ [0, 1)` of
`Random.uniform (Random.keyOf seed 0)`. -/
def initialState (seed : Nat) : State :=
  let u : Tensor Float [4] := Random.uniform (Random.keyOf seed 0)
  let v (i : Fin 4) : Float := u.getScalar i / 10 - 1 / 20
  { kinematics := { position := v 0, velocity := v 1, angle := v 2, angularVelocity := v 3 } }

/-- CartPole from the start of seed `seed`. -/
def env (seed : Nat) : Env State (Fin 2) (Tensor Float [4]) Float :=
  { initialState := initialState seed, observe, step }

/-- The check on every transition, of Lean's CartPole or Gymnasium's: finite observations and
rewards, with no range, since the velocities are unbounded, and both done flags allowed at once,
since the step that reaches the time limit can also end the episode. -/
def contract : Boundary.Contract [4] 2 :=
  { checkObservationFinite := true
    checkRewardFinite := true
    observationRange? := none
    rewardRange? := none
    requireExclusiveDoneFlags := false }

/-- The checked session on `env seed`; with `resetOnDone` an ended episode restarts from the same
start. -/
def session (seed : Nat) (resetOnDone : Bool) : CheckedSession [4] 2 :=
  CheckedSession.ofEnv (env seed) contract resetOnDone

end TorchLeanExamples.Models.RL.CartPole
