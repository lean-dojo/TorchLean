/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Context.Rational
public import TorchLeanExamples.Models.RL.PPOCartPole
public import TorchLeanTest.Harness

/-!
# CartPole

The Lean CartPole of `TorchLeanExamples.Models.RL.CartPole`, Gymnasium's `CartPole-v1` through
the bridge `scripts/rl/gymnasium_server.py`, and `ppo_cartpole --lean-env`. The checks:

- Over `ℚ`, exactly, one Euler step at the angle with sine `3/5` and cosine `4/5`, pushed right
  from `(1/2, -1/4, 1/8, 1)`, is `(99/200, -4341/65750, 29/200, 25133/26300)`, and from rest it is
  `(0, 8/41, 0, -12/41)`: Gymnasium's formulas evaluated by hand (`temp = 1003/110`,
  `angularAcceleration = -1167/526`, `acceleration = 24193/2630` in the first case).
- On `Float` the same steps are within `1e-15` of the exact ones. The four results come out of
  chains of at most a dozen roundings of intermediates below `10` in magnitude, scaled by
  `tau = 0.02` before the last addition, which bounds the error near `4e-16`; the observed errors
  are below `3e-17`.
- The episode rules: the angle threshold is Gymnasium's `12 * 2 * math.pi / 360`, a step that
  leaves `[-2.4, 2.4]` or tips the pole past it terminates, step `500` is truncated, both flags
  can hold at once, and every step pays `1`. Each start lies in `[-0.05, 0.05)⁴` and differs
  between seeds, and the checked session starts there.
- With `gymnasium` importable (skipped otherwise, fatal under `TORCHLEAN_REQUIRE_INTEROP=1`):
  the handshake rejects a contract with the wrong observation shape or action count; a seeded
  reset repeats; over 120 steps of a fixed action pattern through `CheckedSession.ofGymnasium`,
  the Lean step from each observation matches Gymnasium's next observation within
  `1e-6 · (1 + |x|)`, with equal rewards and flags; action `2` gets an error reply after which the
  server still serves; and the `--out` export of 64 random steps loads under `CartPole.contract`
  through `Boundary.loadRolloutAll` and matches the Lean dynamics the same way. Gymnasium keeps
  the state in binary64 and returns it rounded to binary32, a relative error of `2^-24 ≈ 6e-8`,
  and one step multiplies a perturbation of the state by less than `2`, so the two next
  observations differ by under `2e-7 · (1 + |x|)`.
- From `Random.manualSeed 0`, `PPOCartPole.train` with the shipped hyperparameters on the Lean
  CartPole on `device`, evaluating every 10 updates, raises the mean greedy return over 5 episodes
  of at most 500 steps from below `50` to at least `120` within 250 updates, stopping there.
  `ppo_cartpole --lean-env --eval-every 10` on the CPU goes from `26.8` to `143.6` at update 100;
  its curve is not monotone (`44.4` at update 50 after `64.2` at 40), so the budget leaves room
  for a slower start on CUDA.
-/

@[expose] public section

namespace TorchLeanTest.RL.CartPole
open TorchLean TorchLean.RL
open scoped TorchLean.RationalAlgebraic
open TorchLeanExamples.Models.RL
open TorchLeanTest.Harness (expect refuses)

/-- A rational on `Float`. -/
def toFloat (q : ℚ) : Float := Float.ofInt q.num / q.den.toFloat

/-- The kinematics read off an observation. -/
def kinematicsOf (observation : Tensor Float [4]) : CartPole.Kinematics Float :=
  { position := observation.getScalar 0
    velocity := observation.getScalar 1
    angle := observation.getScalar 2
    angularVelocity := observation.getScalar 3 }

/-- The four variables of `k` in order. -/
def entries (k : CartPole.Kinematics Float) : Array Float :=
  #[k.position, k.velocity, k.angle, k.angularVelocity]

/-- The tilted start of the exact check, `(1/2, -1/4, 1/8, 1)`. -/
def tilted : CartPole.Kinematics ℚ :=
  { position := 1 / 2, velocity := -1 / 4, angle := 1 / 8, angularVelocity := 1 }

/-- The cart and pole at rest. -/
def rest : CartPole.Kinematics ℚ :=
  { position := 0, velocity := 0, angle := 0, angularVelocity := 0 }

/-- Over `ℚ` the two Euler steps are the hand values. -/
def checkExact : IO Unit := do
  let next := CartPole.euler 10 (3 / 5) (4 / 5) tilted
  expect s!"tilted step {repr next}"
    (next == { position := 99 / 200, velocity := -4341 / 65750, angle := 29 / 200,
               angularVelocity := 25133 / 26300 })
  let pushed := CartPole.euler 10 0 1 rest
  expect s!"step from rest {repr pushed}"
    (pushed == { position := 0, velocity := 8 / 41, angle := 0, angularVelocity := -12 / 41 })

/-- The kinematics of `k` on `Float`. -/
def kinematicsToFloat (k : CartPole.Kinematics ℚ) : CartPole.Kinematics Float :=
  { position := toFloat k.position, velocity := toFloat k.velocity, angle := toFloat k.angle,
    angularVelocity := toFloat k.angularVelocity }

/-- On `Float` the two steps are within `1e-15` of the exact ones. -/
def checkRoundoff : IO Unit := do
  let cases : Array (Float × Float × CartPole.Kinematics ℚ × ℚ × ℚ) :=
    #[(0.6, 0.8, tilted, 3 / 5, 4 / 5), (0, 1, rest, 0, 1)]
  for (sin, cos, start, sinQ, cosQ) in cases do
    let computed := entries (CartPole.euler 10 sin cos (kinematicsToFloat start))
    let exact := entries (kinematicsToFloat (CartPole.euler 10 sinQ cosQ start))
    for i in [0:4] do
      expect s!"Float step, variable {i}: {computed[i]!} vs {exact[i]!}"
        (Float.abs (computed[i]! - exact[i]!) ≤ 1e-15)

/-- The state at `k` after `steps` steps. -/
def stateAt (k : CartPole.Kinematics ℚ) (steps : Nat := 0) : CartPole.State :=
  { kinematics := kinematicsToFloat k, steps }

/-- Termination, truncation, reward and starts. -/
def checkRules : IO Unit := do
  expect s!"angle threshold {CartPole.angleThreshold}"
    (CartPole.angleThreshold == 0.20943951023931953)
  let upright := CartPole.step (stateAt rest) 1
  expect "a step from rest continues"
    (!upright.terminated && !upright.truncated && upright.reward == 1)
  expect s!"a step from rest pushes right: {repr upright.state.kinematics}"
    (Float.abs (upright.state.kinematics.velocity - toFloat (8 / 41)) ≤ 1e-15 &&
      upright.state.steps == 1)
  let offTrack := CartPole.step (stateAt { rest with position := 12 / 5, velocity := 1 }) 1
  expect "leaving the track terminates" (offTrack.terminated && offTrack.reward == 1)
  let leftOff := CartPole.step (stateAt { rest with position := -12 / 5, velocity := -1 }) 0
  expect "leaving the track on the left terminates" leftOff.terminated
  let tipped := CartPole.step (stateAt { rest with angle := 1 / 5, angularVelocity := 1 }) 1
  expect "tipping past 12° terminates" tipped.terminated
  let leaning := CartPole.step (stateAt { rest with angle := 1 / 5 }) 0
  expect "a lean inside 12° continues" (!leaning.terminated)
  let last := CartPole.step (stateAt rest 499) 0
  expect "step 500 is truncated" (last.truncated && !last.terminated && last.reward == 1)
  let before := CartPole.step (stateAt rest 498) 0
  expect "step 499 is not truncated" (!before.truncated)
  let both := CartPole.step (stateAt { rest with angle := 1 / 5, angularVelocity := 1 } 499) 1
  expect "a step can terminate and be truncated" (both.terminated && both.truncated)
  for seed in [0:20] do
    let start := entries (CartPole.initialState seed).kinematics
    expect s!"start of seed {seed} in [-0.05, 0.05): {start}"
      (start.all fun x => -0.05 ≤ x && x < 0.05)
    expect s!"starts of seeds {seed} and {seed + 1} differ"
      (!((CartPole.initialState seed).kinematics ==
        (CartPole.initialState (seed + 1)).kinematics))
  let session := CartPole.session 3 true
  let first ← session.start
  expect "the session starts at the start of its seed"
    (entries (kinematicsOf (session.observe first)) ==
      entries (CartPole.initialState 3).kinematics)

/-- Whether `computed` is within `1e-6 · (1 + |x|)` of Gymnasium's `x`, entry by entry. -/
def isCloseToGymnasium (computed gymnasium : Tensor Float [4]) : Bool :=
  (List.finRange 4).all fun i =>
    Float.abs (computed.getScalar i - gymnasium.getScalar i) ≤
      1e-6 * (1 + Float.abs (gymnasium.getScalar i))

/-- The Lean step from the observation `observation`, `steps` steps into the episode, matches the
transition `transition` of Gymnasium. -/
def matchesGymnasium (label : String) (steps : Nat)
    (transition : ObservedTransition (Tensor Float [4]) (Fin 2) Float) : IO Unit := do
  let lean := CartPole.step
    { kinematics := kinematicsOf transition.observation, steps } transition.action
  let nextObservation := CartPole.observe lean.state
  expect
    s!"{label}: next observation {nextObservation.toArray} vs {transition.nextObservation.toArray}"
    (isCloseToGymnasium nextObservation transition.nextObservation)
  expect s!"{label}: reward {transition.reward}" (transition.reward == lean.reward)
  expect s!"{label}: flags {transition.terminated} {transition.truncated}"
    (transition.terminated == lean.terminated && transition.truncated == lean.truncated)

/-- The bridge against Gymnasium: handshake, seeded resets, the step-by-step comparison, an error
reply, close, and the `--out` export. -/
def checkGymnasium : IO Unit := do
  let python ← Subprocess.command "TORCHLEAN_PYTHON" "python3"
  let available ← Subprocess.pythonCanImport #["gymnasium"] python
  unless ← Harness.checkInteropDependency "gymnasium" available do
    IO.println "  cartpole: Gymnasium cross-check skipped (gymnasium is unavailable)"
    return
  let script := PPOCartPole.gymServerScript
  refuses "handshake with observation shape [3]" "obs_shape" do
    let gym ← Gymnasium.Client.spawn script PPOCartPole.envId ({} : Boundary.Contract [3] 2)
    gym.close
  refuses "handshake with 3 actions" "n_actions" do
    let gym ← Gymnasium.Client.spawn script PPOCartPole.envId ({} : Boundary.Contract [4] 3)
    gym.close
  let gym ← Gymnasium.Client.spawn script PPOCartPole.envId CartPole.contract
  try
    let first ← gym.reset (seed? := some 7)
    let again ← gym.reset (seed? := some 7)
    let other ← gym.reset (seed? := some 8)
    expect "a seeded reset repeats" (first.toArray == again.toArray)
    expect "seeds 7 and 8 start apart" (first.toArray != other.toArray)
    let session := CheckedSession.ofGymnasium gym (seed? := some 7) (resetOnDone := true)
    let mut state ← session.start
    expect "the session starts at the seeded reset"
      ((session.observe state).toArray == first.toArray)
    let mut steps := 0
    let mut episodes := 0
    for t in [0:120] do
      let action : Fin 2 := ⟨(t / 3 + t / 7) % 2, Nat.mod_lt _ (by decide)⟩
      let (transition, next) ← session.step state action
      matchesGymnasium s!"bridge step {t}" steps transition.toObservedTransition
      if transition.terminated || transition.truncated then
        steps := 0
        episodes := episodes + 1
      else
        steps := steps + 1
      state := next
    expect s!"the 120 bridge steps end {episodes} episodes" (episodes ≥ 2)
    refuses "action 2" "action must lie in" (gym.step 2)
    discard <| gym.reset (seed? := some 7)
    let (_, reward, _, _) ← gym.step 0
    expect "the server serves after an error reply" (reward == 1)
  finally
    gym.close
  let directory := Subprocess.directory "cartpole_check"
  IO.FS.createDirAll directory
  let path := directory / "rollout.json"
  discard <| Subprocess.run "Gymnasium --out export" python
    #[script, "--env-id", PPOCartPole.envId, "--out", path.toString, "--steps", "64",
      "--seed", "0"]
  let transitions ← Boundary.loadRolloutAll path.toString CartPole.contract
  expect s!"the export has {transitions.size} transitions" (transitions.size == 64)
  let mut steps := 0
  let mut i := 0
  for entry in transitions do
    match entry with
    | .error message => throw <| IO.userError s!"cartpole: exported transition {i}: {message}"
    | .ok transition =>
        matchesGymnasium s!"exported transition {i}" steps transition.toObservedTransition
        steps := if transition.terminated || transition.truncated then 0 else steps + 1
    i := i + 1

/-- Within 250 updates, `PPOCartPole.train` on the Lean CartPole on `device` from
`Random.manualSeed 0` lifts the mean greedy return from below `50` to at least `120`. -/
def checkLearns (device : Backend.Device) : IO Unit := do
  Random.manualSeed 0
  let agent ← PPOCartPole.buildAgent { backend := .maintained device }
  let curve ← PPOCartPole.train agent CartPole.session 0 250 10 5 500 (target := 120)
    (verbose := false)
  let returns := curve.values "avg_return"
  let before := returns[0]!
  let after := returns.back!
  expect s!"greedy return before training {before} on {device.cliName}" (before < 50)
  expect s!"greedy return {after} after {curve.steps.back!} updates on {device.cliName}"
    (after ≥ 120)

/-- The checks that do not train. -/
def runEnvironment : IO Unit := do
  checkExact
  checkRoundoff
  checkRules
  checkGymnasium

/-- Run the CartPole checks, training on `device`. -/
def run (device : Backend.Device) : IO Unit := do
  if device == .cpu then
    runEnvironment
  checkLearns device
  IO.println s!"  cartpole ({device.cliName}): passed"

end TorchLeanTest.RL.CartPole
