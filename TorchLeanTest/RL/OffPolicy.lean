/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.OffPolicy
public import TorchLean.NN.Subprocess
public import TorchLeanTest.Harness

/-!
# The episode restarts, evaluation starts and saved parameters of `RL.OffPolicy`

`run` checks, on the host:

- `RL.OffPolicy.train` with `reset` restarts episode `k` from `reset k`: on an environment whose
  episodes last one step, an agent that records what it acts on sees the states `0, 10, ..., 50`
  in its six exploring actions after `learningStarts := 0`, and never `env.initialState`.
- With `evaluationStarts`, every evaluation (before training and every third step) acts once from
  each start, noise-free, and the history's `return` is the mean of their returns.
- `onStep` follows each of the six updates, with the step index, and `synchronize` runs between
  each update and its `onStep`.
- An agent made by `RL.OffPolicy.Agent.create` writes a nonempty parameter file with `saveState`,
  and an agent without its own `saveState` refuses to save.
-/

@[expose] public section

namespace TorchLeanTest.RL.OffPolicy
open TorchLean
open TorchLean.RL.OffPolicy

/-- Episodes of one step: the state moves by `100` with reward `1` and the episode ends. The
observation is the state and two zeros. -/
def env : Environment Float 3 1 :=
  { initialState := -1
    observe := fun s => Tensor.ofFlatFn fun i => if i.val == 0 then s else 0
    step := fun s _ => { state := s + 100, reward := 1, terminated := true } }

/-- Run the checks of the module docstring. -/
def run : IO Unit := do
  let acted ← IO.mkRef (#[] : Array (Float × Bool))
  let updates ← IO.mkRef (0 : Nat)
  let events ← IO.mkRef (#[] : Array Char)
  let agent : Agent 3 1 :=
    { act := fun observation explore => do
        acted.modify (·.push (observation.toArray[0]!, explore))
        pure (Tensor.ofFlatFn fun _ => 0)
      update := fun _ => do updates.modify (· + 1); events.modify (·.push 'u')
      temperature := pure 0 }
  let stepped ← IO.mkRef (#[] : Array Nat)
  let config : Config := { Config.td3 with batchSize := 1, learningStarts := 0 }
  let history ← train agent config env (steps := 6) (evaluationEvery := 3)
    (maxEvaluationSteps := 1) (reset := some fun k => k.toFloat * 10)
    (evaluationStarts := [1000, 2000])
    (onStep := fun step _ => do stepped.modify (·.push step); events.modify (·.push 'o'))
    (synchronize := events.modify (·.push 's'))
  let acts ← acted.get
  let exploring := (acts.filter (·.2)).map (·.1)
  let evaluating := (acts.filter (!·.2)).map (·.1)
  Harness.expect s!"OffPolicy.train: exploring actions at {exploring}, expected 0, 10, ..., 50"
    (exploring == #[0, 10, 20, 30, 40, 50])
  Harness.expect s!"OffPolicy.train: evaluation actions at {evaluating}"
    (evaluating == #[1000, 2000, 1000, 2000, 1000, 2000])
  Harness.expect s!"OffPolicy.train: {← updates.get} updates, onStep at {← stepped.get}"
    ((← updates.get) == 6 && (← stepped.get) == #[0, 1, 2, 3, 4, 5])
  let order := String.ofList (← events.get).toList
  Harness.expect s!"OffPolicy.train: update, synchronize, onStep in order: {order}"
    (order == String.join (List.replicate 6 "uso"))
  let returns := (history.series.find? (·.name == "return")).map (·.values)
  Harness.expect s!"OffPolicy.train: returns {repr returns} at {history.steps}"
    (returns == some #[1.0, 1.0, 1.0] && history.steps == #[0, 3, 6])
  Harness.refuses "an agent without saveState" "does not save" (agent.saveState "unused.ckpt")
  let created ← Agent.create { observationWidth := 3, actionWidth := 1, hiddenWidths := [4] }
    { Config.td3 with batchSize := 2 } {}
  let dir := Subprocess.directory "offpolicy_save"
  IO.FS.createDirAll dir
  let path := dir / "initial.ckpt"
  created.saveState path
  let size := (← path.metadata).byteSize
  Harness.expect s!"OffPolicy saveState wrote {size} bytes" (size > 0)
  IO.println "RL.OffPolicy.run: episode restarts, evaluation starts, onStep and saveState hold"

end TorchLeanTest.RL.OffPolicy
