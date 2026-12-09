/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.Boundary
public import TorchLean.NN.Json

/-!
# RL Trust Boundary JSON Loader

The JSON side of the RL trust boundary reads a small rollout schema that is easy to write from
Python and validates each transition against the contract in
`TorchLean.NN.RL.Boundary`.

Proof files need the contract and checker semantics but not the parser, so the loader has its own
module. Runtime bridges import it when they load external rollouts.
-/

@[expose] public section

namespace TorchLean
namespace RL
namespace Boundary

open TorchLean.Tensor
open Lean
open Lean.Json

/-!
## JSON loading

The schema is small and easy to emit from Python:

```json
{
  "transitions": [
    {
      "obs": <nested arrays matching observationShape>,
      "action": <nat>,
      "reward": <float>,
      "terminated": <bool>,
      "truncated": <bool>,
      "next_obs": <nested arrays matching observationShape>
    },
    ...
  ]
}
```

The schema is one supported integration path. It is plain JSON, so a rollout file can be diffed
and validated outside Lean.

We wrote the schema by hand around the values of Gymnasium's `Env.step`
(https://gymnasium.farama.org/api/env/), minus `info`, and `scripts/rl/gymnasium_server.py`
emits it with `allow_nan=False` and zero-based actions. `reward` must be a JSON number. The action
and the counts of the Gymnasium client are read under `naturalPolicy`, so `1.00` and `1e3` read as
1 and 1000, and `1.5` is refused, as are `2^53 + 1` and `2^64 - 1`, which binary64 rounds, cases
that `TorchLeanTest.Interop.RL.checkNatPolicies` runs.
-/

/-!
### Tensor parser

The trust-boundary loader and runtime bridges such as the Gymnasium subprocess client read
naturals, Booleans and floats through `Json` and tensors through `tensorOfJson`. It returns
`Except String ...` for pure loaders, and `IO` code lifts the result with `IO.ofExcept`.
-/

/-- The naturals of the rollout schema: those below `2 ^ 64` that binary64 represents exactly,
written with or without decimal places. -/
def naturalPolicy : Json.NatPolicy := { bound := some (2 ^ 64), binary64 := true }

/--
Parse a JSON value as a typed tensor of shape `s`.

The value uses TorchLean's nested-array tensor encoding of JSON numbers
(`Json.tensorOf Json.floatNumber`), the one the Python bridges write, and a value that does not
parse at shape `s` gives an error naming `field` and the index path of the value refused.
-/
def tensorOfJson (field : String) (s : Shape) (j : Json) : Except String (Tensor Float s) :=
  Json.tensorOf Json.floatNumber s!"RL boundary: {field}" s j

/-- Parse one transition object of the rollout schema and validate it with `checkTransition`. -/
def transitionOfJson {observationShape : Shape} {nActions : Nat}
    (c : Contract observationShape nActions) (j : Json) :
    Except String (CheckedTransition c) := do
  let ctx := "RL boundary: transition"
  let o ← Json.object ctx j

  let obsJ ← Json.field ctx "obs" o
  let nextObsJ ← Json.field ctx "next_obs" o
  let action ← Json.nat s!"{ctx}.action" (← Json.field ctx "action" o) naturalPolicy
  let reward ← Json.floatField ctx "reward" o
  let terminated ← Json.boolField ctx "terminated" o
  let truncated ← Json.boolField ctx "truncated" o

  let obs ← tensorOfJson (field := "obs") observationShape obsJ
  let nextObs ← tensorOfJson (field := "next_obs") observationShape nextObsJ

  checkTransition c obs nextObs action reward terminated truncated

/-- Read the JSON object in the rollout file at `path` and return its `transitions` array. -/
def readRolloutTransitions (path : String) : IO (Array Json) := do
  let o ← IO.ofExcept <| Json.object "RL boundary: rollout" (← Json.readFile path)
  IO.ofExcept <| Json.field "RL boundary: rollout" "transitions" o >>=
    Json.array "RL boundary: rollout.transitions"

/--
Load a rollout file and validate every transition, returning one result per entry of the input
`transitions` array: `ok t` when the transition decoded and passed the contract check, and
`error msg` when decoding or checking failed.

A failed transition does not stop the others, so widget-style debugging can show a *summary* of
all violations.
-/
def loadRolloutAll {observationShape : Shape} {nActions : Nat}
    (path : String)
    (c : Contract observationShape nActions) :
    IO (Array (Except String (CheckedTransition c))) := do
  let transitionsArr ← readRolloutTransitions path
  pure (transitionsArr.map (transitionOfJson c))

end Boundary
end RL
end TorchLean
