/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.OffPolicy
public import TorchLean.NN.RL.DQN.Agent
public import TorchLean.NN.RL.DQN.SoftUpdate
public import TorchLean.NN.RL.Search.AlphaZero
public import TorchLean.NN.Module.Auxiliary
public import TorchLeanTest.Harness.CUDA

/-!
# Evaluation outside the training step, and auxiliary parameter sets, on the device

Runtime regressions of `nn.Sequential.predictor`, `ParamList.copy`, `ParamList.frozen` and
`ParamList.update`, and of the agents that use them. They are tests, not consequences of a
theorem: the device arithmetic is trusted (`docs/TRUST_BOUNDARIES.md`).

* `checkPolyak runtime`: `ParamList.update` with `optim.Polyak.rule` has, after each of two
  updates, the words of `Tensor.zipWith (RL.DQN.updateTarget tau)` on the host (the statement of
  `RL.DQN.polyakRule_tensor` at the host), for three parameters of different sizes in binary64 and
  binary32, and on CUDA the second update moves no byte between host and device.
* `checkAliased runtime`: `ParamList.update` at `tau = 1` with targets `[a, b]` and sources
  `[b, a]` swaps the two, so every source is read before any target changes, on the host as on
  CUDA; at `tau = 0.5` with targets `[p, p]` and sources `[q, r]`, `p` takes the step of its last
  position from its old value, so every target is read before any changes too.
* `checkCopy runtime`: a copy keeps its values when the original changes; a frozen alias follows
  the original and takes no gradient.
* `checkPredictor`: the CUDA predictor of an MLP agrees with the host interpreter
  (`nn.Sequential.functionalCall`) to `1e-12`, and a call uploads its input and downloads its
  output and nothing else, after an update of the parameters as before it.
* `checkOffPolicy`: SAC and TD3 agents on CUDA: an update reads nothing back, since its critic
  targets are computed on the device, and an action reads back the actor's output; no parameter
  crosses, so neither a policy-delay update downloads the critics and the actor nor an update
  uploads the target networks.
* `checkDQN`: Double DQN on a convolutional Q-network: an update on CUDA reads back the two
  next-value matrices and what the optimizer step of its objective reads back alone, a value reads
  back one row, and four updates on CUDA and on the CPU from one seed give losses within `1e-9` of
  each other.
* `checkAlphaZero`: an AlphaZero leaf evaluation on CUDA reads back the priors' logits and the
  value and agrees with the CPU agent of the same seed to `1e-12`.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Auxiliary
open TorchLean TorchLean.LibTorch

/-- The CUDA runtime. -/
def cuda : Session.Config := { backend := .maintained Backend.Device.cuda }

/-- The binary64 words of every entry of a pack, in order. -/
def words {α : Type} [Storage α] [TensorTransfer α] :
    {ss : List Shape} → TensorPack α ss → IO (Array UInt64)
  | [], .nil => pure #[]
  | _ :: _, .cons t rest => do
      let values ← TensorTransfer.readFloatTensor t
      pure (values.bits ++ (← words rest))

/-- A fixture tensor of shape `s` whose entries vary with `phase`. -/
def fixture {α : Type} [Storage α] [FromFloat α] (s : Shape) (phase : Float) : Tensor α s :=
  Tensor.ofFlatFn fun i => ofFloat (Float.sin (i.val.toFloat * 0.71 + phase) * 3)

/-- The shapes of `checkPolyak`. -/
abbrev polyakShapes : List Shape := [[3, 5], [7], [1]]

/-- A host pack of `polyakShapes` at `phase`. -/
def polyakPack {α : Type} [Storage α] [FromFloat α] (phase : Float) : TensorPack α polyakShapes :=
  .cons (fixture _ phase) (.cons (fixture _ (phase + 1)) (.cons (fixture _ (phase + 2)) .nil))

/-- `checkPolyak` at the scalar `α`, as the module docstring states it. -/
def checkPolyakAt (α : Type) [Storage α] [Context α] [FromFloat α] [TensorTransfer α]
    (runtime : Session.Config) (label : String) : IO Unit := do
  let tau : α := ofFloat 0.005
  let online ← ParamList.ofPack (α := α) (polyakPack 0)
  let target ← ParamList.ofPack (α := α) (polyakPack 5)
  let mut expected ← ParamList.values target
  for k in [0:2] do
    let onlineValues ← ParamList.values online
    expected := Pack.zipWith (fun o t => Tensor.zipWith (RL.DQN.updateTarget tau) o t)
      onlineValues expected
    -- The online parameters' device values are made before the measured update.
    if runtime.isCUDA then discard <| ParamList.cudaValues online
    let ((), down, up) ← Harness.CUDA.traffic <|
      ParamList.update runtime (optim.Polyak.rule tau) target online
    if runtime.isCUDA && k == 1 && (down != 0 || up != 0) then
      throw <| IO.userError s!"Polyak {label}: the second update moved {down} bytes down and \
        {up} up"
    unless (← words (← ParamList.values target)) == (← words expected) do
      throw <| IO.userError s!"Polyak {label}: after update {k + 1} the target is not \
        updateTarget's"

/-- `checkPolyak` as the module docstring states it. -/
def checkPolyak (runtime : Session.Config) : IO Unit := do
  checkPolyakAt Float runtime "binary64"
  checkPolyakAt Float32 runtime "binary32"

/-- `checkAliased` as the module docstring states it. -/
def checkAliased (runtime : Session.Config) : IO Unit := do
  let a ← Param.create (fixture (α := Float) [3, 5] 0)
  let b ← Param.create (fixture (α := Float) [3, 5] 1)
  let forward : ParamList Float [[3, 5], [3, 5]] := .cons a (.cons b .nil)
  let swapped : ParamList Float [[3, 5], [3, 5]] := .cons b (.cons a .nil)
  let before ← words (← ParamList.values forward)
  if runtime.isCUDA then
    discard <| ParamList.cudaValues forward
  ParamList.update runtime (optim.Polyak.rule 1) forward swapped
  let after ← words (← ParamList.values swapped)
  unless after == before do
    throw <| IO.userError s!"ParamList.update with aliased lists \
      ({if runtime.isCUDA then "CUDA" else "host"}): the targets are not the sources' values \
      before the update"
  -- A parameter at two target positions takes the step of its last position from its old value,
  -- the step `alone` takes by itself.
  let p ← Param.create (fixture (α := Float) [3, 5] 2)
  let alone ← Param.create (fixture (α := Float) [3, 5] 2)
  let q ← Param.create (fixture (α := Float) [3, 5] 3)
  let r ← Param.create (fixture (α := Float) [3, 5] 4)
  let twice : ParamList Float [[3, 5], [3, 5]] := .cons p (.cons p .nil)
  let sources : ParamList Float [[3, 5], [3, 5]] := .cons q (.cons r .nil)
  let once : ParamList Float [[3, 5]] := .cons alone .nil
  let last : ParamList Float [[3, 5]] := .cons r .nil
  if runtime.isCUDA then
    discard <| ParamList.cudaValues twice
    discard <| ParamList.cudaValues sources
    discard <| ParamList.cudaValues once
  ParamList.update runtime (optim.Polyak.rule 0.5) twice sources
  ParamList.update runtime (optim.Polyak.rule 0.5) once last
  let got ← words (← ParamList.values (.cons p .nil : ParamList Float [[3, 5]]))
  let want ← words (← ParamList.values once)
  unless got == want do
    throw <| IO.userError s!"ParamList.update with a target at two positions \
      ({if runtime.isCUDA then "CUDA" else "host"}): not the step of its last position"

/-- `checkCopy` as the module docstring states it. -/
def checkCopy (runtime : Session.Config) : IO Unit := do
  let original ← ParamList.ofPack (α := Float) (polyakPack 0)
  if runtime.isCUDA then discard <| ParamList.cudaValues original
  let copy ← ParamList.copy runtime original
  let aliases := ParamList.frozen original
  let before ← words (← ParamList.values copy)
  ParamList.setValues original (polyakPack 3)
  unless (← words (← ParamList.values copy)) == before do
    throw <| IO.userError "ParamList.copy: the copy changed with the original"
  unless (← words (← ParamList.values aliases)) == (← words (polyakPack (α := Float) 3)) do
    throw <| IO.userError "ParamList.frozen: the alias does not show the original's values"
  unless (ParamList.requiresGradArray aliases).all (· == false) &&
      (ParamList.requiresGradArray copy).all (· == false) do
    throw <| IO.userError "ParamList.copy, frozen: a copy or an alias takes gradients"

/-- An MLP from 4 features to 3 outputs on a batch of 5. -/
def mlp : nn.Sequential [5, 4] [5, 3] :=
  nn.build 3 (nn.mlp 4 3 { hiddenWidths := [16], activation := .tanh } [5])

/-- `checkPredictor` as the module docstring states it. -/
def checkPredictor : IO Unit := do
  let parameters ← ParamList.ofPlan (α := Float) (nn.Sequential.init mlp)
    (nn.Sequential.roles mlp) cuda
  let predict ← nn.Sequential.predictor mlp cuda parameters
  let input : Tensor Float [5, 4] := fixture _ 0.25
  discard <| predict input
  for round in [0:2] do
    let (output, down, up) ← Harness.CUDA.traffic (predict input)
    unless down == 5 * 3 * 8 && up == 5 * 4 * 8 do
      throw <| IO.userError s!"predictor: a call moved {down} bytes down and {up} up, \
        expected {5 * 3 * 8} and {5 * 4 * 8}"
    let host ← IO.ofExcept <| nn.Sequential.functionalCall mlp (← ParamList.values parameters)
      input
    let gap := (output.toArray.zip host.toArray).foldl (fun m (a, b) => max m (Float.abs (a - b))) 0
    unless gap ≤ 1e-12 do
      throw <| IO.userError s!"predictor: round {round} differs from the host by {gap}"
    -- The next round reads the parameters after a device update to shifted values
    -- (`p * 1 + t * 0`).
    let shifted ← ParamList.ofPack (α := Float)
      (Pack.zipWith (fun t _ => Tensor.map (· + 0.125) t) (← ParamList.values parameters)
        (← ParamList.values parameters))
    discard <| ParamList.cudaValues shifted
    ParamList.update cuda (optim.Polyak.rule 1) parameters shifted

/-- The networks of the off-policy checks: one observation of 3 features, one action, two hidden
layers of 64. -/
def models : nn.ContinuousControl.Config :=
  { observationWidth := 3, actionWidth := 1, hiddenWidths := [64, 64] }

/-- Eight transitions of `models`. -/
def transitions : Array (RL.OffPolicy.Experience 3 1) :=
  (Array.range 8).map fun i =>
    { state := fixture _ i.toFloat, action := fixture _ (i.toFloat + 0.5)
      reward := Float.cos i.toFloat, nextState := fixture _ (i.toFloat + 1)
      toEpisodeBoundary := { terminated := i % 5 == 4, truncated := false } }

/-- `checkOffPolicy` for one algorithm: the agent `create` makes, whose actor has `outputWidth`
outputs, reads nothing back in an update. -/
def checkOffPolicyAt (label : String) (create : IO (RL.OffPolicy.Agent 3 1)) (outputWidth : ℕ) :
    IO Unit := do
  Random.manualSeed 0
  let agent ← create
  agent.update transitions
  agent.update transitions
  let ((), down, _) ← Harness.CUDA.traffic do
    for _ in [0:4] do agent.update transitions
  unless down == 0 do
    throw <| IO.userError s!"{label}: four updates read back {down} bytes, expected none (the \
      critic targets are computed on the device)"
  discard <| agent.act (fixture _ 0.3) true
  let (_, actDown, actUp) ← Harness.CUDA.traffic (agent.act (fixture _ 0.6) true)
  unless actDown == outputWidth * 8 && actUp == 3 * 8 do
    throw <| IO.userError s!"{label}: an action moved {actDown} bytes down and {actUp} up, \
      expected {outputWidth * 8} and {3 * 8}"

/-- `checkOffPolicy` as the module docstring states it. -/
def checkOffPolicy : IO Unit := do
  checkOffPolicyAt "SAC"
    (RL.OffPolicy.Agent.create models { RL.OffPolicy.Config.sac with batchSize := 8 } cuda) 2
  checkOffPolicyAt "TD3"
    (RL.OffPolicy.Agent.create models { RL.OffPolicy.Config.td3 with batchSize := 8 } cuda) 1

/-- A convolutional Q-network on observations of 16 features read as one `4 × 4` channel: a
`3 × 3` convolution into four channels, ReLU, and a linear layer to `n` values. -/
def convQ (n batch : Nat) : nn.Builder (nn.Sequential [batch, 16] [batch, n]) :=
  nn.Sequential![
    nn.op (.reshape (s := [batch, 16]) (t := [batch, 1, 4, 4]) (by simp [Shape.size])),
    nn.conv (inChannels := 1) ([4, 4] : Tensor Nat [2]) { outChannels := 4, kernel := ![3, 3] }
      (batchShape := [batch]),
    nn.activation .relu,
    nn.op (.reshape (s := [batch, 4, 2, 2]) (t := [batch, 16]) (by simp [Shape.size])),
    nn.linear 16 n [batch]
  ]

/-- Eight transitions on observations of 16 features and 3 actions. -/
def dqnTransitions : Array (RL.DQN.Experience 16 3) :=
  (Array.range 8).map fun i =>
    { state := fixture _ i.toFloat, action := ⟨i % 3, Nat.mod_lt _ (by decide)⟩
      reward := Float.cos i.toFloat, nextState := fixture _ (i.toFloat + 1)
      toEpisodeBoundary := { terminated := i % 5 == 4, truncated := false } }

/-- The Double DQN settings of `checkDQN`. -/
def dqnConfig : RL.DQN.Config :=
  { double := true, batchSize := 8, targetUpdateInterval := 2, tau := 0.25 }

/-- The losses of four updates of the Double DQN agent of `convQ` on `runtime` from seed `0`, and
the agent. -/
def dqnLosses (runtime : Session.Config) : IO (Array Float × RL.DQN.Agent 16 3) := do
  Random.manualSeed 0
  let agent ← RL.DQN.Agent.ofNetwork 16 3 dqnConfig runtime (convQ 3) (fun _ => rfl)
  let mut losses := #[]
  for _ in [0:4] do
    losses := losses.push (← agent.loss dqnTransitions)
    agent.update dqnTransitions
  pure (losses, agent)

/-- `checkDQN` as the module docstring states it. -/
def checkDQN : IO Unit := do
  let (deviceLosses, agent) ← dqnLosses cuda
  let (hostLosses, _) ← dqnLosses {}
  for (d, h) in deviceLosses.zip hostLosses do
    unless Float.abs (d - h) ≤ 1e-9 * max 1 (Float.abs h) do
      throw <| IO.userError s!"DQN on a convolutional Q-network: CUDA losses {deviceLosses}, \
        CPU losses {hostLosses}"
  -- The optimizer step of the same objective alone, on a batch of the same shapes.
  let q := nn.build 0 (convQ 3 8)
  let module ← nn.ObjectiveModule.instantiate (α := Float) (RL.DQN.objectiveDef q) cuda
  let step ← nn.ObjectiveModule.packStep module dqnConfig.optimizer
  let observations : Tensor Float [8, 16] := fixture _ 0.7
  let pack : TensorPack Float [[8, 16], [8]] := .cons observations (.cons (fixture _ 0.9) .nil)
  let data : TensorPack (Fin 3) [[8]] :=
    .cons (Tensor.ofFn fun b => ⟨b.val % 3, Nat.mod_lt _ (by decide)⟩) .nil
  step pack data
  let ((), stepDown, _) ← Harness.CUDA.traffic (step pack data)
  let ((), down, _) ← Harness.CUDA.traffic (agent.update dqnTransitions)
  unless down == 2 * 8 * 3 * 8 + stepDown do
    throw <| IO.userError s!"DQN on a convolutional Q-network: an update read back {down} \
      bytes, expected {2 * 8 * 3 * 8} (the target and online next values) and the {stepDown} \
      of its optimizer step"
  let (_, valueDown, _) ← Harness.CUDA.traffic (agent.values (fixture _ 0.1))
  unless valueDown == 3 * 8 do
    throw <| IO.userError s!"DQN on a convolutional Q-network: a value read back {valueDown} \
      bytes, expected {3 * 8}"

/-- `checkAlphaZero` as the module docstring states it. -/
def checkAlphaZero : IO Unit := do
  let config : RL.Search.AlphaZero.Config := { batchSize := 4 }
  Random.manualSeed 0
  let device ← RL.Search.AlphaZero.Agent.create 6 3 config cuda
  Random.manualSeed 0
  let host ← RL.Search.AlphaZero.Agent.create 6 3 config {}
  let observation : Tensor Float [6] := fixture _ 0.4
  discard <| device.evaluate observation
  let ((devicePrior, deviceValue), down, up) ← Harness.CUDA.traffic (device.evaluate observation)
  unless down == (3 + 1) * 8 && up == 2 * 6 * 8 do
    throw <| IO.userError s!"AlphaZero leaf: {down} bytes down and {up} up, expected \
      {(3 + 1) * 8} and {2 * 6 * 8}"
  let (hostPrior, hostValue) ← host.evaluate observation
  let gap := (devicePrior.toArray.zip hostPrior.toArray).foldl
    (fun m (a, b) => max m (Float.abs (a - b))) (Float.abs (deviceValue - hostValue))
  unless gap ≤ 1e-12 do
    throw <| IO.userError s!"AlphaZero leaf: CUDA and CPU differ by {gap}"

/-- The CUDA checks of this module. -/
def run : IO Unit := do
  checkPolyak cuda
  checkAliased cuda
  checkCopy cuda
  checkPredictor
  checkOffPolicy
  checkDQN
  checkAlphaZero

end TorchLeanTest.CUDA.Auxiliary
