/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session
public import TorchLean.NN.RL.DQN.Autograd
public import TorchLeanTest.Harness

/-!
# LibTorch trainer state and validation checks

Evaluation-mode dropout, current parameter reads, view resets, batch averaging and result snapshots
exercise state transitions through the public trainer and runtime session APIs. Adam checks cover
history resets, rejection before mutation or allocation, and checkpoint decoding. These are native
runtime regressions, not consequences of the real-valued optimizer theorems. DQN Huber loss on the
CUDA eager tape has the bits of the specification for both reductions.
-/

@[expose] public section

namespace TorchLeanTest
open TorchLean

open FloatLib.Floats.Native (Half BFloat16)
namespace CUDA
namespace Trainer

open Backend.Device
open Param
open Session
open TorchLeanTest.Harness (isClose)

/-- Dropout with probability `1` on one entry: zero in training, the identity in evaluation. -/
def dropoutModel : nn.Builder (nn.Sequential [1] [1]) :=
  nn.dropout (shape := [1]) 1.0

/-- The sample with input `[2]` and target `[0]`. -/
def sample : Sample.Supervised Float [1] [1] :=
  { input := [2.0], target := [0.0] }

/--
Evaluation must use the evaluation-mode CUDA objective without changing subsequent training.

Full-probability dropout makes the distinction exact: training sees zero, while evaluation is the
identity and therefore has mean-squared error four against the zero target.
-/
def checkEvaluationMode : IO Unit := do
  let trainer := Trainer.create dropoutModel
    { backend := .maintained cuda }
  let session ← trainer.open
  let prediction ← session.predict sample.input
  let evaluationLoss ← session.loss sample
  unless isClose prediction[0] 2.0 do
    throw <| IO.userError
      s!"CUDA trainer evaluation prediction: got {prediction[0]}, expected 2"
  unless isClose evaluationLoss 4.0 do
    throw <| IO.userError
      s!"CUDA trainer evaluation loss: got {evaluationLoss}, expected 4"
  let trainingLoss ← session.step sample (loss := true)
  unless isClose trainingLoss 0.0 do
    throw <| IO.userError
      s!"CUDA trainer training loss after evaluation: got {trainingLoss}, expected 0"
  let repeatedEvaluationLoss ← session.loss sample
  unless isClose repeatedEvaluationLoss 4.0 do
    throw <| IO.userError
      s!"CUDA trainer repeated evaluation loss: got {repeatedEvaluationLoss}, expected 4"

/-- Parameter values remain available through detached views and tape resets, even when frozen. -/
def checkParameterViews : IO Unit := do
  for requiresGrad in #[true, false] do
    let parameter ← Param.create
      ([1.0, 2.0] : Tensor Float [2]) (requiresGrad := requiresGrad)
    let session ← Session.create (α := Float)
      { backend := .maintained cuda }
    for _ in [0:3] do
      let reference ← session.use parameter
      let detached ← session.detach reference
      let (reshaped, ()) ← session.apply "reshape"
        (.reshape (s := [2]) (t := [1, 2]) (by decide)) (detached, ())
      let (flattened, ()) ← session.apply "flatten"
        (.reshape (s := [1, 2]) (t := [2]) (by decide)) (reshaped, ())
      let value ← session.getValue flattened
      unless isClose value[0] 1.0 && isClose value[1] 2.0 do
        throw <| IO.userError "CUDA parameter view changed after a tape reset"
      session.resetTape

/--
Repeating one sample in an accumulated batch leaves its mean gradient unchanged. Adam and AdamW
must therefore follow the same parameter trajectory when batch sizes and loss reporting vary.
-/
def checkMixedBatchOptimizer (optimizer : optim.Config) : IO Unit := do
  let trainer := Trainer.create (nn.linear 1 1)
    { backend := .maintained cuda, optimizer, seed := 37 }
  let reference ← trainer.open
  let mixed ← trainer.open
  for i in [0:8] do
    let x := (i % 3).toFloat - 1.0
    let y := if i % 2 == 0 then 2.0 else -3.0
    let current : Sample.Supervised Float [1] [1] := { input := [x], target := [y] }
    let expectedLoss ← reference.step current (loss := true)
    let batch := Array.replicate (if i % 3 == 0 then 1 else 3) current
    if i % 2 == 0 then
      let actualLoss ← mixed.step (batch := true) (loss := true) batch
      unless Float.abs (actualLoss - expectedLoss) ≤ 1e-4 do
        throw <| IO.userError s!"CUDA mixed batch loss diverged at update {i}"
    else
      mixed.step (batch := true) batch
    for probe in #[-1.0, 0.0, 2.0] do
      let input : Tensor Float [1] := [probe]
      let expected : Tensor Float [1] ← reference.predict input
      let actual : Tensor Float [1] ← mixed.predict input
      unless Float.abs (actual[0] - expected[0]) ≤ 1e-4 do
        throw <| IO.userError
          s!"CUDA mixed batch optimizer diverged at update {i}: \
            got {actual[0]}, expected {expected[0]}"

/-- Keep both the reported loss and parameter update finite at a native format's range limit. -/
def checkLargeBatchMeanAt {α : Type} [Storage α] [Context α]
    [TensorTransfer α] (large rate : α) : IO Unit := do
  let makeTrainer := ScalarTrainer.create
    (α := α) (δ := α) (paramShapes := [[]]) (inputShapes := [])
    (dataInputShapes := []) (options := { backend := .maintained cuda })
    (loss := fun {m} _ _ parameter =>
      (show m (Ops.Ref m α []) from do
        let value ← Ops.const
          (m := m) (α := α) (Tensor.scalar large)
        let product ← Ops.apply (m := m) .mul (parameter, value, ())
        Ops.apply (m := m) .add (value, product, ())))
  let trainer ← makeTrainer (Tensor.scalar 0)
  let some step := trainer.step?
    | throw <| IO.userError "CUDA trainer omitted its training step"
  let some mean ← step (.native (.entrywise (optim.SGD.rule rate)))
      (Array.replicate 10 (.values .nil, .nil)) true
    | throw <| IO.userError "CUDA trainer omitted requested batch loss"
  let magnitude ← TensorTransfer.toFloat large
  let actualMean ← TensorTransfer.toFloat mean.item
  unless actualMean.isFinite && Float.abs (actualMean / magnitude - 1.0) < 1e-5 do
    throw <| IO.userError s!"CUDA batch mean overflowed: {actualMean}"
  let .cons parameter .nil ← trainer.getState
  let actualParameter ← TensorTransfer.toFloat parameter.item
  let expectedStep := magnitude * (← TensorTransfer.toFloat rate)
  unless actualParameter.isFinite && Float.abs (actualParameter + expectedStep) < 1e-5 do
    throw <| IO.userError s!"CUDA batch gradient overflowed: {actualParameter}"

/--
A trainable parameter that the sweep does not reach, unused or read only through `detach`, gets the
zero gradient on the native CUDA step, as on the dense sweeps: the entrywise rules (SGD, momentum
SGD, AdaGrad, RMSProp, Adadelta) and Adam leave it bit for bit unchanged and AdamW only decays it,
for one sample and for a batch.
-/
def checkUnreachedParameters : IO Unit := do
  let optimizers : Array (optim.Native Float) :=
    #[.entrywise (optim.SGD.rule 0.1), .entrywise (optim.MomentumSGD.rule 0.1 0.9),
      .entrywise (optim.Adagrad.rule 0.1 1e-10), .entrywise (optim.RMSprop.rule 0.1 0.99 1e-8),
      .entrywise (optim.Adadelta.rule 1 0.9 1e-6), .adam 0.1 0.9 0.999 1e-8 none,
      .adamW 0.1 0.5 0.9 0.999 1e-8]
  for optimizer in optimizers do
    for samples in #[1, 3] do
      let makeTrainer := ScalarTrainer.create
        (α := Float) (δ := Float) (paramShapes := [[], [], []]) (inputShapes := [])
        (dataInputShapes := []) (options := { backend := .maintained cuda })
        (loss := fun {m} _ _ used _ detached =>
          (show m (Ops.Ref m Float []) from do
            let square ← Ops.apply (m := m) .mul (used, used, ())
            let stopped ← Ops.apply (m := m) .detach (detached, ())
            Ops.apply (m := m) .add (square, stopped, ())))
      let trainer ← makeTrainer (Tensor.scalar 2.0) (Tensor.scalar 3.0) (Tensor.scalar 5.0)
      let .cons usedGradient (.cons unusedGradient (.cons detachedGradient .nil)) ←
        (trainer.gradFn : IO (TensorPack Float [[], [], []]))
      unless isClose usedGradient.item 4.0 && unusedGradient.item.toBits == (0.0 : Float).toBits &&
          detachedGradient.item.toBits == (0.0 : Float).toBits do
        throw <| IO.userError "CUDA dense gradients of unreached parameters are not +0"
      let some step := trainer.step?
        | throw <| IO.userError "CUDA trainer omitted its own step"
      let _ ← step (.native optimizer) (Array.replicate samples (.values .nil, .nil)) false
      let .cons used (.cons unused (.cons detached .nil)) ← trainer.getState
      unless used.item.isFinite && !isClose used.item 2.0 do
        throw <| IO.userError s!"CUDA native step did not move the used parameter: {used.item}"
      match optimizer with
      | .adamW .. =>
          unless isClose unused.item 2.85 && isClose detached.item 4.75 do
            throw <| IO.userError
              s!"CUDA AdamW did not only decay unreached parameters: {unused.item}, {detached.item}"
      | _ =>
          unless unused.item.toBits == (3.0 : Float).toBits &&
              detached.item.toBits == (5.0 : Float).toBits do
            throw <| IO.userError
              s!"CUDA native step changed unreached parameters: {unused.item}, {detached.item}"
      if let .entrywise { name := "SGD", .. } := optimizer then
        unless isClose used.item 1.6 do
          throw <| IO.userError s!"CUDA SGD step of the used parameter: got {used.item}"

/-- A finite batch mean must not overflow, including after rounding preweighted samples. -/
def checkLargeBatchMean : IO Unit := do
  checkLargeBatchMeanAt (α := Float32) (Float32.ofBits 0x7f7fffff) 1e-38
  checkLargeBatchMeanAt (α := Float) (Float.ofBits 0x7fefffffffffffff) 1e-308

/-- A batch step on one device has the bits of the running mean: `meanUpdate` from the first
gradient, with weight `1 / k` at sample `k`. The binary32 gradients `1, 2^25, -2^25, 0` have
running means `1, 2^24, -1, -3/4`, whereas summing the gradients each scaled by `1 / 4` gives
`0`. -/
def checkRunningMeanBits : IO Unit := do
  let samples : Array Float := #[1, 33554432, -33554432, 0]
  let makeTrainer := ScalarTrainer.create
    (α := Float32) (δ := Float32) (paramShapes := [[]]) (inputShapes := [[]])
    (dataInputShapes := []) (options := { backend := .maintained cuda })
    (loss := fun {m} _ _ parameter input =>
      Ops.apply (m := m) .mul (parameter, input, ()))
  let trainer ← makeTrainer (Tensor.scalar 0)
  let some step := trainer.step?
    | throw <| IO.userError "CUDA trainer omitted its training step"
  let batch := samples.map fun x =>
    (.values (.cons (Tensor.scalar x.toFloat32) .nil : TensorPack Float32 [[]]),
      (.nil : TensorPack Float32 []))
  discard <| step (.native (.entrywise (optim.SGD.rule 1))) batch false
  let .cons parameter .nil ← trainer.getState
  let actual ← TensorTransfer.toFloat parameter.item
  let mut mean ← LibTorch.Buffer.ofFloatArrayIO ⟨#[samples[0]!]⟩
  for k in [1:samples.size] do
    let sample ← LibTorch.Buffer.ofFloatArrayIO ⟨#[samples[k]!]⟩
    mean := LibTorch.Buffer.meanUpdate mean sample (1.0 / (k + 1).toFloat)
  let expected := -(← LibTorch.Buffer.toFloatArrayIO mean)[0]!
  unless actual.toBits == expected.toBits && expected == 0.75 do
    throw <| IO.userError s!"CUDA batch step left the running mean: {actual}, expected {expected}"

/-- Running statistics survive single-sample and accumulated native updates on one GPU. -/
def checkBatchNormState : IO Unit := do
  let model := nn.batchNorm (batchShape := [1]) (channels := 1) ([2] : Tensor Nat [1])
    (momentum := 0.5)
  let trainer := Trainer.create model { backend := .maintained cuda }
  let session ← trainer.open
  let sample : Sample.Supervised Float [1, 1, 2] [1, 1, 2] :=
    { input := [[[1, 3]]], target := Tensor.zeros [1, 1, 2] }
  session.step sample
  session.step (batch := true) #[sample, sample]
  let state ← session.state
  for (index, expected) in #[(2, 1.75), (3, 1.875)] do
    if h : index < (nn.Sequential.stateShapes trainer.model).length then
      let values := (state.get ⟨index, h⟩).to (Array Float)
      unless values.size == 1 && (values[0]?.map fun value => isClose value expected).getD false do
        throw <| IO.userError s!"CUDA BatchNorm lost buffer {index}: {values}"
    else
      throw <| IO.userError "CUDA BatchNorm state is missing its running statistics"

/-- A trainable parameter the loss does not use: momentum SGD, an entrywise rule, updates it on
the device with a zero gradient, as on the CPU. -/
def checkDisconnectedParameter : IO Unit := do
  let objective ← nn.ObjectiveModule.create
    (α := Float) (β := Float) (stateShapes := [[], []]) (inputShapes := [])
    (dataInputShapes := []) (runtime := { backend := .maintained cuda })
    (loss := fun {m} _ _ used _unused =>
      Ops.apply (m := m) .mul (used, used, ()))
    (initState := .cons (Tensor.scalar 1.0) (.cons (Tensor.scalar 2.0) .nil))
  let host := optim.Optimizer.sgd (α := Float) (paramShapes := [[], []])
    { lr := 0.25, momentum := some 0.9 }
  let _ ← objective.step host (← objective.initOptimizer host) .nil .nil
  let state ← objective.state
  unless isClose (state.get 0).item 0.5 && (state.get 1).item == 2.0 do
    throw <| IO.userError
      s!"CUDA momentum update with an unused parameter: {(state.get 0).item}, \
        {(state.get 1).item}"

/-- A scalar square gives Adam a changing gradient with just one parameter. -/
def quadraticObjective (initial : Float) :
    IO (nn.ObjectiveModule Float Float [[]] []) := do
  let objective ← nn.ObjectiveModule.create
    (α := Float) (β := Float) (stateShapes := [[]]) (inputShapes := [])
    (dataInputShapes := []) (runtime := { backend := .maintained cuda })
    (loss := fun {m} _ _ parameter =>
      Ops.apply (m := m) .mul (parameter, parameter, ()))
    (initState := .cons (Tensor.scalar initial) .nil)
  pure objective

/-- Starting a fresh optimizer history resets device moments and permits changing update paths. -/
def checkOptimizerReset : IO Unit := do
  let optimizer := optim.Optimizer.adam
    (α := Float) (paramShapes := [[]]) { lr := 0.3, betas := (0.9, 0.999), eps := 1e-8 }
  let objective ← quadraticObjective 1.0
  let initialState ← objective.initOptimizer optimizer
  let state ← objective.step optimizer initialState .nil .nil
  let state ← objective.step optimizer state .nil .nil
  let before := (← objective.state).get 0
  let gradients ← objective.grad .nil .nil
  let rejected ← try
    let _ ← objective.update optimizer state gradients
    pure false
  catch _ => pure true
  unless rejected && isClose ((← objective.state).get 0).item before.item do
    throw <| IO.userError "CUDA accepted a generic update into native Adam history"

  let fresh ← quadraticObjective before.item
  let freshState ← fresh.initOptimizer optimizer
  let resetState ← objective.initOptimizer optimizer
  let _ ← fresh.step optimizer freshState .nil .nil
  let _ ← objective.step optimizer resetState .nil .nil
  unless isClose ((← fresh.state).get 0).item ((← objective.state).get 0).item do
    throw <| IO.userError "CUDA optimizer reinitialization retained old Adam moments"

  let genericState ← objective.initOptimizer optimizer
  let gradients ← objective.grad .nil .nil
  let genericState ← objective.update optimizer genericState gradients
  let before := (← objective.state).get 0
  let rejected ← try
    let _ ← objective.step optimizer genericState .nil .nil
    pure false
  catch _ => pure true
  unless rejected && isClose ((← objective.state).get 0).item before.item do
    throw <| IO.userError "CUDA accepted a native update into generic Adam history"
  let resetState ← objective.initOptimizer optimizer
  let _ ← objective.step optimizer resetState .nil .nil
  pure ()

/-- Reject epsilon underflow/overflow before a native update changes parameters or moments. -/
def checkAdamEpsilon : IO Unit := do
  -- The smallest positive float32 subnormal is valid: a positive epsilon is rejected only when it
  -- rounds to zero or overflows in float32.
  for (kind, acceptedEpsilon) in (#[
      (.adam, 1e-8), (.adam, 1e-45), (.adamW, 1e-8), (.adamW, 1e-45)] :
      Array (CUDAAdamKind × Float)) do
    let parameter ← Param.create (Tensor.scalar (2.0 : Float32))
    let session ← Session.create (α := Float32) { backend := .maintained cuda }
    let config ← IO.mkRef (none : Option CUDAAdamConfig)
    let state ← IO.mkRef (Std.HashMap.emptyWithCapacity : CUDAAdamState)
    discard <| session.use parameter
    let zero ← LibTorch.Buffer.zerosIO 1
    let gradients := (Std.HashMap.emptyWithCapacity : LibTorch.Tape.SparseGradMap)
      |>.insert 0 { shape := [], buffer := zero }
    let step := fun (epsilon : Float) =>
      match kind with
      | .adam => session.adamStepCUDA config state 0.1 0.9 0.999 epsilon.toFloat32 gradients
      | .adamW =>
          session.adamWStepCUDA config state 0.1 0.0 0.9 0.999 epsilon.toFloat32 gradients
    try
      for epsilon in #[1e-50, 1e50] do
        let before ← LibTorch.MemoryStats.read
        let rejected ← try
          step epsilon
          pure false
        catch error => pure (error.toString.contains "float32")
        let after ← LibTorch.MemoryStats.read
        unless rejected && (← config.get).isNone && (← state.get).size == 0 &&
            after.allocCount == before.allocCount do
          throw <| IO.userError "CUDA Adam accepted epsilon outside the float32 denominator range"
        syncToHost parameter
        unless (← Param.getHostValue parameter).item.toBits ==
          (2.0 : Float32).toBits do
          throw <| IO.userError "rejected CUDA Adam epsilon changed the parameter"
      step acceptedEpsilon
      syncToHost parameter
      unless (← Param.getHostValue parameter).item.toBits ==
          (2.0 : Float32).toBits do
        throw <| IO.userError "CUDA Adam zero-gradient update changed the parameter"
      let some entry := (← state.get).get? 0
        | throw <| IO.userError "valid CUDA Adam epsilon did not initialize moments"
      unless entry.stepCount == 1 do
        throw <| IO.userError "valid CUDA Adam epsilon produced an incorrect step count"
      for buffer in #[entry.firstMoment, entry.secondMoment] do
        let values ← LibTorch.Buffer.toFloatArrayIO buffer
        unless values.size == 1 && values.get! 0 == 0.0 do
          throw <| IO.userError "CUDA Adam zero-gradient update produced invalid moments"
    finally
      session.resetTape
      LibTorch.Tape.releaseSparseGrads gradients
      releaseAdam (← state.get)

/-- Installing optimizer blocks applies the same effective-epsilon check before allocating
replacements. -/
def checkAdamCheckpointEpsilon : IO Unit := do
  let schema : Checkpoint.Schema :=
    { shapes := #[[]], requiresGrad := #[true] }
  for kind in #[CUDAAdamKind.adam, CUDAAdamKind.adamW] do
    let config ← IO.mkRef (none : Option CUDAAdamConfig)
    let m ← LibTorch.Buffer.fullIO 1 1.25
    let v ← LibTorch.Buffer.fullIO 1 2.5
    let state ← IO.mkRef <| (Std.HashMap.emptyWithCapacity : CUDAAdamState)
      |>.insert 0 { firstMoment := m, secondMoment := v, stepCount := 7
                    firstPower := (npowRec 7 (0.9 : Float32)).toFloat
                    secondPower := (npowRec 7 (0.999 : Float32)).toFloat }
    let history : Session.OptimizerState :=
      { adamConfig := config, adam := state
        muon := ← IO.mkRef Std.HashMap.emptyWithCapacity
        soap := ← IO.mkRef Std.HashMap.emptyWithCapacity
        entrywiseRule := ← IO.mkRef none
        entrywise := ← IO.mkRef Std.HashMap.emptyWithCapacity }
    let mBytes ← LibTorch.Buffer.toBytesIO m
    let vBytes ← LibTorch.Buffer.toBytesIO v
    try
      for eps in #[1e-50, 1e50, 1e-8] do
        let candidate : CUDAAdamConfig :=
          { kind, beta1 := 0.9, beta2 := 0.999, eps, weightDecay := 0.0 }
        -- The blocks are written directly so that invalid metadata reaches `install`.
        let code := LibTorch.DType.float32.code
        let blocks : List Checkpoint.Block := [
          { words := 0 :: Session.OptimizerState.schemaWords schema },
          { words := [1, code, match kind with | .adam => 0 | .adamW => 1,
              candidate.beta1.toBits.toNat, candidate.beta2.toBits.toNat,
              candidate.eps.toBits.toNat, candidate.weightDecay.toBits.toNat] },
          { words := [2, 0, 7, (npowRec 7 (0.9 : Float32)).toFloat.toBits.toNat,
              (npowRec 7 (0.999 : Float32)).toFloat.toBits.toNat, code, code]
            blobs := [mBytes, vBytes] }]
        let before ← LibTorch.MemoryStats.read
        let rejected ← try
          history.install schema .float32 blocks
          pure false
        catch error =>
          unless error.toString.contains "float32" do throw error
          pure true
        let after ← LibTorch.MemoryStats.read
        if eps == 1e-8 then
          let some restored := ← config.get
            | throw <| IO.userError "valid CUDA Adam checkpoint omitted its configuration"
          unless !rejected && restored.isBitwiseEqual candidate do
            throw <| IO.userError "valid CUDA Adam checkpoint epsilon failed to round-trip"
        else
          unless rejected && (← config.get).isNone && after.allocCount == before.allocCount do
            throw <| IO.userError "invalid CUDA Adam checkpoint allocated replacement moments"
        let some entry := (← state.get).get? 0
          | throw <| IO.userError "CUDA Adam checkpoint discarded live moments"
        unless entry.stepCount == 7 &&
            entry.firstPower.toBits == (npowRec 7 (0.9 : Float32)).toFloat.toBits &&
            entry.secondPower.toBits == (npowRec 7 (0.999 : Float32)).toFloat.toBits &&
            (← LibTorch.Buffer.toBytesIO entry.firstMoment) == mBytes &&
            (← LibTorch.Buffer.toBytesIO entry.secondMoment) == vBytes do
          throw <| IO.userError "CUDA Adam checkpoint changed retained moment values"
    finally
      releaseAdam (← state.get)

/-- A CUDA result owns its parameter snapshot after the live trainer moves on. -/
def checkSnapshot : IO Unit := do
  let trainer := Trainer.create (nn.linear 1 1)
    { backend := .maintained cuda
      optimizer := optim.adam { lr := 0.1 }, seed := 37 }
  let session ← trainer.open
  let sample : Sample.Supervised Float [1] [1] := { input := [1.0], target := [4.0] }
  let before ← session.loss sample
  session.step sample
  let after ← session.loss sample
  let result ← session.finish { before, after }
  let savedPrediction : Tensor Float [1] ← result.predict sample.input
  for _ in [0:4] do
    session.step (batch := true) #[sample, sample]
  let livePrediction : Tensor Float [1] ← session.predict sample.input
  let repeatedPrediction : Tensor Float [1] ← result.predict sample.input
  unless isClose savedPrediction[0] repeatedPrediction[0] do
    throw <| IO.userError "CUDA result prediction changed after further training"
  unless Float.abs (livePrediction[0] - savedPrediction[0]) > 0.01 do
    throw <| IO.userError "CUDA snapshot regression did not move the live parameters"
  unless result.report.steps == 1 do
    throw <| IO.userError "CUDA result step count changed after further training"

/-- `Loss.huber`, one `Op.huberLoss`, on the CUDA eager tape: the loss
and the gradient have the bits of `Tensor.huberLoss` and `Tensor.huberLossBackward`, both
reductions. -/
def checkDQNHuberAt {α : Type} [Storage α] [Context α] [TensorTransfer α]
    (predictions targets : Tensor α [6]) (delta : α) : IO Unit := do
  let bits := fun (x : Float) => if x.isNaN then none else some x.toBits
  for device in (#[cuda] : Array Backend.Device) do
    for reduction in (#[.mean, .sum] : Array Loss.Reduction) do
      let makeTrainer := ScalarTrainer.create
        (α := α) (δ := α) (paramShapes := [[6]]) (inputShapes := [])
        (dataInputShapes := []) (options := { backend := .maintained device })
        (loss := fun {m} _ _ prediction =>
          (show m (Ops.Ref m α []) from do
            let target ← Ops.const (m := m) (α := α) targets
            Loss.huber (m := m) (α := α) prediction target delta reduction))
      let trainer ← makeTrainer predictions
      let (loss, .cons gradient .nil) ←
        (trainer.lossAndGradFn : IO (Tensor α [] × TensorPack α [[6]]))
      let toFloat := TensorTransfer.toFloat (α := α)
      let toFloats := fun (x : Tensor α [6]) =>
        (fun (y : Tensor Float [6]) => y.to (Array Float)) <$>
          TensorTransfer.toFloatTensor x
      let label := s!"DQN Huber on {repr device}, {repr reduction}"
      unless bits (← toFloat loss.item) ==
          bits (← toFloat (Tensor.huberLoss predictions targets delta reduction)) do
        throw <| IO.userError s!"{label}: loss {← toFloat loss.item}"
      let expected ← toFloats (Tensor.huberLossBackward predictions targets delta reduction)
      unless ((← toFloats gradient).map bits) == expected.map bits do
        throw <| IO.userError s!"{label}: gradient {← toFloats gradient}, rule {expected}"

/-- The DQN Huber loss in binary32 and binary64 at both branches, the join `|d| = delta` and a
difference of signed zeros. Its terms are dyadic and their sum is exact in any order. -/
def checkDQNHuber : IO Unit := do
  checkDQNHuberAt (α := Float32) [3, -0.5, 0.25, -4, 1.5, 0] [0.5, 0.5, 0, 1, -1, -0.0] 1
  checkDQNHuberAt (α := Float) [3, -0.5, 0.25, -4, 1.5, 0] [0.5, 0.5, 0, 1, -1, -0.0] 1

/-- The parameter bit patterns after each of `steps` steps of `optim.TensorOptimizer.adam`
(`weightDecay = none`) or `optim.TensorOptimizer.adamW` from `start` at a constant `gradient`,
`none` at a NaN. -/
def ruleWords {α : Type} [Storage α] [Context α] [DecidableRel ((· > ·) : α → α → Prop)]
    (word : α → Option UInt64) (lr beta1 beta2 epsilon : α) (weightDecay : Option α)
    (start gradient : α) (steps : Nat) : Array (Option UInt64) :=
  let optimizer : optim.TensorOptimizer α := match weightDecay with
    | none => optim.TensorOptimizer.adam { lr, betas := (beta1, beta2), eps := epsilon }
    | some decay => optim.TensorOptimizer.adamW
        { lr, weightDecay := decay, betas := (beta1, beta2), eps := epsilon }
  let parameters : Tensor α [] := Tensor.scalar start
  Id.run do
    let mut current : optim.Step α [] (optimizer.State []) :=
      { state := optimizer.init parameters, parameters }
    let mut out := #[]
    for _ in [0:steps] do
      current := optimizer.step current (Tensor.scalar gradient)
      out := out.push (word current.parameters.item)
    return out

/-- The bit pattern of a `Float32`, `none` at a NaN. -/
def word32 (x : Float32) : Option UInt64 := if x.isNaN then none else some x.toBits.toUInt64

/-- The bit pattern of a `Float`, `none` at a NaN. -/
def word64 (x : Float) : Option UInt64 := if x.isNaN then none else some x.toBits

/-- The bit pattern of a binary16 value, `none` at a NaN. -/
def wordHalf (x : Half) : Option UInt64 := if x.isNaN then none else some x.toBits.toUInt64

/-- The bit pattern of a bfloat16 value, `none` at a NaN. -/
def wordBFloat16 (x : BFloat16) : Option UInt64 :=
  if x.isNaN then none else some x.toBits.toUInt64

/-- Over `expected.size` steps from `start` at a constant `gradient`, the parameter bit patterns of
CUDA Adam (`weightDecay = none`) or AdamW equal those of `ruleWords`, and both equal
`expected`. -/
def checkAdamSpecAt {α : Type} [Storage α] [Context α] [TensorTransfer α]
    [DecidableRel ((· > ·) : α → α → Prop)] (word : α → Option UInt64)
    (lr beta1 beta2 epsilon : α) (weightDecay : Option α) (start gradient : α)
    (expected : Array (Option UInt64)) : IO Unit := do
  let rule := ruleWords word lr beta1 beta2 epsilon weightDecay start gradient expected.size
  let parameter ← Param.create (Tensor.scalar start)
  let session ← Session.create (α := α) { backend := .maintained cuda }
  let config ← IO.mkRef (none : Option CUDAAdamConfig)
  let state ← IO.mkRef (Std.HashMap.emptyWithCapacity : CUDAAdamState)
  try
    for index in [0:expected.size] do
      session.resetTape
      discard <| session.use parameter
      let buffer ← TensorTransfer.toSomeBuffer (Tensor.scalar gradient : Tensor α [])
      let empty : LibTorch.Tape.SparseGradMap := Std.HashMap.emptyWithCapacity
      let gradients := empty.insert 0 buffer
      withSparseGrads gradients fun gradients =>
        match weightDecay with
        | none => session.adamStepCUDA config state lr beta1 beta2 epsilon gradients
        | some decay =>
            session.adamWStepCUDA config state lr decay beta1 beta2 epsilon gradients
      syncToHost parameter
      let device := word (← Param.getHostValue parameter).item
      unless device == rule[index]! && rule[index]! == expected[index]! do
        throw <| IO.userError
          s!"CUDA Adam step {index + 1}: device {device}, rule {rule[index]!}, \
            expected {expected[index]!}"
  finally
    session.resetTape
    releaseAdam (← state.get)

/-- CUDA Adam and AdamW at `weightDecay = 0` give the bit patterns of `optim.Adam.update` and
`optim.AdamW.update` in `Float32` and `Float`: four steps from `0` at the gradient `1`, and one
step at the gradient `0` that keeps `+∞`, `-∞`, `-0` and `+0` for Adam and for AdamW, whose decay
is the identity at `weightDecay = 0`, and gives two NaNs and two `+0` for AdamW at
`weightDecay = 1/2`. In `Half` and `BFloat16` they give the bit patterns of four steps from `0`
at the gradient `1/2`, with `beta2 = 0.95` and `epsilon = 0.01`, which both formats hold.

The kernel takes the bias-correction denominators `1 - beta^t` from `CUDAAdamConfig`, rounded in
the parameter dtype as `optim.Adam.Powers` rounds them, and forms each reciprocal in binary64 and
rounds it once to the dtype: the dtype's correctly rounded reciprocal, as
`optim.Optimizer.correctMoment` computes it, since binary64 has at least `2p + 2` significand bits
(`p = 24`, `11`, `8`). Its moment and parameter updates are fused multiply-adds whose products the
host rounds first; at these inputs (gradient `1` or `1/2`, learning rate `1`) every such product is
exact, so the two agree word for word. At other inputs the last bits can differ. -/
def checkAdamSpec : IO Unit := do
  let inf32 : Float32 := 1 / 0
  let inf64 : Float := 1 / 0
  for decay in ([none, some 0] : List (Option Float32)) do
    checkAdamSpecAt word32 1 0.9 0.999 1e-8 decay 0 1
      #[some 0xbf800000, some 0xbfffffe4, some 0xc03fffd5, some 0xc07fffc8]
    checkAdamSpecAt word64 1 0.9 0.999 1e-8 (decay.map (·.toFloat)) 0 1
      #[some 0xbfeffffffaa19c49, some 0xbffffffffaa19c29, some 0xc007fffffbf93526,
        some 0xc00ffffffaa19c2d]
  for (start, adam, decayed) in ([(inf32, some 0x7f800000, none), (-inf32, some 0xff800000, none),
      (-0.0, some 0x80000000, some 0), (0, some 0, some 0)] :
      List (Float32 × Option UInt64 × Option UInt64)) do
    checkAdamSpecAt word32 0.1 0.9 0.999 1e-8 none start 0 #[adam]
    checkAdamSpecAt word32 0.1 0.9 0.999 1e-8 (some 0) start 0 #[adam]
    checkAdamSpecAt word32 0.1 0.9 0.999 1e-8 (some 0.5) start 0 #[decayed]
  for (start, adam, decayed) in ([(inf64, some 0x7ff0000000000000, none),
      (-inf64, some 0xfff0000000000000, none), (-0.0, some 0x8000000000000000, some 0),
      (0, some 0, some 0)] : List (Float × Option UInt64 × Option UInt64)) do
    checkAdamSpecAt word64 0.1 0.9 0.999 1e-8 none start 0 #[adam]
    checkAdamSpecAt word64 0.1 0.9 0.999 1e-8 (some 0) start 0 #[adam]
    checkAdamSpecAt word64 0.1 0.9 0.999 1e-8 (some 0.5) start 0 #[decayed]
  let half := Half.ofFloat
  let bfloat := BFloat16.ofFloat
  for decay in ([none, some 0] : List (Option Float)) do
    checkAdamSpecAt wordHalf (half 1) (half 0.9) (half 0.95) (half 1e-2) (decay.map half) 0
      (half 0.5) #[some 0xbbd9, some 0xbfda, some 0xc1e4, some 0xc3db]
    checkAdamSpecAt wordBFloat16 (bfloat 1) (bfloat 0.9) (bfloat 0.95) (bfloat 1e-2)
      (decay.map bfloat) 0 (bfloat 0.5) #[some 0xbf7a, some 0xbffb, some 0xc03c, some 0xc07a]

/-- The parameter words after each of `steps` steps of `optim.TensorOptimizer.adam` with torch's
coupled weight decay `decay` (`optim.TensorOptimizer.withWeightDecay`) from `start` at a constant
`gradient`, `none` at a NaN. -/
def coupledRuleWords {α : Type} [Storage α] [Context α] [DecidableRel ((· > ·) : α → α → Prop)]
    (word : α → Option UInt64) (lr beta1 beta2 epsilon decay start gradient : α) (steps : Nat) :
    Array (Option UInt64) :=
  let optimizer : optim.TensorOptimizer α :=
    (optim.TensorOptimizer.adam { lr, betas := (beta1, beta2), eps := epsilon }).withWeightDecay
      (some decay)
  let parameters : Tensor α [] := Tensor.scalar start
  Id.run do
    let mut current : optim.Step α [] (optimizer.State []) :=
      { state := optimizer.init parameters, parameters }
    let mut out := #[]
    for _ in [0:steps] do
      current := optimizer.step current (Tensor.scalar gradient)
      out := out.push (word current.parameters.item)
    return out

/-- Over `torch.size` steps of CUDA Adam with the coupled weight decay `1/2` (`adamStepCUDA` at
`coupledWeightDecay := some 0.5`), from the parameter `1` at the gradient `1`, learning rate `0.1`,
betas `(0.9, 0.999)` and epsilon `1e-8`, every parameter word is the host update's
(`coupledRuleWords`) and within `tolerance` units in the last place of `torch`'s, the words of
`torch.optim.Adam(weight_decay=0.5)` at the same settings. Every parameter stays positive, so units
in the last place are differences of words. -/
def checkCoupledAdamAt {α : Type} [Storage α] [Context α] [TensorTransfer α]
    [DecidableRel ((· > ·) : α → α → Prop)] (word : α → Option UInt64)
    (lr beta1 beta2 epsilon decay one : α) (torch : Array UInt64) (tolerance : Nat) :
    IO Unit := do
  let rule := coupledRuleWords word lr beta1 beta2 epsilon decay one one torch.size
  let parameter ← Param.create (Tensor.scalar one)
  let session ← Session.create (α := α) { backend := .maintained cuda }
  let config ← IO.mkRef (none : Option CUDAAdamConfig)
  let state ← IO.mkRef (Std.HashMap.emptyWithCapacity : CUDAAdamState)
  let distance (a b : UInt64) : Nat := if a ≤ b then (b - a).toNat else (a - b).toNat
  let mut distances : Array Nat := #[]
  try
    for index in [0:torch.size] do
      session.resetTape
      discard <| session.use parameter
      let buffer ← TensorTransfer.toSomeBuffer (Tensor.scalar one : Tensor α [])
      let empty : LibTorch.Tape.SparseGradMap := Std.HashMap.emptyWithCapacity
      let gradients := empty.insert 0 buffer
      withSparseGrads gradients fun gradients =>
        session.adamStepCUDA config state lr beta1 beta2 epsilon gradients
          (coupledWeightDecay := some decay)
      syncToHost parameter
      let some device := word (← Param.getHostValue parameter).item
        | throw <| IO.userError s!"CUDA coupled Adam step {index + 1}: NaN"
      let some host := rule[index]!
        | throw <| IO.userError s!"coupled Adam host step {index + 1}: NaN"
      distances := distances.push (distance device torch[index]!)
      unless device == host && distance device torch[index]! ≤ tolerance do
        throw <| IO.userError
          s!"CUDA coupled Adam step {index + 1}: device {device}, host {host}, \
            torch {torch[index]!}"
    IO.println s!"  CUDA Adam with coupled weight decay: the host update's words, and \
      {distances.toList} units in the last place from torch.optim.Adam's"
  finally
    session.resetTape
    releaseAdam (← state.get)

/-- CUDA Adam with torch's coupled weight decay follows `torch.optim.Adam(weight_decay=0.5)` and
the host update (`checkCoupledAdamAt`), with the words of PyTorch 2.13.0 on the CPU
(`torch.optim.Adam(..., weight_decay=0.5, foreach=False)`): equal to them in binary64, and within
32 units in the last place in binary32 (measured: 0, 5, 17 and 22), where torch forms the bias
corrections and the step size in Python's binary64 and TorchLean rounds the powers in the
parameter's format (`CUDAAdamConfig.nextPower`). Decoupled weight decay at the same `λ` moves the
binary32 parameter by 838,860 units at the first step (`0.85` against `0.9`). -/
def checkCoupledAdam : IO Unit := do
  checkCoupledAdamAt (α := Float32) word32 0.1 0.9 0.999 1e-8 0.5 1
    #[0x3f666666, 0x3f4cd388, 0x3f334c34, 0x3f19d578] 32
  checkCoupledAdamAt (α := Float) word64 0.1 0.9 0.999 1e-8 0.5 1
    #[0x3feccccccd286d0c, 0x3fe99a70fec3a4a2, 0x3fe66986840f45aa, 0x3fe33aaf048bff66] 0

/-- Run every check of this file. -/
def run : IO Unit := do
  IO.println "=== CUDA trainer coverage ==="
  checkEvaluationMode
  checkParameterViews
  checkUnreachedParameters
  checkMixedBatchOptimizer (optim.adam { lr := 0.03 })
  checkMixedBatchOptimizer (optim.adamW { lr := 0.03, weightDecay := 0.1 })
  checkLargeBatchMean
  checkRunningMeanBits
  checkBatchNormState
  checkDisconnectedParameter
  checkOptimizerReset
  checkAdamEpsilon
  checkAdamCheckpointEpsilon
  checkAdamSpec
  checkCoupledAdam
  checkSnapshot
  checkDQNHuber

end Trainer
end CUDA
end TorchLeanTest
