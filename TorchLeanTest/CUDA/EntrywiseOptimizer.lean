/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session
public import TorchLeanTest.CUDA.HostOptimizer
public import TorchLeanTest.Harness

/-!
# Entrywise optimizers on the device

SGD, momentum SGD, AdaGrad, RMSProp and Adadelta run on CUDA as their entrywise rules
(`optim.Lanes.Rule`) on device buffers (`optim.Lanes.buffer`), with their state tensors on the
device. These checks are runtime regressions, not consequences of the optimizer theorems:

* `checkRules`: for each of them, the rule its runtime optimizer's `native?` returns, run for three
  steps on device buffers, has the words of the runtime optimizer's host update from the same
  parameters, gradients and initial state, at every parameter and state entry (a NaN matching any
  NaN), in binary32, binary16 and bfloat16 at fixtures with signed zeros, subnormals, values near
  the largest, infinities, NaNs and every scale from `2^-40` to `2^40`, so that squares overflow
  and the quotients and products of `normalizedUpdate` lose range; and in binary64 at the same
  fixtures, whose binary64 subnormals and least normal value make its quotients and products lose
  range too, where the device recovers them with its exact quotient (`Buffer.quotientAt`).
* `checkBinary64Recovery`: binary64 AdaGrad at the gradient `2^-600`, `lr = 2^1000` and
  `eps = 2^500`, whose quotient underflows: the host moves the parameter by the exact `-2^-100`, and
  the device rule has the host's words.
* `checkFlatSteps`: the CUDA trainer's step, which updates all its parameters as one flat batch
  (`Buffer.flatten`), has after each of four steps the parameter words of the host update applied
  to the trainer's gradient, for three parameters of different sizes.
* `checkDeviceResident`: a GRU trained on CUDA, a recurrent model, downloads and uploads as many
  bytes in a step with each of these optimizers, Adam, AdamW, Muon and SOAP (refreshing its bases
  at every step) as with plain SGD, so no gradient, parameter or state crosses to the host for the
  update, and the step moves the parameters.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.EntrywiseOptimizer
open TorchLean TorchLean.LibTorch

/-- One algorithm of each entrywise optimizer, at the binary64 settings `optim.Config` uses, and
one with a learning rate small enough that the product of `normalizedUpdate` loses range. -/
def algorithms : List (String × optim.Algorithm Float) :=
  [ ("SGD", .sgd { lr := 0.1 })
  , ("momentum SGD", .sgd { lr := 0.1, momentum := some 0.9 })
  , ("AdaGrad", .adagrad { lr := 0.1, eps := 1e-10 })
  , ("RMSProp", .rmsprop { lr := 0.01, alpha := 0.99, eps := 1e-8 })
  , ("RMSProp, small rate", .rmsprop { lr := 1e-30, alpha := 0.99, eps := 1e-8 })
  , ("Adadelta", .adadelta { lr := 1.0, rho := 0.9, eps := 1e-6 }) ]

/-- The words of a host tensor as the device holds it. -/
def words {α : Type} [Storage α] [TensorTransfer α] {s : Shape} (t : Tensor α s) :
    IO ByteArray := do
  (← TensorTransfer.toSomeBuffer (α := α) t).buffer.toBytesIO

/-- The host update of `algorithm` from `initial` over the gradients, through the runtime
optimizer's host step, and the same steps of the rule its `native?` returns on device buffers:
the number of entries compared, the number of NaN words that differ in sign or payload, and the
first entry where the words differ, if any. -/
def compareRule {α : Type} [Storage α] [Context α] [TensorTransfer α] [FromFloat α] {n : ℕ}
    (dtype : DType) (algorithm : optim.Algorithm α) (initial : Tensor α [n])
    (gradients : List (Tensor α [n])) : IO (ℕ × ℕ × Option String) := do
  let opt : optim.Optimizer α [[n]] := optim.Optimizer.ofAlgorithm algorithm
  let parameter ← Param.create initial
  let parameters : ParamList α [[n]] := .cons parameter .nil
  let mut state ← opt.init parameters
  let some (.entrywise rule) := opt.native? state
    | throw <| IO.userError "entrywise optimizer: the runtime optimizer has no entrywise rule"
  for gradient in gradients do
    state ← opt.step state parameters (.cons gradient .nil)
  let hostParameter ← Param.getHostValue parameter
  let some values := opt.stateValues?
    | throw <| IO.userError "entrywise optimizer: the runtime optimizer lists no state values"
  let hostState := match values state with
    | [entry] => entry.tensors
    | _ => []
  -- The rule on device buffers.
  let some flatten := TensorTransfer.toFloatArray? (α := α)
    | throw <| IO.userError "entrywise optimizer: no native conversion"
  let toFloat (x : α) : Float := (flatten (s := []) (Tensor.scalar x)).get! 0
  let lanes := optim.Lanes.buffer (α := α) toFloat
  let mut deviceParameter := (← TensorTransfer.toSomeBuffer (α := α) initial).buffer
  let zeros ← Buffer.zerosLikeIO deviceParameter
  let mut deviceState : Fin rule.slots → Buffer := fun _ => zeros
  for gradient in gradients do
    let g := (← TensorTransfer.toSomeBuffer (α := α) gradient).buffer
    let (next, updated) := rule.step lanes deviceState deviceParameter g
    deviceState := next
    deviceParameter := updated
  unless hostState.length == rule.slots do
    throw <| IO.userError s!"entrywise optimizer: the host lists {hostState.length} state \
      tensors and the rule has {rule.slots}"
  let mut entries := 0
  let mut payloads := 0
  let pairs : List (String × ByteArray × ByteArray) :=
    ("parameter", ← deviceParameter.toBytesIO, ← words hostParameter) ::
      (← (hostState.zip (List.ofFn deviceState)).mapIdxM fun k (⟨_, host⟩, device) => do
        pure (s!"state tensor {k}", ← device.toBytesIO, ← words host))
  for (label, device, host) in pairs do
    let (mismatch, nans) := HostOptimizer.compare dtype device host
    payloads := payloads + nans
    entries := entries + device.size / dtype.bytes
    if let some (i, d, h) := mismatch then
      return (entries, payloads, some s!"{label}, entry {i}: device word {d}, host word {h}")
  pure (entries, payloads, none)

/-- `compareRule` of every algorithm of `algorithms` in the scalar `α` of `dtype`, over three
steps from fixtures of 257 entries. -/
def checkRulesAt (α : Type) [Storage α] [Context α] [TensorTransfer α] [FromFloat α]
    (dtype : DType) : IO (ℕ × ℕ) := do
  let tensor (seed : ℕ) : IO (Tensor α [257]) := do
    let values := HostOptimizer.values 257 seed
    TensorTransfer.ofFloatTensor (Tensor.ofFn fun i : Fin 257 => values[i.val]!)
  let initial ← tensor 1
  let gradients ← [2, 3, 4].mapM tensor
  let mut entries := 0
  let mut payloads := 0
  for (name, algorithm) in algorithms do
    let (counted, nans, mismatch) ← compareRule dtype (algorithm.map (ofFloat (α := α))) initial
      gradients
    if let some where_ := mismatch then
      throw <| IO.userError s!"entrywise optimizer {name} in {repr dtype}: {where_}"
    entries := entries + counted
    payloads := payloads + nans
  pure (entries, payloads)

/-- Binary64 AdaGrad from a zero parameter of four entries at the gradient `2^-600`, with
`lr = 2^1000` and `eps = 2^500`: the square of the gradient and the quotient `2^-600 / 2^500`
underflow to zero, and the host recovers the exact update `2^-600 · 2^1000 / 2^500 = 2^-100`
(`optim.Optimizer.normalizedUpdate`). The device rule must have the host's words; the ordinary
device value would leave the parameter at `0`. -/
def checkBinary64Recovery : IO Unit := do
  let algorithm : optim.Algorithm Float :=
    .adagrad { lr := (1 : Float).scaleB 1000, eps := (1 : Float).scaleB 500 }
  let initial : Tensor Float [4] := Tensor.ofFn fun _ => 0
  let gradient : Tensor Float [4] := Tensor.ofFn fun _ => (1 : Float).scaleB (-600)
  let opt : optim.Optimizer Float [[4]] := optim.Optimizer.ofAlgorithm algorithm
  let parameter ← Param.create initial
  let parameters : ParamList Float [[4]] := .cons parameter .nil
  discard <| opt.step (← opt.init parameters) parameters (.cons gradient .nil)
  let host := Tensor.toArray (← Param.getHostValue parameter)
  unless host.all (·.toBits == (-(1 : Float).scaleB (-100)).toBits) do
    throw <| IO.userError s!"binary64 AdaGrad: the host update is {host}, not -2^-100"
  let (_, _, mismatch) ← compareRule .float64 algorithm initial [gradient]
  if let some where_ := mismatch then
    throw <| IO.userError s!"binary64 AdaGrad with an underflowing quotient: {where_}"

/-- `checkRulesAt` in binary32, binary64, binary16 and bfloat16. -/
def checkRules : IO (ℕ × ℕ) := do
  let (a, p) ← checkRulesAt Float32 .float32
  let (b, q) ← checkRulesAt Float .float64
  let (c, r) ← checkRulesAt FloatLib.Floats.Native.Half .float16
  let (d, t) ← checkRulesAt FloatLib.Floats.Native.BFloat16 .bfloat16
  pure (a + b + c + d, p + q + r + t)

/-- The parameter shapes of `flatLoss`: three sizes whose 512-byte blocks leave padding between
them in a flat batch. -/
abbrev flatShapes : List Shape := [[3], [5], [131]]

/-- The sum of the mean squared distances of three parameters to constants: the loss of
`checkFlatSteps`, whose gradient at each parameter is nonzero away from its constant. -/
def flatLoss : ∀ {m : Type → Type}, [Monad m] → [Ops (m := m) (α := Float)] →
    Ops.Ref m Float [3] → Ops.Ref m Float [5] → Ops.Ref m Float [131] → m (Ops.Ref m Float []) :=
  fun {m} _ _ a b c => do
    let ta ← Ops.const (m := m) (α := Float) (Tensor.full [3] 0.25)
    let tb ← Ops.const (m := m) (α := Float) (Tensor.full [5] (-1.5))
    let tc ← Ops.const (m := m) (α := Float) (Tensor.full [131] 3.0)
    let la ← Loss.mse a ta
    let lb ← Loss.mse b tb
    let lc ← Loss.mse c tc
    let lab ← Ops.apply (m := m) .add (la, lb, ())
    Ops.apply (m := m) .add (lab, lc, ())

/-- The trainer's own step on CUDA, which runs every parameter of a batch as one flat buffer,
against the host update applied to the trainer's gradient at the same parameters: for every
setting of `algorithms`, four steps on `flatLoss`, the parameters compared word for word after
each. -/
def checkFlatSteps : IO Unit := do
  for (name, algorithm) in algorithms do
    let initial : TensorPack Float flatShapes :=
      .cons (Tensor.ofFn fun i : Fin 3 => i.val.toFloat - 1)
        (.cons (Tensor.ofFn fun i : Fin 5 => (i.val.toFloat + 1) / 3)
          (.cons (Tensor.ofFn fun i : Fin 131 => (i.val.toFloat - 65) / 16) .nil))
    let makeTrainer := ScalarTrainer.create (α := Float) (δ := Float) (paramShapes := flatShapes)
      (inputShapes := []) (dataInputShapes := [])
      (options := { backend := .maintained Backend.Device.cuda })
      (loss := fun {m} _ _ a b c => flatLoss (m := m) a b c)
    let .cons a (.cons b (.cons c .nil)) := initial
    let trainer ← makeTrainer a b c
    let some step := trainer.step?
      | throw <| IO.userError "entrywise optimizer: the CUDA trainer has no step of its own"
    let opt : optim.Optimizer Float flatShapes := optim.Optimizer.ofAlgorithm algorithm
    let host : ParamList Float flatShapes :=
      .cons (← Param.create a) (.cons (← Param.create b) (.cons (← Param.create c) .nil))
    let mut state ← opt.init host
    let some kernel := opt.native? state
      | throw <| IO.userError s!"entrywise optimizer {name}: no device update"
    for k in [0:4] do
      let gradients ← (trainer.gradFn : IO (TensorPack Float flatShapes))
      state ← opt.step state host gradients
      -- A tensor pack where the step takes `ScalarTrainer.Inputs`: the coercion applies.
      discard <| step (.native kernel) #[((.nil : TensorPack Float []), .nil)] false
      unless (← trainer.getState).bits == (← ParamList.values host).bits do
        throw <| IO.userError s!"entrywise optimizer {name}: after step {k + 1} the CUDA \
          trainer's parameters are not the host update's"

/-- A GRU of 4 steps of 3 inputs and 2 hidden units, and one sample for it. -/
def gru : nn.Builder (nn.Sequential [4, 3] [4, 2]) := nn.gru 4 3 2

/-- The GRU's sample. -/
def sample : Sample.Supervised Float [4, 3] [4, 2] :=
  { input := Tensor.ofCoordFn fun (⟨i, _⟩, ⟨j, _⟩, _) => (i.toFloat - j.toFloat) / 4
    target := Tensor.ofCoordFn fun (⟨i, _⟩, ⟨j, _⟩, _) => (i.toFloat + j.toFloat) / 8 }

/-- The bytes downloaded and uploaded by two batch steps of the GRU on CUDA with `optimizer`,
after a first step, and whether those steps changed the state. -/
def stepTraffic (optimizer : optim.Config) : IO (ℕ × ℕ × Bool) := do
  let trainer := Trainer.create gru { backend := .maintained Backend.Device.cuda, optimizer }
  let session ← trainer.open
  session.step (batch := true) #[sample, sample]
  let before ← session.state
  let downloaded ← nativeCounter .downloadBytes
  let uploaded ← nativeCounter .uploadBytes
  session.step (batch := true) #[sample, sample]
  session.step (batch := true) #[sample, sample]
  let downloads := (← nativeCounter .downloadBytes) - downloaded
  let uploads := (← nativeCounter .uploadBytes) - uploaded
  let after ← session.state
  pure (downloads, uploads, before.bits != after.bits)

/-- `checkDeviceResident` as the module docstring states it: the traffic of the steps of every
entrywise optimizer, Adam, AdamW, Muon and SOAP, against plain SGD's. -/
def checkDeviceResident : IO (ℕ × ℕ) := do
  let (sgdDown, sgdUp, _) ← stepTraffic (optim.sgd { lr := 0.1 })
  let configs : List (String × optim.Config) :=
    [ ("SGD", optim.sgd { lr := 0.1 })
    , ("momentum SGD", optim.sgd { lr := 0.1, momentum := some 0.9 })
    , ("AdaGrad", optim.adagrad { lr := 0.1 })
    , ("RMSProp", optim.rmsprop { lr := 0.01 })
    , ("Adadelta", optim.adadelta {})
    , ("Adam", optim.adam { lr := 0.01 })
    , ("AdamW", optim.adamW { lr := 0.01 })
    , ("Muon", optim.muon {})
    , ("SOAP", optim.soap { preconditionFrequency := 1 }) ]
  for (name, config) in configs do
    let (down, up, moved) ← stepTraffic config
    unless down == sgdDown && up == sgdUp do
      throw <| IO.userError s!"optimizer {name} on a CUDA GRU: two steps downloaded \
        {down} bytes and uploaded {up}, against {sgdDown} and {sgdUp} for plain SGD"
    unless moved do
      throw <| IO.userError s!"optimizer {name} on a CUDA GRU: the steps left the state"
  pure (sgdDown, sgdUp)

/-- The GPU checks of the module docstring. -/
def run : IO Unit := do
  IO.println "=== Entrywise optimizers on the device ==="
  let (entries, payloads) ← checkRules
  checkBinary64Recovery
  checkFlatSteps
  IO.println s!"  {algorithms.length} settings of SGD, momentum SGD, AdaGrad, RMSProp and \
    Adadelta over three steps: the device rule has the host update's words at {entries} \
    entries in binary32, binary64, binary16 and bfloat16 ({payloads} NaN words differ in sign \
    or payload)"
  IO.println s!"  three parameters of 3, 5 and 131 entries as one flat batch, four steps of each \
    setting: the CUDA trainer's parameters have the words of the host update of its gradients"
  let (down, up) ← checkDeviceResident
  IO.println s!"  a CUDA GRU: two steps with each entrywise optimizer, Adam, AdamW and Muon move \
    {down} bytes to the host and {up} to the device, as plain SGD's do"

end TorchLeanTest.CUDA.EntrywiseOptimizer
