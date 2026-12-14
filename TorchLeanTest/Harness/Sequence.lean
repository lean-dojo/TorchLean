/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Ops.Pure
public import TorchLean.NN.ScalarTrainer.EagerOps
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session
public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Tensor.Context.Rational
public import TorchLeanTest.Harness
public import TorchLeanTest.Harness.Model

/-!
# Comparison against binary128 reference computations

These checks compare a model's `Float` (binary64) computation with the same model evaluated in
binary128 (`Wide`): the `Float` forward pass against the binary128 forward pass, the `Float` tape
gradients against the binary128 tape gradients, and the binary128 tape gradients against binary128
central differences. `learn` adds a training check on a small task, on the CPU and on CUDA.

The reference evaluates the same definitions on the same inputs. Every binary64 value is exactly
representable in binary128, so the inputs convert without error and the two runs differ only in
rounding. In binary128 the scalar operations behind the registered operators (`TorchLean.Op`) are
correctly rounded, division, square root, `exp` and `log` among them. The exceptions are `sin`,
`cos`, `sinh`, `cosh` and `tanh`, which are FloatLib's deterministic approximations and carry no
accuracy theorem (`TorchLean.Tensor.ConfiguredBinary`). Each comparison converts both values
exactly to rationals and bounds the difference entry by entry, relative to `1 + |reference|`.

For `f = ⟪cotangent, model⟫` and a seeded direction `v` in one tensor, the central difference
`(f (x + h v) - f (x - h v)) / 2h` differs from the directional derivative by a truncation error
of `h² / 6` times a third derivative of `f` along `v`, plus the rounding error of the two
evaluations divided by `h`. In binary128 at `h = 2⁻²⁴` these are about `10⁻¹⁵` and `10⁻²⁷` for the
small models here. That is a much tighter check than a binary64 central difference allows, since
there the rounding term dominates long before the truncation term is this small.

`programLayer` wraps a model written as a function on references, such as the
`TorchLean.Recurrent` compositions, as a one-layer `nn.Sequential`, so that these checks and the
trainer apply to it.

`learn` trains a model on the CPU with Adam at learning rate `0.05` for 200 steps
(`Harness.Model.trainSession`), checks that the loss fell below half its initial value and below
a threshold (and, for classifiers, that every counted row is classified correctly), and returns a
check for the CUDA suite to run: the first `cudaSteps` steps on CUDA against the same steps on the
CPU.
-/

@[expose] public section

namespace TorchLeanTest.Harness.Sequence

open TorchLean TorchLean.Tensor Ops
open TorchLeanTest.Harness.Model
  (Exact Learned argmaxRows cast castPack cudaSteps exactPack exactTensor trainSession)

variable {β : Type} [Storage β] [Exact β]

/-- The exact values of the entries of `t`, row-major. -/
def values {s : Shape} (t : Tensor β s) : Array (Option Rat) :=
  t.toArray.map Exact.toRat?

/-- The exact values of the entries of every tensor of a pack, tensor after tensor. -/
def packValues : {ss : List Shape} → TensorPack β ss → Array (Array (Option Rat))
  | [], .nil => #[]
  | _ :: _, .cons t ts => #[values t] ++ packValues ts

/-- The absolute value of a rational. -/
def absRat (q : Rat) : Rat := if q < 0 then -q else q

/-- A rational as the nearest `Float`, for messages. -/
def asFloat (q : Rat) : Float := (q : Float)

/-- `x` in scientific notation with three significant digits, such as `1.25e-15`, for gaps and
losses far below the six decimals of `Float.toString`. -/
def scientific (x : Float) : String :=
  if x == 0 || !x.isFinite then toString x
  else
    let sign := if x < 0 then "-" else ""
    let a := Float.abs x
    let l := Float.floor (Float.log10 a)
    let e : Int := if l < 0 then -((-l).toUInt64.toNat : Int) else (l.toUInt64.toNat : Int)
    let digits := (Float.round (a / Float.pow 10 l * 100)).toUInt64.toNat
    -- A mantissa that rounds up to `10.0` moves to the next power of ten.
    let (digits, e) := if digits ≥ 1000 then (digits / 10, e + 1) else (digits, e)
    let fraction := toString (digits % 100)
    s!"{sign}{digits / 100}.{if fraction.length < 2 then "0" ++ fraction else fraction}e{e}"

/-- Fail with `label` unless `actual` and `expected` have the same number of entries, every entry
finite, and `|a - e| ≤ tolerance * (1 + |e|)` at every index. The largest of those relative gaps,
`0` for no entries. -/
def assertClose (label : String) (actual expected : Array (Option Rat)) (tolerance : Rat) :
    IO Rat := do
  unless actual.size == expected.size do
    throw <| IO.userError s!"{label}: {actual.size} entries, expected {expected.size}"
  let mut worst : Rat := 0
  for i in [0:actual.size] do
    match actual[i]!, expected[i]! with
    | some a, some e =>
        let gap := absRat (a - e) / (1 + absRat e)
        if gap > worst then worst := gap
        if gap > tolerance then
          throw <| IO.userError <|
            s!"{label}: entry {i} is {asFloat a}, expected {asFloat e}, " ++
              s!"relative gap {scientific (asFloat gap)} above {scientific (asFloat tolerance)}"
    | _, _ => throw <| IO.userError s!"{label}: entry {i} is not finite"
  pure worst

/-- `assertClose` on two packs, tensor by tensor, naming the tensor that differs. -/
def assertPacksClose (label : String) (actual expected : Array (Array (Option Rat)))
    (tolerance : Rat) : IO Rat := do
  unless actual.size == expected.size do
    throw <| IO.userError s!"{label}: {actual.size} tensors, expected {expected.size}"
  let mut worst : Rat := 0
  for i in [0:actual.size] do
    let gap ← assertClose s!"{label}, tensor {i}" actual[i]! expected[i]! tolerance
    if gap > worst then worst := gap
  pure worst

/-- `Σ cᵢ yᵢ` exactly, or `none` when an entry is not finite or the sizes differ. -/
def pairing (c y : Array (Option Rat)) : Option Rat := do
  unless c.size == y.size do none
  let mut total : Rat := 0
  for i in [0:c.size] do
    total := total + (← c[i]!) * (← y[i]!)
  pure total

/-! ## Data -/

/-- The `i`-th value of seeded stream `seed`: a multiple of `1 / 64` in `[-1, 1]`, exact in every
binary format here. -/
def seeded (seed i : Nat) : Rat :=
  let n := (seed * 7919 + i * 104729 + (seed * i) * 31 + 12345) % 129
  ((n : Int) - 64 : Rat) / 64

/-- A `Float` tensor of seeded values in `[-scale, scale]`. -/
def seededTensor (s : Shape) (seed : Nat) (scale : Float := 1) : Tensor Float s :=
  Tensor.ofFlatFn fun i => scale * (seeded seed i.val : Float)

/-- The tokens `values`, row-major, as a tensor of shape `s` of indices below `width`, for
`Tensor.oneHot`: an error unless there are `Shape.size s` of them, each below `width`
(`Tensor.checkIndices`). -/
def tokens (width : Nat) (s : Shape) (values : Array Nat) :
    Except String (Tensor (Fin width) s) := do
  unless values.size = Shape.size s do
    throw s!"{values.size} tokens for the {Shape.size s} entries of {s}"
  Tensor.checkIndices width (Tensor.ofFlatFn (s := s) fun ⟨i, _⟩ => values[i]!)


/-! ## Models from reference functions -/

/-- The one-layer model of `nn.Layer.ofForward`: state `shapes`, initialized to `init`, and a
forward that runs `body` on its state and its input in both modes. -/
def programLayer {σ τ : Shape} (kind : String) (shapes : List Shape)
    (init : TensorPack Float shapes)
    (body : ∀ {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m]
      [Ops (m := m) (α := α)],
      Pack (Ref (m := m) (α := α)) shapes → Ref (m := m) (α := α) σ →
        m (Ref (m := m) (α := α) τ)) :
    nn.Sequential σ τ :=
  nn.Sequential.fromLayer (nn.Layer.ofForward kind shapes init body)

/-- A pack of seeded `Float` tensors, the `k`-th from stream `seed + k`, scaled by `scale`. -/
def seededPack (scale : Float) (seed : Nat) : (ss : List Shape) → TensorPack Float ss
  | [] => .nil
  | s :: ss => .cons (seededTensor s seed scale) (seededPack scale (seed + 1) ss)

/-! ## Forward and gradients -/

/-- The meaning of `model` on `x` from `state` in evaluation mode: `forwardState` under the pure
interpreter in `β`. -/
def evaluate [Context β] {σ τ : Shape} (model : nn.Sequential σ τ)
    (state : TensorPack β model.stateShapes) (x : Tensor β σ) : Tensor β τ :=
  model.forwardState (m := Id) .eval state x

/-- The output of `forward` on `x` from `state` (each an input leaf that requires a gradient)
recorded on a new eager session of `device`, and the gradients of `⟪cotangent, output⟫` with respect
to every state tensor and to `x`, by the session's reverse sweep. -/
def gradientsOn [Context β] [TensorTransfer β] {ss : List Shape} {σ τ : Shape}
    (forward : Session β → Pack (fun s => TensorRef β s) ss → TensorRef β σ →
      IO (TensorRef β τ))
    (state : TensorPack β ss) (x : Tensor β σ) (cotangent : Tensor β τ)
    (device : Backend.Device := .cpu) : IO (Tensor β τ × TensorPack β ss × Tensor β σ) := do
  let session ← Session.create (α := β) { backend := .maintained device }
  let refs ← Pack.mapM (m := IO) (F := fun s => Tensor β s) (G := fun s => TensorRef β s)
    (fun t => session.input t (requiresGrad := true)) state
  let input ← session.input x (requiresGrad := true)
  let y ← forward session refs input
  let value ← session.getValue y
  let grads ← session.backwardDenseAll y cotangent
  let stateGrads ← Pack.mapM (m := IO) (F := fun s => TensorRef β s) (G := fun s => Tensor β s)
    (fun r => Session.grad grads r) refs
  pure (value, stateGrads, ← Session.grad grads input)

/-- The value of `f` on `x` on a new eager session of `device` and the input pullback of
`cotangent` (`gradientsOn` with no state), as arrays. -/
def pullback [Context β] [TensorTransfer β] {σ τ : Shape} (device : Backend.Device)
    (f : TensorRef β σ → SessionM β (TensorRef β τ)) (x : Tensor β σ) (cotangent : Tensor β τ) :
    IO (Array β × Array β) := do
  let (value, _, grad) ← gradientsOn (ss := []) (fun session _ input => (f input).run session)
    .nil x cotangent device
  pure (Tensor.toArray value, Tensor.toArray grad)

/-- The output of `model` on `x` from `state` recorded on an eager tape on `device`, and the
gradients of `⟪cotangent, output⟫` with respect to every state tensor and to `x`
(`gradientsOn`). -/
def tapeGradients [Context β] [TensorTransfer β] {σ τ : Shape} (model : nn.Sequential σ τ)
    (state : TensorPack β model.stateShapes) (x : Tensor β σ) (cotangent : Tensor β τ)
    (device : Backend.Device := .cpu) :
    IO (Tensor β τ × TensorPack β model.stateShapes × Tensor β σ) :=
  gradientsOn (fun session refs input =>
      (nn.Sequential.forwardState (m := SessionM β) (α := β) model .eval refs input).run session)
    state x cotangent device

/-- `t` plus `step` times the seeded direction `k`. -/
def shift [Add β] [Mul β] [RatCast β] {s : Shape} (k : Nat) (step : β) (t : Tensor β s) :
    Tensor β s :=
  Tensor.ofFlatFn fun i => Tensor.getFlat t i + step * (seeded (1000 + k) i.val : β)

/-- The seeded direction `k` on `s`, exactly. -/
def direction (s : Shape) (k : Nat) : Array (Option Rat) :=
  (Array.range s.size).map fun i => some (seeded (1000 + k) i)

/-- `state` with tensor `k` (counting from `start`) shifted by `step` along direction `k`. -/
def shiftPack [Add β] [Mul β] [RatCast β] (k : Nat) (step : β) :
    {ss : List Shape} → Nat → TensorPack β ss → TensorPack β ss
  | [], _, .nil => .nil
  | _ :: _, j, .cons t ts =>
      .cons (if j = k then shift k step t else t) (shiftPack k step (j + 1) ts)

/-- Fail with `label` unless, for every tensor `k` of `shapes`, the central difference
`(objective k h - objective k (-h)) / 2h` is within `tolerance` of the directional derivative
`⟪gradients[k], direction k⟫`, relative to `1 + |central difference|`, where `objective k t` is the
objective with tensor `k` shifted by `t` along `direction k` (`shift`, `shiftPack`). The largest
of those gaps. -/
def assertCentralDifferences [Neg β] (label : String) (shapes : List Shape)
    (gradients : Array (Array (Option Rat))) (objective : Nat → β → IO Rat) (h : β)
    (tolerance : Rat) : IO Rat := do
  let some hExact := Exact.toRat? h
    | throw <| IO.userError s!"{label}: the step is not finite"
  unless 0 < hExact do
    throw <| IO.userError s!"{label}: the step is {hExact} in {Exact.name (β := β)}"
  let mut worst : Rat := 0
  for k in [0:shapes.length] do
    let central := ((← objective k h) - (← objective k (-h))) / (2 * hExact)
    let some derivative := pairing gradients[k]! (direction (shapes.getD k []) k)
      | throw <| IO.userError s!"{label}: a {Exact.name (β := β)} gradient is not finite"
    let gap := absRat (derivative - central) / (1 + absRat central)
    if gap > tolerance then
      throw <| IO.userError <|
        s!"{label}: along tensor {k} the {Exact.name (β := β)} gradient gives " ++
          s!"{asFloat derivative}, the central difference {asFloat central}, relative gap " ++
          s!"{scientific (asFloat gap)} above {scientific (asFloat tolerance)}"
    if gap > worst then worst := gap
  pure worst

/-- What `checkModel` measured: the largest relative gaps of the forward, of the `Float` tape
gradients against the reference tape, and of the reference tape's directional derivatives against
central differences. -/
structure Report where
  /-- `Float` forward against the reference forward. -/
  forward : Rat
  /-- `Float` tape gradients against the reference tape. -/
  gradient : Rat
  /-- Reference tape directional derivatives against central differences. -/
  difference : Rat

/-- Check `model` at `state` and `x` against the same model in `β`:

- the `Float` forward under the pure interpreter and on the tape is within `forwardTolerance` of
  the forward in `β`;
- the `Float` tape gradient of `⟪cotangent, output⟫` with respect to every state tensor, and to
  `x` when `inputDifferentiable`, is within `gradientTolerance` of the tape gradient in `β`;
- along a seeded direction in each of those tensors, the derivative from the tape in `β` is within
  `differenceTolerance` of the central difference of `⟪cotangent, output⟫` in `β` at step `step`.

Every gap is relative to `1 + |reference|`. -/
def checkModel [Context β] [TensorTransfer β]
    {σ τ : Shape} (label : String) (model : nn.Sequential σ τ)
    (state : TensorPack Float model.stateShapes) (x : Tensor Float σ) (cotangent : Tensor Float τ)
    (forwardTolerance gradientTolerance differenceTolerance : Rat)
    (step : Rat := 1 / 16777216) (inputDifferentiable : Bool := true) : IO Report := do
  let referenceState : TensorPack β model.stateShapes :=
    castPack (← exactPack s!"{label}: the state" state)
  let referenceInput : Tensor β σ := cast (← exactTensor s!"{label}: the input" x)
  let referenceCotangent : Tensor β τ := cast (← exactTensor s!"{label}: the cotangent" cotangent)
  let expected := values (evaluate model referenceState referenceInput)
  let forward ← assertClose s!"{label}: Float forward against {Exact.name (β := β)}"
    (values (evaluate model state x)) expected forwardTolerance
  let (taped, stateGrads, inputGrad) ← tapeGradients model state x cotangent
  discard <| assertClose s!"{label}: Float tape forward against {Exact.name (β := β)}"
    (values taped) expected forwardTolerance
  let (_, referenceStateGrads, referenceInputGrad) ←
    tapeGradients model referenceState referenceInput referenceCotangent
  let mut gradient ← assertPacksClose
    s!"{label}: Float tape state gradients against {Exact.name (β := β)}"
    (packValues stateGrads) (packValues referenceStateGrads) gradientTolerance
  if inputDifferentiable then
    let gap ← assertClose s!"{label}: Float tape input gradient against {Exact.name (β := β)}"
      (values inputGrad) (values referenceInputGrad) gradientTolerance
    if gap > gradient then gradient := gap
  let weights := values referenceCotangent
  let objective (state : TensorPack β model.stateShapes) (x : Tensor β σ) : IO Rat :=
    match pairing weights (values (evaluate model state x)) with
    | some value => pure value
    | none => throw <| IO.userError s!"{label}: a {Exact.name (β := β)} output is not finite"
  let tensorCount := model.stateShapes.length
  let (shapes, gradients) :=
    if inputDifferentiable then
      (model.stateShapes ++ [σ], (packValues referenceStateGrads).push (values referenceInputGrad))
    else (model.stateShapes, packValues referenceStateGrads)
  let difference ← assertCentralDifferences label shapes gradients
    (fun k t =>
      if k < tensorCount then objective (shiftPack k t 0 referenceState) referenceInput
      else objective referenceState (shift k t referenceInput))
    (step : β) differenceTolerance
  pure { forward, gradient, difference }

/-- The report as a line of the suite's output. -/
def Report.describe (report : Report) : String :=
  s!"forward {scientific (asFloat report.forward)}, tape gradients " ++
    s!"{scientific (asFloat report.gradient)}, central differences " ++
    s!"{scientific (asFloat report.difference)}"

/-! ## Training -/

/-- The trainer of `fit`: `model` in binary64 on `device` with Adam at learning rate `0.05`. -/
def fitTrainer {M : Type 1} {σ τ : Shape} {indices : Option Nat} [Trainer.ToModel M σ τ indices]
    (model : M) (objective : autograd.Model.Loss τ (.value τ)) (device : Backend.Device := .cpu) :
    TorchLean.Trainer σ τ (.value τ) indices :=
  Trainer.create model
    { objective, optimizer := optim.adam { lr := 0.05 }, backend := .maintained device,
      precision := .binary64 }

/-- Train `model` on `samples` on `device` with Adam at learning rate `0.05` for `steps` steps, one
update per step on the batch of all the samples (`trainSession`). -/
def fit {M : Type 1} {σ τ : Shape} {indices : Option Nat} [Trainer.ToModel M σ τ indices]
    (model : M) (objective : autograd.Model.Loss τ (.value τ))
    (samples : Array (Sample.Supervised (Sample.Entry Float indices) σ τ Float))
    (steps : Nat := 200)
    (device : Backend.Device := .cpu) : IO (Learned (fitTrainer model objective device)) :=
  trainSession (fitTrainer model objective device) samples steps

/-- What two runs of one training are compared on: the final loss of `run`, its session's outputs
on `samples`, in order, and its final parameters and buffers as binary64 values, tensor after
tensor. -/
def outcome {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    {trainer : TorchLean.Trainer σ τ target indices}
    (run : Learned trainer) (samples : Array (target.Sample Float σ indices)) :
    IO (Float × Array (Tensor Float τ) × Array FloatArray) := do
  pure (run.after, ← samples.mapM (run.session.predict ·.input), ← run.session.stateValues)

/-- Fail with `label` unless two training runs, each given by its final loss, its outputs on the
samples and its final state (`outcome`), end with final losses, outputs and, with `parameters`,
states within `tolerance` of each other, relative to `1 + |cpu|`. The largest gap among those
compared, and the largest gap of the states. -/
def assertSameTraining {τ : Shape} (label : String)
    (cuda cpu : Float × Array (Tensor Float τ) × Array FloatArray) (tolerance : Float)
    (parameters : Bool := true) : IO (Float × Float) := do
  let gap (a b : Float) := Float.abs (a - b) / (1 + Float.abs b)
  let ((cudaLoss, cudaOutputs, cudaState), (cpuLoss, cpuOutputs, cpuState)) := (cuda, cpu)
  let mut worst := gap cudaLoss cpuLoss
  unless worst ≤ tolerance do
    throw <| IO.userError s!"{label}: final loss {cudaLoss} on CUDA and {cpuLoss} on the CPU"
  unless cudaOutputs.size == cpuOutputs.size do
    throw <| IO.userError <|
      s!"{label}: {cudaOutputs.size} outputs, expected {cpuOutputs.size}"
  for n in [0:cpuOutputs.size] do
    let (a, b) := (cudaOutputs[n]!.toArray, cpuOutputs[n]!.toArray)
    for j in [0:b.size] do
      let g := gap a[j]! b[j]!
      unless g ≤ tolerance do
        throw <| IO.userError <|
          s!"{label}: output {n}, entry {j} is {a[j]!} on CUDA and {b[j]!} on the CPU"
      if g > worst then worst := g
  let mut stateGap : Float := 0
  unless cudaState.size == cpuState.size do
    throw <| IO.userError s!"{label}: {cudaState.size} state tensors, expected {cpuState.size}"
  for i in [0:cpuState.size] do
    let (a, b) := (cudaState[i]!, cpuState[i]!)
    unless a.size == b.size do
      throw <| IO.userError s!"{label}: state tensor {i} has {a.size} entries, expected {b.size}"
    for j in [0:b.size] do
      let g := gap (a.get! j) (b.get! j)
      unless !parameters || g ≤ tolerance do
        throw <| IO.userError <|
          s!"{label}: state tensor {i}, entry {j} is {a.get! j} on CUDA and {b.get! j} on the " ++
            s!"CPU"
      if g > stateGap then stateGap := g
  pure (if parameters then max worst stateGap else worst, stateGap)

/-- The rows of `classes` scores of the `predictions`, one per sample, whose largest entry is the
target's (`argmaxRows`), among the rows `(sample, row)` that `counted` keeps, and the number
of rows kept. An error unless `classes` is the extent of the last axis of `τ`, `τ` has a row and
there is one prediction per sample. -/
def correctRows {σ τ : Shape} {γ : Type} [Storage γ] (classes : Nat)
    (samples : Array (Sample.Supervised γ σ τ Float))
    (predictions : Array (Tensor Float τ)) (counted : Nat → Nat → Bool) :
    Except String (Nat × Nat) := do
  unless τ.getLast? == some classes do
    throw s!"{classes} classes, but the rows of {τ} have {τ.getLastD 0} entries"
  unless 0 < τ.size do
    throw s!"{τ} has no rows"
  unless samples.size == predictions.size do
    throw s!"{predictions.size} predictions of {samples.size} samples"
  let mut correct := 0
  let mut total := 0
  for n in [0:samples.size], sample in samples, prediction in predictions do
    let chosen ← argmaxRows prediction
    let target ← argmaxRows sample.target
    for r in [0:chosen.size] do
      if counted n r then
        total := total + 1
        if chosen[r]! == target[r]! then
          correct := correct + 1
  pure (correct, total)

/-- The largest gap, relative to `1 + |cpu|`, between the final loss, outputs and parameters of
the CPU and CUDA runs of `cudaSteps` steps. Over twenty steps the recurrent models' gaps stay below
`10⁻¹⁴` (about 60 units of `2⁻⁵³`), and `10⁻¹²` still catches a kernel that is wrong in one entry
by more than rounding. A model whose outputs read parameters with gradients tiny next to Adam's
`ε` (see `compareOnCUDA`), whose steps amplify the backends' rounding, can need a wider bound. -/
def cudaTolerance : Float := 1e-12

/-- The first `cudaSteps` steps of `fit` on the CPU, run here, and the check, for the CUDA thread to
run, that the same steps on CUDA end within `tolerance` (by default `cudaTolerance`) of them in the
loss, the outputs on the samples and, with `parameters`, the parameters.

Adam divides each step by the root of a running mean of the squared gradients plus `ε = 10⁻⁸`. A
parameter whose exact gradient is zero, such as an attention key bias (the softmax ignores a shift
common to a row's scores) or a key weight on a feature that every key shares, gets rounding noise
as its gradient, different on the two backends, and Adam turns noise far below `ε` into steps of
`lr · noise / ε`. Such parameters drift apart by far more than rounding without changing the
model's outputs. For a model that has them, `parameters := false` compares the loss and the
outputs, where every other parameter enters, and the parameter gap is reported. -/
def compareOnCUDA {M : Type 1} {σ τ : Shape} {indices : Option Nat}
    [Trainer.ToModel M σ τ indices] (label : String) (model : M)
    (objective : autograd.Model.Loss τ (.value τ))
    (samples : Array (Sample.Supervised (Sample.Entry Float indices) σ τ Float))
    (parameters : Bool := true) (tolerance : Float := cudaTolerance) : IO (IO Unit) := do
  let cpu ← outcome (← fit model objective samples cudaSteps) samples
  pure do
    let cuda ← outcome (← fit model objective samples cudaSteps .cuda) samples
    let (gap, stateGap) ←
      assertSameTraining s!"{label} training on CUDA" cuda cpu tolerance parameters
    IO.println <| s!"  {label} training on CUDA: passed (largest gap {scientific gap}" ++
      (if parameters then ")" else s!", parameters {scientific stateGap})")

/-- Train `model` on the CPU and fail unless the loss falls below half and below `threshold` and,
for `classes > 0`, the extent of the last axis of `τ`, `counted` keeps a row and every row it keeps
is classified right (`correctRows`). Returns the check of `compareOnCUDA` with `parameters` and
`tolerance` for the CUDA thread. -/
def learn {M : Type 1} {σ τ : Shape} {indices : Option Nat} [Trainer.ToModel M σ τ indices]
    (label : String) (model : M)
    (objective : autograd.Model.Loss τ (.value τ))
    (samples : Array (Sample.Supervised (Sample.Entry Float indices) σ τ Float))
    (threshold : Float) (classes : Nat := 0) (counted : Nat → Nat → Bool := fun _ _ => true)
    (parameters : Bool := true) (tolerance : Float := cudaTolerance) : IO (IO Unit) := do
  let training ← fit model objective samples
  IO.println s!"  {label} training: {scientific training.before} -> {scientific training.after}"
  Harness.checkTrained s!"{label} training" training.before training.after threshold
  if classes > 0 then
    let predictions ← samples.mapM (training.session.predict ·.input)
    match correctRows classes samples predictions counted with
    | .error message => throw <| IO.userError s!"{label} training: {message}"
    | .ok (correct, total) =>
      unless 0 < total && correct == total do
        throw <| IO.userError s!"{label} training: {correct} of {total} rows classified right"
  compareOnCUDA label model objective samples parameters tolerance

end TorchLeanTest.Harness.Sequence
