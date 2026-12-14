/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.OffPolicy.Autograd
public import TorchLean.NN.RL.PolicyGradient.Autograd
public import TorchLean.NN.RL.Search.AlphaZero
public import TorchLean.NN.RL.ValueLearning
public import TorchLeanTest.Harness

/-!
# The tape gradients of SAC's actor and critic losses, PPO's loss and AlphaZero's loss

`run` differentiates four RL losses on the tape and checks the gradients against the losses
written out on the host.

## SAC

The actor loss of a squashed-Gaussian actor (`RL.OffPolicy.Autograd.actorLoss`) is
`mean(exp(log α) log π - min(Q₁, Q₂)) - log α (mean(log π) - 1)`, with `log α` detached in the
first term and `log π` detached in the second. `run` differentiates the loss of
`actorObjectiveDef` on the tape, with respect to the actor, the log-temperature, the two critics,
the observations and the noise, at a fixture with one observation and one action feature, a batch
of three, and an actor and two critics with one hidden ReLU layer of four. The checks:

- On the CPU the loss is within `1e-13` of the loss written out on the host, and every gradient
  entry within `3e-8` of the central difference at `1e-6` of the host loss with the two detached
  values held at the fixture.
- The central differences of the host loss with nothing held fixed differ from the tape by more
  than `0.1` in the log-temperature and by more than `1e-3` in an entry of the actor, so the check
  above fails when either stop is missing.
- On CUDA the loss and every gradient entry are within `1e-13` of the CPU tape.

The critic loss of SAC with its targets (`RL.OffPolicy.Autograd.criticObjectiveDef`) is
`2 mean((Q_i(s, a) - y)²)` over the two critics and the batch, with the targets
`y = criticTarget r γ Q'(s', a') (some (exp(log α), log π(a'|s'))) done` of the frozen discount,
log-temperature, actor and target critics at the next observations, detached. `run` differentiates
it with respect to every entry of its state and inputs at the same networks, with `γ = 0.9`, the
rewards `1.5, -0.5, 0.25` and the second sample terminal. The checks:

- On the CPU the loss is within `1e-13` of the loss written out on the host, whose targets follow
  `RL.ValueLearning.criticTarget`; every gradient entry of the critics, the observations and the
  actions is within `3e-8` of the central difference at `1e-6` of the host loss with the targets
  held at the fixture, and every other entry is zero.
- The central differences of the host loss with the targets not held differ from the tape by more
  than `0.1` in the first reward, so the check above fails when the targets are not detached.
- On CUDA the loss and every gradient entry are within `1e-13` of the CPU tape.

## PPO

`RL.PPO.Autograd.loss` is `-mean(min(r A, clip(r, 1 - ε, 1 + ε) A)) + MSE(v, t) / 2 - mean(H) / 100`
at `ε = 1/5`, with the ratio `r = exp(log π(a) - log π_old(a))` and the entropy `H` of the policy,
and with the clip off (`clipEps := none`) it is A2C's loss, with `r A` for the minimum. `run`
differentiates both with respect to the logits, the old log-probabilities, the advantages, the
values and the value targets of six samples with two actions. The ratio is inside the clip interval
at two samples. At two others the clip binds (`r = 3/2` with `A > 0`, `r = 1/2` with `A < 0`), so
the loss does not depend on the old log-probability there. At the last two the ratio is outside the
interval but the minimum keeps `r A`. The checks, with the clip on and off:

- On the CPU the loss and every gradient entry are within `5e-14` of those written out on the
  host, and every gradient entry within `3e-8` of the central difference at `1e-6` of the host
  loss.
- The derivatives in the old log-probabilities of the two binding samples are zero exactly when the
  clip is on, on the CPU and on CUDA.
- On CUDA the loss and every gradient entry are within `1e-13` of the CPU tape.

## AlphaZero

`RL.Search.AlphaZero.objectiveDef` is `mean((v - t)²) - mean(π · log softmax z)`: the squared
error of the value head `v` against the outcome `t` and the cross entropy of the policy logits `z`
against the visit distribution `π`. `run` differentiates it with respect to the policy and value
MLPs, the observations, the visit distributions and the outcomes of a batch of four, with MLPs
`2 → 4 → 3` and `2 → 4 → 1` with one `tanh` hidden layer each. The checks:

- On the CPU the loss is within `5e-14` of the loss written out on the host, and every gradient
  entry within `3e-8` of the central difference at `1e-6` of the host loss.
- On CUDA the loss and every gradient entry are within `1e-13` of the CPU tape.

## Tolerances

These routes have no roundoff theorem, so the tolerances are error estimates. On CUDA, LibTorch's
float64 kernels compute in their own order and their `exp`, `log` and `tanh` are within two ulps.

In SAC the tape and the host take the same steps on values below `8` in different orders: a few
dozen roundings, each within half an ulp (`8.9e-16`), and a few values of `exp`, `log`, `tanh` and
`softplus`, each within a few ulps, below `1e-13` together. Each host loss is within about `1e-14`
of the exact value, since its largest terms, near `6` inside the log-probabilities, enter with the
weight `exp(log α) / 3 < 1/4`. Over the step `2e-6` the two roundings give below `1e-8`, and the
truncation `h² |∂³L| / 6` is below `1e-12`, as differences at `h = 1e-3` put the third derivatives
below `2`. No ReLU input of the fixture is within `0.02` of zero, the log standard deviations are
inside the clamp, and the smaller critic is the second at samples `0` and `2` and the first at
sample `1`, by more than `0.1`, so no difference crosses a kink. At the fixture the gradient and
the differences agree within `3e-10`.

In PPO the tape and the host take about a dozen steps for each value, on values below `3`, in
different orders: roundings within half an ulp (`2.2e-16`) and a few values of `exp` and `log`
within an ulp, below `5e-14` together. Each host loss is within about `2e-14` of the exact value,
so over the step `2e-6` the two roundings give below `2e-8`, and the truncation is below `1e-13`,
as differences at `h = 1e-3` put the third derivatives below `1`. The ratios are more than `0.09`
from the edges of the clip interval, and outside it the two sides of the minimum differ by more
than `0.1`, so no difference crosses a kink. At the fixture the gradient and the differences
agree within `4e-11`.

In AlphaZero the loss is `2.03` and every logit, log-sum, residual and cross entropy of a sample is
below `1.3`. The tape and the host take about a dozen steps for each value in different orders:
roundings within half an ulp (`2.2e-16`) and a few values of `tanh`, `exp` and `log` within an
ulp, below `5e-14` together. Each host loss is within about `2e-14` of the exact value, so over
the step `2e-6` the two roundings give below `2e-8`, and the truncation is below `1e-12`, as
differences at `h = 1e-3` put the third derivatives below `3`. The loss is smooth, so no difference
crosses a kink. At the fixture the loss is within `5e-16` of the host loss, and the gradient and the
differences agree within `4e-10`.
-/

@[expose] public section

namespace TorchLeanTest.RL.Losses
open TorchLean
open TorchLean.RL.OffPolicy
open TorchLeanTest.Harness (expect)

/-- The entries of a pack, tensor after tensor, row-major. -/
def entries {shapes : List Shape} (pack : TensorPack Float shapes) : Array Float :=
  (TensorPack.bits pack).map Float.ofBits

/-- The loss `loss` takes at `point` and `data` on the tape of `device`, and its gradient with
respect to every entry of `point`, from one reverse pass. -/
def tapeLossAndGradient {β : Type} [Storage β] {shapes dataShapes : List Shape}
    (device : Backend.Device) (loss : Program Float (shapes ++ []) Shape.scalar dataShapes β)
    (point : TensorPack Float shapes) (data : TensorPack β dataShapes) :
    IO (Float × Array Float) := do
  let module ← nn.ObjectiveModule.create (α := Float) (β := β) (stateShapes := shapes)
    (inputShapes := []) (dataInputShapes := dataShapes)
    (runtime := { backend := .maintained device }) (loss := loss) (initState := point)
  let (gradient, value) ← module.grad .nil data (value := true)
  pure (value.item, entries gradient)

/-- The central differences `(f(x + h) - f(x - h)) / ((x + h) - (x - h))` of `f` along every entry
`x` of `p`, over the represented step. -/
def differences (f : Array Float → Float) (p : Array Float) (h : Float) : Array Float :=
  (Array.range p.size).map fun e =>
    let up := p[e]! + h
    let down := p[e]! - h
    (f (p.set! e up) - f (p.set! e down)) / (up - down)

/-- The tensor of shape `[3, 1]` with the entries `a`, `b` and `c`. -/
def run.checkSoft.softPoint.column (a b c : Float) : Tensor Float [3, 1] :=
  Tensor.ofFlatFn fun i => #[a, b, c][i.val]!

/-- One observation and one action feature, and one hidden ReLU layer of four. -/
def models : nn.ContinuousControl.Config :=
  { observationWidth := 1, actionWidth := 1, hiddenWidths := [4] }

/-- The twin critics of `models` on a batch of three. -/
def critics : nn.Sequential [3, 1 + 1] [1 + 1, 3] :=
  nn.build 2 (nn.ContinuousControl.critics models 3 1)

/-- The squashed-Gaussian actor of `models` on a batch of three. -/
def softActor : nn.Sequential [3, 1] [3, 1 + 1] :=
  nn.build 5 (nn.ContinuousControl.actor models .squashedGaussian [3])

/-- The state shapes of `critics`: `W₁`, `b₁`, `W₂` and `b₂` of each critic. -/
abbrev criticShapes : List Shape := [[4, 2], [4], [1, 4], [1], [4, 2], [4], [1, 4], [1]]

/-- The actor, the log-temperature, the critics, the observations and the noise. -/
abbrev softShapes : List Shape :=
  [[4, 1], [4], [2, 4], [2], Shape.scalar] ++ (criticShapes ++ [[3, 1], [3, 1]])

/-- `actorObjectiveDef` of the squashed Gaussian: its state is the actor, the log-temperature and
the critics, its inputs the observations and the noise. -/
def run.checkSoft.softLoss : Program Float (softShapes ++ []) Shape.scalar :=
  (Autograd.actorObjectiveDef .squashedGaussian softActor critics (-0.3) true).loss

/-- The actor, the log-temperature `-0.3`, the critics, the observations `0.5, -0.25, 1` and the
noise `0.7, -0.2, 1.4`. -/
def run.checkSoft.softPoint : TensorPack Float softShapes :=
  Pack.append (ss₁ := [[4, 1], [4], [2, 4], [2], Shape.scalar] ++ criticShapes)
    (Autograd.actorObjectiveDef .squashedGaussian softActor critics (-0.3) true).initState
    (.cons (softPoint.column 0.5 (-0.25) 1) (.cons (softPoint.column 0.7 (-0.2) 1.4) .nil))

/-- The output of an MLP with one hidden layer of width `4` and the activation `activation` on
`input`, with `outputs` outputs and `W₁`, `b₁`, `W₂` and `b₂` read row-major from the entries `p`
from `offset` on. -/
def handMLP (activation : Float → Float) (p : Array Float) (offset : Nat) (input : Array Float)
    (outputs : Nat) : Array Float :=
  let width := input.size
  let hidden := (Array.range 4).map fun j =>
    activation ((List.range width).foldl (fun sum i => sum + p[offset + width * j + i]! * input[i]!)
      0 + p[offset + 4 * width + j]!)
  let second := offset + 4 * width + 4
  (Array.range outputs).map fun o =>
    (List.range 4).foldl (fun sum j => sum + p[second + 4 * o + j]! * hidden[j]!) 0 +
      p[second + 4 * outputs + o]!

/-- The squashed-Gaussian action of sample `b` and its log-probability
`-ε² / 2 - log σ - log(2π) / 2 - log(1 - tanh(u)²)`, the last term written
`2 (log 2 - u - softplus(-2 u))`, with the actor at the offset `0` of the entries `p`, the
observations at `53` and the noise at `56`. -/
def run.checkSoft.handSoftLoss.handSquashedGaussian (p : Array Float) (b : Nat) (actor : Nat := 0)
    (observations : Nat := 53) (noise : Nat := 56) : Float × Float :=
  let output := handMLP (max 0) p actor #[p[observations + b]!] 2
  let logStd : Float := max (-20) (min 2 output[1]!)
  let epsilon := p[noise + b]!
  let u := output[0]! + Float.exp logStd * epsilon
  let softplus := fun (x : Float) => max x 0 + Float.log (1 + Float.exp (-Float.abs x))
  (Float.tanh u, -epsilon * epsilon / 2 - logStd - Float.log (2 * 3.141592653589793) / 2 -
    2 * (Float.log 2 - u - softplus (-2 * u)))

/-- The squashed-Gaussian actor loss at the entries `p`,
`mean(exp(log α) log π - min(Q₁, Q₂)) - log α (mean(log π) - 1)`, with the `log α` of the first
term and the `log π` of the second read from the entries `fixed`. At `fixed = p` it is the loss,
and its derivatives in `p` at `fixed` are the gradient the two stops leave. The log-temperature is
entry `18` and the critics start at `19` and `36`. -/
def run.checkSoft.handSoftLoss (fixed p : Array Float) : Float := Id.run do
  let temperature := Float.exp fixed[18]!
  let mut policyLoss : Float := 0
  let mut averageLogProb : Float := 0
  for b in [0:3] do
    let (action, logProb) := handSoftLoss.handSquashedGaussian p b
    let features := #[p[53 + b]!, action]
    let smallest := min (handMLP (max 0) p 19 features 1)[0]! (handMLP (max 0) p 36 features 1)[0]!
    policyLoss := policyLoss + (temperature * logProb - smallest) / 3
    averageLogProb := averageLogProb + (handSoftLoss.handSquashedGaussian fixed b).2 / 3
  pure (policyLoss - p[18]! * (averageLogProb - 1))

/-- The SAC checks of the module docstring on `device`. -/
def run.checkSoft (device : Backend.Device) : IO Unit := do
  let point := entries checkSoft.softPoint
  let (loss, gradient) ← tapeLossAndGradient .cpu checkSoft.softLoss checkSoft.softPoint .nil
  expect s!"SAC: {gradient.size} gradient entries for {point.size}" (gradient.size == point.size)
  if device = .cpu then
    let handLoss := checkSoft.handSoftLoss point point
    expect s!"SAC loss: {loss} vs {handLoss}" (Float.abs (loss - handLoss) ≤ 1e-13)
    let detached := differences (checkSoft.handSoftLoss point) point 1e-6
    for e in [0:point.size] do
      expect s!"SAC gradient entry {e}: {gradient[e]!} vs {detached[e]!}"
        (Float.abs (gradient[e]! - detached[e]!) ≤ 3e-8)
    let undetached := differences (fun p => checkSoft.handSoftLoss p p) point 1e-6
    expect s!"SAC: the log-temperature derivative without the stops, {undetached[18]!}, is \
      within 0.1 of the tape's {gradient[18]!}" (Float.abs (undetached[18]! - gradient[18]!) > 0.1)
    expect "SAC: every actor derivative without the stops is within 1e-3 of the tape's"
      ((List.range 18).any fun e => Float.abs (undetached[e]! - gradient[e]!) > 1e-3)
  else
    let (deviceLoss, deviceGradient) ←
      tapeLossAndGradient device checkSoft.softLoss checkSoft.softPoint .nil
    expect s!"SAC loss on {device.cliName}: {deviceLoss} vs {loss}"
      (Float.abs (deviceLoss - loss) ≤ 1e-13)
    expect s!"SAC on {device.cliName}: {deviceGradient.size} gradient entries"
      (deviceGradient.size == point.size)
    for e in [0:point.size] do
      expect s!"SAC gradient entry {e} on {device.cliName}: {deviceGradient[e]!} vs {gradient[e]!}"
        (Float.abs (deviceGradient[e]! - gradient[e]!) ≤ 1e-13)

/-- The critics, the discount, the log-temperature, the target actor and the target critics, then
the observations, the actions, the next observations, the noise, the rewards and the terminal
flags. -/
abbrev criticTargetShapes : List Shape :=
  criticShapes ++ [Shape.scalar, Shape.scalar] ++ [[4, 1], [4], [2, 4], [2]] ++ criticShapes ++
    [[3, 1], [3, 1], [3, 1], [3, 1], [3], [3]]

/-- `criticObjectiveDef` of SAC at the discount `0.9` and the log-temperature `-0.3`. -/
def run.checkCritic.criticDef :=
  Autograd.criticObjectiveDef .squashedGaussian softActor critics 0.9 (-0.3)

/-- The loss of `run.checkCritic.criticDef`. -/
def run.checkCritic.criticLoss : Program Float (criticTargetShapes ++ []) Shape.scalar :=
  criticDef.loss

/-- The state of `run.checkCritic.criticDef`, the observations `0.5, -0.25, 1`, the actions
`0.3, -0.8, 0.6`, the next observations `-0.4, 0.9, 0.2`, the noise `0.7, -0.2, 1.4`, the rewards
`1.5, -0.5, 0.25` and the second sample terminal. -/
def run.checkCritic.criticPoint : TensorPack Float criticTargetShapes :=
  let row (a b c : Float) : Tensor Float [3] := Tensor.ofFlatFn fun i => #[a, b, c][i.val]!
  Pack.append (ss₁ := criticShapes ++ [Shape.scalar, Shape.scalar] ++ [[4, 1], [4], [2, 4], [2]] ++
      criticShapes)
    criticDef.initState
    (.cons (checkSoft.softPoint.column 0.5 (-0.25) 1)
      (.cons (checkSoft.softPoint.column 0.3 (-0.8) 0.6)
        (.cons (checkSoft.softPoint.column (-0.4) 0.9 0.2)
          (.cons (checkSoft.softPoint.column 0.7 (-0.2) 1.4)
            (.cons (row 1.5 (-0.5) 0.25) (.cons (row 0 1 0) .nil))))))

/-- The critic loss at the entries `p`, `2 mean((Q_i(s, a) - y)²)`, with the targets
`y = criticTarget r γ (min(Q'_1, Q'_2)(s', a')) (some (exp(log α), log π(a'|s'))) done` read from
the entries `fixed`. The critics start at entries `0` and `17`, the discount is `34`, the
log-temperature `35`, the target actor starts at `36` and the target critics at `54` and `71`;
the observations, the actions, the next observations, the noise, the rewards and the terminal flags
start at `88`, `91`, `94`, `97`, `100` and `103`. -/
def run.checkCritic.handCriticLoss (fixed p : Array Float) : Float := Id.run do
  let mut loss : Float := 0
  for b in [0:3] do
    let (action, logProb) := checkSoft.handSoftLoss.handSquashedGaussian fixed b 36 94 97
    let features := #[fixed[94 + b]!, action]
    let next : Tensor Float [2] := Tensor.ofFlatFn fun i =>
      #[(handMLP (max 0) fixed 54 features 1)[0]!,
        (handMLP (max 0) fixed 71 features 1)[0]!][i.val]!
    let target := RL.ValueLearning.criticTarget fixed[100 + b]! fixed[34]! next
      (some (Float.exp fixed[35]!, logProb)) (fixed[103 + b]! > 0)
    for offset in [0, 17] do
      let value := (handMLP (max 0) p offset #[p[88 + b]!, p[91 + b]!] 1)[0]!
      loss := loss + 2 * ((value - target) * (value - target)) / 6
  pure loss

/-- The critic checks of the module docstring on `device`. -/
def run.checkCritic (device : Backend.Device) : IO Unit := do
  let point := entries checkCritic.criticPoint
  let (loss, gradient) ←
    tapeLossAndGradient .cpu checkCritic.criticLoss checkCritic.criticPoint .nil
  expect s!"SAC critic: {gradient.size} gradient entries for {point.size}"
    (gradient.size == point.size)
  if device = .cpu then
    let handLoss := checkCritic.handCriticLoss point point
    expect s!"SAC critic loss: {loss} vs {handLoss}" (Float.abs (loss - handLoss) ≤ 1e-13)
    let held := differences (checkCritic.handCriticLoss point) point 1e-6
    let differentiated := fun (e : Nat) => e < 34 || (88 ≤ e && e < 94)
    for e in [0:point.size] do
      if differentiated e then
        expect s!"SAC critic gradient entry {e}: {gradient[e]!} vs {held[e]!}"
          (Float.abs (gradient[e]! - held[e]!) ≤ 3e-8)
      else
        expect s!"SAC critic gradient entry {e} of the targets' inputs: {gradient[e]!}, not 0"
          (gradient[e]! == 0)
    let free := differences (fun p => checkCritic.handCriticLoss p p) point 1e-6
    expect s!"SAC critic: the derivative in the first reward without the stop, {free[100]!}, is \
      within 0.1 of the tape's {gradient[100]!}" (Float.abs (free[100]! - gradient[100]!) > 0.1)
  else
    let (deviceLoss, deviceGradient) ←
      tapeLossAndGradient device checkCritic.criticLoss checkCritic.criticPoint .nil
    expect s!"SAC critic loss on {device.cliName}: {deviceLoss} vs {loss}"
      (Float.abs (deviceLoss - loss) ≤ 1e-13)
    expect s!"SAC critic on {device.cliName}: {deviceGradient.size} gradient entries"
      (deviceGradient.size == point.size)
    for e in [0:point.size] do
      expect s!"SAC critic gradient entry {e} on {device.cliName}: {deviceGradient[e]!} vs \
        {gradient[e]!}" (Float.abs (deviceGradient[e]! - gradient[e]!) ≤ 1e-13)

/-- The logits, the old log-probabilities, the advantages, the values and the value targets of six
samples with two actions. -/
abbrev ppoShapes : List Shape := [[6, 2], [6], [6], [6, 1], [6, 1]]

/-- `PPO.Autograd.loss` at `config`, with the logits, the old log-probabilities, the advantages,
the values and the targets as the state and the actions as the data. -/
def run.checkPPO.ppoLoss (config : RL.PPO.Autograd.LossConfig) :
    Program Float (ppoShapes ++ []) Shape.scalar [[6]] (Fin 2) :=
  fun logits oldLogProb advantages values targets actions =>
    RL.PPO.Autograd.loss (batch := 6) (nActions := 2) logits actions oldLogProb advantages values
      targets config

/-- The actions of the six samples. -/
def ppoActions : Array (Fin 2) := #[0, 1, 1, 0, 1, 0]

/-- The logits of the six samples, row-major. -/
def run.checkPPO.ppoPoint.ppoLogits : Array Float :=
  #[0.3, -0.4, 1.2, 0.5, -0.6, 0.8, 0.1, 0.9, -1, -0.2, 0.7, 0]

/-- The ratios of the six samples at `run.checkPPO.ppoPoint`: inside the clip interval `[4/5, 6/5]`
at samples `0` and `1`, above it at `2` and `5` and below it at `3` and `4`. -/
def run.checkPPO.ppoPoint.ppoRatios : Array Float := #[1.1, 0.9, 1.5, 0.5, 0.5, 1.5]

/-- The advantages of the six samples. With the ratios, the clip binds at samples `2` and `3`, and
at `4` and `5` the minimum keeps `r A`. -/
def run.checkPPO.ppoPoint.ppoAdvantages : Array Float := #[1, -2, 2, -1, 0.5, -0.5]

/-- The log-policy `z - log(exp z₀ + exp z₁)` at the logits `z` of two actions. -/
def handLogPolicy (z : Array Float) : Array Float :=
  let top := max z[0]! z[1]!
  let logSum := top + Float.log (Float.exp (z[0]! - top) + Float.exp (z[1]! - top))
  z.map (· - logSum)

/-- `run.checkPPO.ppoPoint.ppoLogits`, the old log-probabilities that make the ratios
`run.checkPPO.ppoPoint.ppoRatios`, `run.checkPPO.ppoPoint.ppoAdvantages`, the values
`0.2, -0.5, 1.1, 0.4, 0.9, -0.3` and the targets `0.5, -1, 2, 0, 1.5, -0.5`. -/
def run.checkPPO.ppoPoint : TensorPack Float ppoShapes :=
  let oldLogProb := (Array.range 6).map fun b =>
    (handLogPolicy
        #[ppoPoint.ppoLogits[2 * b]!, ppoPoint.ppoLogits[2 * b + 1]!])[(ppoActions[b]!).val]! -
      Float.log ppoPoint.ppoRatios[b]!
  .cons (Tensor.ofFlatFn fun i => ppoPoint.ppoLogits[i.val]!)
    (.cons (Tensor.ofFlatFn fun i => oldLogProb[i.val]!)
      (.cons (Tensor.ofFlatFn fun i => ppoPoint.ppoAdvantages[i.val]!)
        (.cons (Tensor.ofFlatFn fun i => #[0.2, -0.5, 1.1, 0.4, 0.9, -0.3][i.val]!)
          (.cons (Tensor.ofFlatFn fun i => #[0.5, -1, 2, 0, 1.5, -0.5][i.val]!) .nil))))

/-- The actions as the data of `run.checkPPO.ppoLoss`. -/
def run.checkPPO.ppoData : TensorPack (Fin 2) [[6]] :=
  .cons (Tensor.ofFlatFn fun i => ppoActions[i.val]!) .nil
/-- The loss of `run.checkPPO.ppoLoss` at the entries `p` of a state, with the clip `1/5` when
`clip` holds and without it otherwise, and its gradient with respect to every entry, written out.
For sample `b` with logits `z`, policy `π = softmax z`, entropy `H`, ratio `r`, advantage `A`, value
`v`, target `t` and `N = 6`, let `g = 0` where the clip binds and `g = A` elsewhere. The partial
derivatives of the loss are `-(g r / N) (onehot(a) - π) + (π / (100 N)) (log π + H)` in `z`,
`g r / N` in the old log-probability, `-r / N`, or `-clip(r) / N` where the clip binds, in `A`,
`(v - t) / N` in `v` and `-(v - t) / N` in `t`. The old log-probabilities start at entry `12`, the
advantages at `18`, the values at `24` and the targets at `30`. -/
def run.checkPPO.handPPO (clip : Bool) (p : Array Float) : Float × Array Float := Id.run do
  let n : Float := 6
  let lower : Float := 1 - 0.2
  let upper : Float := 1 + 0.2
  let mut loss : Float := 0
  let mut d : Array Float := Array.replicate p.size 0
  for b in [0:6] do
    let logPolicy := handLogPolicy #[p[2 * b]!, p[2 * b + 1]!]
    let policy := logPolicy.map Float.exp
    let entropy := -(policy[0]! * logPolicy[0]! + policy[1]! * logPolicy[1]!)
    let action := (ppoActions[b]!).val
    let ratio := Float.exp (logPolicy[action]! - p[12 + b]!)
    let advantage := p[18 + b]!
    let clipped := min (max ratio lower) upper
    let binds := clip && (advantage > 0 && ratio > upper || advantage < 0 && ratio < lower)
    let g := if binds then 0 else advantage
    let residual := p[24 + b]! - p[30 + b]!
    loss := loss - (if binds then clipped else ratio) * advantage / n +
      0.5 * (residual * residual) / n - 0.01 * entropy / n
    for a in [0:2] do
      d := d.set! (2 * b + a) (-(g * ratio / n) * ((if a = action then 1 else 0) - policy[a]!) +
        0.01 / n * policy[a]! * (logPolicy[a]! + entropy))
    d := d.set! (12 + b) (g * ratio / n)
    d := d.set! (18 + b) (-(if binds then clipped else ratio) / n)
    d := d.set! (24 + b) (residual / n)
    d := d.set! (30 + b) (-residual / n)
  pure (loss, d)

/-- The PPO and A2C checks of the module docstring on `device`. -/
def run.checkPPO (device : Backend.Device) : IO Unit := do
  let point := entries checkPPO.ppoPoint
  for (label, config, clip) in
      ([("PPO", {}, true), ("A2C", { clipEps := none }, false)] :
        List (String × RL.PPO.Autograd.LossConfig × Bool)) do
    let (loss, gradient) ←
      tapeLossAndGradient .cpu (checkPPO.ppoLoss config) checkPPO.ppoPoint checkPPO.ppoData
    expect s!"{label}: {gradient.size} gradient entries for {point.size}"
      (gradient.size == point.size)
    -- Entries `14` and `15` are the old log-probabilities of samples `2` and `3`.
    let zeroAtBinding := fun (g : Array Float) => (g[14]! == 0) == clip && (g[15]! == 0) == clip
    if device = .cpu then
      expect s!"{label}: the old log-probability entries of samples 2 and 3 are {gradient[14]!} \
        and {gradient[15]!}; they are zero exactly when the clip is on" (zeroAtBinding gradient)
      let (handLoss, handGradient) := checkPPO.handPPO clip point
      expect s!"{label} loss: {loss} vs {handLoss}" (Float.abs (loss - handLoss) ≤ 5e-14)
      let slopes := differences (fun q => (checkPPO.handPPO clip q).1) point 1e-6
      for e in [0:point.size] do
        expect s!"{label} gradient entry {e}: {gradient[e]!} vs {handGradient[e]!}"
          (Float.abs (gradient[e]! - handGradient[e]!) ≤ 5e-14)
        expect s!"{label} central difference at entry {e}: {slopes[e]!} vs {gradient[e]!}"
          (Float.abs (slopes[e]! - gradient[e]!) ≤ 3e-8)
    else
      let (deviceLoss, deviceGradient) ←
        tapeLossAndGradient device (checkPPO.ppoLoss config) checkPPO.ppoPoint checkPPO.ppoData
      expect s!"{label} loss on {device.cliName}: {deviceLoss} vs {loss}"
        (Float.abs (deviceLoss - loss) ≤ 1e-13)
      expect s!"{label} on {device.cliName}: {deviceGradient.size} gradient entries"
        (deviceGradient.size == point.size)
      expect s!"{label} on {device.cliName}: the old log-probability entries of samples 2 and 3 \
        are {deviceGradient[14]!} and {deviceGradient[15]!}; they are zero exactly when the clip \
        is on" (zeroAtBinding deviceGradient)
      for e in [0:point.size] do
        expect s!"{label} gradient entry {e} on {device.cliName}: {deviceGradient[e]!} vs \
          {gradient[e]!}" (Float.abs (deviceGradient[e]! - gradient[e]!) ≤ 1e-13)

/-- The policy MLP of the AlphaZero fixture: observation width `2`, one `tanh` hidden layer of `4`
and `3` moves, on a batch of `4`, built by `nn.mlp` as `AlphaZero.Agent.create` builds it. -/
def zeroPolicy : nn.Sequential [4, 2] [4, 3] :=
  nn.build 5 (nn.mlp 2 3 { hiddenWidths := [4], activation := .tanh } [4])

/-- The value MLP of the AlphaZero fixture. -/
def zeroValue : nn.Sequential [4, 2] [4, 1] :=
  nn.build 6 (nn.mlp 2 1 { hiddenWidths := [4], activation := .tanh } [4])

/-- The state shapes of the two MLPs, then the observations, the visit distributions and the
outcomes. -/
abbrev zeroShapes : List Shape :=
  [[4, 2], [4], [3, 4], [3], [4, 2], [4], [1, 4], [1]] ++ [[4, 2], [4, 3], [4, 1]]

/-- `AlphaZero.objectiveDef` with its inputs moved into the state after the two MLPs. -/
def run.checkZero.zeroLoss : Program Float (zeroShapes ++ []) Shape.scalar :=
  (RL.Search.AlphaZero.objectiveDef zeroPolicy zeroValue).loss

/-- The initial MLP tensors, the observations `(0.4, -0.9)`, `(-1.3, 0.2)`, `(0.7, 1.1)` and
`(-0.5, -1.6)`, four visit distributions of mass `1`, two of them with a zero entry, and the
outcomes `1, -1, 1/2, -1`. -/
def run.checkZero.zeroPoint : TensorPack Float zeroShapes :=
  Pack.append (ss₁ := [[4, 2], [4], [3, 4], [3], [4, 2], [4], [1, 4], [1]])
    (RL.Search.AlphaZero.objectiveDef zeroPolicy zeroValue).initState
    (.cons (Tensor.ofFlatFn fun i => #[0.4, -0.9, -1.3, 0.2, 0.7, 1.1, -0.5, -1.6][i.val]!)
      (.cons (Tensor.ofFlatFn fun i =>
          #[1 / 2, 1 / 4, 1 / 4, 0, 1, 0, 1 / 8, 3 / 8, 1 / 2, 3 / 4, 0, 1 / 4][i.val]!)
        (.cons (Tensor.ofFlatFn fun i => #[1, -1, 1 / 2, -1][i.val]!) .nil)))

/-- The AlphaZero loss `mean((v - t)²) - mean(π · log softmax z)` at the entries `p`, with the
policy MLP from entry `0` on, the value MLP from `27`, the observations from `44`, the visit
distributions from `52` and the outcomes from `64`. -/
def run.checkZero.handZeroLoss (p : Array Float) : Float := Id.run do
  let mut loss : Float := 0
  for b in [0:4] do
    let x := #[p[44 + 2 * b]!, p[44 + 2 * b + 1]!]
    let z := handMLP Float.tanh p 0 x 3
    let value := (handMLP Float.tanh p 27 x 1)[0]!
    let top := max z[0]! (max z[1]! z[2]!)
    let logSum := top + Float.log (z.foldl (fun sum y => sum + Float.exp (y - top)) 0)
    let crossEntropy :=
      (List.range 3).foldl (fun sum a => sum - p[52 + 3 * b + a]! * (z[a]! - logSum)) 0
    let residual := value - p[64 + b]!
    loss := loss + (residual * residual + crossEntropy) / 4
  pure loss

/-- The AlphaZero checks of the module docstring on `device`. -/
def run.checkZero (device : Backend.Device) : IO Unit := do
  let point := entries checkZero.zeroPoint
  let (loss, gradient) ← tapeLossAndGradient .cpu checkZero.zeroLoss checkZero.zeroPoint .nil
  expect s!"AlphaZero: {gradient.size} gradient entries for {point.size}"
    (gradient.size == point.size)
  if device = .cpu then
    let handLoss := checkZero.handZeroLoss point
    expect s!"AlphaZero loss: {loss} vs {handLoss}" (Float.abs (loss - handLoss) ≤ 5e-14)
    let slopes := differences checkZero.handZeroLoss point 1e-6
    for e in [0:point.size] do
      expect s!"AlphaZero gradient entry {e}: {gradient[e]!} vs {slopes[e]!}"
        (Float.abs (gradient[e]! - slopes[e]!) ≤ 3e-8)
  else
    let (deviceLoss, deviceGradient) ←
      tapeLossAndGradient device checkZero.zeroLoss checkZero.zeroPoint .nil
    expect s!"AlphaZero loss on {device.cliName}: {deviceLoss} vs {loss}"
      (Float.abs (deviceLoss - loss) ≤ 1e-13)
    expect s!"AlphaZero on {device.cliName}: {deviceGradient.size} gradient entries"
      (deviceGradient.size == point.size)
    for e in [0:point.size] do
      expect s!"AlphaZero gradient entry {e} on {device.cliName}: {deviceGradient[e]!} vs \
        {gradient[e]!}" (Float.abs (deviceGradient[e]! - gradient[e]!) ≤ 1e-13)

/-- The checks of the module docstring on `device`. -/
def run (device : Backend.Device) : IO Unit := do
  run.checkSoft device
  run.checkCritic device
  run.checkPPO device
  run.checkZero device

end TorchLeanTest.RL.Losses
