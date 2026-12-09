/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Dual.Nested
public import TorchLean.NN.Models.HMM
public import TorchLean.Tensor.Literal
public import TorchLeanTest.Harness.Gradient
public meta import TorchLean.Tensor.Sequence

/-!
# Hidden Markov models: the scaled forward pass, its gradients and Baum–Welch

`TorchLean.HMM` against closed forms and PyTorch, with expected values from
`scripts/checks/classical_reference.py hmm`, run with NumPy 2.5.0 and PyTorch 2.13.0. No library
there fits a discrete HMM, so the references are an enumeration of the hidden paths in exact
rationals of the parameters' doubles, the forward recursion in log space with `logsumexp`, and its
float64 autograd.

* Forward: on a model of two states and three symbols at six observations, and of three states and
  two symbols at five, the messages of `forwardScaled` are the filtered posteriors
  `P(z_t | o_0 … o_t)` and its scales are `P(o_t | o_0 … o_(t-1))` within `1e-15`, the sums over
  all `2⁶` and `3⁵` paths. `likelihood` is their sum within a relative `1e-15` and `logLikelihood`
  its logarithm within `1e-14`; a float64 copy of the scaled pass is within `2e-16` of each. At
  the symbols `t % 3` for `t < 1000` the likelihood, a product of scales, underflows to `0`, and
  `logLikelihood` is PyTorch's `-1219.2` within `1e-10`, where the copy is `2e-12` from it.
* Branches: an empty sequence has likelihood `Σ π` and log-likelihood `log Σ π`, and `none` when
  `π` is zero; a symbol that no state emits makes its scale `0` and its message uniform, the
  likelihood `0` and the log-likelihood `none`; `normalizeVec` of zeros is uniform with scale `0`.
* Gradients: the derivatives of `logLikelihood` on dual numbers with respect to the twelve
  parameters are PyTorch's within `1e-12`, and central differences at step `1e-6` within `1e-8`
  (the copy's differences are `9e-10` from PyTorch's). The parameters are unconstrained there: the
  likelihood is a sum over paths of monomials in them.
* Baum–Welch: one `baumWelchEpoch` on each short sequence is the step from the expected counts of
  the enumeration within `1e-14`. It is also the parameters times the dual gradient, normalized,
  within `1e-14`: the expected count of a parameter is the parameter times the derivative of the
  log-likelihood, Fisher's identity, which ties the forward–backward pass to the forward pass. The
  step reports the log-likelihood of `logLikelihood` bit for bit; from `HMM.init` it keeps the
  states interchangeable, and on an empty sequence or no sequences it gives `HMM.init`.
* Training: four sequences of 25 symbols are drawn on `numpy.random.default_rng(18)` from two sticky
  states that emit mostly symbol `0` or mostly symbol `2`. Thirty `baumWelchEpoch` epochs from a
  start with weak preferences raise the log-likelihood from `-110.77` to `-43.780`, never lowering
  it by more than `1e-12`. The negative log-likelihood ends below half the first and below `45`,
  the first epoch and the trained model are PyTorch's by Fisher's identity within `1e-11` (a
  float64 copy of the epochs is within `5e-14` of them), and the messages of the trained model find
  the hidden state at 98 of the 100 steps, as the generating model's do. `HMM.init` gives every
  symbol probability `1/3`, so its log-likelihood is `100 log (1/3)` within `1e-12`.

The model has no device route: its recursions are host code over tensors of messages. The backward
messages thread their state from the last step down through `Sequence.mapAccum` with
`reverse := true`, which must return the results in index order: with the step `(s + i, s)` from
`0` over three indices it gives `0, 0, 1` up and `3, 2, 0` down.
-/

@[expose] public section

namespace TorchLeanTest.Models.HMM

open TorchLean
open TorchLeanTest.Harness.Gradient
open TorchLeanTest.Harness (expect)

-- The step `(s + i, s)` reports the state it was given: up from index `0` the states are
-- `0, 0, 1`, and down from index `2` they are `0, 2, 3`, returned in index order.
#guard (Sequence.mapAccum 3 0 fun i s => (s + i.val, s)).2.toArray == #[0, 0, 1]
#guard (Sequence.mapAccum 3 0 (reverse := true) fun i s => (s + i.val, s)).2.toArray == #[3, 2, 0]

/-- The parameter shapes `π`, `A` and `B` of a model of `S` states and `O` symbols. -/
abbrev Parameters (S O : Nat) : List Shape := [[S], [S, S], [S, O]]

/-- A sequence of symbols from naturals, modulo `O`. -/
def symbols {O : Nat} [NeZero O] {length : Nat} (xs : Array Nat) : HMM.ObservationSeq O length :=
  Tensor.ofFn fun t => Fin.ofNat O xs[t.val]!

/-! The models and the values that `classical_reference.py hmm` prints. -/

section Reference

/-- Two states and three symbols. -/
def small : HMM Float 2 3 :=
  { initial := [0.6, 0.4]
    transition := [[0.7, 0.3], [0.2, 0.8]]
    emission := [[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]] }

/-- Six observations of `small`. -/
def smallObservations : HMM.ObservationSeq 3 6 := symbols #[0, 1, 2, 2, 0, 1]

/-- Three states and two symbols. -/
def wide : HMM Float 3 2 :=
  { initial := [0.5, 0.3, 0.2]
    transition := [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7]]
    emission := [[0.9, 0.1], [0.5, 0.5], [0.2, 0.8]] }

/-- Five observations of `wide`. -/
def wideObservations : HMM.ObservationSeq 2 5 := symbols #[1, 0, 0, 1, 1]

/-- The start of the training: a weak preference of state `0` for symbol `0` and of state `1` for
symbol `2`. -/
def start : HMM Float 2 3 :=
  { initial := [0.6, 0.4]
    transition := [[0.7, 0.3], [0.4, 0.6]]
    emission := [[0.4, 0.35, 0.25], [0.25, 0.35, 0.4]] }

/-- The filtered posteriors `P(z_t | o_0 … o_t)` of `small` at `smallObservations`, by
enumeration. -/
def smallMessages : Tensor Float [6, 2] :=
  [[0.8823529411764706, 0.11764705882352942], [0.7043618739903069, 0.295638126009693],
    [0.17047381546134663, 0.8295261845386533], [0.06236301183141596, 0.9376369881685841],
    [0.6005569184224988, 0.3994430815775012], [0.5717013260984749, 0.42829867390152515]]

/-- The scales `P(o_t | o_0 … o_(t-1))`, by enumeration. -/
def smallScales : Tensor Float [6] :=
  [0.33999999999999997, 0.36411764705882355, 0.32390953150242324, 0.45738154613466336,
    0.1924726023662832, 0.35002784592112496]

/-- The likelihood, the sum over the 64 paths. -/
def smallLikelihood : Float := 0.0012356473

/-- Its logarithm. -/
def smallLogLikelihood : Float := -6.69616031665546

/-- One Baum–Welch step of `small` on `smallObservations`, from the expected counts by
enumeration. -/
def smallStep : HMM Float 2 3 :=
  { initial := [0.8551942775256337, 0.1448057224743663]
    transition := [[0.5583852493037852, 0.44161475069621475],
      [0.2597059321732443, 0.7402940678267558]]
    emission := [[0.5269778922404733, 0.38638412663088095, 0.08663798112864575],
      [0.160749624659319, 0.28605236294583164, 0.5531980123948493]] }

/-- PyTorch's float64 gradient of the log-likelihood of `small`, by autograd through the forward
recursion in log space. -/
def smallGradient : TensorPack Float (Parameters 2 3) :=
  .cons [1.4253237958760567, 0.36201430618591585] <|
  .cons [[1.7994174874982531, 3.3206137058689817], [3.5634558016676774, 2.5394156083212427]] <|
  .cons [[2.980036455386582, 2.731231234026084, 2.449669578042214],
      [5.099817723067095, 3.025025021298555, 2.925055070326298]] .nil

/-- The filtered posteriors of `wide` at `wideObservations`, by enumeration. -/
def wideMessages : Tensor Float [5, 3] :=
  [[0.1388888888888889, 0.41666666666666663, 0.4444444444444445],
    [0.4227441285537701, 0.377008652657602, 0.20024721878862795],
    [0.5702106656496085, 0.3225046552845893, 0.10728467906580216],
    [0.1038924193963642, 0.44032306796166387, 0.45578451264197195],
    [0.034991840308140884, 0.30575343956845724, 0.6592547201234018]]

/-- The scales, by enumeration. -/
def wideScales : Tensor Float [5] :=
  [0.36000000000000004, 0.4494444444444444, 0.550964153275649, 0.4017192022076145,
    0.5600691897555153]

/-- The likelihood, the sum over the 243 paths. -/
def wideLikelihood : Float := 0.0200570074

/-- One Baum–Welch step of `wide`, by enumeration. -/
def wideStep : HMM Float 3 2 :=
  { initial := [0.23033274146371407, 0.4595145884026547, 0.31015267013363124]
    transition := [[0.4552626262209946, 0.3778980843936883, 0.16683928938531706],
      [0.16996754363314567, 0.5034928365063438, 0.32653961986051055],
      [0.1027597247640818, 0.2068326312714888, 0.6904076439644294]]
    emission := [[0.7211177852475716, 0.2788822147524284], [0.4081440321585127, 0.5918559678414873],
      [0.19658208589430554, 0.8034179141056944]] }

/-- PyTorch's log-likelihood of `small` at the symbols `t % 3` for `t < 1000`, by `logsumexp`. -/
def longLogLikelihood : Float := -1219.2055249613175

/-- The hidden paths of the four sequences. -/
def states : Array (Array Nat) :=
  #[#[0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    #[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    #[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1],
    #[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]

/-- The four sequences of 25 symbols drawn along them. -/
def sequenceSymbols : Array (Array Nat) :=
  #[#[0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    #[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 2],
    #[2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 1, 2, 2],
    #[2, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]]

/-- The epoch from `start`, by the Fisher identity. -/
def firstEpoch : HMM Float 2 3 :=
  { initial := [0.6126762781627114, 0.38732372183728864]
    transition := [[0.7163393056253845, 0.2836606943746154],
      [0.3533906008492375, 0.6466093991507625]]
    emission := [[0.6313038792711699, 0.02876463800363855, 0.3399314827251916],
      [0.2879129184347254, 0.03156834763061441, 0.6805187339346602]] }

/-- The log-likelihood of `start`. -/
def startLogLikelihood : Float := -110.77021368820407

/-- The model after 30 epochs. -/
def trained : HMM Float 2 3 :=
  { initial := [0.7000984588121445, 0.29990154118785556]
    transition := [[0.9454481570763984, 0.05455184292360154],
      [0.028202122975668598, 0.9717978770243314]]
    emission := [[0.9328294204326292, 0.019825659903702247, 0.047344919663668626],
      [0.0208409632465856, 0.04031655627356209, 0.9388424804798523]] }

/-- Its log-likelihood. -/
def trainedLogLikelihood : Float := -43.77957522658461

end Reference

/-- The four training sequences. -/
def dataset : Tensor (Fin 3) [4, 25] :=
  Tensor.stackLeading fun b => symbols sequenceSymbols[b.val]!

/-- The symbols `t % 3` for `t < 1000`. -/
def long : HMM.ObservationSeq 3 1000 := symbols ((Array.range 1000).map (· % 3))

/-- Fail unless the three parameters of two models agree within `tol`. -/
def assertModelApprox {S O : Nat} (label : String) (m m' : HMM Float S O) (tol : Float) :
    IO Unit := do
  assertTensorApprox s!"{label}: initial" m.initial m'.initial tol
  assertTensorApprox s!"{label}: transition" m.transition m'.transition tol
  assertTensorApprox s!"{label}: emission" m.emission m'.emission tol

/-- `observations` as a dataset of one sequence. -/
def oneSequence {O length : Nat} (observations : HMM.ObservationSeq O length) :
    Tensor (Fin O) [1, length] :=
  Tensor.stackLeading fun _ => observations

/-- Whether two models have the same parameters bit for bit. -/
def isSameModel {S O : Nat} (m m' : HMM Float S O) : Bool :=
  m.initial.toArray == m'.initial.toArray && m.transition.toArray == m'.transition.toArray &&
    m.emission.toArray == m'.emission.toArray

/-- The messages of `forwardScaled`, one row per step. -/
def messages {S O length : Nat} (m : HMM Float S O) (obs : HMM.ObservationSeq O length) :
    Tensor Float [length, S] :=
  Tensor.stackLeading fun t => ((HMM.forwardScaled m obs).getScalar t).message

/-- The scales of `forwardScaled`. -/
def scales {S O length : Nat} (m : HMM Float S O) (obs : HMM.ObservationSeq O length) :
    Tensor Float [length] :=
  Tensor.ofFn fun t => ((HMM.forwardScaled m obs).getScalar t).scale

/-- The forward pass of a model at a sequence: its messages and scales against the enumeration,
its likelihood within a relative `1e-15` and the observations it records. -/
def checkPass {S O length : Nat} (label : String) (m : HMM Float S O)
    (obs : HMM.ObservationSeq O length) (expectedMessages : Tensor Float [length, S])
    (expectedScales : Tensor Float [length]) (likelihood : Float) : IO Unit := do
  assertTensorApprox s!"HMM {label}: messages" (messages m obs) expectedMessages 1e-15
  assertTensorApprox s!"HMM {label}: scales" (scales m obs) expectedScales 1e-15
  let value := HMM.likelihood m obs
  expect s!"HMM {label}: likelihood {value} vs {likelihood}"
    ((value - likelihood).abs ≤ 1e-15 * likelihood)
  let steps := HMM.forwardScaled m obs
  for t in List.finRange length do
    expect s!"HMM {label}: observation {t}" ((steps.getScalar t).observation == obs.getScalar t)

/-- The forward pass and the likelihoods against the enumeration and PyTorch, and their
branches. -/
def checkForward : IO Unit := do
  checkPass "small" small smallObservations smallMessages smallScales smallLikelihood
  checkPass "wide" wide wideObservations wideMessages wideScales wideLikelihood
  let some value := HMM.logLikelihood small smallObservations
    | throw <| IO.userError "HMM: logLikelihood of small is none"
  Harness.assertApprox "HMM log-likelihood of small" value smallLogLikelihood 1e-14
  let some wideValue := HMM.logLikelihood wide wideObservations
    | throw <| IO.userError "HMM: logLikelihood of wide is none"
  Harness.assertApprox "HMM log-likelihood of wide" wideValue (Float.log wideLikelihood) 1e-14
  expect "HMM: the long likelihood does not underflow" (HMM.likelihood small long == 0)
  let some longValue := HMM.logLikelihood small long
    | throw <| IO.userError "HMM: logLikelihood of the long sequence is none"
  Harness.assertApprox "HMM long log-likelihood vs PyTorch" longValue longLogLikelihood 1e-10
  -- An empty sequence, and a symbol that no state emits.
  let half : HMM Float 2 3 := { small with initial := [0.3, 0.2] }
  let empty : HMM.ObservationSeq 3 0 := symbols #[]
  Harness.assertApprox "HMM likelihood of no symbols" (HMM.likelihood half empty) 0.5 1e-16
  let some emptyValue := HMM.logLikelihood half empty
    | throw <| IO.userError "HMM: logLikelihood of no symbols is none"
  Harness.assertApprox "HMM log-likelihood of no symbols" emptyValue (Float.log 0.5) 1e-16
  let nowhere : HMM Float 2 3 := { small with initial := [0, 0] }
  expect "HMM: no initial mass gives none" (HMM.logLikelihood nowhere empty).isNone
  let blocked : HMM Float 2 3 := { small with emission := [[0.5, 0.5, 0], [0.4, 0.6, 0]] }
  let unseen : HMM.ObservationSeq 3 3 := symbols #[0, 2, 1]
  let steps := HMM.forwardScaled blocked unseen
  expect "HMM: an unseen symbol has scale 0 and a uniform message"
    ((steps.getScalar 1).scale == 0 && (steps.getScalar 1).message.toArray == #[0.5, 0.5])
  expect "HMM: the step after it has a positive scale" ((steps.getScalar 2).scale > 0)
  expect "HMM: an unseen symbol has likelihood 0" (HMM.likelihood blocked unseen == 0)
  expect "HMM: an unseen symbol has log-likelihood none" (HMM.logLikelihood blocked unseen).isNone
  expect "HMM: Baum-Welch reports none" (HMM.baumWelchEpoch blocked (oneSequence unseen)).2.isNone
  let (uniform, scale) := HMM.normalizeVec (Tensor.zeros (α := Float) [3])
  expect "HMM: normalizeVec of zeros"
    (uniform.toArray == #[1 / 3, 1 / 3, 1 / 3] && scale == 0)
  let (normalized, total) := HMM.normalizeVec ([1, 3] : Tensor Float [2])
  expect "HMM: normalizeVec of 1, 3" (normalized.toArray == #[0.25, 0.75] && total == 4)

/-- `t` on dual numbers, with tangent one at the flat position `k` when `seeded`. -/
def lift {s : Shape} (t : Tensor Float s) (seeded : Bool) (k : Nat) :
    Tensor (Dual.Nested Float 1) s :=
  Dual.Nested.seedTensor (n := 1)
    (fun _ => Tensor.ofFlatFn fun i => if seeded && i.val == k then 1 else 0) t

/-- The derivative of the log-likelihood along entry `k` of parameter `which`, on dual numbers. -/
def derivative {S O length : Nat} (m : HMM Float S O) (obs : HMM.ObservationSeq O length)
    (which k : Nat) : IO Float := do
  let dual : HMM (Dual.Nested Float 1) S O :=
    { initial := lift m.initial (which == 0) k, transition := lift m.transition (which == 1) k,
      emission := lift m.emission (which == 2) k }
  let some value := HMM.logLikelihood dual obs
    | throw <| IO.userError "HMM: the dual log-likelihood is none"
  pure (Dual.Nested.tangent value)

/-- The gradient of the log-likelihood with respect to the three parameters, on dual numbers. -/
def gradient {S O length : Nat} (m : HMM Float S O) (obs : HMM.ObservationSeq O length) :
    IO (TensorPack Float (Parameters S O)) := do
  let along (which : Nat) (s : Shape) : IO (Tensor Float s) := do
    let mut values : Array Float := #[]
    for k in [0:Shape.size s] do
      values := values.push (← derivative m obs which k)
    pure (Tensor.ofFlatFn fun i => values[i.val]!)
  pure (.cons (← along 0 [S]) (.cons (← along 1 [S, S]) (.cons (← along 2 [S, O]) .nil)))

/-- The model of a pack of parameters. -/
def unpack {S O : Nat} : TensorPack Float (Parameters S O) → HMM Float S O
  | .cons initial (.cons transition (.cons emission .nil)) => { initial, transition, emission }

/-- The log-likelihood of `smallObservations` under the model of a pack, NaN when it is none. -/
def smallObjective (p : TensorPack Float (Parameters 2 3)) : Float :=
  (HMM.logLikelihood (unpack p) smallObservations).getD (0 / 0)

/-- Each row of `θ * g`, normalized: the Baum–Welch step by Fisher's identity. -/
def fisherStep {S O : Nat} (m : HMM Float S O) : TensorPack Float (Parameters S O) → HMM Float S O
  | .cons gInitial (.cons gTransition (.cons gEmission .nil)) =>
    let rows {c : Nat} (θ g : Tensor Float [S, c]) : Tensor Float [S, c] :=
      Tensor.stackLeading fun i => (HMM.normalizeVec (Tensor.unstack θ i * Tensor.unstack g i)).1
    { initial := (HMM.normalizeVec (m.initial * gInitial)).1
      transition := rows m.transition gTransition, emission := rows m.emission gEmission }

/-- The dual gradient against PyTorch and central differences, and Baum–Welch steps against the
enumeration and Fisher's identity. -/
def checkGradients : IO Unit := do
  let g ← gradient small smallObservations
  assertPackApprox "HMM gradient vs PyTorch" 1e-12 g smallGradient 0
  checkPack "HMM gradient vs central differences" 1e-6 1e-8 smallObjective
    (.cons small.initial (.cons small.transition (.cons small.emission .nil))) g 0
  let (step, reported) := HMM.baumWelchEpoch small (oneSequence smallObservations)
  assertModelApprox "HMM step of small vs the enumeration" step smallStep 1e-14
  assertModelApprox "HMM step of small vs Fisher's identity" step (fisherStep small g) 1e-14
  expect "HMM: the step reports logLikelihood"
    (reported == HMM.logLikelihood small smallObservations)
  let (wideStepped, _) := HMM.baumWelchEpoch wide (oneSequence wideObservations)
  assertModelApprox "HMM step of wide vs the enumeration" wideStepped wideStep 1e-14
  let wideGradient ← gradient wide wideObservations
  assertModelApprox "HMM step of wide vs Fisher's identity" wideStepped
    (fisherStep wide wideGradient) 1e-14
  let uniform : HMM Float 2 3 := HMM.init
  let (fromUniform, _) := HMM.baumWelchEpoch uniform (oneSequence smallObservations)
  let row {r c : Nat} (t : Tensor Float [r, c]) (i : Fin r) := (Tensor.unstack t i).toArray
  expect "HMM: a step from HMM.init keeps the states interchangeable"
    (fromUniform.initial.toArray == #[0.5, 0.5] &&
      row fromUniform.transition 0 == row fromUniform.transition 1 &&
      row fromUniform.emission 0 == row fromUniform.emission 1)
  let empty : HMM.ObservationSeq 3 0 := symbols #[]
  expect "HMM: a step on no symbols gives HMM.init"
    (isSameModel (HMM.baumWelchEpoch small (oneSequence empty)).1 uniform)
  let noSequences : Tensor (Fin 3) [0, 25] := Tensor.stackLeading fun b => b.elim0
  let (fromNone, noneValue) := HMM.baumWelchEpoch small noSequences
  expect "HMM: an epoch on no sequences gives HMM.init and log-likelihood 0"
    (isSameModel fromNone uniform && noneValue == some 0)

/-- `epochs` Baum–Welch epochs from `start` on `dataset`, with the log-likelihood before each. -/
def train (epochs : Nat) : HMM Float 2 3 × Array Float := Id.run do
  let mut model := start
  let mut logLikelihoods : Array Float := #[]
  for _ in [0:epochs] do
    let (next, logLikelihood) := HMM.baumWelchEpoch model dataset
    logLikelihoods := logLikelihoods.push (logLikelihood.getD (0 / 0))
    model := next
  pure (model, logLikelihoods)

/-- The number of steps at which the larger entry of the trained model's message is the hidden
state. -/
def filteringHits (m : HMM Float 2 3) : Nat :=
  (List.finRange 4).foldl (fun total b =>
    let steps := HMM.forwardScaled m (Tensor.unstack dataset b)
    (List.finRange 25).foldl (fun total t =>
      let message := (steps.getScalar t).message
      let guess := if message.getScalar 1 > message.getScalar 0 then 1 else 0
      if guess == (states[b.val]!)[t.val]! then total + 1 else total) total) 0

/-- Thirty epochs raise the log-likelihood to PyTorch's, below half the first negative
log-likelihood, and the trained messages find the hidden states. -/
def checkTraining : IO Unit := do
  let (first, initial) := HMM.baumWelchEpoch start dataset
  assertModelApprox "HMM first epoch vs PyTorch" first firstEpoch 1e-11
  Harness.assertApprox "HMM start log-likelihood vs PyTorch" (initial.getD (0 / 0))
    startLogLikelihood 1e-11
  let (model, logLikelihoods) := train 30
  let some final := (HMM.baumWelchEpoch model dataset).2
    | throw <| IO.userError "HMM: the trained log-likelihood is none"
  let path := logLikelihoods.push final
  for i in [0:30] do
    expect s!"HMM: epoch {i} lowered the log-likelihood to {path[i + 1]!}"
      (path[i + 1]! ≥ path[i]! - 1e-12)
  Harness.assertApprox "HMM trained log-likelihood vs PyTorch" final trainedLogLikelihood 1e-11
  assertModelApprox "HMM trained model vs PyTorch" model trained 1e-11
  expect s!"HMM: negative log-likelihood {-final} is not below half of {-path[0]!} and 45"
    (-final < -path[0]! / 2 && -final < 45)
  let hits := filteringHits model
  expect s!"HMM: the trained messages find {hits} of 100 hidden states"
    (hits == 98 && hits == filteringHits
      { initial := [0.5, 0.5], transition := [[0.95, 0.05], [0.05, 0.95]]
        emission := [[0.95, 0.04, 0.01], [0.01, 0.04, 0.95]] })
  let some uniformValue := (HMM.baumWelchEpoch (HMM.init : HMM Float 2 3) dataset).2
    | throw <| IO.userError "HMM: the log-likelihood of HMM.init is none"
  Harness.assertApprox "HMM log-likelihood of HMM.init" uniformValue (100 * Float.log (1 / 3))
    1e-12

/-- Run every check. -/
def run : IO Unit := do
  checkForward
  checkGradients
  checkTraining
  IO.println "hmm: path enumeration, dual gradients, Baum-Welch against PyTorch, learning: ok"

end TorchLeanTest.Models.HMM
