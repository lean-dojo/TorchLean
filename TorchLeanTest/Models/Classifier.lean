/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Autograd.Function
public import TorchLean.NN.Models.BERT
public import TorchLean.NN.Models.Classifier
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session
public import TorchLean.Tensor.Literal
public import TorchLeanTest.Harness.Model

/-!
# The classifier on a feature model: logits, gradients and training

`nn.Sequential.classifier` on features `Linear(4, 6)`, `tanh` and a reshape to `[2, 3]`, with three
outputs, against PyTorch, with the values from `scripts/checks/classical_reference.py classifier`,
run with NumPy 2.5.0 and PyTorch 2.13.0 on `numpy.random.default_rng(20)`. Twelve inputs in four
dimensions lie around three centres, four to a class, with the start state drawn from the same
generator and rounded to two decimals.

* Forward: at the start the logits of every input are PyTorch's within `1e-14`. One input of the
  twelve gets its label at the start.
* Gradients: the tape's gradient of the cross-entropy of the first input against its one-hot
  label, with respect to the four parameters, the input and the target, is PyTorch autograd's
  within `1e-12` and agrees with central differences at `h = 1e-6` within `1e-8`; the script's
  central differences of PyTorch's loss are within `1.5e-10` of autograd, the rounding of two
  values near `1.07` divided by `2e-6`.
* Targets: the cross-entropy of PyTorch's start logits of the twelve inputs against their labels
  as class indices (`Loss.ClassTarget.labels`) and against their one-hot rows
  (`Loss.ClassTarget.weights`) is PyTorch's loss before the first training step within `1e-14`, at
  the mean, and twelve times it within `1e-13` at the sum; `Loss.nll` without a reduction gives the
  first input the cross-entropy of its row, PyTorch's within `1e-14`. Against TorchLean's own
  semantics, by bits: the two targets agree at either reduction, each unreduced term is the
  cross-entropy of its row alone against its one-hot label, and the summed loss is the sum of the
  terms and the mean loss that sum over twelve. `Loss.bert` of two positions of two classes, the
  first ignored (mask `[0, 1]`), at the MLM logits `[[1e308, -1e308], [0, 0]]` and the labels
  `[1, 0]`, plus the NSP logits `[0, 0]` against `[1, 0]`, is `2 log 2` on the tape, where the
  first position's infinite term times its mask would be a NaN, with the gradient `[0, 0]` on the
  first row of logits and `[-1/2, 1/2]` on the second.
* Training: the trainer's 100 full-batch SGD steps at `lr = 0.5` on the mean cross-entropy give
  PyTorch's loss before every tenth step and after the last within `1e-12`, its trained state within
  `1e-10` and its predictions; the loss falls from `1.127` to `0.0078`, below half its start and
  below `0.01`, and every input gets its label. Both runs are binary64, so the differences are the
  summation order of the matrix products.

`TorchLeanTest/CUDA/Classifier.lean` repeats the training on CUDA.
-/

@[expose] public section

namespace TorchLeanTest.Models.Classifier

open TorchLean
open scoped TorchLean.nn.Sequential
open TorchLeanTest.Harness.Gradient
open TorchLeanTest.Harness.Model (Learned trainSession)

/-! The values that `classical_reference.py classifier` prints. -/

section Reference

/-- Twelve inputs over four features, four around each of three centres with noise of scale `0.3`,
rounded to two decimals. -/
def input : Tensor Float [12, 4] :=
  [[0.89, 0.36, -0.58, 0.6], [1.12, -0.15, -1.27, 0.23], [0.7, 0.28, -1.02, 0.54],
    [0.81, -0.33, -1.36, 0.25], [-0.82, 1.01, -0.14, -0.57], [-1.43, 1.37, -0.36, -0.49],
    [-0.36, 0.23, -0.42, -0.72], [-0.97, 0.49, -0.07, -0.51], [0.05, -1.72, 1.19, 0.48],
    [0.13, -1.22, 0.82, -0.79], [0.14, -0.55, 1.2, -0.89], [-0.13, -1.03, 0.85, 0.31]]

/-- The class of each input, its centre. -/
def labels : Array Nat := #[0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]

/-- The start of the first layer's weight, uniform in `±1/2` as `torch.nn.Linear(4, 6)` draws it,
rounded to two decimals. -/
def startW1 : Tensor Float [6, 4] :=
  [[0.48, -0.21, -0.05, -0.2], [-0.46, -0.26, -0.17, 0.08], [-0.43, 0.43, -0.3, 0.03],
    [-0.14, -0.14, 0.41, 0.39], [0.11, -0.22, -0.35, -0.03], [-0.33, -0.0, -0.43, -0.48]]

/-- The start of its bias. -/
def startB1 : Tensor Float [6] := [0.03, -0.11, 0.5, -0.13, 0.03, -0.11]

/-- The start of the head's weight, uniform in `±0.4`, about `1/√6`, rounded to two decimals. -/
def startW2 : Tensor Float [3, 6] :=
  [[0.22, -0.1, -0.19, -0.03, 0.24, 0.02], [0.14, 0.08, -0.21, -0.01, -0.09, 0.24],
    [-0.18, 0.25, -0.11, -0.13, 0.34, 0.3]]

/-- The start of its bias. -/
def startB2 : Tensor Float [3] := [0.03, 0.26, 0.29]

/-- PyTorch's logits of the inputs at the start. -/
def startLogits : Tensor Float [12, 3] :=
  [[0.10912804380422003, 0.05633850465750803, 0.07491114780150304],
    [0.2721034177933982, 0.18632855512413013, 0.323932729848456],
    [0.10283051841548964, 0.08586291770213411, 0.24805657468300346],
    [0.22879446835103828, 0.20415621679936125, 0.4234857395299272],
    [-0.2558910124593784, 0.15054825244075254, 0.38548476831274936],
    [-0.3619956688317084, 0.16517587368360187, 0.5123138552494639],
    [-0.05775902552518719, 0.22391039669141863, 0.47058572461246995],
    [-0.24884836698116528, 0.1703935337394415, 0.441500669527417],
    [0.1358490099623993, 0.2476787562423904, 0.04018858120476837],
    [0.20289368241924569, 0.3520130197587937, 0.20750727994680365],
    [0.10389768961884108, 0.2806863880803187, 0.020873367743218407],
    [0.02290042152486582, 0.18208225540504464, 0.07538356711974756]]

/-- How many inputs have their class's logit largest at the start. -/
def startCorrect : Nat := 1

/-- The cross-entropy of the first input against its one-hot target at the start. -/
def sampleLoss : Float := 1.0698497551860358

/-- PyTorch's float64 gradient of `sampleLoss` with respect to the first layer's weight. -/
def torchGradWeight1 : Tensor Float [6, 4] :=
  [[-0.12990821733404884, -0.05254714409017705, 0.0846592877008408, -0.08757857348362842],
    [0.12595638758156766, 0.05094865115658916, -0.08208393797450476, 0.08491441859431527],
    [0.014465773240733096, 0.005851324007487544, -0.009427133123174376, 0.009752206679145907],
    [-0.02158797698192563, -0.008732215408419355, 0.014068569269120071, -0.014553692347365591],
    [-0.06258944277131927, -0.02531707797491566, 0.040788625626253, -0.042195129958192766],
    [0.12106325134260049, 0.04896940503745637, -0.07889515256034638, 0.0816156750624273]]

/-- Its gradient with respect to the first layer's bias. -/
def torchGradBias1 : Tensor Float [6] :=
  [-0.1459642891393807, 0.14152403099052546, 0.01625367779857651, -0.024256153912275986,
    -0.07032521659698794, 0.1360261251040455]

/-- Its gradient with respect to the head's weight. -/
def torchGradWeight2 : Tensor Float [3, 6] :=
  [[-0.1857083549303275, 0.285956759383102, -0.2847308601955578, 0.19665169978430835,
    -0.15079161247545098, 0.27299079753585903],
    [0.0919919284993438, -0.14165067464489434, 0.14104341693454372, -0.09741279067718579,
    0.07469567666111025, -0.13522789503638244],
    [0.09371642643098375, -0.14430608473820775, 0.14368744326101415, -0.09923890910712262,
    0.07609593581434075, -0.13776290249947665]]

/-- Its gradient with respect to the head's bias. -/
def torchGradBias2 : Tensor Float [3] :=
  [-0.6569399434587596, 0.32541978162314766, 0.3315201618356121]

/-- Its gradient with respect to the input. -/
def torchGradInput : Tensor Float [4] :=
  [-0.19138152805821737, 0.01971274331417721, -0.06545940524082018, -0.03164029293674435]

/-- Its gradient with respect to the target, minus the log-probabilities. -/
def torchGradTarget : Tensor Float [3] :=
  [1.0698497551860358, 1.1226392943327477, 1.1040666511887527]

/-- PyTorch's mean cross-entropy before steps `0, 10, ..., 90` of full-batch SGD at `lr = 0.5`. -/
def trainingLosses : Array Float :=
  #[1.1271281557380914, 0.17200539575025955, 0.06049175230687945, 0.03462813210894591,
    0.023790110746112546, 0.017950978166834275, 0.014336602051773319, 0.011893252509303738,
    0.01013780668366782, 0.008819065481854434]

/-- The mean cross-entropy after 100 steps. -/
def trainedLoss : Float := 0.00779406034512574

/-- The first layer's weight after 100 steps. -/
def trainedW1 : Tensor Float [6, 4] :=
  [[0.9443982533876395, 0.08767796143748616, -0.6533862842718453, 0.2728091720978462],
    [-0.8544270012121143, -0.5728058349603238, 0.5303772675889986, -0.3359643089810712],
    [-0.4847420917737739, 0.8871944796727537, -0.8724465459052989, 0.10271239615390702],
    [-0.11483084405106327, -0.5701967667745559, 0.951570910500156, 0.24146877392758656],
    [0.8753138102525033, -0.817569865059386, -0.08594791881419218, 0.382529632784707],
    [-1.003197901206237, 0.4066321025177376, -0.4021119707186252, -0.7760471379418933]]

/-- Its bias. -/
def trainedB1 : Tensor Float [6] :=
  [-0.2680681173359723, 0.10183370005865362, 0.41380953566342454, -0.1587198676581149,
    0.08409080225742095, -0.28419666946293726]

/-- The head's weight after 100 steps. -/
def trainedW2 : Tensor Float [3, 6] :=
  [[1.221791678500074, -1.048359485198185, 0.22862802474228422, -0.6438626093538775,
    0.9366443517461703, -0.5850136825765994],
    [-0.534479007456837, 0.3679686056732934, 0.7250824524346786, -0.4931175324836064,
    -1.0576812121679753, 1.4479381617187788],
    [-0.5073126710432365, 0.9103908795248918, -1.4637104771769638, 0.9669801418374837,
    0.6110368604218059, -0.3029244791421793]]

/-- Its bias. -/
def trainedB2 : Tensor Float [3] := [0.020640912851147896, 0.2370348543364116, 0.3223242328124409]

/-- The class of the largest of each input's logits. -/
def trainedPredictions : Array Nat := #[0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]

end Reference

/-- PyTorch's gradients in the order of `lossProgram`'s arguments. -/
def torchGradient : TensorPack Float [[6, 4], [6], [3, 6], [3], [4], [3]] :=
  .cons torchGradWeight1 (.cons torchGradBias1 (.cons torchGradWeight2 (.cons torchGradBias2
    (.cons torchGradInput (.cons torchGradTarget .nil)))))

/-- The features: `Linear(4, 6)`, `tanh` and a reshape of the six values to `[2, 3]`, so that the
classifier has a shape to flatten. -/
def features : nn.Sequential [4] [2, 3] :=
  nn.Sequential.fromLayer (nn.Layer.linear 4 6) >>> .fromLayer (nn.Layer.op .tanh) >>>
    .fromLayer (nn.Layer.op (.reshape (s := [6]) (t := [2, 3]) rfl))

/-- Three logits on the flattened features. -/
def model : nn.Sequential [4] [3] := nn.Sequential.classifier features 3

/-- The start: the features' state followed by the head's weight and bias. -/
def start : TensorPack Float (nn.Sequential.stateShapes model) :=
  .cons startW1 (.cons startB1 (.cons startW2 (.cons startB2 .nil)))

/-- PyTorch's trained state, in the same order. -/
def trainedState : TensorPack Float (nn.Sequential.stateShapes model) :=
  .cons trainedW1 (.cons trainedB1 (.cons trainedW2 (.cons trainedB2 .nil)))

/-- The one-hot vector of class `k`. -/
def oneHot (k : Nat) : Tensor Float [3] := Tensor.ofFn fun j => if j.val = k then 1 else 0

/-- The twelve inputs with the one-hot vectors of their labels. -/
def samples : Array (Sample.Supervised Float [4] [3]) :=
  (List.finRange 12).toArray.map fun i =>
    { input := Tensor.unstack input i, target := oneHot labels[i.val]! }

/-- The class of the largest of three logits, the first of equal ones: `Tensor.argmax`. -/
def argmax (logits : Tensor Float [3]) : Nat :=
  (Tensor.argmax logits ⟨0, Nat.one_pos⟩ false).item.val

/-- At the start, the logits of every input are PyTorch's. -/
def checkForward : IO Unit := do
  let mut right := 0
  for i in List.finRange 12 do
    let x := Tensor.unstack input i
    let logits ← IO.ofExcept (model.functionalCall start x)
    assertTensorApprox s!"classifier logits of input {i} vs PyTorch" logits
      (Tensor.unstack startLogits i) 1e-14
    if argmax logits == labels[i.val]! then right := right + 1
  unless right == startCorrect do
    throw <| IO.userError s!"classifier: {right} inputs classified at the start"

/-- The cross-entropy of the classifier's logits at the state `w₁ b₁ w₂ b₂` and the input `x`
against `target`. -/
def loss {β : Type} [Storage β] [Context β] {m : Type → Type} [Monad m] [Ops (m := m) (α := β)]
    (w₁ : Ops.Ref (m := m) (α := β) [6, 4]) (b₁ : Ops.Ref (m := m) (α := β) [6])
    (w₂ : Ops.Ref (m := m) (α := β) [3, 6]) (b₂ : Ops.Ref (m := m) (α := β) [3])
    (x : Ops.Ref (m := m) (α := β) [4]) (target : Ops.Ref (m := m) (α := β) [3]) :
    m (Ops.Ref (m := m) (α := β) .scalar) := do
  let logits ← nn.Sequential.forwardState (α := β) (m := m) model .eval
    (.cons w₁ (.cons b₁ (.cons w₂ (.cons b₂ .nil)))) x
  Loss.crossEntropy 0 logits (.weights target)

/-- `loss` as a program over the state, the input and the target. -/
def lossProgram : ∀ {β : Type}, [Storage β] → [Context β] →
    Program β [[6, 4], [6], [3, 6], [3], [4], [3]] .scalar :=
  fun {β} _ _ {m} _ _ => fun w₁ b₁ w₂ b₂ x target => loss (β := β) (m := m) w₁ b₁ w₂ b₂ x target

/-- The arguments of `lossProgram` at the start, the first input and its one-hot target. -/
def arguments : TensorPack Float [[6, 4], [6], [3, 6], [3], [4], [3]] :=
  .cons startW1 (.cons startB1 (.cons startW2 (.cons startB2
    (.cons (Tensor.unstack input 0) (.cons (oneHot labels[0]!) .nil)))))

/-- The cross-entropy in the pure interpreter, at a pack of arguments. -/
def lossAt : TensorPack Float [[6, 4], [6], [3, 6], [3], [4], [3]] → Float
  | .cons w₁ (.cons b₁ (.cons w₂ (.cons b₂ (.cons x (.cons target .nil))))) =>
    (Id.run (loss (β := Float) (m := Id) w₁ b₁ w₂ b₂ x target)).item

/-- The tape's gradients of the cross-entropy agree with PyTorch and with central differences. -/
def checkGradients : IO Unit := do
  let graph ← Program.lowerToTypedGraph (α := Float)
    (paramShapes := [[6, 4], [6], [3, 6], [3]]) (inputShapes := [[4], [3]]) lossProgram
  let (gradients, value) ← IO.ofExcept (graph.vjpChecked arguments () (Tensor.scalar 1))
  Harness.assertApprox "classifier cross-entropy on the graph" value.item sampleLoss 1e-14
  Harness.assertApprox "classifier cross-entropy in the interpreter" (lossAt arguments) sampleLoss
    1e-14
  assertPackApprox "classifier cross-entropy gradient vs PyTorch" 1e-12 gradients torchGradient 0
  checkPack "classifier cross-entropy gradient vs central differences" 1e-6 1e-8 lossAt arguments
    gradients 0

/-- The labels as class indices. -/
def classes : Tensor (Fin 3) [12] := [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]

/-- The cross-entropy of PyTorch's start logits along axis `1` against `target` at `reduction`, in
the pure interpreter. -/
def startLoss (target : Loss.ClassTarget (m := Id) (α := Float) [12, 3] 1)
    (reduction : Loss.Reduction) : Float :=
  (Id.run (Loss.crossEntropy (m := Id) (α := Float) 1 startLogits target reduction)).item

/-- `Loss.bert` of two positions of two classes at the MLM logits `mlm`, the labels `[1, 0]` and
the mask `[0, 1]`, which ignores the first, plus the NSP logits `[0, 0]` against `[1, 0]`. -/
def bertIgnoringFirst {m : Type → Type} [Monad m] [Ops (m := m) (α := Float)]
    (mlm : Ops.Ref (m := m) (α := Float) [2, 2]) : m (Ops.Ref (m := m) (α := Float) .scalar) := do
  let pair (a b : Float) : Tensor Float [2] := Tensor.ofFn fun i => if i.val = 0 then a else b
  Loss.bert (batchShape := []) (sequenceLength := 2) (vocabularySize := 2) mlm
    (Ops.dataConst (Tensor.ofFn fun i : Fin 2 => if i.val = 0 then (1 : Fin 2) else 0))
    (← Ops.const (pair 0 1)) (← Ops.const (pair 0 0)) (← Ops.const (pair 1 0))

/-- The cross-entropy of PyTorch's start logits against the class indices and against their
one-hot rows is PyTorch's loss before the first step at the mean and twelve times it at the sum, and
the first unreduced term of `Loss.nll` is the cross-entropy of the first input. In TorchLean's own
semantics, the two targets give the same bits at either reduction, each unreduced term has the bits
of the cross-entropy of its row against its one-hot label, and the summed loss is the sum of the
terms, the mean loss that sum divided by twelve. `bertIgnoringFirst` at the logits
`[[1e308, -1e308], [0, 0]]` is `2 log 2` on the tape, with no gradient on the ignored row. -/
def checkTargets : IO Unit := do
  let indices : Loss.ClassTarget (m := Id) (α := Float) [12, 3] 1 :=
    .labels (leading := [12]) (trailing := []) classes
  let rows : Loss.ClassTarget (m := Id) (α := Float) [12, 3] 1 :=
    .weights (Tensor.stackLeading fun i : Fin 12 => oneHot labels[i.val]!)
  for (name, target) in [("class indices", indices), ("one-hot rows", rows)] do
    Harness.assertApprox s!"classifier mean cross-entropy against the {name}"
      (startLoss target .mean) trainingLosses[0]! 1e-14
    Harness.assertApprox s!"classifier summed cross-entropy against the {name}"
      (startLoss target .sum) (12 * trainingLosses[0]!) 1e-13
  for (name, reduction) in [("mean", Loss.Reduction.mean), ("summed", .sum)] do
    unless (startLoss indices reduction).toBits == (startLoss rows reduction).toBits do
      throw <| IO.userError s!"classifier: the {name} cross-entropy against the class indices, \
        {startLoss indices reduction}, is not that against their one-hot rows, \
        {startLoss rows reduction}"
  let logProbs := Id.run (Ops.apply (m := Id) (α := Float)
    (.logSoftmax (s := [12, 3]) ⟨1, by decide⟩) (startLogits, ()))
  let terms : Tensor Float [12] := Id.run (Loss.nll (m := Id) (α := Float) (leading := [12])
    (trailing := []) 1 rfl logProbs classes (reduction := none))
  Harness.assertApprox "classifier unreduced cross-entropy of the first input"
    (Tensor.unstack terms 0).item sampleLoss 1e-14
  for i in List.finRange 12 do
    let row := (Id.run (Loss.crossEntropy (m := Id) (α := Float) 0 (Tensor.unstack startLogits i)
      (.weights (oneHot labels[i.val]!)))).item
    unless (Tensor.unstack terms i).item.toBits == row.toBits do
      throw <| IO.userError s!"classifier: the unreduced cross-entropy of input {i}, \
        {(Tensor.unstack terms i).item}, is not the cross-entropy of its row, {row}"
  unless (startLoss indices .sum).toBits == (Tensor.sum terms).toBits &&
      (startLoss indices .mean).toBits == (Tensor.sum terms / 12).toBits do
    throw <| IO.userError s!"classifier: the summed and mean cross-entropy, \
      {startLoss indices .sum} and {startLoss indices .mean}, are not the sum of the unreduced \
      terms, {Tensor.sum terms}, and that sum over twelve"
  let ignoring : Program Float [[2, 2]] [] := fun mlm => bertIgnoringFirst mlm
  let (gradient, value) ← autograd.grad ignoring [[1e308, -1e308], [0, 0]] (value := true)
  Harness.assertApprox "BERT loss with an ignored infinite term" value.item (2 * Float.log 2)
    1e-15
  unless gradient.toArray == #[0, 0, -1 / 2, 1 / 2] do
    throw <| IO.userError s!"BERT loss with an ignored infinite term: gradient \
      {gradient.toArray}, expected [0, 0, -1/2, 1/2]"

/-- A trainer of `model` on the mean cross-entropy, with SGD at `lr = 0.5`, in binary64 on
`device`. -/
def trainer (device : Backend.Device) : TorchLean.Trainer [4] [3] :=
  Trainer.create model
    { objective := .crossEntropy 0, optimizer := optim.sgd { lr := 0.5 }
      precision := .binary64, backend := .maintained device }

/-- 100 full-batch steps from `start` with the trainer on `device`, keeping the loss each step
reports (`Harness.Model.trainSession`). -/
def train (device : Backend.Device) : IO (Learned (trainer device)) :=
  trainSession (trainer device) samples 100 (history := true) (initialState? := some start)

/-- The class the trained model of `run` gives each input. -/
def predictions {device : Backend.Device} (run : Learned (trainer device)) : IO (Array Nat) :=
  samples.mapM fun sample => do pure (argmax (← run.session.predict sample.input))

/-- The loss falls below half its start and below `0.01`, and every input gets its label. -/
def checkLearned {device : Backend.Device} (label : String) (run : Learned (trainer device)) :
    IO Unit := do
  let (initial, final) := (run.updates[0]!, run.after)
  unless final < initial / 2 && final < 0.01 do
    throw <| IO.userError s!"classifier{label}: loss {final} from {initial}"
  let predictions ← predictions run
  unless predictions == labels do
    throw <| IO.userError s!"classifier{label}: predictions {predictions}, labels {labels}"

/-- The trainer's losses, trained state and predictions are PyTorch's, and the model learned. -/
def checkTraining : IO Unit := do
  let run ← train .cpu
  for k in [0:10] do
    Harness.assertApprox s!"classifier loss before step {10 * k} vs PyTorch" run.updates[10 * k]!
      trainingLosses[k]! 1e-12
  Harness.assertApprox "classifier trained loss vs PyTorch" run.after trainedLoss 1e-12
  assertPackApprox "classifier trained state vs PyTorch" 1e-10 (← run.session.state) trainedState 0
  let predictions ← predictions run
  unless predictions == trainedPredictions do
    throw <| IO.userError s!"classifier: predictions {predictions} are not PyTorch's"
  checkLearned "" run

/-- Run every check. -/
def run : IO Unit := do
  checkForward
  checkGradients
  checkTargets
  checkTraining
  IO.println "classifier: logits, cross-entropy gradients and targets, SGD training against \
    PyTorch: ok"

end TorchLeanTest.Models.Classifier
