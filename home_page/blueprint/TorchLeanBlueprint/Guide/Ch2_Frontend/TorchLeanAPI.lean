import VersoManual
import TorchLean.NN.LoRA
import TorchLean.NN.Autograd.Function
import TorchLean.NN.Autograd.Frontend
import TorchLean.NN.Autograd.Differential
import TorchLean.NN.Autograd.Complex
import TorchLean.NN.CLI.Training.Command
import TorchLean.NN.Data.CausalLM
import TorchLean.NN.Models.KAN
import TorchLean.NN.Models.CNN
import TorchLean.NN.Models.ResNet
import TorchLean.NN.Models.UNet
import TorchLean.NN.Models.Recurrent
import TorchLean.NN.Models.CausalTransformer.LanguageModel
import TorchLean.NN.Models.Mamba
import TorchLean.NN.Models.MaskedPatchReconstructor
import TorchLean.NN.Models.Diffusion.NoisePredictor
import TorchLean.NN.Models.FNO
import TorchLean.NN.Models.PPO
import TorchLean.NN.Builder.MoE
import TorchLean.NN.Sequential.Training
import TorchLean.NN.RL.CLI
import TorchLean.NN.RL.PPO.ActorCritic
import TorchLean.NN.SelfSupervised
import TorchLean.NN.Text.Vocabulary
import TorchLean.NN.Text.GPT2BPE
import TorchLean.NN.Text.Generation
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Trainer.Train
import TorchLean.NN.Data.Image
import TorchLean.NN.Models.KNN
import TorchLeanExamples.Models.Classical.KNN
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean Arithmetic
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: the namespaces, operations and interfaces of the TorchLean API. -/

#doc (Manual) "TorchLean API" =>
%%%
tag := "torchlean-api"
file := "TorchLean-API"
%%%

Here we give the signatures and examples for the public API. We cover the namespaces, naming
conventions, the core tensor operations with their signatures, the model, trainer and
configuration types, runtime arithmetic, datasets, differentiation, and the classical models. Each
interface comes with an elaborated example and, where it helps, the PyTorch call it corresponds
to {Informal.citep pytorch2019}[]. The {ref "api_tour"}[API tour] covers the same ground more
briefly, and the {ref "tensors-shapes"}[tensor page] develops the tensor type and the shape rules
in detail.

The tensor, model and training examples need these imports:

```
import TorchLean.NN.Autograd.Function
import TorchLean.NN.Data.Dataset
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Trainer.Train
open TorchLean
```

Proof and backend modules are imported separately, only by the files that use them. Lean's module
system makes these dependencies explicit {Informal.citep lean4}[].

# Namespace Map

:::table +header
*
  * Namespace
  * Responsibility
*
  * `Tensor`, `Shape`
  * shape-indexed values and constructors
*
  * `nn`
  * layers, blocks, model families, functional operations
*
  * `Data`
  * datasets, loaders, batching, text and checkpoint helpers
*
  * `Trainer`
  * configuration, training, reports, prediction, manual loops
*
  * `optim`
  * optimizer configuration
*
  * `autograd`
  * function and model derivatives
*
  * `Arithmetic`, `Backend`
  * arithmetic semantics, device, and backend-contract selection
*
  * `Verification`
  * model-to-IR lowering and IBP/CROWN helpers
*
  * one per model, such as `KNN` or `PCA`
  * mathematical definitions for classical and statistical models
:::

`Tensor` holds shape-indexed values and their operations, `nn` composes operations into layers and
models, and `Trainer` attaches an objective and runs the updates. The spellings `nn.linear`,
`nn.op` and `optim.adam` are lowercase. Specification, runtime and proof declarations all sit
under the `TorchLean` root with short names, and an application imports the module that holds a
declaration when it needs it.

# Naming And Dot Syntax

Dot syntax is used when the value before the dot is the subject of the operation:
`tensor.reshape`, `module.forward`, `trainer.train`, `trained.predict` and `result.printSummary`.
A choice such as a device or a loss is a constructor of its own type. Where Lean expects that type,
a leading dot names it, as in `device := .cpu`, and opening the type's namespace allows the plain
name. The choices are the devices `cpu` and `cuda` in `Backend.Device`, the arithmetic modes
`native`, `ieee` and `complex` in `Arithmetic`, the losses `mse` and `crossEntropy` in
`autograd.Model.Loss`, activations such as `relu` in `Activation.Kind`, the verifier's `ibp` and
`crown` in `Verification.Algorithm`, and its `outputBounds` and `topLabel` in
`Verification.Property`. We open `Arithmetic` here. Losses and verifier choices are written with
a leading dot, as in `objective := .mse`, `(algorithm := .ibp)` and `(property := .topLabel 0)`. A
choice whose name is a generic word is written with its type, as in `nn.Mode.eval` or
`Loss.Reduction.sum`, so that it can't capture a variable of the same name.

Application code writes shapes as `[]`, `[width]` or `[batch, width]`, never through the list
constructors, and reads results through named fields rather than positional tuple projections.
Transforms that return several values are destructured, and training progress is
`result.loss.before` and `result.loss.after`. A model's state is a `TensorPack α shapes`, the
collection of differently shaped tensors that lower-level graph code also uses, but most training
code goes through the model's typed state and the trainer interfaces.

# Tensor Operations

The examples in this section use two vectors and two matrices:

```lean (name := apiVecs)
/-- Two vectors and two matrices to work with. -/
def apiV1 : Tensor Float [3] := [1.0, 2.0, 3.0]

def apiV2 : Tensor Float [3] := [4.0, 5.0, 6.0]

def apiM1 : Tensor Float [2, 3] :=
  [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]

def apiM2 : Tensor Float [3, 2] :=
  [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]

#check apiM1
```
```leanOutput apiVecs (whitespace := lax)
apiM1 : Tensor Float [2, 3]
```

List literals are checked against the declared shape, so a row of the wrong length is an
elaboration error. The shape `[2, 3]` fixes the row and column coordinate of each of the six
entries, which is what distinguishes, for example, a transpose from a reshape with the same entry
count.

## Dot Product

```lean (name := apiDot)
#eval Tensor.dot apiV1 apiV2
```
```leanOutput apiDot (whitespace := lax)
32.000000
```

$`1\cdot4+2\cdot5+3\cdot6=32`, and `torch.dot` agrees:

```
dot        : 32.0
```

```lean (name := apiDotSig)
#check @Tensor.dot
```
```leanOutput apiDotSig (whitespace := lax)
@Tensor.dot : {α : Type} →
  [inst : Storage α] →
    [Add α] → [Mul α] → [Zero α] →
      {s : Shape} → Tensor α s → Tensor α s →
        optParam Tensor.ReduceOrder Tensor.ReduceOrder.leftFold → α
```

Both operands have the same arbitrary shape `s`, so vectors of lengths three and four can't be
paired, and same-shaped matrices or higher-rank tensors can. The result is a scalar `α`, not a
rank-zero tensor, so it can be used directly in arithmetic. The last argument is the summation
order, the left fold unless the call names another. `Storage α` supplies the representation and
`Add α`, `Mul α` and `Zero α` the arithmetic. Here Lean infers `α := Float` and `s := [3]` from
the operands.

`Tensor.dot` is the scalar-polymorphic reference definition that proofs reason about, and the
`apiDot` example executes it at `Float`. The same holds for the other plain tensor operations,
`matmul` included: calling one does not dispatch to a native provider or change the trust
boundary. Provider selection belongs to the runtime backend configuration
({ref "backend-selection"}[Backend Selection]).

## Elementwise Arithmetic And Reductions

Entrywise multiplication keeps all three coordinates, and a reduction combines them into a scalar:

```lean (name := apiMul)
#eval (apiV1 * apiV2)
```
```leanOutput apiMul (whitespace := lax)
[4.000000, 10.000000, 18.000000]
```

```lean (name := apiSum)
-- The sum of `apiV1` itself, not of the products above.
#eval Tensor.sum apiV1
```
```leanOutput apiSum (whitespace := lax)
6.000000
```

```lean (name := apiMean)
#eval Tensor.mean apiV1 [⟨0, by decide⟩] false
```
```leanOutput apiMean (whitespace := lax)
2.000000
```

`Tensor.mean` names the axes it averages by `Fin`, here axis zero of the rank-one shape, and
`false` drops that axis from the result (PyTorch's `keepdim`). PyTorch gives the same values:

```
elementwise: [4.0, 10.0, 18.0]
sum, mean  : 6.0 2.0
```

Elementwise operations require identical shapes. Combining a reduced vector with a matrix needs an
explicit expansion along the intended axis. The sum of the products, `4 + 10 + 18`, would instead
be the dot product `32`. Reductions over the wrong tensor or axis are a known class of bugs, and
the {ref "bugzoo-catalog"}[BugZoo catalog] includes examples.

## Matrix Products

`Tensor.matmul` covers matrix-matrix, matrix-vector and vector-matrix products:

```lean (name := apiMatmul)
#eval Tensor.matmul apiM1 apiM2
```
```leanOutput apiMatmul (whitespace := lax)
[[22.000000, 28.000000], [49.000000, 64.000000]]
```

```lean (name := apiMatvec)
-- A vector of ones on the right sums each row.
#eval Tensor.matmul apiM1
  ([1.0, 1.0, 1.0] : Tensor Float [3])
```
```leanOutput apiMatvec (whitespace := lax)
[6.000000, 15.000000]
```

```lean (name := apiVecmat)
-- A vector of ones on the left sums the rows.
#eval Tensor.matmul ([1.0, 1.0] : Tensor Float [2]) apiM1
```
```leanOutput apiVecmat (whitespace := lax)
[5.000000, 7.000000, 9.000000]
```

The PyTorch results:

```
m1 @ m2         : [[22.0, 28.0], [49.0, 64.0]]
m1 @ ones(3)    : [6.0, 15.0]
ones(2) @ m1    : [5.0, 7.0, 9.0]
```

The type of `matmul` relates the operand shapes `s` and `t` to the result shape `u` through a
layout instance `Shape.MatmulLayout s t u`, which Lean finds from `s` and `t`:

```lean (name := apiMatmulSig)
#check @Tensor.matmul
```
```leanOutput apiMatmulSig (whitespace := lax)
@Tensor.matmul : {α : Type} →
  [inst : Storage α] →
    [Add α] →
      [Mul α] →
        [Zero α] →
          {s t u : Shape} →
            [layout : s.MatmulLayout t u] →
              Tensor α s →
                Tensor α t → optParam Tensor.ReduceOrder Tensor.ReduceOrder.leftFold → Tensor α u
```

For matrices the layout is `Shape.MatmulLayout [m, n] [n, p] [m, p]`, and the shared `n` is the
contracted axis. A vector acts as a one-row matrix on the left and a one-column matrix on the
right, and the result drops its axis. A dimension error is reported where the product is written,
as a pair of shapes with no layout. The instance arguments list everything the element type must
provide, namely addition, multiplication and a zero, with no order, division or transcendental
functions, which is why the same operation runs over the rationals in the certificate examples.
The argument before the result is the summation order of each entry.

The top-left entry of `apiM1.matmul apiM2`, `22`, is `1 * 1 + 2 * 3 + 3 * 5`, the first row of
the left matrix paired with the first column of the right one. A vector of ones of length three on
the right sums each row, giving `[6, 15]`, and a vector of ones of length two on the left sums the
two rows, giving `[5, 7, 9]`.

A transpose is written with the rearrangement notation:

```lean (name := apiTranspose)
open scoped TorchLean.Einops in
#eval rearrange apiM1 "row column -> column row"
```
```leanOutput apiTranspose (whitespace := lax)
[[1.000000, 4.000000], [2.000000, 5.000000],
 [3.000000, 6.000000]]
```

Inside differentiable programs, the corresponding `nn.functional` operations record the
rearrangement and its derivative in the graph.

## Reshape, Activations, Concatenation

Reshape changes the indexing structure and keeps the values. An activation changes the values and
keeps the shape. Concatenation changes the length:

```lean (name := apiReshape)
#eval apiV1.reshape [3, 1]
```
```leanOutput apiReshape (whitespace := lax)
[[1.000000], [2.000000], [3.000000]]
```

```lean (name := apiRelu)
-- `apiV1 - 2` is `[-1, 0, 1]`, and ReLU clamps the negative
-- entry.
#eval Tensor.relu
  (apiV1 - Tensor.full [3] 2.0)
```
```leanOutput apiRelu (whitespace := lax)
[0.000000, 0.000000, 1.000000]
```

```lean (name := apiConcat)
#eval Tensor.concat apiV1 apiV1
```
```leanOutput apiConcat (whitespace := lax)
[1.000000, 2.000000, 3.000000, 1.000000, 2.000000, 3.000000]
```

PyTorch:

```
reshape    : [[1.0], [2.0], [3.0]]
relu(v1-2) : [0.0, 0.0, 1.0]
cat        : [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
```

`reshape` takes the target shape and checks during elaboration that the element count is the same,
so it can't drop or invent entries. The result shape of `concat`, here `[6]`, is computed from the
input shapes rather than supplied by the caller.

## Linear Layer Operations

`Tensor.linear` computes $`xW^{\top}+b` for every row of its input:

```lean (name := apiLinear)
/-- Four three-dimensional rows. -/
def apiRows : Tensor Float [4, 3] :=
  [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
   [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]

/-- A projection onto the first two coordinates. -/
def apiWeight : Tensor Float [2, 3] :=
  [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

def apiBias : Tensor Float [2] := [0.5, -0.5]

#eval Tensor.linear apiRows apiWeight (some apiBias)
```
```leanOutput apiLinear (whitespace := lax)
[[1.500000, -0.500000], [0.500000, 0.500000],
 [0.500000, -0.500000], [1.500000, 0.500000]]
```

`torch.nn.functional.linear` returns the same tensor:

```
linear: [[1.5, -0.5], [0.5, 0.5], [0.5, -0.5], [1.5, 0.5]]
```

The weight selects the first two coordinates of each row and the bias adds `[0.5, -0.5]`. The
third row has both selected coordinates zero and maps to the bias itself, and the last row maps to
`[1.5, 0.5]`. All four rows share one weight matrix and one bias.

The signature extends the operation from a batch of rows to any leading dimensions:

```lean (name := apiLinearSig)
#check @Tensor.linear
```
```leanOutput apiLinearSig (whitespace := lax)
@Tensor.linear : {α : Type} →
  [inst : Storage α] →
    [Add α] →
      [Mul α] →
        [Zero α] →
          {shape : Shape} →
            {inputWidth outputWidth : ℕ} →
              [endsWith : Shape.EndsWith inputWidth shape] →
                Tensor α shape →
                  Tensor α [outputWidth, inputWidth] →
                    optParam (Option (Tensor α [outputWidth])) none →
                      Tensor α (shape.replaceLast outputWidth)
```

Any input shape whose last dimension is `inputWidth` is accepted, and the result replaces that
dimension by `outputWidth`. The `EndsWith` instance checks the trailing width and carries the
leading dimensions along, so one declaration covers an unbatched vector, a batch of rows and a
batch of sequences without a reshape. Runtime implementations may still specialize how they
execute the batched case.

# A Complete Training Program

The following program trains a two-layer network on the four XOR rows with mean squared error and
Adam, then evaluates it at a point outside the training data. The declarations, the opening import
block and `main` go in `Scratch.lean` at the repository root. The model, data and trainer are
ordinary declarations, so their types can be inspected before anything runs:

```lean (name := apiModel)
def apiModel :
    nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    nn.linear 2 8,
    nn.op .relu,
    nn.linear 8 1
  ]

def apiXs : Tensor Float [4, 2] :=
  [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]

def apiYs : Tensor Float [4, 1] :=
  [[0.0], [1.0], [1.0], [0.0]]

def apiData := Data.fromTensors apiXs apiYs

def apiTrainer :=
  Trainer.create apiModel
    { objective := .mse
      optimizer := optim.adam { lr := 0.03 }
      arithmetic := native
      seed := 2026 }

#check apiData
```
```leanOutput apiModel (whitespace := lax)
apiData : Data.Dataset [2] [1]
```

As with PyTorch's `TensorDataset`, the dataset constructor removes the leading batch dimension:
`apiXs` has shape `[4, 2]` and `apiYs` has shape `[4, 1]`, so `Data.Dataset [2] [1]` holds four
items, each a `[2]` input with a `[1]` target. The model still maps `[2]` to `[1]`. In `main`,
`samplesPerStep := 4` accumulates the gradients of the four items at one parameter point before
each Adam update. That grouping belongs to the training loop and does not change the model's
shape. The constructor's signature shows where the row count has to agree:

```lean (name := apiFromTensors)
#check @Data.fromTensors
```
```leanOutput apiFromTensors (whitespace := lax)
@Data.fromTensors : {n : ℕ} →
  {σ τ : Shape} →
    Tensor Float (Shape.dim n σ) →
      Tensor Float (Shape.dim n τ) → Data.Dataset σ τ
```

Because both arguments share `n`, a dataset with four inputs and three targets doesn't typecheck.
The `main` function trains and predicts:

```
-- Average the four sample gradients before each Adam
-- update.
def main : IO Unit := do
  let trained ← apiTrainer.train apiData
    { steps := 20
      samplesPerStep := 4
      logEvery := 5 }
  trained.printSummary

  let heldout : Tensor Float [2] :=
    [0.25, -0.75]
  let yhat ← trained.predict heldout
  IO.println s!"prediction={reprStr yhat}"
```

Lean's structure-instance notation is whitespace sensitive. In the `Trainer.create`
configuration the first field has to be aligned with the others as shown, since a misaligned
`objective :=` can produce `unexpected identifier; expected '}'` several lines later.

To elaborate the file without running `main`:

```terminal
scripts/lake.sh env lean Scratch.lean
```

Lean prints nothing apart from diagnostics. To run `main`:

```terminal
scripts/lake.sh env lean --run Scratch.lean
```

With `seed := 2026`, the recorded CPU run ended with:

```terminal +output
dataset size = 4
mean_loss(before training) = 0.865279
step 5: loss=0.359841
step 10: loss=0.279992
step 15: loss=0.200866
step 20: loss=0.172833
mean_loss(after training) = 0.173368
steps=20 arithmetic=native scalar=Float32 loss=0.865279 -> 0.173368
prediction=[0.277499]
```

After twenty steps the loss has dropped from `0.865279` to `0.173368`, but the network does not
fit the four XOR targets. The loss is not monotone either: the last update raises it from
`0.172833`, logged at step 20, to the final mean `0.173368`. Each update here averages over all
four rows, so every logged loss is the full-dataset mean at the current parameters, and even that
need not decrease at every Adam step, whose direction depends on the stored moments and the
learning rate. The summary line also records the arithmetic: `arithmetic=native scalar=Float32`
means the run used Lean's native binary32, while the dataset literals were written in binary64
`Float`. XOR has no target at $`(0.25, -0.75)`, so the prediction `0.277499` there is not
checked against anything.

With `steps := 400` and `logEvery := 100`, the same program settles at a mean loss of `0.166667`,
still without fitting the four rows:

```terminal +output
dataset size = 4
mean_loss(before training) = 0.865279
step 100: loss=0.166668
step 200: loss=0.166667
step 300: loss=0.166667
step 400: loss=0.166667
mean_loss(after training) = 0.166667
steps=400 arithmetic=native scalar=Float32 loss=0.865279 -> 0.166667
prediction=[0.285693]
```

In PyTorch, the same architecture and optimizer,
`Sequential(Linear(2,8), ReLU(), Linear(8,1))` with `MSELoss` and `Adam(lr=0.03)` for 400
full-batch steps, gives:

```terminal +output
step 0: loss=0.402008
step 100: loss=0.000006
step 200: loss=0.000000
step 300: loss=0.000000
final loss=0.000000
prediction at [0.25,-0.75]: [0.9572102427482605]
```

PyTorch drives the training loss below the six-decimal display on the four rows, so this
architecture can fit them. The two runs start from different parameters, as the initial losses
`0.865279` and `0.402008` show, and from its initial parameters the TorchLean run reaches a plateau
at `0.166667` instead of a fit. At the unseen point the predictions differ as well, `0.285693`
against `0.957210`. Two runs that both fit the four rows could also disagree there, because four
training points do not determine a function elsewhere, so a small training loss alone does not
establish agreement on unseen inputs. The {ref "certificates"}[verification chapters] develop a
different kind of evidence: statements that hold over whole input regions under explicit
hypotheses.

The `--run` path suits a one-file experiment. A maintained command should get a Lake executable
target, so that it can be built and invoked by name.

# Type Inspection In VS Code

With the cursor on `apiModel`, Lean's infoview shows the builder type, the same type that `#check`
prints:

```lean (name := apiModelType)
#check apiModel
```
```leanOutput apiModelType (whitespace := lax)
apiModel : nn.Builder (nn.Sequential [2] [1])
```

`[2]` and `[1]` are the shapes of one input and one output sample, and the layer list is checked
against this annotation. Changing the final layer from `nn.linear 8 1` to `nn.linear 7 1` breaks
the composition:

```lean +error -keep (name := apiTypo)
-- The hidden layer produces eight entries, so a final layer
-- expecting seven cannot follow it.
def apiTypo :
    nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    nn.linear 2 8,
    nn.op .relu,
    nn.linear 7 1
  ]
```
```leanOutput apiTypo (whitespace := lax)
nn.Sequential!: layer 2 expects input shape [7], but layer 1 outputs [8].
Change layer 2's input shape or insert a layer that converts [8] to [7].
```

The final layer fixes the shape of the ReLU at `[7]`, which can't follow the `[8]` output of the
first layer, so the error points at layer 2, the ReLU. The mismatch is found from the model
definition alone, before a forward pass, data loading or parameter initialization.

The shapes in the message come from the layer constructor's signature:

```lean (name := apiLinearBuilder)
#check @nn.linear
```
```leanOutput apiLinearBuilder (whitespace := lax)
@nn.linear : (inFeatures outFeatures : ℕ) →
  (batchShape : optParam Shape []) →
    optParam nn.Linear.Config { } →
      nn.Builder
        (nn.Sequential (batchShape ++ [inFeatures])
          (batchShape ++ [outFeatures]))
```

The batch shape and the layer configuration are optional parameters, which is why `nn.linear 2 8`
suffices in the common case and why an unbatched layer has boundary shapes `[inFeatures]` and
`[outFeatures]`.

On `trained.predict`, the infoview shows host-`Float` tensors with the model's checked shapes.
Conversion to the arithmetic selected by the training configuration happens inside the retained
runner.

# Builder, Trainer, And Training Result

A builder, a trainer and a training result have different lifetimes:

```lean (name := apiTrainerNew)
#check @Trainer.create
```
```leanOutput apiTrainerNew (whitespace := lax)
@Trainer.create : {Model : Type u_1} →
  {σ τ : Shape} →
    {indices : Option ℕ} →
      [Trainer.ToModel Model σ τ indices] →
        Model →
          (config :
              optParam (Trainer.Config σ τ)
                { objective := autograd.Model.Loss.mse }) →
            [Trainer.Accepts config.target indices] → Trainer σ τ config.target indices
```

An `nn.Builder (nn.Sequential input output)` describes the architecture and its seeded
initialization. `Trainer.create model config` materializes the builder at the selected seed and
attaches the objective, the optimizer and the runtime choices, without consuming any data. The
trainer's type records `config.target`, the target the objective compares the output with: a
tensor of the output's shape unless the configuration names class indices. It also records
`indices`, what the model reads: a tensor in the scalar for a sequential model (`none`), or an index
tensor in `Fin n` for a model of token ids (`nn.IndexedModel`, `some n`), whose embedding reads its
input as indices on every device and whose samples and datasets carry `Fin n` entries; the target
of such a trainer is a tensor or labels in the same `Fin n` (`Trainer.Accepts`, found by instance
search). `trainer.train data options` runs the updates and returns a `Trainer.TrainedModel` with
the final parameters and the prediction operations.

Through the `Trainer.ToModel` instance, `Trainer.create` accepts a builder, a built model of either
input, or any other value that presents itself as a model with those shapes, without a conversion at
the call site. Keeping the three stages apart means the same architecture can be initialized with
several seeds, trained on several datasets, or run by another runtime without redefining its layers,
and a builder typechecks or fails independently of any data.

# Persistent And Per-Call Configuration

Persistent choices are a `Trainer.RunConfig`:

```
-- The same optimizer with two arithmetic and device
-- settings.
def nativeCpu : Trainer.RunConfig :=
  { optimizer := optim.adam { lr := 0.03 }
    arithmetic := native }

def ieeeCpu : Trainer.RunConfig :=
  { nativeCpu with
    arithmetic := ieee
    backend := .maintained .cpu }

def configuredTrainer :=
  Trainer.create model { ieeeCpu with objective := .mse, seed := 2026 }
```

`RunConfig` extends `Session.Config`, whose fields include the backend (which determines the
device), the seed and the deterministic-kernel switches, with the optimizer, the arithmetic mode
and the floating-point `precision`
({src "TorchLean/NN/Trainer.lean"}[`NN/Trainer.lean`]). {ref "backend-selection"}[Backend
Selection] describes the backend profile and its provider, VJP and evidence rules.

Optimizers are opaque values built from a record of hyperparameters, and their descriptions show
the constructor and the full configuration:

```lean (name := apiDescribe)
-- The description includes the Adam defaults that the
-- call did not state.
#eval (optim.adam { lr := 0.03 }).describe
```
```leanOutput apiDescribe (whitespace := lax)
"optim.adam { lr := 2.9999999999999999e-2,
  betas := (9.0000000000000002e-1, 9.9900000000000000e-1),
  eps := 1.0000000000000000e-8 }"
```

The moment coefficients and `eps` are PyTorch's Adam defaults, so a script ported from
`torch.optim.Adam(params, lr=0.03)` need not restate them. FloatLib prints the stored binary64
values in scientific notation, and before returning the text the formatter checks that Lean's
literal decoder reconstructs the same bits, emitting a `Float.ofBits` expression if it does not.
A copied description therefore reproduces small stabilizers and coefficients near one exactly.

The optimizers are `optim.sgd` (with optional heavy-ball momentum {Informal.citep polyak1964}[]),
`optim.adagrad`, `optim.rmsprop`, `optim.adam`, `optim.adamW` (decoupled weight decay
{Informal.citep adamw2019}[]), `optim.adadelta`, `optim.muon` and `optim.soap`
({src "TorchLean/NN/Optimizer/Config.lean"}[`NN/Optimizer/Config.lean`]). At this level they are
configuration records. The update rules live in the runtime and are stated as specifications in the
training chapter. L-BFGS, `torch.optim.LBFGS` with the same defaults and line search
({src "TorchLean/NN/Optimizer/LBFGS.lean"}[`NN/Optimizer/LBFGS.lean`]), evaluates the objective
several times per step, so it takes the objective as a closure rather than one gradient:
`module.lbfgs config` binds it to an objective module's trainable parameters
({src "TorchLean/NN/Module/LBFGS.lean"}[`NN/Module/LBFGS.lean`]), on the CPU and on CUDA.

Executable frontends start from parsed common runtime flags with
`{ runtime with optimizer := ... }`, and command-line applications parse the flags into a training
configuration with `Trainer.RunConfig.parseCommandLine`.

Per-call `TrainOptions` set the step count, sample grouping, logging cadence and artifact fields.
`loadCheckpoint?` and `saveCheckpoint?` load or save the model state around ordinary training for
mean squared error, cross entropy and custom losses. They do not save optimizer moments or loader
state. Alternating two-model training rejects these options, because one path can't hold both
model states. `{ run with toConfig := runtime }` replaces the runtime fields of a configuration
from a `Session.Config`, which lets a study vary the device without touching the optimizer or the
objective.

# Runtime Arithmetic

`Arithmetic` is not a storage dtype. It selects the arithmetic of an executable run, and every
tensor in the run uses it. At the default `precision := .binary32`, `native` uses Lean's native
`Float32`, `ieee` uses FloatLib's software binary32 `ExecFloat.Binary 8 23`, and `complex` uses
complex numbers over FloatLib binary32. The `precision` field also offers `binary64`, `binary16`
and `bfloat16`: with `binary64`, `native` uses Lean's `Float` on the CPU and `ieee` uses
`ExecFloat.Binary 11 52`, and with the two 16-bit formats `native` uses `Half` or `BFloat16` and
`ieee` uses `ExecFloat.Binary 5 10` or `ExecFloat.Binary 8 7`
({src "TorchLean/NN/Trainer.lean"}[`NN/Trainer.lean`],
{src "TorchLean/NN/Arithmetic.lean"}[`NN/Arithmetic.lean`]). The choice changes the meaning of
the arithmetic operations rather than labeling an untyped buffer, and the `Scratch.lean` run
reports `arithmetic=native scalar=Float32` because a run states its own semantics.

Mixed precision is the separate `Session.Config` field `mixed`. With `mixed := some .bfloat16`
over a binary32 run, every operation of the forward and backward passes computes in bfloat16,
while the parameters, the optimizer state, the sum of the sample gradients and the update stay in
the run's own format. The compute format must be narrower than the run's format, and mixed
precision requires CUDA, `native` arithmetic and eager execution
({src "TorchLean/NN/Session/Config.lean"}[`NN/Session/Config.lean`]).

Trainer-facing datasets are usually written as `Tensor Float ...`, in Lean's host binary64. Each
dataset materializes its samples in the scalar the trainer selects. This is an input boundary and
does not mean that training uses binary64.

Other formats, such as binary128 or a custom valid binary width, are chosen directly as the scalar
type of typed tensors, states and graphs. On the CPU, `nn.sgdStep` and a supervised
`trainer.open (.cpu α)` session support them, and typed sessions keep samples, state, losses,
predictions and checkpoint encodings in `α`. A typed `initialState?` is needed when the parameters
must carry digits beyond the model's seeded `Float` values.

Proofs use `ℝ` or `TorchLean.Rounded format` directly. Both are noncomputable, so neither is a
runtime mode, and the managed trainer accepts only the two real modes. For a real loss on complex
parameters, `autograd.Complex.grad` and `nn.sgdStep` work on explicit complex state. The gradient
contains the derivatives with respect to both real coordinates, and predictions and
`Checkpoint.State` keep both components. The reference gradient algorithm uses two forward passes
per complex parameter entry, plus one ordinary evaluation when the objective value is requested.
This does not turn the trainer's real-data interface into a complex-data interface.

`scripts/lake.sh exe torchlean complex_regression` runs a complete complex binary32 example: it
fits a weight and a bias against a real squared-residual loss and prints a held-out prediction.

The direct calculations under Tensor Operations use the `Float` of their annotations, and none
of them passes through a trainer's `native` setting. The same holds for `apiEnergy` under Explicit
Differentiation, whose input is a `Tensor Float [3]`. Conversion to native `Float32` happens only
at the high-level training boundary, so a binary64 result is never attributed to binary32 just
because both print six decimal places.

# Runtime-Polymorphic Data

A `Data.Dataset input target` materializes its samples after the trainer selects a scalar. The
constructors differ in data source and grouping and return the same interface:

```
Data.fromTensors
Data.fromSamples
Data.fromSupervisedSource
Data.fromCSV
Data.batch
```

A model and its dataset must agree on the input and target shapes. A file loader checks the
runtime dimensions while it materializes the typed samples.

A true tensor minibatch has shapes `[batch, ...]`. `Data.batch` stores each fixed-size minibatch
as one dataset item, so `TrainOptions.samplesPerStep := 1` runs one vectorized forward and backward
pass per update. On an unbatched dataset the same option counts individual samples. Values above
one always mean gradient accumulation over several dataset items. The
{ref "datasets-loaders"}[data chapter] develops both forms.

# Explicit Differentiation

Derivatives are taken of differentiable tensor programs, values of type
`autograd.TensorFunction`, not of arbitrary Lean functions:

```lean (name := apiEnergy)
/-- Mean of squares, as a differentiable tensor program. -/
def apiEnergy :
    autograd.TensorFunction [3] [] := fun x => do
  let squares ← nn.functional.square x
  nn.functional.mean squares

def apiVec : Tensor Float [3] := [1.0, 2.0, 3.0]

#eval autograd.grad apiEnergy apiVec (value := true)
```
```leanOutput apiEnergy (whitespace := lax)
([0.666667, 1.333333, 2.000000], 4.666667)
```

The function is $`\tfrac{1}{3}\sum_i x_i^2`. At $`(1,2,3)` its value is $`14/3 = 4.6\overline{6}`
and its gradient is $`\tfrac{2}{3}x = (0.6\overline{6}, 1.3\overline{3}, 2)`.
With `value := true` the result is the pair (gradient, value), computed without a second forward
pass. The gradient has the input shape `[3]` and the value has shape `[]`. The last gradient
coordinate, `2`, is exact, while the other two and the value are rounded in `Float`. PyTorch's
`backward` on the same expression gives:

```
value: 4.666666507720947 grad: [0.6666666865348816, 1.3333333730697632, 2.0]
```

The two agree to the six decimals that TorchLean prints. The shipped quickstart prints the same
result from a compiled binary:

```terminal +output
== Differentiate a tensor function ==
mean(x^2) = 4.666667
d/dx       = [0.666667, 1.333333, 2.000000]
```

The other transforms share this functional interface, as in JAX {Informal.citep jax2018}[]: a
transform takes a function and returns the results of a function, without mutating tensors.
`jacrev` builds the Jacobian in reverse mode, one row per output coordinate:

```lean (name := apiJacrev)
-- A scalar output adds no axes, so this Jacobian is the
-- gradient.
#eval autograd.jacrev apiEnergy apiVec
```
```leanOutput apiJacrev (whitespace := lax)
[0.666667, 1.333333, 2.000000]
```

The shape of a Jacobian is the output shape followed by the input shape. Here the output shape is
`[]`, so the Jacobian has shape `[3]` and equals the gradient. The Hessian differentiates the
gradient again and has shape `[3, 3]`. `hessian` composes forward mode over reverse mode:

```lean (name := apiHessian)
#eval autograd.hessian apiEnergy apiVec
```
```leanOutput apiHessian (whitespace := lax)
[[0.666667, 0.000000, 0.000000],
  [0.000000, 0.666667, 0.000000],
  [0.000000, 0.000000, 0.666667]]
```

The second derivative of a mean of squares is $`\tfrac{2}{3}I`, and the off-diagonal entries are
exact zeros, since the function is separable. `torch.func.hessian` on the same function returns
`[[0.6666666865348816, 0.0, 0.0], [0.0, 0.6666666865348816, 0.0], [0.0, 0.0, 0.6666666865348816]]`,
the same matrix at the displayed precision. Forward over reverse, rather than reverse twice, is
the standard choice for a small input dimension {Informal.citep baydin2018}[].

For tensor functions the transforms are `autograd.grad`, `autograd.vjp`, `autograd.jacfwd`,
`autograd.jacrev` and `autograd.hessian`. For a checked model they are `autograd.Model.grad`,
`autograd.Model.vjp`, `autograd.Model.jacrev`, `autograd.Model.jvp` and `autograd.Model.hvp`
({src "TorchLean/NN/Autograd/Model.lean"}[`NN/Autograd/Model.lean`]).

Derivatives are returned as values. A parameter gradient has the same dependent tensor-pack
structure as the parameters, and there is no mutable `.grad` field on `Tensor`. This follows from
the host language: Lean values are immutable, and the compiler recovers in-place updates through
reference counting {Informal.citep immutablebeans2019}[]. Each query returns a fresh gradient, so
there is no `zero_grad` and nothing accumulates into a persistent field, although a caller can
still reuse an old result or combine the wrong packs. A model `vjp` returns the state gradient and
the input gradient from one reverse pass, as a pair to destructure.

The model quickstart prints a parameter gradient of this kind:

```terminal +output
== Differentiate a model loss ==
loss     = 0.769887
gradient = [[1, 2]: [[-0.877432, 1.754865]], [1]: [-1.754865]]
```

Each entry is labeled by its shape, `[1, 2]` for the weight and `[1]` for the bias, so the printed
gradient has the structure of the parameters. The loss printed before it is the objective at the
same model state. A gradient is not an update: the learning rate, the optimizer state and the
parameter replacement are left to the caller.

# Functional Tensor Operations

Differentiable tensor programs such as `apiEnergy` are built from `nn.functional` operations. A
plain Lean function on `TorchLean.Tensor`, such as the operations under Tensor Operations, is a
good specification but carries no runtime graph or derivative. `nn.functional.square` and
`Tensor.square` compute the same function, and only the first can be differentiated by
`autograd.grad`, `jacrev` and `hessian`.

This is the usual design of an embedded differentiable language: operations register the semantics
that execution and differentiation need. Tracing frameworks reach the same point from the other
side, by recording a graph while ordinary code runs {Informal.citep fx2022}[]. In TorchLean the
graph is what the `autograd.TensorFunction` monad builds, so typechecking establishes the
operation interface and the shapes, although a selected transform can still reject an operation
whose derivative lowering it doesn't support.

# Classical Models

TorchLean's k-nearest-neighbor classifier stores labeled points and lets nearby ones vote, with no
layers to initialize. Its definition is in `TorchLean/NN/Models`, together with other classical
models over the same shape-indexed tensors. The opening imports don't include these models, so a
file that uses one adds a focused import.

The example module
{src "TorchLeanExamples/Models/Classical/KNN.lean"}[`TorchLeanExamples.Models.Classical.KNN`],
which the tests also import, holds a complete k-nearest-neighbor classifier. The model stores its
labeled samples, and evaluation computes distances and takes a majority vote, breaking ties
deterministically by neighbor order. `apiPoint x y` is the tensor `[x, y]`, and the vote reports
the winning label, its number of votes and the number of neighbors that voted.

```lean (name := apiKnn)
open TorchLeanExamples.Models.Classical.KNN in
#print apiKnn

open TorchLeanExamples.Models.Classical.KNN KNN in
#eval classify Float String 2 apiKnn (apiPoint 0.2 0.1)
```
```leanOutput apiKnn (whitespace := lax)
def TorchLeanExamples.Models.Classical.KNN.apiKnn : KNN Float String 2 :=
{ k := 3,
  dataset :=
    #[(apiPoint 0.0 0.0, "blue"), (apiPoint 0.0 1.0, "blue"), (apiPoint 3.0 3.0, "orange"),
      (apiPoint 3.0 4.0, "orange")] }
```
```leanOutput apiKnn (whitespace := lax)
some { label := "blue", votes := 2, neighbors := 3 }
```

The dataset is an `Array` of labeled tensors, and `k := 3` selects three neighbors. A point near
the other cluster is classified the other way, and `label` projects the winner:

```lean (name := apiKnnOrange)
open TorchLeanExamples.Models.Classical.KNN KNN in
#eval (classify Float String 2 apiKnn
    (apiPoint 2.9 3.5)).map (·.label)
```
```leanOutput apiKnnOrange (whitespace := lax)
some "orange"
```

With $`k = 3` and four stored points, every query mixes the two clusters. The confidence is the
vote share:

```lean (name := apiKnnConf)
open TorchLeanExamples.Models.Classical.KNN KNN in
#eval (classify Float String 2 apiKnn
    (apiPoint 0.2 0.1)).map (·.share Float)
```
```leanOutput apiKnnConf (whitespace := lax)
some 0.666667
```

Two of the three nearest neighbors of $`(0.2, 0.1)` are blue, so the vote share is $`2/3`, rounded
in `Float`. A vote share is not a calibrated probability.

The type of `classify` states what the classifier needs from its scalars and labels:

```lean (name := apiClassifySig)
open KNN in
#check @classify
```
```leanOutput apiClassifySig (whitespace := lax)
@classify : (α β : Type) →
  (n : ℕ) →
    [inst : Storage α] →
      [inst_1 : Context α] →
        [DecidableRel fun x1 x2 => x1 > x2] →
          KNN α β n →
            Tensor α [n] →
              optParam (Tensor α [n] → Tensor α [n] → α) Tensor.dist →
                autoParam (Counter β) classify._auto_1 → Option (Vote β)
```

The decidable order ranks distances. The argument `metric` is the distance, by default the
Euclidean `Tensor.dist`. The last argument, `counter`, tallies labels: by default
`KNN.Counter.hash`, which needs `BEq` and `Hashable` labels, while `(counter := .ordered)` counts
labels that have only `Ord`. With no neighbors to vote, from `k = 0` or an empty dataset, the
result is `none`, and a caller that wants a default label uses `getD`. Other families, including
the GMM and HMM likelihood operations in the table below, also report invalid inputs through
optional results.

The families expose different amounts of fitting and inference machinery:

:::table +header
*
  * Family
  * Available operations
  * Current boundary
*
  * kNN
  * nearest neighbors, classification, regression, and confidence
  * lazy stored-data model, with no learned index or metric
*
  * random forest
  * symbolic-tree aggregation plus numeric regression fitting and Gini classification-tree fitting
  * seeded sampling with replacement for rows and optional feature subsampling per split
*
  * naive Bayes
  * multinomial string-feature counting, log scores, prediction, and negative log likelihood
  * specialized to bags of `String` features and labels, and fitting is counting, not gradient
    training
*
  * SVM
  * linear and kernel SVMs: hinge objectives on the tape, subgradient-descent fits in the primal,
    prediction, polynomial and RBF kernels, and Gram matrices
  * plain subgradient descent, which approaches the optimum but is not a QP or SMO solver
*
  * GMM
  * component log densities on the tape, responsibilities, log likelihood, initialization, and EM
  * optional evaluation checks weights and a scalar-arithmetic covariance criterion, but a rounded
    check is not a proof of real positive definiteness
*
  * PCA
  * projection, inverse and reconstruction error on the tape, explained variance, and a
    leading-component fit
  * fitting approximates one component with deterministic multistart power iteration and is not a
    full SVD-based PCA fit
*
  * linear regression
  * forward and VJP, the mean squared error with L1 and L2 penalties on the tape, gradient and
    proximal steps, R², and polynomial features
  * exposes update steps rather than a separate multi-step estimator
*
  * logistic regression
  * the summed binary cross-entropy on the tape, a gradient-descent fit, probabilities, and
    thresholded predictions
  * unregularized binary baseline, not an optimized solver
*
  * gradient-boosted trees
  * regression ensemble evaluation and boosting steps plus standalone Gini classification-tree
    fitting
  * bounded, deterministic tree routines, with no exported boosted classification ensemble
*
  * HMM
  * the scaled forward pass, likelihood and log-likelihood, initialization, and Baum-Welch steps
    and epochs over a batch of sequences
  * finite discrete observations (probability normalization is an input invariant, not a type
    invariant)
:::

These definitions execute directly when their scalar `Context` is executable, as it is for `Float`.
None of them goes through `Trainer.create`. The linear and logistic regressions and the SVMs write
their training objectives with registered operators, as PCA does for its projection and
reconstruction error and the GMM for its component log densities, so their gradients come from the
typed graph or from an eager session on LibTorch or CUDA. The other families are plain tensor
reference algorithms. Shape indices rule out dimension mismatches, but they don't establish
statistical assumptions, optimizer convergence or a family-wide correctness property. The
hypotheses and result type of each declaration say what it guarantees, which matters most for the
`Option`-valued GMM and HMM likelihood operations.

# Additional Imports

No single import covers every library. A file that combines model code, tensor proofs and
verification imports a module from each:

```
import TorchLean.NN.Trainer.Constructor
import TorchLean.Tensor.Algebra
import TorchLean.Verify.CROWN.Arithmetic
```

The narrowest stable import that matches the file's purpose is the right one. The KNN example
module, for instance, imports `TorchLean.NN.Models.KNN` and the tensor literals and nothing else. A
numerical theorem should not import the executable example catalog for convenience, and a
training script should not depend on the internal tape API.

# API Objects And Their Semantics

The following objects can all describe the same architecture, and each makes a different kind of
statement:

:::table +header
*
  * Object
  * What it says
*
  * model declaration
  * layer structure and shapes
*
  * trainer run
  * one runtime configuration executed
*
  * `IR.Graph`
  * explicit operation data
*
  * backend audit
  * provider and evidence choices
*
  * theorem
  * exactly one Lean proposition under hypotheses
*
  * certificate
  * artifact accepted under a checker's conditions (any soundness theorem has its own hypotheses)
:::

The XOR transcripts above record two particular training runs. A theorem about either trained
model would have to state a property of its predictions and the inputs on which it holds, and a
small training loss does not supply such a statement.

# Declaration Search

The generated API reference has a search page:

```
/docs/search.html
```

On the published site the path is `/TorchLean/docs/search.html`, while a local preview mounted at
the root uses `/docs/search.html`, and the site navigation adds the configured prefix. To search
the source:

```terminal
rg -n "def diff|theorem .*sound" TorchLean
```

The API reference gives the exact declaration, and the guide explains when and why to use it.
When a lower-level contract matters, the source is authoritative, and if a name in this guide
disagrees with the source, the guide is wrong. Named Lean blocks are elaborated against the
library on every build, but prose and unelaborated snippets need review when APIs change.

# CLI Examples And Related Chapters

The quickstart executables exercise the public tensor, differentiation and training interfaces:

```terminal
scripts/lake.sh exe torchlean --help
scripts/lake.sh exe torchlean quickstart_tensors
scripts/lake.sh exe torchlean quickstart_autograd
scripts/lake.sh exe torchlean quickstart_mlp --steps 20
```

The tensor quickstart builds the same values with four scalar types through one interface:

```terminal +output
== Quickstart: tensor basics ==
Rank-zero tensor: 0.500000
Float tensor:    [0.100000, 0.200000, 0.300000, 0.400000]
Rational tensor: [(1 : Rat)/10, (1 : Rat)/5, (3 : Rat)/10, (2 : Rat)/5]
Integer tensor:  [1, 2, 3, 4]
Float32 cast:    [0.100000, 0.200000, 0.300000, 0.400000]
```

The rational and floating-point rows separate stored values from their decimal display. `0.1` is
not representable in binary floating point, so the `Float` row prints a rounded value, while the
`Rat` row holds exactly $`1/10`. This is why the certificate chapters do their geometry over
`Rat`, with the same `Tensor` type.

Lean's
[source-file and module
reference](https://lean-lang.org/doc/reference/latest/Source-Files-and-Modules/) explains how
imports determine the environment in which a file elaborates. The runtime chapters follow a model
from its trainer configuration to the operations that execute it.
