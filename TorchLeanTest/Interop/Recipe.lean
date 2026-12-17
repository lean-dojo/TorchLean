/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Lean.Data.Json.FromToJson.Basic
public import TorchLean.NN.Loss
public import TorchLean.NN.Optimizer
public import TorchLean.NN.Subprocess
public import TorchLean.NN.Trainer.Scheduler
public import TorchLeanTest.Harness

/-!
# Training-recipe pieces against PyTorch

* Coupled weight decay: twenty binary64 steps of `optim.Optimizer.sgd` (plain and with momentum
  `0.9`) and `optim.Optimizer.adam` at `weightDecay := some 0.1` and `coupledWeightDecay := some
  0.1` on eight parameters with the gradient `a * p - b` of a fixed quadratic (start, `a`, `b`
  and the parameters after every step exchanged as binary64 words), against
  `torch.optim.SGD(..., weight_decay=0.1, foreach=False)` and `torch.optim.Adam(...,
  weight_decay=0.1, foreach=False)` given the same gradients. ATen forms `g + p * λ` and the
  parameter update `p - lr * d` as fused multiply-adds (`add_` with `alpha`), TorchLean rounds the
  product and the sum apart, so the words may differ in the last places; the check allows a
  relative `32 · 2⁻⁵²` (measured on PyTorch 2.13: `4.1`, `8.5` and `7.5 · 2⁻⁵²` for SGD, momentum
  SGD and Adam). Without weight decay the
  updates must be the words of the tensor optimizer itself (`optim.Optimizer.ofTensorOptimizer`
  of `optim.TensorOptimizer.sgd` or `adam`), and with it they must differ from them.
* `Trainer.Schedule.multiStep`: the rates of 40 updates at the milestones `[5, 12, 30]` and decay
  `0.1` from `0.1`, against `torch.optim.lr_scheduler.MultiStepLR`. PyTorch multiplies the previous
  rate by the decay at each milestone and TorchLean takes the power, so the check allows a relative
  `1e-15`.
* `Loss.smoothedTarget`: the binary64 cross-entropy of fixed logits (`Tensor.crossEntropy .logits`,
  the weights form of `Loss.crossEntropy`) against the smoothed targets of eight labels, at
  `ε = 0`, `0.1` and `0.3`, against `torch.nn.functional.cross_entropy(logits, labels,
  label_smoothing=ε)` (the uniform form) and against the `LabelSmoothingCrossEntropyLoss` of
  omihub777/ViT-CIFAR (`spreadOverOthers`), `mean(sum(-target * log_softmax(logits)))`, computed
  by PyTorch in binary64. The two sides sum the same terms in different orders, so the check
  allows a relative `1e-14`; at `ε = 0` the uniform form must also equal PyTorch's plain
  cross-entropy within that bound.
* `Trainer.Schedule.warmupCosine`: the rates of a run of 2,000 updates with 100 warm-up updates
  from `1e-3` to `1e-5`, at every update and one past the end, against PyTorch's own schedulers
  stepping `torch.optim.SGD`'s rate: `SequentialLR` of `LinearLR(start_factor=1/100,
  total_iters=99)` and, from update 100, `CosineAnnealingLR(T_max=1900, eta_min=1e-5)`. PyTorch
  computes both rates recursively from the previous one, so its rounding accumulates (a relative
  `5.8e-15` at most on PyTorch 2.13); the check allows a relative `1e-13`.

When Python has no PyTorch, the checks are skipped, or fail under `TORCHLEAN_REQUIRE_INTEROP=1`.
-/

@[expose] public section

open Lean

namespace TorchLeanTest
open TorchLean

namespace Interop.Recipe

/-- The scratch directory of the checks. -/
def workDir : System.FilePath :=
  Subprocess.directory "recipe_parity"

/-! ## Coupled weight decay -/

/-- The number of parameters of the quadratic. -/
abbrev width : Nat := 8

/-- The steps of each optimizer run. -/
def steps : Nat := 20

/-- The curvatures `a`, the shifts `b` and the start of the quadratic `Σ a p² / 2 - b p`. -/
def curvatures : Array Float := (Array.range width).map fun i => 0.5 + i.toFloat / 8
/-- See `curvatures`. -/
def shifts : Array Float := (Array.range width).map fun i => (i.toFloat - 3.5) / 4
/-- See `curvatures`. -/
def start : Array Float := (Array.range width).map fun i => ((i * 37 % 11).toFloat - 5) / 3

/-- A host tensor of the parameters' shape from `values`. -/
def vector (values : Array Float) : Tensor Float [width] := Tensor.ofFlatFn fun i => values[i.val]!

/-- The parameters after each of `steps` steps of `optimizer` from `start`, each step at the
gradient `a * p - b` of the current parameters `p`. -/
def trajectory (optimizer : optim.Optimizer Float [[width]]) : IO (Array (Array Float)) := do
  let parameter ← Param.create (vector start)
  let parameters : ParamList Float [[width]] := .cons parameter .nil
  let mut state ← optimizer.init parameters
  let mut out := #[]
  for _ in [0:steps] do
    let p ← Param.getHostValue parameter
    let gradient := vector curvatures * p - vector shifts
    state ← optimizer.step state parameters (.cons gradient .nil)
    out := out.push (← Param.getHostValue parameter).toArray
  pure out

/-- The optimizers compared, by the name the Python side runs them under: each with weight decay
`0.1`, the host update without the option, the tensor optimizer itself
(`optim.Optimizer.ofTensorOptimizer`), and the tensor optimizer with the option. -/
def optimizers :
    List (String × optim.Optimizer Float [[width]] × optim.Optimizer Float [[width]] ×
      optim.Optimizer Float [[width]]) :=
  [ ("sgd", optim.Optimizer.sgd { lr := 0.05, weightDecay := some 0.1 },
      optim.Optimizer.ofTensorOptimizer (optim.TensorOptimizer.sgd { lr := 0.05 })
        fun rate state => { state with lr := rate },
      optim.Optimizer.ofTensorOptimizer
        (optim.TensorOptimizer.sgd { lr := 0.05, weightDecay := some 0.1 })
        fun rate state => { state with lr := rate }),
    ("momentum", optim.Optimizer.sgd { lr := 0.05, momentum := some 0.9, weightDecay := some 0.1 },
      optim.Optimizer.ofTensorOptimizer
        (optim.TensorOptimizer.sgd { lr := 0.05, momentum := some 0.9 })
        fun rate state => { state with lr := rate },
      optim.Optimizer.ofTensorOptimizer
        (optim.TensorOptimizer.sgd { lr := 0.05, momentum := some 0.9, weightDecay := some 0.1 })
        fun rate state => { state with lr := rate }),
    ("adam", optim.Optimizer.adam
        { lr := 0.01, betas := (0.9, 0.999), eps := 1e-8, coupledWeightDecay := some 0.1 },
      optim.Optimizer.ofTensorOptimizer
        (optim.TensorOptimizer.adam { lr := 0.01, betas := (0.9, 0.999), eps := 1e-8 })
        fun rate state => { state with lr := rate },
      optim.Optimizer.ofTensorOptimizer
        (optim.TensorOptimizer.adam
          { lr := 0.01, betas := (0.9, 0.999), eps := 1e-8, coupledWeightDecay := some 0.1 })
        fun rate state => { state with lr := rate }) ]

/-- The optimizer of `name` in `optimizers` without weight decay. -/
def withoutDecay : String → optim.Optimizer Float [[width]]
  | "adam" => optim.Optimizer.adam { lr := 0.01, betas := (0.9, 0.999), eps := 1e-8 }
  | "momentum" => optim.Optimizer.sgd { lr := 0.05, momentum := some 0.9 }
  | _ => optim.Optimizer.sgd { lr := 0.05 }

/-- The schedule of the multi-step check. -/
def multiStep : Trainer.Schedule := .multiStep 0.1 [5, 12, 30] 0.1

/-! ## Label smoothing and the warm-up cosine schedule -/

/-- Rows and classes of the logits. -/
abbrev rows : Nat := 8
/-- See `rows`. -/
abbrev classes : Nat := 10

/-- Fixed logits in `[-4, 4]`, from a linear congruential sequence. -/
def logitValues : Array Float :=
  (Array.range (rows * classes)).map fun i =>
    ((i * 2654435761 + 12345) % 1000).toFloat / 125 - 4

/-- The labels of the rows. -/
def labels : Array Nat := #[3, 0, 9, 1, 1, 7, 5, 2]

/-- The smoothings checked. -/
def smoothings : Array Float := #[0, 0.1, 0.3]

/-- TorchLean's mean cross-entropy against the smoothed targets. -/
def loss (smoothing : Float) (spreadOverOthers : Bool) : Float :=
  let x : Tensor Float [rows, classes] := Tensor.ofFlatFn fun i => logitValues[i.val]!
  let target : Tensor Float [rows, classes] := Tensor.ofFlatFn fun i =>
    Loss.smoothedTarget classes smoothing labels[i.val / classes]! (i.val % classes)
      (spreadOverOthers := spreadOverOthers)
  Tensor.crossEntropy .logits x target ⟨1, by decide⟩ .mean

/-- The schedule checked: 2,000 updates, 100 of warm-up, from `1e-3` to `1e-5`. -/
def schedule : Trainer.Schedule := .warmupCosine 1e-3 1e-5 100 2000

/-! ## The PyTorch side -/

/-- The Python program: it prints PyTorch's parameters for every optimizer, the multi-step rates,
the losses (uniform, ViT-CIFAR's form, plain) for every smoothing and the warm-up cosine rates. -/
def script : String := r#"
import json, struct, sys, warnings
import torch
spec = json.load(open(sys.argv[1]))
warnings.simplefilter("ignore")
def value(word): return struct.unpack('<d', struct.pack('<Q', word))[0]
def word(x): return struct.unpack('<Q', struct.pack('<d', float(x)))[0]
def vector(words): return torch.tensor([value(w) for w in words], dtype=torch.float64)
out = {}
a = vector(spec["curvatures"])
b = vector(spec["shifts"])
def run(make):
    p = torch.nn.Parameter(vector(spec["start"]))
    opt = make([p])
    rows = []
    for _ in range(spec["steps"]):
        p.grad = a * p.detach() - b
        opt.step()
        rows.append([word(x) for x in p.detach().tolist()])
    return rows
out["sgd"] = run(lambda ps: torch.optim.SGD(ps, lr=0.05, weight_decay=0.1, foreach=False))
out["momentum"] = run(lambda ps: torch.optim.SGD(ps, lr=0.05, momentum=0.9, weight_decay=0.1,
                                                 foreach=False))
out["adam"] = run(lambda ps: torch.optim.Adam(ps, lr=0.01, betas=(0.9, 0.999), eps=1e-8,
                                              weight_decay=0.1, foreach=False))
p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
opt = torch.optim.SGD([p], lr=0.1)
multi = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[5, 12, 30], gamma=0.1)
rates = []
for step in range(40):
    rates.append(opt.param_groups[0]["lr"])
    opt.step()
    multi.step()
out["multiStep"] = rates
x = torch.tensor(spec["logits"], dtype=torch.float64).reshape(spec["rows"], spec["classes"])
y = torch.tensor(spec["labels"], dtype=torch.int64)
out["uniform"], out["others"] = [], []
out["plain"] = float(torch.nn.functional.cross_entropy(x, y))
for eps in spec["smoothings"]:
    out["uniform"].append(float(torch.nn.functional.cross_entropy(x, y, label_smoothing=eps)))
    logp = x.log_softmax(dim=-1)
    dist = torch.full_like(logp, eps / (spec["classes"] - 1))
    dist.scatter_(1, y.unsqueeze(1), 1.0 - eps)
    out["others"].append(float(torch.mean(torch.sum(-dist * logp, dim=-1))))
peak, low, warm, total = 1e-3, 1e-5, 100, 2000
p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
opt = torch.optim.SGD([p], lr=peak)
linear = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1 / warm, end_factor=1.0,
                                           total_iters=warm - 1)
cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total - warm, eta_min=low)
sched = torch.optim.lr_scheduler.SequentialLR(opt, [linear, cosine], milestones=[warm])
rates = []
for step in range(total + 1):
    rates.append(opt.param_groups[0]["lr"])
    opt.step()
    sched.step()
out["rates"] = rates
print(json.dumps(out))
"#

/-- The binary64 words of `xs`, which the Python side reads back exactly. -/
def words (xs : Array Float) : Array Nat := xs.map (·.toBits.toNat)

/-- The largest relative difference of `ours` from `theirs`, entry by entry. -/
def largestRelative (ours theirs : Array (Array Float)) : Float :=
  (ours.zip theirs).foldl (init := 0) fun acc (x, y) =>
    (x.zip y).foldl (init := acc) fun acc (u, v) =>
      max acc (Float.abs (u - v) / max (Float.abs v) 1e-300)

/-- Run the checks. -/
def run : IO Unit := do
  unless ← Harness.torchAvailable "Recipe.run" do return
  IO.FS.createDirAll workDir
  let spec := Json.mkObj
    [ ("curvatures", toJson (words curvatures)), ("shifts", toJson (words shifts)),
      ("start", toJson (words start)),
      ("steps", toJson steps),
      ("logits", toJson logitValues), ("labels", toJson labels), ("rows", toJson rows),
      ("classes", toJson classes), ("smoothings", toJson smoothings) ]
  IO.FS.writeFile (workDir / "spec.json") spec.compress
  IO.FS.writeFile (workDir / "recipe.py") script
  let json ← Subprocess.runJson (ctx := "recipe_parity") (cmd := "python3")
    (args := #[(workDir / "recipe.py").toString, (workDir / "spec.json").toString])
  let mut distances := #[]
  for (name, decayed, plain, tensorDecayed) in optimizers do
    let theirs := (← IO.ofExcept (json.getObjValAs? (Array (Array Nat)) name)).map
      (·.map fun w => Float.ofBits w.toUInt64)
    let ours ← trajectory decayed
    Harness.expect s!"{name}: {steps} steps" (ours.size == steps && theirs.size == steps)
    let distance := largestRelative ours theirs
    distances := distances.push distance
    Harness.expect s!"{name} with weight decay: {distance * Float.pow 2 52} times 2^-52 from torch \
      (relative)" (distance ≤ 32 * Float.pow 2 (-52))
    let undecayed ← trajectory (withoutDecay name)
    Harness.expect s!"{name}: without weight decay, the words of the tensor optimizer"
      ((undecayed.zip (← trajectory plain)).all fun (x, y) => Harness.isBitwiseEqual x y)
    Harness.expect s!"{name}: weight decay changes the steps"
      (!(ours.zip undecayed).all fun (x, y) => Harness.isBitwiseEqual x y)
    Harness.expect s!"{name}: the tensor optimizer with the option takes the same words"
      ((ours.zip (← trajectory tensorDecayed)).all fun (x, y) => Harness.isBitwiseEqual x y)
  let multiRates ← IO.ofExcept (json.getObjValAs? (Array Float) "multiStep")
  Harness.expect "multiStep: one rate per update" (multiRates.size == 40)
  for (rate, step) in multiRates.zipIdx do
    Harness.assertApprox s!"multiStep at update {step}" (multiStep.rate step) rate 0 1e-15
  let uniform ← IO.ofExcept (json.getObjValAs? (Array Float) "uniform")
  let others ← IO.ofExcept (json.getObjValAs? (Array Float) "others")
  let plain ← IO.ofExcept (json.getObjValAs? Float "plain")
  let rates ← IO.ofExcept (json.getObjValAs? (Array Float) "rates")
  for (smoothing, k) in smoothings.zipIdx do
    Harness.assertApprox s!"label smoothing {smoothing}, torch's form" (loss smoothing false)
      uniform[k]! 0 1e-14
    Harness.assertApprox s!"label smoothing {smoothing}, ViT-CIFAR's form" (loss smoothing true)
      others[k]! 0 1e-14
  Harness.assertApprox "label smoothing 0, plain cross-entropy" (loss 0 false) plain 0 1e-14
  Harness.expect "warmupCosine: one rate per update" (rates.size == 2001)
  for (rate, step) in rates.zipIdx do
    Harness.assertApprox s!"warmupCosine at update {step}" (schedule.rate step) rate 0 1e-13
  let units := distances.toList.map fun d => d * Float.pow 2 52
  IO.println s!"Recipe.run: coupled weight decay of SGD, momentum SGD and Adam \
    ({units} times 2^-52 from torch, relative), multiStep (40 updates), label smoothing \
    (3 smoothings, 2 forms) and warmupCosine (2,001 updates) agree with PyTorch"

end Interop.Recipe

end TorchLeanTest
