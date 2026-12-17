/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Lean.Data.Json.FromToJson.Basic
public import TorchLean.NN.Autograd.Model
public import TorchLean.NN.Builder
public import TorchLean.NN.Module.Instantiation
public import TorchLean.NN.Module.LBFGS
public import TorchLean.NN.Subprocess
public import TorchLeanTest.Harness

/-!
# L-BFGS against `torch.optim.LBFGS`

Each case runs `optim.LBFGS` and `torch.optim.LBFGS` (PyTorch 2.13) from the same binary64 start
with the same settings, the defaults of both with and without the strong Wolfe line search, and
compares the loss each step returns, the parameters after it and the evaluation and iteration
counts.

* Rosenbrock's function `(1 - x)² + 100 (y - x²)²` from `(-1.5, 2)`, eight steps, on the host
  carrier (`optim.LBFGS.Space.tensor`). Both closures compute the loss and its gradient with the
  same binary64 operations in the same order, so every difference would be the optimizer's: the
  losses and parameters must be the same words and the counts equal. (A two-entry dot product is
  one rounded sum of two rounded products in MKL's `ddot` and in `Tensor.dot`, and ATen's `add_`
  with `alpha` and `Space.tensor`'s `axpy` are both the fused multiply-add.)
* A least-squares MLP, `2 → 8 → 1` with tanh, on 16 points, through `nn.ObjectiveModule.lbfgs`,
  five steps with and without the line search, and five with it after ten steps of Adam
  (`torch.optim.Adam(lr=0.01)`, the recipe of physics-informed networks: Adam, then L-BFGS), on
  the CPU (`run`) and on CUDA (`runCUDA`, one of the checks of `CUDA.Suite`). The forward and
  backward passes sum their products in TorchLean's order on one side and in MKL's or cuBLAS's on
  the other, and the dot products of the step too, so the words differ in the last places from
  the first gradient on, and L-BFGS amplifies such differences: PyTorch's own run from the start
  with one weight moved by one ulp leaves PyTorch's by a relative 4e-6 without the line search and
  1e-4 with it within five steps. So the check takes four such runs of PyTorch as its control (the
  first weight and the first bias of the first layer, each one ulp up and one ulp down). Up to the
  first step at which a control is farther than a relative `spreadLimit` (1e-5) from PyTorch or
  takes other evaluation or iteration counts, where rounding starts to decide the line search's
  choices, the check requires PyTorch's counts at every step and every loss and parameter within
  `controlFactor` times the largest relative difference of a control from PyTorch at that step.

When Python has no PyTorch at the release `scripts/checks/frontends.py` names or a later one, the
checks are skipped, or fail under `TORCHLEAN_REQUIRE_INTEROP=1`.
-/

@[expose] public section

open Lean

namespace TorchLeanTest
open TorchLean
namespace Interop.LBFGS

/-- The scratch directory of the checks. -/
def workDir : System.FilePath :=
  Subprocess.directory "lbfgs_parity"

/-- One step's results: the loss the step returned, the parameters after it, and the evaluation
and iteration counts of the run so far. -/
structure Row where
  /-- The loss before the step, as its binary64 word. -/
  loss : ℕ
  /-- The parameters after the step, in torch's order, as binary64 words. -/
  parameters : Array ℕ
  /-- Evaluations and iterations of the run so far. -/
  counts : ℕ × ℕ
  deriving FromJson, ToJson, BEq, Repr

/-- The binary64 words of `xs`. -/
def words (xs : Array Float) : Array ℕ := xs.map (·.toBits.toNat)

/-- The settings of both runs: torch's defaults, with or without its strong Wolfe line search. -/
def config (lineSearch : Bool) : optim.LBFGS.Config :=
  { lineSearch? := if lineSearch then some .torch else none }

/-! ## Rosenbrock's function -/

/-- Rosenbrock's function at `(x, y)` and its gradient, in the order the Python closure computes
them. -/
def rosenbrock (p : Tensor Float [2]) : Float × Tensor Float [2] :=
  let x := p.toArray[0]!
  let y := p.toArray[1]!
  let a := 1.0 - x
  let b := y - x * x
  (a * a + 100.0 * (b * b), Tensor.ofArray #[-2.0 * a - 400.0 * x * b, 200.0 * b] rfl)

/-- Eight steps from `(-1.5, 2)` on the host carrier. -/
def rosenbrockRows (lineSearch : Bool) : IO (Array Row) := do
  let point ← IO.mkRef (Tensor.ofArray #[-1.5, 2.0] rfl : Tensor Float [2])
  let objective : optim.LBFGS.Objective Float (Tensor Float [2]) :=
    { parameters := point.get, setParameters := point.set
      evaluate := return rosenbrock (← point.get) }
  let mut state : optim.LBFGS.State Float (Tensor Float [2]) := .init
  let mut rows := #[]
  for _ in [0:8] do
    let (loss, next) ← optim.LBFGS.step (.tensor [2]) (config lineSearch).toOptions objective state
    state := next
    rows := rows.push { loss := loss.toBits.toNat, parameters := words (← point.get).toArray
                        counts := (state.evaluations, state.iterations) }
  pure rows

/-! ## A least-squares MLP -/

/-- `2 → 8 → 1` with tanh on a batch of 16 points. -/
def model : nn.Sequential [16, 2] [16, 1] :=
  nn.build 7 (nn.mlp 2 1 { hiddenWidths := [8], activation := .tanh } [16])

/-- The mean squared error of `model` against targets of its output's shape. -/
def objective :=
  (autograd.Model.Loss.mse : autograd.Model.Loss [16, 1] (.value [16, 1])).toObjectiveDef
    model.toModel

/-- The inputs: `x₀ = (i - 7.5) / 8` and `x₁ = ((5 i mod 16) - 7.5) / 8` for `i < 16`. -/
def inputs : Array Float :=
  (Array.range 16).flatMap fun i =>
    #[(i.toFloat - 7.5) / 8, (((5 * i) % 16).toFloat - 7.5) / 8]

/-- The targets `x₀ x₁ + x₀ / 2`. -/
def targets : Array Float :=
  (Array.range 16).map fun i =>
    let x0 := inputs[2 * i]!
    x0 * inputs[2 * i + 1]! + x0 / 2

/-- The entries of each tensor of a pack, row-major, the tensors in pack order. -/
def tensors {ss : List Shape} (pack : TensorPack Float ss) : Array (Array Float) :=
  Pack.toArray (Pack.map (G := fun _ => Array Float) (fun t => t.toArray) pack)

/-- The settings of the Adam steps before L-BFGS: `torch.optim.Adam(lr=0.01)`. -/
def adamOptions : optim.Adam.Options Float := { lr := 0.01, betas := (0.9, 0.999), eps := 1e-8 }

/-- `steps` steps of `nn.ObjectiveModule.lbfgs` on `device` in binary64, after `adamSteps` steps of
Adam (`adamOptions`) on the same module, and the initial state. -/
def mlpRows (device : Backend.Device) (lineSearch : Bool) (steps : ℕ := 5) (adamSteps : ℕ := 0) :
    IO (Array Row × Array (Array Float)) := do
  let module ← nn.ObjectiveModule.instantiate objective { backend := .maintained device } Float
  let start ← module.state
  let x : Tensor Float [16, 2] ← if h : inputs.size = Shape.size [16, 2] then
      pure (Tensor.ofArray inputs h) else throw <| IO.userError "lbfgs_parity: input size"
  let y : Tensor Float [16, 1] ← if h : targets.size = Shape.size [16, 1] then
      pure (Tensor.ofArray targets h) else throw <| IO.userError "lbfgs_parity: target size"
  let adam := optim.Optimizer.adam (α := Float) (paramShapes := model.stateShapes) adamOptions
  let mut adamState ← module.initOptimizer adam
  for _ in [0:adamSteps] do
    adamState ← module.step adam adamState (.cons x (.cons y .nil)) .nil
  let run ← module.lbfgs (config lineSearch)
  let mut rows := #[]
  for _ in [0:steps] do
    let loss ← run.step (.cons x (.cons y .nil)) .nil
    rows := rows.push { loss := loss.toBits.toNat
                        parameters := words (tensors (← module.state)).flatten
                        counts := ← run.counts }
  pure (rows, tensors start)

/-- How far TorchLean's run may be from PyTorch's, as a multiple of the largest relative difference
of PyTorch's one-ulp controls from PyTorch's run at the same step (never below `2^-52`). -/
def controlFactor : Float := 16

/-- `checkMLP` compares the steps before the first one at which a one-ulp control is farther than
this from PyTorch's run (relative) or takes other evaluation or iteration counts: beyond it a
one-ulp change of the start moves the iterates in their fifth digit, and rounding decides where
the line search stops. -/
def spreadLimit : Float := 1e-5

/-- The fewest steps of a case that `checkMLP` compares. -/
def minCompared : ℕ := 3

/-! ## The PyTorch side -/

/-- The Python program: it reads the cases from the JSON file of its argument and prints the rows
of each, `torch.optim.LBFGS` with deterministic algorithms and without TF32. -/
def script : String := r#"import json, math, struct, sys
import torch

def value(word): return struct.unpack('<d', struct.pack('<Q', word))[0]
def word(x): return struct.unpack('<Q', struct.pack('<d', float(x)))[0]

torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(1)
spec = json.load(open(sys.argv[1]))

def rows(params, opt, closure, steps):
    out = []
    for _ in range(steps):
        loss = opt.step(closure)
        state = opt.state[params[0]]
        out.append({'loss': word(loss.item()),
                    'parameters': [word(v) for p in params
                                   for v in p.detach().cpu().flatten().tolist()],
                    'counts': [state['func_evals'], state['n_iter']]})
    return out

def search(flag): return 'strong_wolfe' if flag else None

def rosenbrock(flag):
    p = torch.tensor([-1.5, 2.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([p], line_search_fn=search(flag))
    def closure():
        x, y = p.detach().tolist()
        a = 1.0 - x
        b = y - x * x
        p.grad = torch.tensor([-2.0 * a - 400.0 * x * b, 200.0 * b], dtype=torch.float64)
        return torch.tensor(a * a + 100.0 * (b * b), dtype=torch.float64)
    return rows([p], opt, closure, 8)

def mlp(device, flag, steps, nudge=None, adam_steps=0):
    dev = torch.device(device)
    def tensor(words, shape):
        values = [value(w) for w in words]
        return torch.tensor(values, dtype=torch.float64, device=dev).reshape(shape)
    x = tensor(spec['inputs'], (16, 2))
    y = tensor(spec['targets'], (16, 1))
    net = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
    net = net.double().to(dev)
    params = list(net.parameters())
    with torch.no_grad():
        for k, (p, words) in enumerate(zip(params, spec['start'], strict=True)):
            start = tensor(words, p.shape).flatten()
            if nudge is not None and nudge[0] == k:
                start[0] = math.nextafter(start[0].item(), nudge[1])
            p.copy_(start.reshape(p.shape))
    adam = torch.optim.Adam(params, lr=0.01, betas=(0.9, 0.999), eps=1e-8)
    for _ in range(adam_steps):
        adam.zero_grad()
        torch.nn.functional.mse_loss(net(x), y).backward()
        adam.step()
    opt = torch.optim.LBFGS(params, line_search_fn=search(flag))
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(net(x), y)
        loss.backward()
        return loss
    return rows(params, opt, closure, steps)

out = {}
for case in spec['cases']:
    if case['kind'] == 'rosenbrock':
        out[case['name']] = rosenbrock(case['lineSearch'])
    else:
        out[case['name']] = mlp(case['device'], case['lineSearch'], case['steps'],
                                adam_steps=case['adamSteps'])
        out[case['name'] + '/controls'] = [
            mlp(case['device'], case['lineSearch'], case['steps'], (k, direction),
                case['adamSteps'])
            for k in (0, 1) for direction in (math.inf, -math.inf)]
print(json.dumps(out))
"#

/-- One case of the PyTorch program: its name, `rosenbrock` or `mlp`, the device, whether it
searches the line, and the number of steps. -/
structure Case where
  /-- The name its rows are printed under. -/
  name : String
  /-- `rosenbrock` or `mlp`. -/
  kind : String
  /-- `cpu` or `cuda`. -/
  device : String := "cpu"
  /-- Whether the steps run the strong Wolfe line search. -/
  lineSearch : Bool
  /-- The number of L-BFGS steps of an MLP case. -/
  steps : ℕ := 5
  /-- The number of Adam steps of an MLP case before L-BFGS. -/
  adamSteps : ℕ := 0
  deriving ToJson

/-- PyTorch's rows of `cases`, the MLP's starting at `start`. -/
def torchRows (stem : String) (cases : Array Case) (start : Array (Array Float)) : IO Json := do
  IO.FS.createDirAll workDir
  let spec := Json.mkObj
    [ ("inputs", toJson (words inputs)), ("targets", toJson (words targets)),
      ("start", toJson (start.map words)), ("cases", toJson cases) ]
  IO.FS.writeFile (workDir / s!"{stem}.json") spec.compress
  IO.FS.writeFile (workDir / "lbfgs.py") script
  Subprocess.runJson (ctx := "lbfgs_parity") (cmd := "python3")
    (args := #[(workDir / "lbfgs.py").toString, (workDir / s!"{stem}.json").toString])

/-- The rows PyTorch printed for case `name`. -/
def rowsOf (json : Json) (name : String) : IO (Array Row) :=
  IO.ofExcept (json.getObjValAs? (Array Row) name)

/-- The relative difference of the values of two binary64 words, `0` when the words are equal. -/
def relative (a b : ℕ) : Float :=
  let (x, y) := (Float.ofBits a.toUInt64, Float.ofBits b.toUInt64)
  if a == b then 0 else (x - y).abs / max x.abs y.abs

/-- The largest relative difference of the losses and parameters of two rows. -/
def rowDistance (a b : Row) : Float :=
  ((a.parameters.push a.loss).zip (b.parameters.push b.loss)).foldl
    (fun worst (x, y) => max worst (relative x y)) 0

/-- The MLP's rows on `device` against PyTorch's on the same device, with and without the line
search, and with it after ten steps of Adam. Up to the first step at which a one-ulp control of
PyTorch is farther than `spreadLimit` from PyTorch's run or takes other counts (and at least
`minCompared` steps), every step must have PyTorch's counts and a distance from PyTorch's row of
at most `controlFactor` times that of the farthest control (at least `2^-52`). It prints each
case's compared steps, its largest distance and its largest ratio to the controls'. -/
def checkMLP (device : Backend.Device) : IO Unit := do
  let name := match device with | .cpu => "cpu" | .cuda => "cuda"
  let label := s!"lbfgs_parity mlp {name}"
  unless ← Harness.torchAvailable label do return
  let (fixed, start) ← mlpRows device false
  let (searched, _) ← mlpRows device true
  let (afterAdam, _) ← mlpRows device true (adamSteps := 10)
  let json ← torchRows s!"mlp-{name}"
    #[{ name := "fixed", kind := "mlp", device := name, lineSearch := false },
      { name := "wolfe", kind := "mlp", device := name, lineSearch := true },
      { name := "adam-wolfe", kind := "mlp", device := name, lineSearch := true,
        adamSteps := 10 }] start
  let floor : Float := Float.pow 2 (-52)
  for (case, ours) in [("fixed", fixed), ("wolfe", searched), ("adam-wolfe", afterAdam)] do
    let theirs ← rowsOf json case
    let controls ← IO.ofExcept (json.getObjValAs? (Array (Array Row)) s!"{case}/controls")
    unless theirs.size == ours.size && controls.all (·.size == ours.size) do
      throw <| IO.userError s!"{label} {case}: {theirs.size} PyTorch steps, {ours.size} ours"
    let mut worst : Float := 0
    let mut ratio : Float := 0
    let mut compared := 0
    for ((a, b), k) in (ours.zip theirs).zipIdx do
      let spread := controls.foldl (init := floor) fun m rows =>
        match rows[k]? with
        | some row => max m (rowDistance row b)
        | none => m
      -- Past this, a one-ulp change of the start decides the line search's discrete choices.
      unless spread ≤ spreadLimit &&
          controls.all (fun rows => rows[k]?.map (·.counts) == some b.counts) do break
      compared := k + 1
      unless a.counts == b.counts && a.parameters.size == b.parameters.size do
        throw <| IO.userError s!"{label} {case} step {k}: counts {a.counts} and \
          {a.parameters.size} parameters, PyTorch {b.counts} and {b.parameters.size}"
      let distance := rowDistance a b
      unless distance ≤ controlFactor * spread do
        throw <| IO.userError s!"{label} {case} step {k}: relative difference {distance}, \
          {controlFactor} times PyTorch's one-ulp controls' {spread} is the most allowed"
      worst := max worst distance
      ratio := max ratio (distance / spread)
    unless compared ≥ minCompared do
      throw <| IO.userError s!"{label} {case}: PyTorch's one-ulp controls leave PyTorch's run at \
        step {compared}, fewer than {minCompared} steps to compare"
    IO.println s!"{label} {case}: {compared} of {ours.size} steps compared, counts \
      {ours[compared - 1]?.map (·.counts)}, largest relative difference {worst}, at most {ratio} \
      times the one-ulp controls'"

/-- Rosenbrock's function word for word, then `checkMLP .cpu`. -/
def run : IO Unit := do
  IO.println "lbfgs_parity: begin"
  unless ← Harness.torchAvailable "lbfgs_parity" do return
  let json ← torchRows "rosenbrock"
    #[{ name := "fixed", kind := "rosenbrock", lineSearch := false },
      { name := "wolfe", kind := "rosenbrock", lineSearch := true }] #[]
  for (case, lineSearch) in [("fixed", false), ("wolfe", true)] do
    let ours ← rosenbrockRows lineSearch
    let theirs ← rowsOf json case
    unless ours == theirs do
      throw <| IO.userError s!"lbfgs_parity rosenbrock {case}: ours {repr ours}, PyTorch \
        {repr theirs}"
    IO.println s!"lbfgs_parity rosenbrock {case}: {ours.size} steps, counts \
      {ours.back?.map (·.counts)}, word for word"
  checkMLP .cpu
  IO.println "lbfgs_parity: ok"

/-- The MLP on CUDA, through the device carrier, against PyTorch on CUDA. -/
def runCUDA : IO Unit := checkMLP .cuda

end Interop.LBFGS
end TorchLeanTest
