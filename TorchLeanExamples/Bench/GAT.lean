/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.GAT
public import TorchLean.NN.Trainer.Train
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.CLI.Training.Command
public import TorchLeanExamples.Bench.Image

/-!
# The graph attention network of Veličković et al. on Cora

`bench_gat` trains `nn.gat` with the settings of Veličković et al. (2018, Section 3.3) and their
`execute_cora.py`: eight heads of eight features with ELU, one output head, dropout 0.6 on the input
of each layer and on the attention weights, row-normalized features, Adam at learning rate 0.005
with an L2 penalty of `5e-4` (here `Adam`'s coupled weight decay, which reads the gradient
`g + 5e-4 p` of every parameter), the mean cross-entropy over the 140 training nodes, one full
update per epoch, and early stopping: training stops after 100 epochs in which neither the
validation accuracy rose to its best nor the validation loss fell to its best, and the reported test
accuracy is that of the last epoch at which both improved together.

The data are `scripts/datasets/prepare_bench_data.py cora` (`data/cora/cora_{X,y,edges}.npy` and the
Planetoid split in `cora_split.json`: training nodes 0-139, validation 140-639, the 1,000 test
nodes). The graph has each edge both ways and one self-loop per node
(`GATConv.Config.addSelfLoops`).

The protocol flags are those of `CLI.Training.ReplayOptions` but `--batch-order`, which is not
accepted: the batch is the whole graph. `log.jsonl` holds the loss of every update and the
validation loss, validation accuracy and test accuracy after it.
-/

@[expose] public section

namespace TorchLeanExamples.Bench.GAT
open TorchLean

/-- The command's name. -/
def exeName : String := "bench_gat"

/-- Cora's nodes, features and classes. -/
abbrev nodes : Nat := 2708
abbrev features : Nat := 1433
abbrev classes : Nat := 7

/-- Veličković et al.'s configuration for Cora. -/
def config : nn.GAT.Config := { outChannels := classes, dropout := some 0.6 }

/-- The mean cross-entropy over the nodes whose target row is one-hot (the 140 training nodes):
the summed cross-entropy against the masked one-hot targets, divided by `count`. -/
def maskedCrossEntropy (count : Nat) :
    autograd.Model.Loss [nodes, classes] (.value [nodes, classes]) :=
  .custom s!"cross-entropy over {count} labeled nodes" fun {α} _ _ => fun {m} _ _ logits target =>
    (show m (Ops.Ref (m := m) (α := α) []) from do
      let total ← TorchLean.Loss.crossEntropy (m := m) (α := α) 1 logits (.weights target)
        (reduction := .sum)
      nn.functional.affine (m := m) (α := α) total (Algebraic.divNat 1 count) 0)

/-- The command's flags. -/
structure Flags where
  dataDir : System.FilePath
  lr : Float
  weightDecay : Float
  patience : Nat
  maxEpochs : Nat
  protocol : CLI.Training.ReplayOptions

/-- Parse the command's flags. -/
def parse (args : List String) : Except String (Flags × List String) := do
  let (dataDir, args) ← CLI.takePathFlag args "data-dir" (default := "data")
  let (lr, args) ← CLI.takePositiveFloatFlag args exeName "lr" (default := 0.005)
  let (weightDecay, args) ← CLI.takeNonnegativeFloatFlag args exeName "weight-decay"
    (default := 5e-4)
  let (patience, args) ← CLI.takePositiveNatFlag args exeName "patience" (default := 100)
  let (maxEpochs, args) ← CLI.takePositiveNatFlag args exeName "max-epochs" (default := 100000)
  let (protocol, args) ← CLI.Training.ReplayOptions.parse args (batchOrder := false)
  pure ({ dataDir := dataDir, lr := lr, weightDecay := weightDecay, patience := patience,
           maxEpochs := maxEpochs, protocol := protocol }, args)

/-- Cora as `scripts/datasets/prepare_bench_data.py cora` writes it: the edge list, the class of
every node, the features row-normalized in binary64 (each row divided by its sum, rows of zeros
kept) and the one-hot targets of the 140 training nodes (zero rows for the others). -/
structure Cora where
  /-- The edges, in the file's order. -/
  edges : Array (Fin nodes × Fin nodes)
  /-- The class of node `r`. -/
  label : Nat → Nat
  /-- The row-normalized features. -/
  input : Tensor Float [nodes, features]
  /-- The one-hot targets of the training nodes. -/
  target : Tensor Float [nodes, classes]

/-- Read Cora from `dir / "cora"`. -/
def cora (dir : System.FilePath) : IO Cora := do
  let (x, xAt) ← npyData (dir / "cora" / "cora_X.npy")
  let (y, yAt) ← npyData (dir / "cora" / "cora_y.npy")
  let (e, eAt) ← npyData (dir / "cora" / "cora_edges.npy")
  let edgeCount := (e.size - eAt) / 16
  let edges : Array (Fin nodes × Fin nodes) ← (Array.range edgeCount).mapM fun k => do
    let i := i64At e (eAt + 16 * k)
    let j := i64At e (eAt + 16 * k + 8)
    if h : i < nodes ∧ j < nodes then pure (⟨i, h.1⟩, ⟨j, h.2⟩)
    else throw <| IO.userError s!"cora: edge {k} ({i}, {j}) leaves the graph"
  let label (r : Nat) : Nat := (f32At y (yAt + 4 * r)).toUInt64.toNat
  let rowSums : Array Float := (Array.range nodes).map fun r =>
    (List.range features).foldl (fun acc c => acc + f32At x (xAt + 4 * (r * features + c))) 0
  let input : Tensor Float [nodes, features] := Tensor.ofFlatFn fun i =>
    let sum := rowSums.getD (i.val / features) 0
    let v := f32At x (xAt + 4 * i.val)
    if sum == 0 then v else v / sum
  let target : Tensor Float [nodes, classes] := Tensor.ofFlatFn fun i =>
    let r := i.val / classes
    if r < 140 && label r == i.val % classes then 1 else 0
  pure { edges, label, input, target }

/-- Train under the protocol of the module docstring. -/
def run (runtime : Session.Config) (flags : Flags) : IO Unit := do
  let data ← cora flags.dataDir
  let graph := nn.Graph.ofEdges nodes data.edges
  let label := data.label
  let input := data.input
  let target := data.target
  let trainer := Trainer.create (nn.gat (inChannels := features) graph config)
    { runtime with
      optimizer := optim.adam { lr := flags.lr, coupledWeightDecay := some flags.weightDecay }
      objective := maskedCrossEntropy 140 }
  let session ← trainer.open
  if let some path := flags.protocol.saveInit? then session.save path
  let metrics ← flags.protocol.openLog "bench-out"
  let testNodes : Array Nat := Array.range' 1708 1000
  let evaluate : IO (Float × Float × Float) := do
    let logits := (← session.predict input).toArray
    let predicted (r : Nat) : Nat := argmaxAt logits (r * classes) classes
    let mut loss := 0.0
    let mut correct := 0
    for r in [140:640] do
      let row := (List.range classes).map fun c => logits.getD (r * classes + c) default
      let top := row.foldl max (row.head!)
      let logSum := top + Float.log (row.foldl (fun acc v => acc + Float.exp (v - top)) 0)
      loss := loss + (logSum - logits.getD (r * classes + label r) default)
      if predicted r == label r then correct := correct + 1
    let testCorrect :=
      testNodes.foldl (fun acc r => if predicted r == label r then acc + 1 else acc) 0
    pure (loss / 500, 100 * correct.toFloat / 500, 100 * testCorrect.toFloat / 1000)
  let sample : Sample.Supervised Float [nodes, features] [nodes, classes] := { input, target }
  let mut bestAcc := 0.0
  let mut bestLoss := Float.inf
  let mut waited := 0
  let mut earlyTest := 0.0
  let mut earlyEpoch := 0
  let mut epochs := 0
  let budget := min flags.maxEpochs (flags.protocol.steps?.getD flags.maxEpochs)
  for epoch in [0:budget] do
    let _ ← metrics.update epoch (session.step sample (loss := true))
    epochs := epoch + 1
    let (valLoss, valAcc, testAcc) ← evaluate
    metrics.eval (epoch + 1) [("val_loss", valLoss), ("val_accuracy", valAcc),
      ("test_accuracy", testAcc)]
    if valAcc ≥ bestAcc || valLoss ≤ bestLoss then
      if valAcc ≥ bestAcc && valLoss ≤ bestLoss then
        earlyTest := testAcc
        earlyEpoch := epoch + 1
      bestAcc := max valAcc bestAcc
      bestLoss := min valLoss bestLoss
      waited := 0
    else
      waited := waited + 1
      if waited == flags.patience then break
  metrics.finish exeName epochs [("accuracy", earlyTest), ("best_epoch", earlyEpoch.toFloat),
    ("best_val_accuracy", bestAcc), ("best_val_loss", bestLoss)]
  IO.println s!"{exeName}: {epochs} epochs, test accuracy {earlyTest}% at epoch {earlyEpoch}"

/-- `bench_gat`. -/
def main (args : List String) : IO UInt32 :=
  CLI.Training.runWithParser exeName args parse
    (fun runtime => s!"{exeName} (device={runtime.device.cliName})") run pure

end TorchLeanExamples.Bench.GAT
