/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team

  scripts/lake.sh exe torchlean gat
-/

module

public import TorchLean.NN.Models.GAT
public import TorchLean.NN.CLI.Trainer
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Train

/-!
# Graph attention network on Zachary's karate club

`nn.gat` classifies the 34 members of Zachary's karate club by the faction they joined when the
club split, from the 78 friendships between them and nothing else: each node's input is its
one-hot index, as in Kipf and Welling's demonstration on this graph. Only the instructor (node 0,
"Mr. Hi") and the administrator (node 33, "Officer") are labeled. The loss is the cross-entropy
of those two summed (a zero target row contributes nothing), and the run prints how many of the 34
members the trained network assigns to their faction.

The edges and factions are those of `networkx.karate_club_graph()` (its `club` attribute), from
W. W. Zachary, "An Information Flow Model for Conflict and Fission in Small Groups", Journal of
Anthropological Research 33(4), 452-473 (1977).
-/

@[expose] public section

namespace TorchLeanExamples.Models.Graph.GAT
open TorchLean

/-- The members. -/
abbrev nodes : Nat := 34

/-- The 78 friendships `(i, j)`, `i < j`, of `networkx.karate_club_graph()`. -/
def friendships : List (Nat × Nat) :=
  [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8), (0, 10), (0, 11), (0, 12),
    (0, 13), (0, 17), (0, 19), (0, 21), (0, 31), (1, 2), (1, 3), (1, 7), (1, 13), (1, 17),
    (1, 19), (1, 21), (1, 30), (2, 3), (2, 7), (2, 8), (2, 9), (2, 13), (2, 27), (2, 28),
    (2, 32), (3, 7), (3, 12), (3, 13), (4, 6), (4, 10), (5, 6), (5, 10), (5, 16), (6, 16),
    (8, 30), (8, 32), (8, 33), (9, 33), (13, 33), (14, 32), (14, 33), (15, 32), (15, 33),
    (18, 32), (18, 33), (19, 33), (20, 32), (20, 33), (22, 32), (22, 33), (23, 25), (23, 27),
    (23, 29), (23, 32), (23, 33), (24, 25), (24, 27), (24, 31), (25, 31), (26, 29), (26, 33),
    (27, 33), (28, 31), (28, 33), (29, 32), (29, 33), (30, 32), (30, 33), (31, 32), (31, 33),
    (32, 33)]

/-- The friendship graph, each friendship an edge both ways. -/
def adjacency : Tensor Bool [nodes, nodes] :=
  nn.GATConv.adjacency nodes (friendships ++ friendships.map fun (i, j) => (j, i))

/-- The members who followed the instructor, Mr. Hi (faction 0); the others followed the
administrator (faction 1). -/
def mrHi : List Nat := [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 16, 17, 19, 21]

/-- The faction of member `i`. -/
def faction (i : Nat) : Nat := if mrHi.contains i then 0 else 1

/-- The labeled members: the instructor and the administrator. -/
def labeled : List Nat := [0, 33]

/-- The one-hot index of every member. -/
def input : Tensor Float [nodes, nodes] :=
  Tensor.eye nodes

/-- The graph as one sample: the one-hot faction of the labeled members, zero elsewhere. -/
def samples : Array (Sample.Supervised Float [nodes, nodes] [nodes, 2]) :=
  #[{ input
      target := Tensor.ofCoordFn fun (⟨i, _⟩, ⟨k, _⟩, _) =>
        if labeled.contains i && k == faction i then 1 else 0 }]

/-- Eight heads of eight features, ELU, and one head of two class scores, without dropout. -/
def config : nn.GAT.Config := { outChannels := 2 }

/-- The trainer: `nn.gat` with the summed cross-entropy over the class axis. -/
def trainer (runtime : Trainer.RunConfig) : TorchLean.Trainer [nodes, nodes] [nodes, 2] :=
  Trainer.create (nn.gat adjacency config)
    { runtime with objective := .crossEntropy 1 (reduction := .sum) }

/-- Default run settings: Adam at rate `0.01`. -/
def runConfig : Trainer.RunConfig := { optimizer := optim.adam { lr := 0.01 } }

/-- The members whose larger class score is their faction's. -/
def correct (scores : Tensor Float [nodes, 2]) : Nat :=
  (List.finRange nodes).countP fun i =>
    (if Tensor.get2 scores i 1 > Tensor.get2 scores i 0 then 1 else 0) == faction i.val

/-- Train for 100 steps, then print the loss and the members classified correctly. -/
def main (args : List String) : IO Unit := do
  let runtime ← Trainer.RunConfig.parseCommandLine "gat" args runConfig
  let session ← (trainer runtime).open
  let (before, after) ← session.fullBatch samples 100
  let scores ← session.predict input
  IO.println s!"gat (device={runtime.device.cliName}): {nodes} members, {labeled.length} labeled, \
    100 steps, loss {before} -> {after}, {correct scores} of {nodes} members in their faction"

end TorchLeanExamples.Models.Graph.GAT
