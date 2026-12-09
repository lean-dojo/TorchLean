/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Verification.PINN.Architecture
public import TorchLeanExamples.Verification.PINN.PyTorch.Load

/-!
# PINN PyTorch model

The graph of registered operators of a PyTorch-trained PINN checkpoint.

The verification CLIs run PINNs as graphs of registered operators, and `toGraph` builds the
graph of the checkpoint's layer chain with `IR.Graph.mlp` after converting its weights and biases
to the chosen scalar.
-/

@[expose] public section

namespace TorchLeanExamples.Verification.PINN.PyTorch.Load.Checkpoint
open TorchLean


/--
The graph of registered operators of a loaded checkpoint over an arbitrary scalar `α`, each weight
and bias entry converted by `ofFloat`: `IR.Graph.mlp` of the layers of its chain, with the
checkpoint's activation between consecutive layers.

The same trained parameters thus serve the executable backends (`Float`,
`Binary32`) and, with an appropriate `ofFloat`, proof-level backends.
-/
def toGraph {α : Type} [Storage α] [Context α] (ofFloat : Float → α) (sd : Checkpoint) :
    Except String (IR.Graph × IR.Payload α) :=
  IR.Graph.mlp sd.activation.operator (sd.layers.map ofFloat).layers

end TorchLeanExamples.Verification.PINN.PyTorch.Load.Checkpoint
