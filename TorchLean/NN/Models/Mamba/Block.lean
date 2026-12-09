/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.StateSpace

/-!
# A compact diagonal Mamba-style block

Mamba replaces quadratic attention with a linear-time selective state-space recurrence.
`Mamba.DiagonalBlock` is the smallest reusable core of that idea for proving scan laws. It
consists of:

- a recurrent diagonal scan (`h ← A ⊙ h + B ⊙ x_state`) through `DiagonalSSM`,
- a sigmoid-gated state readout,
- tokenwise input and output projections, `[out, in]` matrices as in `Linear`.

The full selective recurrence, with a causal depthwise convolution, SiLU, token-dependent
`Delta/B/C` and a gated output projection, is `Mamba.step` and `Mamba.run` in
`TorchLean/NN/Models/Mamba/Recurrence.lean`, which `nn.mamba` runs.

The run of the parameters of a block `m` on an array of tokens is
`m.ssm.projectedRun m.inProj m.outProj (some m.gate)`, S4's run with its readout gated, so
`DiagonalSSM.projectedRun_causal` in `TorchLean/NN/StateSpace/Causality.lean` proves that it
preserves prefixes, from the scan algebra in `TorchLean/NN/StateSpace/Scan.lean`.
No test compares the block with PyTorch.

References:
- Albert Gu and Tri Dao (2024), "Mamba: Linear-Time Sequence Modeling with Selective State
  Spaces", COLM 2024, arXiv:2312.00752.
- Tri Dao and Albert Gu (2024), "Transformers are SSMs: Generalized Models and Efficient
  Algorithms Through Structured State Space Duality" (Mamba-2), ICML 2024, arXiv:2405.21060.
-/

@[expose] public section

namespace TorchLean

open Tensor
open Dynamics

/-- Parameters for a compact diagonal Mamba-style block. -/
structure Mamba.DiagonalBlock (α : Type) [Storage α]
    (inputDim stateDim outputDim : Nat) where
  /-- Input projection into SSM state channels. -/
  inProj : Tensor α [stateDim, inputDim]
  /-- Gate projection. The gate is `sigmoid(gateProj x)`. -/
  gateProj : Tensor α [stateDim, inputDim]
  /-- Output projection from gated state channels. -/
  outProj : Tensor α [outputDim, stateDim]
  /-- Diagonal state-space core. -/
  ssm : DiagonalSSM α stateDim

namespace Mamba.DiagonalBlock

variable {α : Type} [Storage α] [Context α]
variable {inputDim stateDim outputDim : Nat}

/-- Token-dependent sigmoid gate. -/
def gate (m : DiagonalBlock α inputDim stateDim outputDim)
    (x : Tensor α [inputDim]) : Tensor α [stateDim] :=
  Tensor.map Context.sigmoid (Tensor.contract m.gateProj x _ _ [stateDim] .matvec)

end Mamba.DiagonalBlock

end TorchLean
