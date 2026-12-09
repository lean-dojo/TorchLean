/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Kernels
public import TorchLean.NN.LibTorch.Tape
public import TorchLean.Tensor.Datatype

/-!
# Axis moves for the CUDA row kernels

Adjacent swaps that move an axis to the front of a CUDA buffer and back, for the entries of
`TorchLean.LibTorch.OpKernel.ofOp` and the graph executor that read or write whole rows along that
axis.
-/

@[expose] public section

namespace TorchLean
namespace LibTorch

open TorchLean.Tensor

namespace Buffer

/-- An adjacent-swap depth as it crosses the CUDA ABI. The swap at depth `d` exchanges axes `d` and
`d + 1` of the buffer, and the Lean shape follows it at `d.toNat`, so both read the one depth. -/
abbrev SwapStep := UInt32

/-- Adjacent swaps that move `axis` to the outermost position. -/
def moveAxisToFrontDepths (axis : Nat) : List Nat :=
  (List.range axis).reverse

/-- The swap steps of `depths` on a buffer of rank `rank`: an error unless each depth has an axis
after it and fits the CUDA ABI. Swaps keep the rank, so the check holds along the whole list. -/
def checkedSwapSteps (rank : Nat) (depths : List Nat) : Result (List SwapStep) :=
  depths.mapM fun depth => do
    unless depth + 1 < rank do
      throw s!"autograd: cuda: an adjacent swap at depth {depth} needs rank {depth + 2}, \
        not {rank}"
    let some depth32 := Bytes.toUInt32? depth | throw SomeBuffer.tooLarge
    pure depth32

/-- Apply adjacent swaps in order, `s` being the buffer's shape before them. -/
def applySwaps (x : Buffer) (s : Shape) : List SwapStep → Buffer
  | [] => x
  | depth :: steps =>
      applySwaps (swapAdjacentAtDepth x s.toArray depth) (s.swapAdjacentAtDepth depth.toNat) steps

end Buffer

end LibTorch
end TorchLean
