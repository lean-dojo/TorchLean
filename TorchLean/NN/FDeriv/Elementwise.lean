/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.FDeriv

/-!
# Elementwise

On Euclidean coordinates, an elementwise (`map`) tensor of vector shape is `Vec.elemwise` of the
same function.

The generic coordinatewise calculus (`Vec.elemwise`, `elemwiseDerivCLM`,
`Vec.hasFDerivAt_elemwise`) lives in `TorchLean.NN.FDeriv`, and
the modules under `TorchLean/NN/Op/Pointwise/` hold the derivative certificates of the pointwise
operators at every shape.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor
open scoped BigOperators

noncomputable section

/-- Vectorizing `Tensor.map f (Tensor.vectorOfVec xV)` gives `Vec.elemwise f xV`. An elementwise
operation's derivative can therefore be proved once on `EuclideanSpace` and transported to every
tensor of vector shape. -/
@[simp] theorem Tensor.vectorToVec_map_vectorOfVec {n : Nat} (f : ℝ → ℝ) (xV : Vec n) :
    vectorToVec (Tensor.map (shape := .dim n .scalar) f (vectorOfVec xV)) =
      Vec.elemwise (n := n) f xV := by
  rw [vectorToVec_map]
  ext i
  simp [Vec.elemwise]

end
end TorchLean
