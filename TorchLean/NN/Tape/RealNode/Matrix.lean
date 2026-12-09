/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Tape.RealNode.Elementwise

/-!
# Matrix tape nodes

The flattened matrix indices. Matrices live on the tape flattened in row-major order, with entry
`(i, j)` of an `m × n` matrix at index `j + n * i` (`val_idxMN`). The proofs run on these flat
vectors, and `toVec_idxMN` connects them to the entries `Tensor.get2 A i j`. The matrix nodes are
operator arms, made into nodes by `Tape.LawfulNode.ofArm`: the product is the `Op.matmul` arm,
the transpose the `Op.permute` arm by `Shape.adjacentSwap`, and the broadcasts and means along an
axis the `Op.broadcast` and `Op.mean` arms.
-/

@[expose] public section

open TorchLean.Shape (size size_cons)

-- In this file simp leaves out `size_cons`. It would rewrite the sizes inside `Fin` types before
-- the `ofFn`, `WithLp.toLp` and cast lemmas match. The proofs that unfold a size name it.
attribute [-simp] TorchLean.Shape.size_cons

namespace TorchLean

open Tensor

noncomputable section

-- `simp` reads the size `Shape.size [n]` of a vector shape, the column count of a flattened `m × n`
-- matrix, as `n`.
attribute [local simp] Shape.size_vector

open scoped BigOperators

-- ---------------------------------------------------------------------------
-- Flattened matrix indices
-- ---------------------------------------------------------------------------

namespace Tape.LawfulNode.Matmul

open scoped BigOperators

/-- Convert `(i,j)` coordinates into a flattened index for an `m×n` matrix vectorization. -/
def idxMN {m n : Nat} (i : Fin m) (j : Fin n) : Fin (Shape.size [m, n]) :=
  let hn : Shape.size [n] = n := Shape.size_vector n
  -- `Shape.size [m, n]` unfolds to `m * Shape.size [n]`, where `finProdFinEquiv` lands.
  finProdFinEquiv (i, Fin.cast hn.symm j)

/-- The flattened index of entry `(i, j)` is `j + n * i`: row-major layout, as in PyTorch. -/
theorem val_idxMN {m n : Nat} (i : Fin m) (j : Fin n) :
    (idxMN (m := m) (n := n) i j).val = j.val + n * i.val := by
  change j.val + Shape.size (Shape.dim n Shape.scalar) * i.val = _
  simp

/-- Every flattened matrix index is `idxMN` of its row and column. -/
theorem idxMN_divNat_modNat {m n : Nat} (ip : Fin (Shape.size [m, n])) :
    idxMN (m := m) (n := n) (ip.divNat (m := m) (n := Shape.size [n]))
      (Fin.cast (Shape.size_vector n)
        (ip.modNat (m := m) (n := Shape.size [n]))) = ip := by
  apply Fin.ext
  change (ip.modNat (m := m) (n := Shape.size [n])).val +
      Shape.size [n] * (ip.divNat (m := m) (n := Shape.size [n])).val = ip.val
  exact Nat.mod_add_div _ _

/-- Coordinate `idxMN i j` of a flattened matrix is its entry `Tensor.get2 A i j`.

Matrix and attention nodes are proved on flat vectors, where Mathlib's calculus lives, and stated
about `Tensor ℝ [m, n]`. With this lemma a proof moves between the two without unfolding the
flattening. -/
theorem toVec_idxMN {m n : Nat} (A : Tensor ℝ [m, n]) (i : Fin m) (j : Fin n) :
    toVec (t := A) (idxMN (m := m) (n := n) i j) = Tensor.get2 A i j := by
  have h1 : 0 < Shape.size Shape.scalar := by simp
  have hrow := toVec_stackLeading_apply (Tensor.unstack A)
    (i, finProdFinEquiv (j, (⟨0, h1⟩ : Fin (Shape.size Shape.scalar))))
  have hcol := toVec_stackLeading_apply (Tensor.unstack (Tensor.unstack A i))
    (j, (⟨0, h1⟩ : Fin (Shape.size Shape.scalar)))
  rw [Tensor.stackLeading_unstack] at hrow hcol
  have hidx :
      (finProdFinEquiv (i, finProdFinEquiv (j, (⟨0, h1⟩ : Fin (Shape.size Shape.scalar)))) :
        Fin (Shape.size [m, n])) = idxMN (m := m) (n := n) i j := by
    apply Fin.ext
    rw [val_idxMN]
    change (0 + Shape.size Shape.scalar * j.val) +
      Shape.size (Shape.dim n Shape.scalar) * i.val = j.val + n * i.val
    simp
  rw [← hidx]
  refine hrow.trans (hcol.trans ?_)
  rw [← Tensor.scalar_item (Tensor.unstack (Tensor.unstack A i) j), toVec_scalar]
  simp only [Tensor.item, Tensor.unstack_apply, Tensor.get2_eq_apply]

end Tape.LawfulNode.Matmul

end

end TorchLean
