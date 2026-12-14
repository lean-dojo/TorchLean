/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Kernels
public import TorchLean.NN.LibTorch.Tape
public import TorchLean.Tensor.Datatype
public import TorchLean.Tensor.Movement.Positions
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Axis moves and scatter positions for the CUDA row kernels

Adjacent swaps that move an axis to the front of a CUDA buffer and back, for the entries of
`TorchLean.LibTorch.OpKernel.ofOp` and the graph executor that read or write whole rows along that
axis, and `scatterBases`, the per-index-entry positions of a scatter read straight from the index
tensor's storage, which `scatterBases_eq` proves equal to `Shape.gatherBases` with no batch pairs.
`gatherBasesFast` is `Shape.gatherBases` with the sum over the axes as a fold
(`gatherBases_eq_gatherBasesFast`), which compiled code runs in its place.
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

namespace Shape

variable {s t : Shape}

/-- The row-major position in `s` that each entry of the index tensor of a scatter (no batch pairs)
names along the axes `dims`: entry `i` is `Σ_j index_i[j] · stride (dims[j])`, read from the index
tensor's storage at flat index `i`, with no coordinate built, one term per indexed axis and the
strides computed once. It is
`gatherBases dims []` of the index tuples (`scatterBases_eq`), the bases of the outer-sum positions
of `GatherValid.linearize_source_outer`. -/
def scatterBases (dims : List (Fin s.rank))
    (indices : Tensor (Port.IndexTuple (dims.map s.extent)) t) : Array Nat :=
  let strides := Array.ofFn fun j : Fin dims.length => s.stride (dims.get j)
  Array.ofFn fun i : Fin (Shape.size t) =>
    let tuple := Port.IndexTuple.toAxisTuple s.extent dims (indices.getFlat i)
    Fin.foldl dims.length
      (fun acc j => acc + (tuple j).val * strides[j.val]'(by simp [strides])) 0

/-- For axes without repeats, `scatterBases` is `gatherBases` with no batch pairs, at every index
tensor and every list of axes. -/
theorem scatterBases_eq (dims : List (Fin s.rank)) (h : dims.Nodup)
    (indices : Tensor (Port.IndexTuple (dims.map s.extent)) t) :
    scatterBases dims indices =
      gatherBases (t := t) dims [] (Tensor.map (Port.IndexTuple.toAxisTuple _ dims) indices) := by
  unfold scatterBases gatherBases
  dsimp only
  congr 1
  funext i
  have hmap : (Tensor.map (Port.IndexTuple.toAxisTuple _ dims) indices).get (Coord.unlinearize i) =
      Port.IndexTuple.toAxisTuple s.extent dims (indices.getFlat i) := by
    rw [Tensor.getFlat_eq_get]
    exact Tensor.map_apply _ _ _
  simp only [gatherBase, hmap]
  generalize Port.IndexTuple.toAxisTuple s.extent dims (indices.getFlat i) = p
  simp only [Array.getElem_ofFn]
  rw [Fin.foldl_eq_finRange_foldl]
  have hfold : ∀ f : Fin dims.length → Nat,
      (List.finRange dims.length).foldl (fun acc j => acc + f j) 0 = ∑ j, f j :=
    fun f => by rw [Fin.sum_univ_def, List.sum_eq_foldl, List.foldl_map]
  rw [hfold]
  have hpart : ∀ a : Fin s.rank, gatherIndexPart dims [] p (Coord.unlinearize i) a * s.stride a =
      if ha : a ∈ dims then (p ⟨dims.idxOf a, List.idxOf_lt_length_iff.mpr ha⟩).val * s.stride a
      else 0 := by
    intro a
    unfold gatherIndexPart
    split <;> simp_all
  have key : ∀ a : Fin s.rank, (∑ j : Fin dims.length,
      if dims.get j = a then (p j).val * s.stride (dims.get j) else 0) =
      gatherIndexPart dims [] p (Coord.unlinearize i) a * s.stride a := by
    intro a
    rw [hpart a]
    split
    · rename_i ha
      have hlt : dims.idxOf a < dims.length := List.idxOf_lt_length_iff.mpr ha
      rw [Finset.sum_eq_single ⟨dims.idxOf a, hlt⟩]
      · rw [ite_eq_left (List.idxOf_get hlt)]
        exact congrArg (fun b => (p ⟨_, hlt⟩).val * s.stride b) (List.idxOf_get hlt)
      · intro j _ hj
        refine ite_eq_right fun hja => hj (Fin.ext ?_)
        subst hja
        exact (List.get_idxOf h j).symm
      · intro hn
        exact absurd (Finset.mem_univ _) hn
    · rename_i ha
      exact Finset.sum_eq_zero fun j _ =>
        ite_eq_right fun hja => absurd (hja ▸ List.get_mem dims j) ha
  calc ∑ j, (p j).val * s.stride (dims.get j)
      = ∑ j, ∑ a : Fin s.rank,
          if dims.get j = a then (p j).val * s.stride (dims.get j) else 0 := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.sum_ite_eq, ite_eq_left (Finset.mem_univ _)]
    _ = ∑ a : Fin s.rank, ∑ j,
          if dims.get j = a then (p j).val * s.stride (dims.get j) else 0 := Finset.sum_comm
    _ = _ := Finset.sum_congr rfl fun a _ => key a

/-- `gatherBases` as compiled code runs it (`gatherBases_eq_gatherBasesFast`): each index entry
read at its flat index, and the sum over the operand's axes a fold, with no finite set, and no
coordinate linearized again, for each index entry. -/
def gatherBasesFast (dims : List (Fin s.rank)) (batchDims : List (Fin s.rank × Fin t.rank))
    (indices : Tensor (Einops.AxisTuple s.extent dims) t) : Array Nat :=
  Array.ofFn fun i : Fin (Shape.size t) =>
    let ct := Coord.unlinearize i
    let p := indices.getFlat i
    Fin.foldl s.rank (fun acc a => acc + gatherIndexPart dims batchDims p ct a * s.stride a) 0

/-- Compiled code runs `gatherBasesFast` in place of `gatherBases`, for every operand and index
shape, list of indexed axes and list of batch pairs: the gathers of every module that imports this
one, the CUDA gather entry (and so the label gather of every cross-entropy on class indices)
among them. -/
@[csimp] theorem gatherBases_eq_gatherBasesFast : @gatherBases = @gatherBasesFast := by
  funext s t dims batchDims indices
  unfold gatherBases gatherBasesFast gatherBase
  congr 1
  funext i
  have hp : indices (Coord.unlinearize i) = indices.getFlat i := by
    change indices.getFlat (Coord.linearize (Coord.unlinearize i)) = indices.getFlat i
    rw [Coord.linearize_unlinearize]
  simp only [hp]
  rw [Fin.foldl_eq_finRange_foldl]
  have hfold : ∀ f : Fin s.rank → Nat,
      (List.finRange s.rank).foldl (fun acc a => acc + f a) 0 = ∑ a, f a :=
    fun f => by rw [Fin.sum_univ_def, List.sum_eq_foldl, List.foldl_map]
  rw [hfold]

end Shape
end TorchLean
