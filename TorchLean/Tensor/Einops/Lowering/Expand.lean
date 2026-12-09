/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Semantics.Transform.RearrangeExpand -- shake: keep
public import TorchLean.Tensor.Einops.Semantics.Transform.Reduction -- shake: keep

/-!
# Fused lowering for expand

A checked expand is executed by one row-major output fill. For each output
flat index, the checked axis projection computes the corresponding input
coordinate after forgetting every introduced axis. The kernel then reads that
entry from the input tensor's storage.

The kernel allocates no singleton reshape, broadcast tensor, or permutation tensor. Its
correctness theorem compares the flat-index kernel with the independent coordinate denotation
for every scalar type, rank, and checked expand pattern.
-/

@[expose] public section

namespace TorchLean.Einops

universe u

namespace Lowering

/--
Expand a tensor by filling one native output buffer from the certified
output-to-input coordinate map.
-/
def expand {α : Type u} [Storage α]
    (checked : Transform .expand)
    (inputTensor : checked.InputTensor α) : checked.OutputTensor α :=
  Tensor.ofFlatFn fun outputFlatIndex =>
    inputTensor <|
      checked.inputOfOutput
        checked.input_subset_of_expand
        (Shape.Coord.unlinearize outputFlatIndex)

/--
The fused row-major expand kernel equals the independent coordinate
denotation.
-/
@[grind =, einops =, einops_simps] theorem expand_eq_denoteExpand {α : Type u}
    [Storage α]
    (checked : Transform .expand)
    (inputTensor : checked.InputTensor α) :
    expand checked inputTensor =
      Semantics.denoteExpand checked inputTensor := by
  ext outputCoordinate
  simp [expand, Semantics.denoteExpand_apply]

end Lowering

end TorchLean.Einops
