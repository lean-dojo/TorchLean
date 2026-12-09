/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce

/-!
# LibTorch Broadcast Metadata

Broadcast metadata of `Shape` values for the CUDA kernels, which take three runtime arrays:
- `inShape  : Array Nat` (outermost first)
- `outShape : Array Nat` (outermost first)
- `axisMap  : Array Nat` of length `outShape.size`

The `axisMap` encoding matches `csrc/libtorch/torchlean.cpp`:
- `axisMap[j] = 0` marks output axis `j` as an inserted axis.
- `axisMap[j] = inAxis+1` maps output axis `j` to input axis `inAxis` (0-based), and the `+1`
  keeps `0` free for inserted axes.

The native side checks that each input axis appears once, with extent `1` or the extent of its
output axis. `Broadcast.axisMap dims` builds the map of a placement `dims` of the input axes among
the output axes (`Shape.BroadcastDims`), of which right-aligned broadcasting (`cb.dims` of
`cb : Shape.CanBroadcastTo s t`), a vector along one axis and a scalar are instances.
-/

@[expose] public section

open TorchLean.Shape (rank)

namespace TorchLean
namespace LibTorch

namespace Broadcast

/-! ### `axisMap` generation -/

/-- The CUDA `axisMap` of the placement `dims` of the axes of `s` among the axes of `t`: output axis
`dims i` maps to `i + 1`, and an output axis with no axis of `s` placed at it maps to `0`. -/
def axisMap {s t : Shape} (dims : Fin s.rank → Fin t.rank) : Array Nat :=
  (List.finRange s.rank).foldl (fun map i => map.setIfInBounds (dims i).val (i.val + 1))
    (Array.replicate t.rank 0)

/-- CUDA axis map that restores the axis removed by `List.eraseIdx`.

An out-of-range axis gives the identity map, matching `List.eraseIdx`, which leaves the shape
unchanged. Building each entry from its index avoids copying and shifting the suffix at every
level of the shape. -/
def afterSumAxisMap (s : Shape) (axis : Nat) : Array Nat :=
  Array.ofFn fun i : Fin (Shape.rank s) =>
    if i.val < axis then i.val + 1 else if i.val = axis then 0 else i.val

/-- The `(inShape, outShape, axisMap)` arguments of `Buffer.broadcastTo` that broadcast a sum over
`axis` back to `s`. -/
def afterSumArgs (s : Shape) (axis : Nat) : Array Nat × Array Nat × Array Nat :=
  ((s.eraseIdx axis).toArray, s.toArray, afterSumAxisMap s axis)

end Broadcast

end LibTorch
end TorchLean
