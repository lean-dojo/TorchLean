/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Layers.Conv
public import TorchLean.Tensor.Conversion
public import TorchLean.Verify.CROWN
public import TorchLean.Tensor.ShapeChange

/-!
# Convolution Bounds

CROWN-IBP bounds for `Op.conv` in PyTorch's layout, at any number of spatial axes, grouped and over
a batch axis: `IBP.conv` propagates a box, rounding outward through `BoundOps`, from a kernel
`(outC, inC / groups, kernel...)` and a bias `(outC)`, at any geometry. Each output entry follows
the fold of `Conv.forwardWith_apply` over the input channels of its group and the kernel cells, and
`CROWN.IBP.conv_sound_forwardWith` proves at a lawful scalar that the box encloses
`Conv.forwardWith` with the left-fold dot product as its entry (`ConvSchedule.leftFold.entry`), that
is `TorchLean.Tensor.convWith` plus the broadcast bias. At a valid geometry that is `Conv.forward`,
the forward value of `Op.conv` (`CROWN.IBP.conv_sound`). The verifier stays deterministic at the
tensor sizes the CROWN operator layer targets.
-/

@[expose] public section

open TorchLean.Shape.Coord (unlinearize)
open TorchLean.Shape (size)

namespace TorchLean.CROWN

open Tensor
open Shape (Coord)

variable {α : Type} [Storage α] [Context α]

/-- Flatten a `Box` to a rank-one box by flattening both endpoints. -/
def Box.flatten {s : Shape} (B : Box α s) : Box α (.dim (Shape.size s) .scalar) :=
  { lo := Tensor.reshape B.lo [_] (Shape.size_vector _).symm,
    hi := Tensor.reshape B.hi [_] (Shape.size_vector _).symm }

/-- Interval propagation for grouped convolution over a batch axis of `N`, in PyTorch's layout,
with kernel `(outC, inC / groups, kernel...)` and bias `(outC)`.

Products, accumulation and the final bias addition round outwards. Each row follows the
channel/kernel fold order of `Conv.forwardWith_apply`. Every weight gets the rule of
`IBP.linear`, the smaller of its two directed products with the endpoints at the lower end and the
larger at the upper end, and `CROWN.IBP.conv_sound_forwardWith` proves the box at a lawful scalar
and any geometry.
-/
def IBP.conv [BoundOps α]
    {N d inC outC : Nat} {kernel stride padding inSpatial : Tensor Nat [d]} (groups : Nat)
    (weight : Tensor α (outC :: inC / groups :: kernel.toArray.toList))
    (bias : Tensor α [outC]) (dilation paddingAfter : Tensor Nat [d])
    (xB : Box α (N :: inC :: inSpatial.toArray.toList)) :
    Box α (N :: outC :: (Conv.outSpatialDilated inSpatial kernel stride dilation padding
      paddingAfter).toArray.toList) :=
  let outSpatial :=
    Conv.outSpatialDilated inSpatial kernel stride dilation padding paddingAfter
  let row := fun (input : Box α (inC :: inSpatial.toArray.toList)) =>
    let endpoint := fun (lower : Bool) =>
      Tensor.stackLeading (fun outChannel =>
        Tensor.ofCoordFn (s := outSpatial.toArray.toList) (fun outCoordinate =>
          let outIdx := Shape.Coord.toList _ outCoordinate
          let total :=
            (List.finRange (inC / groups)).foldl (fun acc localChannel =>
              let inChannel := (outChannel.val / (outC / groups)) * (inC / groups) +
                localChannel.val
              Conv.foldlIndices kernel.toArray.toList acc
                (fun acc kernelIdx =>
                  match Conv.dilatedInputIndex? outIdx kernelIdx stride.toArray.toList
                      dilation.toArray.toList padding.toArray.toList with
                  | none => acc
                  | some inputIdx =>
                      let lo := getAtOrZero input.lo (inChannel :: inputIdx)
                      let hi := getAtOrZero input.hi (inChannel :: inputIdx)
                      let coefficient := getAtOrZero weight
                        (outChannel.val :: localChannel.val :: kernelIdx)
                      let multiply :=
                        if lower then BoundOps.mulDown else BoundOps.mulUp
                      let pLo := multiply coefficient lo
                      let pHi := multiply coefficient hi
                      let bound :=
                        if lower then Context.minimum pLo pHi else Context.maximum pLo pHi
                      if lower then BoundOps.addDown acc bound
                      else BoundOps.addUp acc bound)) 0
          if lower then BoundOps.addDown total (getAtOrZero bias [outChannel.val])
          else BoundOps.addUp total (getAtOrZero bias [outChannel.val])))
    { lo := endpoint true, hi := endpoint false : Box α (outC :: outSpatial.toArray.toList) }
  let rows := fun n : Fin N => row ⟨xB.lo.unstack n, xB.hi.unstack n⟩
  ⟨Tensor.stackLeading fun n => (rows n).lo, Tensor.stackLeading fun n => (rows n).hi⟩

end TorchLean.CROWN
