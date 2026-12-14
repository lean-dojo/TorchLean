/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.Activation
public import TorchLean.Tensor.Layers.RealFFT

/-!
# Native real-transform adjoints

Packed complex coordinates use the ordinary real dot product. If `w[k]` is one at DC/Nyquist
and two at interior frequencies, the adjoints are `R* g = n * irfft(g / w)` and
`I* g = (w / n) * rfft(g)`. Imaginary endpoint coordinates are zero in either adjoint.
The transforms are linear, so their JVPs apply the same forward transform to the tangent.
-/

@[expose] public section

namespace TorchLean.LibTorch

namespace Buffer

/-- Packed weights for a real-transform adjoint, in the dtype and on the device of `gradient`: the
`n / 2 + 1` packed pairs of one row, uploaded once per call, then broadcast to the `batch` rows on
the device (`broadcastTo`), so the host builds `n + 2` numbers whatever the batch. -/
private def realFFTAdjointWeights (batch n : UInt32) (inverse : Bool) (gradient : Buffer) :
    Buffer :=
  let bins := n.toNat / 2 + 1
  let row := ofFloatArray (Id.run do
    let mut values := FloatArray.emptyWithCapacity (2 * bins)
    for frequency in [:bins] do
      let multiplicity := Float.ofNat (RealFFT.binMultiplicity n.toNat frequency)
      let weight := if inverse then multiplicity / Float.ofNat n.toNat
        else 1.0 / multiplicity
      values := values.push weight
      values := values.push (if RealFFT.isEndpoint n.toNat frequency then 0 else weight)
    return values) (Buffer.dtype gradient)
  let row := if device row == device gradient then row else toDevice row (device gradient)
  broadcastTo row #[bins, 2] #[batch.toNat, bins, 2] #[0, 1, 2]

/--
Adjoint of the unnormalized real transform for arbitrary packed cotangents.

The weights compensate for the conjugate pairs inserted by the unnormalized inverse.
-/
@[no_expose] def rfftPackedBackward (gradient : Buffer) (batch n : UInt32) : Buffer :=
  let weights := realFFTAdjointWeights batch n false gradient
  irfftPacked (mul gradient weights) batch n (normalized := false)

/-- Adjoint of the normalized inverse, including exact zero imaginary endpoint gradients. -/
@[no_expose] def irfftPackedBackward (gradient : Buffer) (batch n : UInt32) : Buffer :=
  let transformed := rfftPacked gradient batch n
  let weights := realFFTAdjointWeights batch n true gradient
  mul transformed weights

end Buffer

end TorchLean.LibTorch
