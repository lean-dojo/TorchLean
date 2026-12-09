/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Layer.Activation
public import TorchLean.NN.Layer
public import TorchLean.NN.Functional.Fourier.Transform

/-!
# Fourier Neural Operators over Arbitrary Spatial Rank

`block` is one Fourier layer over any finite collection of spatial axes. The transform is
`nn.functional.fft`, which transforms one axis at a time, so its phase is the sum of the per-axis
phases and it is the tensor-product multidimensional DFT of the grid. Its `path` selects
`Op.rfft` on every axis or products with the dense matrices `RealFFT.forwardMatrix` and
`RealFFT.inverseMatrix`. Real and imaginary parts are
separate tensors, so the model runs over ordinary real scalar backends. The spectral linear map is
applied independently at every retained frequency.

We wrote `block` by hand from Li et al. (2021). Their eq. (2) is the update `v ↦ σ(W v + K v)`,
and eqs. (4) and (5) give `K v = F⁻¹(R · F v)`. As in their discrete case (Section 4), `R` spans
the whole grid, `[spatial.prod, width, width]` here in real and imaginary halves, and only the
corner bands survive the mask. Our bands are one coordinate short of their `Z_kmax`: `modes = 12`
on a 64-point axis keeps coordinates `0..11` and `52..63`, and their set with `k_max,j = 12` also
keeps `12`. A few choices are ours. The skip `W` carries a bias, and `W` has the `[out, in]`
layout of `nn.Layer.linear`. They impose conjugate symmetry on `R`, and we keep the real part of
the inverse transform. The default activation is `tanh`, where their experiments use ReLU with
batch normalization (Section 5). No theorem or torch test covers the block.

Reference: Zongyi Li et al. (2021), *Fourier Neural Operator for Parametric Partial Differential
Equations*, ICLR 2021, arXiv:2010.08895, eqs. (2), (4) and (5), Sections 4 and 5.
-/

@[expose] public section

open TorchLean.Shape (size)

namespace TorchLean.FNO

open TorchLean.Tensor
open Ops
open nn (Layer)

/-- Tensor shape `spatial... × channels`. -/
abbrev fieldShape {d : Nat} (spatial : Tensor Nat [d]) (channels : Nat) : Shape :=
  spatial.to Shape ++ [channels]

/-- Matrix view that flattens the spatial axes and preserves the channel axis. -/
abbrev flatFieldShape {d : Nat} (spatial : Tensor Nat [d]) (channels : Nat) : Shape :=
  [spatial.prod, channels]

/-- A field and its matrix view `flatFieldShape` have the same number of entries. -/
theorem size_fieldShape {d : Nat} (spatial : Tensor Nat [d]) (channels : Nat) :
    Shape.size (fieldShape spatial channels) = Shape.size (flatFieldShape spatial channels) := by
  show Shape.size (spatial.to Shape ++ [channels]) = Shape.size [spatial.prod, channels]
  -- The spatial vector reads out as a shape whose size is its product.
  rw [Shape.size_append_singleton, Tensor.size_to_shape]
  simp

/-- Learned frequency-wise channel maps, one `channels × channels` matrix per grid frequency. -/
abbrev spectralWeightShape {d : Nat} (spatial : Tensor Nat [d]) (channels : Nat) :
    Shape :=
  [spatial.prod, channels, channels]

/-- Whether one coordinate lies in the retained low- or high-frequency bands. -/
def isRetainedCoordinate (extent modes coordinate : Nat) : Bool :=
  coordinate < modes || extent - modes ≤ coordinate

/--
Test membership in the rectangular frequency set selected by `modes`.

The flat index is decoded in the outermost-first row-major order that tensors use.
-/
def isRetainedFrequency : Shape → Shape → Nat → Bool
  | .nil, .nil, _ => true
  | .cons extent extents, .cons modes remainingModes, flat =>
      let stride := extents.prod
      let coordinate := if stride = 0 then 0 else flat / stride
      let remainder := if stride = 0 then 0 else flat % stride
      isRetainedCoordinate extent modes coordinate &&
          isRetainedFrequency extents remainingModes remainder
  | _, _, _ => false

/-- Pointwise mask for the retained multidimensional Fourier modes. -/
def frequencyMask {α : Type} [Storage α] [Context α] {d channels : Nat}
    (spatial modes : Tensor Nat [d]) : Tensor α (flatFieldShape spatial channels) :=
  Tensor.stackLeading (fun frequency =>
    Tensor.stackLeading (fun _ =>
      Tensor.scalar
        (if isRetainedFrequency (spatial.to Shape) (modes.to Shape) frequency.val then 1
        else 0)))

/--
One multidimensional FNO block.

The first `d` axes are transformed. A learned channel map is applied at every retained frequency,
the discarded frequencies are multiplied by a zero mask, and the skip `W x + b` is added after
the inverse transform at every grid point, one `Op.linear` with the weight `W : [width, width]` and
the bias `b : [width]` in the ports of `nn.Layer.linear`. The mask zeroes finite values, and a NaN
or infinite coefficient times `0` gives NaN. `path` is the schedule of both `nn.functional.fft`
calls.
-/
def block {d : Nat} (spatial modes : Tensor Nat [d]) (width : Nat)
    (activation : Activation.Kind := .tanh)
    (spectralRealSeed spectralImagSeed skipWeightSeed : Nat := 0)
    (path : nn.functional.SpectralPath := .automatic) :
    Layer (fieldShape spatial width) (fieldShape spatial width) :=
  let grid := spatial.prod
  let field : Shape := fieldShape spatial width
  let flat : Shape := flatFieldShape spatial width
  let spectralShape : Shape := spectralWeightShape spatial width
  let skipShape : Shape := [width, width]
  let biasShape : Shape := [width]
  { kind := "FNOBlock"
    stateShapes := [spectralShape, spectralShape, skipShape, biasShape]
    init := .cons (.scheme (.uniform (-0.05) 0.05) spectralRealSeed) <|
      .cons (.scheme (.uniform (-0.05) 0.05) spectralImagSeed) <|
      .cons (.scheme (.uniform (-0.05) 0.05) skipWeightSeed) <| .cons (.scheme .zeros) .nil
    validateConfig := do
      if grid = 0 then
        throw "FNO: spatial grid must contain at least one point"
      if width = 0 then
        throw "FNO: width must be positive"
      activation.validate
    forward := fun _ {α} _ _ => fun {m} _ _ => fun spectralReal spectralImag skip bias x =>
      (show m (Ref (m := m) (α := α) field) from do
        let xMatrix ← Ops.apply (m := m) (α := α)
          (.reshape (size_fieldShape spatial width)) (x, ())
        have grid_eq : grid = (spatial.to Shape).prod := Tensor.prod_eq_to_list_prod spatial
        -- The DFT of each channel over the grid. An empty grid, which `validateConfig` rejects,
        -- has no entries, so its field stands for both empty transforms.
        let (xReal, xImag) ← if positive : 0 < grid then do
          let zero ← Ops.const (Tensor.zeros (α := α) flat)
          let transformed ← nn.functional.fft (α := α) (m := m) (channels := width)
            (spatial.to Shape) (by simpa only [← grid_eq] using positive)
            (by simpa only [← grid_eq] using xMatrix) (by simpa only [← grid_eq] using zero)
            (path := path)
          pure (by simpa only [← grid_eq] using transformed)
        else pure (xMatrix, xMatrix)
        -- At each frequency, the complex product of the `[1, width]` row with the
        -- `[width, width]` weight: `(a + ib)(c + id) = (ac - bd) + i(ad + bc)`.
        let xRealBatched ← Ops.apply
            (.reshape (s := [grid, width]) (t := [grid, 1, width]) (by simp))
            (xReal, ())
        let xImagBatched ← Ops.apply
            (.reshape (s := [grid, width]) (t := [grid, 1, width]) (by simp))
            (xImag, ())
        let realReal ← Ops.apply (m := m) (α := α)
            (.matmul (batchA := [grid]) (batchB := [grid]) (batch := [grid]) (m := 1) (n := width)
              (p := width) false false (fun h => nomatch h) (fun h => nomatch h)
              Shape.BroadcastTo.proof Shape.BroadcastTo.proof) (xRealBatched, spectralReal, ())
        let imagImag ← Ops.apply (m := m) (α := α)
            (.matmul (batchA := [grid]) (batchB := [grid]) (batch := [grid]) (m := 1) (n := width)
              (p := width) false false (fun h => nomatch h) (fun h => nomatch h)
              Shape.BroadcastTo.proof Shape.BroadcastTo.proof) (xImagBatched, spectralImag, ())
        let realImag ← Ops.apply (m := m) (α := α)
            (.matmul (batchA := [grid]) (batchB := [grid]) (batch := [grid]) (m := 1) (n := width)
              (p := width) false false (fun h => nomatch h) (fun h => nomatch h)
              Shape.BroadcastTo.proof Shape.BroadcastTo.proof) (xRealBatched, spectralImag, ())
        let imagReal ← Ops.apply (m := m) (α := α)
            (.matmul (batchA := [grid]) (batchB := [grid]) (batch := [grid]) (m := 1) (n := width)
              (p := width) false false (fun h => nomatch h) (fun h => nomatch h)
              Shape.BroadcastTo.proof Shape.BroadcastTo.proof) (xImagBatched, spectralReal, ())
        let transformedRealBatched ← Ops.apply (m := m) (α := α)
            (.sub (s := [grid, 1, width])) (realReal, imagImag, ())
        let transformedImagBatched ← Ops.apply (m := m) (α := α)
            (.add (s := [grid, 1, width])) (realImag, imagReal, ())
        let transformedReal ← Ops.apply
            (.reshape (t := [grid, width]) (by simp)) (transformedRealBatched, ())
        let transformedImag ← Ops.apply
            (.reshape (t := [grid, width]) (by simp)) (transformedImagBatched, ())
        let mask : Tensor α flat := frequencyMask (channels := width) spatial modes
        let maskRef ← Ops.const (m := m) (α := α) (s := flat) mask
        let retainedReal ← Ops.apply (m := m) (α := α) (.mul (s := flat))
            (transformedReal, maskRef, ())
        let retainedImag ← Ops.apply (m := m) (α := α) (.mul (s := flat))
            (transformedImag, maskRef, ())
        -- The real part of the inverse DFT of the retained frequencies.
        let spectralMatrix ← if positive : 0 < grid then do
          let (realPart, _) ← nn.functional.fft (α := α) (m := m) (channels := width)
            (spatial.to Shape)
            (by simpa only [← grid_eq] using positive)
            (by simpa only [← grid_eq] using retainedReal)
            (by simpa only [← grid_eq] using retainedImag)
            (inverse := true) (path := path)
          pure (by simpa only [← grid_eq] using realPart)
        else pure retainedReal
        let spectralResult ← Ops.apply (m := m) (α := α)
          (.reshape (size_fieldShape spatial width).symm) (spectralMatrix, ())
        -- The skip `skip x + bias` at every grid point.
        let skipBiased ← Ops.apply (m := m) (α := α)
            (.linear (lead := [grid]) (inDim := width) (outDim := width)) (skip, bias, xMatrix, ())
        let skipField ← Ops.apply (m := m) (α := α)
          (.reshape (size_fieldShape spatial width).symm) (skipBiased, ())
        let y ← Ops.apply (m := m) (α := α) (.add (s := field))
            (spectralResult, skipField, ())
        activation.forward (m := m) (α := α) y) }

end TorchLean.FNO
