/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Sample
public import TorchLean.Tensor.Operations

/-!
# Image Batches

Crop channel-first image batches, and write normalized channel-first RGB tensors as dependency-free
PPM files.

`cropTopLeft` keeps the top-left window of every image of a batch by two `Tensor.narrow`s, for any
scalar type, batch, channel count and image size, with the window's fit as proof obligations;
`cropTopLeft?` checks the fit at a dynamic boundary and names the axis that does not fit, and
`cropSample?` crops the images of a supervised sample and leaves its targets unchanged.

A PPM file has finite channel values clamped to [0,1] and rounded to the nearest byte, and a
nonfinite value is rejected before the file is touched.
-/

@[expose] public section

namespace TorchLean.Data.Image

/-- The top-left `height × width` window of every image of a channel-first batch: rows `0` to
`height - 1` and columns `0` to `width - 1` of each channel, by `Tensor.narrow` on axes 2 and 3. -/
def cropTopLeft {α : Type} [Storage α] {batch channels h w : Nat} (height width : Nat)
    (x : Tensor α [batch, channels, h, w]) (heightFits : height ≤ h) (widthFits : width ≤ w) :
    Tensor α [batch, channels, height, width] :=
  let rows : Tensor α [batch, channels, height, w] := by
    simpa using Tensor.narrow x ⟨2, by simp⟩ 0 height (by simpa [Shape.extent] using heightFits)
  Tensor.narrow rows ⟨3, by simp⟩ 0 width (by simpa [Shape.extent] using widthFits)

/-- `cropTopLeft` when the window fits the images, and otherwise an error naming the axis that does
not fit, its window size and its image size. -/
def cropTopLeft? {α : Type} [Storage α] {batch channels h w : Nat} (height width : Nat)
    (x : Tensor α [batch, channels, h, w]) :
    Except String (Tensor α [batch, channels, height, width]) :=
  if heightFits : height ≤ h then
    if widthFits : width ≤ w then
      .ok (cropTopLeft height width x heightFits widthFits)
    else
      .error s!"crop width {width} exceeds image width {w}"
  else
    .error s!"crop height {height} exceeds image height {h}"

/-- The sample with its images cropped by `cropTopLeft?` and its targets unchanged. -/
def cropSample? {α : Type} [Storage α] {batch channels h w : Nat} {τ : Shape}
    (height width : Nat) (sample : Sample.Supervised α [batch, channels, h, w] τ) :
    Except String (Sample.Supervised α [batch, channels, height, width] τ) := do
  pure { input := ← cropTopLeft? height width sample.input, target := sample.target }

/--
Write the first image of the batch (channels 0, 1 and 2) as an ASCII PPM file. An empty batch,
fewer than three channels or an empty spatial dimension raises an error.
-/
def writeFirstPPM {batch c h w : Nat}
    (path : System.FilePath)
    (x : Tensor Float [batch, c, h, w]) : IO Unit := do
  if batch = 0 then
    throw <| IO.userError "RGB PPM export requires a nonempty batch"
  if c < 3 then
    throw <| IO.userError "RGB PPM export requires at least 3 channels"
  if h = 0 || w = 0 then
    throw <| IO.userError "RGB PPM export requires positive image dimensions"
  let clamp01 (v : Float) : Float :=
    if v < 0.0 then 0.0 else if v > 1.0 then 1.0 else v
  -- One correctly rounded product, then C `round` (ties away from zero) to the nearest byte.
  let toByte (v : Float) : UInt8 := (clamp01 v * 255.0).round.toUInt8
  let getPx (channel row column : Nat) : Except String Float :=
    match x.get? [0, channel, row, column] with
    | some value =>
        if value.isFinite then pure value
        else throw "RGB PPM export requires finite channel values"
    | none =>
        throw s!"RGB PPM export encountered invalid coordinate [0,{channel},{row},{column}]"
  let body : Except String String := do
    let mut text := s!"P3\n{w} {h}\n255\n"
    for row in [0:h] do
      for column in [0:w] do
        let red ← getPx 0 row column
        let green ← getPx 1 row column
        let blue ← getPx 2 row column
        text := text ++ s!"{toByte red} {toByte green} {toByte blue}\n"
    pure text
  match body with
  | .error message => throw <| IO.userError message
  | .ok text =>
      if let some parent := path.parent then
        IO.FS.createDirAll parent
      IO.FS.writeFile path text

end TorchLean.Data.Image
