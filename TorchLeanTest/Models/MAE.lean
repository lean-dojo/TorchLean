/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Models.Generative.MAE
public import TorchLeanTest.Harness.Exact
public import TorchLeanTest.Harness.Model
public import TorchLeanTest.Harness.Sequence

/-!
# The masked patch reconstructor of `torchlean mae`

`MAE.model` is `nn.maskedPatchReconstructor`: a strided convolution embeds the `2 × 2` patches of a
three-channel `4 × 4` image, learned positions are added, one pre-normalized Transformer block and
a final layer normalization encode the four tokens, and a linear head maps them to the 48 entries
of the reconstruction. `MAE.sample` zeroes the top-left patch of each channel, twelve coordinates,
and `MAE.loss` is the squared error on those coordinates over twelve.

`run.checkWide` takes the model from the seed 0 at the masked first image of `run.checkLearns`, in
native `Float` and in binary128 (`Harness.Exact.Wide`). Every entry of the reconstruction in `Float`
must be within `1e-12 (1 + max |y|)` of the binary128 one, `y` the binary128 reconstruction. Each
entry is computed in a few hundred roundings, through the softmax, `gelu`, the three normalizations
and the head, and the observed error is `2.92e-16` of that scale.

`run.checkLearns` trains the model with the example's objective on sixteen images whose channels are
affine in the pixel coordinates, so that the hidden patch is the extrapolation of the visible ones:
300 full-batch Adam updates at the rate `0.01` in binary64, from the seed 5. The loss must fall
below half of its initial value and below `1e-2`, and on every image the error on the hidden patch
must be below half of the error of the zeros the masked input holds there, as a root mean square.
The run goes from `0.521` to `0.000479`, and the largest relative error is `0.146`.
-/

@[expose] public section

namespace TorchLeanTest.Models.MAE

open TorchLean
open TorchLeanTest.Harness (expect)
open TorchLeanTest.Harness.Exact
open TorchLeanTest.Harness.Model
open TorchLeanTest.Harness.Sequence (scientific)
open TorchLeanExamples.Models.Generative

/-- Whether the flat coordinate `k` of a `3 × 4 × 4` image lies in the top-left `2 × 2` patch of
its channel, which `MAE.sample` hides. -/
def run.checkLearns.isInHiddenPatch (k : Nat) : Bool := k % 16 / 4 < 2 && k % 4 < 2

/-- The value `((37 k + phase) mod 101 - 50) / 128`, in `[-50/128, 50/128]`. -/
def image.patternValue (phase k : Nat) : Float :=
  (((k * 37 + phase) % 101).toFloat - 50) / 128

/-- Image `s`: channel `c` is `a + b (i - 3/2) / (3/2) + d (j - 3/2) / (3/2)` at row `i` and
column `j`, with `a`, `b` and `d` the values of the pattern at `11 s + 3` at `3 c`, `3 c + 1` and
`3 c + 2`. -/
def image (s : Nat) : Tensor Float [1, 3, 4, 4] :=
  Tensor.ofFlatFn fun k =>
    let coefficient (m : Nat) := image.patternValue (11 * s + 3) (3 * (k.val / 16) + m)
    coefficient 0 + coefficient 1 * ((k.val / 4 % 4).toFloat - 1.5) / 1.5 +
      coefficient 2 * ((k.val % 4).toFloat - 1.5) / 1.5

/-- The masked sample of image `s`, with a zero label, which `MAE.sample` does not read. -/
def maeSample (s : Nat) : IO (Sample.Supervised Float MAE.inputShape MAE.outputShape) :=
  IO.ofExcept (MAE.sample { input := image s, target := Tensor.zeros [1, 10] })

/-- The reconstruction check of the module docstring. -/
def run.checkWide : IO Unit := do
  let model := nn.build 0 MAE.model
  let state := nn.Sequential.initState model
  let sample ← maeSample 0
  let native ← readBack "MAE in Float" (← IO.ofExcept (model.functionalCall state sample.input))
  let wide ← readBack "MAE in binary128"
    (← IO.ofExcept (model.functionalCall (packToWide state) (toWide sample.input)))
  let scale : ℚ := 1 + wide.foldl (fun m q => max m |q|) 0
  let error : ℚ := (native.zip wide).foldl (fun m (a, b) => max m |a - b|) 0
  expect s!"MAE: {native.size} entries in Float, {wide.size} in binary128"
    (native.size == 48 && wide.size == 48)
  expect s!"MAE: the Float reconstruction is {floatOfRat error} from binary128's, above \
    {floatOfRat (scale / 10 ^ 12)}" (error ≤ scale / 10 ^ 12)
  IO.println s!"  MAE: Float reconstruction within {scientific (floatOfRat (error / scale))} \
    (1 + max |y|) of binary128"

/-- The example's model from the seed 5 and its objective, with Adam at the rate `0.01` in
binary64. -/
def run.checkLearns.trainer : TorchLean.Trainer MAE.inputShape MAE.outputShape :=
  Trainer.create MAE.model
    { optimizer := optim.adam { lr := 0.01 }, objective := .custom "mae" MAE.loss
      precision := .binary64, seed := 5 }

/-- The training check of the module docstring. -/
def run.checkLearns : IO Unit := do
  let samples ← (Array.range 16).mapM maeSample
  let run ← trainSession checkLearns.trainer samples 300
  expectLearned "MAE on affine images" run 300 1e-2
  let mut worst : Float := 0
  for s in [0:16] do
    let pixels := (image s).toArray
    let reconstruction := (← run.session.predict (← maeSample s).input).toArray
    let hidden (f : Nat → Float) : Float :=
      (List.range 48).foldl (fun total k =>
        if checkLearns.isInHiddenPatch k then total + f k else total) 0
    let error := hidden fun k =>
      let d := reconstruction[k]! - pixels[k]!
      d * d
    let zeroFill := hidden fun k => pixels[k]! * pixels[k]!
    worst := max worst (Float.sqrt (error / zeroFill))
  expect s!"MAE on affine images: a hidden patch is reconstructed with the error {worst} relative \
    to the zeros of the masked input, expected below 0.5" (worst < 0.5)
  IO.println s!"  MAE: largest hidden-patch error relative to the zeros of the masked input \
    {worst}"

/-- The checks of the module docstring. -/
def run : IO Unit := do
  run.checkWide
  run.checkLearns

end TorchLeanTest.Models.MAE
