/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Harness.Model
public import TorchLeanExamples.Models.Vision.CNN

/-!
# The vision example models

The classifier of `torchlean cnn`, imported from its example: a strided `3 × 3` convolution into
four channels, ReLU, `2 × 2` max pooling and a linear head. It learns to tell four tiny images
apart, vertical stripes, horizontal stripes, a checkerboard and a centred square, with Adam on the
one-hot cross-entropy of the example, and must classify all four correctly.

`checks` gives the CUDA check: the same training on CUDA, from the same initial parameters,
against its host run.
-/

@[expose] public section

namespace TorchLeanTest.Examples.Vision

open TorchLean
open TorchLeanTest.Harness (Check)
open TorchLeanTest.Harness.Model
open TorchLeanExamples.Models.Vision

/-- Pixel `(h, w)` of a `size × size` image of class `k`: vertical stripes, horizontal stripes, a
checkerboard, or a centred square half the image wide. -/
def pixel (size k h w : Nat) : Float :=
  match k with
  | 0 => (w % 2).toFloat
  | 1 => (h % 2).toFloat
  | 2 => ((h + w) % 2).toFloat
  | _ => if size / 4 ≤ h ∧ h < size - size / 4 ∧ size / 4 ≤ w ∧ w < size - size / 4 then 1 else 0

/-- Image `k` of the task in a batch of one, `[1, 3, size, size]`, channel `c` scaled by
`(c + 1) / 3`, and the one-hot target of class `k` among ten. -/
def image (size k : Nat) : Sample.Supervised Float [1, 3, size, size] [1, 10] :=
  { input := Tensor.ofFlatFn fun i =>
      let c := i.val / (size * size)
      let h := i.val / size % size
      let w := i.val % size
      (c + 1).toFloat / 3 * pixel size k h w
    target := Tensor.ofFlatFn fun i => if i.val == k then 1 else 0 }

/-- The four images of the task at `size`. -/
def images (size : Nat) : Array (Sample.Supervised Float [1, 3, size, size] [1, 10]) :=
  (Array.range 4).map (image size)

/-- The `cnn` trainer of the example, Adam on the one-hot cross-entropy over classes, on
`device`. -/
def cnnTrainer (device : Backend.Device) :
    TorchLean.Trainer (CNN.modelConfig.inputShape [1]) (CNN.modelConfig.outputShape [1]) :=
  Trainer.create (CNN.model 1)
    { backend := .maintained device
      optimizer := optim.adam { lr := 0.01 }, objective := .crossEntropy 1 }

/-- The number of updates of the training, every one on all four images. -/
def steps : Nat := 100

/-- Train `cnn` on the four `8 × 8` images. -/
def trainCNN (device : Backend.Device) (updates : Nat := steps) :
    IO (Learned (cnnTrainer device)) :=
  trainSession (cnnTrainer device) (images 8) updates

/--
`cnn` learns the four images on the host in 100 updates. The initial cross-entropy is near
`ln 10 ≈ 2.3`, that of a uniform prediction; the threshold `0.1` is a probability above `0.9` for
the right class on average, and every image must be classified correctly.

The CUDA check runs the same training on CUDA, from the same initial parameters, and compares its
losses with the host run's before the first update, after `cudaSteps` updates and after the last,
within `1e-3 · max 1 |host|`: both run in binary32 and differ only in the order of the CUDA
reductions.
-/
def checks : List Check :=
  [ { name := "training"
      run := do
        let cnn ← trainCNN .cpu
        expectLearned "cnn on four images" cnn steps 0.1
        expectClassified "cnn" cnn.session (images 8) 10
        pure [do expectSameRun "cnn" cnn (← trainCNN .cuda) 1e-3] } ]

end TorchLeanTest.Examples.Vision
