/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.Diffusion.NoisePredictor
public import TorchLean.NN.Models.Diffusion.ImageDDIM
public import TorchLean.NN.Models.Diffusion.ForwardProcess

/-!
# Image diffusion API contracts

This equality connects the public training sample to the specification's forward noising. No
real-field identities or tolerances are used. The public schedule reads its coefficients with the
spec's `stateAlphaBar`, and runnable code reverses a schedule with `ImageDDIM.sample` itself, so
neither the coefficient of a step nor the reverse update needs a separate contract.

When the stored table is the `noisyAlphaBars` of a `VPSchedule`, `trainingSample_input_eq_qSample`
says the training input for `step` is the `x_t` of eq. (4) of Ho, Jain and Abbeel (2020) at
`t = step % T + 1`, with time channel `(step % T) / (T - 1)` once `T ≥ 2`. The proof unfolds the
definitions.
-/

@[expose] public section

namespace TorchLean.Diffusion
open TorchLean.Diffusion.ImageDDIM
variable {T : Nat}

/--
If the stored coefficients are `specSchedule.noisyAlphaBars`, the input of the public training
sample is `qSample` at state `schedule.index step + 1` with the image time channel appended.
-/
theorem trainingSample_input_eq_qSample (batchShape : Shape) {d c : Nat}
    (spatial : Tensor Nat [d]) (schedule : Schedule T)
    (specSchedule : VPSchedule Float T)
    (hCoefficients : schedule.alphaBars = specSchedule.noisyAlphaBars)
    (clean epsilon : Tensor Float (sampleShape batchShape c spatial))
    (step : Nat) :
    (Diffusion.trainingSample
      batchShape spatial schedule clean step (noise := epsilon)).input =
      appendTimeChannel batchShape spatial
        (qSample specSchedule clean (schedule.index step).succ epsilon)
        (timeOfIndex (α := Float) (schedule.index step)) := by
  simp only [Diffusion.trainingSample, qSample, Schedule.alphaBar, VPSchedule.alphaBar,
    hCoefficients]

end TorchLean.Diffusion
