/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.Diffusion.ReverseDDPM
public import TorchLeanTest.Harness.Exact

/-!
# The reverse DDPM step in `Float` against an exact step

`run` takes `DDPM.step` at each transition of `run.rootSchedule`, a three-step schedule whose roots
are rational: the betas `16/25`, `896/1521`, `7344/15625` give the alphas `(3/5)²`, `(25/39)²`,
`(91/125)²`, the cumulative coefficients `1`, `(3/5)²`, `(5/13)²`, `(7/25)²` and the noise
coefficients `1 - ᾱ` equal to `0`, `(4/5)²`, `(12/13)²`, `(24/25)²`. The noise predictor
`ε̂(x, t) = t x` depends on the time. The reference is the step written out over `ℚ`, with the shift
`10^-6` of every division and the noise scale `σ = √β̃` rounded once in binary128, and every
comparison is exact, in `ℚ`. The entries differ from one transition to the next, so a step that
reads the schedule at a neighboring index fails the check.

* The step in native `Float` is within `5e-15` of the reference: the mean takes `26u |x|`, with
  `u = 2^-53` (the coefficients carry under `6u` each, the inverse root `5u`, and `1/√α ≤ 5/3`),
  and `σ z` takes `7u`, below `45u` for values below `3`. The `Float` shift differs from `10^-6`
  by its rounding, which moves the step by less than `u`.
* At the first transition `1 - ᾱ_0 = 0`, so `σ = 0`, and the noise drops out bit for bit.
-/

@[expose] public section

namespace TorchLeanTest.Models.Diffusion

open TorchLean
open TorchLean.Diffusion
open TorchLeanTest.Harness.Exact
open FloatLib.Floats (ExecFloat)
open FloatLib.Numerics (MathFunctions)

/-- The binary128 square root of `q`, as a rational. -/
def run.wideSqrt (q : ℚ) : ℚ :=
  (ExecFloat.Binary.toRat? (MathFunctions.sqrt (q : Wide))).getD 0

/-- The vector of the rationals `entries`, each cast once into `α`. -/
def vec {α : Type} [Storage α] [Context α] {n : Nat} (entries : Array ℚ) : Tensor α [n] :=
  Tensor.ofFn fun i => ((entries[i.val]! : ℚ) : α)

/-- The betas of `run.rootSchedule`. -/
def rootBetas : Array ℚ := #[16 / 25, 896 / 1521, 7344 / 15625]

/-- `√α_k` of `run.rootSchedule`. -/
def run.referenceStep.alphaRoots : Array ℚ := #[3 / 5, 25 / 39, 91 / 125]

/-- `ᾱ_t` of `run.rootSchedule`, `t = 0, …, 3`. -/
def run.posteriorVariance.rootAlphaBars : Array ℚ := #[1, 9 / 25, 25 / 169, 49 / 625]

/-- `√(1 - ᾱ_t)` of `run.rootSchedule`. -/
def run.referenceStep.noiseRoots : Array ℚ := #[0, 4 / 5, 12 / 13, 24 / 25]

/-- The three-step schedule whose roots are rational, its betas cast once into `α`. -/
def run.rootSchedule {α : Type} [Storage α] [Context α] : VPSchedule α 3 :=
  { betas := vec rootBetas }

/-- The noise predictor `ε̂(x, t) = t x`. -/
def run.timeModel {α : Type} [Storage α] [Context α] : EpsModel α [3] :=
  ⟨fun x t => Tensor.scale x t⟩

/-- `β̃_k` of `run.rootSchedule` over `ℚ`, with the shift `shift` of `safeDiv`. -/
def run.posteriorVariance (shift : ℚ) (k : Nat) : ℚ :=
  (1 - posteriorVariance.rootAlphaBars[k]!) /
      (1 - posteriorVariance.rootAlphaBars[k + 1]! + shift) * rootBetas[k]!

/-- The reverse step `k + 1 → k` of `run.rootSchedule` over `ℚ` at the prediction `epsHat` and the
noise term `noiseTerm`, with the shift `shift` of `safeDiv`. -/
def run.referenceStep (shift : ℚ) (k : Nat) (x epsHat noiseTerm : Array ℚ) : Array ℚ :=
  let inverse := 1 / (referenceStep.alphaRoots[k]! + shift)
  let coefficient := rootBetas[k]! / (referenceStep.noiseRoots[k + 1]! + shift)
  (Array.range 3).map fun i => (x[i]! - epsHat[i]! * coefficient) * inverse + noiseTerm[i]!

/-- Fail unless every entry of `actual` is finite and within `tolerance` of the same entry of
`exact`. -/
def run.expectClose (label : String) (actual : Array (Option ℚ)) (exact : Array ℚ) (tolerance : ℚ) :
    IO Unit := do
  unless actual.size == exact.size &&
      (actual.zip exact).all fun (value, reference) =>
        value.any fun value => |value - reference| ≤ tolerance do
    throw <| IO.userError s!"{label}: {actual.map (·.map (fun q : ℚ => (q : Float)))}, \
      reference {exact.map fun q : ℚ => (q : Float)}"

/-- `DDPM.step` at every transition of `run.rootSchedule` in `Float` against the step written out
over `ℚ`, and the first transition without noise. -/
def run : IO Unit := do
  let shift : ℚ := 1 / 10 ^ 6
  let x : Array ℚ := #[3 / 4, -1 / 2, 5 / 4]
  let z : Array ℚ := #[1 / 2, 1, -3 / 2]
  for k in List.finRange 3 do
    let tau : ℚ := ((k.val + 1 : Nat) : ℚ) / 3
    let sigma := run.wideSqrt (run.posteriorVariance shift k.val)
    let exact := run.referenceStep shift k.val x (x.map (· * tau)) (z.map (· * sigma))
    let float := (DDPM.step run.rootSchedule run.timeModel k (vec x) (vec z)).toArray
    run.expectClose s!"Float DDPM.step {k}"
      (float.map fun v => ExecFloat.Binary.toRat? (wideOfFloat v))
      exact (5 / 10 ^ 15)
  let noisy := (DDPM.step (α := Float) run.rootSchedule run.timeModel 0 (vec x) (vec z)).toArray
  let silent :=
    (DDPM.step (α := Float) run.rootSchedule run.timeModel 0 (vec x) (Tensor.full [3] 0)).toArray
  unless noisy.map (·.toBits) == silent.map (·.toBits) do
    throw <| IO.userError s!"DDPM.step 0 adds noise: {noisy}, without it {silent}"
  IO.println "  DDPM.step: Float within its bound at every transition, no noise at the first"

end TorchLeanTest.Models.Diffusion
