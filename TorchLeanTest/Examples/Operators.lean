/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Harness
public import TorchLeanTest.Harness.Exact
public import TorchLeanTest.Harness.Sequence
public import TorchLeanExamples.Models.Operators.ComplexRegression
public import TorchLeanExamples.Models.Operators.FNOBurgers
public import TorchLeanExamples.Models.Operators.PINNPoisson

/-!
# The operator-learning example models

The physics-informed network of `torchlean pinn`, a tanh MLP `1 → 8 → 1` imported from its example,
trains on the Poisson equation `u'' = -2` on `[-1, 1]` with zero boundary values. Its objective
(`PINNPoisson.objective`) is one program that takes the field's second derivative through
`autograd.Model.jetRef`, as operations of the session that runs it. Its reference here,
`hostObjective`, takes the same derivative with the host transforms `autograd.Model.derivative`
and `autograd.Model.derivativeBackward`, over nested dual scalars. At a fixed state the field, its
second derivative and the reference's objective and gradient run in native `Float` against
binary128 and against central differences (`checkPINNDerivatives`); the example's objective and
its gradient on a session match the reference in binary128, and on CUDA in binary64
(`checkPINNObjective`); and the training must bring the field near the exact solution `1 - x²`,
and its first updates on CUDA must match the host's (`checkPINNTraining`).

The complex regression of `torchlean complex_regression` fits `nn.linear 1 1` over complex
scalars, and its native `Float32` SGD iterates must stay near the exact ones, which have a closed
form (`checkComplexFit`). CUDA tensors are real, so it has no device run either.

The Fourier neural operator of `torchlean fno1d_burgers`, imported from its example, lifts a field
on 32 grid points into eight channels and runs one spectral block: it keeps 16 of the 32 Fourier
coefficients of the channels, the eight lowest and the eight highest indices, mixes the channels at
each by a learned complex matrix, adds a pointwise affine map and applies `tanh`, then projects
back. It learns the viscous Burgers operator `u₀ ↦ u(·, 1/4)`, solved here by finite differences,
on eight initial conditions, and must predict four that it never trains on. Its CUDA check
repeats the first `cudaSteps` updates on CUDA, where cuFFT computes the transforms, from the same
initial parameters, against the host run.
-/

@[expose] public section

namespace TorchLeanTest.Examples.Operators

open TorchLean
open TorchLeanTest.Harness (Check expect isClose)
open TorchLeanTest.Harness.Exact (Wide packToWide)
open TorchLeanTest.Harness.Model
open TorchLeanTest.Harness.Sequence
open TorchLeanExamples.Models.Operators

/-! ## PINN -/

/-- The parameter shapes of the PINN field. -/
abbrev pinnShapes : List Shape := nn.Sequential.stateShapes PINNPoisson.model

/-- The state of the derivative checks: seeded weights and biases in `[-1/2, 1/2]`. -/
def pinnState : TensorPack Float pinnShapes := seededPack 0.5 1400 pinnShapes

/-- `u''` at the five collocation points from `autograd.Model.derivative` in `α`, each point
rounded once into `α`. -/
def pinnSecond {α : Type} [Storage α] [Context α] (state : TensorPack α pinnShapes) :
    IO (Array α) :=
  (List.finRange 5).toArray.mapM fun i => do
    let input : Tensor α [1] := PINNPoisson.collocation[i].map fun (q : ℚ) => (q : α)
    let direction : Tensor α [1] := Tensor.full [1] 1
    pure (← autograd.Model.derivative PINNPoisson.model state input [direction, direction])[0]

/-- The central second difference `(u(x + h) - 2 u(x) + u(x - h)) / h²` of the binary128 field at
the five collocation points, computed exactly from the field's values. -/
def pinnSecondDifference (state : TensorPack Wide pinnShapes) (h : ℚ) : Array (Option ℚ) :=
  (List.finRange 5).toArray.map fun i => do
    let x : Wide := ((PINNPoisson.collocation[i])[0] : ℚ)
    let field (t : ℚ) : Option ℚ :=
      (values (evaluate PINNPoisson.model state (Tensor.full [1] (x + (t : Wide)))))[0]!
    pure (((← field h) - 2 * (← field 0) + (← field (-h))) / h ^ 2)

/--
The example's objective and its gradient at `state` through the host transforms, in any scalar:
`Σᵢ rᵢ² / 10 + Σⱼ bⱼ² / 4` over the equation residuals `rᵢ = u''(xᵢ) + 2` at the collocation points
and the boundary values `bⱼ = u(±1)`, one point at a time. Its gradient is
`Σᵢ (rᵢ / 5) ∇rᵢ + Σⱼ (bⱼ / 2) ∇bⱼ`: `derivativeBackward` pulls the cotangent `rᵢ / 5` back through
the second derivative, and `vjp` pulls `bⱼ / 2` back through the field.
-/
def hostObjective {α : Type} [Storage α] [Context α] (state : TensorPack α pinnShapes) :
    IO (α × TensorPack α pinnShapes) := do
  let mut loss : α := 0
  let mut gradient : TensorPack α pinnShapes := .fill 0
  let direction : Tensor α [1] := Tensor.full [1] 1
  for i in List.finRange 5 do
    let input : Tensor α [1] := PINNPoisson.collocation[i].map fun (q : ℚ) => (q : α)
    let second ← autograd.Model.derivative PINNPoisson.model state input [direction, direction]
    let residual := second[0] + 2
    loss := loss + residual * residual / 10
    let (contribution, _) ← autograd.Model.derivativeBackward PINNPoisson.model state input
      [direction, direction] (Tensor.full [1] (residual / 5))
    gradient := gradient.zipWith Tensor.add contribution
  for i in List.finRange 2 do
    let input : Tensor α [1] := PINNPoisson.boundary[i].map fun (q : ℚ) => (q : α)
    let output ← autograd.Model.derivative PINNPoisson.model state input (Tensor.zeros [0, 1])
    let residual := output[0]
    loss := loss + residual * residual / 4
    let (contribution, _) ← autograd.Model.vjp PINNPoisson.model state input
      (Tensor.full [1] (residual / 2))
    gradient := gradient.zipWith Tensor.add contribution
  pure (loss, gradient)

/-- The example's objective and its gradient at `state` on a session of `β` on `device`
(`ScalarTrainer.grad` of `PINNPoisson.objective`). -/
def sessionObjective {β : Type} [Storage β] [Context β] [FromFloat β] [TensorTransfer β]
    (state : TensorPack β pinnShapes) (device : Backend.Device) :
    IO (β × TensorPack β pinnShapes) := do
  let module ← nn.ObjectiveModule.instantiate PINNPoisson.objective
    { backend := .maintained device } β (initialState? := some state)
  let (gradient, loss) ← ScalarTrainer.grad module PINNPoisson.inputs .nil (value := true)
  pure (loss.item, gradient)

/--
The PINN field and its objective at `pinnState` against binary128, every gap relative to
`1 + |reference|`:

- the field by `Harness.Sequence.checkModel` at a seeded point of `[-1, 1]`, within `2⁻⁴⁴` for the
  forward, `2⁻⁴⁰` for the tape gradients and `2⁻⁴⁰` for the central differences at `h = 2⁻²⁴`;
- `u''` from `autograd.Model.derivative` at the five collocation points, in binary128 against the
  central second difference of the binary128 field at `h = 2⁻²⁴` within `2⁻⁵⁰`, and in `Float`
  against binary128 within `2⁻⁴⁴`;
- the objective and its gradient from `hostObjective` in `Float` against binary128,
  within `2⁻⁴⁴` and `2⁻⁴⁰`;
- along a seeded direction in each parameter tensor, the directional derivative of the binary128
  gradient against the central difference of the binary128 objective at `h = 2⁻³⁰`, within `2⁻⁵⁰`.

The field is `u(x) = Σⱼ vⱼ tanh(wⱼ x + bⱼ) + c` over eight hidden units, every parameter at most
`1/2`, and the first five derivatives of `tanh` are below `1`, `0.77`, `2`, `4.1` and `16`. So
`|u''''| ≤ 8 · 2⁻⁵ · 4.1 < 1.1` and the second difference is off by `h² / 12 · |u''''| < 2⁻⁵¹`, and
by the binary128 rounding of the field divided by `h²`, about `2⁻⁶⁰`. The field's third
derivatives along a tensor are below `2³`. The objective `Σᵢ rᵢ² / 10 + Σⱼ bⱼ² / 4` has residuals
`rᵢ` below `3` and boundary values `bⱼ` below `4`, and its third derivative along a direction of
entries at most one is below `2¹⁰`, the largest along the hidden weights. Its central difference is
off by `h² / 6` times that, below `2⁻⁵²`, and by the rounding of the objective divided by `h`, about
`2⁻⁷⁰`. Every `Float` value ends a few dozen correctly rounded or libm operations on values of size
one, and `2⁻⁴⁴` is `512` units of `2⁻⁵³`; the gradients pull back through the field or its second
derivative, chains about twice as long. The two formats round the collocation points apart, which
moves `u''` by less than `2⁻⁵⁴`. A wrong derivative or gradient is off by about its size.
-/
def checkPINNDerivatives : IO Unit := do
  let state := pinnState
  let wideState := packToWide state
  let field ← checkModel (β := Wide) "pinn field" PINNPoisson.model state (seededTensor [1] 1410)
    (seededTensor [1] 1420) (1 / 2 ^ 44) (1 / 2 ^ 40) (1 / 2 ^ 40)
  let wideSecond := (← pinnSecond wideState).map Exact.toRat?
  let secondGap ← assertClose "pinn: u'' in binary128 against the central second difference"
    wideSecond (pinnSecondDifference wideState (1 / 2 ^ 24)) (1 / 2 ^ 50)
  let floatSecondGap ← assertClose "pinn: u'' in Float against binary128"
    ((← pinnSecond state).map Exact.toRat?) wideSecond (1 / 2 ^ 44)
  let (loss, gradient) ← hostObjective state
  let (wideLoss, wideGradient) ← hostObjective wideState
  let lossGap ← assertClose "pinn: the objective in Float against binary128"
    #[Exact.toRat? loss] #[Exact.toRat? wideLoss] (1 / 2 ^ 44)
  let gradientGap ← assertPacksClose "pinn: the objective's gradient in Float against binary128"
    (packValues gradient) (packValues wideGradient) (1 / 2 ^ 40)
  let objective (k : Nat) (t : Wide) : IO ℚ := do
    let (value, _) ← hostObjective (shiftPack k t 0 wideState)
    let some value := Exact.toRat? value
      | throw <| IO.userError "pinn: a binary128 objective is not finite"
    pure value
  let differenceGap ← assertCentralDifferences "pinn: the binary128 objective" pinnShapes
    (packValues wideGradient) objective ((1 / 2 ^ 30 : ℚ) : Wide) (1 / 2 ^ 50)
  IO.println s!"  pinn field: passed ({field.describe})"
  IO.println s!"  pinn u'': passed (central second difference \
    {scientific (asFloat secondGap)}, Float {scientific (asFloat floatSecondGap)})"
  IO.println s!"  pinn objective: passed (Float {scientific (asFloat lossGap)}, gradient \
    {scientific (asFloat gradientGap)}, central differences {scientific (asFloat differenceGap)})"

/--
The example's objective (`PINNPoisson.objective`, its derivative through `jetRef` on a session) and
its gradient at `pinnState` against the host transforms (`hostObjective`): on the CPU session in
binary128 within `2⁻⁹⁰` relative to `1 + |reference|`, and as the CUDA check on CUDA in binary64
within `10⁻¹²`. The two compute `u''` by different rules (`(1 - y²) dx` for `tanh` from the rounded
`y` in the forward rules, the nested dual arithmetic on the host) and sum the objective in
different orders, a few hundred roundings of values of size one, while a wrong derivative or
gradient is off by about its size.
-/
def checkPINNObjective : Check :=
  { name := "PINN objective on a session"
    run := do
      let wide := packToWide pinnState
      let (loss, gradient) ← sessionObjective wide .cpu
      let (hostLoss, hostGradient) ← hostObjective wide
      let lossGap ← assertClose "pinn: the session objective in binary128"
        #[Exact.toRat? loss] #[Exact.toRat? hostLoss] (1 / 2 ^ 90)
      let gradientGap ← assertPacksClose "pinn: the session gradient in binary128"
        (packValues gradient) (packValues hostGradient) (1 / 2 ^ 90)
      IO.println s!"  pinn objective on the CPU session: passed (binary128, objective \
        {scientific (asFloat lossGap)}, gradient {scientific (asFloat gradientGap)})"
      pure [do
        let (loss, gradient) ← sessionObjective pinnState .cuda
        let (hostLoss, hostGradient) ← hostObjective pinnState
        let lossGap ← assertClose "pinn: the CUDA objective in binary64"
          #[Exact.toRat? loss] #[Exact.toRat? hostLoss] (1 / 10 ^ 12)
        let gradientGap ← assertPacksClose "pinn: the CUDA gradient in binary64"
          (packValues gradient) (packValues hostGradient) (1 / 10 ^ 12)
        IO.println s!"  pinn objective on CUDA: passed (binary64, objective \
          {scientific (asFloat lossGap)}, gradient {scientific (asFloat gradientGap)})"] }

/-- The number of updates of the PINN training. -/
def pinnSteps : Nat := 500

/--
The example's `fit` from its initial state, `pinnSteps` updates of SGD at `lr = 0.01` on the CPU.

The initial field is near zero, so `u'' + 2 ≈ 2` and the objective starts near `5 · 4 / 10 = 2`.
The objective must fall below `0.05`, an equation residual of about `0.3` on average, and the
field must lie within `0.1` of `1 - x²` at the seven points `train` prints, which span `[-1, 1]`
and include the boundary and five points between the collocation points.
-/
def trainPINN : IO Unit := do
  let (before, _) ← hostObjective (nn.initialState PINNPoisson.model)
  let state ← PINNPoisson.fit pinnSteps
  let (after, _) ← hostObjective state
  expect s!"pinn: objective {before} -> {after} is not finite" (before.isFinite && after.isFinite)
  expect s!"pinn: objective {before} -> {after} did not halve" (after < before / 2)
  expect s!"pinn: final objective {after} is not below 0.05" (after < 0.05)
  let mut worst : Float := 0
  for x in (#[-1, -0.75, -0.25, 0, 0.25, 0.75, 1] : Array Float) do
    let output : Tensor Float [1] ←
      IO.ofExcept (PINNPoisson.model.functionalCall state (Tensor.full [1] x))
    worst := max worst (Float.abs (output.toArray[0]! - (1 - x * x)))
  expect s!"pinn: the field is {worst} from 1 - x² at a probe point" (worst ≤ 0.1)
  IO.println s!"  pinn: objective {before} -> {after} in {pinnSteps} steps (< 0.05); the field \
    within {worst} of 1 - x² (≤ 0.1)"

/-- The first `cudaSteps` updates of the example's `fit` on CUDA against the same updates on the
CPU, both in binary64: every parameter within `10⁻¹²` relative to `1 + |CPU|`. Each update is the
CPU's up to the rounding of the device's kernels, and SGD at `lr = 0.01` on an objective near `2`
moves the parameters by under `0.1` per update, so twenty updates keep the gap near rounding. -/
def comparePINNTraining : IO Unit := do
  let host ← PINNPoisson.fit cudaSteps
  let device ← PINNPoisson.fit cudaSteps (device := .cuda)
  let gap ← assertPacksClose s!"pinn: {cudaSteps} updates on CUDA" (packValues device)
    (packValues host) (1 / 10 ^ 12)
  IO.println s!"  pinn training on CUDA: passed ({cudaSteps} updates, largest gap \
    {scientific (asFloat gap)})"

/-- The PINN training on the host, with the first updates on CUDA as its CUDA check. -/
def checkPINNTraining : Check :=
  { name := "PINN training", run := do trainPINN; pure [comparePINNTraining] }

/-! ## Complex regression -/

/--
`ComplexRegression.fit` in `Float32` after one, ten and fifty updates from zero, each real
coordinate of the weight and the bias within `300 · 2⁻²⁴` of the exact iterate, relative to
`1 + |iterate|` (`Harness.Sequence.assertClose`).

The objective `(1/8) Σ_z |(w - a) z + (b - c)|²` over `z = 1, i, -1, -i`, with `a = 2 - i` and
`c = 1/2 + 3i/4`, is `(|w - a|² + |b - c|²) / 2`, since the points have modulus one and sum to zero.
Its gradient in the convention of `autograd.Complex`, `∂/∂re + i ∂/∂im`, is `w - a` for the weight
and `b - c` for the bias, so an update at the rate `1/5` multiplies both errors by `4/5`, and from
zero the iterates are `w = a (1 - (4/5)^k)` and `b = c (1 - (4/5)^k)` exactly. An update in
`Float32`, at the rate `0.2` rounded, computes the gradient and the step in under `20` roundings of
values below `3`, an error below `60` units of `2⁻²⁴` in each coordinate, and the next update
multiplies the error it is given by `4/5`, so every iterate is within `5 · 60 = 300` units. A wrong
gradient moves the iterates by about the gradient.
-/
def checkComplexFit : IO Unit := do
  let mut worst : ℚ := 0
  for steps in [1, 10, 50] do
    let state ← ComplexRegression.fit (0.2 : Float32) steps
    let w := ((state.get ⟨0, by decide⟩).reshape [1] (by decide)).getScalar ⟨0, by decide⟩
    let b := (state.get ⟨1, by decide⟩).getScalar ⟨0, by decide⟩
    let r : ℚ := 1 - (4 / 5) ^ steps
    let gap ← assertClose s!"ComplexRegression.fit, {steps} updates in Float32"
      (#[w.re, w.im, b.re, b.im].map fun x => Exact.toRat? x.toFloat)
      (#[2 * r, -r, r / 2, 3 * r / 4].map some) (300 / 2 ^ 24)
    if gap > worst then worst := gap
  IO.println s!"  complex regression: passed (Float32 iterates {scientific (asFloat worst)})"

/-! ## The Fourier neural operator on the Burgers equation -/

/-- The viscous Burgers equation `u_t + (u²/2)_x = ν u_xx` on the periodic unit interval, from
`u0` on its grid to the time `steps * dt`: conservative central differences in space and forward
Euler in time. -/
def burgers (ν dt : Float) (steps : Nat) (u0 : Array Float) : Array Float := Id.run do
  let n := u0.size
  let dx := 1 / n.toFloat
  let mut u := u0
  for _ in [0:steps] do
    u := (Array.range n).map fun j =>
      let left := u[(j + n - 1) % n]!
      let right := u[(j + 1) % n]!
      u[j]! - dt / (2 * dx) * (right * right / 2 - left * left / 2) +
        ν * dt / (dx * dx) * (right - 2 * u[j]! + left)
  pure u

/-- The initial condition `s` on the example's grid: `Σₘ (aₘ cos 2πmx + bₘ sin 2πmx) / m` for
`m = 1, 2, 3`, with the coefficients `seeded (13 s + 1)` halved, in `[-1/2, 1/2]`, so
`|u₀| ≤ 1 + 1/2 + 1/3 = 11/6`. -/
def initialCondition (s : Nat) : Array Float :=
  (Array.range FNOBurgers.gridSize).map fun j =>
    let x := j.toFloat / FNOBurgers.gridSize.toFloat
    (List.range 3).foldl (fun u m =>
      let a : Float := (seeded (13 * s + 1) (2 * m) : Float) / 2
      let b : Float := (seeded (13 * s + 1) (2 * m + 1) : Float) / 2
      let k := (m + 1).toFloat
      let angle := 2 * 3.141592653589793 * k * x
      u + (a * Float.cos angle + b * Float.sin angle) / k) 0

/-- The samples `u₀ ↦ u(·, 1/4)` from the initial conditions `first, …, first + count - 1`, at
`ν = 1/20` and 64 steps of `1/256`. The scheme is stable there: the diffusion number `ν dt / dx²`
is `0.2`, and at `|u| ≤ 11/6` the Courant number `|u| dt / dx` is below `0.25` and the cell
Reynolds number `|u| dx / ν` below `1.25`. -/
def burgersSamples (first count : Nat) :
    Array (Sample.Supervised Float FNOBurgers.inputShape FNOBurgers.output) :=
  (Array.range count).map fun i =>
    let u0 := initialCondition (first + i)
    let u := burgers (1 / 20) (1 / 256) 64 u0
    { input := Tensor.ofFlatFn fun j => u0[j.val]!, target := Tensor.ofFlatFn fun j => u[j.val]! }

/-- The `fno1d_burgers` trainer of the example, Adam at `lr = 0.01` on the mean squared error,
with deterministic algorithms, which on CUDA add each sum along an axis in order
(`LibTorch.Buffer.reduceSumAxis`). -/
def fnoTrainer (device : Backend.Device) :
    TorchLean.Trainer FNOBurgers.inputShape FNOBurgers.output :=
  Trainer.create FNOBurgers.model
    { backend := .maintained device, deterministic := true, optimizer := optim.adam { lr := 0.01 },
      objective := .mse }

/-- The number of updates of the host training, every one on all eight training samples. -/
def fnoSteps : Nat := 100

/-- Train the FNO on the initial conditions `0, …, 7` for `updates` updates, measuring the loss on
`8, …, 11`, which it never trains on, before the first update, after `cudaSteps` updates and after
the last. -/
def trainFNO (device : Backend.Device) (updates : Nat := fnoSteps) :
    IO (Learned (fnoTrainer device)) :=
  trainSession (fnoTrainer device) (burgersSamples 0 8) updates (heldOut := burgersSamples 8 4)

/--
The FNO learns the Burgers operator on the host in 100 updates. About their pointwise means, the
eight training targets have variance `0.0167` and the four held-out ones `0.0074`, and the losses
must fall below their initial values and below a tenth of these, `0.0016` and `0.0007`. The run
reaches `6.4e-4` and `3.2e-4` from `0.031` and `0.018`. The identity map is further off than the
initial model, at `0.039` and `0.031`.

The CUDA check trains on CUDA for `cudaSteps` updates from the same initial parameters. Both run
in binary32. The trainer turns deterministic algorithms on, a setting of the whole process, so the
check does not depend on the checks before it. Its training and held-out losses before the first
update must be within `1e-5` of the host's, relative, and differ by at most `8.7e-8`. After
`cudaSteps` updates its training and held-out losses must be within `1e-3` of the host's, relative,
and differ by `7.1e-5` and `1.1e-4`. With ATen's sums, the default, they differ by `6.1e-3` and
`5.9e-3`. The fields have mean zero, so the gradients of the three biases nearly cancel, to at most
`5.4e-8`. With ATen's sums the two devices' bias gradients differ by up to a few percent, and one
has the other sign, while the weight gradients agree within `2e-5` of the largest entry of their
tensor. Adam divides each step by the root mean square of the gradient, so the devices then move
the biases by different amounts from the first update.
-/
def checkFNO : Check :=
  { name := "fno on the Burgers operator"
    run := do
      let host ← trainFNO .cpu
      expectLearned "fno on the Burgers operator" host fnoSteps 0.0016
      let (before, after) := (host.heldOut[0]!, host.heldOut[2]!)
      expect s!"fno: held-out loss {before} -> {after}, expected below {before} and 0.0007"
        (after < before && after < 0.0007)
      IO.println s!"  fno: held-out loss {before} -> {after} (< 0.0007)"
      pure [do
        let device ← trainFNO .cuda cudaSteps
        for (name, h, d, tolerance) in [("initial", host.before, device.before, 1e-5),
            (s!"after {cudaSteps} updates", host.early, device.early, 1e-3),
            ("initial held-out", host.heldOut[0]!, device.heldOut[0]!, 1e-5),
            (s!"held-out after {cudaSteps} updates", host.heldOut[1]!, device.heldOut[1]!, 1e-3)] do
          expect s!"fno on CUDA: {name} loss {d}, {h} on the host, beyond {tolerance} relative"
            (isClose d h 0 tolerance)
        IO.println s!"  fno on CUDA: loss {device.before} -> {device.early} after {cudaSteps} \
          updates, host {host.before} -> {host.early}, held out {device.heldOut[0]!} -> \
          {device.heldOut[1]!}, host {host.heldOut[0]!} -> {host.heldOut[1]!}"] }

/-- The checks of the operator-learning example models. -/
def checks : List Check :=
  [ .host "PINN derivatives" checkPINNDerivatives
  , checkPINNObjective
  , checkPINNTraining
  , .host "complex regression" checkComplexFit
  , checkFNO ]

end TorchLeanTest.Examples.Operators
