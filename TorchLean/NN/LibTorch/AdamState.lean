/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Buffer
public import TorchLean.Tensor.Elementwise
public import TorchLean.Tensor.HalfPrecision

/-!
# CUDA Adam state

The moments, step counts and bias-correction powers that CUDA Adam and AdamW keep on the device,
by parameter slot, and the configuration they were made under. The eager trainer records
parameter leaves before input leaves on every step, so a leaf's tape identifier is its stable
zero-based parameter slot. Checkpoints of this state are blocks
(`Session.OptimizerState.blocks`). The moments are LibTorch buffers, so the state belongs to the
LibTorch adapter; the sessions' optimizer front end (`TorchLean.NN.Session.Optimizer`) runs the
steps on it.
-/

@[expose] public section

namespace TorchLean

open FloatLib.Floats.Native (Half BFloat16)

namespace Session

/-- Device-side Adam moment buffers, step counter and bias-correction powers for one parameter
leaf. -/
structure CUDAAdamParamState where
  /-- First moment buffer. -/
  firstMoment : LibTorch.Buffer
  /-- Second moment buffer. -/
  secondMoment : LibTorch.Buffer
  /-- Adam step counter for this parameter. -/
  stepCount : Nat
  /-- `beta1 ^ t` by the recurrence of `npowRec`, rounded in the parameter dtype. -/
  firstPower : Float
  /-- `beta2 ^ t` by the recurrence of `npowRec`, rounded in the parameter dtype. -/
  secondPower : Float

/-- Adam moment state keyed by the eager trainer's parameter-leaf slot. -/
abbrev CUDAAdamState := Std.HashMap Nat CUDAAdamParamState

/-- The update rule associated with a CUDA Adam-family state. -/
inductive CUDAAdamKind where
  | adam
  | adamW
  deriving BEq, Repr

/-- Hyperparameters that determine the meaning of retained Adam-family moments. -/
structure CUDAAdamConfig where
  /-- Dtype in which the kernel stores and updates the parameters and moments. The coefficient
  fields are host `Float` values for every dtype. -/
  dtype : LibTorch.DType := .float32
  /-- Whether the update rule is Adam or AdamW. -/
  kind : CUDAAdamKind
  /-- Decay rate of the first-moment estimate. -/
  beta1 : Float
  /-- Decay rate of the second-moment estimate. -/
  beta2 : Float
  /-- Term added to the denominator of the update. -/
  eps : Float
  /-- Weight-decay coefficient of AdamW, which `validate` requires to be zero for Adam. -/
  weightDecay : Float

/-- Human-readable name used in checkpoint diagnostics. -/
def CUDAAdamConfig.checkpointName : String :=
  "CUDA Adam checkpoint"

namespace CUDAAdamConfig

/-- Compare configurations by exact floating-point bit pattern. -/
def isBitwiseEqual (left right : CUDAAdamConfig) : Bool :=
  left.dtype == right.dtype && left.kind == right.kind &&
    left.beta1.toBits == right.beta1.toBits &&
    left.beta2.toBits == right.beta2.toBits &&
    left.eps.toBits == right.eps.toBits &&
    left.weightDecay.toBits == right.weightDecay.toBits

/-- `power * beta` rounded in the parameter dtype, one step of the recurrence of `npowRec`: both
factors are rounded to the dtype first, as a host optimizer on that scalar holds them. Binary64 and
encoded parameters keep the binary64 product. -/
def nextPower (config : CUDAAdamConfig) (beta power : Float) : Float :=
  match config.dtype with
  | .float32 => (power.toFloat32 * beta.toFloat32).toFloat
  | .float16 => (Half.ofFloat power * Half.ofFloat beta).toFloat
  | .bfloat16 => (BFloat16.ofFloat power * BFloat16.ofFloat beta).toFloat
  | .float64 | .encoded => power * beta

/-- The bias-correction denominator `1 - power`, rounded in the parameter dtype as `nextPower`
rounds. -/
def correctionDenominator (config : CUDAAdamConfig) (power : Float) : Float :=
  match config.dtype with
  | .float32 => (1 - power.toFloat32).toFloat
  | .float16 => (1 - Half.ofFloat power).toFloat
  | .bfloat16 => (1 - BFloat16.ofFloat power).toFloat
  | .float64 | .encoded => 1 - power

/-- `step` applications of `nextPower` to `1`, stopping at the first power that `nextPower`
returns unchanged, since each later step returns it again. -/
def power (config : CUDAAdamConfig) (beta : Float) (step : Nat) : Float := Id.run do
  let mut current := 1
  for _ in [0:step] do
    let next := config.nextPower beta current
    if next.toBits == current.toBits then break
    current := next
  return current

/--
Reject invalid Adam-family hyperparameters before updating or restoring device state.

`beta1` and `beta2` must be finite and lie in `[0, 1)`. `eps` must be finite and positive after
conversion to the parameter dtype, as in the native kernel. Adam needs zero weight decay and AdamW
a finite nonnegative one. The encoded dtype is rejected, since configured formats need typed
optimizer state.
-/
def validate (config : CUDAAdamConfig) : Except String Unit := do
  if config.dtype == .encoded then
    throw s!"{CUDAAdamConfig.checkpointName}: configured formats require typed optimizer state"
  Context.requireWithin s!"{CUDAAdamConfig.checkpointName}: `beta1`" (some 0) none config.beta1
  Context.requireWithin s!"{CUDAAdamConfig.checkpointName}: `beta1`" none (some 1)
      config.beta1 (closed := false)
  Context.requireWithin s!"{CUDAAdamConfig.checkpointName}: `beta2`" (some 0) none config.beta2
  Context.requireWithin s!"{CUDAAdamConfig.checkpointName}: `beta2`" none (some 1)
      config.beta2 (closed := false)
  let effectiveEpsilon := config.dtype.round config.eps
  Context.requireWithin
      s!"{CUDAAdamConfig.checkpointName}: `eps` after conversion to {repr config.dtype}"
    (some 0) none effectiveEpsilon (closed := false)
  match config.kind with
  | .adam =>
      unless config.weightDecay == 0.0 do
        throw s!"{CUDAAdamConfig.checkpointName}: Adam checkpoints must have zero weight decay"
  | .adamW =>
      Context.requireWithin s!"{CUDAAdamConfig.checkpointName}: AdamW weight decay" (some 0) none
        config.weightDecay

end CUDAAdamConfig

end Session

namespace Session

/-- Release every device buffer owned by an Adam state map. -/
def releaseAdam (state : CUDAAdamState) : IO Unit := do
  for (_, entry) in state.toList do
    LibTorch.Buffer.release entry.firstMoment
    LibTorch.Buffer.release entry.secondMoment

/--
Bind an in-memory moment map to one optimizer configuration.

The first call validates and stores `expected`. A later call fails unless `expected` has the same
dtype, kind and coefficient bits (`CUDAAdamConfig.isBitwiseEqual`), so switching Adam to AdamW or
changing a hyperparameter needs a fresh state.
-/
def bindAdamConfig
    (configRef : IO.Ref (Option CUDAAdamConfig)) (expected : CUDAAdamConfig) : IO Unit := do
  IO.ofExcept expected.validate
  match ← configRef.get with
  | none => configRef.set (some expected)
  | some actual =>
      unless actual.isBitwiseEqual expected do
        throw <| IO.userError
          "torch: CUDA Adam state belongs to a different optimizer configuration"

end Session
end TorchLean
