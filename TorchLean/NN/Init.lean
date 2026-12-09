/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Init.Scheme
public import TorchLean.NN.ScalarTrainer.ParamList

/-!
# Initialization plans

The initial state of a model is one shape-indexed plan, a seeded scheme or a supplied tensor for
each parameter and buffer (`Init.Plan`). Its `Float` tensors are `Init.Plan.value`, and
`ParamList.ofPlan` allocates the parameters on every runtime from that one value: the host holds
its cast, and a CUDA run of binary32 or binary64 fills `zeros` and `ones` on the device and
uploads every other value when the device first uses it, each entry rounded once to the dtype.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)
open TorchLean.Shape (size)


namespace TorchLean

open TorchLean.Tensor

/-! ## Initializers -/

namespace Init

/--
The initializer of one parameter or buffer of shape `s`: a seeded scheme or a supplied tensor. Its
`value` is the `Float` tensor the slot starts from, and every runtime allocates the slot from it
(`Source.toParam`): the host holds the cast of `value`, and a CUDA run of binary32 or binary64
uploads `value` when the device first uses it, or fills the buffer on the device for `zeros` and
`ones`.

The design mirrors the storage-first APIs used by mainstream runtimes:

- PyTorch exposes in-place initializers such as `torch.nn.init.uniform_`,
  `torch.nn.init.xavier_uniform_`, and `torch.nn.init.kaiming_uniform_` for already-allocated
  tensors: `https://pytorch.org/docs/stable/nn.init.html`.
- PyTorch's meta-device / `to_empty` path separates "module structure exists" from "real storage is
  materialized", after which users initialize the parameters themselves:
  `https://docs.pytorch.org/docs/main/meta.html`.
-/
inductive Source (s : Shape) where
  /-- Flat index `i` holds the `Float` `TorchLean.Init.sampleAt sch seed i`, as
  `TorchLean.Init.tensor (α := Float) sch seed` stores it. PyTorch analogues:
  `torch.nn.init.zeros_`, `ones_`, `uniform_`, `normal_`, `xavier_uniform_`,
  `kaiming_uniform_`. -/
  | scheme (sch : Init.Scheme) (seed : Nat := 0)
  /-- A supplied tensor, such as an imported checkpoint or a generated table. -/
  | tensor (value : Tensor Float s)

/-- Validate one initializer before it allocates parameter storage: the domain of a scheme. -/
def Source.validate {s : Shape} : Source s → Except String Unit
  | .scheme sch _ => sch.validate
  | .tensor _ => pure ()

/-- The `Float` tensor an initializer denotes: the samples of a scheme, or the supplied tensor. -/
def Source.value {s : Shape} : Source s → Tensor Float s
  | .scheme sch seed => Init.tensor sch seed
  | .tensor value => value

/-- One initializer for each parameter shape, in order: the initial state of a model. Its `Float`
tensors are `Plan.value`, and `ParamList.ofPlan` allocates it on every runtime. -/
abbrev Plan : List Shape → Type := Pack Source

namespace Plan

/-- Validate every initializer before applying the plan. -/
def validate : {ss : List Shape} → Plan ss → Except String Unit
  | .nil, .nil => pure ()
  | .cons _ shapes, .cons init rest => do
      init.validate
      validate (ss := shapes) rest

/-- The initial state a plan denotes, as `Float` tensors. -/
def value {ss : List Shape} (plan : Plan ss) : TensorPack Float ss :=
  Pack.map Source.value plan

/-- The plan that starts from the supplied tensors. -/
def ofTensors {ss : List Shape} (values : TensorPack Float ss) : Plan ss :=
  Pack.map Source.tensor values

@[simp] theorem value_ofTensors {ss : List Shape} (values : TensorPack Float ss) :
    (ofTensors values).value = values := by
  induction values with
  | nil => rfl
  | cons x _ ih => exact congrArg (Pack.cons x) ih

/-- The plan of a concatenation denotes the concatenation of the two plans' values. -/
theorem value_append {ss ts : List Shape} (xs : Plan ss) (ys : Plan ts) :
    value (Pack.append xs ys) = xs.value.append ys.value := by
  induction xs with
  | nil => rfl
  | cons x _ ih => exact congrArg (Pack.cons x.value) ih

end Plan

/--
Allocate a CUDA buffer of dtype `dtype` filled on the device with `0` or `1`, the value of
`.scheme .zeros` or `.scheme .ones`, or `none` for any other initializer.
-/
def Source.cudaFill? {s : Shape} (init : Source s)
    (dtype : LibTorch.DType) : IO (Option LibTorch.Buffer) := do
  let some n := Bytes.toUInt32? (Shape.size s)
    | throw <| IO.userError
        s!"torch.init: tensor too large for CUDA buffer API ({Shape.size s} elements)"
  match init with
  | .scheme .zeros _ => some <$> LibTorch.Buffer.zerosIO n dtype
  | .scheme .ones _ => some <$> LibTorch.Buffer.fullIO n 1.0 dtype
  | _ => pure none

/--
Allocate one parameter that holds `Tensor.map cast init.value`, with `cast` the supplied `cast?` or
`ofFloat`.

The host holds that tensor, with one exception: a trainable parameter in a CUDA run, with no
`cast?` and a scalar whose transfer supports deferred initialization
(`TensorTransfer.deferredInitial`: binary32 and binary64), starts on the device. `zeros` and
`ones` are filled there, and any other value stays unconverted (`Param.createDeferred`) until the
device first uses it, when its binary64 entries are uploaded and each is rounded once to the dtype,
as `ofFloat` rounds it, or until the host reads it. No host copy of such a model's weights is
built. Before a fill on the device the runtime is validated as `Session.create` validates it
(`Session.Config.validateForSession`), so a run with no usable device fails with the error that
creating the session would raise. Such a scalar has a native transfer, for which
`Session.Config.forScalar` returns the options unchanged, so both checks validate the same options.
A state tensor that is not trainable, a frozen parameter or a buffer such as a normalization's
running statistics, is converted on the host, so that buffer updates read its current host copy.
-/
def Source.toParam {α : Type} [Storage α] [FromFloat α] [TensorTransfer α] {s : Shape}
    (init : Source s) (requiresGrad : Bool) (runtime : Session.Config)
    (cast? : Option (Float → α) := none) : IO (Param α s) := do
  if requiresGrad && cast?.isNone && runtime.isCUDA &&
      TensorTransfer.deferredInitial (α := α) then
    if init matches .scheme .zeros _ | .scheme .ones _ then
      runtime.validateForSession (TensorTransfer.dtype? (α := α))
    match ← init.cudaFill? (← TensorTransfer.dtype (α := α)) with
    | some buffer =>
        let parameter ← Param.createDeferred (α := α) none
        Param.setCUDAValue parameter { shape := s, buffer }
        pure parameter
    | none => Param.createDeferred (some init.value)
  else
    Param.create (Tensor.map (cast?.getD (ofFloat (α := α))) init.value)
      (requiresGrad := requiresGrad)

end Init

/--
Allocate parameters from an initialization plan and the roles of the state tensors
(`ParamList.ofPack`): each holds `Tensor.map cast` of its initializer's value, with `cast` the
supplied `cast?` or `ofFloat`, allocated on `runtime` by `Init.Source.toParam`, trainable exactly
when its role is. The complete plan is validated before any parameter is allocated, and the
runtime before each fill on the device, so that a plan that fills nothing there, such as an empty
or a frozen plan or one with a supplied `cast?`, needs no CUDA runtime.
-/
def ParamList.ofPlan {α : Type} [Storage α] [FromFloat α] [TensorTransfer α] {ss : List Shape}
    (plan : Init.Plan ss) (roles : StateRoles ss := .all .trainable)
    (runtime : Session.Config := {}) (cast? : Option (Float → α) := none) :
    IO (ParamList α ss) := do
  IO.ofExcept plan.validate
  ParamList.ofPack plan roles (make := fun init flag => init.toParam flag runtime cast?)

end TorchLean
