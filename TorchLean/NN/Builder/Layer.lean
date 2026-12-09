/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

-- Downstream modules reach the marked imports through this module. Import shaking cannot see
-- those downstream uses, so keep the marked imports.
module -- shake: keep-downstream

public import TorchLean.NN.Module.Execution -- shake: keep
public import TorchLean.NN.Sequential -- shake: keep
public import TorchLean.NN.Init.Scheme -- shake: keep
public import TorchLean.NN.Layer.Activation -- shake: keep
public import TorchLean.NN.Layer.Attention -- shake: keep
public import TorchLean.NN.Layer.ConvPool -- shake: keep
public import TorchLean.NN.Layer.Norm -- shake: keep
public import TorchLean.NN.Layer.Recurrent -- shake: keep

@[expose] public section

namespace TorchLean

/-!
# Layer Construction

The helpers every layer shares, such as `compose`, `initialState`, `Sequential.invalid` and
`Sequential.withValidation`. The model type `nn.Sequential` is declared with the runtime layers in
`TorchLean.NN.Sequential`, and the affine configuration record `Linear.Config` with the affine
layer in `TorchLean.NN.Layer.Recurrent`. The public layer constructors live in
`TorchLean.NN.Builder` and draw their initialization seeds from a deterministic stream.
-/

namespace nn

/--
Initial parameters and buffers converted to the scalar type `α`, which defaults to `Float`.

Model builders store their seeded initial values in `Float` and the conversion maps each one with
`ofFloat`, so a wider `α` gets no extra random digits. For initial values with more precision than
`Float`, build a `TensorPack α` directly and pass it as `initialState?` when instantiating the
model or opening a trainer.
-/
def initialState {σ τ : Shape} (model : Sequential σ τ) (α : Type := Float)
    [TorchLean.Storage α] [FromFloat α] : TensorPack α (Sequential.stateShapes model) :=
  (Sequential.initState model).map
    (fun tensor => TorchLean.Tensor.map (ofFloat (α := α)) tensor)

universe u v

/-!
### Constructor helpers

The layer and model constructors share these helpers. A model never needs to name them.
-/

/--
Placeholder model for a configuration that failed a value-level check. Its `validateConfig` is
`.error message`, so model validation rejects it before state allocation or execution, on the same
error path as every other invalid layer.

Reporting the failure through validation lets pure constructors keep their `Sequential σ τ` type
and compose with valid layers. The forward body returns zeros of the output shape, which supplies
the required result type and nothing more: every execution and lowering path, the pure
`Sequential.functionalCall` included, validates first, so no call returns the zeros; only the total
denotation `Sequential.forwardState` that proofs use computes them.
-/
def Sequential.invalid (input output : Shape) (kind message : String) :
    Sequential input output :=
  Sequential.fromLayer
    { kind
      stateShapes := []
      init := .nil
      validateConfig := .error message
      forward := fun _ {α} _ _ =>
        fun {m} _ _ =>
          fun _input =>
            Ops.const (m := m) (α := α)
              (TorchLean.Tensor.zeros output) }

/--
`model` with the check `check` run before its layers' own checks by `Sequential.validate`. The
layers, their state and the forward pass are `model`'s. A model with no layers gets one stateless
layer that returns its input.
-/
def Sequential.withValidation (check : Except String Unit) :
    {σ τ : Shape} → Sequential σ τ → Sequential σ τ
  | _, _, .id s =>
      Sequential.fromLayer
        { kind := "Validate"
          stateShapes := []
          init := .nil
          validateConfig := check
          forward := fun _ {α} _ _ =>
            fun {m} _ _ => fun x => (pure x : m (Ops.Ref (m := m) (α := α) s)) : Layer s s }
  | _, _, .cons layer rest =>
      .cons { layer with validateConfig := do check; layer.validateConfig } rest

/--
Layer-like types that convert to a `Sequential` model. `Layer` and `Sequential` have instances, so
`nn.compose!` accepts both.
-/
class AsSequential (F : Shape → Shape → Sort u) where
  /-- Convert a layer-like value to a `Sequential` model with the same shapes. -/
  asSequential : {σ τ : Shape} → F σ τ → Sequential σ τ

instance : AsSequential Layer where
  asSequential := Sequential.fromLayer

instance : AsSequential Sequential where
  asSequential := id

/--
Run `f`, then `g`, for two layer-like values (a `Layer` or a `Sequential`). The `nn.compose!` and
`nn.Sequential!` literals expand to nested calls of `compose`.
-/
def compose {σ τ υ : Shape}
    {F : Shape → Shape → Sort u} {G : Shape → Shape → Sort v}
    [AsSequential F] [AsSequential G] (f : F σ τ) (g : G τ υ) : Sequential σ υ :=
  Sequential.comp
    (AsSequential.asSequential f) (AsSequential.asSequential g)

end nn

end TorchLean
