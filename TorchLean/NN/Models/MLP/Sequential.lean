/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Layer.Activation
public import TorchLean.NN.Layer.Recurrent
public import TorchLean.NN.Models.MLP
public import TorchLean.NN.Ops.Pure
public import TorchLean.NN.Sequential

/-!
# The two-layer MLP as a sequential model

`MLP.sequential inDim hidDim outDim activation` is the linear–activation–linear chain as an
`nn.Sequential`: `nn.Layer.linear inDim hidDim` (weight seed 0), the layer of the activation kind
(`nn.Layer.activation`, ReLU by default) and `nn.Layer.linear hidDim outDim` (weight seed 1). Its
state is the weights and biases of two linear layers in the order `W₁`, `b₁`, `W₂`, `b₂`
(`MLP.state`). `MLP.forwardState_sequential` proves, at every scalar type and for every activation
kind, that the model at `MLP.state l1 l2` evaluates under the pure interpreter to
`Linear.forward l2 (activation.apply (Linear.forward l1 x))`, which with ReLU is
`MLP.forward l1 l2 x` by definition.

The `Autoencoder` record is this chain from the data width back to itself
(`Autoencoder.forwardState_sequential`), and the sequential tutorial's model is
`MLP.sequential 2 3 1`.
-/

@[expose] public section

namespace TorchLean.Activation.Kind

open TorchLean.Tensor

/-- Under the pure interpreter `Ops Id α`, the registered operator of an activation kind is
`Activation.Kind.apply`. -/
theorem forward_id {α : Type} [Storage α] [Context α] {s : Shape} (k : Activation.Kind)
    (x : Tensor α s) : k.forward (m := Id) (α := α) x = k.apply x := by
  have hconst (c : α) : (Tensor.detach (Tensor.scalar c)).item = Context.detach c :=
    (Tensor.detach_apply _ PUnit.unit).trans (congrArg Context.detach (Tensor.item_scalar c))
  cases k with
  | hardtanh minVal maxVal =>
      show Tensor.clampSelect x (Tensor.full _ (Tensor.detach (Tensor.scalar (minVal : α))).item)
          (Tensor.full _ (Tensor.detach (Tensor.scalar (maxVal : α))).item) =
        Tensor.clampSelect x (Tensor.full _ (Context.detach (minVal : α)))
          (Tensor.full _ (Context.detach (maxVal : α)))
      simp only [hconst]
  | leakyReLU negativeSlope =>
      show Tensor.map (fun y => Activation.leakyReLU y
          (Tensor.detach (Tensor.scalar (negativeSlope : α))).item) x =
        Tensor.map (fun y => Activation.leakyReLU y (Context.detach (negativeSlope : α))) x
      simp only [hconst]
  | elu alpha =>
      show Tensor.map (fun y => Activation.elu y (Tensor.detach (Tensor.scalar (alpha : α))).item
          (Tensor.detach (Tensor.scalar (1 : α))).item
          (Tensor.detach (Tensor.scalar (1 : α))).item) x =
        Tensor.map (fun y => Activation.elu y (Context.detach (alpha : α)) (Context.detach 1)
          (Context.detach 1)) x
      simp only [hconst]
  | relu | geluTanh | silu | tanh | sigmoid => rfl

end TorchLean.Activation.Kind

namespace TorchLean.MLP

open TorchLean.Tensor

/-- `Linear(inDim → hidDim)`, the activation `activation` and `Linear(hidDim → outDim)` as an
`nn.Sequential`, with Xavier-uniform weights from seeds 0 and 1 and zero biases. -/
def sequential (inDim hidDim outDim : Nat) (activation : Activation.Kind := .relu) :
    nn.Sequential [inDim] [outDim] :=
  (nn.Sequential.fromLayer (nn.Layer.linear inDim hidDim (weightSeed := 0))).comp
    ((nn.Sequential.fromLayer (nn.Layer.activation activation)).comp
      (nn.Sequential.fromLayer (nn.Layer.linear hidDim outDim (weightSeed := 1))))

variable {α : Type} [Storage α] [Context α] {inDim hidDim outDim : Nat}

/-- The weights and biases of `l1` and `l2` as a state of `sequential`, in the order `W₁`, `b₁`,
`W₂`, `b₂`. -/
def state (l1 : Linear α inDim hidDim) (l2 : Linear α hidDim outDim) :
    TensorPack α [[hidDim, inDim], [hidDim], [outDim, hidDim], [outDim]] :=
  .cons l1.weight (.cons l1.bias (.cons l2.weight (.cons l2.bias .nil)))

/-- At every scalar type and for every activation kind, `sequential` at the layers `l1` and `l2`
is `Linear.forward l2 ∘ activation ∘ Linear.forward l1` in evaluation mode under the pure
interpreter. -/
theorem forwardState_sequential (activation : Activation.Kind) (l1 : Linear α inDim hidDim)
    (l2 : Linear α hidDim outDim) (x : Tensor α [inDim]) :
    (sequential inDim hidDim outDim activation).forwardState (m := Id) .eval (state l1 l2) x =
      Linear.forward l2 (activation.apply (Linear.forward l1 x)) := by
  show Linear.forward l2 (activation.forward (m := Id) (α := α) (s := [hidDim])
      (Linear.forward l1 x)) = _
  rw [Activation.Kind.forward_id]

end TorchLean.MLP
