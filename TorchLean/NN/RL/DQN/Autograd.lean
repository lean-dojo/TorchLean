/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Loss

/-!
# Differentiable DQN Objectives

Backend-generic autograd programs for value-learning losses. The Bellman targets are detached
inside the objective, so a DQN update fits the online prediction to a fixed target even when the
caller computed that target through a differentiable network.

Huber loss bounds the derivative with respect to each TD residual, which limits the influence of
large Bellman errors. The parameter gradient has no such bound, and training can diverge. The loss
is `Loss.huber`, whose derivative at its default `delta = 1` clips each residual to $[-1, 1]$, the
error clipping in the Methods of Mnih et al. (2015, Nature 518:529-533).
-/

@[expose] public section

namespace TorchLean.RL.DQN.Autograd
open Ops
variable {α : Type} [Storage α] [Context α]

/--
Mean over the batch of the Huber loss between `qValues[b][actions[b]]`, read by `Op.gather`, and
the Bellman target `target[b]`, read without a gradient, for a positive `delta`. The other entries
of `qValues`, finite or not, change neither the loss nor any gradient.
-/
def loss
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {batch nActions : Nat}
    (qValues : Ref (m := m) (α := α) (.dim batch (.dim nActions .scalar)))
    (actions : Ops.DataRef (m := m) (α := α) (Fin nActions)
      (.dim batch .scalar))
    (target : Ref (m := m) (α := α) (.dim batch .scalar))
    (delta : α := 1) :
    m (Ref (m := m) (α := α) Shape.scalar) := do
  -- `Op.gather` along axis 1 takes indices of shape `(batch, 1)`: row `b` holds `actions[b]`.
  let actionColumn := Ops.mapData (m := m) (α := α)
    (fun a : Tensor (Fin nActions) [batch] => Tensor.reshape a [batch, 1] (by simp))
    actions
  let picked : Ops.Ref (m := m) (α := α) [batch, 1] ←
    Ref.cast (m := m) (α := α)
        (by rw [Shape.eraseAxes_selectBatch, List.append_nil]; rfl) <$>
      Ops.apply (m := m) (α := α)
        (.gather (Shape.selectDims [batch, nActions] ⟨1, Shape.AxisInBounds.proof⟩)
          (Shape.selectBatch [batch, nActions] ⟨1, Shape.AxisInBounds.proof⟩ 1)
          (.select [batch, nActions] ⟨1, Shape.AxisInBounds.proof⟩ 1))
        (qValues, actionColumn, ())
  let selected ← Ops.apply (m := m) (α := α)
    (.reshape (s := [batch, 1]) (t := [batch]) (by simp)) (picked, ())
  Loss.huber (m := m) (α := α) selected target delta

end TorchLean.RL.DQN.Autograd
