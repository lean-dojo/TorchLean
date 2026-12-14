/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder

/-!
# DeepONet

A deep operator network (Lu, Jin, Pang, Zhang and Karniadakis 2021) learns an operator `G` between
function spaces from samples `(u, y, G(u)(y))`: the input function `u` read at `sensors` fixed
points, a query point `y` with `coordinates` coordinates, and the output function's value there.
The branch network maps the sensor values to `p` features `b_k(u)`, the trunk network maps the
query point to `p` features `t_k(y)`, and the prediction is their inner product plus a bias,

`G(u)(y) ≈ ∑_{k < p} b_k(u) t_k(y) + b₀`,

the unstacked DeepONet of the paper's eq. (2). With `outputs` channels the branch gives
`outputs * p` features, one block of `p` per channel, the trunk is shared, and each channel has its
own bias (DeepXDE's `split_branch` multi-output strategy).

`nn.deepONet branch trunk` takes the two networks as any models, for example `nn.mlp`s, and reads
a batch `[rows, sensors + coordinates]` whose row `i` holds the sensor values of a sample followed
by its query point, as `nn.clip` reads its two inputs: it narrows each row to the two inputs
(`Layer.narrow`), runs the networks, multiplies the branch features of each channel by the trunk
features (one batched `Op.matmul`) and adds the bias, `[rows, outputs]`. The bias starts at zero.
Gradients come from the autograd tape through both networks and the bias.

Reference: Lu Lu, Pengzhan Jin, Guofei Pang, Zhongqiang Zhang and George Em Karniadakis,
"Learning nonlinear operators via DeepONet based on the universal approximation theorem of
operators", Nature Machine Intelligence 3, 218-229 (2021), arXiv:1910.03193, eq. (2) and Fig. 1.
-/

@[expose] public section

namespace TorchLean

open Ops

namespace nn

namespace DeepONet

/-- `∑_k branch[i, c * width + k] * trunk[i, k]` for every row `i` and channel `c`: the branch
features viewed as `[rows, outputs, width]`, times the trunk features viewed as
`[rows, width, 1]`, one batched `Op.matmul`, viewed as `[rows, outputs]`. -/
def innerProduct {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {rows outputs width : Nat}
    (branch : Ref (m := m) (α := α) [rows, outputs * width])
    (trunk : Ref (m := m) (α := α) [rows, width]) :
    m (Ref (m := m) (α := α) [rows, outputs]) := do
  let branch ← Ops.apply (m := m) (α := α)
    (.reshape (s := [rows, outputs * width]) (t := [rows, outputs, width]) (by simp)) (branch, ())
  let trunk ← Ops.apply (m := m) (α := α)
    (.reshape (s := [rows, width]) (t := [rows, width, 1]) (by simp)) (trunk, ())
  let product ← Ops.apply (m := m) (α := α)
    (.matmul (batchA := [rows]) (batchB := [rows]) (batch := [rows]) (m := outputs) (n := width)
      (p := 1) false false (fun h => nomatch h) (fun h => nomatch h)
      (Shape.CanBroadcastTo.refl _) (Shape.CanBroadcastTo.refl _)) (branch, trunk, ())
  Ops.apply (m := m) (α := α)
    (.reshape (s := [rows, outputs, 1]) (t := [rows, outputs]) (by simp)) (product, ())

/-- The trainable bias `b₀` of each of the `outputs` channels, added to every row; it starts at
zero. -/
def bias (rows outputs : Nat) : Layer [rows, outputs] [rows, outputs] where
  kind := s!"DeepONetBias({outputs})"
  stateShapes := [[outputs]]
  init := .cons (.scheme .zeros) .nil
  forward := fun _ {α} _ _ {m} _ _ b x => functional.add (m := m) (α := α) x b

end DeepONet

/--
The DeepONet of `branch` and `trunk` on a batch of `rows` samples, each row the `sensors` values of
the input function followed by the `coordinates` of the query point: `branch` reads the sensor
values and `trunk` the query point, and the output row is, for each of the `outputs` channels (one
by default), the inner product of the channel's block of `width` branch features with the `width`
trunk features, plus the channel's bias. The branch gives `outputs * width` features (`h`, by
default proved by `omega`). The parameters are the branch's, the trunk's and the bias `[outputs]`,
which starts at zero. PyTorch analogue: DeepXDE's `deepxde.nn.DeepONet` (unstacked, with
`multi_output_strategy="split_branch"` for several outputs).

Example:
```lean
-- The antiderivative operator: 100 sensor values of `u` and one coordinate `y`, branch and
-- trunk MLPs onto 40 features, one output `∫₀^y u`.
def model : nn.Builder (nn.Sequential [64, 100 + 1] [64, 1]) := do
  let branch ← nn.mlp 100 40 { hiddenWidths := [40] } (batchShape := [64])
  let trunk ← nn.Sequential![nn.mlp 1 40 { hiddenWidths := [40] } (batchShape := [64]),
    nn.op .relu]
  pure (nn.deepONet branch trunk)
```
-/
def deepONet {rows sensors coordinates branchWidth width : Nat}
    (branch : Sequential [rows, sensors] [rows, branchWidth])
    (trunk : Sequential [rows, coordinates] [rows, width]) (outputs : Nat := 1)
    (h : branchWidth = outputs * width := by omega) :
    Sequential [rows, sensors + coordinates] [rows, outputs] :=
  let branch : Sequential [rows, sensors] [rows, outputs * width] := h ▸ branch
  compose
    (Layer.combineBranches "DeepONet"
      (compose
        (Layer.narrow (s := [rows, sensors + coordinates]) ⟨1, by simp⟩ 0 sensors
          (by simp [Shape.extent]))
        branch)
      (compose
        (Layer.narrow (s := [rows, sensors + coordinates]) ⟨1, by simp⟩ sensors coordinates
          (by simp [Shape.extent]))
        trunk)
      fun {α} _ _ {m} _ _ b t => DeepONet.innerProduct (m := m) (α := α) b t)
    (DeepONet.bias rows outputs)

end nn

end TorchLean
