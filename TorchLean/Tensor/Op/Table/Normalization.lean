/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Table.Rule

/-!
# Equation lemmas of the normalizations

Each lemma here states one arm of `Op.rule?` for `layerNorm`, `batchNorm` or `batchNormRunning`.
`Op.rule?_layerNorm_matrix` gives the rule of `layerNorm` on a matrix and
`Op.batchNormRunning_forward` the forward of `batchNormRunning`.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)
open TorchLean.Shape (size size_nil)

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

namespace Op

/-- The rule of `Op.layerNorm`: the matrix rule on the `(seqLen, embedDim)` views of the input and
the output gradient and the `[embedDim]` views of the scale and bias. -/
theorem rule?_layerNorm [Op.Capabilities α] {seqLen embedDim : Nat} {lead normalized x : Shape}
    (hlead : seqLen = lead.size) (hnormalized : embedDim = normalized.size)
    (hx : x = lead ++ normalized) :
    (Op.layerNorm hlead hnormalized hx).rule? (α := α) = some
      { forward := fun xs =>
          (Tensor.reshape (Tensor.layerNorm (Tensor.reshape xs.1 [seqLen, embedDim]
              (Shape.size_eq_of_append hlead hnormalized hx)) [⟨1, Nat.one_lt_two⟩]
              (Tensor.reshape xs.2.1 [embedDim] (Shape.size_eq_vector hnormalized))
              (Tensor.reshape xs.2.2.1 [embedDim] (Shape.size_eq_vector hnormalized))
              xs.2.2.2.1.item) x (Shape.size_eq_of_append hlead hnormalized hx).symm, ())
        backward := fun xs g =>
          let gradients := LayerNorm.backward
            (input := Tensor.reshape xs.1 [seqLen, embedDim]
              (Shape.size_eq_of_append hlead hnormalized hx))
            (scale := Tensor.reshape xs.2.1 [embedDim] (Shape.size_eq_vector hnormalized))
            (outputGradient := Tensor.reshape g.1 [seqLen, embedDim]
              (Shape.size_eq_of_append hlead hnormalized hx)) (epsilon := xs.2.2.2.1.item)
          (Tensor.reshape gradients.input x (Shape.size_eq_of_append hlead hnormalized hx).symm,
            Tensor.reshape gradients.scale normalized (Shape.size_eq_vector hnormalized).symm,
            Tensor.reshape gradients.bias normalized (Shape.size_eq_vector hnormalized).symm, (),
            ())
        jvp? := some fun xs dxs =>
          (Tensor.reshape (LayerNorm.jvp
            (x := Tensor.reshape xs.1 [seqLen, embedDim]
              (Shape.size_eq_of_append hlead hnormalized hx))
            (tangent := Tensor.reshape dxs.1 [seqLen, embedDim]
              (Shape.size_eq_of_append hlead hnormalized hx))
            (gamma := Tensor.reshape xs.2.1 [embedDim] (Shape.size_eq_vector hnormalized))
            (dgamma := Tensor.reshape dxs.2.1 [embedDim] (Shape.size_eq_vector hnormalized))
            (_beta := Tensor.reshape xs.2.2.1 [embedDim] (Shape.size_eq_vector hnormalized))
            (dbeta := Tensor.reshape dxs.2.2.1 [embedDim] (Shape.size_eq_vector hnormalized))
            (epsilon := xs.2.2.2.1.item)) x (Shape.size_eq_of_append hlead hnormalized hx).symm,
            ()) } :=
  rfl

/-- The rule of `Op.layerNorm` on a matrix, its rows standing for themselves: layer normalization
over the last axis and `LayerNorm.backward`. -/
theorem rule?_layerNorm_matrix [Op.Capabilities α] {seqLen embedDim : Nat}
    (hlead : seqLen = Shape.size [seqLen]) (hnormalized : embedDim = Shape.size [embedDim])
    (hx : [seqLen, embedDim] = [seqLen] ++ [embedDim]) :
    (Op.layerNorm hlead hnormalized hx).rule? (α := α) = some
      { forward := fun xs =>
          (Tensor.layerNorm xs.1 [⟨1, Nat.one_lt_two⟩] xs.2.1 xs.2.2.1 xs.2.2.2.1.item, ())
        backward := fun xs g =>
          let gradients := LayerNorm.backward (input := xs.1) (scale := xs.2.1)
            (outputGradient := g.1) (epsilon := xs.2.2.2.1.item)
          (gradients.input, gradients.scale, gradients.bias, (), ())
        jvp? := some fun xs dxs =>
          (LayerNorm.jvp (x := xs.1) (tangent := dxs.1) (gamma := xs.2.1) (dgamma := dxs.2.1)
            (_beta := xs.2.2.1) (dbeta := dxs.2.2.1) (epsilon := xs.2.2.2.1.item), ()) } :=
  rfl

/-- The rule of `Op.batchNorm`: the channel-first rule on the input, the output gradient and the
tangent with `dim` moved first, and the result and input gradient moved back. -/
theorem rule?_batchNorm [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) :
    (Op.batchNorm dim).rule? (α := α) = some
      { forward := fun xs =>
          (BatchNorm.ofChannelFirst dim (Tensor.batchNorm (BatchNorm.toChannelFirst xs.1 dim)
            ⟨0, Nat.succ_pos _⟩ xs.2.1 xs.2.2.1 .batch xs.2.2.2.1.item), ())
        backward := fun xs g =>
          let gradients := BatchNorm.backward (x := BatchNorm.toChannelFirst xs.1 dim)
            (gamma := xs.2.1) (gradOutput := BatchNorm.toChannelFirst g.1 dim)
            (epsilon := xs.2.2.2.1.item)
          (BatchNorm.ofChannelFirst dim gradients.input, gradients.scale, gradients.bias, (), ())
        jvp? := some fun xs dxs =>
          (BatchNorm.ofChannelFirst dim (BatchNorm.jvp (x := BatchNorm.toChannelFirst xs.1 dim)
            (tangent := BatchNorm.toChannelFirst dxs.1 dim) (gamma := xs.2.1) (dgamma := dxs.2.1)
            (_beta := xs.2.2.1) (dbeta := dxs.2.2.1) (epsilon := xs.2.2.2.1.item)), ()) } :=
  rfl

/-- The forward of `Op.batchNormRunning`: batch normalization along `dim` with the running
statistics, epsilon read from its scalar port. -/
theorem batchNormRunning_forward [Op.Capabilities α] {s : Shape} (dim : Fin s.rank)
    (x : Tensor α s) (gamma beta mean var : Tensor α [s.extent dim]) (epsilon : Tensor α []) :
    (((Op.batchNormRunning dim).rule? (α := α)).get rfl).forward
        (x, gamma, beta, mean, var, epsilon, ()) =
      (Tensor.batchNorm x dim gamma beta (.running mean var) epsilon.item, ()) :=
  rfl

/-- The rule of `Op.batchNormRunning`. Its forward-mode rule holds the running statistics and
epsilon fixed: the input tangent times the broadcast scale over the forward's denominator
`BatchNorm.runningStd`, the forward's `BatchNorm.runningNormalized` times the broadcast scale
tangent, and the broadcast bias tangent. -/
theorem rule?_batchNormRunning [Op.Capabilities α] {s : Shape} (dim : Fin s.rank) :
    (Op.batchNormRunning dim).rule? (α := α) = some
      { forward := fun xs =>
          (Tensor.batchNorm xs.1 dim xs.2.1 xs.2.2.1 (.running xs.2.2.2.1 xs.2.2.2.2.1)
            xs.2.2.2.2.2.1.item, ())
        backward := fun xs g =>
          let gradients := BatchNorm.runningBackward xs.1 dim xs.2.1 xs.2.2.2.1 xs.2.2.2.2.1
            xs.2.2.2.2.2.1.item g.1
          (gradients.input, gradients.scale, gradients.bias, (), (), (),
            ())
        jvp? := some fun xs dxs =>
          let spread := fun t : Tensor α [s.extent dim] =>
            Tensor.broadcast t s _ (s.broadcastDims_axis dim)
          let epsilon := xs.2.2.2.2.2.1.item
          let std := spread (Tensor.map (BatchNorm.runningStd · epsilon) xs.2.2.2.2.1)
          (((dxs.1 * spread xs.2.1) / std +
              BatchNorm.runningNormalized xs.1 dim xs.2.2.2.1 xs.2.2.2.2.1 epsilon *
                spread dxs.2.1) + spread dxs.2.2.1, ()) } :=
  rfl

end Op

end TorchLean
