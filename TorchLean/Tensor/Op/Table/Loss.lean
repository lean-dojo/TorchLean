/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Table.Rule

/-!
# Equation lemmas of the losses

Each lemma here states one arm of `Op.rule?` for a regression loss (`mseLoss`, `l1Loss`,
`huberLoss`, `logCoshLoss`, `cosineLoss`), the margin loss `hingeLoss`, a likelihood loss
(`binaryCrossEntropy`, `binaryCrossEntropyWithLogits`, `crossEntropy` of logits and of
probabilities, `poissonNLLLoss`) or `distillLoss`.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)
open TorchLean.Shape (size size_nil)

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

namespace Op

/-- The rule of `Op.mseLoss`. -/
theorem rule?_mseLoss [Op.Capabilities α] {s : Shape} (reduction : Loss.Reduction) :
    (Op.mseLoss (s := s) reduction).rule? (α := α) = some
      { forward := fun xs => (Tensor.scalar (Tensor.mseLoss xs.1 xs.2.1 reduction), ())
        backward := fun xs g =>
          let gradient := Tensor.scale (Tensor.mseLossBackward xs.1 xs.2.1 reduction)
            (Tensor.item g.1)
          (gradient, Tensor.neg gradient, ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar (Tensor.sum
            (Tensor.mseLossBackward xs.1 xs.2.1 reduction * (dxs.1 - dxs.2.1))), ()) } :=
  rfl

/-- The rule of `Op.l1Loss`. -/
theorem rule?_l1Loss [Op.Capabilities α] {s : Shape} (reduction : Loss.Reduction) :
    (Op.l1Loss (s := s) reduction).rule? (α := α) = some
      { forward := fun xs => (Tensor.scalar (Tensor.l1Loss xs.1 xs.2.1 reduction), ())
        backward := fun xs g =>
          (Tensor.scale (Tensor.l1LossBackward xs.1 xs.2.1 reduction) g.1.item, (), ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar (Tensor.dot (Tensor.l1LossBackward xs.1 xs.2.1 reduction) dxs.1), ()) } :=
  rfl

/-- The rule of `Op.huberLoss`. -/
theorem rule?_huberLoss [Op.Capabilities α] {s : Shape} (reduction : Loss.Reduction) :
    (Op.huberLoss (s := s) reduction).rule? (α := α) = some
      { forward := fun xs =>
          (Tensor.scalar (Tensor.huberLoss xs.1 xs.2.1 xs.2.2.1.item reduction), ())
        backward := fun xs g =>
            (Tensor.scale (Tensor.huberLossBackward xs.1 xs.2.1 xs.2.2.1.item reduction) g.1.item,
              (), (), ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar (Tensor.dot
            (Tensor.huberLossBackward xs.1 xs.2.1 xs.2.2.1.item reduction) dxs.1), ()) } :=
  rfl

/-- The rule of `Op.hingeLoss`. -/
theorem rule?_hingeLoss [Op.Capabilities α] {s : Shape} (reduction : Loss.Reduction) :
    (Op.hingeLoss (s := s) reduction).rule? (α := α) = some
      { forward := fun xs => (Tensor.scalar (Tensor.hingeLoss xs.1 xs.2.1 reduction), ())
        backward := fun xs g =>
          (Tensor.scale (Tensor.hingeLossBackward xs.1 xs.2.1 reduction) g.1.item, (), ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar (Tensor.dot (Tensor.hingeLossBackward xs.1 xs.2.1 reduction) dxs.1),
            ()) } :=
  rfl

/-- The rule of `Op.poissonNLLLoss`. -/
theorem rule?_poissonNLLLoss [Op.Capabilities α] {s : Shape} (reduction : Loss.Reduction) :
    (Op.poissonNLLLoss (s := s) reduction).rule? (α := α) = some
      { forward := fun xs => (Tensor.scalar (Tensor.poissonNLLLoss xs.1 xs.2.1 reduction), ())
        backward := fun xs g =>
          (Tensor.poissonNLLLossBackwardSeeded xs.1 xs.2.1 (Tensor.full _ g.1.item) reduction,
            (), ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar
            (Tensor.sum (Tensor.poissonNLLLossBackwardSeeded xs.1 xs.2.1 dxs.1 reduction)), ()) } :=
  rfl

/-- The rule of `Op.logCoshLoss`. -/
theorem rule?_logCoshLoss [Op.Capabilities α] {s : Shape} (reduction : Loss.Reduction) :
    (Op.logCoshLoss (s := s) reduction).rule? (α := α) = some
      { forward := fun xs => (Tensor.scalar (Tensor.logCoshLoss xs.1 xs.2.1 reduction), ())
        backward := fun xs g =>
          (Tensor.scale (Tensor.logCoshLossBackward xs.1 xs.2.1 reduction) g.1.item, (), ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar
            (Tensor.dot (Tensor.logCoshLossBackward xs.1 xs.2.1 reduction) dxs.1), ()) } :=
  rfl

/-- The rule of `Op.binaryCrossEntropy`. -/
theorem rule?_binaryCrossEntropy [Op.Capabilities α] {s : Shape} (reduction : Loss.Reduction) :
    (Op.binaryCrossEntropy (s := s) reduction).rule? (α := α) = some
      { forward := fun xs =>
          (Tensor.scalar (Tensor.binaryCrossEntropy xs.1 xs.2.1 xs.2.2.1.item reduction), ())
        backward := fun xs g =>
          (Tensor.binaryCrossEntropyBackwardSeeded xs.1 xs.2.1 (Tensor.full _ g.1.item)
              xs.2.2.1.item reduction, (), (), ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar (Tensor.sum
            (Tensor.binaryCrossEntropyBackwardSeeded xs.1 xs.2.1 dxs.1 xs.2.2.1.item reduction)),
            ()) } :=
  rfl

/-- The rule of `Op.binaryCrossEntropyWithLogits`. -/
theorem rule?_binaryCrossEntropyWithLogits [Op.Capabilities α] {s : Shape} :
    (Op.binaryCrossEntropyWithLogits (s := s)).rule? (α := α) = some
      { forward := fun xs => (Tensor.binaryCrossEntropyWithLogits xs.1 xs.2.1, ())
        backward := fun xs g =>
          let (dx, dy) := Tensor.binaryCrossEntropyWithLogitsBackward xs.1 xs.2.1 g.1
          (dx, dy, ())
        jvp? := some fun xs dxs =>
          (Tensor.binaryCrossEntropyWithLogitsJvp xs.1 xs.2.1 dxs.1 dxs.2.1, ()) } :=
  rfl

/-- The rule of `Op.cosineLoss`. -/
theorem rule?_cosineLoss [Op.Capabilities α] {s : Shape} (dims : List (Fin s.rank))
    (keepdim : Bool) :
    (Op.cosineLoss dims keepdim).rule? (α := α) = some
      { forward := fun xs => (Tensor.cosineLoss xs.1 xs.2.1 dims keepdim xs.2.2.1.item, ())
        backward := fun xs g =>
          (Tensor.cosineLossBackward xs.1 xs.2.1 dims keepdim xs.2.2.1.item g.1, (), (), ())
        jvp? := some fun xs dxs =>
          (Tensor.cosineLossJvp xs.1 xs.2.1 dxs.1 dims keepdim xs.2.2.1.item, ()) } :=
  rfl

/-- The rule of `Op.crossEntropy` of logits. -/
theorem rule?_crossEntropy [Op.Capabilities α] {s : Shape} (dim : Fin s.rank)
    (reduction : Loss.Reduction) :
    (Op.crossEntropy dim reduction .logits).rule? (α := α) = some
      { forward := fun xs =>
          (Tensor.scalar (Tensor.crossEntropy .logits xs.1 xs.2.1 dim reduction), ())
        backward := fun xs g =>
          (Tensor.scale (Tensor.crossEntropyBackwardInput .logits xs.1 xs.2.1 dim reduction)
              g.1.item,
            Tensor.crossEntropyBackwardTarget .logits xs.1 dim g.1.item reduction, ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar (Tensor.dot
              (Tensor.crossEntropyBackwardInput .logits xs.1 xs.2.1 dim reduction) dxs.1 +
            Tensor.crossEntropy .logits xs.1 dxs.2.1 dim reduction), ()) } :=
  rfl

/-- The rule of `Op.crossEntropy` of probabilities. -/
theorem rule?_crossEntropy_probabilities [Op.Capabilities α] {s : Shape} (dim : Fin s.rank)
    (reduction : Loss.Reduction) :
    (Op.crossEntropy dim reduction .probabilities).rule? (α := α) = some
      { forward := fun xs =>
          (Tensor.scalar
            (Tensor.crossEntropy (.probabilities xs.2.2.1.item) xs.1 xs.2.1 dim reduction), ())
        backward := fun xs g =>
          (Tensor.crossEntropyBackwardInputSeeded xs.2.2.1.item xs.1 xs.2.1
              (Tensor.full _ g.1.item) dim reduction,
            Tensor.crossEntropyBackwardTarget (.probabilities xs.2.2.1.item) xs.1 dim g.1.item
              reduction,
            (), ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar (Tensor.sum
              (Tensor.crossEntropyBackwardInputSeeded xs.2.2.1.item xs.1 xs.2.1 dxs.1 dim
                reduction) +
            Tensor.crossEntropy (.probabilities xs.2.2.1.item) xs.1 dxs.2.1 dim reduction),
            ()) } :=
  rfl

/-- The rule of `Op.distillLoss`. -/
theorem rule?_distillLoss [Op.Capabilities α] {s : Shape} (dim : Fin s.rank)
    (reduction : Loss.Reduction) :
    (Op.distillLoss dim reduction).rule? (α := α) = some
      { forward := fun xs => (Tensor.scalar (Tensor.distillLoss dim xs.1 xs.2.1 reduction), ())
        backward := fun xs g =>
          (Tensor.scale (Tensor.distillLossBackward dim xs.1 xs.2.1 reduction) g.1.item, (), ())
        jvp? := some fun xs dxs =>
          (Tensor.scalar
            (Tensor.dot (Tensor.distillLossBackward dim xs.1 xs.2.1 reduction) dxs.1), ()) } :=
  rfl

end Op

end TorchLean
