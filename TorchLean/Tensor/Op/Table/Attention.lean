/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Table.Rule

/-!
# Equation lemmas of the attention operators

Each lemma here states one arm of `Op.rule?` for `scaledDotProductAttention`, `attentionFromScores`
or `multiheadAttention`. `Op.multiheadAttention_forward_dim` and
`Op.multiheadAttention_backward_dim` reduce `multiheadAttention` along a leading axis to its slices.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)
open TorchLean.Shape (size size_nil)

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

namespace Op

/-- The rule of `Op.attentionFromScores`. -/
theorem rule?_attentionFromScores [Op.Capabilities α] {batch : Shape} {rows keys width : Nat}
    (masking : Op.Masking) :
    (Op.attentionFromScores (batch := batch) (rows := rows) (keys := keys)
        (width := width) masking).rule? (α := α) = some
      { forward := fun xs =>
          (Attention.weightedValues (Attention.weights xs.1 (Op.maskOf masking xs.2.2.2)) xs.2.1
            (some xs.2.2.1), ())
        backward := fun xs g =>
          let weights := Attention.weights xs.1 (Op.maskOf masking xs.2.2.2)
          let (ds, dv, dm) := Attention.weightedValuesBackward weights xs.2.1 xs.2.2.1 g.1
          (ds, dv, dm, Op.maskTangents masking)
        prepare := fun xs flags =>
          let weights := Attention.weights xs.1 (Op.maskOf masking xs.2.2.2)
          ⟨(Attention.weightedValues weights xs.2.1 (some xs.2.2.1), ()), fun g =>
            let (ds, dv, dm) := Attention.weightedValuesBackward weights xs.2.1 xs.2.2.1 g.1
            Port.Tangents.select _ flags (ds, dv, dm, Op.maskTangents masking)⟩
        prepare_eq := by intros; rfl
        jvp? := some fun xs dxs =>
          (Attention.weightedValuesJVP (Attention.weights xs.1 (Op.maskOf masking xs.2.2.2)) xs.2.1
            xs.2.2.1 dxs.1 dxs.2.1 dxs.2.2.1, ()) } :=
  rfl

/-- The rule of `Op.attentionFromScores` without a multiplier: the multiplier one, the score and
value cotangents of `Attention.weightedValuesBackward` there. -/
theorem rule?_attentionFromScores_unweighted [Op.Capabilities α] {batch : Shape}
    {rows keys width : Nat} (masking : Op.Masking) :
    (Op.attentionFromScores (batch := batch) (rows := rows) (keys := keys)
        (width := width) masking .unweighted).rule? (α := α) = some
      { forward := fun xs =>
          (Attention.weightedValues (Attention.weights xs.1 (Op.maskOf masking xs.2.2)) xs.2.1
            none, ())
        backward := fun xs g =>
          let gradients := Attention.weightedValuesBackward
            (Attention.weights xs.1 (Op.maskOf masking xs.2.2)) xs.2.1 (Tensor.full _ 1) g.1
          (gradients.1, gradients.2.1, Op.maskTangents masking)
        jvp? := some fun xs dxs =>
          (Attention.weightedValuesJVP (Attention.weights xs.1 (Op.maskOf masking xs.2.2)) xs.2.1
            (Tensor.full _ 1) dxs.1 dxs.2.1 (Tensor.zeros _), ()) } :=
  rfl

/-- The rule of `Op.multiheadAttention`. -/
theorem rule?_multiheadAttention [Op.Capabilities α] {batch : Shape}
    {n numHeads dModel headDim : Nat} (h1 : n ≠ 0) (masking : Op.Masking) :
    (Op.multiheadAttention (batch := batch) (numHeads := numHeads) (dModel := dModel)
        (headDim := headDim) h1 masking).rule? (α := α) = some
      { forward := fun xs =>
          (Tensor.mapLeading batch (fun x => MultiheadAttention.forward
            (mha := ⟨xs.1, xs.2.1, xs.2.2.1, xs.2.2.2.1⟩) (query := x) (keyValue := x)
            (mask := Op.maskOf masking xs.2.2.2.2.2))
            xs.2.2.2.2.1, ())
        backward := fun xs g =>
          let mha : MultiheadAttention α numHeads dModel headDim :=
            ⟨xs.1, xs.2.1, xs.2.2.1, xs.2.2.2.1⟩
          let gradients := MultiheadAttention.batchBackward mha (Op.maskOf masking xs.2.2.2.2.2)
            batch xs.2.2.2.2.1 g.1
          let parameters := MultiheadAttention.sum mha gradients.2
          (parameters.queryWeight, parameters.keyWeight, parameters.valueWeight,
            parameters.outputWeight, gradients.1, Op.maskTangents masking)
        order := match masking with
          | .masked => [4, 0, 1, 2, 3, 5]
          | .unmasked => [4, 0, 1, 2, 3]
        order_perm := by
          cases masking
          · exact (by decide : ([4, 0, 1, 2, 3] : List (Fin 5)).Perm (List.finRange 5))
          · exact (by decide : ([4, 0, 1, 2, 3, 5] : List (Fin 6)).Perm (List.finRange 6))
        jvp? := some fun xs dxs =>
          (Tensor.zipEach batch [n, dModel] (fun (x dx : Tensor α [n, dModel]) =>
            MultiheadAttention.jvp (mha := ⟨xs.1, xs.2.1, xs.2.2.1, xs.2.2.2.1⟩)
              (dmha := ⟨dxs.1, dxs.2.1, dxs.2.2.1, dxs.2.2.2.1⟩) (x := x) (dx := dx)
              (mask := Op.maskOf masking xs.2.2.2.2.2)) xs.2.2.2.2.1 dxs.2.2.2.2.1, ()) } :=
  rfl

/-- With no leading axes `Op.multiheadAttention` is the attention of one sequence: the value
`MultiheadAttention.forward` with the input as query and key/value, and the pullback
`MultiheadAttention.backward`. -/
theorem rule?_multiheadAttention_single [Op.Capabilities α] {n numHeads dModel headDim : Nat}
    (h1 : n ≠ 0) (masking : Op.Masking) :
    (Op.multiheadAttention (batch := []) (numHeads := numHeads) (dModel := dModel)
        (headDim := headDim) h1 masking).rule? (α := α) = some
      { forward := fun xs =>
          (MultiheadAttention.forward
            (mha := ⟨xs.1, xs.2.1, xs.2.2.1, xs.2.2.2.1⟩) (query := xs.2.2.2.2.1)
            (keyValue := xs.2.2.2.2.1) (mask := Op.maskOf masking xs.2.2.2.2.2), ())
        backward := fun xs g =>
          let gradients := MultiheadAttention.backward
            (mha := ⟨xs.1, xs.2.1, xs.2.2.1, xs.2.2.2.1⟩) (x := xs.2.2.2.2.1)
            (mask := Op.maskOf masking xs.2.2.2.2.2)
            (gradOutput := g.1)
          (gradients.parameters.queryWeight, gradients.parameters.keyWeight,
            gradients.parameters.valueWeight, gradients.parameters.outputWeight, gradients.input,
                Op.maskTangents masking)
        order := match masking with
          | .masked => [4, 0, 1, 2, 3, 5]
          | .unmasked => [4, 0, 1, 2, 3]
        order_perm := by
          cases masking
          · exact (by decide : ([4, 0, 1, 2, 3] : List (Fin 5)).Perm (List.finRange 5))
          · exact (by decide : ([4, 0, 1, 2, 3, 5] : List (Fin 6)).Perm (List.finRange 6))
        jvp? := some fun xs dxs =>
          (MultiheadAttention.jvp (mha := ⟨xs.1, xs.2.1, xs.2.2.1, xs.2.2.2.1⟩)
            (dmha := ⟨dxs.1, dxs.2.1, dxs.2.2.1, dxs.2.2.2.1⟩) (x := xs.2.2.2.2.1)
            (dx := dxs.2.2.2.2.1) (mask := Op.maskOf masking xs.2.2.2.2.2), ()) } :=
  rfl

/-- Along a leading axis the value of `Op.multiheadAttention` at index `i` is its value on the
`i`-th slice of the input. -/
theorem multiheadAttention_forward_dim [Op.Capabilities α] {m : Nat} {rest : Shape}
    {n numHeads dModel headDim : Nat} (h1 : n ≠ 0) (masking : Op.Masking)
    (wq wk wv : Tensor α [numHeads * headDim, dModel]) (wo : Tensor α [dModel, numHeads * headDim])
    (x : Tensor α ((Shape.dim m rest) ++ [n, dModel]))
    (ms : Port.Values α (Op.maskPorts masking [n, n])) :
    (((Op.multiheadAttention (batch := .dim m rest) (numHeads := numHeads) (dModel := dModel)
        (headDim := headDim) h1 masking).rule? (α := α)).get rfl).forward (wq, wk, wv, wo, x, ms) =
      (Tensor.stackLeading fun i =>
        ((((Op.multiheadAttention (batch := rest) (numHeads := numHeads) (dModel := dModel)
          (headDim := headDim) h1 masking).rule? (α := α)).get rfl).forward
            (wq, wk, wv, wo, Tensor.unstack x i, ms)).1, ()) :=
  rfl

/-- Along a leading axis the input's gradient of `Op.multiheadAttention` at index `i` is its input
gradient on the `i`-th slices of the input and of the cotangent. The projection gradients add those
of the sequences in row-major order (`rule?_multiheadAttention`), one entry per sequence
(`MultiheadAttention.batchBackward_scalar`, `MultiheadAttention.batchBackward_dim`). -/
theorem multiheadAttention_backward_dim [Op.Capabilities α] {m : Nat} {rest : Shape}
    {n numHeads dModel headDim : Nat} (h1 : n ≠ 0) (masking : Op.Masking)
    (wq wk wv : Tensor α [numHeads * headDim, dModel]) (wo : Tensor α [dModel, numHeads * headDim])
    (x g : Tensor α ((Shape.dim m rest) ++ [n, dModel]))
    (ms : Port.Values α (Op.maskPorts masking [n, n])) :
    ((((Op.multiheadAttention (batch := .dim m rest) (numHeads := numHeads) (dModel := dModel)
        (headDim := headDim) h1 masking).rule? (α := α)).get rfl).backward (wq, wk, wv, wo, x, ms)
        (g, ())).2.2.2.2.1 =
      Tensor.stackLeading fun i =>
        ((((Op.multiheadAttention (batch := rest) (numHeads := numHeads) (dModel := dModel)
          (headDim := headDim) h1 masking).rule? (α := α)).get rfl).backward
            (wq, wk, wv, wo, Tensor.unstack x i, ms) (Tensor.unstack g i, ())).2.2.2.2.1 := by
  show (MultiheadAttention.batchBackward ⟨wq, wk, wv, wo⟩ (Op.maskOf masking ms) (.dim m rest) x
    g).1 = _
  rw [MultiheadAttention.batchBackward_dim]
  rfl

/-- The rule of `Op.scaledDotProductAttention`. -/
theorem rule?_scaledDotProductAttention [Op.Capabilities α] {batch : Shape}
    {rows keys depth width : Nat}
    (masking : Op.Masking) (schedule : Softmax.Schedule) :
    (Op.scaledDotProductAttention (batch := batch) (rows := rows) (keys := keys)
        (depth := depth) (width := width) masking
    schedule).rule? (α :=
        α) = some
      { forward := fun xs =>
          (Tensor.scaledDotProductAttention xs.1 xs.2.1 xs.2.2.1 xs.2.2.2.1.item
              (Op.maskOf masking xs.2.2.2.2) none schedule, ())
        backward := fun xs g =>
          let gradients :=
              Tensor.scaledDotProductAttentionBackward xs.1 xs.2.1 xs.2.2.1
                  xs.2.2.2.1.item (Op.maskOf masking xs.2.2.2.2) none g.1
          (gradients.1, gradients.2.1, gradients.2.2.1, (), Op.maskTangents masking)
        jvp? := some fun xs dxs =>
          (Tensor.scaledDotProductAttentionJVP xs.1 xs.2.1 xs.2.2.1 xs.2.2.2.1.item
              (Op.maskOf masking xs.2.2.2.2) none dxs.1 dxs.2.1
            dxs.2.2.1 none, ()) } :=
  rfl

end Op

end TorchLean
