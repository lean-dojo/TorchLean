/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder.Sequential
public import TorchLean.NN.Functional
public import TorchLean.NN.Models.Transformer
public import TorchLean.NN.Models.Recurrent.Stack
public import TorchLean.NN.Program
public import TorchLean.NN.ScalarTrainer.GraphOps
public import TorchLean.NN.TypedGraph.GraphM.Smooth
public meta import Lean.Elab.Tactic.Basic

/-!
# Smooth programs

Each theorem here states that recording an `nn.functional` program through the `Ops` instance of
`TypedGraph.GraphM` keeps smoothness (`TypedGraph.GraphM.KeepsSmooth`), at every shape and every
argument variable, so by `TypedGraph.vjp_eq_fderiv_of_keepsSmooth` the reverse pass of a
graph recorded from programs built of them is the adjoint of the derivative of its output. The
Transformer layers are among them: RoPE, the LayerNorm of `Transformer.norm`, the feed-forward
network, the general multi-head attention layer and self-attention, and the encoder and decoder
layers, without dropout or RMS normalization and at every activation that keeps smoothness, and the
encoder layer of `nn.Sequential` at the smooth activations. The `keeps_smooth` tactic proves most of
these. `Transformer.EncoderLayer.vjp_eq_fderiv`, `Transformer.DecoderLayer.vjp_eq_fderiv` and
`nn.Sequential.transformerEncoderLayer.vjp_eq_fderiv` state the reverse-pass theorem of the layers;
the GPT-2 block of `nn.CausalTransformer` is an instance of the last. With
`TypedGraph.backpropVec_eq_fderiv_of_keepsSmooth` the same proofs give the reverse pass of the whole
recorded trace, at a seed over the inputs and every recorded node, and
`Transformer.postNormBlock_backpropVec_eq_fderiv` states it for a post-norm block of any two
sublayers that keep smoothness, each followed by the residual add and a LayerNorm at its own
positive epsilon. The recurrent scans are too: `nn.Layer.scanRows`, `Recurrent.scan` and
`Recurrent.run` keep smoothness when their step does, as the Elman, LSTM and GRU cells do, and
`Recurrent.run.vjp_eq_fderiv` states the reverse-pass theorem of a cell run over a sequence.
-/

@[expose] public section

namespace TorchLean

noncomputable section

namespace TypedGraph.GraphM.KeepsSmooth

variable {Δ : Type} {Γ : List Shape}

/-- Recording an operator whose only output is a value through the `Ops` instance keeps smoothness
where recording it in the typed graph does: `Ops.apply` is the value output of `GraphM.apply`. -/
theorem opsApply {ins : List Port} {s : Shape} (op : Op ins [.value s]) [Op.Supported ℝ op]
    (args : Args ℝ Δ ins) (h : KeepsSmooth (GraphM.apply (Γ := Γ) op args)) :
    KeepsSmooth (Ops.apply (m := WithData ℝ Δ Γ) (α := ℝ) op args) :=
  show KeepsSmooth ((fun outs => outs.1) <$> ((fun v => (v, ())) <$> GraphM.apply op args)) from
    map _ (map _ h)

/-- Recording a smooth operator whose only output is a value through the `Ops` instance, on
arguments that read only value ports, keeps smoothness. -/
theorem opsApply_smooth {ins : List Port} {s : Shape} (op : Op ins [.value s]) [Op.Supported ℝ op]
    (args : Args ℝ Δ ins) (hreads : Port.Args.ReadsOnlyValues ins args) (hop : op.Smooth) :
    KeepsSmooth (Ops.apply (m := WithData ℝ Δ Γ) (α := ℝ) op args) :=
  opsApply op args (apply_smooth op args hreads hop)

/-- Broadcasting unless the shapes agree keeps smoothness. -/
theorem broadcastUnlessSame {s t : Shape} [Shape.BroadcastTo s t] (x : Var s) :
    KeepsSmooth (nn.functional.broadcastTo (m := WithData ℝ Δ Γ) (α := ℝ) (s := s)
      (t := t) x) := by
  unfold nn.functional.broadcastTo
  split
  · exact pure _
  · exact opsApply_smooth _ _ (by trivial) (Op.smooth_broadcast _ _)

/-- Broadcasting both operands to their common shape and applying a smooth operator keeps
smoothness. -/
theorem broadcastBinary {s₁ s₂ t : Shape} [common : Shape.CommonBroadcast s₁ s₂ t]
    {op : Op [.value t, .value t] [.value t]} [Op.Supported ℝ op] (hop : op.Smooth) (x : Var s₁)
    (y : Var s₂) :
    KeepsSmooth (nn.functional.broadcastBinary (m := WithData ℝ Δ Γ) (α := ℝ) op x y) := by
  have : Shape.BroadcastTo s₁ t := ⟨common.left⟩
  have : Shape.BroadcastTo s₂ t := ⟨common.right⟩
  unfold nn.functional.broadcastBinary
  refine bind (broadcastUnlessSame x) fun _ => bind (broadcastUnlessSame y) fun _ => ?_
  exact opsApply_smooth _ _ (by trivial) hop

/-- The broadcasting `add` keeps smoothness. -/
theorem add {s₁ s₂ t : Shape} [Shape.CommonBroadcast s₁ s₂ t] (x : Var s₁) (y : Var s₂) :
    KeepsSmooth (nn.functional.add (m := WithData ℝ Δ Γ) (α := ℝ) x y) :=
  broadcastBinary Op.smooth_add x y

/-- The broadcasting `mul` keeps smoothness. -/
theorem mul {s₁ s₂ t : Shape} [Shape.CommonBroadcast s₁ s₂ t] (x : Var s₁) (y : Var s₂) :
    KeepsSmooth (nn.functional.mul (m := WithData ℝ Δ Γ) (α := ℝ) x y) :=
  broadcastBinary Op.smooth_mul x y

/-- `Option.mapM` of a function that keeps smoothness keeps smoothness. -/
theorem optionMapM {β γ : Type} (f : β → WithData ℝ Δ Γ γ) (hf : ∀ b, KeepsSmooth (f b)) :
    (o : Option β) → KeepsSmooth (o.mapM f)
  | none => by
      rw [Option.mapM_none]
      exact pure _
  | some b => by
      rw [Option.mapM_some]
      exact map _ (hf b)

/-- The activations `geluTanh`, `silu`, `tanh` and `sigmoid` (`Activation.Kind.forward`) keep
smoothness. -/
theorem activation {k : Activation.Kind}
    (hk : k = .geluTanh ∨ k = .silu ∨ k = .tanh ∨ k = .sigmoid) {s : Shape} (x : Var s) :
    KeepsSmooth (k.forward (m := WithData ℝ Δ Γ) (α := ℝ) x) := by
  rcases hk with rfl | rfl | rfl | rfl <;> dsimp only [Activation.Kind.forward]
  · exact opsApply_smooth _ _ (by trivial) Op.smooth_gelu_tanh
  · exact opsApply_smooth _ _ (by trivial) Op.smooth_silu
  · exact opsApply_smooth _ _ (by trivial) Op.smooth_tanh
  · exact opsApply_smooth _ _ (by trivial) Op.smooth_sigmoid

/-- `layerNorm` at a positive epsilon keeps smoothness, at every leading and normalized shape. -/
theorem layerNorm {leading normalized : Shape} (x : Var (leading ++ normalized))
    (weight bias : Var normalized) {eps : ℝ} (heps : 0 < eps) :
    KeepsSmooth (nn.functional.layerNorm (m := WithData ℝ Δ Γ) (α := ℝ) x weight bias eps) := by
  unfold nn.functional.layerNorm
  exact opsApply _ _ (apply_layerNorm _ _ _ _ _ _ _ fun _ =>
    show 0 < (Tensor.scalar eps).item by rwa [Tensor.item_scalar])

/-- Fused self-attention keeps smoothness, with or without an output bias. -/
theorem multiheadAttention {leadingShape : Shape} {n numHeads dModel headDim : Nat} (hN : n ≠ 0)
    (wq wk wv : Var [numHeads * headDim, dModel]) (wo : Var [dModel, numHeads * headDim])
    (x : Var (leadingShape ++ [n, dModel])) (mask : Option (Δ → Tensor Bool [n, n]))
    (outputBias : Option (Var [dModel])) :
    KeepsSmooth (nn.functional.multiheadAttention (m := WithData ℝ Δ Γ) (α := ℝ) hN wq wk wv wo x
      mask outputBias) := by
  unfold nn.functional.multiheadAttention
  dsimp only
  cases mask <;> dsimp only [Op.maskArgs, Op.Masking.of]
  all_goals
    split <;> [refine bind (const _) fun _ => ?_;
      refine bind ?_ fun _ => bind ?_ fun _ => bind ?_ fun _ => ?_]
  all_goals first
    | exact opsApply_smooth _ _ (by trivial) (Op.smooth_reshape _)
    | exact opsApply_smooth _ _ (by trivial) (Op.smooth_multiheadAttention _ _)
    | cases outputBias
      · exact pure _
      · refine bind ?_ fun _ => ?_
        · exact opsApply_smooth _ _ (by trivial) (Op.smooth_broadcast _ _)
        · exact opsApply_smooth _ _ (by trivial) Op.smooth_add

/-- `nn.functional.linear` keeps smoothness, with or without a bias. -/
theorem linear {leadingShape : Shape} {inDim outDim : Nat} (x : Var (leadingShape ++ [inDim]))
    (weight : Var [outDim, inDim]) (bias : Option (Var [outDim])) :
    KeepsSmooth (nn.functional.linear (m := WithData ℝ Δ Γ) (α := ℝ) x weight bias) := by
  unfold nn.functional.linear
  cases bias <;> dsimp only <;> refine bind ?_ fun _ => opsApply_smooth _ _ (by trivial)
    (Op.smooth_linear (lead := leadingShape) (inDim := inDim) (outDim := outDim))
  · exact const _
  · exact pure _

/-- A constant filled from one scalar (`nn.functional.full`) keeps smoothness. -/
theorem full (s : Shape) (c : ℝ) :
    KeepsSmooth (nn.functional.full (m := WithData ℝ Δ Γ) (α := ℝ) s c) := by
  unfold nn.functional.full
  exact bind (const _) fun _ => opsApply_smooth _ _ (by trivial) (Op.smooth_broadcast _ _)

/-- Attention after the score product keeps smoothness without dropout. -/
theorem attentionFromScores {batch : Shape} {rows keys width : Nat}
    (scores : Var (batch ++ [rows, keys])) (value : Var (batch ++ [keys, width]))
    (mask : Option (Δ → Tensor Bool [rows, keys])) (seed : Nat) (training : Bool) :
    KeepsSmooth (nn.functional.attentionFromScores (m := WithData ℝ Δ Γ) (α := ℝ) scores value
      mask none seed training) := by
  unfold nn.functional.attentionFromScores
  cases mask <;>
    exact opsApply_smooth _ _ (by trivial) (Op.smooth_attentionFromScores _ .unweighted)

/-- Scaled dot-product attention in the two-pass schedule keeps smoothness, at every frozen scale
given as data and with or without a mask given as data. -/
theorem scaledDotProductAttention {batch : Shape} {rows keys depth width : Nat}
    (query : Var (batch ++ [rows, depth])) (key : Var (batch ++ [keys, depth]))
    (value : Var (batch ++ [keys, width]))
    (scale : Ops.DataRef (m := WithData ℝ Δ Γ) (α := ℝ) ℝ [])
    (mask : Option (Ops.DataRef (m := WithData ℝ Δ Γ) (α := ℝ) Bool [rows, keys])) :
    KeepsSmooth (Ops.apply (m := WithData ℝ Δ Γ) (α := ℝ)
      (.scaledDotProductAttention (batch := batch) (rows := rows) (keys := keys) (depth := depth)
        (width := width) (Op.Masking.of mask) .twoPass)
      (query, key, value, .data scale, Op.maskArgs mask)) := by
  cases mask <;>
    exact opsApply_smooth _ _ (by trivial) (Op.smooth_scaledDotProductAttention _)

/-- `keeps_smooth` proves `TypedGraph.GraphM.KeepsSmooth p` for a program `p` recorded through
`GraphM`, as far as it can: it splits binds and matches, closes `pure` and constants, and records
each `Ops.apply` of `add`, `sub`, `neg`, `mul`, `tanh`, `sigmoid`, `reshape`, `permute`,
`broadcast`, `cat`, `gather`, `embedding`, `indexAt`, `slice`, `matmul`, `scaledMatmul` (in the
left-fold order), `scaledDotProductAttention` (in the two-pass schedule) or `linear` through its
smoothness theorem. The binds and maps are matched at
reducible transparency, so the inside of `GraphM.apply` is never split. It also records
`nn.functional.add`, `nn.functional.mul`, `nn.functional.linear`, `nn.functional.full`,
`scaledDotProductAttention` with its mask as data and `nn.functional.attentionFromScores` without
dropout, and closes `pure` of a variable whose shape is
the result shape only up to unfolding (unfold `nn.functional.indexSelect` and
`nn.functional.embedding` first for an index selection). Goals it cannot close
(an operator outside this list, a program given as a hypothesis) stay open.
`keeps_smooth [h₁, …, hₙ]` first tries the terms `hᵢ` on each goal at instance transparency, so the
theorems of a program's sublayers close their calls before the tactic tries the other cases. -/
syntax "keeps_smooth" (" [" term,* "]")? : tactic

/-- The first of the terms that proves the goal at instance transparency, for `keeps_smooth`. -/
syntax "keeps_smooth_by " "[" term,* "]" : tactic

public meta section

open Lean Elab Tactic in
/-- Fails unless the goal is `KeepsSmooth (Ops.apply …)`, so that `keeps_smooth` unifies only a
recorded operator with `opsApply_smooth`: unifying any other program with it at default transparency
unfolds the program. -/
elab "keeps_smooth_recorded" : tactic => withMainContext do
  let target ← instantiateMVars (← getMainTarget)
  unless target.isAppOf ``TypedGraph.GraphM.KeepsSmooth &&
      target.appArg!.isAppOf ``Ops.apply do
    throwError "keeps_smooth: the goal is not a recorded operator"

open Lean Elab Tactic in
/-- Fails unless the goal is `KeepsSmooth (f …)` for the constant `f`, so that `keeps_smooth` tries
the theorem of a call of `f` before the theorems of recorded operators on such a call only: unifying
a call with the conclusion of another theorem at default transparency unfolds both programs. -/
elab "keeps_smooth_call " f:ident : tactic => withMainContext do
  let f ← realizeGlobalConstNoOverloadWithInfo f
  let target ← instantiateMVars (← getMainTarget)
  unless target.isAppOf ``TypedGraph.GraphM.KeepsSmooth &&
      target.appArg!.getAppFn.isConstOf f do
    throwError "keeps_smooth: the goal is not a call of {f}"

end

macro_rules
  | `(tactic| keeps_smooth_by [$ts,*]) => do
      let last ← `(tactic| fail "no term proves the goal")
      ts.getElems.foldrM (β := Lean.TSyntax `tactic) (fun t rest => `(tactic| first
        | with_reducible_and_instances exact $t
        | $rest:tactic)) last

macro_rules
  | `(tactic| keeps_smooth) => `(tactic| keeps_smooth [])
  | `(tactic| keeps_smooth [$ts,*]) => `(tactic| ((try dsimp only); repeat' first
  | with_reducible refine TorchLean.TypedGraph.GraphM.KeepsSmooth.bind ?_ fun _ => ?_
  | with_reducible refine TorchLean.TypedGraph.GraphM.KeepsSmooth.map _ ?_
  | keeps_smooth_by [$ts,*]
  | with_reducible_and_instances exact TorchLean.TypedGraph.GraphM.KeepsSmooth.pure _
  | with_reducible_and_instances exact TorchLean.TypedGraph.GraphM.KeepsSmooth.const _
  | with_reducible exact TorchLean.TypedGraph.GraphM.KeepsSmooth.add _ _
  | with_reducible exact TorchLean.TypedGraph.GraphM.KeepsSmooth.mul _ _
  | with_reducible exact TorchLean.TypedGraph.GraphM.KeepsSmooth.linear _ _ _
  | split
  | (keeps_smooth_recorded
     refine TorchLean.TypedGraph.GraphM.KeepsSmooth.opsApply_smooth _ _ (by trivial) ?_
     first
      | exact Op.smooth_add
      | exact Op.smooth_sub
      | exact Op.smooth_neg
      | exact Op.smooth_mul
      | exact Op.smooth_tanh
      | exact Op.smooth_sigmoid
      | exact Op.smooth_reshape _
      | exact Op.smooth_permute _ _ _
      | exact Op.smooth_broadcast _ _
      | exact Op.smooth_cat _ _
      | exact Op.smooth_gather _ _ _
      | exact Op.smooth_embedding
      | exact Op.smooth_indexAt _ _
      | exact Op.smooth_slice _ _ _ _ _
      | exact Op.smooth_matmul _ _ _ _ _ _ _ (Tensor.ReduceOrder.covers_leftFold _)
      | exact Op.smooth_scaledMatmul _ _ _ _ _ _ _ (Tensor.ReduceOrder.covers_leftFold _)
      | exact Op.smooth_scaledDotProductAttention _
      | exact Op.smooth_linear)
  | (keeps_smooth_call TorchLean.nn.functional.attentionFromScores
     exact TorchLean.TypedGraph.GraphM.KeepsSmooth.attentionFromScores _ _ _ _ _)
  | exact TorchLean.TypedGraph.GraphM.KeepsSmooth.scaledDotProductAttention _ _ _ _ _
  | exact TorchLean.TypedGraph.GraphM.KeepsSmooth.full _ _
  | exact TorchLean.TypedGraph.GraphM.KeepsSmooth.pure _))

/-- RoPE (`nn.Layer.RoPE.rotate`) keeps smoothness, at every table and shape. -/
theorem ropeRotate (batchShape : Shape) {sequenceLength headWidth : Nat}
    (cos sin : Var [sequenceLength, headWidth])
    (x : Var (batchShape ++ [sequenceLength, headWidth])) :
    KeepsSmooth (nn.Layer.RoPE.rotate (m := WithData ℝ Δ Γ) (α := ℝ) batchShape cos sin x) := by
  unfold nn.Layer.RoPE.rotate nn.functional.indexSelect nn.functional.embedding
  keeps_smooth

/-- The LayerNorm of a Transformer sublayer (`Transformer.norm` without RMS normalization) at a
positive epsilon keeps smoothness. -/
theorem transformerNorm {modelWidth batch length : Nat}
    (scale : Var [modelWidth]) (bias : Option (Var [modelWidth]))
    (x : Var [batch, length, modelWidth]) {eps : ℝ} (heps : 0 < eps) :
    KeepsSmooth (Transformer.norm (m := WithData ℝ Δ Γ) (α := ℝ) false scale bias x eps) := by
  unfold Transformer.norm
  simp only [Bool.false_eq_true, ↓reduceIte]
  cases bias
  · exact bind (const _) fun _ => layerNorm _ _ _ heps
  · exact bind (pure _) fun _ => layerNorm _ _ _ heps

/-- The feed-forward network of a Transformer layer without dropout keeps smoothness, at every
activation that keeps smoothness. -/
theorem feedForward {modelWidth feedForwardWidth rows : Nat}
    (ff : Transformer.FeedForward Var modelWidth feedForwardWidth)
    (activation : ∀ {s : Shape}, Var s → WithData ℝ Δ Γ (Var s))
    (hact : ∀ {s : Shape} (x : Var s), KeepsSmooth (activation x)) (x : Var [rows, modelWidth])
    (seed : Nat) (training : Bool) :
    KeepsSmooth (ff.forward (m := WithData ℝ Δ Γ) (α := ℝ) activation x none seed training) := by
  unfold Transformer.FeedForward.forward
  keeps_smooth [hact _]

/-- The feed-forward network of a Transformer layer without dropout on every position of a stream
keeps smoothness, at every activation that keeps smoothness. -/
theorem feedForwardPositions {modelWidth feedForwardWidth batch length : Nat}
    (ff : Transformer.FeedForward Var modelWidth feedForwardWidth)
    (activation : ∀ {s : Shape}, Var s → WithData ℝ Δ Γ (Var s))
    (hact : ∀ {s : Shape} (x : Var s), KeepsSmooth (activation x))
    (x : Var [batch, length, modelWidth]) (seed : Nat) (training : Bool) :
    KeepsSmooth (ff.forwardPositions (m := WithData ℝ Δ Γ) (α := ℝ) activation x none seed
      training) := by
  unfold Transformer.FeedForward.forwardPositions
  refine bind ?_ fun _ => bind (feedForward ff activation hact _ seed training) fun _ => ?_
  all_goals exact opsApply_smooth _ _ (by trivial) (Op.smooth_reshape _)

/-- Repeating each key and value head for the query heads that share it
(`nn.Layer.MultiheadAttention.expandHeads`) keeps smoothness, at every head count and shape. -/
theorem expandHeads {batch keyValueHeads heads length headWidth : Nat}
    (h : keyValueHeads ∣ heads) (x : Var [batch, keyValueHeads, length, headWidth]) :
    KeepsSmooth (nn.Layer.MultiheadAttention.expandHeads (m := WithData ℝ Δ Γ) (α := ℝ) h x) := by
  unfold nn.Layer.MultiheadAttention.expandHeads
  split
  · keeps_smooth
  · keeps_smooth

/-- The general multi-head attention layer (`nn.Layer.MultiheadAttention.forward`) without dropout
keeps smoothness, at every choice of input, output and score biases, RoPE tables, scale, mask,
number of key and value heads and shape. -/
theorem multiheadAttentionForward {batch n keys modelWidth heads headWidth keyValueHeads : Nat}
    (queryWeight : Var [heads * headWidth, modelWidth])
    (keyWeight valueWeight : Var [keyValueHeads * headWidth, modelWidth])
    (outputWeight : Var [modelWidth, heads * headWidth])
    (queryBias : Option (Var [heads * headWidth]))
    (keyBias valueBias : Option (Var [keyValueHeads * headWidth]))
    (outputBias : Option (Var [modelWidth])) (query : Var [batch, n, modelWidth])
    (keyValue : Var [batch, keys, modelWidth]) (mask : Option (Tensor Bool [n, keys]))
    (seed : Nat) (training : Bool)
    (rope : Option ((Var [n, headWidth] × Var [n, headWidth]) ×
      (Var [keys, headWidth] × Var [keys, headWidth])))
    (scoreBias : Option (Var [heads, n, keys])) (scale : Option ℝ)
    (hGroups : keyValueHeads ∣ heads) :
    KeepsSmooth (nn.Layer.MultiheadAttention.forward (m := WithData ℝ Δ Γ) (α := ℝ) queryWeight
      keyWeight valueWeight outputWeight queryBias keyBias valueBias outputBias none query keyValue
      mask seed training rope scoreBias scale hGroups) := by
  unfold nn.Layer.MultiheadAttention.forward nn.Layer.MultiheadAttention.attend
    nn.Layer.MultiheadAttention.projectHeads
  keeps_smooth [ropeRotate _ _ _ _, expandHeads _ _]

/-- Self-attention (`nn.Layer.MultiheadAttention.selfAttention`) without dropout keeps
smoothness, on both of its paths (the fused `multiheadAttention` operator and the general layer), at
every choice of biases, RoPE tables, score bias, scale, mask, number of key and value heads and
shape. -/
theorem selfAttention {batch n modelWidth heads headWidth keyValueHeads : Nat}
    (parameters : nn.Layer.MultiheadAttention.Parameters Var modelWidth heads headWidth
      keyValueHeads)
    (input : Var [batch, n, modelWidth]) (mask : Option (Tensor Bool [n, n])) (seed : Nat)
    (training : Bool) (rope : Option (Var [n, headWidth] × Var [n, headWidth]))
    (scoreBias : Option (Var [heads, n, n])) (scale : Option ℝ) :
    KeepsSmooth (nn.Layer.MultiheadAttention.selfAttention (m := WithData ℝ Δ Γ) (α := ℝ)
      parameters none input mask seed training rope scoreBias scale) := by
  unfold nn.Layer.MultiheadAttention.selfAttention
  split
  · exact multiheadAttention _ _ _ _ _ _ _ _
  · exact multiheadAttentionForward _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

/-- The parameters of `Layer.multiheadAttention` read from its state
(`nn.Layer.MultiheadAttention.parameters`) keep smoothness, with the key and value projections at
the key-value width, at every choice of biases, RoPE tables, head counts and shape. -/
theorem attentionParameters (length modelWidth heads headWidth keyValueHeads : Nat)
    (inputBias outputBias rotary : Bool)
    (state : Pack Var (nn.Layer.MultiheadAttention.stateShapes length modelWidth heads headWidth
      keyValueHeads inputBias outputBias rotary)) :
    KeepsSmooth (nn.Layer.MultiheadAttention.parameters (m := WithData ℝ Δ Γ) (α := ℝ) length
      modelWidth heads headWidth keyValueHeads inputBias outputBias rotary state) := by
  unfold nn.Layer.MultiheadAttention.parameters
  keeps_smooth

/-- A Transformer encoder layer (`Transformer.EncoderLayer.forward`) without dropout and RMS
normalization, at a positive epsilon, keeps smoothness, in either order of normalization, at every
activation that keeps smoothness and at every mask, RoPE table, position bias, scale, number of key
and value heads and shape. -/
theorem encoderLayer {headCount modelWidth headWidth feedForwardWidth batch length
      keyValueHeads : Nat}
    (layer : Transformer.EncoderLayer Var headCount modelWidth headWidth feedForwardWidth
      keyValueHeads)
    (source : Var [batch, length, modelWidth]) (mask : Option (Tensor Bool [length, length]))
    (normalizeFirst : Bool) (activation : ∀ {s : Shape}, Var s → WithData ℝ Δ Γ (Var s))
    (hact : ∀ {s : Shape} (x : Var s), KeepsSmooth (activation x)) (training : Bool)
    (seed₁ seed₂ seed₃ seed₄ : Nat)
    (rope : Option (Var [length, headWidth] × Var [length, headWidth]))
    (positionBias : Option (Var [headCount, length, length])) (scale : Option ℝ) {eps : ℝ}
    (heps : 0 < eps) :
    KeepsSmooth (Transformer.EncoderLayer.forward (m := WithData ℝ Δ Γ) (α := ℝ) layer
      source mask normalizeFirst false activation training none none none seed₁ seed₂ seed₃ seed₄
      rope positionBias scale eps) := by
  unfold Transformer.EncoderLayer.forward
  keeps_smooth [transformerNorm _ _ _ heps, selfAttention _ _ _ _ _ _ _ _,
    feedForwardPositions _ _ hact _ _ _]

/-- A Transformer decoder layer (`Transformer.DecoderLayer.forward`) without RMS normalization, at a
positive epsilon, keeps smoothness, in either order of normalization, at every activation that keeps
smoothness and at every target and memory mask, position bias, scale and shape. -/
theorem decoderLayer {headCount modelWidth headWidth feedForwardWidth batch targetLength
      memoryLength : Nat}
    (layer : Transformer.DecoderLayer Var headCount modelWidth headWidth feedForwardWidth)
    (target : Var [batch, targetLength, modelWidth])
    (memory : Var [batch, memoryLength, modelWidth])
    (targetMask : Option (Tensor Bool [targetLength, targetLength]))
    (memoryMask : Option (Tensor Bool [targetLength, memoryLength])) (normalizeFirst : Bool)
    (activation : ∀ {s : Shape}, Var s → WithData ℝ Δ Γ (Var s))
    (hact : ∀ {s : Shape} (x : Var s), KeepsSmooth (activation x))
    (positionBias : Option (Var [headCount, targetLength, targetLength])) (scale : Option ℝ)
    {eps : ℝ} (heps : 0 < eps) :
    KeepsSmooth (Transformer.DecoderLayer.forward (m := WithData ℝ Δ Γ) (α := ℝ) layer
      target memory targetMask memoryMask normalizeFirst false activation positionBias scale
      eps) := by
  unfold Transformer.DecoderLayer.forward
  keeps_smooth [transformerNorm _ _ _ heps, selfAttention _ _ _ _ _ _ _ _,
    multiheadAttentionForward _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _,
    feedForwardPositions _ _ hact _ _ _]

/-- The Transformer encoder layer of `nn.Sequential` (`Sequential.transformerEncoderLayer.forward`)
without dropout and RMS normalization keeps smoothness, at the activations `geluTanh`, `silu`,
`tanh` and `sigmoid` and every positive normalization epsilon, with or without RoPE, grouped key
and value heads, biases and a gated feed-forward network, in either order of normalization, and at
every mask, seed, mode, state and shape. -/
theorem transformerEncoderLayer (config : nn.TransformerEncoderLayer.Config)
    (hrms : config.rmsNorm = false) (hdropout : config.dropout? = none)
    (hattentionDropout : config.attentionDropout? = none)
    (hfeedForwardDropout : config.feedForwardDropout? = none)
    (hact : config.activation = .geluTanh ∨ config.activation = .silu ∨
      config.activation = .tanh ∨ config.activation = .sigmoid)
    (hepsilon : 0 < config.normEpsilon)
    {batch sequenceLength modelWidth : Nat}
    (mask : Option (Tensor Bool [sequenceLength, sequenceLength])) (seed₁ seed₂ seed₃ seed₄ : Nat)
    (mode : nn.Mode)
    (attentionState : Pack Var
      (nn.Sequential.transformerEncoderLayer.attentionShapes sequenceLength modelWidth config))
    (norm1 norm2 : Pack Var
      (nn.Sequential.transformerEncoderLayer.normShapes modelWidth !config.rmsNorm))
    (feedForward : Pack Var (nn.Sequential.transformerEncoderLayer.feedForwardShapes modelWidth
      config.feedForwardWidth config.gatedFeedForward))
    (input : Var [batch, sequenceLength, modelWidth]) :
    KeepsSmooth (nn.Sequential.transformerEncoderLayer.forward (m := WithData ℝ Δ Γ) (α := ℝ)
      config mask seed₁ seed₂ seed₃ seed₄ mode attentionState norm1 norm2 feedForward input) := by
  obtain ⟨_, _, _, act, dropout?, _, _, _, attentionDropout?, feedForwardDropout?, _, _, _,
    _, rmsNorm, _, normEpsilon⟩ := config
  dsimp only at hrms hdropout hattentionDropout hfeedForwardDropout hact hepsilon
  subst hrms hdropout hattentionDropout hfeedForwardDropout
  have heps : (0 : ℝ) < Rat.cast normEpsilon := Rat.cast_pos.2 hepsilon
  unfold nn.Sequential.transformerEncoderLayer.forward
  refine bind (attentionParameters _ _ _ _ _ _ _ _ _) fun _ => ?_
  split
  · exact const _
  · keeps_smooth [encoderLayer _ _ _ _ _ (fun x => activation hact x) _ _ _ _ _ _ _ _ heps]

/-- Reading the rows of a leading axis by the traversal `TorchLean.splitBatch` keeps smoothness
when each of its slices and reshapes does. -/
theorem splitBatchWith {σ : Shape}
    (slice : ∀ {n : Nat}, Var (.dim n σ) → (start len : Nat) → (h : start + len ≤ n) →
      WithData ℝ Δ Γ (Var (.dim len σ)))
    (reshape : ∀ {s₁ s₂ : Shape}, Var s₁ → Shape.size s₁ = Shape.size s₂ →
      WithData ℝ Δ Γ (Var s₂))
    (hslice : ∀ {n : Nat} (x : Var (.dim n σ)) (start len : Nat) (h : start + len ≤ n),
      KeepsSmooth (slice x start len h))
    (hreshape : ∀ {s₁ s₂ : Shape} (x : Var s₁) (h : Shape.size s₁ = Shape.size s₂),
      KeepsSmooth (reshape x h)) :
    ∀ {n : Nat} (x : Var (.dim n σ)), KeepsSmooth (TorchLean.splitBatch slice reshape x) := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro x
    match n, x, ih with
    | 0, _, _ =>
      rw [TorchLean.splitBatch.eq_1]
      exact pure _
    | 1, x, _ =>
      rw [TorchLean.splitBatch.eq_2]
      exact bind (hreshape _ _) fun _ => pure _
    | k + 2, x, ih =>
      rw [TorchLean.splitBatch.eq_3]
      exact bind (hslice _ _ _ _) fun _ => bind (hslice _ _ _ _) fun _ =>
        bind (ih _ (by omega) _) fun _ => bind (ih _ (by omega) _) fun _ => pure _

/-- Reading the rows of a leading axis (`Ops.splitBatch`) keeps smoothness. -/
theorem splitBatch {σ : Shape} {n : Nat} (x : Var (Shape.dim n σ)) :
    KeepsSmooth (Ops.splitBatch (m := WithData ℝ Δ Γ) (α := ℝ) x) := by
  unfold Ops.splitBatch
  exact splitBatchWith _ _
    (fun _ _ _ _ => map _ (opsApply_smooth _ _ (by trivial) (Op.smooth_slice _ _ _ _ _)))
    (fun _ _ => opsApply_smooth _ _ (by trivial) (Op.smooth_reshape _)) x

/-- Stacking recorded rows along a leading axis (`nn.Layer.stackRows`) keeps smoothness. -/
theorem stackRows {rows : Nat} {tail : Shape} (row : Fin rows → Var (Shape.dim 1 tail)) :
    (start count : Nat) → (hRange : start + count ≤ rows) → (hCount : 0 < count) →
      KeepsSmooth (nn.Layer.stackRows (m := WithData ℝ Δ Γ) (α := ℝ) row start count hRange
        hCount)
  | start, 1, hRange, hCount => by
      rw [nn.Layer.stackRows]
      exact pure _
  | start, count + 2, hRange, hCount => by
      rw [nn.Layer.stackRows]
      refine bind (stackRows row _ _ _ _) fun _ => bind (stackRows row _ _ _ _) fun _ =>
        bind (opsApply_smooth _ _ (by trivial) (Op.smooth_cat _ _)) fun _ => pure _
  termination_by _ count => count

/-- Running a step that keeps smoothness at each leading index (`nn.Layer.collectRows`) keeps
smoothness. -/
theorem collectRows {State : Type} {rows : Nat} {tail : Shape}
    (step : Fin rows → State → WithData ℝ Δ Γ (State × Var tail))
    (hstep : ∀ t state, KeepsSmooth (step t state)) :
    (index : Nat) → (hIndex : index ≤ rows) → (state : State) →
      (acc : Array (Var (Shape.dim 1 tail))) → (hAcc : acc.size = index) →
      KeepsSmooth (nn.Layer.collectRows (m := WithData ℝ Δ Γ) (α := ℝ) step index hIndex state
        acc hAcc)
  | index, hIndex, state, acc, hAcc => by
      rw [nn.Layer.collectRows]
      split
      next hLt =>
        refine bind (hstep _ _) fun p => ?_
        obtain ⟨next, value⟩ := p
        exact bind (opsApply_smooth _ _ (by trivial) (Op.smooth_reshape _)) fun _ =>
          collectRows step hstep (index + 1) hLt next _ _
      next => exact pure _
  termination_by index => rows - index

/-- Scanning a step that keeps smoothness over a leading axis (`nn.Layer.scanRows`) keeps
smoothness. -/
theorem scanRows {State : Type} {rows : Nat} {tail : Shape} (initial : State)
    (step : Fin rows → State → WithData ℝ Δ Γ (State × Var tail))
    (hstep : ∀ t state, KeepsSmooth (step t state)) :
    KeepsSmooth (nn.Layer.scanRows (m := WithData ℝ Δ Γ) (α := ℝ) initial step) := by
  unfold nn.Layer.scanRows
  refine bind (collectRows step hstep _ _ _ _ _) fun p => ?_
  obtain ⟨stepRows, final⟩ := p
  dsimp only
  split
  · exact bind (stackRows _ _ _ _ _) fun _ => pure _
  · exact bind (const _) fun _ => pure _

/-- Scanning a step that keeps smoothness over the rows of a sequence (`Recurrent.scan`) keeps
smoothness. -/
theorem recurrentScan {State : Type} {length : Nat} {σ τ : Shape}
    (step : Var σ → State → WithData ℝ Δ Γ (State × Var τ))
    (hstep : ∀ x state, KeepsSmooth (step x state)) (initial : State)
    (inputs : Var (Shape.dim length σ)) :
    KeepsSmooth (Recurrent.scan (m := WithData ℝ Δ Γ) (α := ℝ) step initial inputs) := by
  unfold Recurrent.scan
  exact bind (splitBatch inputs) fun _ => scanRows _ _ fun _ state => hstep _ state

/-- Running a recurrent cell whose step keeps smoothness over a sequence (`Recurrent.run`) keeps
smoothness. -/
theorem recurrentRun {State : Type} {length inputWidth hiddenWidth : Nat}
    (cell : Recurrent.Cell (WithData ℝ Δ Γ) ℝ State inputWidth hiddenWidth)
    (hcell : ∀ x state, KeepsSmooth (cell.step x state)) (initial : State)
    (inputs : Var [length, inputWidth]) :
    KeepsSmooth (Recurrent.run cell initial inputs) := by
  unfold Recurrent.run
  exact recurrentScan _ (fun x state => bind (hcell x state) fun _ => pure _) initial inputs

/-- The Elman RNN cell (`nn.Layer.rnnCell`) keeps smoothness, at every leading shape. -/
theorem rnnCell {lead : Shape} {inputWidth hiddenWidth : Nat}
    (params : Pack Var (nn.Layer.rnnCellShapes inputWidth hiddenWidth))
    (input : Var (lead ++ [inputWidth])) (previous : Var (lead ++ [hiddenWidth])) :
    KeepsSmooth (nn.Layer.rnnCell (m := WithData ℝ Δ Γ) (α := ℝ) params input previous) := by
  unfold nn.Layer.rnnCell nn.functional.catAfter
  keeps_smooth

/-- The LSTM cell (`nn.Layer.lstmCell`) keeps smoothness, at every leading shape. -/
theorem lstmCell {lead : Shape} {inputWidth hiddenWidth : Nat}
    (params : Pack Var (nn.Layer.lstmCellShapes inputWidth hiddenWidth))
    (input : Var (lead ++ [inputWidth]))
    (previous : Var (lead ++ [hiddenWidth]) × Var (lead ++ [hiddenWidth])) :
    KeepsSmooth (nn.Layer.lstmCell (m := WithData ℝ Δ Γ) (α := ℝ) params input previous) := by
  unfold nn.Layer.lstmCell nn.functional.catAfter
  keeps_smooth

/-- The GRU cell (`nn.Layer.gruCell`) keeps smoothness under both conventions, at every leading
shape. -/
theorem gruCell (convention : GRU.Convention) {lead : Shape} {inputWidth hiddenWidth : Nat}
    (params : Pack Var (nn.Layer.gruCellShapes convention inputWidth hiddenWidth))
    (input : Var (lead ++ [inputWidth])) (previous : Var (lead ++ [hiddenWidth])) :
    KeepsSmooth (nn.Layer.gruCell (m := WithData ℝ Δ Γ) (α := ℝ) convention params input
      previous) := by
  unfold nn.Layer.gruCell nn.Layer.gruBlend nn.functional.catAfter nn.functional.narrowAfter
  keeps_smooth

end TypedGraph.GraphM.KeepsSmooth

open TypedGraph.GraphM in
/-- The reverse pass of every graph lowered from a Transformer encoder layer without dropout and RMS
normalization, at a positive epsilon and an activation that keeps smoothness, is the adjoint of the
derivative of its output, at every RoPE table, input, environment and seed. -/
theorem Transformer.EncoderLayer.vjp_eq_fderiv {Δ : Type} {Γ : List Shape}
    {headCount modelWidth headWidth feedForwardWidth batch length : Nat}
    (layer : Transformer.EncoderLayer Var headCount modelWidth headWidth feedForwardWidth)
    (source : Var [batch, length, modelWidth]) (mask : Option (Tensor Bool [length, length]))
    (normalizeFirst : Bool) (activation : ∀ {s : Shape}, Var s → WithData ℝ Δ Γ (Var s))
    (hact : ∀ {s : Shape} (x : Var s), KeepsSmooth (activation x)) (training : Bool)
    (seed₁ seed₂ seed₃ seed₄ : Nat)
    (rope : Option (Var [length, headWidth] × Var [length, headWidth]))
    (positionBias : Option (Var [headCount, length, length])) (scale : Option ℝ) {eps : ℝ}
    (heps : 0 < eps) {graph : TypedGraph ℝ Γ [batch, length, modelWidth] Δ}
    (hlower : TypedGraph.lower (Transformer.EncoderLayer.forward (m := WithData ℝ Δ Γ)
      (α := ℝ) layer source mask normalizeFirst false activation training none none none
      seed₁ seed₂ seed₃ seed₄ rope positionBias scale eps) = .ok graph)
    (inputs : TensorPack ℝ Γ) (data : Δ) (seed : Tensor ℝ [batch, length, modelWidth]) :
    TensorPack.toVec (graph.vjp inputs data seed) =
      (fderiv ℝ (fun x => Tensor.toVec (graph.forward (TensorPack.ofVec x) data))
        (TensorPack.toVec inputs)).adjoint (Tensor.toVec seed) :=
  TypedGraph.vjp_eq_fderiv_of_keepsSmooth
    (KeepsSmooth.encoderLayer layer source mask normalizeFirst activation hact training
      seed₁ seed₂ seed₃ seed₄ rope positionBias scale heps) hlower inputs data seed

open TypedGraph.GraphM in
/-- The reverse pass of every graph lowered from a Transformer decoder layer without RMS
normalization, at a positive epsilon and an activation that keeps smoothness, is the adjoint of the
derivative of its output, at every input, environment and seed. -/
theorem Transformer.DecoderLayer.vjp_eq_fderiv {Δ : Type} {Γ : List Shape}
    {headCount modelWidth headWidth feedForwardWidth batch targetLength memoryLength : Nat}
    (layer : Transformer.DecoderLayer Var headCount modelWidth headWidth feedForwardWidth)
    (target : Var [batch, targetLength, modelWidth])
    (memory : Var [batch, memoryLength, modelWidth])
    (targetMask : Option (Tensor Bool [targetLength, targetLength]))
    (memoryMask : Option (Tensor Bool [targetLength, memoryLength])) (normalizeFirst : Bool)
    (activation : ∀ {s : Shape}, Var s → WithData ℝ Δ Γ (Var s))
    (hact : ∀ {s : Shape} (x : Var s), KeepsSmooth (activation x))
    (positionBias : Option (Var [headCount, targetLength, targetLength])) (scale : Option ℝ)
    {eps : ℝ} (heps : 0 < eps) {graph : TypedGraph ℝ Γ [batch, targetLength, modelWidth] Δ}
    (hlower : TypedGraph.lower (Transformer.DecoderLayer.forward (m := WithData ℝ Δ Γ)
      (α := ℝ) layer target memory targetMask memoryMask normalizeFirst false activation
      positionBias scale eps) = .ok graph)
    (inputs : TensorPack ℝ Γ) (data : Δ) (seed : Tensor ℝ [batch, targetLength, modelWidth]) :
    TensorPack.toVec (graph.vjp inputs data seed) =
      (fderiv ℝ (fun x => Tensor.toVec (graph.forward (TensorPack.ofVec x) data))
        (TensorPack.toVec inputs)).adjoint (Tensor.toVec seed) :=
  TypedGraph.vjp_eq_fderiv_of_keepsSmooth
    (KeepsSmooth.decoderLayer layer target memory targetMask memoryMask normalizeFirst
      activation hact positionBias scale heps) hlower inputs data seed

open TypedGraph.GraphM in
/-- The reverse pass of the whole trace of every graph lowered from a post-norm block is the adjoint
of the derivative of the trace's evaluation. The block runs two sublayers, each followed by the
residual add and a LayerNorm at its own positive epsilon. The theorem holds at every two sublayers
that keep smoothness, input, environment and seed over the inputs and every recorded node. The
sublayers can be self-attention with a score bias (`KeepsSmooth.selfAttention`), the position-wise
feed-forward network, or an affine map of the whole stream that mixes positions
(`nn.functional.linear` on the stream reshaped to one row). The block is the program in `hlower`,
not a definition, since no TorchLean layer runs a block of two arbitrary sublayers; a caller's block
that unfolds to it meets `hlower` after `unfold`. -/
theorem Transformer.postNormBlock_backpropVec_eq_fderiv {Δ : Type} {Γ : List Shape}
    {modelWidth batch length : Nat}
    (attention feedForward :
      Var [batch, length, modelWidth] → WithData ℝ Δ Γ (Var [batch, length, modelWidth]))
    (hattention : ∀ x, KeepsSmooth (attention x))
    (hfeedForward : ∀ x, KeepsSmooth (feedForward x)) (scale₁ scale₂ : Var [modelWidth])
    (bias₁ bias₂ : Option (Var [modelWidth])) (x : Var [batch, length, modelWidth])
    {eps₁ eps₂ : ℝ} (heps₁ : 0 < eps₁) (heps₂ : 0 < eps₂)
    {graph : TypedGraph ℝ Γ [batch, length, modelWidth] Δ}
    (hlower : TypedGraph.lower (do
      let add (x y : Var [batch, length, modelWidth]) :=
        Ops.apply (m := WithData ℝ Δ Γ) (α := ℝ) (.add (s := [batch, length, modelWidth]))
          (x, y, ())
      let y ← Transformer.norm (m := WithData ℝ Δ Γ) (α := ℝ) false scale₁ bias₁
        (← add x (← attention x)) eps₁
      Transformer.norm (m := WithData ℝ Δ Γ) (α := ℝ) false scale₂ bias₂
        (← add y (← feedForward y)) eps₂) = .ok graph)
    (data : Δ) (xV : CtxVec Γ) (seedV : CtxVec (Γ ++ graph.nodeShapes)) :
    graph.nodes.backpropVec data xV seedV =
      (fderiv ℝ (graph.nodes.evalVec data) xV).adjoint seedV :=
  TypedGraph.backpropVec_eq_fderiv_of_keepsSmooth
    (by keeps_smooth [hattention _, hfeedForward _, KeepsSmooth.transformerNorm _ _ _ heps₁,
      KeepsSmooth.transformerNorm _ _ _ heps₂])
    hlower data xV seedV

open TypedGraph.GraphM in
/-- The reverse pass of every graph lowered from the Transformer encoder layer of `nn.Sequential`
without dropout and RMS normalization, at the activations `geluTanh`, `silu`, `tanh` and `sigmoid`
and every positive normalization epsilon, is the adjoint of the derivative of its output, with or
without RoPE, grouped key and value heads, biases and a gated feed-forward network, at every mask,
seed, mode, state, input and environment. The GPT-2 block (`nn.CausalTransformer`) is the instance
with the causal mask. -/
theorem nn.Sequential.transformerEncoderLayer.vjp_eq_fderiv {Δ : Type} {Γ : List Shape}
    (config : nn.TransformerEncoderLayer.Config) (hrms : config.rmsNorm = false)
    (hdropout : config.dropout? = none) (hattentionDropout : config.attentionDropout? = none)
    (hfeedForwardDropout : config.feedForwardDropout? = none)
    (hact : config.activation = .geluTanh ∨ config.activation = .silu ∨
      config.activation = .tanh ∨ config.activation = .sigmoid)
    (hepsilon : 0 < config.normEpsilon)
    {batch sequenceLength modelWidth : Nat}
    (mask : Option (Tensor Bool [sequenceLength, sequenceLength])) (seed₁ seed₂ seed₃ seed₄ : Nat)
    (mode : nn.Mode)
    (attentionState : Pack Var
      (nn.Sequential.transformerEncoderLayer.attentionShapes sequenceLength modelWidth config))
    (norm1 norm2 : Pack Var
      (nn.Sequential.transformerEncoderLayer.normShapes modelWidth !config.rmsNorm))
    (feedForward : Pack Var (nn.Sequential.transformerEncoderLayer.feedForwardShapes modelWidth
      config.feedForwardWidth config.gatedFeedForward))
    (input : Var [batch, sequenceLength, modelWidth])
    {graph : TypedGraph ℝ Γ [batch, sequenceLength, modelWidth] Δ}
    (hlower : TypedGraph.lower (nn.Sequential.transformerEncoderLayer.forward
      (m := WithData ℝ Δ Γ) (α := ℝ) config mask seed₁ seed₂ seed₃ seed₄ mode attentionState norm1
      norm2 feedForward input) = .ok graph)
    (inputs : TensorPack ℝ Γ) (data : Δ) (seed : Tensor ℝ [batch, sequenceLength, modelWidth]) :
    TensorPack.toVec (graph.vjp inputs data seed) =
      (fderiv ℝ (fun x => Tensor.toVec (graph.forward (TensorPack.ofVec x) data))
        (TensorPack.toVec inputs)).adjoint (Tensor.toVec seed) :=
  TypedGraph.vjp_eq_fderiv_of_keepsSmooth
    (KeepsSmooth.transformerEncoderLayer config hrms hdropout hattentionDropout
      hfeedForwardDropout hact hepsilon mask seed₁ seed₂ seed₃ seed₄ mode attentionState norm1 norm2
      feedForward input) hlower inputs data seed

open TypedGraph.GraphM in
/-- The reverse pass of every graph lowered from the hidden stream of a recurrent cell run over a
sequence (`Recurrent.run`), when the cell's step keeps smoothness, is the adjoint of the
derivative of its output, at every initial state, input, environment and seed. -/
theorem Recurrent.run.vjp_eq_fderiv {Δ : Type} {Γ : List Shape} {State : Type}
    {length inputWidth hiddenWidth : Nat}
    (cell : Recurrent.Cell (WithData ℝ Δ Γ) ℝ State inputWidth hiddenWidth)
    (hcell : ∀ x state, KeepsSmooth (cell.step x state)) (initial : State)
    (sequence : Var [length, inputWidth]) {graph : TypedGraph ℝ Γ [length, hiddenWidth] Δ}
    (hlower : TypedGraph.lower (Prod.fst <$> Recurrent.run cell initial sequence) =
      .ok graph)
    (inputs : TensorPack ℝ Γ) (data : Δ) (seed : Tensor ℝ [length, hiddenWidth]) :
    TensorPack.toVec (graph.vjp inputs data seed) =
      (fderiv ℝ (fun x => Tensor.toVec (graph.forward (TensorPack.ofVec x) data))
        (TensorPack.toVec inputs)).adjoint (Tensor.toVec seed) :=
  TypedGraph.vjp_eq_fderiv_of_keepsSmooth
    (KeepsSmooth.map _ (KeepsSmooth.recurrentRun cell hcell initial sequence)) hlower inputs data
    seed

end

end TorchLean
