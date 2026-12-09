/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Layer
public import TorchLean.NN.Functional
public import TorchLean.NN.Layer.Optional
public import TorchLean.NN.Layer.RoPE

/-!
# Attention layers

`Layer.multiheadAttention` is multi-head self-attention with optional projection biases, optional
dropout on the attention probabilities, optional rotary position embedding (RoPE) of the queries
and keys, and optional grouped-query attention (GQA), in which fewer key and value heads are each
shared by a group of query heads. Its forward pass is `MultiheadAttention.selfAttention` of the
`MultiheadAttention.Parameters` in its state: without input biases, dropout and RoPE the registered
operator through `functional.multiheadAttention`, and otherwise `MultiheadAttention.forward`, which
also covers cross-attention, with the queries from one input and the keys and values from another.
The encoder and decoder layers of `TorchLean.Transformer` run the same functions. Each projection
is one `functional.linear` with its weight `[out, in]`, as for every linear map. GQA repeats the
rows of each key and value head of the projection weights (and biases) for its group, which
produces the keys and values of `repeat_kv` in LLaMA's reference code. Over `ℝ`,
`MultiheadAttention.forward_eq_multiheadAttention` (`TorchLean/NN/Layer/Attention/Correctness.lean`)
proves that `MultiheadAttention.forward` as
self-attention without biases and dropout returns the forward of `Op.multiheadAttention`.
-/

@[expose] public section

namespace TorchLean
namespace nn.Layer

open TorchLean.Tensor
open Ops

namespace MultiheadAttention

/--
The weights and biases of a multi-head attention, each a `T` of its shape: the query, key and value
projections to `heads * headWidth` features, the output projection back to `modelWidth`, each
weight `[out, in]` as a linear map's, and the optional bias of each, `none` for none.
`Layer.multiheadAttention` holds them in its state (`parameters`), and the encoder and decoder
layers of `TorchLean.Transformer` in their records.

PyTorch analogue: the three blocks of `in_proj_weight` and of `in_proj_bias`, and `out_proj`, of
`torch.nn.MultiheadAttention`.
-/
structure Parameters (T : Shape → Type) (modelWidth heads headWidth : Nat) where
  /-- Query projection. -/
  queryWeight : T [heads * headWidth, modelWidth]
  /-- Key projection. -/
  keyWeight : T [heads * headWidth, modelWidth]
  /-- Value projection. -/
  valueWeight : T [heads * headWidth, modelWidth]
  /-- Output projection. -/
  outputWeight : T [modelWidth, heads * headWidth]
  /-- Bias of the query projection. -/
  queryBias : Option (T [heads * headWidth]) := none
  /-- Bias of the key projection. -/
  keyBias : Option (T [heads * headWidth]) := none
  /-- Bias of the value projection. -/
  valueBias : Option (T [heads * headWidth]) := none
  /-- Bias of the output projection. -/
  outputBias : Option (T [modelWidth]) := none

/--
Attention with optional affine projection biases and dropout on softmax probabilities: the `n`
rows of `query` attend over the `keys` rows of `keyValue`, and `mask` allows the score entries
`(row, key)` where it is `true`. Self-attention passes the same input as both; cross-attention, as
in the decoder `Transformer.DecoderLayer.forward`, the queries' stream and the memory.

The operation order is projection (`functional.linear` with the optional bias), head splitting,
RoPE of the queries and keys when `rope` holds the cosine and sine tables of the query positions
and of the key positions, scaled dot products, masked softmax, probability dropout, value
aggregation, and output projection (`functional.linear` again). Dropout therefore removes
individual query/key contributions before values are mixed. The softmax, the dropout and the value
aggregation are `functional.attentionFromScores`: with `dropout? = some p` in training and
`p ≠ 0`, `functional.dropout` of the probabilities themselves, so a kept probability `w` becomes
`w / (1 - p)`, rounded once, and every probability is `+0` when `p = 1`, NaN or infinite ones
included.

The scores are the dot products times `scale`, by default
`1 / Attention.scaleDenominator headWidth`, the inverse square root of the head width; T5 passes
`scale := some 1`. `scoreBias` is added to the scores of every batch row before the mask and the
softmax, as T5 adds its relative position bias.
-/
def forward {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {batch n keys modelWidth heads headWidth : Nat}
    (queryWeight keyWeight valueWeight :
      Ref (m := m) (α := α) [heads * headWidth, modelWidth])
    (outputWeight : Ref (m := m) (α := α) [modelWidth, heads * headWidth])
    (queryBias keyBias valueBias : Option (Ref (m := m) (α := α) [heads * headWidth]))
    (outputBias : Option (Ref (m := m) (α := α) [modelWidth]))
    (dropout? : Option Float)
    (query : Ref (m := m) (α := α) [batch, n, modelWidth])
    (keyValue : Ref (m := m) (α := α) [batch, keys, modelWidth])
    (mask : Option (Tensor Bool [n, keys])) (seed : Nat) (training : Bool)
    (rope : Option
      ((Ref (m := m) (α := α) [n, headWidth] × Ref (m := m) (α := α) [n, headWidth]) ×
        (Ref (m := m) (α := α) [keys, headWidth] × Ref (m := m) (α := α) [keys, headWidth])) :=
      none)
    (scoreBias : Option (Ref (m := m) (α := α) [heads, n, keys]) := none)
    (scale : Option α := none) :
    m (Ref (m := m) (α := α) [batch, n, modelWidth]) := do
  let project {length : Nat} (input : Ref (m := m) (α := α) [batch, length, modelWidth])
      (weight : Ref (m := m) (α := α) [heads * headWidth, modelWidth])
      (bias : Option (Ref (m := m) (α := α) [heads * headWidth])) :
      m (Ref (m := m) (α := α) [batch, heads, length, headWidth]) := do
    let affine ← functional.linear (m := m) (α := α) (leadingShape := [batch, length]) input
      weight bias
    let split ← Ops.apply (m := m) (α := α)
        (.reshape (s := [batch, length, heads * headWidth])
          (t := [batch, length, heads, headWidth]) (by simp)) (affine, ())
    Ops.apply (m := m) (α := α)
        (.permute (s := [batch, length, heads, headWidth])
          (Shape.adjacentSwap [batch, length, heads, headWidth] 1)
          (Shape.swapAdjacentAtDepth [batch, length, heads, headWidth] 1) (by tensor_shape))
        (split, ())
  let queries ← project query queryWeight queryBias
  let key ← project keyValue keyWeight keyBias
  let value ← project keyValue valueWeight valueBias
  -- RoPE rotates each head's queries and keys by their positions' angles.
  let queries ← match rope with
    | none => pure queries
    | some ((cos, sin), _) => RoPE.rotate (m := m) (α := α) [batch, heads] cos sin queries
  let key ← match rope with
    | none => pure key
    | some (_, (cos, sin)) => RoPE.rotate (m := m) (α := α) [batch, heads] cos sin key
  -- The key transpose and the scaled score product, then the softmax, the probability dropout and
  -- the value product of `functional.attentionFromScores`.
  let keyTranspose ← Ops.apply (m := m) (α := α)
    (.permute (s := [batch, heads, keys, headWidth])
      (Shape.adjacentSwap [batch, heads, keys, headWidth] 2)
      (Shape.swapAdjacentAtDepth [batch, heads, keys, headWidth] 2) (by tensor_shape)) (key, ())
  let scores ← Ops.apply (m := m) (α := α)
    (.scaledMatmul (batchA := [batch, heads]) (batchB := [batch, heads]) (batch := [batch, heads])
      (m := n) (n := headWidth) (p := keys) false false (fun h => nomatch h) (fun h => nomatch h)
      (Shape.CanBroadcastTo.refl _) (Shape.CanBroadcastTo.refl _))
    (queries, keyTranspose, .data (Ops.dataConst (m := m) (α := α)
      (Tensor.scalar (match scale with
        | none => (1 : α) / Attention.scaleDenominator headWidth
        | some scale => scale))), ())
  let scores ← match scoreBias with
    | none => pure scores
    | some bias => do
        let broadcast ← Ops.apply (m := m) (α := α)
            (.broadcast (s := [heads, n, keys]) (t := [batch, heads, n, keys])
              (Shape.BroadcastTo.proof).dims (Shape.BroadcastTo.proof).broadcastDims) (bias, ())
        Ops.apply (m := m) (α := α) (.add (s := [batch, heads, n, keys])) (scores, broadcast, ())
  let attended ← functional.attentionFromScores (m := m) (α := α) (batch := [batch, heads])
    (rows := n) (keys := keys) (width := headWidth) scores value mask dropout? seed training
  let tokenMajor ← Ops.apply (m := m) (α := α)
      (.permute (s := [batch, heads, n, headWidth])
        (Shape.adjacentSwap [batch, heads, n, headWidth] 1)
        (Shape.swapAdjacentAtDepth [batch, heads, n, headWidth] 1) (by tensor_shape)) (attended, ())
  let joined ← Ops.apply (m := m) (α := α)
      (.reshape (s := [batch, n, heads, headWidth]) (t := [batch, n, heads * headWidth])
        (by simp)) (tokenMajor, ())
  functional.linear (m := m) (α := α) (leadingShape := [batch, n]) joined outputWeight outputBias

/--
Self-attention of `input` with the options of `forward`: the registered `multiheadAttention`
operator (through `functional.multiheadAttention`) when there are no input biases, dropout, RoPE,
score bias or scale and the sequence is not empty, and `forward` with `input` as the query and the
key-value stream otherwise. `Layer.multiheadAttention` and the encoder and decoder layers of
`TorchLean.Transformer` run it, so that the choice is made in one place. Over `ℝ`,
`forward_eq_multiheadAttention` proves that the two paths agree where both apply.
-/
def selfAttention {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {batch n modelWidth heads headWidth : Nat}
    (parameters : Parameters (Ref (m := m) (α := α)) modelWidth heads headWidth)
    (dropout? : Option Float)
    (input : Ref (m := m) (α := α) [batch, n, modelWidth])
    (mask : Option (Tensor Bool [n, n])) (seed : Nat) (training : Bool)
    (rope : Option (Ref (m := m) (α := α) [n, headWidth] × Ref (m := m) (α := α) [n, headWidth]) :=
      none)
    (scoreBias : Option (Ref (m := m) (α := α) [heads, n, n]) := none)
    (scale : Option α := none) :
    m (Ref (m := m) (α := α) [batch, n, modelWidth]) :=
  if hN : n ≠ 0 ∧ parameters.queryBias.isNone ∧ parameters.keyBias.isNone ∧
      parameters.valueBias.isNone ∧ dropout?.isNone ∧ rope.isNone ∧ scoreBias.isNone ∧
      scale.isNone then
    functional.multiheadAttention (m := m) (α := α)
      (leadingShape := [batch]) (n := n) (numHeads := heads)
      (dModel := modelWidth) (headDim := headWidth) (hN := hN.1)
      parameters.queryWeight parameters.keyWeight parameters.valueWeight parameters.outputWeight
      input (mask := mask) (outputBias := parameters.outputBias)
  else
    forward (m := m) (α := α) (batch := batch) (n := n) (modelWidth := modelWidth)
      (heads := heads) (headWidth := headWidth)
      parameters.queryWeight parameters.keyWeight parameters.valueWeight parameters.outputWeight
      parameters.queryBias parameters.keyBias parameters.valueBias parameters.outputBias
      dropout? input input mask seed training
      (rope := rope.map fun tables => (tables, tables)) (scoreBias := scoreBias) (scale := scale)

/-- The first axis of `x` split into its `keyValueHeads` heads, `headWidth` wide, and each head
repeated for the `groups` query heads that share it, at every index of the trailing shape `trail`
(`[columns]` for a weight, `[]` for a bias): `torch.repeat_interleave(x.view(keyValueHeads,
headWidth, *trail), groups, dim=0).view(heads * headWidth, *trail)`. -/
def repeatHeads {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {keyValueHeads groups heads headWidth : Nat} (trail : Shape)
    (h : keyValueHeads * groups = heads)
    (x : Ref (m := m) (α := α) ((keyValueHeads * headWidth) :: trail)) :
    m (Ref (m := m) (α := α) ((heads * headWidth) :: trail)) := do
  let split ← Ops.apply (m := m) (α := α)
    (.reshape (s := (keyValueHeads * headWidth) :: trail)
      (t := [keyValueHeads, 1, headWidth * trail.size]) (by simp [Nat.mul_assoc])) (x, ())
  let repeated ← Ops.apply (m := m) (α := α)
    (.broadcast (s := [keyValueHeads, 1, headWidth * trail.size])
      (t := [keyValueHeads, groups, headWidth * trail.size])
      (Shape.BroadcastTo.proof).dims (Shape.BroadcastTo.proof).broadcastDims) (split, ())
  Ops.apply (m := m) (α := α)
    (.reshape (s := [keyValueHeads, groups, headWidth * trail.size])
      (t := (heads * headWidth) :: trail)
      (by subst h; simp [Nat.mul_assoc])) (repeated, ())

/--
The state shapes of `Layer.multiheadAttention` with `keyValueHeads` key and value heads: the query,
key, value and output weights, then with `inputBias` the query, key and value biases, with
`outputBias` the output bias, and with `rotary` the RoPE cosine and sine tables of the `length`
positions.
-/
def stateShapes (length modelWidth heads headWidth keyValueHeads : Nat)
    (inputBias outputBias rotary : Bool) : List Shape :=
  [[heads * headWidth, modelWidth], [keyValueHeads * headWidth, modelWidth],
    [keyValueHeads * headWidth, modelWidth], [modelWidth, heads * headWidth]] ++
  (optionalShapes inputBias [heads * headWidth] ++
  (optionalShapes inputBias [keyValueHeads * headWidth] ++
  (optionalShapes inputBias [keyValueHeads * headWidth] ++
  (optionalShapes outputBias [modelWidth] ++
  (optionalShapes rotary [length, headWidth] ++
  (optionalShapes rotary [length, headWidth] ++ []))))))

/--
The parameters in the state `state` of `Layer.multiheadAttention`, and its RoPE tables, with each
key and value head repeated for the `heads / keyValueHeads` query heads that share it
(`repeatHeads`). It is `none` when `keyValueHeads` does not divide `heads`, which the layer's
`validateConfig` rejects.
-/
def parameters {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (length modelWidth heads headWidth keyValueHeads : Nat) (inputBias outputBias rotary : Bool)
    (state : Pack (fun shape => Ref (m := m) (α := α) shape)
      (stateShapes length modelWidth heads headWidth keyValueHeads inputBias outputBias rotary)) :
    m (Option (Parameters (Ref (m := m) (α := α)) modelWidth heads headWidth ×
      Option (Ref (m := m) (α := α) [length, headWidth] ×
        Ref (m := m) (α := α) [length, headWidth]))) := do
  let .cons queryWeight (.cons keyWeight (.cons valueWeight (.cons outputWeight extra))) := state
  let (queryBias, extra) := takeOptional inputBias [heads * headWidth] extra
  let (keyBias, extra) := takeOptional inputBias [keyValueHeads * headWidth] extra
  let (valueBias, extra) := takeOptional inputBias [keyValueHeads * headWidth] extra
  let (outputBias, extra) := takeOptional outputBias [modelWidth] extra
  let (cosine, extra) := takeOptional rotary [length, headWidth] extra
  let (sine, _) := takeOptional rotary [length, headWidth] extra
  let rope := match cosine, sine with
    | some cosine, some sine => some (cosine, sine)
    | _, _ => none
  let groups := heads / keyValueHeads
  if hGroups : keyValueHeads * groups = heads then
    if hSame : keyValueHeads = heads then
      have hWeight : [keyValueHeads * headWidth, modelWidth] = [heads * headWidth, modelWidth] := by
        rw [hSame]
      have hBias : [keyValueHeads * headWidth] = [heads * headWidth] := by
        rw [hSame]
      pure (some
        ({ queryWeight, outputWeight, queryBias, outputBias,
           keyWeight := Ref.cast hWeight keyWeight, valueWeight := Ref.cast hWeight valueWeight,
           keyBias := keyBias.map (Ref.cast hBias), valueBias := valueBias.map (Ref.cast hBias) },
          rope))
    else do
      let keyWeight ← repeatHeads (m := m) (α := α) [modelWidth] hGroups keyWeight
      let valueWeight ← repeatHeads (m := m) (α := α) [modelWidth] hGroups valueWeight
      let keyBias ← keyBias.mapM (repeatHeads (m := m) (α := α) [] hGroups)
      let valueBias ← valueBias.mapM (repeatHeads (m := m) (α := α) [] hGroups)
      pure (some
        ({ queryWeight, keyWeight, valueWeight, outputWeight, queryBias, keyBias, valueBias,
           outputBias }, rope))
  else
    pure none

/-- The initializations of the attention weights: `weight?` for the query, key and value weights
and `output?`, then `weight?`, for the output weight, each Xavier uniform by default. -/
def initializations (modelWidth projectionWidth : Nat) (weight? output? : Option Init.Scheme) :
    Init.Scheme × Init.Scheme :=
  (weight?.getD (.xavierUniform modelWidth projectionWidth),
    (output?.orElse fun _ => weight?).getD (.xavierUniform projectionWidth modelWidth))

end MultiheadAttention

/--
Configurable affine self-attention with optional probability dropout, RoPE and grouped-query
attention.

The first four state slots are `queryWeight, keyWeight, valueWeight, outputWeight`. With
`inputBias` the slots `queryBias, keyBias, valueBias` follow, with `outputBias` the slot
`outputBias`, and with `ropeOffset? = some offset` the cosine and sine tables of `RoPE.cosines`
and `RoPE.sines` at `offset` and the positive frequency base `ropeBase`, buffers, come last.
Disabled options allocate no state slots.
The dropout probability `dropout?` is configuration, which `validateConfig` checks, and allocates
no state.

With `keyValueHeadCount` below `headCount`, which it must divide, the key and value projections
have `keyValueHeadCount` heads, and each is shared by `headCount / keyValueHeadCount` consecutive
query heads (`MultiheadAttention.repeatHeads`); `keyValueHeadCount = 1` is multi-query attention.

The query, key and value weights use `weightInitialization?`, by default Xavier uniform. The output
weight uses `outputWeightInitialization?`, then `weightInitialization?`, then Xavier uniform. All
biases start at zero and consume no initialization seeds.
-/
def multiheadAttention
    (batchSize sequenceLength modelWidth headCount headWidth : Nat)
    (queryWeightSeed keyWeightSeed valueWeightSeed outputWeightSeed : Nat := 0)
    (weightInitialization? : Option Init.Scheme := none)
    (outputWeightInitialization? : Option Init.Scheme := none)
    (mask : Option (Tensor Bool [sequenceLength, sequenceLength]) := none)
    (inputBias outputBias : Bool := false)
    (dropout? : Option Float := none) (dropoutSeed : Nat := 0)
    (keyValueHeadCount : Nat := headCount) (ropeOffset? : Option Nat := none)
    (ropeBase : Rat := 10000) :
    Layer [batchSize, sequenceLength, modelWidth] [batchSize, sequenceLength, modelWidth] :=
  let projectionWidth := headCount * headWidth
  let keyValueWidth := keyValueHeadCount * headWidth
  let projectionWeightShape : Shape := [projectionWidth, modelWidth]
  let keyValueWeightShape : Shape := [keyValueWidth, modelWidth]
  let outputWeightShape : Shape := [modelWidth, projectionWidth]
  let (projectionInitialization, outputInitialization) :=
    MultiheadAttention.initializations modelWidth projectionWidth weightInitialization?
      outputWeightInitialization?
  let keyValueInitialization :=
    (MultiheadAttention.initializations modelWidth keyValueWidth weightInitialization?
      outputWeightInitialization?).1
  let weightShapes :=
    [projectionWeightShape, keyValueWeightShape, keyValueWeightShape, outputWeightShape]
  let weightInit : Init.Plan weightShapes :=
    .cons (Init.Source.scheme projectionInitialization queryWeightSeed) <|
    .cons (Init.Source.scheme keyValueInitialization keyWeightSeed) <|
    .cons (Init.Source.scheme keyValueInitialization valueWeightSeed) <|
    .cons (Init.Source.scheme outputInitialization outputWeightSeed) .nil
  let projectionShape : Shape := [headCount * headWidth]
  let keyValueShape : Shape := [keyValueHeadCount * headWidth]
  let outputShape : Shape := [modelWidth]
  let angleShape : Shape := [sequenceLength, headWidth]
  let rotary := ropeOffset?.isSome
  let extraShapes :=
    optionalShapes inputBias projectionShape ++
    (optionalShapes inputBias keyValueShape ++
    (optionalShapes inputBias keyValueShape ++
    (optionalShapes outputBias outputShape ++
    (optionalShapes rotary angleShape ++
    (optionalShapes rotary angleShape ++ [])))))
  let cosines := RoPE.cosines sequenceLength headWidth (ropeOffset?.getD 0) ropeBase
  let sines := RoPE.sines sequenceLength headWidth (ropeOffset?.getD 0) ropeBase
  let extraInit : Init.Plan extraShapes :=
    (optionalInit inputBias projectionShape (.scheme .zeros)).append <|
    (optionalInit inputBias keyValueShape (.scheme .zeros)).append <|
    (optionalInit inputBias keyValueShape (.scheme .zeros)).append <|
    (optionalInit outputBias outputShape (.scheme .zeros)).append <|
    (optionalInit rotary angleShape (.tensor cosines)).append <|
    (optionalInit rotary angleShape (.tensor sines)).append .nil
  let extraRoles : StateRoles extraShapes :=
    (optionalRole inputBias projectionShape .trainable).append <|
    (optionalRole inputBias keyValueShape .trainable).append <|
    (optionalRole inputBias keyValueShape .trainable).append <|
    (optionalRole outputBias outputShape .trainable).append <|
    (optionalRole rotary angleShape .buffer).append <|
    (optionalRole rotary angleShape .buffer).append .nil
  { kind := s!"MultiHeadAttention(heads={headCount}, headWidth={headWidth}, " ++
      s!"inputBias={inputBias}, outputBias={outputBias}" ++
      (if keyValueHeadCount = headCount then "" else s!", keyValueHeads={keyValueHeadCount}") ++
      (match ropeOffset? with
        | none => ""
        | some offset =>
            s!", ropeOffset={offset}" ++
              (if ropeBase = 10000 then "" else s!", ropeBase={ropeBase}")) ++ ")"
    stateShapes := MultiheadAttention.stateShapes sequenceLength modelWidth headCount headWidth
      keyValueHeadCount inputBias outputBias rotary
    init := weightInit.append extraInit
    roles := (StateRoles.all .trainable (ss := weightShapes)).append extraRoles
    validateConfig := do
      if modelWidth = 0 then
        throw "Attention: model width must be positive"
      if headCount = 0 then
        throw "Attention: head count must be positive"
      if headWidth = 0 then
        throw "Attention: head width must be positive"
      if keyValueHeadCount = 0 || headCount % keyValueHeadCount != 0 then
        throw <| s!"Attention: key-value head count {keyValueHeadCount} must be positive and " ++
          s!"divide the head count {headCount}"
      projectionInitialization.validate
      outputInitialization.validate
      keyValueInitialization.validate
      match dropout? with
      | none => pure ()
      | some probability =>
          unless functional.isInUnitInterval probability do
            throw <| "MultiHeadAttention: dropout probability must be finite and in [0, 1], " ++
              s!"got {probability}"
      if rotary && ropeBase ≤ 0 then
        throw s!"MultiHeadAttention: RoPE base must be positive, got {ropeBase}"
    forward := fun mode {α} _ _ => fun {m} _ _ =>
      CurriedRef.curry
        (Ref := fun shape => Ref (m := m) (α := α) shape)
        (ss := MultiheadAttention.stateShapes sequenceLength modelWidth headCount headWidth
          keyValueHeadCount inputBias outputBias rotary ++
          [[batchSize, sequenceLength, modelWidth]])
        (β := m (Ref (m := m) (α := α) [batchSize, sequenceLength, modelWidth]))
        fun arguments => do
          let (state, input) := Pack.unsnoc arguments
          match ← MultiheadAttention.parameters (m := m) (α := α) sequenceLength modelWidth
              headCount headWidth keyValueHeadCount inputBias outputBias rotary state with
          | some (parameters, rope) =>
              MultiheadAttention.selfAttention (m := m) (α := α)
                (batch := batchSize) (n := sequenceLength) parameters dropout? input mask
                dropoutSeed (mode == .train) (rope := rope)
          | none =>
              Ops.const (m := m) (α := α)
                (Tensor.zeros [batchSize, sequenceLength, modelWidth]) }

end nn.Layer
end TorchLean
