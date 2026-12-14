/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.T5
public import TorchLeanTest.Harness.Exact
public import TorchLeanTest.Harness.Sequence

/-!
# T5 against binary128 and against `transformers`

`T5.forward` runs the encoder and decoder layers of `TorchLean.Transformer` with T5's options. We
check it at two heads of width two, model width four, feed-forward width six, eight buckets up to
distance twelve, a vocabulary of six and two encoder and two decoder layers, in T5 v1.0 (ReLU, tied
head) and v1.1 (gated GELU, its own head):

- `T5.relativePositionBucket` against `T5Attention._relative_position_bucket` of Hugging Face
  `transformers` at 93 relative positions for five counts of buckets and maximum distances. They
  agree except where the reference's binary32 logarithm rounds an exact integer quotient below:
  with 17 causal buckets up to distance 27, at the relative positions `-12` and `-18`, where
  `(12 / 8)^9 = (27 / 8)^3` and `(18 / 8)^9 = (27 / 8)^6` and the exact bucket is one more.
- The logits of both versions at fixed parameters and tokens against those of
  `transformers.T5ForConditionalGeneration` in binary64, from `scripts/checks/t5_reference.py`,
  within `2⁻⁴⁰` in `Float` and in binary128. The script removes the model's binary32 casts of the
  RMSNorm statistics and the softmax, which move these logits by up to `2.5e-8`, so the reference
  is a modified all-binary64 model. It is binary64 with its own rounding, so the binary128 run is
  as close to it as the `Float` run.
- The tape gradients of both versions, through the embeddings, the position bias tables, every
  layer and the head, against binary128 and binary128 central differences
  (`Harness.Sequence.checkModel`).

T5 v1.1 then learns the majority of three source tokens: every one of the eight sources of tokens
`1` and `2` is encoded, and the decoder, fed the target shifted right behind T5's start token `0`,
predicts the majority at every position. The first position can obtain it only through the
cross-attention. The first steps of both versions on this task are compared on CUDA
(`Harness.Sequence.compareOnCUDA`).
-/

@[expose] public section

namespace TorchLeanTest.Models.T5

open TorchLean TorchLean.Tensor TorchLeanTest.Harness.Sequence Ops
open TorchLeanTest.Harness.Exact (Wide toWide packToWide)
open TorchLeanTest.Harness.Gradient (packOfFn)

/-! ## The model -/

/-- The parameters of an encoder layer, as T5 has them: the query, key, value and output weights
of the self-attention, the first map, the gate and the second map of the feed-forward network, and
the two RMSNorm scales. -/
abbrev encoderShapes : List Shape :=
  [[2 * 2, 4], [2 * 2, 4], [2 * 2, 4], [4, 2 * 2], [6, 4], [6, 4], [4, 6], [4], [4]]

/-- The parameters of a decoder layer: the self-attention, the cross-attention, the feed-forward
network as in `encoderShapes`, and the three RMSNorm scales. -/
abbrev decoderShapes : List Shape :=
  [[2 * 2, 4], [2 * 2, 4], [2 * 2, 4], [4, 2 * 2], [2 * 2, 4], [2 * 2, 4], [2 * 2, 4], [4, 2 * 2],
    [6, 4], [6, 4], [4, 6], [4], [4], [4]]

/-- The embedding table, the position bias table and final RMSNorm scale of the encoder, and those
of the decoder. -/
abbrev stemShapes : List Shape := [[6, 4], [8, 2], [4], [8, 2], [4]]

/-- The parameters of T5: `stemShapes`, two encoder layers, two decoder layers and the output head,
the order of `scripts/checks/t5_reference.py`. -/
abbrev shapes : List Shape :=
  stemShapes ++
    (encoderShapes ++ (encoderShapes ++ (decoderShapes ++ (decoderShapes ++ [[6, 4]]))))

/-- The version of T5 under test. -/
structure Version where
  /-- The gated feed-forward network of T5 v1.1 rather than ReLU. -/
  gated : Bool
  /-- The output head tied to the embedding table, as in T5 v1.0. -/
  tied : Bool

/-- T5 v1.0: ReLU and the tied head. -/
def v10 : Version := { gated := false, tied := true }

/-- T5 v1.1: GELU with the tanh approximation and a gate, and its own head. -/
def v11 : Version := { gated := true, tied := false }

/-- The version in messages. -/
def Version.label (v : Version) : String := if v.gated then "T5 v1.1" else "T5 v1.0"

/-- The activation of version `v` from registered operations. -/
def Version.activate {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m] [Ops m α]
    (v : Version) {s : Shape} (x : Ref (m := m) (α := α) s) : m (Ref (m := m) (α := α) s) :=
  if v.gated then Ops.apply (m := m) (α := α) (.gelu (s := s) .tanh) (x, ())
  else Ops.apply (m := m) (α := α) (.relu (s := s)) (x, ())

/-- The encoder layer with the parameters `ps`, gated or not. -/
def encoderLayer {T : Shape → Type} (gated : Bool) (ps : Pack T encoderShapes) :
    TorchLean.Transformer.EncoderLayer T 2 4 2 6 :=
  match ps with
  | .cons q (.cons k (.cons v (.cons o (.cons w1 (.cons g (.cons w2 (.cons s1 (.cons s2
      .nil)))))))) =>
      { selfAttention := { queryWeight := q, keyWeight := k, valueWeight := v, outputWeight := o }
        feedForward :=
          { linear1Weight := w1, gateWeight := if gated then some g else none, linear2Weight := w2 }
        norm1Scale := s1, norm2Scale := s2 }

/-- The decoder layer with the parameters `ps`, gated or not. -/
def decoderLayer {T : Shape → Type} (gated : Bool) (ps : Pack T decoderShapes) :
    TorchLean.Transformer.DecoderLayer T 2 4 2 6 :=
  match ps with
  | .cons sq (.cons sk (.cons sv (.cons so (.cons cq (.cons ck (.cons cv (.cons co
      (.cons w1 (.cons g (.cons w2 (.cons s1 (.cons s2 (.cons s3 .nil))))))))))))) =>
      { selfAttention :=
          { queryWeight := sq, keyWeight := sk, valueWeight := sv, outputWeight := so }
        crossAttention :=
          { queryWeight := cq, keyWeight := ck, valueWeight := cv, outputWeight := co }
        feedForward :=
          { linear1Weight := w1, gateWeight := if gated then some g else none, linear2Weight := w2 }
        norm1Scale := s1, norm2Scale := s2, norm3Scale := s3 }

/-- T5 of version `v` with the parameters `ps`. Without a gate the gates are not read, and with the
tied head the head is not. -/
def t5 {T : Shape → Type} (v : Version) (ps : Pack T shapes) : TorchLean.T5 T 6 2 4 2 6 8 :=
  let (stem, rest) := Pack.split (ss₁ := stemShapes) ps
  let (encoder₀, rest) := Pack.split (ss₁ := encoderShapes) rest
  let (encoder₁, rest) := Pack.split (ss₁ := encoderShapes) rest
  let (decoder₀, rest) := Pack.split (ss₁ := decoderShapes) rest
  let (decoder₁, rest) := Pack.split (ss₁ := decoderShapes) rest
  match stem, rest with
  | .cons embedding (.cons encoderBias (.cons encoderNorm (.cons decoderBias (.cons decoderNorm
      .nil)))), .cons head .nil =>
      { embedding, encoder := [encoderLayer v.gated encoder₀, encoderLayer v.gated encoder₁]
        encoderPositionBias := encoderBias, encoderNorm
        decoder := [decoderLayer v.gated decoder₀, decoderLayer v.gated decoder₁]
        decoderPositionBias := decoderBias, decoderNorm
        lmHead := if v.tied then none else some head }

/-- `T5.forward` of version `v` from `init` on the fixed source tokens `source` and decoder input
tokens `target`, row-major, with the padding masks `sourceMask` and `memoryMask` and buckets up to
distance twelve, as a model of an unused scalar input. -/
def model (v : Version) {batch sourceLength targetLength : Nat}
    (source : Tensor (Fin 6) [batch, sourceLength]) (target : Tensor (Fin 6) [batch, targetLength])
    (init : TensorPack Float shapes)
    (sourceMask : Option (Tensor Bool [sourceLength, sourceLength]) := none)
    (memoryMask : Option (Tensor Bool [targetLength, sourceLength]) := none) :
    nn.Sequential [] [batch, targetLength, 6] :=
  programLayer s!"T5.forward ({v.label})" shapes init fun {α} _ _ {m} _ _ ps _ =>
    TorchLean.T5.forward (m := m) (α := α) (by decide) (t5 v ps)
      (Ops.dataConst (m := m) (α := α) source) (Ops.dataConst (m := m) (α := α) target)
      sourceMask memoryMask (activation := v.activate) (maxDistance := 12)

/-- The unused input. -/
def unused : Tensor Float [] := Tensor.scalar 0

/-! ## The reference -/

/-- The parameters of the reference: entry `i` of tensor `k` is `((7 k + 13 i + 5 i²) mod 17 - 8)
/ 16`, as in `scripts/checks/t5_reference.py`. -/
def referenceState : TensorPack Float shapes :=
  packOfFn (ss := shapes) fun k i =>
    ((((((7 * k + 13 * i + 5 * i * i) % 17 : Nat) : Rat) - 8) / 16 : Rat) : Float)

/-- The source tokens of the reference, two rows of five. -/
def referenceSource : Array Nat := #[1, 4, 2, 5, 3, 5, 0, 3, 3, 1]

/-- The decoder input tokens of the reference, two rows of four. -/
def referenceTarget : Array Nat := #[0, 2, 4, 1, 0, 5, 5, 2]

/-- The source tokens `source` and decoder input tokens `target` of the reference, ten and eight
below six. -/
def referenceTokens (source : Array Nat := referenceSource)
    (target : Array Nat := referenceTarget) : IO (Tensor (Fin 6) [2, 5] × Tensor (Fin 6) [2, 4]) :=
  return (← IO.ofExcept (tokens 6 [2, 5] source), ← IO.ofExcept (tokens 6 [2, 4] target))

/-- The reference model of version `v` at the source and decoder input tokens `input`. -/
def referenceModel (v : Version) (input : Tensor (Fin 6) [2, 5] × Tensor (Fin 6) [2, 4])
    (sourceMask : Option (Tensor Bool [5, 5]) := none)
    (memoryMask : Option (Tensor Bool [4, 5]) := none) : nn.Sequential [] [2, 4, 6] :=
  model v input.1 input.2 referenceState sourceMask memoryMask

-- From `scripts/checks/t5_reference.py` with transformers 4.57.6 and torch 2.13.0+cu130.
/-- The relative positions at which the buckets are compared. -/
def referencePositions : Array Int :=
  #[-40, -39, -38, -37, -36, -35, -34, -33, -32, -31, -30, -29, -28, -27, -26, -25, -24, -23, -22,
    -21, -20, -19, -18, -17, -16, -15, -14, -13, -12, -11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, -1000, -300, -129, -128, -127, -100,
    100, 127, 128, 129, 300, 1000]
/-- `T5Attention._relative_position_bucket` of `transformers` at `referencePositions`, for each
count of buckets, maximum distance and direction. -/
def referenceBuckets : List (Nat × Nat × Bool × Array Nat) := [
  (32, 128, true,
    #[12, 12, 12, 12, 12, 12, 12, 12, 12, 11, 11, 11, 11, 11, 11, 11, 11, 11, 10, 10, 10, 10, 10,
      10, 10, 9, 9, 9, 9, 8, 8, 8, 8, 7, 6, 5, 4, 3, 2, 1, 0, 17, 18, 19, 20, 21, 22, 23, 24, 24,
      24, 24, 25, 25, 25, 25, 26, 26, 26, 26, 26, 26, 26, 27, 27, 27, 27, 27, 27, 27, 27, 27, 28,
      28, 28, 28, 28, 28, 28, 28, 28, 15, 15, 15, 15, 15, 15, 31, 31, 31, 31, 31, 31]),
  (32, 128, false,
    #[23, 22, 22, 22, 22, 22, 21, 21, 21, 21, 20, 20, 20, 20, 19, 19, 19, 18, 18, 18, 17, 17, 16,
      16, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 31, 31,
      31, 31, 31, 30, 0, 0, 0, 0, 0, 0]),
  (8, 12, true,
    #[3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
      3, 3, 3, 3, 3, 2, 2, 2, 1, 0, 5, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
      7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 3, 3, 3, 3, 3, 3, 7, 7, 7, 7, 7, 7]),
  (8, 12, false,
    #[7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
      6, 6, 6, 5, 4, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 7, 7, 7, 7, 7, 0, 0, 0, 0, 0, 0]),
  (17, 27, false,
    #[16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 15, 15, 15, 14, 14, 13,
      13, 13, 12, 12, 11, 10, 10, 9, 8, 8, 7, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 16,
      16, 16, 16, 16, 0, 0, 0, 0, 0, 0])]
/-- The logits of `T5ForConditionalGeneration` of T5 v1.0 in binary64, without its binary32 casts
of the RMSNorm statistics and the softmax, at `referenceState`, `referenceSource` and
`referenceTarget`, row-major `(2 × 4 × 6)`. -/
def referenceLogitsV10 : Array Float :=
  #[0.15520313752196754, 0.05024303934105085, -0.11942620048975135, -0.031004157471688942,
    0.10408764972276306, -0.1207923240544417, -0.051558416755388636, -0.03264911490249864,
    0.03223584138317221, -0.018386812190657766, -0.05908325664535209, 0.03120927537756364,
    0.09247201769385759, 0.03826286067332143, -0.07657521845403661, -0.03929034553022228,
    0.05282200589873684, -0.07379724932948664, 0.06787078531243398, 0.054575758473409564,
    -0.054595175164168744, -0.027928802281997102, 0.05317004332111823, -0.047741910599773105,
    0.1526629553180835, 0.05387987860370508, -0.11520112133426441, -0.030047006211505117,
    0.10830154188483478, -0.11757377912702151, -0.08081119752519281, -0.029577778840675268,
    0.05488273115776303, -0.004958274895163728, -0.0717665305338144, 0.05817433337189639,
    -0.11651629119671797, -0.033749033210675586, 0.08395221706933821, 0.010717245436875081,
    -0.08834032745953171, 0.08919922725828765, -0.10433436925340311, -0.04578431305510566,
    0.07334469414394934, 0.0016304760311825353, -0.09032829166053073, 0.07481239871964981]
/-- The logits of T5 v1.1, as `referenceLogitsV10`. -/
def referenceLogitsV11 : Array Float :=
  #[0.30906950035232594, 0.09631897090267025, -0.24113601593531728, -0.05432333564556595,
    0.2011924713382432, -0.24036329722296465, -0.11228346941281947, -0.07312759491638408,
    0.06742179018127753, -0.030232070076736693, -0.13270299527745913, 0.06897545850454037,
    0.18910202319320746, 0.07858644567926647, -0.16213414509916826, -0.06907629433264376,
    0.1005030935441769, -0.14926268227494915, 0.14311238009255728, 0.09305680406435055,
    -0.12371306027335355, -0.053079480779181516, 0.08874003800207651, -0.10531590260202375,
    0.3086176317377344, 0.09678347004432178, -0.24019243988124256, -0.05431536395579375,
    0.20216660095793215, -0.23984971121615298, -0.1432835870599831, -0.06957943146470442,
    0.08871968391674781, -0.012329804776096333, -0.1500578187985126, 0.0980814931264702,
    -0.2348011440752435, -0.07684673132097228, 0.1672939166820915, 0.02208933753252347,
    -0.18501466517330303, 0.17766787082138816, -0.20282421067807116, -0.10499484732646926,
    0.13719425258179546, 0.0035424648437870424, -0.1917407637574366, 0.14146567987972122]

/-! ## Checks -/

/-- Fail unless `T5.relativePositionBucket` gives the buckets of `transformers` at every reference
position, but one more at the two points where their quotient is an exact integer. -/
def checkBuckets : IO Unit := do
  for (bucketCount, maxDistance, bidirectional, expected) in referenceBuckets do
    let ours := referencePositions.map fun p =>
      TorchLean.T5.relativePositionBucket p bidirectional bucketCount maxDistance
    let exact := (referencePositions.zip expected).map fun (p, bucket) =>
      if bucketCount = 17 ∧ (p = -12 ∨ p = -18) then bucket + 1 else bucket
    unless ours == exact do
      throw <| IO.userError <| s!"T5.relativePositionBucket ({bucketCount} buckets up to " ++
        s!"{maxDistance}, bidirectional {bidirectional}): {ours}, expected {exact}"
  IO.println "  T5.relativePositionBucket against transformers: passed"

/-- Fail unless version `v` at the reference gives `expected` within `2⁻⁴⁰` in `Float` and in
binary128. The two gaps. -/
def checkReference (v : Version) (expected : Array Float) : IO (Rat × Rat) := do
  let model := referenceModel v (← referenceTokens)
  let state : TensorPack Float model.stateShapes := referenceState
  let expected := expected.map Harness.Model.Exact.toRat?
  let float ← assertClose s!"{v.label} in Float against transformers"
    (values (evaluate model state unused)) expected (1 / 2 ^ 40)
  let wide ← assertClose s!"{v.label} in binary128 against transformers"
    (values (evaluate model (packToWide state) (toWide unused))) expected (1 / 2 ^ 40)
  pure (float, wide)

/-- Check both versions against `transformers`. -/
def runReference : IO Unit := do
  for (v, expected) in [(v10, referenceLogitsV10), (v11, referenceLogitsV11)] do
    let (float, wide) ← checkReference v expected
    IO.println <| s!"  {v.label} against transformers: passed (Float " ++
      s!"{scientific (asFloat float)}, binary128 {scientific (asFloat wide)})"

/-- The source padding mask: no other position reads source position `4`. -/
def sourcePadding : Tensor Bool [5, 5] :=
  Tensor.stackLeading fun i => Tensor.stackLeading fun j =>
    Tensor.scalar (decide (j.1 < 4 ∨ i.1 = 4))

/-- The memory padding mask: no target position reads source position `4`. -/
def memoryPadding : Tensor Bool [4, 5] :=
  Tensor.stackLeading fun _ => Tensor.stackLeading fun j => Tensor.scalar (decide (j.1 < 4))

/-- Check the gradients of version `v` against binary128 at a seeded state and cotangent from
`seed`, with the padding masks when `masked`. -/
def checkGradients (v : Version) (masked : Bool) (seed : Nat) : IO Unit := do
  let model := referenceModel v (← referenceTokens) (if masked then some sourcePadding else none)
    (if masked then some memoryPadding else none)
  let label := s!"T5.forward ({v.label}{if masked then ", padding masks" else ""})"
  let report ← checkModel (β := Wide) label model (seededPack 0.5 seed model.stateShapes) unused
    (seededTensor [2, 4, 6] (seed + 60)) (1 / 2 ^ 44) (1 / 2 ^ 40) (1 / 2 ^ 40)
    (inputDifferentiable := false)
  IO.println s!"  {label} gradients: passed ({report.describe})"

/-- Check the gradients of both versions. -/
def runGradients : IO Unit := do
  checkGradients v10 false 1000
  checkGradients v11 true 1100

/-! ## Training -/

/-- The eight sources of three tokens `1` and `2`, token `t` of source `n` being `2` when bit `t`
of `n` is set. -/
def majoritySources : Array Nat :=
  (Array.range 8).flatMap fun n => (Array.range 3).map fun t => if (n >>> t) % 2 == 1 then 2 else 1

/-- The majority token of each source. -/
def majorities : Array Nat :=
  (Array.range 8).map fun n =>
    if ((List.range 3).filter fun t => (n >>> t) % 2 == 1).length ≥ 2 then 2 else 1

/-- The decoder input of each source: the target, its majority three times, shifted right behind
the start token `0`. -/
def majorityInputs : Array Nat := majorities.flatMap fun token => #[0, token, token]

/-- The parameters of the training: seeded values in `[-0.5, 0.5]`, except the RMSNorm scales, one,
as `transformers` starts them.

The first parameter's seed is 1300, at which the suite's gaps between CUDA and the CPU after the 20
steps of the CUDA comparison are `7.3e-14` for T5 v1.0 and `4.0e-15` for v1.1, below the tolerance
`1e-12`. The attention weights, the `(4 × 4)` tensors, take at entry `(r, c)` the draw of index
`4 c + r`. -/
def trainingInit : TensorPack Float shapes :=
  packOfFn (ss := shapes) fun k i =>
    let draw := if shapes[k]? == some [4, 4] then i % 4 * 4 + i / 4 else i
    if shapes[k]? == some [4] then 1 else ((seeded (1300 + k) draw / 2 : Rat) : Float)

/-- The majority task as one sample of the batch of eight: the logits of every position should
name the majority. -/
def majoritySamples : Except String (Array (Sample.Supervised Float [] [8, 3, 6])) := do
  let classes ← tokens 6 [8, 3] (majorities.flatMap fun token => #[token, token, token])
  pure #[{ input := unused, target := Tensor.oneHot 6 classes }]

/-- The checks before training. -/
def checks : List (IO Unit) := [checkBuckets, runReference, runGradients]

/-- The training runs on the majority task, each returning its comparison on CUDA: the first steps
of T5 v1.0, for its ReLU feed-forward and tied head, and the learning run of the family, T5 v1.1,
each version paired with whether it learns. -/
def trainingRuns : List (IO (IO Unit)) :=
  [(v10, false), (v11, true)].map fun (v, learns) => do
    let model := model v (← IO.ofExcept (tokens 6 [8, 3] majoritySources))
      (← IO.ofExcept (tokens 6 [8, 3] majorityInputs)) trainingInit
    let samples ← IO.ofExcept majoritySamples
    let label := s!"T5.forward ({v.label}) on the majority task"
    if learns then learn (indices := none) label model (.crossEntropy 2) samples 0.1 (classes := 6)
    else compareOnCUDA (indices := none) label model (.crossEntropy 2) samples

/-- Every check and training run, and the comparisons of the training on CUDA, for the CUDA suite
to run. -/
def run : IO (List (IO Unit)) := do
  for check in checks do
    check
  trainingRuns.mapM id

end TorchLeanTest.Models.T5
