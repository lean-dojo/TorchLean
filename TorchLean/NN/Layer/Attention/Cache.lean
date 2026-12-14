/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Layer.Attention
public import TorchLean.NN.Functional

/-!
# Key-value cache of multi-head attention

Autoregressive decoding computes the attention of a few new positions over every position so far.
`MultiheadAttention.step` does it without recomputing the earlier positions: a `Cache` holds the
keys and values of the `past` positions, projected at the key-value width and with RoPE applied,
`step` projects the `new` rows with `projectHeads`, rotates them at their positions, appends their
keys and values to the cache along the sequence axis (`Cache.append`, one `Op.cat` each) and runs
`attend`, the second half of `MultiheadAttention.forward`, with the rows `[past, past + new)` of
the causal mask, `causalMask new (past + new) past`. So the cached step and the full forward pass
are one attention, not two copies. Prefill is the same `step` from `Cache.empty`.

Cross-attention reads a memory that does not grow: `Cache.ofMemory` projects its keys and values
once, and `crossStep` attends to them from every new query row.

`step` runs no probability dropout: it is the evaluation-mode layer, as decoding is. It supports
every option of `forward` that a causal decoder uses: projection biases, grouped-query attention
(the cache holds `keyValueHeads` heads, so grouped-query attention also shrinks the cache), RoPE
(the caller passes the tables of the new positions), an additive score bias for the new rows (T5's
relative position bias) and the score scale.

PyTorch analogue: `past_key_values` of Hugging Face's decoder models (`DynamicCache`), with
`use_cache=True`.
-/

@[expose] public section

namespace TorchLean
namespace nn.Layer.MultiheadAttention

open TorchLean.Tensor
open Ops

/-- The keys and values of `length` positions of a multi-head attention, at `keyValueHeads` heads
of width `headWidth`, RoPE already applied to the keys, each a `T` of shape
`[batch, keyValueHeads, length, headWidth]`. PyTorch analogue: one layer's entry of Hugging Face's
`past_key_values`. -/
structure Cache (T : Shape → Type) (batch keyValueHeads length headWidth : Nat) where
  /-- The cached keys. -/
  keys : T [batch, keyValueHeads, length, headWidth]
  /-- The cached values. -/
  values : T [batch, keyValueHeads, length, headWidth]

namespace Cache

variable {α : Type} [Storage α] [Context α]
variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]

/-- The cache of no positions. -/
def empty (batch keyValueHeads headWidth : Nat) :
    m (Cache (Ref (m := m) (α := α)) batch keyValueHeads 0 headWidth) := do
  let keys ← Ops.const (m := m) (α := α) (Tensor.zeros [batch, keyValueHeads, 0, headWidth])
  let values ← Ops.const (m := m) (α := α) (Tensor.zeros [batch, keyValueHeads, 0, headWidth])
  pure { keys, values }

/-- The cache followed by the keys and values of `new` more positions. -/
def append {batch keyValueHeads past new headWidth : Nat}
    (cache : Cache (Ref (m := m) (α := α)) batch keyValueHeads past headWidth)
    (keys values : Ref (m := m) (α := α) [batch, keyValueHeads, new, headWidth]) :
    m (Cache (Ref (m := m) (α := α)) batch keyValueHeads (past + new) headWidth) := do
  -- Along the sequence axis (axis 2) of `[batch, heads, length, width]`: one `Op.cat` each.
  let keys ← functional.catAfter (m := m) (α := α) (lead := [batch, keyValueHeads])
    (tail := [headWidth]) cache.keys keys
  let values ← functional.catAfter (m := m) (α := α) (lead := [batch, keyValueHeads])
    (tail := [headWidth]) cache.values values
  pure { keys, values }

/-- The keys and values of the `memory` rows under the key and value projections of
`parameters`, without RoPE: the cache that cross-attention reads at every step. -/
def ofMemory {batch memoryLength modelWidth heads headWidth keyValueHeads : Nat}
    (parameters : Parameters (Ref (m := m) (α := α)) modelWidth heads headWidth keyValueHeads)
    (memory : Ref (m := m) (α := α) [batch, memoryLength, modelWidth]) :
    m (Cache (Ref (m := m) (α := α)) batch keyValueHeads memoryLength headWidth) := do
  let keys ← projectHeads (m := m) (α := α) memory parameters.keyWeight parameters.keyBias
  let values ← projectHeads (m := m) (α := α) memory parameters.valueWeight parameters.valueBias
  pure { keys, values }

end Cache

variable {α : Type} [Storage α] [Context α]
variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]

/--
Causal self-attention of `new` positions after the `past` positions held in `cache`, and the cache
of all `past + new` positions: the `new` rows of `input` projected (`projectHeads`), the queries
and keys rotated by `rope`, the cosine and sine tables of positions `past, ..., past + new - 1`,
the new keys and values appended to the cache (`Cache.append`), and `attend` with the causal mask
rows `causalMask new (past + new) past`, `scoreBias` (the bias rows of the new positions) and
`scale`, without dropout.

With the cache of the first `past` positions of a sequence, the output is the rows
`[past, past + new)` of causal `forward` on the whole sequence and the cache is that of the whole
sequence. Prefill is `step` from `Cache.empty`.
-/
def step {batch past new modelWidth heads headWidth keyValueHeads : Nat}
    (parameters : Parameters (Ref (m := m) (α := α)) modelWidth heads headWidth keyValueHeads)
    (cache : Cache (Ref (m := m) (α := α)) batch keyValueHeads past headWidth)
    (input : Ref (m := m) (α := α) [batch, new, modelWidth])
    (rope : Option (Ref (m := m) (α := α) [new, headWidth] ×
      Ref (m := m) (α := α) [new, headWidth]) := none)
    (scoreBias : Option (Ref (m := m) (α := α) [heads, new, past + new]) := none)
    (scale : Option α := none) :
    m (Ref (m := m) (α := α) [batch, new, modelWidth] ×
      Cache (Ref (m := m) (α := α)) batch keyValueHeads (past + new) headWidth) := do
  let queries ← projectHeads (m := m) (α := α) input parameters.queryWeight parameters.queryBias
  let keys ← projectHeads (m := m) (α := α) input parameters.keyWeight parameters.keyBias
  let values ← projectHeads (m := m) (α := α) input parameters.valueWeight parameters.valueBias
  let queries ← match rope with
    | none => pure queries
    | some (cos, sin) => RoPE.rotate (m := m) (α := α) [batch, heads] cos sin queries
  let keys ← match rope with
    | none => pure keys
    | some (cos, sin) => RoPE.rotate (m := m) (α := α) [batch, keyValueHeads] cos sin keys
  let cache ← cache.append keys values
  let output ← attend (m := m) (α := α) parameters.outputWeight parameters.outputBias none queries
    cache.keys cache.values (some (Attention.causalMask new (past + new) past)) 0 false scoreBias
    scale parameters.groups
  pure (output, cache)

/--
Cross-attention of the `new` rows of `input` to a memory whose keys and values `memory` holds
(`Cache.ofMemory`), with the mask rows `mask` of the new positions and the score `scale`, without
dropout: the query projection of `input` and `attend`. With `memory := Cache.ofMemory parameters
x` it is `forward` with the queries from `input` and the keys and values from `x`.
-/
def crossStep {batch new memoryLength modelWidth heads headWidth keyValueHeads : Nat}
    (parameters : Parameters (Ref (m := m) (α := α)) modelWidth heads headWidth keyValueHeads)
    (memory : Cache (Ref (m := m) (α := α)) batch keyValueHeads memoryLength headWidth)
    (input : Ref (m := m) (α := α) [batch, new, modelWidth])
    (mask : Option (Tensor Bool [new, memoryLength]) := none) (scale : Option α := none) :
    m (Ref (m := m) (α := α) [batch, new, modelWidth]) := do
  let queries ← projectHeads (m := m) (α := α) input parameters.queryWeight parameters.queryBias
  attend (m := m) (α := α) parameters.outputWeight parameters.outputBias none queries memory.keys
    memory.values mask 0 false none scale parameters.groups

end nn.Layer.MultiheadAttention
end TorchLean
