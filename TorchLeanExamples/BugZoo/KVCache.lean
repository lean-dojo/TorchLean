/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Operations
public import TorchLean.Tensor.Tactic.Init

/-!
# BugZoo: KV-cache contracts

LLM inference-engine bug reports include cache-shift bugs, RoPE/position mismatches, shape mistakes,
and resource or configuration errors. TorchLean does not verify a serving engine or a
paged-attention allocator. It covers the first step: the cache update is a typed tensor operation,
and the append invariant that cached decoding relies on is proved.

Reference:
- Liu et al., "A First Look at Bugs in LLM Inference Engines", 2025.

This file proves the cache append boundary: the appended key and value land at index `seqLen`
(`append_last_key`, `append_last_value`) and every cached position keeps its entries
(`append_past`). That cached decoding agrees with full-sequence attention,

$$
\operatorname{decodeWithCache}(\mathit{prefix},\mathit{newToken})
=\operatorname{fullAttention}(\mathit{prefix}\mathbin{+\!\!+}[\mathit{newToken}]),
$$

is proved for the attention core in `TorchLean.NN.Attention.KVCache`
(`Attention.scaledDotProductAttention_step`, `Attention.scaledDotProductAttention_causal_prefix`),
and the library's cache for its layers is `nn.Layer.MultiheadAttention.Cache`
(`TorchLean.NN.Layer.Attention.Cache`).
-/

@[expose] public section

namespace TorchLeanExamples.BugZoo
open TorchLean

/-- A key/value cache whose sequence length and token shape are part of its type. -/
structure KVCache (α : Type) [Storage α] (seqLen : Nat)
    (tokenShape : Shape) where
  /-- Cached key tensors, indexed by time. -/
  keys : Tensor α (seqLen :: tokenShape)
  /-- Cached value tensors, indexed by time. -/
  values : Tensor α (seqLen :: tokenShape)

namespace KVCache

/--
Append a key and a value to the cache along the time axis.

An off-by-one in a KV cache writes the token over the last cached position. The type forces the
length to grow by one, and the theorems below fix where the entries go.
-/
def append {α : Type} [Storage α] {seqLen : Nat} {tokenShape : Shape}
    (cache : KVCache α seqLen tokenShape)
    (newKey newValue : Tensor α tokenShape) :
    KVCache α (seqLen + 1) tokenShape where
  keys := Tensor.snoc cache.keys newKey
  values := Tensor.snoc cache.values newValue

/-- After `append`, the key at index `seqLen` is `newKey`. -/
theorem append_last_key {α : Type} [Storage α] {seqLen : Nat} {tokenShape : Shape}
    (cache : KVCache α seqLen tokenShape)
    (newKey newValue : Tensor α tokenShape) :
    (append cache newKey newValue).keys[seqLen] = newKey :=
  Tensor.unstack_snoc_last cache.keys newKey

/-- After `append`, the value at index `seqLen` is `newValue`. -/
theorem append_last_value {α : Type} [Storage α] {seqLen : Nat} {tokenShape : Shape}
    (cache : KVCache α seqLen tokenShape)
    (newKey newValue : Tensor α tokenShape) :
    (append cache newKey newValue).values[seqLen] = newValue :=
  Tensor.unstack_snoc_last cache.values newValue

/--
Every cached position keeps its key and value: below `seqLen` the appended cache reads as `cache`.

A cache-shift bug, which moves or overwrites cached positions on append, breaks this fact.
-/
theorem append_past {α : Type} [Storage α] {seqLen : Nat} {tokenShape : Shape}
    (cache : KVCache α seqLen tokenShape)
    (newKey newValue : Tensor α tokenShape) (i : Nat) (h : i < seqLen) :
    (append cache newKey newValue).keys[i] = cache.keys[i] ∧
      (append cache newKey newValue).values[i] = cache.values[i] :=
  ⟨Tensor.unstack_snoc_castSucc cache.keys newKey ⟨i, h⟩,
    Tensor.unstack_snoc_castSucc cache.values newValue ⟨i, h⟩⟩

end KVCache

end TorchLeanExamples.BugZoo
