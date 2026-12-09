/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Literal
public import TorchLean.Tensor.Operations
public import TorchLean.Tensor.Tactic.Init

/-!
# BugZoo: RoPE position accounting

LLM inference-engine bug studies report cache, RoPE, tokenizer/config, batching, and resource
boundary bugs across real serving stacks:

https://arxiv.org/abs/2506.09713

TorchLean does not model every production RoPE kernel. It represents the position schedule as a
tensor that Lean can inspect. A KV-cache or decode importer should hand over that schedule and
never infer positions from ambient mutable state.
-/

@[expose] public section

namespace TorchLeanExamples.BugZoo.RoPEPosition
open TorchLean

/--
Append one position to the tensor schedule supplied to rotary or absolute position embeddings.

By default the appended slot gets `seqLen`, the next zero-based position when nothing is shifted.
An offset or sliding-window schedule passes its own `position`. The function only builds the
schedule, and no rotation kernel runs here.
-/
def append {seqLen : Nat} (schedule : Tensor Nat [seqLen]) (position : Nat := seqLen) :
    Tensor Nat [seqLen + 1] :=
  Tensor.snoc schedule (Tensor.full [] position)

/-- The last slot holds `position`, which is `seqLen` by default. -/
theorem append_last {seqLen : Nat} (schedule : Tensor Nat [seqLen])
    (position : Nat := seqLen) :
    (append schedule position)[seqLen] = position :=
  congrArg (fun value : Tensor Nat [] => value ())
    (Tensor.unstack_snoc_last schedule (Tensor.full [] position))

end TorchLeanExamples.BugZoo.RoPEPosition
