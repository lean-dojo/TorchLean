/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Layers.Activation
public import TorchLean.Tensor.Layers.Softmax

/-!
# Mixture of experts

A mixture-of-experts layer scores every expert for each token, keeps the `k` best, and adds the
outputs of the kept experts weighted by gates. Implementations leave three choices open that change
the bits of the result, and the definitions below fix each of them.

* Ties and NaN. A score ranks *above* another when it is larger, or when the other is NaN and it
  is not (`above`), so NaN ranks below every other score. Expert `j` *beats* expert `i` when its
  score ranks above, or when neither ranks above the other and `j` has the smaller index. Expert
  `i` is kept when fewer than `k` experts beat it (`isKept`), so ties go to the lower index, as in
  `argmax`. Over `ℝ` and over IEEE numbers, NaN included, this keeps `min k E` experts, those
  with NaN scores last: for `[0, NaN, 1]` `k = 1` keeps expert `2` and `k = 2` experts `0` and
  `2`. The test needs only comparisons, NaN tests and a count, so a device can decide it exactly
  for every entry at once. `torch.topk` documents that the indices of tied elements may vary
  across invocations.
* Gates. As in Mixtral, the router's logits go through a softmax, the `k` largest probabilities
  are kept, and the kept ones are divided by their sum (`gates`). Over `ℝ` the experts kept
  are those with the largest logits and the gates are the softmax of their logits
  (`TorchLean.MoE`). With floats, rounding can make two different logits equally probable,
  so there the probabilities decide.
* Order. The gated outputs are added in increasing expert index, starting from zero
  (`combine`), the order in which Mixtral's sparse block loops over its experts.
* Evaluation. By default every expert runs on every token and an expert that is not kept has
  gate zero. With `sparse := true` only the kept experts run, as in Mixtral's sparse block, with
  the gates `keptGates`. Over `ℝ` the two agree. With floats they differ where a gate is not a
  number: an expert that is not kept and returns `±∞` or NaN reaches the dense output as
  `0 · ∞ = NaN` but never runs in the sparse one, and with `k = 0` the dense gates are `0 / 0`,
  so its output is NaN, while the sparse one adds no expert and is zero.

`forward` is the layer on one token. A layer over many tokens applies it to each, so a token's
output does not depend on the other tokens in its batch, and a batch can be split anywhere. The
layer has no capacity limit or batch-wide balancing loss, either of which would break that
independence.

Two papers shaped the layer, and we transcribed both by hand. Shazeer et al., "Outrageously Large
Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer" (2017, arXiv:1701.06538), gives the
gated sum, eq. (1) of Sec. 2, and the top-`k` softmax gate of eqs. (3) and (5) in Sec. 2.1, whose
noise term (eq. (4)) we leave out. Jiang et al., "Mixtral of Experts" (2024, arXiv:2401.04088),
Sec. 2.1, writes the gate as `Softmax(TopK(x · W_g))`, which agrees with `gates` over `ℝ`. The
steps of `gates` and of `forward (sparse := true)` are those of the sparse block in Hugging Face
Transformers' `src/transformers/models/mixtral/modeling_mixtral.py`. Over `ℝ`,
`TorchLean.MoE.getScalar_gates_softmax` proves the gate statement above and
`TorchLean.MoE.forward_sparse` that the two evaluations agree (`TorchLean/NN/MoE.lean`).
`TorchLeanTest/IR/MoEImport.lean` imports a recorded capture of a top-2 block written in PyTorch.
In binary32 the imported graph comes within `8 · m / 2^24` of torch's output, for the largest
output magnitude `m`, and in `Float` it computes `forward` bit for bit.
-/

@[expose] public section

namespace TorchLean
namespace MoE

open TorchLean.Tensor

variable {α : Type} [Context α]

/-! ## Routing -/

/-- Whether the score `a` ranks above the score `b`: it is larger, or `b` is NaN and `a` is not.
-/
def above (a b : α) : Bool :=
  Context.isGreater a b || (Algebraic.isNaN b && !Algebraic.isNaN a)

/-- Whether expert `j` beats expert `i` on `scores`: its score ranks above (`above`), or neither
score ranks above the other and `j` comes first. -/
def isRankedAheadOf {E : Nat} (scores : Fin E → α) (j i : Fin E) : Bool :=
  above (scores j) (scores i) || (decide (j < i) && !above (scores i) (scores j))

/-- The number of experts that beat expert `i`. -/
def rank {E : Nat} (scores : Fin E → α) (i : Fin E) : Nat :=
  (Finset.univ.filter fun j => isRankedAheadOf scores j i = true).card

/-- Whether expert `i` is one of the `k` experts kept: fewer than `k` experts beat it. -/
def isKept {E : Nat} (k : Nat) (scores : Fin E → α) (i : Fin E) : Bool :=
  decide (rank scores i < k)

/-- The experts kept for a token, in increasing index. -/
def keptExperts {E : Nat} (k : Nat) (scores : Fin E → α) : List (Fin E) :=
  (List.finRange E).filter (isKept k scores)

variable [Storage α]

/-- One for the entries of a vector of scores that `isKept k` keeps and zero for the others. -/
def topkMaskVec {E : Nat} (k : Nat) (scores : Tensor α [E]) : Tensor α [E] :=
  Tensor.stackLeading fun i =>
    Tensor.scalar (if isKept k (fun j => scores.getScalar j) i then 1 else 0)

/-- `topkMaskVec` along the last axis of a tensor of any shape. A scalar is a row of one
entry, kept when `0 < k`. -/
def topkMaskInnermost (k : Nat) : {s : Shape} → Tensor α s → Tensor α s :=
  Tensor.lastAxisMap (if 0 < k then 1 else 0) fun _ => topkMaskVec k

/-! ## The layer -/

/-- Mixtral's gates for one token: the softmax of the router's logits, kept for the experts
`topkMaskVec` keeps (the `k` largest probabilities, NaN last) and divided by the sum of
the kept probabilities, and zero for the other experts. With `k = 0` nothing is kept and the
division is `0 / 0`. -/
def gates {E : Nat} (k : Nat) (logits : Tensor α [E]) : Tensor α [E] :=
  let probabilities := Tensor.softmax logits ⟨0, Nat.one_pos⟩
  let keptProbabilities := probabilities * topkMaskVec k probabilities
  keptProbabilities / Tensor.full _ (Tensor.sum keptProbabilities)

/-- The kept experts of Mixtral's sparse block for the probabilities `p`, in increasing index, each
with its gate: its probability divided by the sum of the kept probabilities, taken in increasing
index from zero. Mixtral sums them in decreasing order, and the two orders give the same bits for
`k ≤ 2`. -/
def keptGates {E : Nat} (k : Nat) (p : Fin E → α) : List (Fin E × α) :=
  let chosen := keptExperts k p
  let total := chosen.foldl (fun acc e => acc + p e) 0
  chosen.map fun e => (e, p e / total)

/-- The gated sum of the experts' outputs for one token, `Σₑ gatesₑ * outputsₑ`, added in
increasing expert index starting from zero. -/
def combine {E : Nat} {s : Shape} (gates : Tensor α [E]) (outputs : Fin E → Tensor α s) :
    Tensor α s :=
  (List.finRange E).foldl
    (fun acc e => acc + (Tensor.full _ (gates.getScalar e) * outputs e))
    (Tensor.full _ 0)

/-- A mixture-of-experts layer on one token `x`. By default every expert runs on `x` and their
outputs are combined (`combine`) with the gates of the router's logits (`gates`), zero for the
experts not kept. With `sparse := true` only the kept experts run, as in Mixtral's sparse block:
each output is multiplied by its gate in `keptGates`, and the products are added into zero in
increasing expert index, as the block's loop of `index_add_` over experts does. -/
def forward {E : Nat} {σ s : Shape} (k : Nat) (router : Tensor α σ → Tensor α [E])
    (experts : Fin E → Tensor α σ → Tensor α s) (x : Tensor α σ) (sparse : Bool := false) :
    Tensor α s :=
  if sparse then
    let probabilities := Tensor.softmax (router x) ⟨0, Nat.one_pos⟩
    (keptGates k fun e => probabilities.getScalar e).foldl
      (fun acc gate => acc + (experts gate.1 x * Tensor.full _ gate.2))
      (Tensor.full _ 0)
  else
    combine (gates k (router x)) fun e => experts e x

end MoE
end TorchLean

/-! ## The top-k mask along any axis -/

namespace TorchLean.MoE

open Shape TorchLean.Tensor

variable {α : Type} [Context α] [Storage α] {s : Shape}

/-- The top-`k` mask of `x` along `dim`: `topkMaskVec k` on every fiber along `dim`, computed by
moving `dim` last, applying the last-axis mask and moving it back. -/
def topkMask (k : Nat) (x : Tensor α s) (dim : Fin s.rank) : Tensor α s :=
  Tensor.alongAxis dim (fun x => topkMaskInnermost k x) x

/-- An entry of `topkMask k x dim` is the top-`k` mask of the fiber through it, at its index along
`dim`. -/
theorem topkMask_apply (k : Nat) (x : Tensor α s) (dim : Fin s.rank) (c : s.Coord) :
    topkMask k x dim c = (topkMaskVec k (x.fiber dim c)).getScalar
      (Coord.axisEquiv dim (shape := s) c).1 :=
  Tensor.alongAxis_apply (fun x => topkMaskInnermost k x) (fun _ => rfl) dim x c

/-- Along the last axis, `topkMask` is `topkMaskInnermost`. -/
theorem topkMask_last (k : Nat) (x : Tensor α s) (h : s.rank - 1 < s.rank) :
    topkMask k x ⟨s.rank - 1, h⟩ = topkMaskInnermost k x :=
  Tensor.alongAxis_of_last _ (fun x => topkMaskInnermost k x) x
    (show s.rank - 1 + 1 = s.rank by omega)

end TorchLean.MoE
