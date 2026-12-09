/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Wire
meta import Lean.Elab.Command
meta import Lean.Elab.Tactic.Basic

/-!
# The round trip of the wire codec

`Op.decode_encode` shows that `Op.decode` inverts `Op.encode` (`TorchLean.Tensor.Op.Wire`) at every
erased operator. Equality of erased operators is decided through it, by comparing wire records
(`Op.instDecidableEqErased`).

At most constructors the round trip is an evaluation of `Op.decode` through the tags before the
constructor's own, which `rfl` closes in the proof of `Op.decode_encode`. A constructor whose
decoder reads back a checked value has a private lemma `Op.Wire.decode_encode_<op>`: an axis below
the rank (`fin?`), a proposition (`prop?`, as `2 ≤ k` for `mulDivJet`), a mask, a list of axes or a
function by its name. The lemma states what `Op.decode` evaluates to, by `rfl`, and `simp` reads the
value back. A constructor with an enumerated argument, as the element of `add` or the reduction of
a loss, has its lemma declared by `decode_encode_by_cases`, which splits the argument before `rfl`.
These splits together take `Op.decode_encode` past the heartbeat budget of one declaration, so
each constructor has a declaration of its own. `decode_encode_case` closes each case of
`Op.decode_encode` by the constructor's lemma where there is one, and by `rfl` elsewhere.
-/

meta section

open Lean Meta Elab

/-- Whether an argument of type `type` is split into its constructors: `type` is an inductive type
with no parameters or indices, not recursive and with more than one constructor, as `Bool` or
`Op.NumericElement`. -/
def splitsArgument (type : Expr) : MetaM Bool := do
  let .const n _ := (← whnfR type).getAppFn | return false
  let some (.inductInfo i) := (← getEnv).find? n | return false
  return i.numParams == 0 && i.numIndices == 0 && !i.isRec && i.ctors.length > 1

/-- The goals left by splitting every local of `goal` that `splitsArgument` accepts, and every such
field of the constructors this exposes. -/
partial def splitArguments (goal : MVarId) : MetaM (List MVarId) := goal.withContext do
  for d in ← getLCtx do
    if !d.isImplementationDetail && (← splitsArgument d.type) then
      return (← (← goal.cases d.fvarId).toList.mapM (splitArguments ·.mvarId)).flatten
  return [goal]

/-- The private name of the round trip of the constructor `Op.c`, `Op.Wire.decode_encode_c`. -/
def roundTripName (env : Environment) (c : Name) : Name :=
  mkPrivateName env (.str ``TorchLean.Op.Wire s!"decode_encode_{c.getString!}")

/-- `round_trip% c` is the round trip of the constructor `Op.c`,
`∀ args, decode (encode ⟨_, _, Op.c args⟩) = some ⟨_, _, Op.c args⟩`. -/
elab "round_trip% " c:ident : term => do
  let ctor := ``TorchLean.Op ++ c.getId
  let info ← getConstInfoCtor ctor
  let roundTrip ← Term.elabTerm (← `(fun ins outs (op : TorchLean.Op ins outs) =>
    TorchLean.Op.decode (TorchLean.Op.encode ⟨ins, outs, op⟩) = some ⟨ins, outs, op⟩)) none
  Term.synthesizeSyntheticMVarsNoPostponing
  let roundTrip ← instantiateMVars roundTrip
  forallTelescope info.type fun xs op => do
    let args := op.getAppArgs.push (mkAppN (← mkConstWithFreshMVarLevels ctor) xs)
    mkForallFVars xs (roundTrip.beta args)

/-- Introduces the arguments, splits them (`splitArguments`) and closes each case by `rfl`. -/
elab "split_arguments_rfl" : tactic => Tactic.liftMetaFinishingTactic fun goal => do
  let (_, goal) ← goal.intros
  for goal in ← splitArguments goal do goal.refl

/-- `decode_encode_by_cases c₁ … cₙ` declares the round trip `round_trip% cᵢ` of each constructor
`Op.cᵢ` under its private name (`roundTripName`), proved by `split_arguments_rfl`. Each is a
theorem of its own, with its own heartbeat budget. -/
macro "decode_encode_by_cases" cs:ident+ : command => do
  return ⟨mkNullNode <| ← cs.mapM fun c => `(private theorem
    $(mkIdent (.mkSimple s!"decode_encode_{c.getId}")) : round_trip% $c := by split_arguments_rfl)⟩

/-- Closes the goal `Op.decode (Op.encode ⟨_, _, Op.c ..⟩) = some ⟨_, _, Op.c ..⟩`, tagged `c` by
`cases`, by the round trip of `Op.c` (`roundTripName`) where this file declares one, and by `rfl`
elsewhere. -/
elab "decode_encode_case" : tactic => Tactic.liftMetaFinishingTactic fun goal => do
  let name := roundTripName (← getEnv) (← goal.getTag)
  if (← getEnv).contains name then
    let [] ← goal.apply (← mkConstWithFreshMVarLevels name)
      | throwError "decode_encode_case: {name} leaves goals"
  else goal.refl

end

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

namespace Op.Wire

/-- The round trip of `cumsum`. -/
private theorem decode_encode_cumsum (s : Shape) (dim : Fin (s.rank)) (order : ReduceOrder) :
    decode (encode ⟨_, _, Op.cumsum (s := s) (dim := dim) (order := order)⟩) =
      some ⟨_, _, Op.cumsum (s := s) (dim := dim) (order := order)⟩ := by
  have heval : decode (encode ⟨_, _, Op.cumsum (s := s) (dim := dim) (order := order)⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      pure ⟨_, _, Op.cumsum (s := s) (dim := dim) (order := order)⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `softmax`. -/
private theorem decode_encode_softmax (s : Shape) (dim : Fin (s.rank)) :
    decode (encode ⟨_, _, Op.softmax (s := s) (dim := dim)⟩) = some ⟨_, _, Op.softmax (s := s)
        (dim := dim)⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.softmax (s := s) (dim := dim)⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      pure ⟨_, _, Op.softmax (s := s) (dim := dim)⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `logSoftmax`. -/
private theorem decode_encode_logSoftmax (s : Shape) (dim : Fin (s.rank)) :
    decode (encode ⟨_, _, Op.logSoftmax (s := s) (dim := dim)⟩) = some ⟨_, _, Op.logSoftmax
        (s := s) (dim := dim)⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.logSoftmax (s := s) (dim := dim)⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      pure ⟨_, _, Op.logSoftmax (s := s) (dim := dim)⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `attentionFromScores`. -/
private theorem decode_encode_attentionFromScores (batch : Shape) (rows : Nat) (keys : Nat)
    (width : Nat) (mask : Option (Tensor Bool [rows, keys])) :
    decode (encode ⟨_, _, Op.attentionFromScores (batch := batch) (rows := rows) (keys := keys)
        (width := width) (mask := mask)⟩) = some ⟨_, _, Op.attentionFromScores (batch := batch)
        (rows := rows) (keys := keys) (width := width) (mask := mask)⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.attentionFromScores (batch := batch) (rows := rows)
      (keys := keys) (width := width) (mask := mask)⟩) =
    (do
      let mask ← mask? rows keys ((mask.map maskEntries))
      pure ⟨_, _, Op.attentionFromScores (batch := batch) (rows := rows) (keys := keys)
          (width := width) (mask := mask)⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `sort`. -/
private theorem decode_encode_sort (s : Shape) (dim : Fin (s.rank)) (descending : Bool)
    (e : Op.Element) :
    decode (encode ⟨_, _, Op.sort (s := s) (dim := dim)
        (descending := descending) e⟩) = some ⟨_, _, Op.sort (s := s) (dim := dim)
        (descending := descending) e⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.sort (s := s) (dim := dim) (descending := descending)
      e⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      pure ⟨_, _, Op.sort (s := s) (dim := dim) (descending := descending) e⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `topk`. -/
private theorem decode_encode_topk (s : Shape) (dim : Fin (s.rank)) (k : Nat) (largest : Bool)
    (h : k ≤ s.extent dim) :
    decode (encode ⟨_, _, Op.topk (s := s) (dim := dim) (k := k) (largest := largest)
        (h := h)⟩) = some ⟨_, _, Op.topk (s := s) (dim := dim) (k := k) (largest := largest)
        (h := h)⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.topk (s := s) (dim := dim) (k := k) (largest := largest)
      (h := h)⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      let ⟨h⟩ ← prop? (k ≤ s.extent dim)
      pure ⟨_, _, Op.topk (s := s) (dim := dim) (k := k) (largest := largest) (h := h)⟩) := rfl
  rw [heval]
  simp [h]

/-- The round trip of `gather`. -/
private theorem decode_encode_gather (s : Shape) (t : Shape) (dims : List (Fin (s.rank)))
    (batchDims : List (Fin (s.rank) × Fin (t.rank))) (h : Shape.GatherValid s t dims batchDims)
    (e : Op.Element) :
    decode (encode ⟨_, _, Op.gather (s := s) (t := t) (dims := dims) (batchDims := batchDims)
        (h := h) e⟩) = some ⟨_, _, Op.gather (s := s) (t := t) (dims := dims)
        (batchDims := batchDims) (h := h) e⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.gather (s := s) (t := t) (dims := dims)
      (batchDims := batchDims) (h := h) e⟩) =
    (do
      let dims ← finList? (s.rank) ((dims.map (·.val)))
      let batchDims ← finPairs? (s.rank) (t.rank) ((batchDims.map fun p => (p.1.val, p.2.val)))
      let ⟨h⟩ ← prop? (Shape.GatherValid s t dims batchDims)
      pure ⟨_, _, Op.gather (s := s) (t := t) (dims := dims) (batchDims := batchDims)
          (h := h) e⟩) := rfl
  rw [heval]
  simp [h]

/-- The round trip of `rand`. -/
private theorem decode_encode_rand (s : Shape) (key : UInt64) :
    decode (encode ⟨_, _, Op.rand (s := s) (key := key)⟩) = some ⟨_, _, Op.rand
        (s := s) (key := key)⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.rand (s := s) (key := key)⟩) =
    (do
      let key ← uint64? (key.toNat)
      pure ⟨_, _, Op.rand (s := s) (key := key)⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `randn`. -/
private theorem decode_encode_randn (s : Shape) (key : UInt64) :
    decode (encode ⟨_, _, Op.randn (s := s) (key := key)⟩) = some ⟨_, _, Op.randn
        (s := s) (key := key)⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.randn (s := s) (key := key)⟩) =
    (do
      let key ← uint64? (key.toNat)
      pure ⟨_, _, Op.randn (s := s) (key := key)⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `mulDivJet`. -/
private theorem decode_encode_mulDivJet (s : Shape) (k : Nat) (hk : 2 ≤ k) :
    decode (encode ⟨_, _, Op.mulDivJet (s := s) k hk⟩) =
      some ⟨_, _, Op.mulDivJet (s := s) k hk⟩ := by
  have heval : decode (encode ⟨_, _, Op.mulDivJet (s := s) k hk⟩) =
    (do
      let ⟨hk⟩ ← prop? (2 ≤ k)
      pure ⟨_, _, Op.mulDivJet (s := s) k hk⟩) := rfl
  rw [heval]
  simp [hk]

/-- The round trip of `cumprod`. -/
private theorem decode_encode_cumprod (s : Shape) (dim : Fin (s.rank)) (order : ReduceOrder) :
    decode (encode ⟨_, _, Op.cumprod (s := s) (dim := dim) (order := order)⟩) =
      some ⟨_, _, Op.cumprod (s := s) (dim := dim) (order := order)⟩ := by
  have heval : decode (encode ⟨_, _, Op.cumprod (s := s) (dim := dim) (order := order)⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      pure ⟨_, _, Op.cumprod (s := s) (dim := dim) (order := order)⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `cummax`. -/
private theorem decode_encode_cummax (s : Shape) (dim : Fin (s.rank)) (order : ReduceOrder) :
    decode (encode ⟨_, _, Op.cummax (s := s) (dim := dim) (order := order)⟩) =
      some ⟨_, _, Op.cummax (s := s) (dim := dim) (order := order)⟩ := by
  have heval : decode (encode ⟨_, _, Op.cummax (s := s) (dim := dim) (order := order)⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      pure ⟨_, _, Op.cummax (s := s) (dim := dim) (order := order)⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `cummin`. -/
private theorem decode_encode_cummin (s : Shape) (dim : Fin (s.rank)) (order : ReduceOrder) :
    decode (encode ⟨_, _, Op.cummin (s := s) (dim := dim) (order := order)⟩) =
      some ⟨_, _, Op.cummin (s := s) (dim := dim) (order := order)⟩ := by
  have heval : decode (encode ⟨_, _, Op.cummin (s := s) (dim := dim) (order := order)⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      pure ⟨_, _, Op.cummin (s := s) (dim := dim) (order := order)⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `cosineLoss`. -/
private theorem decode_encode_cosineLoss (s : Shape) (dims : List (Fin (s.rank))) (keepdim : Bool) :
    decode (encode ⟨_, _, Op.cosineLoss (s := s) dims keepdim⟩) =
      some ⟨_, _, Op.cosineLoss (s := s) dims keepdim⟩ := by
  have heval : decode (encode ⟨_, _, Op.cosineLoss (s := s) dims keepdim⟩) =
    (do
      let dims ← finList? (s.rank) (dims.map (·.val))
      pure ⟨_, _, Op.cosineLoss (s := s) dims keepdim⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `crossEntropy`, at the mean and at the sum, of logits and of probabilities. -/
private theorem decode_encode_crossEntropy (s : Shape) (dim : Fin (s.rank))
    (reduction : Loss.Reduction) (input : Op.CrossEntropyInput) :
    decode (encode ⟨_, _, Op.crossEntropy (s := s) dim reduction input⟩) =
      some ⟨_, _, Op.crossEntropy (s := s) dim reduction input⟩ := by
  have heval : decode (encode ⟨_, _, Op.crossEntropy (s := s) dim reduction input⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      pure ⟨_, _, Op.crossEntropy (s := s) dim reduction input⟩) := by
    cases reduction <;> cases input <;> rfl
  rw [heval]
  simp

/-- The round trip of `distillLoss`, at the mean and at the sum. -/
private theorem decode_encode_distillLoss (s : Shape) (dim : Fin (s.rank))
    (reduction : Loss.Reduction) :
    decode (encode ⟨_, _, Op.distillLoss (s := s) (dim := dim) (reduction := reduction)⟩) =
      some ⟨_, _, Op.distillLoss (s := s) (dim := dim) (reduction := reduction)⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.distillLoss (s := s) (dim := dim)
      (reduction := reduction)⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      pure ⟨_, _, Op.distillLoss (s := s) (dim := dim) (reduction := reduction)⟩) := by
    cases reduction <;> rfl
  rw [heval]
  simp

/-- The round trip of `reshape`. -/
private theorem decode_encode_reshape (s : Shape) (t : Shape) (h : s.size = t.size)
    (e : Op.Element) :
    decode (encode ⟨_, _, Op.reshape (s := s) (t := t) (h := h) e⟩) = some ⟨_, _, Op.reshape
        (s := s) (t := t) (h := h) e⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.reshape (s := s) (t := t) (h := h) e⟩) =
    (do
      let ⟨h⟩ ← prop? (s.size = t.size)
      pure ⟨_, _, Op.reshape (s := s) (t := t) (h := h) e⟩) := rfl
  rw [heval]
  simp [h]

/-- The round trip of `permute`. -/
private theorem decode_encode_permute (s : Shape) (perm : Equiv.Perm (Fin (s.rank))) (out : Shape)
    (hout : out = s.permute perm) (e : Op.Element) :
    decode (encode ⟨_, _, Op.permute (s := s) (perm := perm) (out := out)
        (hout := hout) e⟩) = some ⟨_, _, Op.permute (s := s) (perm := perm) (out := out)
        (hout := hout) e⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.permute (s := s) (perm := perm) (out := out)
      (hout := hout) e⟩) =
    (do
      let perm ← equiv? (s.rank) (s.rank) ((List.ofFn fun i => (perm i).val))
      let ⟨hout⟩ ← prop? (out = s.permute perm)
      pure ⟨_, _, Op.permute (s := s) (perm := perm) (out := out) (hout := hout) e⟩) := rfl
  rw [heval]
  simp [hout]

/-- The round trip of `broadcast`. -/
private theorem decode_encode_broadcast (s : Shape) (t : Shape) (dims : Fin s.rank → Fin t.rank)
    (h : Shape.BroadcastDims s t dims) (e : Op.Element) :
    decode (encode ⟨_, _, Op.broadcast (s := s) (t := t) dims h e⟩) =
      some ⟨_, _, Op.broadcast (s := s) (t := t) dims h e⟩ := by
  have heval : decode (encode ⟨_, _, Op.broadcast (s := s) (t := t) dims h e⟩) =
    (do
      let dims ← finFun? s.rank t.rank (List.ofFn fun i => (dims i).val)
      let ⟨h⟩ ← prop? (Shape.BroadcastDims s t dims)
      pure ⟨_, _, Op.broadcast (s := s) (t := t) dims h e⟩) := rfl
  rw [heval]
  simp [h]

/-- The round trip of `matmul`, at every value of the vector flags. -/
private theorem decode_encode_matmul (batchA : Shape) (batchB : Shape) (batch : Shape) (m : Nat)
    (n : Nat) (p : Nat) (lv rv : Bool) (hl : lv = true → m = 1) (hr : rv = true → p = 1)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (order : ReduceOrder) :
    decode (encode ⟨_, _, Op.matmul (batchA := batchA) (batchB := batchB) (batch := batch)
        (m := m) (n := n) (p := p) lv rv hl hr broadcastA broadcastB order⟩) =
      some ⟨_, _, Op.matmul (batchA := batchA) (batchB := batchB) (batch := batch) (m := m)
        (n := n) (p := p) lv rv hl hr broadcastA broadcastB order⟩ := by
  have heval : decode (encode ⟨_, _, Op.matmul (batchA := batchA) (batchB := batchB)
      (batch := batch) (m := m) (n := n) (p := p) lv rv hl hr broadcastA broadcastB order⟩) =
    (do
      let ⟨hl⟩ ← prop? (lv = true → m = 1)
      let ⟨hr⟩ ← prop? (rv = true → p = 1)
      let ⟨broadcastA⟩ ← prop? (Shape.CanBroadcastTo batchA batch)
      let ⟨broadcastB⟩ ← prop? (Shape.CanBroadcastTo batchB batch)
      pure ⟨_, _, Op.matmul (batchA := batchA) (batchB := batchB) (batch := batch) (m := m)
          (n := n) (p := p) lv rv hl hr broadcastA broadcastB order⟩) := rfl
  rw [heval, prop?_of hl, prop?_of hr, prop?_of broadcastA, prop?_of broadcastB]
  rfl

/-- The round trip of `scaledMatmul`, at every value of the vector flags. -/
private theorem decode_encode_scaledMatmul (batchA : Shape) (batchB : Shape) (batch : Shape)
    (m : Nat) (n : Nat) (p : Nat) (lv rv : Bool) (hl : lv = true → m = 1) (hr : rv = true → p = 1)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (order : ReduceOrder) :
    decode (encode ⟨_, _, Op.scaledMatmul (batchA := batchA) (batchB := batchB) (batch := batch)
        (m := m) (n := n) (p := p) lv rv hl hr broadcastA broadcastB order⟩) =
      some ⟨_, _, Op.scaledMatmul (batchA := batchA) (batchB := batchB) (batch := batch) (m := m)
        (n := n) (p := p) lv rv hl hr broadcastA broadcastB order⟩ := by
  have heval : decode (encode ⟨_, _, Op.scaledMatmul (batchA := batchA) (batchB := batchB)
      (batch := batch) (m := m) (n := n) (p := p) lv rv hl hr broadcastA broadcastB order⟩) =
    (do
      let ⟨hl⟩ ← prop? (lv = true → m = 1)
      let ⟨hr⟩ ← prop? (rv = true → p = 1)
      let ⟨broadcastA⟩ ← prop? (Shape.CanBroadcastTo batchA batch)
      let ⟨broadcastB⟩ ← prop? (Shape.CanBroadcastTo batchB batch)
      pure ⟨_, _, Op.scaledMatmul (batchA := batchA) (batchB := batchB) (batch := batch) (m := m)
          (n := n) (p := p) lv rv hl hr broadcastA broadcastB order⟩) := rfl
  rw [heval, prop?_of hl, prop?_of hr, prop?_of broadcastA, prop?_of broadcastB]
  rfl

/-- The round trip of `conv`, at every leading shape and over any input and result shapes given by
their equations. -/
private theorem decode_encode_conv (s : Shape) (k : Shape) (r : Nat) (dims : Shape.ConvDims s k r)
    (stride : Fin r → Nat) (padLow : Fin r → Nat) (padHigh : Fin r → Nat)
    (dilation : Fin r → Nat) (groups : Nat) (lead x y : Shape)
    (hlead : s.extent (dims.input ⟨0, by omega⟩) = lead.size)
    (hx : x = s.expandAxis (dims.input ⟨0, by omega⟩) lead)
    (hy : y = (s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1).expandAxis
      (dims.output stride padLow padHigh (fun _ => 1) dilation 1 ⟨0, by omega⟩) lead)
    (valid : dims.Valid stride (fun _ => 1) dilation groups 1) :
    decode (encode ⟨_, _, Op.conv (s := s) (k := k) (r := r) (dims := dims) (stride := stride)
        (padLow := padLow) (padHigh := padHigh) (dilation := dilation)
        (groups := groups) hlead hx hy valid⟩) = some ⟨_, _, Op.conv (s := s) (k := k) (r := r)
        (dims := dims) (stride := stride) (padLow := padLow) (padHigh := padHigh)
        (dilation := dilation) (groups := groups) hlead hx hy valid⟩ := by
  subst hx hy
  have heval : decode (encode ⟨_, _, Op.conv (s := s) (k := k) (r := r) (dims := dims)
      (stride := stride) (padLow := padLow) (padHigh := padHigh) (dilation := dilation)
      (groups := groups) hlead rfl rfl valid⟩) =
    (do
      let dimsIn ← equiv? (r + 2) s.rank ((List.ofFn fun i => (dims.input i).val))
      let dimsKer ← equiv? (r + 2) k.rank ((List.ofFn fun i => (dims.kernel i).val))
      let dims : Shape.ConvDims s k r := ⟨dimsIn, dimsKer⟩
      let stride ← fun? r ((List.ofFn stride))
      let padLow ← fun? r ((List.ofFn padLow))
      let padHigh ← fun? r ((List.ofFn padHigh))
      let dilation ← fun? r ((List.ofFn dilation))
      let ⟨hlead⟩ ← prop? (s.extent (dims.input ⟨0, Nat.zero_lt_succ _⟩) = lead.size)
      let ⟨valid⟩ ← prop? (dims.Valid stride (fun _ => 1) dilation groups 1)
      pure ⟨_, _, Op.conv (s := s) (k := k) (r := r) (dims := dims) (stride := stride)
          (padLow := padLow) (padHigh := padHigh) (dilation := dilation) (groups := groups)
          (lead := lead) hlead rfl rfl valid⟩) := rfl
  rw [heval]
  simp only [equiv?_ofFn, fun?_ofFn, bind, Option.bind, prop?_of hlead, prop?_of valid]
  rfl

/-- The round trip of `pool`. -/
private theorem decode_encode_pool (s : Shape) (op : PoolOp) (window : Shape.Window s.rank)
    (ceilMode : Bool) (order : ReduceOrder) :
    decode (encode ⟨_, _, Op.pool (s := s) (op := op) (window := window) (ceilMode := ceilMode)
        (order := order)⟩) = some ⟨_, _, Op.pool (s := s) (op := op) (window := window)
        (ceilMode := ceilMode) (order := order)⟩ := by
  have heval : decode (encode ⟨_, _, Op.pool (s := s) (op := op) (window := window)
      (ceilMode := ceilMode) (order := order)⟩) =
    (do
      let op ← poolOp? ((poolOpCode op))
      let window ← window? s.rank (List.ofFn window.kernel) (List.ofFn window.stride)
        (List.ofFn window.padLow) (List.ofFn window.padHigh) (List.ofFn window.dilation)
      pure ⟨_, _, Op.pool (s := s) (op := op) (window := window) (ceilMode := ceilMode)
          (order := order)⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `smoothMaxPool`. -/
private theorem decode_encode_smoothMaxPool (s : Shape) (window : Shape.Window s.rank)
    (ceilMode : Bool) :
    decode (encode ⟨_, _, Op.smoothMaxPool (s := s) (window := window) (ceilMode := ceilMode)⟩) =
      some ⟨_, _, Op.smoothMaxPool (s := s) (window := window) (ceilMode := ceilMode)⟩ := by
  have heval : decode (encode ⟨_, _, Op.smoothMaxPool (s := s) (window := window)
      (ceilMode := ceilMode)⟩) =
    (do
      let window ← window? s.rank (List.ofFn window.kernel) (List.ofFn window.stride)
        (List.ofFn window.padLow) (List.ofFn window.padHigh) (List.ofFn window.dilation)
      pure ⟨_, _, Op.smoothMaxPool (s := s) (window := window) (ceilMode := ceilMode)⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `layerNorm`, at every leading and normalized shape and over any input given
by its equation. -/
private theorem decode_encode_layerNorm (seqLen embedDim : Nat) (lead normalized x : Shape)
    (hlead : seqLen = lead.size) (hnormalized : embedDim = normalized.size)
    (hx : x = lead ++ normalized) :
    decode (encode ⟨_, _, Op.layerNorm (seqLen := seqLen) (embedDim := embedDim) hlead
        hnormalized hx⟩) =
      some ⟨_, _, Op.layerNorm (seqLen := seqLen) (embedDim := embedDim) hlead hnormalized hx⟩ := by
  subst hx
  have heval : decode (encode ⟨_, _, Op.layerNorm (seqLen := seqLen) (embedDim := embedDim)
      (lead := lead) (normalized := normalized) hlead hnormalized rfl⟩) =
    (do
      let ⟨hlead⟩ ← prop? (seqLen = lead.size)
      let ⟨hnormalized⟩ ← prop? (embedDim = normalized.size)
      pure ⟨_, _, Op.layerNorm (seqLen := seqLen) (embedDim := embedDim) (lead := lead)
          (normalized := normalized) hlead hnormalized rfl⟩) := rfl
  rw [heval]
  simp only [bind, Option.bind, prop?_of hlead, prop?_of hnormalized]
  rfl

/-- The round trip of `batchNorm`. -/
private theorem decode_encode_batchNorm (s : Shape) (dim : Fin (s.rank)) :
    decode (encode ⟨_, _, Op.batchNorm (s := s) dim⟩) =
      some ⟨_, _, Op.batchNorm (s := s) dim⟩ := by
  have heval : decode (encode ⟨_, _, Op.batchNorm (s := s) dim⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      pure ⟨_, _, Op.batchNorm (s := s) dim⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `batchNormRunning`. -/
private theorem decode_encode_batchNormRunning (s : Shape) (dim : Fin (s.rank)) :
    decode (encode ⟨_, _, Op.batchNormRunning (s := s) dim⟩) =
      some ⟨_, _, Op.batchNormRunning (s := s) dim⟩ := by
  have heval : decode (encode ⟨_, _, Op.batchNormRunning (s := s) dim⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      pure ⟨_, _, Op.batchNormRunning (s := s) dim⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `multiheadAttention`. -/
private theorem decode_encode_multiheadAttention (batch : Shape) (n : Nat) (numHeads : Nat)
    (dModel : Nat) (headDim : Nat) (h1 : n ≠ 0) (mask : Option (Tensor Bool [n, n])) :
    decode (encode ⟨_, _, Op.multiheadAttention (batch := batch) (n := n) (numHeads := numHeads)
        (dModel := dModel) (headDim := headDim) (h1 := h1)
        (mask := mask)⟩) = some ⟨_, _, Op.multiheadAttention (batch := batch) (n := n)
        (numHeads := numHeads) (dModel := dModel) (headDim := headDim) (h1 := h1)
        (mask := mask)⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.multiheadAttention (batch := batch) (n := n)
      (numHeads := numHeads) (dModel := dModel) (headDim := headDim) (h1 := h1)
      (mask := mask)⟩) =
    (do
      let ⟨h1⟩ ← prop? (n ≠ 0)
      let mask ← mask? n n (mask.map maskEntries)
      pure ⟨_, _, Op.multiheadAttention (batch := batch) (n := n) (numHeads := numHeads)
          (dModel := dModel) (headDim := headDim) (h1 := h1) (mask := mask)⟩) := rfl
  rw [heval]
  simp [h1]

/-- The round trip of `convTranspose`. -/
private theorem decode_encode_convTranspose (s : Shape) (k : Shape) (r : Nat)
    (dims : Shape.ConvDims s k r) (stride : Fin r → Nat) (padLow : Fin r → Nat)
    (padHigh : Fin r → Nat) (outputPadding : Fin r → Nat) (dilation : Fin r → Nat) (groups : Nat) :
    decode (encode ⟨_, _, Op.convTranspose (s := s) (k := k) (r := r) (dims := dims)
        (stride := stride) (padLow := padLow) (padHigh := padHigh)
        (outputPadding := outputPadding) (dilation := dilation)
        (groups := groups)⟩) = some ⟨_, _, Op.convTranspose (s := s) (k := k) (r := r)
        (dims := dims) (stride := stride) (padLow := padLow) (padHigh := padHigh)
        (outputPadding := outputPadding) (dilation := dilation) (groups := groups)⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.convTranspose (s := s) (k := k) (r := r) (dims := dims)
      (stride := stride) (padLow := padLow) (padHigh := padHigh) (outputPadding := outputPadding)
      (dilation := dilation) (groups := groups)⟩) =
    (do
      let dimsIn ← equiv? (r + 2) s.rank ((List.ofFn fun i => (dims.input i).val))
      let dimsKer ← equiv? (r + 2) k.rank ((List.ofFn fun i => (dims.kernel i).val))
      let dims : Shape.ConvDims s k r := ⟨dimsIn, dimsKer⟩
      let stride ← fun? r ((List.ofFn stride))
      let padLow ← fun? r ((List.ofFn padLow))
      let padHigh ← fun? r ((List.ofFn padHigh))
      let outputPadding ← fun? r ((List.ofFn outputPadding))
      let dilation ← fun? r ((List.ofFn dilation))
      pure ⟨_, _, Op.convTranspose (s := s) (k := k) (r := r) (dims := dims) (stride := stride)
          (padLow := padLow) (padHigh := padHigh) (outputPadding := outputPadding)
          (dilation := dilation) (groups := groups)⟩) := rfl
  rw [heval]
  simp only [equiv?_ofFn, fun?_ofFn]
  rfl

/-- The round trip of `special`, which reads the function back from its name
(`SpecialFn.ofTorchName?_torchName`). -/
private theorem decode_encode_special (orders : List ℕ) (f : SpecialFn orders.length) (s : Shape) :
    decode (encode ⟨_, _, Op.special orders f (s := s)⟩) =
      some ⟨_, _, Op.special orders f (s := s)⟩ := by
  have h : decode (encode ⟨_, _, Op.special orders f (s := s)⟩) =
      (do let f ← SpecialFn.ofTorchName? orders.length f.torchName
          pure ⟨_, _, Op.special orders f (s := s)⟩) := rfl
  rw [h, SpecialFn.ofTorchName?_torchName]
  rfl

/-- The round trip of `complexUnary`, which reads the function back from its name
(`ComplexFn.ofJaxName?_jaxName`). -/
private theorem decode_encode_complexUnary (f : ComplexFn) (s : Shape) :
    decode (encode ⟨_, _, Op.complexUnary f (s := s)⟩) =
        some ⟨_, _, Op.complexUnary f (s := s)⟩ := by
  have h : decode (encode ⟨_, _, Op.complexUnary f (s := s)⟩) =
      (do let f ← ComplexFn.ofJaxName? f.jaxName
          pure ⟨_, _, Op.complexUnary f (s := s)⟩) := rfl
  rw [h, ComplexFn.ofJaxName?_jaxName]
  rfl

/-- The round trip of `argmax`. -/
private theorem decode_encode_argmax (s : Shape) (dim : Fin (s.rank)) (keepdim : Bool)
    (h : 0 < s.extent dim) :
    decode (encode ⟨_, _, Op.argmax (s := s) (dim := dim) (keepdim := keepdim)
        (h := h)⟩) = some ⟨_, _, Op.argmax (s := s) (dim := dim) (keepdim := keepdim) (h := h)⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.argmax (s := s) (dim := dim) (keepdim := keepdim)
      (h := h)⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      let ⟨h⟩ ← prop? (0 < s.extent dim)
      pure ⟨_, _, Op.argmax (s := s) (dim := dim) (keepdim := keepdim) (h := h)⟩) := rfl
  rw [heval]
  simp [h]

/-- The round trip of `argmin`. -/
private theorem decode_encode_argmin (s : Shape) (dim : Fin (s.rank)) (keepdim : Bool)
    (h : 0 < s.extent dim) :
    decode (encode ⟨_, _, Op.argmin (s := s) (dim := dim) (keepdim := keepdim)
        (h := h)⟩) = some ⟨_, _, Op.argmin (s := s) (dim := dim) (keepdim := keepdim) (h := h)⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.argmin (s := s) (dim := dim) (keepdim := keepdim)
      (h := h)⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      let ⟨h⟩ ← prop? (0 < s.extent dim)
      pure ⟨_, _, Op.argmin (s := s) (dim := dim) (keepdim := keepdim) (h := h)⟩) := rfl
  rw [heval]
  simp [h]

/-- The round trip of `flip`. -/
private theorem decode_encode_flip (s : Shape) (dims : List (Fin (s.rank))) (e : Op.Element) :
    decode (encode ⟨_, _, Op.flip (s := s) (dims := dims) e⟩) = some ⟨_, _, Op.flip (s := s)
        (dims := dims) e⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.flip (s := s) (dims := dims) e⟩) =
    (do
      let dims ← finList? (s.rank) ((dims.map (·.val)))
      pure ⟨_, _, Op.flip (s := s) (dims := dims) e⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `broadcastedIota`. -/
private theorem decode_encode_broadcastedIota (s : Shape) (dim : Fin (s.rank)) :
    decode (encode ⟨_, _, Op.broadcastedIota (s := s) (dim := dim)⟩) =
        some ⟨_, _, Op.broadcastedIota (s := s)
        (dim := dim)⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.broadcastedIota (s := s) (dim := dim)⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      pure ⟨_, _, Op.broadcastedIota (s := s) (dim := dim)⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `cast`. -/
private theorem decode_encode_cast (s : Shape) (source : Op.CastSource) :
    decode (encode ⟨_, _, Op.cast (s := s) source⟩) = some ⟨_, _, Op.cast (s := s) source⟩ := by
  have heval : decode (encode ⟨_, _, Op.cast (s := s) source⟩) =
      some ⟨_, _, Op.cast (s := s) (castSourceOfCode (castSourceCode source))⟩ := rfl
  rw [heval, castSourceOfCode_code]

/-- The round trip of `decodeIndex`. -/
private theorem decode_encode_decodeIndex (s : Shape) (bounds : List Nat) (signed : Bool)
    (width : Nat) (h : (∀ b ∈ bounds, 0 < b) ∨ s.size = 0) :
    decode (encode ⟨_, _, Op.decodeIndex (s := s) bounds signed width h⟩) =
      some ⟨_, _, Op.decodeIndex (s := s) bounds signed width h⟩ := by
  have heval : decode (encode ⟨_, _, Op.decodeIndex (s := s) bounds signed width h⟩) =
    (do
      let ⟨h⟩ ← prop? ((∀ b ∈ bounds, 0 < b) ∨ s.size = 0)
      pure ⟨_, _, Op.decodeIndex (s := s) bounds signed width h⟩) := rfl
  rw [heval]
  simp [prop?_of h]

/-- The round trip of `scaledDotProductAttention`. -/
private theorem decode_encode_scaledDotProductAttention (batch : Shape) (rows : Nat) (keys : Nat)
    (depth : Nat) (width : Nat) (mask : Option (Tensor Bool [rows, keys]))
    (schedule : Softmax.Schedule) :
    decode (encode ⟨_, _, Op.scaledDotProductAttention (batch := batch) (rows := rows)
        (keys := keys) (depth := depth) (width := width) (mask := mask) (schedule := schedule)⟩) =
      some ⟨_, _, Op.scaledDotProductAttention (batch := batch) (rows := rows) (keys := keys)
        (depth := depth) (width := width) (mask := mask) (schedule := schedule)⟩ :=
  by
  have heval : decode (encode ⟨_, _, Op.scaledDotProductAttention (batch := batch) (rows := rows)
      (keys := keys) (depth := depth) (width := width) (mask := mask) (schedule := schedule)⟩) =
    (do
      let mask ← mask? rows keys ((mask.map maskEntries))
      let schedule := scheduleOfCode ((scheduleCode schedule))
      pure ⟨_, _, Op.scaledDotProductAttention (batch := batch) (rows := rows) (keys := keys)
          (depth := depth) (width := width) (mask := mask) (schedule := schedule)⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `reduce`. -/
private theorem decode_encode_reduce (s : Shape) (op : Tensor.ReduceOp) (dims : List (Fin (s.rank)))
    (keepdim : Bool) (h : op = .max ∨ op = .min → ∀ d ∈ dims, 0 < s.extent d)
    (order : ReduceOrder) :
    decode (encode ⟨_, _, Op.reduce (s := s) op dims keepdim h order⟩) =
      some ⟨_, _, Op.reduce (s := s) op dims keepdim h order⟩ := by
  have heval : decode (encode ⟨_, _, Op.reduce (s := s) op dims keepdim h order⟩) =
    (do
      let op ← reduceOp? (reduceOpCode op)
      let dims ← finList? (s.rank) (dims.map (·.val))
      let ⟨h⟩ ← prop? (op = .max ∨ op = .min → ∀ d ∈ dims, 0 < s.extent d)
      pure ⟨_, _, Op.reduce (s := s) op dims keepdim h order⟩) := rfl
  rw [heval]
  simp [prop?_of h]

/-- The round trip of `mean`. -/
private theorem decode_encode_mean (s : Shape) (dims : List (Fin (s.rank))) (keepdim : Bool)
    (order : ReduceOrder) :
    decode (encode ⟨_, _, Op.mean (s := s) dims keepdim order⟩) =
      some ⟨_, _, Op.mean (s := s) dims keepdim order⟩ := by
  have heval : decode (encode ⟨_, _, Op.mean (s := s) dims keepdim order⟩) =
    (do
      let dims ← finList? (s.rank) (dims.map (·.val))
      pure ⟨_, _, Op.mean (s := s) dims keepdim order⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `contract`. -/
private theorem decode_encode_contract (s t : Shape) (dims batchDims : List
    (Fin s.rank × Fin t.rank)) (h : Shape.ContractValid s t dims batchDims) (order : ReduceOrder) :
    decode (encode ⟨_, _, Op.contract (s := s) (t := t) dims batchDims h order⟩) =
      some ⟨_, _, Op.contract (s := s) (t := t) dims batchDims h order⟩ := by
  have heval : decode (encode ⟨_, _, Op.contract (s := s) (t := t) dims batchDims h order⟩) =
    (do
      let dims ← finPairs? s.rank t.rank (dims.map fun p => (p.1.val, p.2.val))
      let batchDims ← finPairs? s.rank t.rank (batchDims.map fun p => (p.1.val, p.2.val))
      let ⟨h⟩ ← prop? (Shape.ContractValid s t dims batchDims)
      pure ⟨_, _, Op.contract (s := s) (t := t) dims batchDims h order⟩) := rfl
  rw [heval]
  simp [prop?_of h]

/-- The round trip of `maskedSoftmax`. -/
private theorem decode_encode_maskedSoftmax (s : Shape) (dim : Fin (s.rank)) :
    decode (encode ⟨_, _, Op.maskedSoftmax (s := s) dim⟩) =
      some ⟨_, _, Op.maskedSoftmax (s := s) dim⟩ := by
  have heval : decode (encode ⟨_, _, Op.maskedSoftmax (s := s) dim⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      pure ⟨_, _, Op.maskedSoftmax (s := s) dim⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `slice`. -/
private theorem decode_encode_slice (s : Shape) (dims : List (Fin (s.rank)))
    (starts stops steps : List Nat)
    (h : Shape.SliceValid s dims starts stops steps) (e : Op.Element) :
    decode (encode ⟨_, _, Op.slice (s := s) dims starts stops steps h e⟩) =
      some ⟨_, _, Op.slice (s := s) dims starts stops steps h e⟩ := by
  have heval : decode (encode ⟨_, _, Op.slice (s := s) dims starts stops steps h e⟩) =
    (do
      let dims ← finList? (s.rank) (dims.map (·.val))
      let ⟨h⟩ ← prop? (Shape.SliceValid s dims starts stops steps)
      pure ⟨_, _, Op.slice (s := s) dims starts stops steps h e⟩) := rfl
  rw [heval]
  simp [prop?_of h]

/-- The round trip of `pad`. -/
private theorem decode_encode_pad (s : Shape) (low high interior : Fin s.rank → Nat)
    (e : Op.Element) :
    decode (encode ⟨_, _, Op.pad (s := s) low high interior e⟩) =
      some ⟨_, _, Op.pad (s := s) low high interior e⟩ := by
  have heval : decode (encode ⟨_, _, Op.pad (s := s) low high interior e⟩) =
    (do
      let low ← fun? s.rank (List.ofFn low)
      let high ← fun? s.rank (List.ofFn high)
      let interior ← fun? s.rank (List.ofFn interior)
      pure ⟨_, _, Op.pad (s := s) low high interior e⟩) := rfl
  rw [heval]
  simp only [fun?_ofFn]
  rfl

/-- The round trip of `indexAt`. -/
private theorem decode_encode_indexAt (s : Shape) (dim : Fin (s.rank)) (index : Fin
    (s.extent dim)) :
    decode (encode ⟨_, _, Op.indexAt (s := s) dim index⟩) =
      some ⟨_, _, Op.indexAt (s := s) dim index⟩ := by
  have heval : decode (encode ⟨_, _, Op.indexAt (s := s) dim index⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      let index ← fin? (s.extent dim) (index.val)
      pure ⟨_, _, Op.indexAt (s := s) dim index⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `cat`. -/
private theorem decode_encode_cat (s : Shape) (dim : Fin (s.rank)) (sizes : List Nat)
    (e : Op.Element) :
    decode (encode ⟨_, _, Op.cat (s := s) dim sizes e⟩) =
      some ⟨_, _, Op.cat (s := s) dim sizes e⟩ := by
  have heval : decode (encode ⟨_, _, Op.cat (s := s) dim sizes e⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      pure ⟨_, _, Op.cat (s := s) dim sizes e⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `scatter`. -/
private theorem decode_encode_scatter (s t : Shape) (rule : Tensor.ScatterOp)
    (dims : List (Fin (s.rank))) (h : dims.Nodup) (e : Op.Element) :
    decode (encode ⟨_, _, Op.scatter (s := s) (t := t) rule dims h e⟩) =
      some ⟨_, _, Op.scatter (s := s) (t := t) rule dims h e⟩ := by
  have heval : decode (encode ⟨_, _, Op.scatter (s := s) (t := t) rule dims h e⟩) =
    (do
      let rule ← scatterOp? (scatterOpCode rule)
      let dims ← finList? (s.rank) (dims.map (·.val))
      let ⟨h⟩ ← prop? dims.Nodup
      pure ⟨_, _, Op.scatter (s := s) (t := t) rule dims h e⟩) := rfl
  rw [heval]
  simp [prop?_of h]

/-- The round trip of `topkMask`. -/
private theorem decode_encode_topkMask (s : Shape) (dim : Fin (s.rank)) (k : Nat) :
    decode (encode ⟨_, _, Op.topkMask (s := s) dim k⟩) =
      some ⟨_, _, Op.topkMask (s := s) dim k⟩ := by
  have heval : decode (encode ⟨_, _, Op.topkMask (s := s) dim k⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      pure ⟨_, _, Op.topkMask (s := s) dim k⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `bernoulli`. -/
private theorem decode_encode_bernoulli (s : Shape) (key : UInt64) :
    decode (encode ⟨_, _, Op.bernoulli (s := s) key⟩) =
      some ⟨_, _, Op.bernoulli (s := s) key⟩ := by
  have heval : decode (encode ⟨_, _, Op.bernoulli (s := s) key⟩) =
    (do
      let key ← uint64? key.toNat
      pure ⟨_, _, Op.bernoulli (s := s) key⟩) := rfl
  rw [heval]
  simp

/-- The round trip of `rfft`. -/
private theorem decode_encode_rfft (s : Shape) (dim : Fin (s.rank)) (n : Nat) (hn : 0 < n) :
    decode (encode ⟨_, _, Op.rfft (s := s) dim n hn⟩) =
      some ⟨_, _, Op.rfft (s := s) dim n hn⟩ := by
  have heval : decode (encode ⟨_, _, Op.rfft (s := s) dim n hn⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      let ⟨hn⟩ ← prop? (0 < n)
      pure ⟨_, _, Op.rfft (s := s) dim n hn⟩) := rfl
  rw [heval]
  simp [hn]

/-- The round trip of `irfft`. -/
private theorem decode_encode_irfft (s : Shape) (dim : Fin (s.rank)) (n : Nat) (hn : 0 < n) :
    decode (encode ⟨_, _, Op.irfft (s := s) dim n hn⟩) =
      some ⟨_, _, Op.irfft (s := s) dim n hn⟩ := by
  have heval : decode (encode ⟨_, _, Op.irfft (s := s) dim n hn⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      let ⟨hn⟩ ← prop? (0 < n)
      pure ⟨_, _, Op.irfft (s := s) dim n hn⟩) := rfl
  rw [heval]
  simp [hn]

/-- The round trip of `selectiveScan`. -/
private theorem decode_encode_selectiveScan (s : Shape) (dim : Fin (s.rank))
    (sharedA sharedB : Bool) :
    decode (encode ⟨_, _, Op.selectiveScan (s := s) dim sharedA sharedB⟩) =
      some ⟨_, _, Op.selectiveScan (s := s) dim sharedA sharedB⟩ := by
  have heval : decode (encode ⟨_, _, Op.selectiveScan (s := s) dim sharedA sharedB⟩) =
    (do
      let dim ← fin? (s.rank) (dim.val)
      pure ⟨_, _, Op.selectiveScan (s := s) dim sharedA sharedB⟩) := rfl
  rw [heval]
  simp

decode_encode_by_cases sqrt neg add mul maximum softplus sub div minimum clamp remainder gelu pow
  mseLoss l1Loss huberLoss hingeLoss poissonNLLLoss logCoshLoss binaryCrossEntropy eq ne lt le gt ge
  bitcast

end Op.Wire

/-- Decoding inverts encoding, for every operator. -/
theorem Op.decode_encode (op : Σ ins outs, Op ins outs) : Op.decode (Op.encode op) = some op := by
  obtain ⟨ins, outs, op⟩ := op
  cases op <;> decode_encode_case

/-- Equality of erased operators, decided by their wire records. -/
instance Op.instDecidableEqErased : DecidableEq (Σ ins outs, Op ins outs) := fun a b =>
  if h : Op.encode a = Op.encode b then
    isTrue (Option.some.inj ((Op.decode_encode a).symm.trans (h ▸ Op.decode_encode b)))
  else isFalse fun e => h (e ▸ rfl)

end TorchLean
