/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.FiniteArtifact

/-!
# Real soundness of finite binary32 artifacts

Exact decoding, local dominance and induction on the chain connect the supplied affine entries to
`Program.eval` on real inputs. `isAccepted_sound` proves the requested margins from acceptance
alone, with no transfer theorem or evaluation trace as a premise. `decode_coverage` shows that the
query is at the decoded program's output node and that the chain's last entry is the certificate's
entry there. `TorchLean.Verify.Certificate.FiniteArtifact.Semantics` relates
`Program.eval` to `TorchLean.IR.Graph.eval` (`decodeGraph_eval`) and lifts acceptance to the
original graph (`isAccepted_graph_sound`).
-/

public section

namespace TorchLean.Certificate.FiniteArtifact

open Tensor
open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model)
open CROWN
open Graph
open CROWNQuery
open Rational
open scoped RationalAlgebraic

/-- Tensor decoding is the pointwise exact-real interpretation of finite binary32 words. -/
theorem decodeTensor_sound {s : Shape} (value : Tensor (ExecFloat.Binary 8 23) s)
    (q : Tensor ℚ s) (h : decodeTensor value = some q) :
    Tensor.Forall (fun v => Model.isFinite (ExecFloat.Binary.toModel v) = true) value ∧
      realTensor q = Tensor.map (fun v => Model.toReal (ExecFloat.Binary.toModel v)) value := by
  have hq := Tensor.forall₂_iff.mp (Tensor.forall₂_of_mapM_eq_some h)
  have hc (c : s.Coord) : Model.toRat? (ExecFloat.Binary.toModel (value c)) = some (q c) := hq c
  refine ⟨Tensor.forall_iff.mpr fun c => Model.Algebraic.isFinite_of_toRat?_eq_some (hc c),
    Tensor.ext fun c => ?_⟩
  simpa [realTensor] using (Model.Algebraic.toReal_of_toRat?_eq_some (hc c)).symm

/-- Evaluation of a difference of decoded affine forms is their exact real difference. -/
theorem affineDifference_eval {n m : Nat} (left right : Linear ℚ n m)
    (x : Tensor ℝ [n]) (i : Fin m) :
    (Linear.forward (realAffine (affineDifference left right)) x).getScalar i =
      (Linear.forward (realAffine left) x).getScalar i -
        (Linear.forward (realAffine right) x).getScalar i := by
  simp only [Linear.forward, getScalar_add,
    Tensor.getScalar_contract_matvec_eq_sum, realAffine_eq,
    realTensor_get2, realTensor_getScalar, affineDifference]
  simp [get2_eq_apply, getScalar_eq_apply, Tensor.sub_def,
    sub_mul, Finset.sum_sub_distrib]
  ring

/-- Accepted dominance transfers an enclosure to the supplied artifact coefficients. -/
theorem isDominating_sound {n m : Nat} (supplied exact : AffineBounds ℚ n m)
    (input : Box ℚ [n]) (h : isDominating supplied exact input = true)
    (x : Tensor ℝ [n]) (y : Tensor ℝ [m])
    (hx : Directed.RowEncloses
      ⟨n, realTensor input.lo, realTensor input.hi⟩ n fun i => getAtOrZero x [i])
    (hy : Encloses exact x y) : Encloses supplied x y := by
  simp only [isDominating, Bool.and_eq_true] at h
  obtain ⟨hl, hu⟩ := h
  intro i
  have hl' := checkUpper_sound false _ input hl x hx i
  have hu' := checkUpper_sound false _ input hu x hx i
  simp only [Bool.false_eq_true, ↓reduceIte, affineDifference_eval] at hl' hu'
  constructor
  · exact (sub_nonpos.mp hl').trans (hy i).1
  · exact (hy i).2.trans (sub_nonpos.mp hu')

/-- `dominates_sound` at a vector shape. -/
theorem VecBounds.dominates_sound {n : Nat} {s : Shape} (supplied exact : VecBounds n s)
    (input : Box ℚ [n]) (h : VecBounds.dominates supplied exact input = true)
    (x : Tensor ℝ [n]) (y : Tensor ℝ s)
    (hx : Directed.RowEncloses
      ⟨n, realTensor input.lo, realTensor input.hi⟩ n fun i => getAtOrZero x [i])
    (hy : exact.Encloses x y) : supplied.Encloses x y :=
  match s, supplied, exact, h, y, hy with
  | [_], supplied, exact, h, y, hy =>
      FiniteArtifact.isDominating_sound supplied exact input h x y hx hy
  | [], b, _, _, _, _ | _ :: _ :: _, b, _, _, _, _ => PEmpty.elim b

/-- Exact-real semantics of the program decoded independently from the graph and parameters: its
layers' `nn.Sequential` model at the real parameters. -/
@[expose] noncomputable def Program.eval {n m : Nat} (program : Program n m)
    (x : Tensor ℝ [n]) : Tensor ℝ [m] :=
  program.layers.model.forwardState (m := Id) .eval (program.layers.params (α := ℝ)) x

/-- The program of the graph input is the identity. -/
theorem Program.eval_input (n id : Nat) (x : Tensor ℝ [n]) : (Program.input n id).eval x = x :=
  rfl

/-- A dense layer after `program` applies the layer to the program's output. -/
theorem Program.eval_linear {n m k : Nat} (program : Program n m) (layer : Linear ℚ m k)
    (id : Nat) (x : Tensor ℝ [n]) :
    (program.linear layer id).eval x =
      Tensor.contract (realTensor layer.weight) (program.eval x) _ _ [k] .matvec +
        realTensor layer.bias :=
  Monotonicity.Certificate.forwardState_comp program.layers (.linear layer) x

/-- A ReLU after `program` applies `Tensor.relu` to the program's output. -/
theorem Program.eval_relu {n m : Nat} (program : Program n m) (id : Nat) (x : Tensor ℝ [n]) :
    (program.relu id).eval x = Tensor.relu (program.eval x) :=
  Monotonicity.Certificate.forwardState_comp program.layers (.relu [m]) x

/-- If the entries pass their check from bounds `incoming` that enclose `y` at an input `x` of the
box, the last entry encloses the layers' real output on `y` at `x`. -/
theorem Entries.check_sound {n : Nat} {s t : Shape} {layers : Monotonicity.Certificate s t}
    (entries : Entries n layers) (incoming : VecBounds n s) (input : Box ℚ [n])
    (h : Entries.check entries incoming input = true) (x : Tensor ℝ [n])
    (hx : Directed.RowEncloses
      ⟨n, realTensor input.lo, realTensor input.hi⟩ n fun i => getAtOrZero x [i])
    (y : Tensor ℝ s) (hy : incoming.Encloses x y) :
    (Entries.bounds entries).Encloses x
      (layers.model.forwardState (m := Id) .eval layers.params y) := by
  induction entries with
  | id b =>
      simp only [Entries.check] at h
      exact VecBounds.dominates_sound b incoming input h x y hx hy
  | @linear k m layer b =>
      simp only [Entries.check, Bool.and_eq_true] at h
      exact isDominating_sound b _ input h.2 x _ hx
        (linear_encloses incoming layer.weight layer.bias x y hy)
  | relu a =>
      simp only [Entries.check] at h
      split at h
      · rename_i exact hr
        exact VecBounds.dominates_sound a.2 exact input h x _ hx
          (VecBounds.relu_encloses none incoming input a.1 exact hr x y hx hy)
      · contradiction
  | comp first rest hf hr =>
      simp only [Entries.check, Bool.and_eq_true] at h
      rw [Monotonicity.Certificate.forwardState_comp]
      exact hr _ h.2 _ (hf incoming h.1 y hy)

/-- If the chain passes its check over `input`, its last entry encloses the real output of its
program at every point of the box. -/
theorem Chain.check_sound {n m : Nat} {program : Program n m} (chain : Chain program)
    (input : Box ℚ [n]) (h : chain.check input = true) (x : Tensor ℝ [n])
    (hx : Directed.RowEncloses
      ⟨n, realTensor input.lo, realTensor input.hi⟩ n fun i => getAtOrZero x [i]) :
    Encloses (Entries.bounds chain) x (program.eval x) := by
  simp only [Chain.check, Bool.and_eq_true] at h
  exact Entries.check_sound chain _ input h.2 x hx x (identity_encloses x)

/-- Every requested inequality holds at the exact-real output of the decoded program. -/
@[expose] def Decoded.Safe (decoded : Decoded) : Prop :=
  ∀ x : Tensor ℝ [decoded.graph.inputDim],
    Directed.RowEncloses
      ⟨decoded.graph.inputDim, realTensor decoded.graph.input.lo,
        realTensor decoded.graph.input.hi⟩ decoded.graph.inputDim (fun i => getAtOrZero x [i]) →
    decoded.output.Holds (decoded.graph.program.eval x)

/-- The local checks prove every output margin, including strict inequalities. -/
theorem Decoded.check_sound (decoded : Decoded) (h : decoded.check = true) :
    decoded.Safe := by
  simp only [Decoded.check, Bool.and_eq_true] at h
  obtain ⟨⟨_, hc⟩, hm⟩ := h
  intro x hx
  have he := decoded.artifact.check_sound decoded.graph.input hc x hx
  exact decoded.output.check_sound _ decoded.graph.input hm x hx _ he

/-- If `decoded.check` holds, the input, output and margin dimensions are all nonzero. -/
theorem Decoded.check_nonempty (decoded : Decoded) (h : decoded.check = true) :
    0 < decoded.graph.inputDim ∧ 0 < decoded.graph.outputDim ∧
      0 < decoded.output.numConstraints := by
  simp only [Decoded.check, Bool.and_eq_true] at h
  exact decoded.output.isWellFormed_nonempty _ h.1.1

/-- The last attached entry is the certificate's entry at the last layer's node. -/
theorem attachEntries_bounds (cert : CROWNNode) {n : Nat} (input : Box ℚ [n]) {s t : Shape}
    {layers : Monotonicity.Certificate s t} (ids : Ids layers) (incoming : VecBounds n s)
    (entries : Entries n layers) (h : attachEntries cert input ids incoming = some entries) :
    VecBounds.nodeBounds cert (Ids.last ids) n t = some (Entries.bounds entries) := by
  induction ids with
  | id id =>
      obtain ⟨bounds, hb, he⟩ := Option.bind_eq_some_iff.mp h
      cases Option.some.inj he
      exact hb
  | linear id =>
      obtain ⟨bounds, hb, he⟩ := Option.bind_eq_some_iff.mp h
      cases Option.some.inj he
      exact hb
  | relu id =>
      obtain ⟨bounds, hb, ht⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨alpha, _, he⟩ := Option.bind_eq_some_iff.mp ht
      cases Option.some.inj he
      exact hb
  | comp first rest _ hr =>
      obtain ⟨head, _, ht⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨tail, htail, he⟩ := Option.bind_eq_some_iff.mp ht
      cases Option.some.inj he
      exact hr _ _ htail

/-- The last entry of an attached chain is the certificate's entry at the program's output node. -/
theorem attach_bounds (cert : CROWNNode) {n m : Nat}
    (input : Box ℚ [n]) (program : Program n m) (chain : Chain program)
    (h : attach cert input program = some chain) :
    nodeBounds cert program.id n m = some (Entries.bounds chain) :=
  attachEntries_bounds cert input program.ids _ chain h

/-- A decoded artifact is read at the graph's output: the query is at the program's output node,
and the chain's last entry is the certificate's entry there. -/
theorem decode_coverage (G : IR.Graph) (P : IR.Payload (ExecFloat.Binary 8 23))
    (input : FlatBox (ExecFloat.Binary 8 23))
    (cert : CROWNNode) (query : Query) (decoded : Decoded)
    (h : decode G P input cert query = some decoded) :
    decodeGraph G P input = some decoded.graph ∧
      query.outputId = decoded.graph.program.id ∧
      nodeBounds cert query.outputId decoded.graph.inputDim decoded.graph.outputDim =
        some (Entries.bounds decoded.artifact) := by
  obtain ⟨graph, hg, ht⟩ := Option.bind_eq_some_iff.mp h
  split at ht
  next hvalid =>
    obtain ⟨artifact, ha, ht⟩ := Option.bind_eq_some_iff.mp ht
    dsimp only at ht
    split at ht
    next hdim =>
      obtain ⟨layer, _, he⟩ := Option.bind_eq_some_iff.mp ht
      cases Option.some.inj he
      have hl := attach_bounds cert graph.input graph.program artifact ha
      exact ⟨hg, hvalid.2.2.2, by rw [hvalid.2.2.2]; exact hl⟩
    next => contradiction
  next => contradiction

/-- Acceptance proves the decoded program's margins without caller-supplied semantic premises. -/
theorem isAccepted_sound (G : IR.Graph) (P : IR.Payload (ExecFloat.Binary 8 23))
    (input : FlatBox (ExecFloat.Binary 8 23))
    (cert : CROWNNode) (query : Query)
    (h : isAccepted G P input cert query = true) :
    ∃ decoded, decode G P input cert query = some decoded ∧
      decodeGraph G P input = some decoded.graph ∧
      query.outputId = decoded.graph.program.id ∧
      nodeBounds cert query.outputId decoded.graph.inputDim decoded.graph.outputDim =
        some (Entries.bounds decoded.artifact) ∧
      0 < decoded.graph.inputDim ∧ 0 < decoded.graph.outputDim ∧
      0 < decoded.output.numConstraints ∧ decoded.Safe := by
  unfold isAccepted at h
  cases hd : decode G P input cert query with
  | none => simp [hd] at h
  | some decoded =>
      have hc : decoded.check = true := by simpa only [hd] using h
      obtain ⟨hn, hm, hk⟩ := decoded.check_nonempty hc
      obtain ⟨hg, ho, hb⟩ := decode_coverage G P input cert query decoded hd
      exact ⟨decoded, rfl, hg, ho, hb, hn, hm, hk, decoded.check_sound hc⟩

end TorchLean.Certificate.FiniteArtifact
