/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.FiniteArtifact.Soundness
public import TorchLean.Verify.Certificate.FiniteArtifact.Nodes

/-!
# Exact-real operator-graph semantics for the finite artifact fragment

The real payload `exactPayload` reads the same binary32 constants as the fragment decoder, and a
decoded tensor keeps the exact real value of each finite word. The node equations use the evaluator
of graphs of registered operators, port checks included. With them `decodeGraph_eval` shows that
a decoded graph evaluates to its decoded program, and `isAccepted_graph_sound` carries the accepted
margins over to the original graph.
-/

public section

namespace TorchLean.Certificate.FiniteArtifact

open Tensor
open FloatLib.Floats (ExecFloat)
open CROWN
open Rational

/-- The real evaluator's payload holding the exact values of the value constants of `P`. A constant
at another port, or with a word that is not finite, is absent. -/
noncomputable def exactPayload (P : IR.Payload (ExecFloat.Binary 8 23)) : IR.Payload ℝ :=
  { const? := fun id =>
      match P.const? id with
      | some ⟨⟨.value, s⟩, x⟩ => (decodeTensor x).map fun q => ⟨.value s, realTensor q⟩
      | _ => none }

/-- A value constant that decodes to `q` is the constant `realTensor q` of the real payload. -/
theorem exactPayload_const (P : IR.Payload (ExecFloat.Binary 8 23)) (id : Nat) {s : Shape}
    (t : Tensor (ExecFloat.Binary 8 23) s) (q : Tensor ℚ s)
    (hp : P.const? id = some ⟨.value s, t⟩) (hq : decodeTensor t = some q) :
    (exactPayload P).const? id = some ⟨.value s, realTensor q⟩ := by
  simp [exactPayload, hp, hq]

/-- A graph that decodes passes `Graph.check`. -/
theorem decodeGraph_check (G : IR.Graph) (P : IR.Payload (ExecFloat.Binary 8 23))
    (input : FlatBox (ExecFloat.Binary 8 23)) (decoded : DecodedGraph)
    (h : decodeGraph G P input = some decoded) :
    G.check = .ok () := by
  unfold decodeGraph at h
  split at h
  next => contradiction
  next hc => exact hc

/-- A constant the decoder reads is the real evaluator's constant at its node. -/
private theorem exactPayload_const_of_decode {P : IR.Payload (ExecFloat.Binary 8 23)} {id : Nat}
    {s : Shape} {q : Tensor ℚ s} (h : constTensor? P id s = some q) :
    (exactPayload P).const? id = some ⟨.value s, realTensor q⟩ := by
  unfold constTensor? at h
  split at h
  next t x hp =>
    split at h
    next ht =>
      subst ht
      exact exactPayload_const P id x q hp h
    next => contradiction
  next => contradiction

/-- A constant node at the value port of `s` returns the real evaluator's constant at its id. -/
private theorem eval_const {P : IR.Payload ℝ} {inputs : List (ErasedValue ℝ)}
    {earlier : Array (List (ErasedValue ℝ))} {id : Nat} {s : Shape} {t : Tensor ℝ s}
    (h : P.const? id = some ⟨.value s, t⟩) :
    (IR.Node.const (.value s)).eval P inputs earlier id = .ok [⟨.value s, t⟩] := by
  simp [IR.Node.eval, h, Port.read_self, pure, Except.pure, bind, Except.bind]

/-- The real value of a decoded node `k` at the input `x`: its program evaluated at `x`, or the
exact value of its constant. -/
noncomputable def Known.value {n : Nat} (x : Tensor ℝ [n]) : Known n → ErasedValue ℝ
  | .program (m := m) p => ⟨.value [m], p.eval x⟩
  | .const (s := s) q => ⟨.value s, realTensor q⟩

/-- A decoded program has `id` as its output node; a decoded constant satisfies this at every
`id`. -/
def Known.HasId {n : Nat} (id : Nat) : Known n → Prop
  | .program p => p.id = id
  | .const _ => True

/-- The decoded nodes `known` match the real outputs `values` of a graph run at the input `x`:
both arrays have one entry per node, the outputs of node `j` are the single value `k.value x` of
its decoded node `k`, and a decoded program at index `j` has `j` as its output node. -/
structure Agrees {n : Nat} (x : Tensor ℝ [n]) (known : Array (Known n))
    (values : Array (List (ErasedValue ℝ))) : Prop where
  /-- One output list per decoded node. -/
  size : known.size = values.size
  /-- The outputs of each node are the real value of its decoded node. -/
  get : ∀ (j : Nat) (k : Known n), known[j]? = some k →
    values[j]? = some [k.value x] ∧ k.HasId j

private theorem Agrees.push {n : Nat} {x : Tensor ℝ [n]} {known : Array (Known n)}
    {values : Array (List (ErasedValue ℝ))} (h : Agrees x known values) {k : Known n}
    (hk : k.HasId known.size) : Agrees x (known.push k) (values.push [k.value x]) := by
  refine ⟨by simp [h.size], fun j k' hj => ?_⟩
  simp only [Array.getElem?_push, ← h.size] at hj ⊢
  split at hj
  next hjk =>
    cases hj
    subst hjk
    exact ⟨ite_eq_left rfl, hk⟩
  next hjk =>
    rw [ite_eq_right hjk]
    exact h.get j k' hj

/-- A reference that decodes to a program reads that program's output at `x`, and it is output `0`
of the program's node. -/
private theorem programAt?_read {n : Nat} {x : Tensor ℝ [n]} {known : Array (Known n)}
    {values : Array (List (ErasedValue ℝ))} (h : Agrees x known values) {r : IR.Ref} {m : Nat}
    {program : Program n m} (hp : Known.programAt? known r = some ⟨m, program⟩) :
    r.read values = .ok ⟨.value [m], program.eval x⟩ ∧ r = ⟨program.id, 0⟩ := by
  unfold Known.programAt? at hp
  split at hp
  next hout =>
    split at hp
    next _ p hj =>
      cases hp
      obtain ⟨hv, hid⟩ := h.get _ _ hj
      refine ⟨by simp [IR.Ref.read, hv, hout, Known.value, pure, Except.pure], ?_⟩
      cases r
      simp_all [Known.HasId]
    next => contradiction
  next => contradiction

/-- A reference that decodes to a constant of shape `s` reads the constant's exact value. -/
private theorem constAt?_read {n : Nat} {x : Tensor ℝ [n]} {known : Array (Known n)}
    {values : Array (List (ErasedValue ℝ))} (h : Agrees x known values) {r : IR.Ref} {s : Shape}
    {q : Tensor ℚ s} (hq : Known.constAt? known r s = some q) :
    r.read values = .ok ⟨.value s, realTensor q⟩ := by
  unfold Known.constAt? at hq
  split at hq
  next hout =>
    split at hq
    next t value hj =>
      split at hq
      next ht =>
        subst ht
        cases hq
        simp [IR.Ref.read, (h.get _ _ hj).1, hout, Known.value, pure, Except.pure]
      next => contradiction
    next => contradiction
  next => contradiction

/-- One step of the induction: if the decoded prefix `known` matches the real outputs `values`
(`Agrees`) and the next node decodes to `k`, then the real evaluator returns `k.value x` at that
node, and `k` has the node's index as its id. -/
private theorem decodeNode_eval (P : IR.Payload (ExecFloat.Binary 8 23)) {n : Nat}
    (x : Tensor ℝ [n]) {known : Array (Known n)} {values : Array (List (ErasedValue ℝ))}
    (h : Agrees x known values) (node : IR.Node) {k : Known n}
    (hk : decodeNode P n known values.size node = some k) :
    node.eval (exactPayload P) [⟨.value [n], x⟩] values values.size = .ok [k.value x] ∧
      k.HasId values.size := by
  cases node with
  | input index port =>
      simp only [decodeNode] at hk
      split at hk
      next hv =>
        obtain ⟨rfl, rfl⟩ := hv
        cases hk
        exact ⟨IR.Node.eval_input rfl, rfl⟩
      next => contradiction
  | const port =>
      obtain ⟨kind, s⟩ := port
      simp only [decodeNode] at hk
      split at hk
      next hv =>
        subst hv
        obtain ⟨q, hq, rfl⟩ := Option.map_eq_some_iff.mp hk
        exact ⟨eval_const (exactPayload_const_of_decode hq), trivial⟩
      next => contradiction
  | op o refs =>
      obtain ⟨refs⟩ := refs
      match refs, hk with
      | [r], hk =>
          simp only [decodeNode] at hk
          obtain ⟨⟨m, program⟩, hp, hr⟩ := Option.bind_eq_some_iff.mp hk
          clear hk
          dsimp only at hr
          split at hr
          next ho =>
            subst ho
            cases hr
            refine ⟨?_, rfl⟩
            rw [Known.value, Program.eval_relu]
            exact IR.Node.eval_relu _ _ _ _ r _ (programAt?_read h hp).1
          next => contradiction
      | [rW, rb, rx], hk =>
          simp only [decodeNode] at hk
          obtain ⟨⟨m, program⟩, hp, h₁⟩ := Option.bind_eq_some_iff.mp hk
          clear hk
          dsimp only at h₁
          split at h₁
          next =>
            split at h₁
            next hv =>
              obtain ⟨-, ho⟩ := hv
              subst ho
              obtain ⟨weight, hw, h₂⟩ := Option.bind_eq_some_iff.mp h₁
              obtain ⟨bias, hb, h₃⟩ := Option.bind_eq_some_iff.mp h₂
              cases h₃
              refine ⟨?_, rfl⟩
              rw [Known.value, Program.eval_linear]
              exact IR.Node.eval_linear _ _ _ _ rW rb rx _ _ _ (constAt?_read h hw)
                (constAt?_read h hb) (programAt?_read h hp).1
            next => contradiction
          next => contradiction
      | [], hk | [_, _], hk | _ :: _ :: _ :: _ :: _, hk => simp [decodeNode] at hk

/-- If the decoded prefix `known` matches the real outputs `values` and the remaining nodes decode,
extending it to `result`, then running those nodes from `values` succeeds with outputs that match
`result`. -/
private theorem decodeNodes_run (P : IR.Payload (ExecFloat.Binary 8 23)) {n : Nat}
    (x : Tensor ℝ [n]) :
    ∀ (nodes : List IR.Node) (known result : Array (Known n))
      (values : Array (List (ErasedValue ℝ))), Agrees x known values →
      decodeNodes P n known nodes = some result →
      ∃ out, IR.runFrom (IR.Node.eval (exactPayload P) [⟨.value [n], x⟩]) values nodes = .ok out ∧
        Agrees x result out
  | [], _, _, values, h, hd => by
      cases Option.some.inj hd
      exact ⟨values, IR.runFrom_nil _ _, h⟩
  | node :: rest, known, _, values, h, hd => by
      obtain ⟨k, hk, hd⟩ := Option.bind_eq_some_iff.mp hd
      rw [h.size] at hk
      obtain ⟨he, hid⟩ := decodeNode_eval P x h node hk
      have hn : k.HasId known.size := by rw [h.size]; exact hid
      obtain ⟨out, hr, ha⟩ := decodeNodes_run P x rest _ _ _ (h.push hn) hd
      refine ⟨out, ?_, ha⟩
      rw [IR.runFrom_cons, he]
      exact hr

/-- A successful `decodeGraph` decodes every node (`decodeNodes`), and the graph's single output
decodes to the decoded program. -/
private theorem decodeGraph_spec {G : IR.Graph} {P : IR.Payload (ExecFloat.Binary 8 23)}
    {input : FlatBox (ExecFloat.Binary 8 23)} {decoded : DecodedGraph}
    (h : decodeGraph G P input = some decoded) :
    ∃ known output, decodeNodes P decoded.inputDim #[] G.nodes.toList = some known ∧
      G.outputs = #[output] ∧ Known.programAt? known output = some ⟨_, decoded.program⟩ := by
  unfold decodeGraph at h
  split at h
  next => contradiction
  next =>
    split at h
    next output hout =>
      split at h
      next =>
        obtain ⟨lo, -, h⟩ := Option.bind_eq_some_iff.mp h
        obtain ⟨hi, -, h⟩ := Option.bind_eq_some_iff.mp h
        obtain ⟨known, hk, h⟩ := Option.bind_eq_some_iff.mp h
        obtain ⟨⟨m, program⟩, hp, h⟩ := Option.bind_eq_some_iff.mp h
        cases Option.some.inj h
        exact ⟨known, output, hk, by simpa using congrArg List.toArray hout, hp⟩
      next => contradiction
    next => contradiction

/-- A decoded graph's one output is output `0` of its program's output node. -/
private theorem decodeGraph_outputs {G : IR.Graph} {P : IR.Payload (ExecFloat.Binary 8 23)}
    {input : FlatBox (ExecFloat.Binary 8 23)} {decoded : DecodedGraph}
    (h : decodeGraph G P input = some decoded) :
    G.outputs = #[⟨decoded.program.id, 0⟩] := by
  obtain ⟨known, output, hk, ho, hp⟩ := decodeGraph_spec h
  obtain ⟨_, -, ha⟩ := decodeNodes_run P (realTensor decoded.input.lo) _ #[] _ #[] ⟨rfl, by simp⟩
    hk
  rw [ho, (programAt?_read ha hp).2]

/-- If `G` decodes, its real evaluation under `exactPayload P` at an input `x` returns the decoded
program's output `decoded.program.eval x`. -/
theorem decodeGraph_eval (G : IR.Graph) (P : IR.Payload (ExecFloat.Binary 8 23))
    (input : FlatBox (ExecFloat.Binary 8 23)) (decoded : DecodedGraph)
    (h : decodeGraph G P input = some decoded) (x : Tensor ℝ [decoded.inputDim]) :
    G.eval (exactPayload P) [⟨.value [decoded.inputDim], x⟩] =
      .ok [⟨.value [decoded.outputDim], decoded.program.eval x⟩] := by
  obtain ⟨known, output, hk, ho, hp⟩ := decodeGraph_spec h
  obtain ⟨values, hr, ha⟩ := decodeNodes_run P x _ #[] _ #[] ⟨rfl, by simp⟩ hk
  have hread := (programAt?_read ha hp).1
  unfold IR.Graph.eval IR.Graph.run
  rw [hr, ho]
  simp [bind, Except.bind, hread, pure, Except.pure]

/-- The requested margins hold for the original graph under its exactly decoded payload. -/
theorem isAccepted_graph_sound (G : IR.Graph) (P : IR.Payload (ExecFloat.Binary 8 23))
    (input : FlatBox (ExecFloat.Binary 8 23))
    (cert : CROWNNode) (query : Query)
    (h : isAccepted G P input cert query = true) :
    ∃ decoded, decode G P input cert query = some decoded ∧
      nodeBounds cert query.outputId decoded.graph.inputDim decoded.graph.outputDim =
        some (Entries.bounds decoded.artifact) ∧
      G.outputs = #[⟨query.outputId, 0⟩] ∧
      0 < decoded.graph.inputDim ∧ 0 < decoded.graph.outputDim ∧
      0 < decoded.output.numConstraints ∧
      ∀ x : Tensor ℝ [decoded.graph.inputDim],
        Directed.RowEncloses
          ⟨decoded.graph.inputDim, realTensor decoded.graph.input.lo,
            realTensor decoded.graph.input.hi⟩ decoded.graph.inputDim
          (fun i => getAtOrZero x [i]) →
        ∃ y : Tensor ℝ [decoded.graph.outputDim],
          G.eval (exactPayload P) [⟨.value [decoded.graph.inputDim], x⟩] =
            .ok [⟨.value [decoded.graph.outputDim], y⟩] ∧ decoded.output.Holds y := by
  obtain ⟨decoded, hd, hg, ho, hb, hn, hm, hk, hs⟩ :=
    isAccepted_sound G P input cert query h
  refine ⟨decoded, hd, hb, by rw [decodeGraph_outputs hg, ho], hn, hm, hk, ?_⟩
  intro x hx
  exact ⟨decoded.graph.program.eval x, decodeGraph_eval G P input decoded.graph hg x, hs x hx⟩

end TorchLean.Certificate.FiniteArtifact
