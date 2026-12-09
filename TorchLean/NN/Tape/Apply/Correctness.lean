/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Tape.Apply
public import TorchLean.Tensor.Op.Table.Elementwise
public import TorchLean.Tensor.Op.Table.Linear

/-!
# Recording a registered operator on the CPU tape: correctness for every operator

For every registered operator, a successful `Tape.apply` returns the rule's forward value at the
next node id. When the operator has a value output, it records one node whose contributions
(`Node.contributions`, the backward sent to the parents' ids) check the upstream gradient and send
the rule's backward to every input that needs a gradient, in the rule's order
(`recordedNode_contributions`; the alias rule's pullback when two value positions name one node,
`apply_backward_of_aliasOf_eq_some`). An operator without a value output port leaves the tape
unchanged (`apply_tape_of_valuePorts_eq_zero`). Each way `apply` can fail is stated with its error
(`apply_of_check_eq_error`, `apply_of_rule?_eq_none`, `apply_of_read_eq_error`,
`apply_of_validate_eq_error` and `apply_of_one_lt_valuePorts`), and it succeeds when none of them
occurs (`exists_apply_eq_ok`).

The reverse sweeps drop every contribution to a node that needs no gradient, so sweeping the
recorded node gives the same result as sweeping the node prepared with every input flagged, under
the same alias policy. By
`apply_backward_eq_filter`, the recorded node's contributions are that node's, keeping only those
to parents that need a gradient. On any tape that keeps the recorded tape's nodes,
replacing the recorded backward by that node's leaves each sweep unchanged (`apply_backwardDense`,
`apply_backwardDenseAll` and `apply_backwardDenseFrom`). An arm whose prepared pullback skips the
products of inputs without a gradient, as `Op.linear` does (`apply_linear_backward`), therefore
computes the sweep of its dense pullback.

For `maximum` and `minimum` of one node with itself, the alias rule is concrete. When the scalar
supports quotient arithmetic, the recorded node has that node as its only parent, and otherwise at
both positions (`apply_extremum_self_parents`). With quotient arithmetic it sends the parent one
contribution when the parent needs a gradient: the alias rule's average of the gradient
with itself (`apply_extremum_self_backward`).
-/

@[expose] public section

namespace TorchLean

/-- The contributions of the active inputs are the contributions of every input, masked by the
flags. -/
theorem Port.Tangents.select_eq_mask {α : Type} [TorchLean.Storage α] :
    (ps : List TorchLean.Port) → (flags : TorchLean.Port.Flags ps) →
    (gs : TorchLean.Port.Tangents α ps) →
    TorchLean.Port.Tangents.select ps flags gs =
      TorchLean.Port.Grads.mask ps flags
        (TorchLean.Port.Tangents.select ps (TorchLean.Port.Flags.all ps) gs)
  | [], _, _ => rfl
  | ⟨d, _⟩ :: ps, flags, gs => by
      simp only [↓TorchLean.Port.Grads.mask_cons, ↓TorchLean.Port.Tangents.select_cons,
        ↓TorchLean.Port.Flags.all_cons, TorchLean.Port.Tangents.select_eq_mask ps flags.2 gs.2]
      cases d <;> (try cases ‹Port.Role›) <;> simp [TorchLean.Port.select, TorchLean.Port.mask]

namespace Tape

variable {α : Type} [Storage α] {ins outs : List Port}

/-- Without an alias, the prepared node is the rule's and no position is left out. -/
theorem prepared_of_aliasOf_eq_none {rule : Op.Rule α ins outs} {ids : List (Option Nat)}
    (h : aliasOf rule ids = none) (xs : Port.Values α ins) (flags : Port.Flags ins) :
    prepared rule ids xs flags = (rule.prepare xs flags, none) := by
  simp only [prepared, h]

/-- With an alias, the prepared node is the alias rule's and its second position is left out. -/
theorem prepared_of_aliasOf_eq_some {rule : Op.Rule α ins outs} {ids : List (Option Nat)}
    {r : Op.AliasRule α ins outs rule.forward} (h : aliasOf rule ids = some r)
    (xs : Port.Values α ins) (flags : Port.Flags ins) :
    prepared rule ids xs flags = (r.prepare xs flags, some r.second.val) := by
  simp only [prepared, h]

/-- The pullback prepared with `flags` is the pullback prepared with every input flagged, masked
by `flags`, with or without the alias rule. -/
theorem prepared_pullback (rule : Op.Rule α ins outs) (ids : List (Option Nat))
    (xs : Port.Values α ins) (flags : Port.Flags ins) (g : Port.Tangents α outs) :
    (prepared rule ids xs flags).1.pullback g =
      Port.Grads.mask ins flags ((prepared rule ids xs (Port.Flags.all ins)).1.pullback g) := by
  unfold prepared
  split
  · rename_i r _
    exact r.prepare_eq xs flags g
  · rw [rule.prepare_eq, rule.prepare_eq, Port.Tangents.select_eq_mask]

/-- Masking by the runtime flags removes exactly the contributions to parents that need no
gradient. -/
theorem contributions_mask (t : Tape (SomeTensor α)) :
    (ps : List Port) → (args : Port.Args (fun _ => Nat) (Tensor α ·) ps) →
    (gs : Port.Grads α ps) →
    gradContributions ps (Port.Args.refs id ps args)
        (Port.Grads.mask ps (Args.flags t ps args) gs) =
      (gradContributions ps (Port.Args.refs id ps args) gs).map
        (Option.filter fun c => (t.getNode? c.1).any (·.requiresGrad))
  | [], _, _ => rfl
  | ⟨d, _⟩ :: ps, (a, args), (g, gs) => by
      have ih := contributions_mask t ps args gs
      simp only [Port.Args.refs, Port.Grads.mask, Args.flags] at ih ⊢
      simp only [List.TProd.toList, List.TProd.zipWith, List.TProd.map]
      cases d with
      | scalar r =>
        cases r with
        | value =>
          simp only [gradContributions, List.map_cons, ih, Port.Slot.ref?, Arg.requiresGrad, id]
          cases g with
          | none => cases (t.getNode? a).any (·.requiresGrad) <;> rfl
          | some g =>
            cases h : (t.getNode? a).any (·.requiresGrad) <;>
              simp [Port.mask, gradContribution?, Option.filter, h]
        | frozen | detached => simp [gradContributions, ih, gradContribution?, Option.filter]
      | index | bool | integer => simp [gradContributions, ih, gradContribution?, Option.filter]

/-- Emitting the contributions masked by the runtime flags emits the contributions to parents
that need a gradient, in the same order. -/
theorem emit_mask (t : Tape (SomeTensor α)) (rule : Op.Rule α ins outs)
    (args : Port.Args (fun _ => Nat) (Tensor α ·) ins) (gs : Port.Grads α ins) :
    emit rule (Port.Args.refs id ins args) (Port.Grads.mask ins (Args.flags t ins args) gs) =
      (emit rule (Port.Args.refs id ins args) gs).filter
        fun c => (t.getNode? c.1).any (·.requiresGrad) := by
  apply Array.toList_inj.mp
  simp only [Array.toList_filter, emit, contributions_mask, List.filter_filterMap]
  congr 1
  funext i
  rw [List.getElem?_map]
  cases (gradContributions ins (Port.Args.refs id ins args) gs)[i.val]? <;> rfl

/-- After a successful read, every parent a contribution names is a node of the tape. -/
theorem exists_getNode?_of_read_eq_ok [Context α] {t : Tape (SomeTensor α)} :
      (ps : List Port) → (args : Port.Args (fun _ => Nat) (Tensor α ·) ps) →
    (xs : Port.Values α ps) → Args.read t ps args = .ok xs → (gs : Port.Grads α ps) →
    ∀ c, some c ∈ gradContributions ps (Port.Args.refs id ps args) gs → ∃ n, t.getNode? c.1 = some n
  | [], _, _, _, _, c, hc => by simp [gradContributions] at hc
  | ⟨d, s⟩ :: ps, (a, args), xs, h, (g, gs), c, hc => by
      simp only [Args.read, List.TProd.mapM, bind, Except.bind] at h
      cases ha : Arg.read t ⟨d, s⟩ a with
      | error e => rw [ha] at h; cases h
      | ok x =>
        rw [ha] at h
        cases hr : List.TProd.mapM (Arg.read t) ps args with
        | error e => rw [hr] at h; cases h
        | ok xs' =>
          simp only [Port.Args.refs, List.TProd.toList, gradContributions, List.mem_cons] at hc
          rcases hc with hc | hc
          · cases d with
            | scalar r =>
              cases r with
              | value =>
                cases g with
                | none => simp [Port.Slot.ref?, gradContribution?] at hc
                | some g =>
                  simp only [Port.Slot.ref?, id, gradContribution?, Option.some.injEq] at hc
                  subst hc
                  simp only [Arg.read, requireValue, getValue?] at ha
                  cases hn : t.getNode? a with
                  | none => rw [hn] at ha; cases ha
                  | some n => exact ⟨n, rfl⟩
              | frozen | detached => simp [gradContribution?] at hc
            | index | bool | integer => simp [gradContribution?] at hc
          · exact exists_getNode?_of_read_eq_ok ps args xs' hr gs c hc

/-- An emitted contribution is one of the per-port contributions. -/
theorem mem_contributions_of_mem_emit {rule : Op.Rule α ins outs} {ids : List (Option Nat)}
    {gs : Port.Grads α ins}
    {c : Nat × SomeTensor α} (hc : c ∈ (emit rule ids gs).toList) :
    some c ∈ gradContributions ins ids gs := by
  simp only [emit, List.mem_filterMap] at hc
  obtain ⟨i, -, hi⟩ := hc
  cases h : (gradContributions ins ids gs)[i.val]? with
  | none => rw [h] at hi; cases hi
  | some o =>
    rw [h] at hi
    cases hi
    exact List.mem_of_getElem? h

/-- A per-port contribution goes to the node at its port's position. -/
theorem getElem?_gradContributions_eq_some :
    ∀ {ps : List Port} {ids : List (Option Nat)} {gs : Port.Grads α ps} {k : Nat}
      {c : Nat × SomeTensor α}, (gradContributions ps ids gs)[k]? = some (some c) →
        k < ps.length ∧ (ids[k]?).join = some c.1
  | [], _, _, _, _, h => by simp [gradContributions] at h
  | ⟨d, _⟩ :: _, i :: _, (g, _), 0, c, h => by
      simp only [gradContributions, List.getElem?_cons_zero, Option.some.injEq] at h
      refine ⟨by simp, ?_⟩
      cases d with
      | scalar r =>
        cases r with
        | value =>
          cases i <;> cases g <;> simp only [gradContribution?, reduceCtorEq] at h
          cases h
          rfl
        | frozen | detached => simp [gradContribution?] at h
      | index | bool | integer => simp [gradContribution?] at h
  | _ :: ps, _ :: ids, (_, gs), k + 1, c, h => by
      obtain ⟨hk, hc⟩ := getElem?_gradContributions_eq_some (ps := ps) (ids := ids) (gs := gs)
        (by simpa [gradContributions] using h)
      exact ⟨by simpa using hk, by simpa using hc⟩
  | ⟨d, _⟩ :: _, [], (g, _), 0, c, h => by
      simp only [gradContributions, List.getElem?_cons_zero, Option.some.injEq] at h
      cases d with
      | scalar r => cases r <;> simp [gradContribution?] at h
      | index | bool | integer => simp [gradContribution?] at h
  | _ :: ps, [], (_, gs), k + 1, c, h => by
      obtain ⟨-, hc⟩ := getElem?_gradContributions_eq_some (ps := ps) (ids := []) (gs := gs)
        (by simpa [gradContributions] using h)
      simp at hc

/-- The prepared node leaves out the second position of the alias rule that `aliasOf` finds. -/
theorem prepared_snd (rule : Op.Rule α ins outs) (ids : List (Option Nat))
    (xs : Port.Values α ins) (flags : Port.Flags ins) :
    (prepared rule ids xs flags).2 = (aliasOf rule ids).map (·.second.val) := by
  unfold prepared
  cases aliasOf rule ids <;> rfl

/-- The node at a position of `ids` is a parent of the node recorded from `prepared`, also at the
left-out position of the alias rule, whose first position names the same node. -/
theorem mem_recordedParents {rule : Op.Rule α ins outs} {ids : List (Option Nat)}
    {xs : Port.Values α ins} {flags : Port.Flags ins} {k a : Nat} (hk : k < ins.length)
    (ha : (ids[k]?).join = some a) :
    a ∈ recordedParents ins ids (prepared rule ids xs flags).2 := by
  have hmem : ∀ (i : Fin ins.length) (skip : Option Nat), skip ≠ some i.val →
      (ids[i.val]?).join = some a → a ∈ recordedParents ins ids skip := fun i skip hs hi => by
    simp only [recordedParents, List.mem_toArray, List.mem_filterMap]
    exact ⟨i, List.mem_finRange i, by simp [hs, hi]⟩
  rw [prepared_snd]
  cases hr : aliasOf rule ids with
  | none => exact hmem ⟨k, hk⟩ none (by simp) ha
  | some r =>
    rw [Option.map_some]
    by_cases hs : r.second.val = k
    · unfold aliasOf at hr
      obtain ⟨r', -, hr'⟩ := Option.bind_eq_some_iff.mp hr
      split at hr'
      · rename_i hcond
        simp only [Option.some.injEq] at hr'
        subst r'
        simp only [Bool.and_eq_true, beq_iff_eq] at hcond
        refine hmem r.first _ (fun h => r.distinct (Fin.ext (Option.some.inj h).symm)) ?_
        rw [hcond.2, hs]
        exact ha
      · cases hr'
    · exact hmem ⟨k, hk⟩ _ (fun h => hs (Option.some.inj h)) ha

/-- After a successful read, the node recorded at the next id sends each contribution it emits to
its parent: its contributions are the emitted pullback of the prepared node. -/
theorem recordedNode_contributions [Context α] {t : Tape (SomeTensor α)} {name : String}
    {rule : Op.Rule α ins outs} {args : Port.Args (fun _ => Nat) (Tensor α ·) ins}
    {xs : Port.Values α ins} (hxs : Args.read t ins args = .ok xs) (flags fl : Port.Flags ins)
    (y g : SomeTensor α) :
    (recordedNode name rule (Port.Args.refs id ins args) flags
        (prepared rule (Port.Args.refs id ins args) xs fl) y).contributions t.size g =
      (seed g outs).map fun gs => emit rule (Port.Args.refs id ins args)
        ((prepared rule (Port.Args.refs id ins args) xs fl).1.pullback gs) := by
  simp only [Node.contributions, recordedNode]
  cases seed g outs with
  | error e => rfl
  | ok gs =>
    refine Node.resolve_positionsIn fun c hc => ?_
    have hc' := mem_contributions_of_mem_emit (by simpa using hc)
    obtain ⟨k, hk⟩ := List.mem_iff_getElem?.mp hc'
    obtain ⟨hlt, ha⟩ := getElem?_gradContributions_eq_some hk
    obtain ⟨n, hn⟩ := exists_getNode?_of_read_eq_ok ins args xs hxs _ c hc'
    exact ⟨mem_recordedParents hlt ha, (Array.getElem?_eq_some_iff.mp hn).1⟩

/-- The recorded node with the backward of the one prepared with other flags is that one. -/
theorem recordedNode_with_backward (name : String) (rule : Op.Rule α ins outs)
    (ids : List (Option Nat)) (flags : Port.Flags ins) (xs : Port.Values α ins)
    (fl fl' : Port.Flags ins) (y : SomeTensor α) :
    ({ recordedNode name rule ids flags (prepared rule ids xs fl) y with
        backward := (recordedNode name rule ids flags (prepared rule ids xs fl') y).backward } :
      Node (SomeTensor α)) = recordedNode name rule ids flags (prepared rule ids xs fl') y := by
  simp only [recordedNode, prepared_snd]

/-- A successful `record` has at most one value output, returns the outputs of the prepared
value at the next id, and appends the recorded node exactly when there is a value output. -/
theorem record_eq_ok {t t' : Tape (SomeTensor α)} {name : String} {rule : Op.Rule α ins outs}
    {ids : List (Option Nat)} {flags : Port.Flags ins} {p : Op.Prepared α ins outs × Option Nat}
    {o : Port.Outs (fun _ => Nat) outs} (h : record t name rule ids flags p = .ok (t', o)) :
    valuePorts outs ≤ 1 ∧ o = Outs.ofValues t.size outs p.1.value ∧
      t' = match valueOutput? outs p.1.value with
        | none => t
        | some y => (t.addNode (recordedNode name rule ids flags p y)).1 := by
  unfold record at h
  split at h
  · cases h
  · rename_i hv
    refine ⟨Nat.le_of_not_gt hv, ?_⟩
    split at h <;> rename_i hy <;>
      (simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq, addNode_id, hy] at h ⊢
       obtain ⟨h1, h2⟩ := h
       exact ⟨h2.symm, h1.symm⟩)

/-- An output list without a value port has no value output. -/
theorem valueOutput?_eq_none_of_valuePorts_eq_zero {ps : List Port} (xs : Port.Values α ps)
    (h : valuePorts ps = 0) : valueOutput? ps xs = none := by
  induction ps with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨-, xs⟩ := xs
    obtain ⟨⟨r⟩ | _ | _ | _, s⟩ := p
    · cases r
      · simp [valuePorts] at h
      all_goals exact ih xs (by simpa [valuePorts] using h)
    all_goals exact ih xs (by simpa [valuePorts] using h)

/-- Leaving out of a fold the elements on which the step does nothing keeps its result. -/
theorem foldlM_filter {β γ : Type} {f : β → γ → Result β} {p : γ → Bool} {l : List γ}
    (hf : ∀ c ∈ l, p c = false → ∀ a, f a c = pure a) (a : β) :
    (l.filter p).foldlM f a = l.foldlM f a := by
  induction l generalizing a with
  | nil => rfl
  | cons c l ih =>
    have ih' := ih (fun c' hc' => hf c' (List.mem_cons_of_mem _ hc'))
    by_cases hc : p c = true
    · simp only [List.filter_cons, hc, ite_true, List.foldlM_cons]
      cases f a c with
      | error e => rfl
      | ok a' => exact ih' a'
    · have hc' : p c = false := by simpa using hc
      simp only [List.filter_cons, hc', List.foldlM_cons, hf c List.mem_cons_self hc' a]
      exact ih' a

/-- Folding a step that ignores contributions to nodes without a gradient over the contributions
of the node prepared with every input flagged gives the fold over those of the node prepared with
the runtime flags. -/
theorem recordedNode_foldlM [Context α] {β : Type} {t T : Tape (SomeTensor α)} {name : String}
    {rule : Op.Rule α ins outs} {args : Port.Args (fun _ => Nat) (Tensor α ·) ins}
    {xs : Port.Values α ins}
    {flags : Port.Flags ins}
    {y : SomeTensor α} (hxs : Args.read t ins args = .ok xs)
    (hT : ∀ id n, t.getNode? id = some n → T.getNode? id = some n)
    (f : β → Nat × SomeTensor α → Result β)
    (hf : ∀ a c n, T.getNode? c.1 = some n → n.requiresGrad = false → f a c = pure a)
    (g : SomeTensor α) (acc : β) :
    (do let cs ← (recordedNode name rule (Port.Args.refs id ins args) flags
          (prepared rule (Port.Args.refs id ins args) xs (Port.Flags.all ins)) y).contributions
            t.size g
        cs.foldlM f acc) =
      (do let cs ← (recordedNode name rule (Port.Args.refs id ins args) flags
          (prepared rule (Port.Args.refs id ins args) xs (Args.flags t ins args)) y).contributions
            t.size g
          cs.foldlM f acc) := by
  rw [recordedNode_contributions hxs, recordedNode_contributions hxs]
  cases seed g outs with
  | error e => rfl
  | ok gs =>
    simp only [Except.map, bind, Except.bind]
    rw [prepared_pullback rule _ xs (Args.flags t ins args), emit_mask, ← Array.foldlM_toList,
      ← Array.foldlM_toList, Array.toList_filter, foldlM_filter]
    intro c hc hp a
    obtain ⟨n, hn⟩ := exists_getNode?_of_read_eq_ok ins args xs hxs _ c
      (mem_contributions_of_mem_emit hc)
    rw [hn] at hp
    exact hf a c n (hT _ _ hn) (by simpa using hp)

section Sweep

variable {V : Type}

/-- `T` with the backward of node `k` replaced by `b`. -/
def withBackward (T : Tape V) (k : Nat) (b : V → Result (Array (Nat × V))) : Tape V :=
  { nodes := T.nodes.modify k fun n => { n with backward := b } }

/-- Node `k` of `T.withBackward k b` is node `k` of `T` with backward `b`. -/
theorem getNode?_withBackward_self (T : Tape V) (k : Nat) (b : V → Result (Array (Nat × V))) :
    (T.withBackward k b).getNode? k = (T.getNode? k).map ({ · with backward := b }) := by
  simp [withBackward, getNode?, Array.getElem?_modify]

/-- Replacing the backward of node `k` keeps every node with a different id. -/
theorem getNode?_withBackward_of_ne {T : Tape V} {k id : Nat} (b : V → Result (Array (Nat × V)))
    (h : k ≠ id) : (T.withBackward k b).getNode? id = T.getNode? id := by
  simp [withBackward, getNode?, Array.getElem?_modify, h]

/-- Replacing the backward of a node keeps the number of nodes. -/
theorem size_withBackward (T : Tape V) (k : Nat) (b : V → Result (Array (Nat × V))) :
    (T.withBackward k b).nodes.size = T.nodes.size := Array.size_modify

variable [GradValue V]

/-- Replacing the backward of a node does not change `addGradDense`. -/
theorem addGradDense_withBackward (T : Tape V) (k : Nat) (b : V → Result (Array (Nat × V))) :
    addGradDense (T.withBackward k b) = addGradDense T := by
  funext grads id g
  unfold addGradDense
  by_cases hid : k = id
  · subst hid
    rw [getNode?_withBackward_self]
    cases T.getNode? k <;> rfl
  · rw [getNode?_withBackward_of_ne b hid]

/-- Replacing the backward of a node does not change `addGradAll`. -/
theorem addGradAll_withBackward (T : Tape V) (k : Nat) (b : V → Result (Array (Nat × V))) :
    addGradAll (T.withBackward k b) = addGradAll T := by
  funext grads id g
  unfold addGradAll
  by_cases hid : k = id
  · subst hid
    rw [getNode?_withBackward_self]
    cases T.getNode? k <;> rfl
  · rw [getNode?_withBackward_of_ne b hid]

/-- Replacing the backward of node `k` by one whose contributions accumulate to the same array
keeps every step of the optional-gradient sweep. -/
theorem backwardDenseStep_withBackward {T : Tape V} {k : Nat} {n : Node V}
    {b : V → Result (Array (Nat × V))} (hk : T.getNode? k = some n)
    (hb : ∀ g (acc : Array (Option V)),
      (do let cs ← ({ n with backward := b } : Node V).contributions k g
          cs.foldlM (fun acc2 (pid, pg) => addGradDense T acc2 pid pg) acc) =
        (do let cs ← n.contributions k g
            cs.foldlM (fun acc2 (pid, pg) => addGradDense T acc2 pid pg) acc)) :
    backwardDenseStep (T.withBackward k b) = backwardDenseStep T := by
  funext acc id
  rw [backwardDenseStep_eq, backwardDenseStep_eq, addGradDense_withBackward]
  by_cases hid : k = id
  · subst hid
    rw [getNode?_withBackward_self, hk, Option.map_some]
    show (if n.requiresGrad = false then _ else _) = (if n.requiresGrad = false then _ else _)
    split
    · rfl
    · rcases acc[k]? with _ | _ | d
      · rfl
      · rfl
      · exact hb d acc
  · rw [getNode?_withBackward_of_ne b hid]

/-- Replacing the backward of node `k` by one whose contributions accumulate to the same array keeps
the optional-gradient sweep `backwardDense`. -/
theorem backwardDense_withBackward {T : Tape V} {k : Nat} {n : Node V}
    {b : V → Result (Array (Nat × V))} (hk : T.getNode? k = some n)
    (hb : ∀ g (acc : Array (Option V)),
      (do let cs ← ({ n with backward := b } : Node V).contributions k g
          cs.foldlM (fun acc2 (pid, pg) => addGradDense T acc2 pid pg) acc) =
        (do let cs ← n.contributions k g
            cs.foldlM (fun acc2 (pid, pg) => addGradDense T acc2 pid pg) acc))
    (outId : Nat) (seed : V) :
    backwardDense (T.withBackward k b) outId seed = backwardDense T outId seed := by
  have hrun :
      (denseSweep (T.withBackward k b)).run (T.withBackward k b) = (denseSweep T).run T := by
    funext m
    induction m with
    | zero => rfl
    | succ m ih =>
      funext acc
      simp only [denseSweep_run_succ, backwardDenseStep_withBackward hk hb, ih]
  unfold backwardDense seedDense
  rw [hrun, size_withBackward]
  by_cases hid : k = outId
  · subst hid
    rw [getNode?_withBackward_self, hk]
    rfl
  · rw [getNode?_withBackward_of_ne b hid]

omit [GradValue V] in
/-- Replacing the backward of a node does not change `totalize`. -/
theorem totalize_withBackward [GradZero V] (T : Tape V) (k : Nat)
    (b : V → Result (Array (Nat × V))) (grads : Array (Option V)) :
    totalize (T.withBackward k b) grads = totalize T grads := by
  unfold totalize withBackward
  apply Array.ext_getElem?
  intro i
  simp only [Array.getElem?_mapIdx, Array.getElem?_modify]
  by_cases hid : k = i <;> simp [hid, Option.map_map, Function.comp_def]

/-- Replacing the backward of node `k` by one whose contributions accumulate to the same array
keeps every step of the total-gradient sweep. -/
theorem backwardDenseFromStep_withBackward {T : Tape V} {k : Nat} {n : Node V}
    {b : V → Result (Array (Nat × V))} (hk : T.getNode? k = some n)
    (hb : ∀ g (acc : Array V),
      (do let cs ← ({ n with backward := b } : Node V).contributions k g
          cs.foldlM (fun acc2 (pid, pg) => addGradAll T acc2 pid pg) acc) =
        (do let cs ← n.contributions k g
            cs.foldlM (fun acc2 (pid, pg) => addGradAll T acc2 pid pg) acc)) :
    backwardDenseFromStep (T.withBackward k b) = backwardDenseFromStep T := by
  funext acc id
  rw [backwardDenseFromStep_eq, backwardDenseFromStep_eq, addGradAll_withBackward]
  by_cases hid : k = id
  · subst hid
    rw [getNode?_withBackward_self, hk, Option.map_some]
    show (if n.requiresGrad = false then _ else _) = (if n.requiresGrad = false then _ else _)
    split
    · rfl
    · rcases acc[k]? with _ | d
      · rfl
      · show (if hshape : GradValue.shape d = GradValue.shape n.value then _ else _) =
          (if hshape : GradValue.shape d = GradValue.shape n.value then _ else _)
        split
        · cases GradValue.check d n.value with
          | error e => rfl
          | ok u => exact hb _ acc
        · rfl
  · rw [getNode?_withBackward_of_ne b hid]

/-- Replacing the backward of node `k` by one whose contributions accumulate to the same array keeps
the total-gradient sweep `backwardDenseFrom`. -/
theorem backwardDenseFrom_withBackward {T : Tape V} {k : Nat} {n : Node V}
    {b : V → Result (Array (Nat × V))} (hk : T.getNode? k = some n)
    (hb : ∀ g (acc : Array V),
      (do let cs ← ({ n with backward := b } : Node V).contributions k g
          cs.foldlM (fun acc2 (pid, pg) => addGradAll T acc2 pid pg) acc) =
        (do let cs ← n.contributions k g
            cs.foldlM (fun acc2 (pid, pg) => addGradAll T acc2 pid pg) acc))
    (grads : Array V) :
    backwardDenseFrom (T.withBackward k b) grads = backwardDenseFrom T grads := by
  have hloop : ∀ m acc, backwardDenseFromLoop (T.withBackward k b) m acc =
      backwardDenseFromLoop T m acc := by
    intro m
    induction m with
    | zero => intro acc; rfl
    | succ m ih =>
      intro acc
      simp only [backwardDenseFromLoop_succ, backwardDenseFromStep_withBackward hk hb, ih]
  unfold backwardDenseFrom
  rw [size_withBackward, hloop]

end Sweep

variable [Context α] [Op.Capabilities α]

/-- A successful `apply` is the `record` of the rule's node prepared with the runtime flags. -/
theorem apply_eq_record {t t' : Tape (SomeTensor α)} {name : String} {op : Op ins outs}
    {args : Port.Args (fun _ => Nat) (Tensor α ·) ins} {o : Port.Outs (fun _ => Nat) outs}
    {rule : Op.Rule α ins outs} {xs : Port.Values α ins}
    (h : apply t name op args = .ok (t', o)) (hspec : op.rule? (α := α) = some rule)
    (hxs : Args.read t ins args = .ok xs) :
    record t name rule (Port.Args.refs id ins args) (Args.flags t ins args)
      (prepared rule (Port.Args.refs id ins args) xs (Args.flags t ins args)) = .ok (t', o) := by
  rw [apply_eq_validate] at h
  cases hc : op.check with
  | error e => rw [Op.checkedRule_of_check_eq_error hc] at h; cases h
  | ok u =>
    cases u
    rw [Op.checkedRule_of_rule?_eq_some hc hspec, hxs] at h
    dsimp only [bind, Except.bind] at h
    cases hv : rule.validate xs with
    | error e => rw [hv] at h; cases h
    | ok u' => rw [hv] at h; exact h

/-- `apply` succeeds when the attribute check, the rule, the reads and the value-domain check
succeed and the operator has at most one value output. -/
theorem exists_apply_eq_ok {t : Tape (SomeTensor α)} {name : String} {op : Op ins outs}
    {args : Port.Args (fun _ => Nat) (Tensor α ·) ins} {rule : Op.Rule α ins outs}
    {xs : Port.Values α ins}
    (hc : op.check = .ok ()) (hspec : op.rule? (α := α) = some rule)
    (hxs : Args.read t ins args = .ok xs) (hv : rule.validate xs = .ok ())
    (hp : valuePorts outs ≤ 1) : ∃ t' o, apply t name op args = .ok (t', o) := by
  rw [apply_eq_validate]
  unfold record
  rw [Op.checkedRule_of_rule?_eq_some hc hspec, hxs]
  dsimp only [bind, Except.bind]
  rw [hv]
  dsimp only
  rw [ite_eq_right (Nat.not_lt.mpr hp)]
  split <;> exact ⟨_, _, rfl⟩

/-- After a successful `apply`, the outputs are the rule's forward value at the next id. -/
theorem apply_value {t t' : Tape (SomeTensor α)} {name : String} {op : Op ins outs}
    {args : Port.Args (fun _ => Nat) (Tensor α ·) ins} {o : Port.Outs (fun _ => Nat) outs}
    {rule : Op.Rule α ins outs} {xs : Port.Values α ins}
    (h : apply t name op args = .ok (t', o)) (hspec : op.rule? (α := α) = some rule)
    (hxs : Args.read t ins args = .ok xs) :
    o = Outs.ofValues t.size outs (rule.forward xs) := by
  rw [(record_eq_ok (apply_eq_record h hspec hxs)).2.1, prepared_value]

/-- After a successful `apply` with a value output, the next id holds the recorded node of the
rule prepared with the runtime flags. -/
theorem apply_node {t t' : Tape (SomeTensor α)} {name : String} {op : Op ins outs}
    {args : Port.Args (fun _ => Nat) (Tensor α ·) ins} {o : Port.Outs (fun _ => Nat) outs}
    {rule : Op.Rule α ins outs} {xs : Port.Values α ins}
    {y : SomeTensor α} (h : apply t name op args = .ok (t', o))
    (hspec : op.rule? (α := α) = some rule) (hxs : Args.read t ins args = .ok xs)
    (hy : valueOutput? outs (rule.forward xs) = some y) :
    t'.getNode? t.size = some (recordedNode name rule (Port.Args.refs id ins args)
      (Args.flags t ins args)
      (prepared rule (Port.Args.refs id ins args) xs (Args.flags t ins args)) y) := by
  obtain ⟨-, -, ht⟩ := record_eq_ok (apply_eq_record h hspec hxs)
  rw [prepared_value, hy] at ht
  subst ht
  simp [addNode, getNode?, size]

/-- A successful `apply` keeps every node of the tape. -/
theorem apply_getNode? {t t' : Tape (SomeTensor α)} {name : String} {op : Op ins outs}
    {args : Port.Args (fun _ => Nat) (Tensor α ·) ins} {o : Port.Outs (fun _ => Nat) outs}
    {rule : Op.Rule α ins outs} {xs : Port.Values α ins}
    (h : apply t name op args = .ok (t', o)) (hspec : op.rule? (α := α) = some rule)
    (hxs : Args.read t ins args = .ok xs) {id : Nat} {n : Node (SomeTensor α)}
    (hn : t.getNode? id = some n) : t'.getNode? id = some n := by
  obtain ⟨-, -, ht⟩ := record_eq_ok (apply_eq_record h hspec hxs)
  subst ht
  split
  · exact hn
  · have hlt : id < t.nodes.size := (Array.getElem?_eq_some_iff.mp hn).1
    simpa [addNode, getNode?, Array.getElem?_push, Nat.ne_of_lt hlt] using hn

/-- Without an alias, the recorded node's contributions check the upstream gradient and send the
rule's backward to every input that needs a gradient, in the rule's order. -/
theorem apply_backward {t t' : Tape (SomeTensor α)} {name : String} {op : Op ins outs}
    {args : Port.Args (fun _ => Nat) (Tensor α ·) ins} {o : Port.Outs (fun _ => Nat) outs}
    {rule : Op.Rule α ins outs} {xs : Port.Values α ins}
    {y : SomeTensor α} (h : apply t name op args = .ok (t', o))
    (hspec : op.rule? (α := α) = some rule) (hxs : Args.read t ins args = .ok xs)
    (hy : valueOutput? outs (rule.forward xs) = some y)
    (halias : aliasOf rule (Port.Args.refs id ins args) = none) (g : SomeTensor α) :
    (t'.getNode? t.size).map (fun node => node.contributions t.size g) =
      some ((seed g outs).map fun gs => emit rule (Port.Args.refs id ins args)
        (Port.Tangents.select ins (Args.flags t ins args) (rule.backward xs gs))) := by
  rw [apply_node h hspec hxs hy, Option.map_some, recordedNode_contributions hxs,
    prepared_of_aliasOf_eq_none halias]
  simp only [rule.prepare_eq]

/-- The recorded node's contributions are the emitted pullback of the node prepared with every input
flagged, keeping those to parents that need a gradient, with or without the alias rule. -/
theorem apply_backward_eq_filter {t t' : Tape (SomeTensor α)} {name : String}
    {op : Op ins outs} {args : Port.Args (fun _ => Nat) (Tensor α ·) ins}
    {o : Port.Outs (fun _ => Nat) outs}
    {rule : Op.Rule α ins outs}
    {xs : Port.Values α ins} {y : SomeTensor α} (h : apply t name op args = .ok (t', o))
    (hspec : op.rule? (α := α) = some rule) (hxs : Args.read t ins args = .ok xs)
    (hy : valueOutput? outs (rule.forward xs) = some y) (g : SomeTensor α) :
    (t'.getNode? t.size).map (fun node => node.contributions t.size g) =
      some ((seed g outs).map fun gs => (emit rule (Port.Args.refs id ins args)
        ((prepared rule (Port.Args.refs id ins args) xs (Port.Flags.all ins)).1.pullback gs)).filter
          fun c => (t.getNode? c.1).any (·.requiresGrad)) := by
  rw [apply_node h hspec hxs hy, Option.map_some, recordedNode_contributions hxs]
  simp only [prepared_pullback rule _ xs (Args.flags t ins args), emit_mask]

/-- With an alias, the recorded node sends the alias rule's pullback, prepared with the runtime
flags. -/
theorem apply_backward_of_aliasOf_eq_some {t t' : Tape (SomeTensor α)} {name : String}
    {op : Op ins outs} {args : Port.Args (fun _ => Nat) (Tensor α ·) ins}
    {o : Port.Outs (fun _ => Nat) outs}
    {rule : Op.Rule α ins outs}
    {xs : Port.Values α ins} {y : SomeTensor α} {r : Op.AliasRule α ins outs rule.forward}
    (h : apply t name op args = .ok (t', o))
    (hspec : op.rule? (α := α) = some rule) (hxs : Args.read t ins args = .ok xs)
    (hy : valueOutput? outs (rule.forward xs) = some y)
    (halias : aliasOf rule (Port.Args.refs id ins args) = some r) (g : SomeTensor α) :
    (t'.getNode? t.size).map (fun node => node.contributions t.size g) =
      some ((seed g outs).map fun gs => emit rule (Port.Args.refs id ins args)
        ((r.prepare xs (Args.flags t ins args)).pullback gs)) := by
  rw [apply_node h hspec hxs hy, Option.map_some, recordedNode_contributions hxs,
    prepared_of_aliasOf_eq_some halias]

section Errors

variable {t : Tape (SomeTensor α)} {name : String} {op : Op ins outs}
    {args : Port.Args (fun _ => Nat) (Tensor α ·) ins}
  {e : String} {rule : Op.Rule α ins outs} {xs : Port.Values α ins}

/-- `apply` fails with the attribute check's error. -/
theorem apply_of_check_eq_error (hc : op.check = .error e) :
    apply t name op args = .error e := by
  rw [apply_eq_validate, Op.checkedRule_of_check_eq_error hc]
  rfl

/-- `apply` fails when the scalar has no rule for the operator. -/
theorem apply_of_rule?_eq_none (hc : op.check = .ok ()) (hs : op.rule? (α := α) = none) :
    apply t name op args = .error s!"op: {name} has no rule for this scalar" := by
  rw [apply_eq_validate, Op.checkedRule_of_rule?_eq_none hc hs]
  rfl

/-- `apply` fails with the error of reading the parents. -/
theorem apply_of_read_eq_error (hc : op.check = .ok ()) (hs : op.rule? (α := α) = some rule)
    (hr : Args.read t ins args = .error e) : apply t name op args = .error e := by
  rw [apply_eq_validate, Op.checkedRule_of_rule?_eq_some hc hs, hr]
  rfl

/-- `apply` fails with the error of the value-domain check. -/
theorem apply_of_validate_eq_error (hc : op.check = .ok ()) (hs : op.rule? (α := α) = some rule)
    (hr : Args.read t ins args = .ok xs) (hv : rule.validate xs = .error e) :
    apply t name op args = .error e := by
  simp [apply_eq_validate, Op.checkedRule_of_rule?_eq_some hc hs, hr, hv, bind, Except.bind]

/-- `apply` fails on an operator with several value outputs. -/
theorem apply_of_one_lt_valuePorts (hc : op.check = .ok ()) (hs : op.rule? (α := α) = some rule)
    (hr : Args.read t ins args = .ok xs) (hv : rule.validate xs = .ok ())
    (hn : 1 < valuePorts outs) :
    apply t name op args = .error s!"op: {name} has several value outputs" := by
  simp [apply_eq_validate, Op.checkedRule_of_rule?_eq_some hc hs, hr, hv, record, hn, bind,
    Except.bind, throw, throwThe, MonadExceptOf.throw]

end Errors

/-- After a successful `apply` of an operator without a value output port (its outputs are index,
Boolean or integer ports), the tape is unchanged. -/
theorem apply_tape_of_valuePorts_eq_zero {t t' : Tape (SomeTensor α)} {name : String}
    {op : Op ins outs} {args : Port.Args (fun _ => Nat) (Tensor α ·) ins}
    {o : Port.Outs (fun _ => Nat) outs}
    (h : apply t name op args = .ok (t', o)) (hout : valuePorts outs = 0) : t' = t := by
  cases hc : op.check with
  | error e => rw [apply_of_check_eq_error hc] at h; cases h
  | ok u =>
    cases hspec : op.rule? (α := α) with
    | none => rw [apply_of_rule?_eq_none hc hspec] at h; cases h
    | some rule =>
      cases hxs : Args.read t ins args with
      | error e => rw [apply_of_read_eq_error hc hspec hxs] at h; cases h
      | ok xs =>
        obtain ⟨-, -, ht⟩ := record_eq_ok (apply_eq_record h hspec hxs)
        rwa [valueOutput?_eq_none_of_valuePorts_eq_zero _ hout] at ht

section Sweeps

variable {t t' T : Tape (SomeTensor α)} {name : String} {op : Op ins outs}
    {args : Port.Args (fun _ => Nat) (Tensor α ·) ins}
  {o : Port.Outs (fun _ => Nat) outs} {rule : Op.Rule α ins outs} {xs : Port.Values α ins}
  {y : SomeTensor α}

/-- The optional-gradient sweep of any tape `T` that keeps the nodes `apply` returns is unchanged
when the recorded node's backward is replaced by the backward of the node prepared with every
input flagged, under the same alias policy. -/
theorem apply_backwardDense (h : apply t name op args = .ok (t', o))
    (hspec : op.rule? (α := α) = some rule) (hxs : Args.read t ins args = .ok xs)
    (hy : valueOutput? outs (rule.forward xs) = some y)
    (hT : ∀ id n, t'.getNode? id = some n → T.getNode? id = some n) (outId : Nat)
    (seed : SomeTensor α) :
    backwardDense (T.withBackward t.size (recordedNode name rule (Port.Args.refs id ins args)
      (Args.flags t ins args)
          (prepared rule (Port.Args.refs id ins args) xs (Port.Flags.all ins)) y).backward)
      outId seed = backwardDense T outId seed := by
  apply backwardDense_withBackward (hT _ _ (apply_node h hspec hxs hy))
  intro g acc
  rw [recordedNode_with_backward]
  refine recordedNode_foldlM hxs (fun id n hn => hT id n (apply_getNode? h hspec hxs hn)) _ ?_ g
    acc
  rintro a ⟨pid, pg⟩ n hn hreq
  simp only at hn
  simp [addGradDense, hn, hreq]

/-- The sweep the eager runtime runs, `backwardDenseAll`, is unchanged by the same replacement. -/
theorem apply_backwardDenseAll (h : apply t name op args = .ok (t', o))
    (hspec : op.rule? (α := α) = some rule) (hxs : Args.read t ins args = .ok xs)
    (hy : valueOutput? outs (rule.forward xs) = some y)
    (hT : ∀ id n, t'.getNode? id = some n → T.getNode? id = some n) (outId : Nat)
    (seed : SomeTensor α) :
    backwardDenseAll (T.withBackward t.size (recordedNode name rule (Port.Args.refs id ins args)
      (Args.flags t ins args)
          (prepared rule (Port.Args.refs id ins args) xs (Port.Flags.all ins)) y).backward)
      outId seed = backwardDenseAll T outId seed := by
  unfold backwardDenseAll
  simp only [apply_backwardDense h hspec hxs hy hT, totalize_withBackward]

/-- The total-gradient sweep `backwardDenseFrom` is unchanged by the same replacement. -/
theorem apply_backwardDenseFrom (h : apply t name op args = .ok (t', o))
    (hspec : op.rule? (α := α) = some rule) (hxs : Args.read t ins args = .ok xs)
    (hy : valueOutput? outs (rule.forward xs) = some y)
    (hT : ∀ id n, t'.getNode? id = some n → T.getNode? id = some n)
    (grads : Array (SomeTensor α)) :
    backwardDenseFrom (T.withBackward t.size (recordedNode name rule (Port.Args.refs id ins args)
      (Args.flags t ins args)
          (prepared rule (Port.Args.refs id ins args) xs (Port.Flags.all ins)) y).backward)
      grads = backwardDenseFrom T grads := by
  apply backwardDenseFrom_withBackward (hT _ _ (apply_node h hspec hxs hy))
  intro g acc
  rw [recordedNode_with_backward]
  refine recordedNode_foldlM hxs (fun id n hn => hT id n (apply_getNode? h hspec hxs hn)) _ ?_ g
    acc
  rintro a ⟨pid, pg⟩ n hn hreq
  simp only at hn
  simp [addGradAll, hn, hreq]

end Sweeps

section Alias

/-- `maximum` or `minimum` of one node with itself records that node once when the scalar supports
quotient arithmetic (the alias rule) and at both positions otherwise, whatever its gradient flag. -/
theorem apply_extremum_self_parents {t t' : Tape (SomeTensor α)} {name : String} {s : Shape}
    {op : Op [Port.value s, Port.value s] [Port.value s]} {i : Nat}
    {o : Port.Outs (fun _ => Nat) [Port.value s]}
    {x : Tensor α s} (hop : op = Op.maximum (s := s) ∨ op = Op.minimum (s := s))
    (h : apply t name op (i, i, ()) = .ok (t', o))
    (hx : Args.read t [Port.value s, Port.value s] (i, i, ()) = .ok (x, x, ())) :
    (t'.getNode? t.size).map (·.parents) = some
      (if (inferInstance : Numeric.QuotientArithmetic α).supported then #[i] else #[i, i]) := by
  rcases hop with rfl | rfl <;>
    (first | rw [apply_node h Op.rule?_maximum hx rfl] | rw [apply_node h Op.rule?_minimum hx rfl])
        <;>
    cases (inferInstance : Numeric.QuotientArithmetic α).supported <;>
    simp [recordedNode, recordedParents, prepared, aliasOf, Port.Args.refs, List.TProd.toList,
      Port.Slot.ref?] <;>
    rfl

/-- With the alias rule enabled, the contributions of `maximum` or `minimum` of one node with itself
check the upstream gradient and, when that node needs a gradient, send it one contribution, the
alias rule's average of the gradient with itself. Otherwise they send none. -/
theorem apply_extremum_self_backward {t t' : Tape (SomeTensor α)} {name : String} {s : Shape}
    {op : Op [Port.value s, Port.value s] [Port.value s]} {i : Nat}
    {o : Port.Outs (fun _ => Nat) [Port.value s]}
    {x : Tensor α s} (hop : op = Op.maximum (s := s) ∨ op = Op.minimum (s := s))
    (h : apply t name op (i, i, ()) = .ok (t', o))
    (hx : Args.read t [Port.value s, Port.value s] (i, i, ()) = .ok (x, x, ()))
    (hen : (inferInstance : Numeric.QuotientArithmetic α).supported = true)
    (g : SomeTensor α) :
    (t'.getNode? t.size).map (fun node => node.contributions t.size g) =
      some ((requireGrad (τ := s) g).map fun g' =>
        if (t.getNode? i).any (·.requiresGrad) then #[(i, SomeTensor.ofTensor
          (Tensor.map (fun gradient =>
            Numeric.average gradient gradient) g'))] else #[]) := by
  rcases hop with rfl | rfl <;>
    (first | rw [apply_node h Op.rule?_maximum hx rfl] | rw [apply_node h Op.rule?_minimum hx rfl])
        <;>
    rw [Option.map_some, recordedNode_contributions hx] <;>
    simp only [prepared, aliasOf, hen] <;>
    simp [Port.Args.refs, List.TProd.toList, Port.Slot.ref?, Args.flags, List.TProd.map,
      Arg.requiresGrad, seed, seedAt, emit, gradContributions, bind, Except.bind, pure, Except.pure,
      Except.map] <;>
    cases requireGrad (τ := s) g <;> by_cases hb : (t.getNode? i).any (·.requiresGrad) = true <;>
    simp only [hb, ↓reduceIte] <;> rfl

end Alias

/-- The contributions of `linear` at the leading shape `lead` check the upstream gradient and send
the weight, bias and input gradients, in that order, to the parents that need a gradient. Its arm
computes only those products. -/
theorem apply_linear_backward {t t' : Tape (SomeTensor α)} {name : String} {lead : Shape}
    {inDim outDim : Nat} {wId bId xId : Nat}
    {o : Port.Outs (fun _ => Nat) [Port.value (lead ++ [outDim])]}
    {W : Tensor α [outDim, inDim]} {b : Tensor α [outDim]} {x : Tensor α (lead ++ [inDim])}
    (h : apply t name (Op.linear (lead := lead) (inDim := inDim) (outDim := outDim))
      (wId, bId, xId, ()) = .ok (t', o))
    (hxs : Args.read t [.value [outDim, inDim], .value [outDim], .value (lead ++ [inDim])]
      (wId, bId, xId, ()) = .ok (W, b, x, ())) (g : SomeTensor α) :
    (t'.getNode? t.size).map (fun node => node.contributions t.size g) =
      some ((requireGrad (τ := lead ++ [outDim]) g).map fun g' =>
        #[(wId, SomeTensor.ofTensor (Linear.batchBackwardWeight lead x g')),
          (bId, SomeTensor.ofTensor (Linear.batchBackwardBias lead g')),
          (xId, SomeTensor.ofTensor (Linear.batchBackwardInput lead W g'))].filter
          fun c => (t.getNode? c.1).any (·.requiresGrad)) := by
  rw [apply_backward h Op.rule?_linear hxs rfl rfl g]
  simp [Port.Args.refs, List.TProd.toList, Port.Slot.ref?, Args.flags, List.TProd.map,
    Arg.requiresGrad, seed, seedAt, emit, gradContributions, Port.Tangents.select,
    List.TProd.zipWith, Port.select, gradContribution?, bind, Except.bind, pure, Except.pure,
    Except.map]
  cases requireGrad (τ := lead ++ [outDim]) g with
  | error e => rfl
  | ok g' =>
    by_cases h1 : (t.getNode? wId).any (·.requiresGrad) = true <;>
    by_cases h2 : (t.getNode? bId).any (·.requiresGrad) = true <;>
    by_cases h3 : (t.getNode? xId).any (·.requiresGrad) = true <;>
    simp [h1, h2, h3, List.finRange]

end Tape

end TorchLean
