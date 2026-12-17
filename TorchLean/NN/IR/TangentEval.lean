/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Tangent
public import TorchLean.NN.IR.Eval

/-!
# Evaluating the tangent rules

The theorems here evaluate the nodes that one arm of `Tangent.rule` appends. Take a state whose
builder has as many nodes as the outputs `earlier` computed so far, and suppose the input and
tangent references read value tensors `u`, `v`, `du`, `dv`. Then running the appended nodes
(`State.appended`) from `earlier` succeeds, and the returned tangent reference reads the
forward-mode rule `jvp?` of `Op.rule?` at the same operator, as the same expression and at every
scalar:

* `add` and `sub`: `du + dv` and `du - dv`;
* `neg`: `-du`;
* `mul`: `du * v + u * dv`;
* `log`: `du / u`;
* `sin` and `cos`: `cos u * du` and `-sin u * du`;
* `reciprocal`: `(-du / u) / u`;
* `mulDivJet k`: `mulDivJet (k + 1)` on the inputs followed by their tangents
  (`Context.mulDivJetInputs`);
* `mulDivTangent` with `State.jets`, at a scalar with checked arithmetic
  (`Numeric.QuotientArithmetic.supported`): one `mulDivJet 2` node, whose value is
  `Tensor.mulDivTangentJVP` of the six inputs and their tangents;
* `straightThrough`: `du`, the encoder's tangent, with no node appended.

These are the theorems `rule_add`, ... `rule_reciprocal`, `rule_mulDivJet`, `rule_mulDivTangent` and
`rule_straightThrough`, stated where every input tangent is present. `rule_mulDivJet` and
`rule_mulDivTangent` read their one node, of `3 * 2 ^ (k + 1)` and of twelve inputs, by
`Node.eval_replicate`. They do not cover the remaining arms of the table. `div` appends up to five
nodes, `mulDiv` one `mulDivTangent` node and `mulDivTangent` without `State.jets` or checked
arithmetic up to nine nodes, and none has a theorem. Some build constants: `div`, `square`,
`tanh`, `sigmoid`, `silu`, `relu`, `select`, and `mulDiv`, `mulDivTangent` and `mulDivJet` for a
zero tangent, as a scalar of the extended payload broadcast to the operand's shape (`State.fill`),
and `linear` and `conv` their zero parameters as constants of the extended payload
(`State.constant`). Others carry erased operators (`matmul`, the movement and reduction arms,
`scale`, `cat`). At `exp`, `tanh`,
`sigmoid` and `silu` the program differs from `jvp?`, as it reads the node's rounded value
(`y * du` against `Context.expMul u du` at `exp`), and at `mulDivTangent` without the `mulDivJet 2`
node four rounded terms against one `Context.mulDivTangentJVP`. At `div` with an infinite dividend
or a zero divisor the term of the divisor's tangent is a NaN where `jvp?` can be infinite, as its
`mulDivTangent` node forms products of zero tangents with them. Nor do they give the induction over
the nodes of `Graph.tangent`, so no theorem relates a whole tangent graph to `jvp?` or to a
derivative.
-/

@[expose] public section

namespace TorchLean
variable {α : Type} [Storage α]

/-- The erased values of the tensors `x` decode at as many value ports of their shape to values
whose tensors by position (`List.TProd.replicateParts`) are `x`. -/
theorem Port.Values.ofErased_replicate {s : Shape} : (n : Nat) → (x : Fin n → Tensor α s) →
    ∃ v, Port.Values.ofErased (List.replicate n (.value s))
        (List.ofFn fun i => (⟨.value s, x i⟩ : ErasedValue α)) = .ok v ∧
      List.TProd.replicateParts (β := Port.Carrier α) (.value s) n v = x
  | 0, x => ⟨(), rfl, funext fun i => i.elim0⟩
  | n + 1, x => by
      obtain ⟨v, hv, hp⟩ := ofErased_replicate n fun i => x i.succ
      refine ⟨(x 0, v), ?_, ?_⟩
      · simp [List.ofFn_succ, List.replicate_succ, Port.Values.ofErased, Port.read_self, hv, bind,
          Except.bind, pure, Except.pure]
      · funext ⟨i, hi⟩
        cases i with
        | zero => rfl
        | succ j => exact congrFun hp ⟨j, Nat.lt_of_succ_lt_succ hi⟩

namespace IR
variable [Context α] [Op.Capabilities α]

/-- An operator node with `n` value inputs of shape `s` whose references read the tensors `x`
returns the rule's output at values whose tensors by position are `x`, as `Node.eval_binary` does
at two. -/
theorem Node.eval_replicate {payload : Payload α} {inputs : List (ErasedValue α)}
    {earlier : Array (List (ErasedValue α))} {id n : Nat} {s b : Shape}
    (op : Op (List.replicate n (.value s)) [.value b]) (hc : op.check = .ok ())
    (hv : op.isValueChecked = false) {rule : Op.Rule α (List.replicate n (.value s)) [.value b]}
    (hs : op.rule? = some rule) {refs : List Ref} {x : Fin n → Tensor α s}
    (hr : refs.mapM (·.read earlier) = .ok (List.ofFn fun i => ⟨.value s, x i⟩)) :
    ∃ v, List.TProd.replicateParts (β := Port.Carrier α) (.value s) n v = x ∧
      (Node.op ⟨_, _, op⟩ refs.toArray).eval payload inputs earlier id =
        .ok [⟨.value b, (rule.forward v).1⟩] := by
  obtain ⟨v, hx, hp⟩ := Port.Values.ofErased_replicate n x
  exact ⟨v, hp, evalOp_eq op hc hv hs (by simpa using hr) hx⟩

end IR

end TorchLean

namespace TorchLean.IR.Tangent
variable {α : Type} [Storage α]

/-- The nodes appended from `st` to `st'`: those of `st'` after the first
`st.builder.nodes.size`. -/
def State.appended (st st' : State α) : List Node :=
  st'.builder.nodes.toList.drop st.builder.nodes.size

variable {payload : Payload α} {inputs : List (ErasedValue α)}

variable [Context α] [Op.Capabilities α] in
/-- A run whose first node returns `[v]` continues from the outputs with `[v]` appended. -/
theorem runFrom_cons_ok {earlier e : Array (List (ErasedValue α))} {n : Node}
    {v : ErasedValue α} {rest : List Node}
    (h : n.eval payload inputs earlier earlier.size = .ok [v])
    (h' : runFrom (Node.eval payload inputs) (earlier.push [v]) rest = .ok e) :
    runFrom (Node.eval payload inputs) earlier (n :: rest) = .ok e := by
  rw [runFrom_cons, h]; exact h'

/-- Reading the first output of the node just appended. -/
theorem read_push_new {earlier : Array (List (ErasedValue α))} {v : ErasedValue α} :
    (⟨earlier.size, 0⟩ : Ref).read (earlier.push [v]) = .ok v := by
  simp [Ref.read, pure, Except.pure]

/-- A read that succeeds before an append succeeds after it. -/
theorem read_push_old {earlier : Array (List (ErasedValue α))} {r : Ref} {v : ErasedValue α}
    (h : r.read earlier = .ok v) (x : List (ErasedValue α)) : r.read (earlier.push x) = .ok v :=
  (Ref.read_push (Ref.read_lt h) x).trans h

variable [Context α] [Op.Capabilities α]

/-- Reduces a successful `rule`, simplified to the equations of the state and the tangent it
returns, to the nodes it appends, their references at `earlier.size`. -/
local macro "appended_nodes " h:ident hsize:ident : tactic => `(tactic| (
  obtain ⟨hst, ht⟩ := $h:ident
  subst hst ht
  simp only [State.appended, Array.toList_push, List.append_assoc, List.cons_append,
    List.nil_append, Node.outs, List.length_cons, List.length_nil, List.range_one, Nat.zero_add,
    List.head?_cons, Option.map_some, Option.getD_some]
  rw [List.drop_left' (Array.length_toList ..), ← $hsize:ident]))

/-- Reduces a successful `rule` to the nodes it appends, their references at `earlier.size`. -/
local macro "unfold_rule " h:ident hsize:ident : tactic => `(tactic| (
  simp [rule, State.add, State.scaleBy, State.op, Graph.Builder.op, Graph.Builder.add, pure,
    Except.pure] at $h:ident
  appended_nodes $h:ident $hsize:ident))

omit [Op.Capabilities α] in
/-- At `straightThrough` with the encoder's tangent `a`, `rule` appends nothing and returns `a`. -/
theorem rule_straightThrough {st st' : State α} {y : Ref} {xs : List Ref} {s : Shape}
    {a t : Ref} {d : Option Ref}
    (h : rule st y ⟨_, _, Op.straightThrough (s := s)⟩ xs [some a, d] = .ok (st', some t)) :
    st' = st ∧ t = a := by
  simp [rule, pure, Except.pure] at h
  obtain ⟨rfl, rfl⟩ := h
  exact ⟨rfl, rfl⟩

/-- At `add` with both tangents, `rule` appends `da + db`. -/
theorem rule_add {st st' : State α} {y : Ref} {xs : List Ref} {s : Shape} {a b t : Ref}
    (h : rule st y ⟨_, _, Op.add (s := s)⟩ xs [some a, some b] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {da db : Tensor α s} (ha : a.read earlier = .ok ⟨.value s, da⟩)
    (hb : b.read earlier = .ok ⟨.value s, db⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s, da + db⟩ := by
  unfold_rule h hsize
  have n₀ := Node.eval_binary (payload := payload) (inputs := inputs) (id := earlier.size)
    (Op.add (s := s)) rfl rfl rfl ha hb
  have := read_push_new (earlier := earlier) (v := ⟨.value s, da + db⟩)
  exact ⟨_, runFrom_cons_ok n₀ (runFrom_nil ..), this⟩

/-- At `sub` with both tangents, `rule` appends `da - db`. -/
theorem rule_sub {st st' : State α} {y : Ref} {xs : List Ref} {s : Shape} {a b t : Ref}
    (h : rule st y ⟨_, _, Op.sub (s := s)⟩ xs [some a, some b] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {da db : Tensor α s} (ha : a.read earlier = .ok ⟨.value s, da⟩)
    (hb : b.read earlier = .ok ⟨.value s, db⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s, da - db⟩ := by
  unfold_rule h hsize
  have n₀ := Node.eval_binary (payload := payload) (inputs := inputs) (id := earlier.size)
    (Op.sub (s := s)) rfl rfl rfl ha hb
  have := read_push_new (earlier := earlier) (v := ⟨.value s, da - db⟩)
  exact ⟨_, runFrom_cons_ok n₀ (runFrom_nil ..), this⟩

/-- At `neg`, `rule` appends `-du`. -/
theorem rule_neg {st st' : State α} {y : Ref} {xs : List Ref} {s : Shape} {a t : Ref}
    (h : rule st y ⟨_, _, Op.neg (s := s)⟩ xs [some a] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {du : Tensor α s} (ha : a.read earlier = .ok ⟨.value s, du⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s, Tensor.neg du⟩ := by
  unfold_rule h hsize
  have n₀ := Node.eval_unary (payload := payload) (inputs := inputs) (id := earlier.size)
    (Op.neg (s := s)) rfl rfl rfl ha
  have := read_push_new (earlier := earlier) (v := ⟨.value s, Tensor.neg du⟩)
  exact ⟨_, runFrom_cons_ok n₀ (runFrom_nil ..), this⟩

/-- At `log`, `rule` appends `du / u`. -/
theorem rule_log {st st' : State α} {y : Ref} {s : Shape} {x a t : Ref}
    (h : rule st y ⟨_, _, Op.log (s := s)⟩ [x] [some a] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {u du : Tensor α s} (hx : x.read earlier = .ok ⟨.value s, u⟩)
    (ha : a.read earlier = .ok ⟨.value s, du⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s, du / u⟩ := by
  unfold_rule h hsize
  have n₀ := Node.eval_binary (payload := payload) (inputs := inputs) (id := earlier.size)
    (Op.div (s := s) .none) rfl rfl rfl ha hx
  have := read_push_new (earlier := earlier) (v := ⟨.value s, du / u⟩)
  exact ⟨_, runFrom_cons_ok n₀ (runFrom_nil ..), this⟩

/-- At `sin`, `rule` appends `cos u * du`. -/
theorem rule_sin {st st' : State α} {y : Ref} {s : Shape} {x a t : Ref}
    (h : rule st y ⟨_, _, Op.sin (s := s)⟩ [x] [some a] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {u du : Tensor α s} (hx : x.read earlier = .ok ⟨.value s, u⟩)
    (ha : a.read earlier = .ok ⟨.value s, du⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s, Tensor.cos u * du⟩ := by
  unfold_rule h hsize
  have n₀ := Node.eval_unary (payload := payload) (inputs := inputs) (id := earlier.size)
    (Op.cos (s := s)) rfl rfl rfl hx
  have n₁ := Node.eval_binary (payload := payload) (inputs := inputs)
    (id := (earlier.push [⟨.value s, Tensor.cos u⟩]).size) (Op.mul (s := s)) rfl rfl rfl
    (read_push_new (earlier := earlier)) (read_push_old ha [⟨.value s, Tensor.cos u⟩])
  simp only [Array.size_push] at n₁
  have := read_push_new (earlier := (earlier.push [⟨.value s, Tensor.cos u⟩]))
    (v := ⟨.value s, Tensor.cos u * du⟩)
  simp only [Array.size_push] at this
  exact ⟨_, runFrom_cons_ok n₀ (runFrom_cons_ok n₁ (runFrom_nil ..)), this⟩

/-- At `cos`, `rule` appends `-sin u * du`. -/
theorem rule_cos {st st' : State α} {y : Ref} {s : Shape} {x a t : Ref}
    (h : rule st y ⟨_, _, Op.cos (s := s)⟩ [x] [some a] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {u du : Tensor α s} (hx : x.read earlier = .ok ⟨.value s, u⟩)
    (ha : a.read earlier = .ok ⟨.value s, du⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s, Tensor.neg (Tensor.sin u) * du⟩ := by
  unfold_rule h hsize
  have n₀ := Node.eval_unary (payload := payload) (inputs := inputs) (id := earlier.size)
    (Op.sin (s := s)) rfl rfl rfl hx
  have n₁ := Node.eval_unary (payload := payload) (inputs := inputs)
    (id := (earlier.push [⟨.value s, Tensor.sin u⟩]).size) (Op.neg (s := s)) rfl rfl rfl
    (read_push_new (earlier := earlier) (v := ⟨.value s, Tensor.sin u⟩))
  simp only [Array.size_push] at n₁
  have n₂ := Node.eval_binary (payload := payload) (inputs := inputs)
    (id := ((earlier.push [⟨.value s, Tensor.sin u⟩]).push
      [⟨.value s, Tensor.neg (Tensor.sin u)⟩]).size) (Op.mul (s := s)) rfl rfl rfl
    (read_push_new (earlier := (earlier.push [⟨.value s, Tensor.sin u⟩]))
      (v := ⟨.value s, Tensor.neg (Tensor.sin u)⟩))
    (read_push_old (read_push_old ha [⟨.value s, Tensor.sin u⟩])
      [⟨.value s, Tensor.neg (Tensor.sin u)⟩])
  simp only [Array.size_push] at n₂
  have := read_push_new (earlier := ((earlier.push [⟨.value s, Tensor.sin u⟩]).push
      [⟨.value s, Tensor.neg (Tensor.sin u)⟩])) (v := ⟨.value s, Tensor.neg (Tensor.sin u) * du⟩)
  simp only [Array.size_push] at this
  exact ⟨_, runFrom_cons_ok n₀ (runFrom_cons_ok n₁ (runFrom_cons_ok n₂ (runFrom_nil ..))), this⟩

/-- At `reciprocal`, `rule` appends `(-du / u) / u`. -/
theorem rule_reciprocal {st st' : State α} {y : Ref} {s : Shape} {x a t : Ref}
    (h : rule st y ⟨_, _, Op.reciprocal (s := s)⟩ [x] [some a] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {u du : Tensor α s} (hx : x.read earlier = .ok ⟨.value s, u⟩)
    (ha : a.read earlier = .ok ⟨.value s, du⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s, Tensor.neg du / u / u⟩ := by
  unfold_rule h hsize
  have n₀ := Node.eval_unary (payload := payload) (inputs := inputs) (id := earlier.size)
    (Op.neg (s := s)) rfl rfl rfl ha
  have n₁ := Node.eval_binary (payload := payload) (inputs := inputs)
    (id := (earlier.push [⟨.value s, Tensor.neg du⟩]).size) (Op.div (s := s) .none) rfl rfl rfl
    (read_push_new (earlier := earlier)) (read_push_old hx [⟨.value s, Tensor.neg du⟩])
  simp only [Array.size_push] at n₁
  have n₂ := Node.eval_binary (payload := payload) (inputs := inputs)
    (id := ((earlier.push [⟨.value s, Tensor.neg du⟩]).push [⟨.value s, Tensor.neg du / u⟩]).size)
    (Op.div (s := s) .none) rfl rfl rfl
    (read_push_new (earlier := (earlier.push [⟨.value s, Tensor.neg du⟩])))
    (read_push_old (read_push_old hx [⟨.value s, Tensor.neg du⟩]) [⟨.value s, Tensor.neg du / u⟩])
  simp only [Array.size_push] at n₂
  have := read_push_new (earlier := ((earlier.push [⟨.value s, Tensor.neg du⟩]).push
      [⟨.value s, Tensor.neg du / u⟩])) (v := ⟨.value s, Tensor.neg du / u / u⟩)
  simp only [Array.size_push] at this
  exact ⟨_, runFrom_cons_ok n₀ (runFrom_cons_ok n₁ (runFrom_cons_ok n₂ (runFrom_nil ..))), this⟩

/-- At `mul` with both tangents, `rule` appends `du * v + u * dv`. -/
theorem rule_mul {st st' : State α} {y : Ref} {s : Shape} {x₁ x₂ a b t : Ref}
    (h : rule st y ⟨_, _, Op.mul (s := s)⟩ [x₁, x₂] [some a, some b] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {u v du dv : Tensor α s}
    (hx₁ : x₁.read earlier = .ok ⟨.value s, u⟩) (hx₂ : x₂.read earlier = .ok ⟨.value s, v⟩)
    (ha : a.read earlier = .ok ⟨.value s, du⟩) (hb : b.read earlier = .ok ⟨.value s, dv⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s,
        du * v + u * dv⟩ := by
  unfold_rule h hsize
  have n₁ := Node.eval_binary (payload := payload) (inputs := inputs) (id := earlier.size)
    (Op.mul (s := s)) rfl rfl rfl ha hx₂
  have n₂ := Node.eval_binary (payload := payload) (inputs := inputs)
    (id := (earlier.push [⟨.value s, du * v⟩]).size)
    (Op.mul (s := s)) rfl rfl rfl (read_push_old hx₁ [⟨.value s, du * v⟩])
    (read_push_old hb [⟨.value s, du * v⟩])
  have n₃ := Node.eval_binary (payload := payload) (inputs := inputs)
    (id := ((earlier.push [⟨.value s, du * v⟩]).push [⟨.value s, u * dv⟩]).size)
    (Op.add (s := s)) rfl rfl rfl
    (read_push_old (read_push_new (earlier := earlier)) [⟨.value s, u * dv⟩])
    (read_push_new (earlier := earlier.push [⟨.value s, du * v⟩]))
  refine ⟨((earlier.push [⟨.value s, du * v⟩]).push [⟨.value s, u * dv⟩]).push
    [⟨.value s, du * v + u * dv⟩], runFrom_cons_ok n₁ (runFrom_cons_ok n₂ ?_), ?_⟩
  · simp only [Array.size_push] at n₃
    exact runFrom_cons_ok n₃ (runFrom_nil ..)
  · have := read_push_new (earlier := (earlier.push [⟨.value s, du * v⟩]).push
      [⟨.value s, u * dv⟩]) (v := ⟨.value s, du * v + u * dv⟩)
    simp only [Array.size_push] at this
    exact this

/-- At `mulDivJet k` with every tangent present, `rule` appends `mulDivJet (k + 1)` on the inputs
`x` followed by their tangents `dx`. -/
theorem rule_mulDivJet {st st' : State α} {y : Ref} {s : Shape} {k : Nat} {hk : 2 ≤ k}
    {xs ts : List Ref} {t : Ref}
    (h : rule st y ⟨_, _, Op.mulDivJet (s := s) k hk⟩ xs (ts.map some) = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {x dx : Fin (3 * 2 ^ k) → Tensor α s}
    (hx : xs.mapM (·.read earlier) = .ok (List.ofFn fun i => ⟨.value s, x i⟩))
    (hd : ts.mapM (·.read earlier) = .ok (List.ofFn fun i => ⟨.value s, dx i⟩)) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s, Tensor.mulDivJet (k + 1) (Context.mulDivJetInputs x dx)⟩ := by
  simp [rule, State.orZeros, State.op, Graph.Builder.op, Graph.Builder.add, pure,
    Except.pure] at h
  split at h
  · simp at h
  simp only [Except.ok.injEq, Prod.mk.injEq, Option.some.injEq] at h
  appended_nodes h hsize
  have hr : (xs ++ ts).mapM (·.read earlier) =
      .ok (List.ofFn fun i => ⟨.value s, Context.mulDivJetInputs x dx i⟩) := by
    rw [List.mapM_append, hx, hd, List.ofFn_congr (by rw [Nat.pow_succ]; omega :
      3 * 2 ^ (k + 1) = 3 * 2 ^ k + 3 * 2 ^ k), List.ofFn_add]
    simp only [Context.mulDivJetInputs, Fin.cast_cast, Fin.cast_eq_self, Fin.append_left',
      Fin.append_right]
    rfl
  obtain ⟨v, hp, n₀⟩ := Node.eval_replicate (payload := payload) (inputs := inputs)
    (id := earlier.size) (Op.mulDivJet (s := s) (k + 1) (Nat.le_succ_of_le hk)) rfl rfl
    rfl hr
  refine ⟨_, runFrom_cons_ok n₀ (runFrom_nil ..), ?_⟩
  rw [← hp]
  exact read_push_new

/-- At `mulDivTangent` with `State.jets`, at a scalar with checked arithmetic and with every tangent
present, `rule` appends one `mulDivJet 2` node, whose value is `Tensor.mulDivTangentJVP`. -/
theorem rule_mulDivTangent {st st' : State α} {y : Ref} {s : Shape}
    {a b c da db dc ta tb tc tda tdb tdc t : Ref} (hj : st.jets = true)
    (hq : Numeric.QuotientArithmetic.supported (α := α) = true)
    (h : rule st y ⟨_, _, Op.mulDivTangent (s := s)⟩ [a, b, c, da, db, dc]
      [some ta, some tb, some tc, some tda, some tdb, some tdc] = .ok (st', some t))
    {earlier : Array (List (ErasedValue α))} (hsize : earlier.size = st.builder.nodes.size)
    {u₁ u₂ u₃ u₄ u₅ u₆ du₁ du₂ du₃ du₄ du₅ du₆ : Tensor α s}
    (h₁ : a.read earlier = .ok ⟨.value s, u₁⟩) (h₂ : b.read earlier = .ok ⟨.value s, u₂⟩)
    (h₃ : c.read earlier = .ok ⟨.value s, u₃⟩) (h₄ : da.read earlier = .ok ⟨.value s, u₄⟩)
    (h₅ : db.read earlier = .ok ⟨.value s, u₅⟩) (h₆ : dc.read earlier = .ok ⟨.value s, u₆⟩)
    (h₇ : ta.read earlier = .ok ⟨.value s, du₁⟩) (h₈ : tb.read earlier = .ok ⟨.value s, du₂⟩)
    (h₉ : tc.read earlier = .ok ⟨.value s, du₃⟩) (h₁₀ : tda.read earlier = .ok ⟨.value s, du₄⟩)
    (h₁₁ : tdb.read earlier = .ok ⟨.value s, du₅⟩)
    (h₁₂ : tdc.read earlier = .ok ⟨.value s, du₆⟩) :
    ∃ e, runFrom (Node.eval payload inputs) earlier (st.appended st') = .ok e ∧
      t.read e = .ok ⟨.value s,
        Tensor.mulDivTangentJVP u₁ u₂ u₃ u₄ u₅ u₆ du₁ du₂ du₃ du₄ du₅ du₆⟩ := by
  simp [rule, hj, hq, State.orZeros, State.op, Graph.Builder.op, Graph.Builder.add, pure,
    Except.pure] at h
  appended_nodes h hsize
  obtain ⟨v, hp, n₀⟩ := Node.eval_replicate (payload := payload) (inputs := inputs)
    (earlier := earlier) (id := earlier.size) (Op.mulDivJet (s := s) 2 (by decide)) rfl rfl rfl
    (refs := [a, b, c, da, db, dc, ta, tb, tc, tda, tdb, tdc])
    (x := ![u₁, u₂, u₃, u₄, u₅, u₆, du₁, du₂, du₃, du₄, du₅, du₆])
    (by simp [h₁, h₂, h₃, h₄, h₅, h₆, h₇, h₈, h₉, h₁₀, h₁₁, h₁₂, bind, Except.bind, pure,
      Except.pure])
  have hjet : Tensor.mulDivJet 2 ![u₁, u₂, u₃, u₄, u₅, u₆, du₁, du₂, du₃, du₄, du₅, du₆] =
      Tensor.mulDivTangentJVP u₁ u₂ u₃ u₄ u₅ u₆ du₁ du₂ du₃ du₄ du₅ du₆ := by
    unfold Tensor.mulDivJet Tensor.mulDivTangentJVP Context.mulDivJet
    rfl
  refine ⟨_, runFrom_cons_ok n₀ (runFrom_nil ..), ?_⟩
  rw [← hjet, ← hp]
  exact read_push_new

end TorchLean.IR.Tangent
