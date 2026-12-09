/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Shape

/-!
# The autograd tape

One tape serves every device. A `Tape V` is a grow-only array of nodes whose forward values have
type `V`: the CPU stores `SomeTensor α` and CUDA stores `LibTorch.SomeBuffer`. Each node
keeps its parents and a local VJP that returns contributions to positions of its parents. The
reverse sweeps send a contribution only to the parent at its position, and only when that parent
precedes the node (`Node.contributions`), walk node ids from last to first and sum the
contributions that several children send to one parent.

Every sweep is `Sweep.run`, one reverse traversal over a gradient store: a `Sweep` says how the
store holds a node's cotangent, runs a pullback, retires a visited node's cotangent and adds
contributions. `GradValue` supplies the device-specific gradient checks and addition, which on the
CPU are pure tensor operations. Three stores instance it:
* `backwardDense` (and its totalized form `backwardDenseAll`) keeps an `Option` per node and runs a
  node's VJP only when that node has received a cotangent, so disconnected nodes are never
  visited. Skipping is deliberate: on `Float`, feeding a synthetic zero cotangent through the VJP
  of a singular value can produce `NaN` via `0 * (1/0)`.
* `backwardDenseFrom` starts from a total gradient array and runs the VJP of every node that
  requires a gradient. It is the variant the proof layer reasons about
  (`TorchLean.Tape.GraphData.backwardDenseFrom_toTape`).
* `LibTorch.Tape.backwardSparse` (`TorchLean.NN.LibTorch.Tape`), the CUDA training sweep, keeps
  the gradients of the nodes its caller retains in `IO` and releases every other one during the
  traversal.

Over a scalar whose zero is an additive identity (`AddZeroClass`), the two agree when the VJP of
every node that requires a gradient sends a zero cotangent to zero contributions of the parents'
shapes. A VJP that is linear over a semiring and returns the parents' shapes does. That condition is
`TorchLean.Tape.ZeroPreserving`, and the agreement is
`TorchLean.Tape.backwardDenseAll_eq_backwardDenseFrom`, both in
`TorchLean.NN.Tape.Lowering.BackwardDense`. `Float` is not such a scalar: `+0 + -0 = +0` under
round-to-nearest (IEEE 754-2019 6.3), so on `Float` the two can return opposite signs of zero even
on a zero-preserving tape.

`Sweep.around` runs each pullback of a sweep inside work of the caller's (the profiler puts each
node's backward pass in a span with it), and `Sweep.lift` moves a sweep into any monad that its
own monad lifts into. `Sweep.run_around` says that work around the pullbacks that changes only a
state of its own leaves the result of every sweep unchanged, on every tape.
`backwardDenseAllAround` is `backwardDenseAll` with such work, the sweep started from
`seedDense` (the store `backwardDense` starts from), and `backwardDenseAllAround_run'` says it
returns the same result as `backwardDenseAll`, for every tape, output and seed.
-/

@[expose] public section

namespace TorchLean

/--
Runtime error monad for the autograd tape.

Errors are plain `Except String` values, so the tape constructors are pure and easy to test, and
front-ends that want `IO` exceptions can use Lean's `IO.ofExcept`.
-/
abbrev Result (α : Type) := Except String α

/--
The operations the reverse sweep needs on the values a tape stores.

A gradient for a node has the node's shape. `retag` re-expresses a gradient whose shape has been
checked against a value, `check` performs any further device check (CUDA compares dtypes and
buffer lengths), and `add` sums two gradients of one node. Backward rules return fresh
contributions, so a node keeps its first contribution as it is.
-/
class GradValue (V : Type) where
  /-- Runtime shape of a value. -/
  shape : V → Shape
  /-- `g`, given the shape of `v`, once the two shapes are known to agree. -/
  retag : (g v : V) → shape g = shape v → V
  /-- Device checks of a gradient `g` against the value `v` it belongs to. -/
  check : (g v : V) → Result Unit := fun _ _ => pure ()
  /-- Sum two gradients of one node. -/
  add : V → V → Result V

/-- A zero gradient of the same shape as a value, for nodes the sweep never reached. -/
class GradZero (V : Type) where
  /-- A zero gradient shaped like `v`. -/
  zerosLike : V → V

/--
One recorded computation step.

`value` is the forward value, `parents` the ids of the nodes it reads, in order, and `backward` its
local VJP: given the upstream cotangent of `value`, it returns `(k, contribution)` pairs, each for
the parent at position `k` of `parents`. A node that reads one parent at several positions may
list it at each. The sweeps resolve the positions with `Node.contributions`, which fails on a
position past `parents` and on a parent that does not precede the node, and sum the contributions
that reach one parent with `GradValue.add`, in the order the VJPs return them.

PyTorch comparison: an autograd `Function` instance with its saved tensors, where the node stores
the backward closure itself.
-/
structure Tape.Node (V : Type) where
  /-- Optional node name used for debugging and pretty-printing. -/
  name : Option String := none
  /-- Forward value computed at this node. -/
  value : V
  /--
  Whether this node owns its forward value. On CUDA, shape views and detached references borrow a
  parent's buffer, and releasing a borrowed value would also invalidate the parent.
  -/
  ownsValue : Bool := true
  /--
  Whether reverse-mode propagation should visit this node.

  If `false`, the reverse sweeps skip this node and accumulate no gradient into it, nor the seed
  when it is the output. An operation's flag is the disjunction of its differentiable parents'
  flags, and a leaf takes the flag its caller passes.
  -/
  requiresGrad : Bool := true
  /-- The ids of the nodes this node reads, in order; `backward` names them by position. -/
  parents : Array Nat := #[]
  /--
  Forward workspace kept only because `backward` may need it. CUDA releases these buffers when the
  tape is reset, so long training loops do not wait on finalizers for large intermediates.
  -/
  workspace : Array V := #[]
  /-- Local VJP rule for this node: the contributions to the positions of `parents`. -/
  backward : V → Result (Array (Nat × V))

/--
Autograd tape: a grow-only array of nodes.

Node ids are array indices (`Nat`). Recording an operation appends at most one node, after the
nodes it reads, so reverse mode traverses ids in reverse order.
-/
structure Tape (V : Type) where
  /-- Tape nodes in evaluation order (id = index). -/
  nodes : Array (Tape.Node V) := #[]

namespace Tape

variable {V : Type}

/-- Empty tape (no nodes). -/
def empty : Tape V := {}

/-- Number of nodes stored in the tape. -/
def size (t : Tape V) : Nat := t.nodes.size

/-- Read a node by id (returns `none` if out of bounds). -/
def getNode? (t : Tape V) (id : Nat) : Option (Node V) :=
  t.nodes[id]?

/-- Read just the stored forward value for a node id. -/
def getValue? (t : Tape V) (id : Nat) : Option V :=
  (t.getNode? id).map (·.value)

/--
Append a node and return its id.

Invariant: the returned id is `t.size`, the pre-append size of the tape.
-/
@[inline] def addNode (t : Tape V) (node : Node V) : Tape V × Nat :=
  let id := t.nodes.size
  ({ nodes := t.nodes.push node }, id)

/-- `addNode` returns the current tape size as the fresh node id. -/
@[simp] theorem addNode_id (t : Tape V) (node : Node V) :
    (t.addNode node).2 = t.size := by
  simp [addNode, size]

/-- Appending a node increases the tape size by one. -/
@[simp] theorem size_addNode (t : Tape V) (node : Node V) :
    (t.addNode node).1.size = t.size + 1 := by
  simp [addNode, size]

/-- The leaf node holding `value`: it has no parents and contributes nothing in backward. -/
@[inline] def Node.leaf (value : V) (name : Option String := none) (requiresGrad : Bool := true) :
    Node V :=
  { name := name
    value := value
    requiresGrad := requiresGrad
    parents := #[]
    backward := fun _ => .ok #[] }

/-- The name a report gives the node `n`: its own name, else `leaf` for a node without parents and
`<unnamed>` for another (the backward spans of `Tape.backwardDenseAllAround` and
`LibTorch.Tape.backwardSparse`). -/
def Node.label (n : Node V) : String :=
  n.name.getD (if n.parents.isEmpty then "leaf" else "<unnamed>")

/-- Append a leaf node holding `value`, with no parents, such as an input or a parameter value. -/
@[inline] def leaf (t : Tape V) (value : V) (name : Option String := none)
    (requiresGrad : Bool := true) : Tape V × Nat :=
  t.addNode (Node.leaf value name requiresGrad)

/-!
## Resolving contributions
-/

/-- The contributions `cs` of the node `n` stored at `id`, sent to parent ids: the position `k` of
each is replaced by the parent `n.parents[k]`. A position past the parents and a parent that does
not precede `id` are errors. -/
def Node.resolve (n : Node V) (id : Nat) (cs : Array (Nat × V)) : Result (Array (Nat × V)) :=
  cs.mapM fun (k, g) => match n.parents[k]? with
    | some p => if p < id then pure (p, g) else throw "autograd: a parent does not precede its node"
    | none => throw "autograd: a contribution names a position past the node's parents"

/-- The contributions of the node `n` stored at `id` for the upstream cotangent `d`, with their
parent ids: `n.backward d`, resolved by `Node.resolve`. -/
def Node.contributions (n : Node V) (id : Nat) (d : V) : Result (Array (Nat × V)) := do
  n.resolve id (← n.backward d)

/-- A leaf sends no contributions. -/
@[simp] theorem Node.contributions_leaf (value : V) (name : Option String) (requiresGrad : Bool)
    (id : Nat) (d : V) : (Node.leaf value name requiresGrad).contributions id d = .ok #[] := by
  show (Node.leaf value name requiresGrad).resolve id #[] = .ok #[]
  unfold resolve
  rw [Array.mapM_empty]
  rfl

/-- An entry of a successful `mapM` in `Result` is the image of an entry. -/
private theorem exists_of_mapM_eq_ok {β γ : Type} {f : β → Result γ} :
    ∀ {l : List β} {r : List γ}, l.mapM f = .ok r → ∀ c ∈ r, ∃ b ∈ l, f b = .ok c
  | [], r, h, c, hc => by
    rw [List.mapM_nil] at h
    cases h
    simp at hc
  | b :: l, r, h, c, hc => by
    rw [List.mapM_cons] at h
    cases hb : f b with
    | error e => rw [hb] at h; cases h
    | ok c' =>
      cases hl : l.mapM f with
      | error e => rw [hb, hl] at h; cases h
      | ok r' =>
        rw [hb, hl] at h
        cases h
        rcases List.mem_cons.1 hc with rfl | hc
        · exact ⟨b, List.mem_cons_self, hb⟩
        · obtain ⟨b', hb', hf⟩ := exists_of_mapM_eq_ok hl c hc
          exact ⟨b', List.mem_cons_of_mem _ hb', hf⟩

/-- `mapM` in `Result` of a function that succeeds at every entry with `h` is `map h`. -/
private theorem mapM_eq_ok_map {β γ : Type} {f : β → Result γ} {h : β → γ} :
    ∀ {l : List β}, (∀ b ∈ l, f b = .ok (h b)) → l.mapM f = .ok (l.map h)
  | [], _ => rfl
  | b :: l, hf => by
    rw [List.mapM_cons, hf b List.mem_cons_self,
      mapM_eq_ok_map fun b' hb' => hf b' (List.mem_cons_of_mem _ hb')]
    rfl

/-- A resolved contribution goes to a parent of the node that precedes it. -/
theorem Node.mem_resolve {n : Node V} {id : Nat} {cs rs : Array (Nat × V)}
    (h : n.resolve id cs = .ok rs) {p : Nat} {g : V} (hm : (p, g) ∈ rs) :
    p < id ∧ p ∈ n.parents := by
  unfold resolve at h
  rw [Array.mapM_eq_mapM_toList] at h
  cases hl : List.mapM (m := Result) _ cs.toList with
  | error e => rw [hl] at h; cases h
  | ok r =>
    rw [hl] at h
    cases h
    obtain ⟨⟨k, g'⟩, -, hf⟩ := exists_of_mapM_eq_ok hl (p, g) (by simpa using hm)
    dsimp only at hf
    cases hk : n.parents[k]? with
    | none => rw [hk] at hf; cases hf
    | some q =>
      rw [hk] at hf
      dsimp only at hf
      split at hf
      · cases hf
        exact ⟨by assumption, Array.mem_of_getElem? hk⟩
      · cases hf

/-- A contribution goes to a parent of the node that precedes it, so a sweep in decreasing id
order has received every contribution to a node when it visits the node. -/
theorem Node.mem_contributions {n : Node V} {id : Nat} {d : V} {cs : Array (Nat × V)}
    (h : n.contributions id d = .ok cs) {p : Nat} {g : V} (hm : (p, g) ∈ cs) :
    p < id ∧ p ∈ n.parents := by
  unfold contributions at h
  cases hb : n.backward d with
  | error e => rw [hb] at h; cases h
  | ok raw => rw [hb] at h; exact mem_resolve h hm

/-- Resolving contributions whose positions `k` hold the parents `f k`, all before `id`, sends
each position `k` to `f k`. -/
theorem Node.resolve_eq_ok_map {n : Node V} {id : Nat} {cs : Array (Nat × V)} {f : Nat → Nat}
    (hf : ∀ c ∈ cs, n.parents[c.1]? = some (f c.1) ∧ f c.1 < id) :
    n.resolve id cs = .ok (cs.map fun c => (f c.1, c.2)) := by
  unfold resolve
  rw [Array.mapM_eq_mapM_toList, mapM_eq_ok_map (h := fun c => (f c.1, c.2))]
  · simp only [Functor.map, Except.map, Except.ok.injEq]
    rw [← Array.toList_map, Array.toArray_toList]
  · intro c hc
    obtain ⟨hp, hlt⟩ := hf c (by simpa using hc)
    simp only [hp, hlt, ite_true]
    rfl

/-- Contributions to parent ids named by the parents' positions in `parents`: each id is replaced
by its first position. An id that is not a parent gets the position `parents.size`, which
`Node.resolve` rejects. -/
def positionsIn (parents : Array Nat) (cs : Array (Nat × V)) : Array (Nat × V) :=
  cs.map fun c => (parents.idxOf c.1, c.2)

/-- Resolving contributions named by their parents' positions returns them when each goes to a
parent of the node that precedes it. -/
theorem Node.resolve_positionsIn {n : Node V} {id : Nat} {cs : Array (Nat × V)}
    (h : ∀ c ∈ cs, c.1 ∈ n.parents ∧ c.1 < id) :
    n.resolve id (positionsIn n.parents cs) = .ok cs := by
  have hget : ∀ c ∈ cs, n.parents[n.parents.idxOf c.1]? = some c.1 := fun c hc => by
    have hmem := (h c hc).1
    cases hp : n.parents with
    | mk l =>
      rw [hp] at hmem
      simp only [List.idxOf_toArray, List.getElem?_toArray]
      rw [List.getElem?_eq_getElem (List.idxOf_lt_length_of_mem (by simpa using hmem)),
        List.getElem_idxOf]
  unfold positionsIn
  rw [resolve_eq_ok_map (f := fun k => n.parents[k]?.getD 0), Array.map_map]
  · congr 1
    conv => rhs; rw [← Array.map_id' cs]
    exact Array.map_congr_left fun c hc => by simp only [Function.comp_def, hget c hc]; rfl
  · intro c hc
    obtain ⟨c0, hc0, rfl⟩ := Array.mem_map.mp hc
    simp only [hget c0 hc0, Option.getD_some, true_and]
    exact (h c0 hc0).2

/-- A node whose parents are the ids `0, …, m - 1`, with `m ≤ id`, resolves contributions at
positions below `m` to themselves. -/
theorem Node.resolve_of_parents_eq_range {n : Node V} {id m : Nat} {cs : Array (Nat × V)}
    (hp : n.parents = Array.range m) (hm : m ≤ id) (h : ∀ c ∈ cs, c.1 < m) :
    n.resolve id cs = .ok cs := by
  rw [resolve_eq_ok_map (f := fun k => k), Array.map_id'' fun _ => rfl]
  intro c hc
  have hc' := h c hc
  simp only [hp, Array.getElem?_range, hc', ite_true, true_and]
  exact Nat.lt_of_lt_of_le hc' hm

/-!
## Reverse sweeps
-/

/--
The operations of a reverse sweep on its gradient store `S`, in the monad `m`. `Sweep.run` is the
one reverse traversal: it visits node ids from last to first and, at a node that requires a gradient
and whose cotangent the store holds, runs the node's pullback, retires the cotangent and adds the
contributions to the parents' gradients.
-/
structure Sweep (m : Type → Type) (V S : Type) where
  /-- The cotangent the store holds for the node `n` stored at `id`, which requires a gradient, or
  `none` when the sweep has not reached it. -/
  cotangent : S → (id : Nat) → (n : Node V) → m (Option V)
  /-- The contributions of the node `n` stored at `id` for its cotangent `d`, with their parent
  ids (`Node.contributions`), with the effects of the store. -/
  pullback : (id : Nat) → (n : Node V) → (d : V) → m (Array (Nat × V))
  /-- Retire the cotangent of the node `id` once its pullback has run (a store may keep or release
  it). -/
  retire : S → Nat → m S
  /-- Add contributions to the gradients of their parents, in order. -/
  accumulate : S → Array (Nat × V) → m S
  /-- Fail with an internal error. -/
  fail {β : Type} : String → m β

namespace Sweep

variable {m : Type → Type} [Monad m] {S : Type}

/-- Visit the node `id`. A node that requires a gradient and whose cotangent the store holds runs
its pullback, retires its cotangent and adds the contributions. Every other node is skipped. -/
def step (sweep : Sweep m V S) (t : Tape V) (s : S) (id : Nat) : m S :=
  match t.getNode? id with
  | none => sweep.fail "autograd: internal error (node missing)"
  | some node =>
    if node.requiresGrad = false then pure s
    else do
      match ← sweep.cotangent s id node with
      | none => pure s
      | some d =>
        let cs ← sweep.pullback id node d
        sweep.accumulate (← sweep.retire s id) cs

/-- Visit the node ids `n - 1, n - 2, …, 0`, so `n = t.nodes.size` traverses the whole tape. -/
def run (sweep : Sweep m V S) (t : Tape V) : Nat → S → m S
  | 0, s => pure s
  | n + 1, s => do sweep.run t n (← sweep.step t s n)

omit [Monad m] in
/-- `sweep` with the pullback of each node run inside `wrap id node`, for work around a node's
backward pass that is not part of it, such as a profiler span (`LibTorch.Tape.backwardSparse`).
`wrap` gets the pullback as a thunk, so it decides when the pullback's own work is done: a pure
pullback lifted into `IO` (`lift`) does its work when the thunk is applied, which a profiler span
does inside the span. `run_around` says when this leaves the sweep's result unchanged. -/
def around (sweep : Sweep m V S)
    (wrap : Nat → Node V → (Unit → m (Array (Nat × V))) → m (Array (Nat × V))) : Sweep m V S :=
  { sweep with pullback := fun id node d => wrap id node fun _ => sweep.pullback id node d }

omit [Monad m] in
/-- `sweep` in a monad `n` that `m` lifts into, each of its parts lifted. -/
def lift {n : Type → Type} [MonadLiftT m n] (sweep : Sweep m V S) : Sweep n V S where
  cotangent s id node := monadLift (sweep.cotangent s id node)
  pullback id node d := monadLift (sweep.pullback id node d)
  retire s id := monadLift (sweep.retire s id)
  accumulate s cs := monadLift (sweep.accumulate s cs)
  fail msg := monadLift (sweep.fail msg)

variable [LawfulMonad m] {W : Type}

/-- A visit of `sweep` lifted to a state `W` and wrapped by `wrap` returns, once the state is
dropped, the result of the visit of `sweep`, when `wrap` returns the result of each lifted pullback
whatever the state it starts from. -/
theorem step_around (sweep : Sweep m V S)
    (wrap : Nat → Node V → (Unit → StateT W m (Array (Nat × V))) →
      StateT W m (Array (Nat × V)))
    (hwrap : ∀ id node (x : m (Array (Nat × V))) w,
      Prod.fst <$> (wrap id node fun _ => monadLift x).run w = x)
    (t : Tape V) (s : S) (id : Nat) (w : W) :
    Prod.fst <$> ((sweep.lift.around wrap).step t s id).run w = sweep.step t s id := by
  unfold step
  rcases t.getNode? id with _ | node
  · simp [around, lift, StateT.run_monadLift]
  · by_cases hr : node.requiresGrad = false
    · simp [hr]
    · simp only [hr, Bool.true_eq_false, ite_false, StateT.run_bind]
      simp only [around, lift, StateT.run_monadLift, monadLift_self, map_bind, bind_assoc,
        pure_bind]
      congr 1; funext c
      rcases c with _ | d
      · simp
      · simp only [StateT.run_bind, StateT.run_monadLift, monadLift_self, map_bind, bind_assoc,
          pure_bind, map_pure]
        conv_rhs => rw [← hwrap id node (sweep.pullback id node d) w]
        simp only [bind_map_left, bind_pure]

/-- A sweep lifted to a state `W` and wrapped around its pullbacks by `wrap` returns, once the state
is dropped, the result of `sweep`, when `wrap` returns the result of each lifted pullback whatever
the state it starts from: work around the pullbacks that only changes its own state changes no
gradient. This holds for every sweep (`denseSweep`, `denseFromSweep`, the CUDA `sparseSweep`), every
tape, every number of visits and every start. The profiler's spans (`LibTorch.Tape.backwardSparse`)
change a thread's recorder in `IO`, not a `StateT`; this is the model of them, `run_around_modify`
its instance. -/
theorem run_around (sweep : Sweep m V S)
    (wrap : Nat → Node V → (Unit → StateT W m (Array (Nat × V))) →
      StateT W m (Array (Nat × V)))
    (hwrap : ∀ id node (x : m (Array (Nat × V))) w,
      Prod.fst <$> (wrap id node fun _ => monadLift x).run w = x)
    (t : Tape V) (k : Nat) (s : S) (w : W) :
    ((sweep.lift.around wrap).run t k s).run' w = sweep.run t k s := by
  induction k generalizing s w with
  | zero => simp [run]
  | succ k ih =>
    simp only [run, StateT.run'_eq, StateT.run_bind, map_bind] at ih ⊢
    simp only [ih]
    rw [← step_around sweep wrap hwrap t s k w, bind_map_left]

/-- `run_around` for the work that changes the state by `pre` before each pullback and by `post`
after it, as a span's begin and finish do. -/
theorem run_around_modify (sweep : Sweep m V S) (pre post : Nat → Node V → W → W) (t : Tape V)
    (k : Nat) (s : S) (w : W) :
    (((sweep.lift (n := StateT W m)).around fun id node act => do
        modify (pre id node); let r ← act (); modify (post id node); pure r).run t k s).run' w =
      sweep.run t k s :=
  run_around sweep _ (fun _ _ _ _ => by simp [StateT.run_monadLift]) t k s w

end Sweep

variable [GradValue V]

/--
Add one parent contribution into the optional gradient array.

The entry is `none` until the sweep first reaches the node. The first contribution is stored as it
is, and later ones are summed in, in the order the sweep produces them. A contribution to a node
with `requiresGrad = false` is dropped.
-/
def addGradDense (t : Tape V) (grads : Array (Option V)) (id : Nat) (g : V) :
    Result (Array (Option V)) := do
  let node ← match t.getNode? id with
    | some n => pure n
    | none => throw "autograd: invalid parent id during backward"
  if node.requiresGrad = false then
    pure grads
  else if h : GradValue.shape g = GradValue.shape node.value then
    GradValue.check g node.value
    let g' := GradValue.retag g node.value h
    if hid : id < grads.size then
      match grads[id]'hid with
      | none =>
          pure (grads.set id (some g') (h := hid))
      | some existing =>
          let summed ← GradValue.add existing g'
          pure (grads.set id (some summed) (h := hid))
    else
      throw "autograd: internal error (gradient array out of bounds)"
  else
    throw "autograd: gradient contribution has wrong shape for parent"

/-- The store of `backwardDense`: an optional gradient per node, `none` until the sweep reaches
the node, to which `addGradDense` adds the contributions. A visited node keeps its gradient. -/
def denseSweep (t : Tape V) : Sweep Result V (Array (Option V)) where
  cotangent acc id _ := match acc[id]? with
    | some d => pure d
    | none => throw "autograd: internal error (gradient array out of bounds)"
  pullback id node d := node.contributions id d
  retire acc _ := pure acc
  accumulate acc cs := cs.foldlM (fun acc2 (pid, pg) => addGradDense t acc2 pid pg) acc
  fail e := throw e

/-- One step of `backwardDense`, the `Sweep.step` of its store; `backwardDenseStep_eq` spells it
out. -/
def backwardDenseStep (t : Tape V) : Array (Option V) → Nat → Result (Array (Option V)) :=
  (denseSweep t).step t

/--
The step of `backwardDense` at a node. An unreached node, or one with `requiresGrad = false`, is
skipped without running its VJP. A reached node passes each of its contributions to
`addGradDense`, in order.
-/
theorem backwardDenseStep_eq (t : Tape V) (acc : Array (Option V)) (id : Nat) :
    backwardDenseStep t acc id = (do
      let node ← match t.getNode? id with
        | some n => pure n
        | none => throw "autograd: internal error (node missing)"
      if node.requiresGrad = false then
        pure acc
      else
        match acc[id]? with
        | none => throw "autograd: internal error (gradient array out of bounds)"
        | some none => pure acc
        | some (some dLdy) =>
          let contribs ← node.contributions id dLdy
          contribs.foldlM (fun acc2 (pid, pg) => addGradDense (t := t) acc2 pid pg) acc) := by
  unfold backwardDenseStep Sweep.step
  dsimp only [denseSweep]
  cases t.getNode? id with
  | none => rfl
  | some node =>
    show (if node.requiresGrad = false then _ else _) = (if node.requiresGrad = false then _ else _)
    split
    · rfl
    · rcases acc[id]? with _ | _ | d
      · rfl
      · rfl
      · rfl

/-- `backwardDense`'s traversal over the first `n` ids: one step, then the rest. -/
theorem denseSweep_run_succ (t : Tape V) (n : Nat) (acc : Array (Option V)) :
    (denseSweep t).run t (n + 1) acc = (do
      let acc' ← backwardDenseStep t acc n
      (denseSweep t).run t n acc') := rfl

/--
The store `backwardDense` starts its sweep from: `none` for every node but the output `outId`,
which holds `seed` when it requires a gradient. The seed is checked against the output's value, and
a missing output or a seed of another shape is an error.
-/
def seedDense (t : Tape V) (outId : Nat) (seed : V) : Result (Array (Option V)) := do
  let outNode ← match t.getNode? outId with
    | some n => pure n
    | none => throw "autograd: invalid output id"
  if h : GradValue.shape seed = GradValue.shape outNode.value then
    GradValue.check seed outNode.value
    let seed' := GradValue.retag seed outNode.value h
    let grads : Array (Option V) := Array.replicate t.nodes.size none
    if hout : outId < grads.size then
      pure (grads.set outId (if outNode.requiresGrad then some seed' else none) (h := hout))
    else
      throw "autograd: invalid output id"
  else
    throw "autograd: seed gradient shape mismatch for output"

/--
Reverse-mode backpropagation producing a dense array of optional gradients.

- The result array has length `t.nodes.size`.
- Entry `id` is `some g` if the node was reached from `outId` during reverse traversal, otherwise
  `none`.
- The seed is checked against the output's value. An output with `requiresGrad = false` then keeps
  no gradient, as a parent without a gradient receives none (`addGradDense`), so every entry is
  `none`.
- When multiple paths contribute to the same node, the contributions are summed.
- A node's VJP runs only if the node was reached (the module doc explains why).

It is loosely analogous to PyTorch's autograd engine walking the dynamic graph and accumulating
`.grad`, but it keeps a gradient for every node id, intermediate nodes included. That makes the
runtime easier to debug and gives proof-bridge code access to the intermediate cotangents.

It is the sweep `denseSweep` over every id, from the store `seedDense`.
-/
def backwardDense (t : Tape V) (outId : Nat) (seed : V) : Result (Array (Option V)) := do
  (denseSweep t).run t t.nodes.size (← seedDense t outId seed)

/--
Add one parent contribution into a total gradient array.

The `backwardDenseFrom*` variants, which the proof layer reasons about, use it, because they start
with a gradient for every node.
-/
def addGradAll (t : Tape V) (grads : Array V) (id : Nat) (g : V) : Result (Array V) := do
  let node ← match t.getNode? id with
    | some n => pure n
    | none => throw "autograd: invalid parent id during backward"
  if node.requiresGrad = false then
    pure grads
  else if h : GradValue.shape g = GradValue.shape node.value then
    GradValue.check g node.value
    let g' := GradValue.retag g node.value h
    match hget : grads[id]? with
    | none => throw "autograd: internal error (gradient array out of bounds)"
    | some existing =>
        if hex : GradValue.shape existing = GradValue.shape node.value then
          let existing' := GradValue.retag existing node.value hex
          let summed ← GradValue.add existing' g'
          have hid : id < grads.size := (Array.getElem?_eq_some_iff.mp hget).1
          pure (grads.set id summed (h := hid))
        else
          throw "autograd: gradient array has wrong shape for node"
  else
    throw "autograd: gradient contribution has wrong shape for parent"

/-- The store of `backwardDenseFrom`: a gradient for every node, checked against the node's value
when the sweep visits the node, to which `addGradAll` adds the contributions. -/
def denseFromSweep (t : Tape V) : Sweep Result V (Array V) where
  cotangent acc id node := do
    let g ← match acc[id]? with
      | some g => pure g
      | none => throw "autograd: internal error (gradient array out of bounds)"
    if h : GradValue.shape g = GradValue.shape node.value then
      GradValue.check g node.value
      pure (some (GradValue.retag g node.value h))
    else
      throw "autograd: gradient array has wrong shape for node"
  pullback id node d := node.contributions id d
  retire acc _ := pure acc
  accumulate acc cs := cs.foldlM (fun acc2 (pid, pg) => addGradAll t acc2 pid pg) acc
  fail e := throw e

/-- One step of `backwardDenseFrom`, the `Sweep.step` of its store; `backwardDenseFromStep_eq`
spells it out. -/
def backwardDenseFromStep (t : Tape V) : Array V → Nat → Result (Array V) :=
  (denseFromSweep t).step t

/--
The step of `backwardDenseFrom` at a node. By convention `acc` has one entry per tape node, each of
its node's shape. The step checks the entry it reads and returns an error if it is missing or has
the wrong shape.
-/
theorem backwardDenseFromStep_eq (t : Tape V) (acc : Array V) (id : Nat) :
    backwardDenseFromStep t acc id = (do
      let node ← match t.getNode? id with
        | some n => pure n
        | none => throw "autograd: internal error (node missing)"
      if node.requiresGrad = false then
        pure acc
      else
        let dLdyAny ← match acc[id]? with
          | some g => pure g
          | none => throw "autograd: internal error (gradient array out of bounds)"
        if hshape : GradValue.shape dLdyAny = GradValue.shape node.value then
          GradValue.check dLdyAny node.value
          let dLdy := GradValue.retag dLdyAny node.value hshape
          let contribs ← node.contributions id dLdy
          contribs.foldlM (fun acc2 (pid, pg) => addGradAll (t := t) acc2 pid pg) acc
        else
          throw "autograd: gradient array has wrong shape for node") := by
  unfold backwardDenseFromStep Sweep.step
  dsimp only [denseFromSweep]
  cases t.getNode? id with
  | none => rfl
  | some node =>
    show (if node.requiresGrad = false then _ else _) = (if node.requiresGrad = false then _ else _)
    split
    · rfl
    · rcases acc[id]? with _ | g
      · rfl
      · show Bind.bind (m := Result) (if h : _ then _ else _) _ = (if h : _ then _ else _)
        split
        · cases GradValue.check g node.value with
          | error e => rfl
          | ok u => rfl
        · rfl

/--
Reverse-mode accumulation over the first `n` nodes in reverse order, the traversal of
`denseFromSweep`.

The recursion visits node ids `n-1, n-2, ..., 0`, so `n = t.nodes.size` traverses the entire tape.
-/
def backwardDenseFromLoop (t : Tape V) : Nat → Array V → Result (Array V) :=
  (denseFromSweep t).run t

/-- `backwardDenseFromLoop` over the first `n + 1` ids: one step, then the rest. -/
theorem backwardDenseFromLoop_succ (t : Tape V) (n : Nat) (acc : Array V) :
    backwardDenseFromLoop t (n + 1) acc = (do
      let acc' ← backwardDenseFromStep t acc n
      backwardDenseFromLoop t n acc') := rfl

/--
Reverse-mode accumulation from a dense gradient array `grads0` with one entry per node.

This runs the VJP of every node that needs a gradient (in reverse order) and keeps a gradient for
every node id. The eager runtime calls `backwardDenseAll` instead, and the two agree on
zero-preserving tapes over an `AddZeroClass` scalar
(`TorchLean.Tape.backwardDenseAll_eq_backwardDenseFrom`). On `Float` they can
differ, for example in the sign of a zero gradient.
-/
def backwardDenseFrom (t : Tape V) (grads0 : Array V) : Result (Array V) := do
  if grads0.size = t.nodes.size then
    backwardDenseFromLoop (t := t) t.nodes.size grads0
  else
    throw "autograd: initial dense gradient array has wrong length"

/--
Fill in the gradient of every node the sweep did not reach with a zero of the node's shape.
Reached nodes keep their computed gradient.
-/
def totalize [GradZero V] (t : Tape V) (grads : Array (Option V)) : Array V :=
  t.nodes.mapIdx fun id node =>
    match grads[id]? with
    | some (some grad) => grad
    | _ => GradZero.zerosLike node.value

/--
Reverse-mode accumulation that returns a gradient for every node id.

Propagation uses `backwardDense`, so VJP closures run only for nodes reached from `outId`, and
`totalize` then gives each unreached node a zero gradient. Running a disconnected VJP on a
synthetic zero cotangent at a singular forward value could manufacture `NaN` through expressions
such as `0 * (1 / 0)`, even though the mathematical gradient of the selected output with respect
to that node is zero.

Over an `AddZeroClass` scalar, on zero-preserving tapes (in particular the tape that
`GraphData.toTape` produces from the data `g.toData` of a proof-carrying `Tape.Graph` over a
commutative semiring) it returns exactly what `backwardDenseFrom` returns from the one-hot
seed array (`TorchLean.Tape.backwardDenseAll_eq_backwardDenseFrom`). On `Float` they can
differ, for example in the sign of a zero gradient.
-/
def backwardDenseAll [GradZero V] (t : Tape V) (outId : Nat) (seed : V) : Result (Array V) := do
  let reached ← backwardDense (t := t) outId seed
  pure (totalize t reached)

/--
`backwardDenseAll` in a monad `n` that `Result` lifts into, with the pullback of each node its
sweep visits run inside `wrap id node` (`Sweep.around`). The eager CPU session runs it in `IO`
with a profiler span around each pullback (`Session.backwardDenseAll`).
`backwardDenseAllAround_run'` says that work around the pullbacks that changes only a state of its
own leaves the result of `backwardDenseAll` unchanged.
-/
def backwardDenseAllAround [GradZero V] {n : Type → Type} [Monad n] [MonadLiftT Result n]
    (wrap : Nat → Node V → (Unit → n (Array (Nat × V))) → n (Array (Nat × V))) (t : Tape V)
    (outId : Nat) (seed : V) : n (Array V) := do
  let grads ← monadLift (seedDense t outId seed)
  let reached ← ((denseSweep t).lift.around wrap).run t t.nodes.size grads
  pure (totalize t reached)

/-- `backwardDenseAllAround` in a state `W`, with the state dropped, is `backwardDenseAll` when
`wrap` returns the result of each lifted pullback whatever the state it starts from
(`Sweep.run_around`), for every tape, output and seed, the error cases included. -/
theorem backwardDenseAllAround_run' [GradZero V] {W : Type}
    (wrap : Nat → Node V → (Unit → StateT W Result (Array (Nat × V))) →
      StateT W Result (Array (Nat × V)))
    (hwrap : ∀ id node (x : Result (Array (Nat × V))) w,
      Prod.fst <$> (wrap id node fun _ => monadLift x).run w = x)
    (t : Tape V) (outId : Nat) (seed : V) (w : W) :
    (backwardDenseAllAround wrap t outId seed).run' w = backwardDenseAll t outId seed := by
  unfold backwardDenseAllAround backwardDenseAll backwardDense
  cases seedDense t outId seed with
  | error e => rfl
  | ok grads =>
    have h := Sweep.run_around (denseSweep t) wrap hwrap t t.nodes.size grads w
    simp only [StateT.run'_eq] at h
    simp only [StateT.run'_eq, StateT.run_bind, StateT.run_monadLift, monadLift_self, map_bind,
      bind_assoc, pure_bind, StateT.run_pure, map_pure]
    change ((((denseSweep t).lift.around wrap).run t t.nodes.size grads).run w >>=
        fun r => pure (totalize t r.1)) =
      ((denseSweep t).run t t.nodes.size grads >>= fun reached => pure (totalize t reached))
    rw [← h, bind_map_left]

end Tape
end TorchLean
