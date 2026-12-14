/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.TypedGraph.Context
public import TorchLean.Tensor.SnocGraph

/-!
# Executable graph data

`NodeData` holds the forward, JVP, VJP and validation programs of one node, and `GraphData` is the
`SnocGraph` of such nodes over the input shapes `Γ`. Neither carries a derivative law. The
proof-carrying `LawfulNode` and `Graph` of `TorchLean.NN.Tape.Graph` pair them
with the local adjointness law. `NodeData.prepare` saves one execution of a node as a
`PreparedNode`, whose optional compact VJP is certified to compute the dense contribution.

## Main declarations

- `TorchLean.Tape.NodeData`, with `NodeData.prepare`, `NodeData.ofLocalCompact` and the
  addition node `NodeData.add`.
- `TorchLean.Tape.GraphData`, with the evaluator `GraphData.eval` (compiled through
  `GraphData.eval_eq_evalFast`), the JVP `GraphData.jvpCtx` (compiled through
  `GraphData.jvpCtx_eq_jvpCtxFast` to the one-pass `GraphData.evalJVP`) and the reverse pass
  `GraphData.backpropWith`, whose request selects the cotangents it keeps: those of the inputs
  (`GraphData.backpropCtx`, which stores none for the nodes) or of every value
  (`GraphData.backpropAllCtx`). `GraphData.map_backpropWith` relates two requests.
- `TorchLean.TensorPack.single` and `Contributions.single`: the pack and the
  contribution that are a tensor at one context entry and zero elsewhere.
-/

@[expose] public section

namespace TorchLean

namespace TensorPack
noncomputable section
open TorchLean.TensorPack (getIdx)
variable {α : Type} [Storage α]

/-- Sparse context with a single nonzero entry at `idx` (all other tensors are `0`). -/
def single [Zero α] {Γ : List Shape} {s : Shape} (idx : Idx Γ s)
    (v : Tensor α s) :
    TensorPack α Γ :=
  match Γ, idx with
  | [], ⟨i, _h⟩ =>
      match i with
      | ⟨val, isLt⟩ => False.elim ((Nat.not_lt_zero val) isLt)
  | s0 :: Γtail, ⟨i, h⟩ =>
      match i with
      | ⟨0, _⟩ =>
          .cons (Tensor.castShape v h.symm) (TensorPack.fill (0 : α) (ss := Γtail))
      | ⟨Nat.succ j, hj⟩ =>
          let iTail : Fin Γtail.length := ⟨j, Nat.lt_of_succ_lt_succ hj⟩
          let hTail : Γtail.get iTail = s := by
            simpa using h
          .cons (Tensor.full s0 (0 : α)) (single (Γ := Γtail) (s := s) ⟨iTail, hTail⟩ v)

end
end TensorPack

namespace Tape
open TorchLean.Tensor
noncomputable section
open TensorPack (getIdx)

namespace Contributions

/-- A single-parent dense VJP agrees with one exception to the uniform zero reader. -/
theorem lookup_single {α : Type} [Storage α] [Zero α]
    {Γ : List Shape} {shape : Shape} (idx : Idx Γ shape) (value : Tensor α shape) :
    TensorLookup.ofPack (TensorPack.single idx value) =
      (TensorLookup.fill 0).set idx value := by
  apply TensorLookup.ext
  funext otherShape other
  obtain ⟨i, rfl⟩ := idx
  obtain ⟨j, rfl⟩ := other
  induction Γ with
  | nil => exact Fin.elim0 i
  | cons head shapes ih =>
      obtain ⟨i, hi⟩ := i
      obtain ⟨j, hj⟩ := j
      cases i with
      | zero =>
          cases j with
          | zero => rfl
          | succ j =>
              have zero := congrArg (fun (lookup : TensorLookup α shapes) =>
                lookup.read ⟨⟨j, Nat.lt_of_succ_lt_succ hj⟩, rfl⟩)
                (TensorLookup.ofPack_fill (α := α) (shapes := shapes) 0)
              simpa [TensorLookup.ofPack, TensorPack.single, getIdx, TensorLookup.set,
                TensorLookup.fill] using zero
      | succ i =>
          cases j with
          | zero => rfl
          | succ j =>
              simpa [TensorLookup.ofPack, TensorPack.single, getIdx, TensorLookup.set,
                TensorLookup.fill] using ih ⟨i, Nat.lt_of_succ_lt_succ hi⟩ value
                  ⟨j, Nat.lt_of_succ_lt_succ hj⟩

/-- One parent contribution, including the original zero entries at every other position. -/
def single {α : Type} [Storage α] [Zero α]
    {Γ : List Shape} {s : Shape} (idx : Idx Γ s) (value : Tensor α s) :
    Contributions α Γ :=
  { lookup := (TensorLookup.fill 0).set idx value
    uniform := 0
    support := [⟨s, idx⟩]
    outside := by
      intro otherShape other absent
      rw [TensorLookup.read_set_other _ _ _ _ (absent ⟨s, idx⟩ (by simp))]
      rfl }

/-- The dense pack of `single idx value` is `TensorPack.single idx value`. -/
theorem dense_single {α : Type} [Storage α] [Zero α]
    {Γ : List Shape} {s : Shape} (idx : Idx Γ s) (value : Tensor α s) :
    (single idx value).dense () = TensorPack.single idx value :=
  dense_eq_of_lookup (lookup_single idx value).symm

end Contributions

/-- The original programs of a node after saving its inputs for one execution. -/
structure PreparedPrograms (α : Type) [Storage α] (Γ : List Shape) (τ : Shape) where
  /-- Compute the primal tensor after domain validation has succeeded. -/
  value : Unit → Tensor α τ
  /-- The stored VJP with its primal inputs already captured. -/
  vjp : Tensor α τ → TensorPack α Γ
  /-- Domain validation performed before recording the node. -/
  validate : Unit → Except String Unit

/-- The reverse program of a prepared node: a dense VJP, or a compact VJP whose dense contribution
(`Contributions.dense`) is the VJP. -/
inductive PreparedBackward (α : Type) [Storage α] (Γ : List Shape) (τ : Shape) where
  /-- A dense VJP. -/
  | dense (vjp : Tensor α τ → TensorPack α Γ)
  /-- A compact VJP, which describes each contribution as a uniform tensor with exceptions. -/
  | compact (run : Tensor α τ → Contributions α Γ)

/-- Saved node programs with a dense or a certified compact backward implementation. A compact node
stores no dense program: its VJP (`PreparedNode.vjp`) is the dense pack of the contribution, built
only when it is read. -/
structure PreparedNode (α : Type) [Storage α] (Γ : List Shape) (τ : Shape) where
  /-- Compute the primal tensor after domain validation has succeeded. -/
  value : Unit → Tensor α τ
  /-- Domain validation performed before recording the node. -/
  validate : Unit → Except String Unit
  /-- The stored reverse program, with its primal inputs already captured. -/
  backward : PreparedBackward α Γ τ

namespace PreparedNode

variable {α : Type} [Storage α] {Γ : List Shape} {τ : Shape}

/-- The stored VJP: the dense VJP, or the dense pack of the compact VJP's contribution. -/
def vjp (node : PreparedNode α Γ τ) : Tensor α τ → TensorPack α Γ :=
  match node.backward with
  | .dense vjp => vjp
  | .compact run => fun seed => (run seed).dense ()

/-- The value, VJP and validation of a prepared node. -/
def toPreparedPrograms (node : PreparedNode α Γ τ) : PreparedPrograms α Γ τ :=
  { value := node.value, vjp := node.vjp, validate := node.validate }

/-- The compact VJP, which preserves the complete dense contribution at every parent position, or
`none` for a dense node. -/
def compact? (node : PreparedNode α Γ τ) :
    Option {run : Tensor α τ → Contributions α Γ // ∀ seed, (run seed).dense () = node.vjp seed} :=
  match h : node.backward with
  | .compact run => some ⟨run, fun _ => by simp only [vjp, h]⟩
  | .dense _ => none

end PreparedNode

/--
Executable node payload (no derivative-correctness proof).

`Δ` is an extra non-differentiable environment threaded through evaluation (e.g. parameters,
auxiliary data). The VJP returns gradients only for the differentiable context `Γ`.
-/
structure NodeData (α : Type) [Storage α]
    (Δ : Type) (Γ : List Shape) (τ : Shape) where
  /-- Evaluate the node from the current differentiable context and auxiliary data. -/
  forward : TensorPack α Γ → Δ → Tensor α τ
  /-- Propagate one tangent context through the node. -/
  jvp : TensorPack α Γ → TensorPack α Γ → Δ → Tensor α τ
  /-- Pull an output cotangent back to the node's differentiable input context. -/
  vjp : TensorPack α Γ → Δ → Tensor α τ → TensorPack α Γ
  /-- Optional runtime precondition, enforced by checked execution before evaluating this node. -/
  validate : TensorPack α Γ → Δ → Except String Unit := fun _ _ => .ok ()
  /--
  An optional preparation program that saves only the node's own inputs. Its certificate
  preserves the complete dense VJP, including zero entries and the order of scalar operations.
  -/
  prepare? : Option {prepare : TensorLookup α Γ → Δ → PreparedNode α Γ τ //
    ∀ ctx d, (prepare (TensorLookup.ofPack ctx) d).toPreparedPrograms =
      { value := fun _ => forward ctx d, vjp := vjp ctx d,
        validate := fun _ => validate ctx d }} := none

namespace NodeData

/-- A node from local scalar programs with a compact VJP. Its `vjp` evaluates the dense program,
built along the context it receives, and its `prepare?` keeps the compact VJP as its backward
program. -/
def ofLocalCompact {α Δ P : Type} [Storage α] {Γ : List Shape} {τ : Shape}
    (capture : TensorLookup α Γ → P)
    (forward : P → Δ → Tensor α τ)
    (jvp : P → P → Δ → Tensor α τ)
    (vjp : P → Δ → Tensor α τ → Contributions α Γ)
    (validate : P → Δ → Except String Unit := fun _ _ => .ok ()) :
    NodeData α Δ Γ τ :=
  { forward := fun ctx d => forward (capture (TensorLookup.ofPack ctx)) d
    jvp := fun ctx dctx d =>
      jvp (capture (TensorLookup.ofPack ctx)) (capture (TensorLookup.ofPack dctx)) d
    vjp := fun ctx d seed =>
      (vjp (capture (TensorLookup.ofPack ctx)) d seed).lookup.toPackAlong ctx
    validate := fun ctx d => validate (capture (TensorLookup.ofPack ctx)) d
    prepare? := some ⟨fun lookup d =>
      let saved := capture lookup
      { value := fun _ => forward saved d
        validate := fun _ => validate saved d
        backward := .compact (vjp saved d) },
      fun ctx _ => by
        simp only [PreparedNode.toPreparedPrograms, PreparedNode.vjp, Contributions.dense,
          TensorLookup.toPackAlong_eq]⟩ }

/-- Prepare a node from array storage, using the pack adapter for arbitrary custom closures.
Inlined, so compiled code converts the context to a pack only for a node without `prepare?`. -/
@[inline] def prepare {α Δ : Type} [Storage α] {Γ : List Shape} {τ : Shape}
    (node : NodeData α Δ Γ τ) (ctx : TensorContext α Γ) (data : Δ) :
    PreparedNode α Γ τ :=
  match node.prepare? with
  | some implementation => implementation.val ctx.lookup data
  | none =>
      let inputs := ctx.toPack
      { value := fun _ => node.forward inputs data
        validate := fun _ => node.validate inputs data
        backward := .dense (node.vjp inputs data) }

/-- Preparation preserves the original forward, validation, and dense backward programs. -/
@[simp] theorem prepare_ofPack {α Δ : Type} [Storage α]
    {Γ : List Shape} {τ : Shape} (node : NodeData α Δ Γ τ)
    (ctx : TensorPack α Γ) (data : Δ) :
    (node.prepare (TensorContext.ofPack ctx) data).toPreparedPrograms =
      { value := fun _ => node.forward ctx data, vjp := node.vjp ctx data,
        validate := fun _ => node.validate ctx data } := by
  unfold prepare
  split
  next implementation h =>
    rw [TensorContext.lookup_ofPack]
    exact implementation.property ctx data
  next h =>
    simp only [TensorContext.toPack_ofPack, PreparedNode.toPreparedPrograms, PreparedNode.vjp]

/-- The prepared value of a node on the context of a pack is its `forward` on the pack. -/
theorem prepare_value_ofPack {α Δ : Type} [Storage α]
    {Γ : List Shape} {τ : Shape} (node : NodeData α Δ Γ τ)
    (ctx : TensorPack α Γ) (data : Δ) :
    (node.prepare (TensorContext.ofPack ctx) data).value = fun _ => node.forward ctx data :=
  congrArg PreparedPrograms.value (prepare_ofPack node ctx data)

/-- The prepared VJP of a node on the context of a pack is its `vjp` on the pack. -/
theorem prepare_vjp_ofPack {α Δ : Type} [Storage α]
    {Γ : List Shape} {τ : Shape} (node : NodeData α Δ Γ τ)
    (ctx : TensorPack α Γ) (data : Δ) :
    (node.prepare (TensorContext.ofPack ctx) data).vjp = node.vjp ctx data :=
  congrArg PreparedPrograms.vjp (prepare_ofPack node ctx data)

/-- The prepared validation of a node on the context of a pack is its `validate` on the pack. -/
theorem prepare_validate_ofPack {α Δ : Type} [Storage α]
    {Γ : List Shape} {τ : Shape} (node : NodeData α Δ Γ τ)
    (ctx : TensorPack α Γ) (data : Δ) :
    (node.prepare (TensorContext.ofPack ctx) data).validate = fun _ => node.validate ctx data :=
  congrArg PreparedPrograms.validate (prepare_ofPack node ctx data)

/-- Executable binary add node (two parents of the same shape). -/
def add {α : Type} {Δ : Type} [Storage α] [Zero α] [Add α]
    {Γ : List Shape} {s : Shape}
    (a b : Idx Γ s) : NodeData α Δ Γ s :=
  { forward := fun ctx _d => (getIdx (xs := ctx) a + getIdx (xs := ctx) b)
    jvp := fun _ctx dctx _d => getIdx (xs := dctx) a + getIdx (xs := dctx) b
    vjp := fun _ctx _d δ =>
      TensorPack.add (α := α) (ss := Γ)
        (TensorPack.single (α := α) (Γ := Γ) a δ)
        (TensorPack.single (α := α) (Γ := Γ) b δ) }

end NodeData

/-- Executable-only graph: the `SnocGraph` of `NodeData`. -/
abbrev GraphData (α : Type) [Storage α] (Δ : Type) (Γ : List Shape) : SnocList Shape → Type :=
  SnocGraph (NodeData α Δ) Γ

namespace GraphData

universe u

variable {α : Type} [Storage α]
variable {Δ : Type}
variable {Γ : List Shape}

/-- A graph with no computed nodes, whose context consists only of the inputs `Γ`. Typed as a
`GraphData`, so that `.nil` patterns and terms keep the `GraphData` operations. -/
@[match_pattern] abbrev nil : GraphData α Δ Γ .nil := SnocGraph.nil

/-- Append one node whose inputs may use the original values and those computed before it. -/
@[match_pattern] abbrev snoc {ss : SnocList Shape} {τ : Shape} (g : GraphData α Δ Γ ss)
    (node : NodeData α Δ (Γ ++ ss) τ) : GraphData α Δ Γ (ss.snoc τ) :=
  SnocGraph.snoc g node

/-- Induction on a `GraphData`, whose cases bind `GraphData`s rather than `SnocGraph`s. -/
@[elab_as_elim, induction_eliminator]
protected def induction {motive : (ss : SnocList Shape) → GraphData α Δ Γ ss → Sort u}
    (nil : motive .nil .nil)
    (snoc : {ss : SnocList Shape} → {τ : Shape} → (g : GraphData α Δ Γ ss) →
      (node : NodeData α Δ (Γ ++ ss) τ) → motive ss g → motive (ss.snoc τ) (.snoc g node)) :
    {ss : SnocList Shape} → (g : GraphData α Δ Γ ss) → motive ss g
  | _, .nil => nil
  | _, .snoc g node => snoc g node (GraphData.induction nil snoc g)

/-- Evaluate a `GraphData` on an input context `x`, producing the full context `Γ ++ ss`. -/
def eval {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (x : TensorPack α Γ) (d : Δ) :
    TensorPack α (Γ ++ ss) :=
  match g with
  | .nil => Pack.cast (h := (List.append_nil Γ).symm) x
  | .snoc (ss := ss) (τ := τ) g node =>
      let ctx := eval (ss := ss) g x d
      let y := node.forward ctx d
      Pack.cast (h := SnocList.append_toList_snoc Γ ss τ)
        (Pack.snoc (ss := Γ ++ ss) (τ := τ) ctx y)

/-- Evaluate using indexed storage and save only each node's local input tensors. -/
def evalArray {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (x : TensorPack α Γ)
    (d : Δ) : TensorContext α (Γ ++ ss) :=
  match g with
  | .nil => TensorContext.cast (List.append_nil Γ).symm (TensorContext.ofPack x)
  | .snoc (ss := ss) (τ := τ) previous node =>
      let context := evalArray previous x d
      let prepared := node.prepare context d
      TensorContext.cast (SnocList.append_toList_snoc Γ ss τ) (context.push (prepared.value ()))

/-- Indexed forward execution computes the original full typed context. -/
theorem evalArray_eq {ss : SnocList Shape} (g : GraphData α Δ Γ ss)
    (x : TensorPack α Γ) (d : Δ) :
    evalArray g x d = TensorContext.ofPack (g.eval x d) := by
  induction g with
  | nil => simp only [evalArray, eval, TensorContext.cast_ofPack]
  | snoc previous node ih =>
      simp only [evalArray, eval, ih, NodeData.prepare_value_ofPack,
        TensorContext.push_ofPack, TensorContext.cast_ofPack]

/-- Public typed forward result, decoded once after array execution. -/
def evalFast {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (x : TensorPack α Γ)
    (d : Δ) : TensorPack α (Γ ++ ss) :=
  (evalArray g x d).toPack

/-- Compile the public evaluator to the proved array execution path. -/
@[csimp] theorem eval_eq_evalFast : @eval = @evalFast := by
  funext α storage Δ Γ ss graph inputs data
  simp only [evalFast, evalArray_eq, TensorContext.toPack_ofPack]

/-- Compute the JVP of `eval`, producing a tangent context of shape `Γ ++ ss`. -/
def jvpCtx {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (x : TensorPack α Γ)
    (dx : TensorPack α Γ) (d : Δ) :
    TensorPack α (Γ ++ ss) :=
  match g with
  | .nil => Pack.cast (h := (List.append_nil Γ).symm) dx
  | .snoc (ss := ss) (τ := τ) g node =>
      let ctx := eval (ss := ss) g x d
      let dctx := jvpCtx (ss := ss) g x dx d
      let dy := node.jvp ctx dctx d
      Pack.cast (h := SnocList.append_toList_snoc Γ ss τ)
        (Pack.snoc (ss := Γ ++ ss) (τ := τ) dctx dy)

/-- Evaluate the primal and tangent contexts together, in one pass over the nodes. -/
def evalJVP {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (x dx : TensorPack α Γ) (d : Δ) :
    TensorPack α (Γ ++ ss) × TensorPack α (Γ ++ ss) :=
  match g with
  | .nil => (Pack.cast (h := (List.append_nil Γ).symm) x,
      Pack.cast (h := (List.append_nil Γ).symm) dx)
  | .snoc (ss := ss) (τ := τ) g node =>
      let (ctx, dctx) := evalJVP (ss := ss) g x dx d
      (Pack.cast (h := SnocList.append_toList_snoc Γ ss τ)
          (Pack.snoc (ss := Γ ++ ss) (τ := τ) ctx (node.forward ctx d)),
        Pack.cast (h := SnocList.append_toList_snoc Γ ss τ)
          (Pack.snoc (ss := Γ ++ ss) (τ := τ) dctx (node.jvp ctx dctx d)))

/-- The one-pass evaluation returns `eval` and `jvpCtx`. -/
theorem evalJVP_eq {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (x dx : TensorPack α Γ)
    (d : Δ) : g.evalJVP x dx d = (g.eval x d, g.jvpCtx x dx d) := by
  induction g with
  | nil => rfl
  | snoc previous node ih => simp only [evalJVP, ih, eval, jvpCtx]

/-- `jvpCtx` read from the one-pass evaluation, which does not re-evaluate the prefix at every
node. -/
def jvpCtxFast {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (x dx : TensorPack α Γ) (d : Δ) :
    TensorPack α (Γ ++ ss) :=
  (g.evalJVP x dx d).2

/-- Compile the JVP to the one-pass evaluation. -/
@[csimp] theorem jvpCtx_eq_jvpCtxFast : @jvpCtx = @jvpCtxFast := by
  funext α storage Δ Γ ss graph inputs tangents data
  simp only [jvpCtxFast, evalJVP_eq]

/--
Reverse-mode accumulation on contexts for the request `Out`, given a seed cotangent for `Γ ++ ss`:
peel off the last node, apply its VJP to that node's cotangent, add the result into the previous
seed and recurse. `keep` records the cotangent of each node on the way back, and `finish` reads
the request off the seed that remains on the inputs. Only `[Add α]` is needed.
-/
def backpropWith [Add α] (Out : SnocList Shape → Type) (finish : TensorPack α (Γ ++ []) → Out .nil)
    (keep : ∀ {ss : SnocList Shape} {τ : Shape}, Out ss → Tensor α τ → Out (ss.snoc τ))
    {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (x : TensorPack α Γ) (d : Δ)
    (seed : TensorPack α (Γ ++ ss)) : Out ss :=
  match g with
  | .nil => finish seed
  | .snoc (ss := ss) (τ := τ) g node =>
      let seed' : TensorPack α ((Γ ++ ss) ++ [τ]) :=
        Pack.cast (h := (SnocList.append_toList_snoc Γ ss τ).symm) seed
      let seedPrev : TensorPack α (Γ ++ ss) :=
        (Pack.unsnoc (ss := Γ ++ ss) (τ := τ) seed').1
      let seedOut : Tensor α τ :=
        (Pack.unsnoc (ss := Γ ++ ss) (τ := τ) seed').2
      let ctx := eval (ss := ss) g x d
      let contrib := node.vjp ctx d seedOut
      let seedPrev' := TensorPack.add (α := α) (ss := Γ ++ ss) seedPrev contrib
      keep (backpropWith Out finish keep g x d seedPrev') seedOut

/-- A map from the request `Out` to the request `Out'` that carries `finish` to `finish'` and
`keep` to `keep'` carries the reverse pass for `Out` to the reverse pass for `Out'`. -/
theorem map_backpropWith [Add α] {Out Out' : SnocList Shape → Type}
    {finish : TensorPack α (Γ ++ []) → Out .nil} {finish' : TensorPack α (Γ ++ []) → Out' .nil}
    {keep : ∀ {ss : SnocList Shape} {τ : Shape}, Out ss → Tensor α τ → Out (ss.snoc τ)}
    {keep' : ∀ {ss : SnocList Shape} {τ : Shape}, Out' ss → Tensor α τ → Out' (ss.snoc τ)}
    (f : ∀ {ss : SnocList Shape}, Out ss → Out' ss) (hfinish : ∀ seed, f (finish seed)
      = finish' seed)
    (hkeep : ∀ {ss : SnocList Shape} {τ : Shape} (grads : Out ss) (seedOut : Tensor α τ),
      f (keep grads seedOut) = keep' (f grads) seedOut)
    {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (x : TensorPack α Γ) (d : Δ)
    (seed : TensorPack α (Γ ++ ss)) :
    f (backpropWith Out finish keep g x d seed) = backpropWith Out' finish' keep' g x d seed := by
  induction g with
  | nil => exact hfinish seed
  | snoc g node ih => simp only [backpropWith, hkeep, ih]

/-- The reverse pass that keeps the cotangents of the inputs alone (VJP), given a seed cotangent
for `Γ ++ ss`. It records nothing for the nodes. -/
def backpropCtx [Add α] {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (x : TensorPack α Γ)
    (d : Δ) (seed : TensorPack α (Γ ++ ss)) : TensorPack α Γ :=
  backpropWith (fun _ => TensorPack α Γ) (Pack.cast (h := List.append_nil Γ))
    (fun grads _ => grads) g x d seed

/-- `backpropCtx` on the graph with no nodes casts the seed to the inputs. -/
theorem backpropCtx_nil [Add α] (x : TensorPack α Γ) (d : Δ) (seed : TensorPack α (Γ ++ [])) :
    (nil : GraphData α Δ Γ .nil).backpropCtx x d seed = Pack.cast (h := List.append_nil Γ) seed :=
  rfl

/-- `backpropCtx` through a last node adds the node's VJP at its cotangent into the seed of the
values before it. -/
theorem backpropCtx_snoc [Add α] {ss : SnocList Shape} {τ : Shape} (g : GraphData α Δ Γ ss)
    (node : NodeData α Δ (Γ ++ ss) τ) (x : TensorPack α Γ) (d : Δ)
    (seed : TensorPack α (Γ ++ (ss.snoc τ))) :
    (g.snoc node).backpropCtx x d seed =
      let seed' : TensorPack α ((Γ ++ ss) ++ [τ]) :=
        Pack.cast (h := (SnocList.append_toList_snoc Γ ss τ).symm) seed
      let seedPrev : TensorPack α (Γ ++ ss) :=
        (Pack.unsnoc (ss := Γ ++ ss) (τ := τ) seed').1
      let seedOut : Tensor α τ :=
        (Pack.unsnoc (ss := Γ ++ ss) (τ := τ) seed').2
      let ctx := eval (ss := ss) g x d
      let contrib := node.vjp ctx d seedOut
      let seedPrev' := TensorPack.add (α := α) (ss := Γ ++ ss) seedPrev contrib
      g.backpropCtx x d seedPrev' :=
  rfl

/-- `backpropCtx` over a saved forward context `ctx` of `Γ ++ ss`: each node reads its context by
dropping its value from `ctx`, instead of evaluating the prefix of the graph again. -/
def backpropCtxSaved [Add α] {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (d : Δ)
    (ctx seed : TensorPack α (Γ ++ ss)) : TensorPack α Γ :=
  match g with
  | .nil => Pack.cast (h := List.append_nil Γ) seed
  | .snoc (ss := ss) (τ := τ) g node =>
      let ctxPrev := (Pack.unsnoc (Pack.cast (h :=
        (SnocList.append_toList_snoc Γ ss τ).symm) ctx)).1
      let seed' := Pack.cast (h := (SnocList.append_toList_snoc Γ ss τ).symm) seed
      backpropCtxSaved g d ctxPrev
        (TensorPack.add (Pack.unsnoc seed').1 (node.vjp ctxPrev d (Pack.unsnoc seed').2))

/-- Over the context that `eval` computes, `backpropCtxSaved` is `backpropCtx`. -/
theorem backpropCtxSaved_eval [Add α] {ss : SnocList Shape} (g : GraphData α Δ Γ ss)
    (x : TensorPack α Γ) (d : Δ) (seed : TensorPack α (Γ ++ ss)) :
    g.backpropCtxSaved d (g.eval x d) seed = g.backpropCtx x d seed := by
  induction g with
  | nil => rfl
  | snoc g node ih =>
      simp only [backpropCtxSaved, backpropCtx_snoc, eval, Pack.cast_symm, Pack.unsnoc_snoc, ih]

/-- `backpropCtx` over one forward evaluation, which does not re-evaluate the prefix at every
node. -/
def backpropCtxFast [Add α] {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (x : TensorPack α Γ)
    (d : Δ) (seed : TensorPack α (Γ ++ ss)) : TensorPack α Γ :=
  g.backpropCtxSaved d (g.eval x d) seed

/-- Compile the reverse pass to the one forward evaluation. -/
@[csimp] theorem backpropCtx_eq_backpropCtxFast : @backpropCtx = @backpropCtxFast := by
  funext α storage Δ Γ add ss graph inputs data seed
  simp only [backpropCtxFast, backpropCtxSaved_eval]

end GraphData

end

/-!
### Full backpropagation (dense) for proofs and runtime

The runtime engine computes a *dense* gradient array, accumulating cotangents for every node in the
tape (inputs and intermediates). `GraphData.backpropAllCtx` is the same pass on graph data, and the
theorems under `TorchLean/NN/Tape/Lowering/` prove that the runtime loop on a lowered
tape agrees with it.
-/

namespace GraphData

/--
"Full" backpropagation for `GraphData`: gradients for every value in `Γ ++ ss`, including inputs.
It is the reverse pass `backpropWith` that records the cotangent of every node after the
gradients of the values before it.
-/
def backpropAllCtx {α : Type} {Δ : Type} [Storage α] [Add α]
    {Γ : List Shape} {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (x : TensorPack α Γ)
    (d : Δ) (seed : TensorPack α (Γ ++ ss)) :
    TensorPack α (Γ ++ ss) :=
  backpropWith (fun ss => TensorPack α (Γ ++ ss)) id
    (fun {ss τ} gradsPrev seedOut => Pack.cast (h := SnocList.append_toList_snoc Γ ss τ)
      (Pack.snoc (ss := Γ ++ ss) (τ := τ) gradsPrev seedOut))
    g x d seed

/-- `backpropAllCtx` on the graph with no nodes returns the seed. -/
theorem backpropAllCtx_nil {α : Type} {Δ : Type} [Storage α] [Add α] {Γ : List Shape}
    (x : TensorPack α Γ) (d : Δ) (seed : TensorPack α (Γ ++ [])) :
    (nil : GraphData α Δ Γ .nil).backpropAllCtx x d seed = seed :=
  rfl

/-- `backpropAllCtx` through a last node adds the node's VJP at its cotangent into the seed of the
values before it and appends that cotangent to their gradients. -/
theorem backpropAllCtx_snoc {α : Type} {Δ : Type} [Storage α] [Add α] {Γ : List Shape}
    {ss : SnocList Shape} {τ : Shape} (g : GraphData α Δ Γ ss) (node : NodeData α Δ (Γ ++ ss) τ)
    (x : TensorPack α Γ) (d : Δ) (seed : TensorPack α (Γ ++ (ss.snoc τ))) :
    (g.snoc node).backpropAllCtx x d seed =
      let assoc : (Γ ++ ss) ++ [τ] = Γ ++ (ss.snoc τ) := SnocList.append_toList_snoc Γ ss τ
      let seed' : TensorPack α ((Γ ++ ss) ++ [τ]) :=
        Pack.cast (h := assoc.symm) seed
      let seedPrev : TensorPack α (Γ ++ ss) :=
        (Pack.unsnoc (ss := Γ ++ ss) (τ := τ) seed').1
      let seedOut : Tensor α τ :=
        (Pack.unsnoc (ss := Γ ++ ss) (τ := τ) seed').2
      let ctx := GraphData.eval (α := α) (Δ := Δ) (Γ := Γ) (ss := ss) g x d
      let contrib := node.vjp ctx d seedOut
      let seedPrev' := TensorPack.add (α := α) (ss := Γ ++ ss) seedPrev contrib
      let gradsPrev := g.backpropAllCtx x d seedPrev'
      Pack.cast (h := assoc) (Pack.snoc (ss := Γ ++ ss) (τ := τ) gradsPrev seedOut) :=
  rfl

/-- `backpropAllCtx` over a saved forward context `ctx` of `Γ ++ ss`, as `backpropCtxSaved` is for
`backpropCtx`. -/
def backpropAllCtxSaved {α : Type} {Δ : Type} [Storage α] [Add α]
    {Γ : List Shape} {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (d : Δ)
    (ctx seed : TensorPack α (Γ ++ ss)) : TensorPack α (Γ ++ ss) :=
  match g with
  | .nil => seed
  | .snoc (ss := ssPrev) (τ := τ) g node =>
      let ctxPrev := (Pack.unsnoc (Pack.cast (h :=
        (SnocList.append_toList_snoc Γ ssPrev τ).symm) ctx)).1
      let seed' := Pack.cast (h := (SnocList.append_toList_snoc Γ ssPrev τ).symm) seed
      Pack.cast (h := SnocList.append_toList_snoc Γ ssPrev τ)
        (Pack.snoc
          (backpropAllCtxSaved g d ctxPrev
            (TensorPack.add (Pack.unsnoc seed').1 (node.vjp ctxPrev d (Pack.unsnoc seed').2)))
          (Pack.unsnoc seed').2)

/-- Over the context that `eval` computes, `backpropAllCtxSaved` is `backpropAllCtx`. -/
theorem backpropAllCtxSaved_eval {α : Type} {Δ : Type} [Storage α] [Add α]
    {Γ : List Shape} {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (x : TensorPack α Γ) (d : Δ)
    (seed : TensorPack α (Γ ++ ss)) :
    g.backpropAllCtxSaved d (g.eval x d) seed = g.backpropAllCtx x d seed := by
  induction g with
  | nil => rfl
  | snoc g node ih =>
      simp only [backpropAllCtxSaved, backpropAllCtx_snoc, eval, Pack.cast_symm, Pack.unsnoc_snoc,
        ih]

/-- `backpropAllCtx` over one forward evaluation. -/
def backpropAllCtxFast {α : Type} {Δ : Type} [Storage α] [Add α]
    {Γ : List Shape} {ss : SnocList Shape} (g : GraphData α Δ Γ ss) (x : TensorPack α Γ)
    (d : Δ) (seed : TensorPack α (Γ ++ ss)) : TensorPack α (Γ ++ ss) :=
  g.backpropAllCtxSaved d (g.eval x d) seed

/-- Compile the dense reverse pass to the one forward evaluation. -/
@[csimp] theorem backpropAllCtx_eq_backpropAllCtxFast :
    @backpropAllCtx = @backpropAllCtxFast := by
  funext α Δ storage add Γ ss graph inputs data seed
  simp only [backpropAllCtxFast, backpropAllCtxSaved_eval]

end GraphData

end Tape
end TorchLean
