/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Table
meta import Lean.Elab.Tactic.Basic

/-!
# The templates of the op table at every shape

The op table (`TorchLean.IR.opTable`) writes the steps of each pointwise form at the shape `[]` as
templates (`TorchLean.IR.Pointwise.Template.ofRecord`), and a Python capture sets their operand
shape to the shape of the node it lowers (`Template.instantiate`). `Entry.form?_records` proves
that this gives the records of the entry's form at that shape: at every shape, of every rank and
with empty extents, for every entry, every operand type and every result type. So no field of a
step is a literal `.shape []` that the template would move.

`entries_moves` reduces the encoding of every entry's operators at a variable shape, at each
element type, which the kernel checks in about 50 s, so the proof is apart from
`TorchLean.NN.IR.Table` and its importers do not wait for it.
-/

@[expose] public section

namespace TorchLean.IR.Pointwise

/-- The record of the operator `o` at the shape `[]`, read as a template and set at `s`. -/
abbrev moved (s : Shape) (o : Operator) : Op.Wire :=
  (Template.ofRecord (Op.encode o)).instantiate s

/-- The records of the steps of a fragment, with their arguments. -/
def Fragment.records (f : Fragment) : List (Op.Wire × List Arg) :=
  f.map fun (o, args) => (Op.encode o, args)

/-- The records of the steps of a fragment at `[]`, read as templates and set at `s`, with their
arguments. -/
def Fragment.recordsAt (s : Shape) (f : Fragment) : List (Op.Wire × List Arg) :=
  f.map fun (o, args) => (moved s o, args)

/-- At the shape `s`, each part of the entry `op` has the records of its part at `[]` set at `s`. -/
structure Entry.Moves (s : Shape) (op : Entry) : Prop where
  /-- The operator of `atDType` at every element type. -/
  atDType : ∀ d, (op.atDType d s).map Op.encode = (op.atDType d []).map (moved s)
  /-- The operator of `atBool`. -/
  atBool : (op.atBool s).map Op.encode = (op.atBool []).map (moved s)
  /-- The operator of `atBool` at every element (`Op.atElement`). -/
  atBoolAt : ∀ e, ((op.atBool s).bind (Op.atElement e)).map Op.encode =
    ((op.atBool []).bind (Op.atElement e)).map (moved s)
  /-- The fragment of `atScalar`. -/
  atScalar : (op.atScalar s).map Fragment.records = (op.atScalar []).map (Fragment.recordsAt s)
  /-- The fragment of `atScalar` without its final cast to the scalar (`Fragment.boolean?`). -/
  boolean : ((op.atScalar s).bind Fragment.boolean?).map Fragment.records =
    ((op.atScalar []).bind Fragment.boolean?).map (Fragment.recordsAt s)
  /-- That fragment at every element (`fragmentAt`). -/
  booleanAt : ∀ e, (((op.atScalar s).bind Fragment.boolean?).bind (fragmentAt e)).map
      Fragment.records =
    (((op.atScalar []).bind Fragment.boolean?).bind (fragmentAt e)).map (Fragment.recordsAt s)
  /-- The fragment of `atInteger` at every element. -/
  atInteger : ∀ e, ((op.atInteger s).bind (fragmentAt e)).map Fragment.records =
    ((op.atInteger []).bind (fragmentAt e)).map (Fragment.recordsAt s)

/-- `Option.map` equations of two options, read as both `none` or both `some`. -/
private theorem map_eq_map {β γ δ : Type} {f : β → δ} {g : γ → δ} {x : Option β} {y : Option γ}
    (h : x.map f = y.map g) :
    (x = none ∧ y = none) ∨ ∃ a b, x = some a ∧ y = some b ∧ f a = g b := by
  cases x <;> cases y <;> simp_all

/-- Two options of operators whose records agree give single-step forms whose records agree. -/
private theorem map_single {s : Shape} {x y : Option Operator} (args : List Arg) (c : DType)
    (h : x.map Op.encode = y.map (moved s)) :
    (x.map fun o => ([(o, args)], c)).map (fun (f, e) => (Fragment.records f, e)) =
      (y.map fun o => ([(o, args)], c)).map fun (f, e) => (Fragment.recordsAt s f, e) := by
  cases x <;> cases y <;> simp_all [Fragment.records, Fragment.recordsAt]

/-- Two options of fragments whose records agree give forms whose records agree. -/
private theorem map_pair {s : Shape} {x y : Option Fragment} (c : DType)
    (h : x.map Fragment.records = y.map (Fragment.recordsAt s)) :
    (x.map (·, c)).map (fun (f, e) => (Fragment.records f, e)) =
      (y.map (·, c)).map fun (f, e) => (Fragment.recordsAt s f, e) := by
  cases x <;> cases y <;> simp_all

/-- An entry whose parts move to the shape `s` has at `s` the records of its forms at `[]`, each
read as a template and set at `s`. -/
theorem Entry.form?_records_of {s : Shape} {op : Entry} (h : op.Moves s) (operand d : DType) :
    (op.form? operand d s).map (fun (f, e) => (f.records, e)) =
      (op.form? operand d []).map fun (f, e) => (f.recordsAt s, e) := by
  unfold Entry.form?
  rcases map_eq_map (h.atDType d) with ⟨hs, h0⟩ | ⟨a, b, hs, h0, hab⟩
  swap
  · simp [hs, h0, Fragment.records, Fragment.recordsAt, hab]
  simp only [hs, h0]
  by_cases hb : operand = .bool
  · simp only [hb, ↓reduceIte]
    by_cases hr : op.returnsBool = true
    · simp only [hr, ↓reduceIte]
      by_cases hdb : d = .bool
      · simp only [hdb, ↓reduceIte]
        exact map_single _ _ h.atBool
      · simp only [hdb, ↓reduceIte]
        rfl
    · simp only [hr]
      generalize element? d = ed
      rcases ed with _ | e
      · cases op.atBool s <;> cases op.atBool [] <;> rfl
      · exact map_single _ _ (h.atBoolAt e)
  · simp only [hb, ↓reduceIte]
    generalize element? operand = eo
    generalize element? d = ed
    rcases eo with _ | ((_ | ⟨_, _⟩) | _) <;> rcases ed with _ | ((_ | ⟨_, _⟩) | _)
    all_goals dsimp only
    all_goals first
      | rfl
      | exact map_pair _ (h.atInteger _)
      | (split_ifs
         all_goals first
           | rfl
           | exact map_pair _ h.boolean
           | exact map_pair _ h.atScalar
           | exact map_pair _ (h.booleanAt _))

end TorchLean.IR.Pointwise

end

meta section

open Lean Meta Elab Tactic

/-- Close the goal `a = b` with `Eq.refl a`, leaving the definitional check to the kernel. -/
elab "kernel_rfl" : tactic => liftMetaTactic fun g => do
  let some (_, a, _) := (← whnfR (← g.getType)).eq? | throwError "kernel_rfl: not an equation"
  g.assign (← mkEqRefl a)
  pure []

end

@[expose] public section

namespace TorchLean.IR.Pointwise

/-- Every entry moves to every shape. -/
theorem entries_moves (s : Shape) : ∀ op ∈ entries, op.Moves s := by
  simp only [entries, Tensor.ClampTies.all, List.flatMap_cons, List.flatMap_nil, List.append_nil,
    List.cons_append, List.nil_append, List.forall_mem_cons]
  repeat' apply And.intro
  all_goals first
    | exact fun _ h => nomatch h
    | constructor
  all_goals first
    | kernel_rfl
    | (intro _
       dsimp only [Entry.primitive, Entry.comparison, Entry.logical, Entry.word,
         Entry.binaryFormat, Option.map, Option.bind]
       done)
    | (intro (e : Op.Element); rcases e with ((_ | ⟨_, _⟩) | _) <;> kernel_rfl)
    | (intro (d : DType)
       rcases d with _ | _ | ⟨_, _ | _⟩ | _ | _ | _ | _ | _ | _ | _ <;> kernel_rfl)

/-- The form of an entry at every shape `s` has the records of its form at `[]`, each read as a
template and set at `s`. -/
theorem Entry.form?_records {op : Entry} (h : op ∈ entries) (operand d : DType) (s : Shape) :
    (op.form? operand d s).map (fun (f, e) => (f.records, e)) =
      (op.form? operand d []).map fun (f, e) => (f.recordsAt s, e) :=
  Entry.form?_records_of (entries_moves s op h) operand d

end TorchLean.IR.Pointwise
