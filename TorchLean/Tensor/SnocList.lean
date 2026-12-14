/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

/-!
# Snoc lists

`TorchLean.SnocList ι` is a list that grows at its end: `s.snoc a` is one cell that points to `s`,
so a sequence built by `k` appends holds `k` cells, and an append copies nothing of what came
before. `SnocList.toList`, the coercion to `List`, lists the entries from the first to the last. It
is the walk `s.toListAppend []`, which moves the entries from the last to the first onto an
accumulator, so the list of a literal reduces in one step per entry, to a list literal. Its
equations are theorems: `(s.snoc a).toList = s.toList ++ [a]` (`SnocList.toList_snoc`) and, for the
casts of a context `l ++ s` that grows by one entry, `SnocList.append_toList_snoc`. `s.append l` is
`s` followed by the entries of the list `l`, appended one `snoc` at a time, and
`SnocList.toList_append` lists it. A literal is written `[a, b, c]ₛ`, the chain
`((nil.snoc a).snoc b).snoc c`.

The typed graphs of registered operators (`TorchLean.IR.OpGraph`) are indexed by the snoc list of
the ports of their values, and the typed graphs of `autograd` (`TorchLean.SnocGraph`) by the snoc
list of the shapes of their nodes, so building a graph of `k` values builds `k` cells of index. The
module imports nothing.
-/

@[expose] public section

namespace TorchLean

/-- A list that grows at its end: `snoc s a` is `s` followed by `a`, one cell that shares `s`. -/
inductive SnocList (ι : Type) : Type where
  /-- The empty list. -/
  | nil : SnocList ι
  /-- The list `s` followed by `a`. -/
  | snoc (s : SnocList ι) (a : ι) : SnocList ι

namespace SnocList

variable {ι : Type}

/-- The entries of `s`, from the first to the last, followed by `acc`: the walk from the last entry
to the first, one step per entry. The definition is reducible, as is `toList`, so the list of a
graph with no node is `[]` up to reducible unfolding. -/
@[reducible] def toListAppend : SnocList ι → List ι → List ι
  | nil, acc => acc
  | snoc s a, acc => toListAppend s (a :: acc)

/-- The entries from the first to the last: `s.toListAppend []`, one step per entry, which compiled
code runs in one pass and which reduces a literal to a list literal. -/
@[coe, reducible] def toList (s : SnocList ι) : List ι :=
  s.toListAppend []

instance : CoeOut (SnocList ι) (List ι) := ⟨toList⟩

/-- The walk puts the entries of `s` before the accumulator. -/
theorem toListAppend_eq (s : SnocList ι) (acc : List ι) :
    s.toListAppend acc = s.toList ++ acc := by
  induction s generalizing acc with
  | nil => rfl
  | snoc s a ih =>
      show s.toListAppend (a :: acc) = s.toListAppend [a] ++ acc
      rw [ih, ih [a], List.append_assoc, List.singleton_append]

theorem toList_snoc (s : SnocList ι) (a : ι) : (s.snoc a).toList = s.toList ++ [a] :=
  toListAppend_eq s [a]

/-- The context `l ++ s` followed by `a` is the context `l ++ s.snoc a`: the cast of a graph's
context along one more node. -/
theorem append_toList_snoc (l : List ι) (s : SnocList ι) (a : ι) :
    l ++ s.toList ++ [a] = l ++ (s.snoc a).toList := by
  rw [toList_snoc, List.append_assoc]

/-- The number of entries. The definition is reducible, so the length of a literal or of one more
entry unfolds. -/
@[reducible] def length : SnocList ι → Nat
  | nil => 0
  | snoc s _ => s.length + 1

theorem length_toList (s : SnocList ι) : s.toList.length = s.length := by
  induction s with
  | nil => rfl
  | snoc s a ih => rw [toList_snoc, List.length_append, ih, List.length_singleton]

/-- `s` followed by the entries of `l`, appended one `snoc` at a time. The definition is
reducible, so for a literal `l` the result unfolds to the chain of `snoc`s. -/
@[reducible] def append (s : SnocList ι) : List ι → SnocList ι
  | [] => s
  | a :: l => append (s.snoc a) l

@[simp] theorem toList_append (s : SnocList ι) (l : List ι) :
    (s.append l).toList = s.toList ++ l := by
  induction l generalizing s with
  | nil => simp only [append, List.append_nil]
  | cons a l ih =>
      rw [append, ih, toList_snoc, List.append_assoc, List.singleton_append]

end SnocList

/-- `[a, b, c]ₛ` is the snoc list `((SnocList.nil.snoc a).snoc b).snoc c`, whose entries are `a`,
`b` and `c` in this order. -/
syntax "[" withoutPosition(term,*,?) "]ₛ" : term

macro_rules
  | `([ $elems,* ]ₛ) => do
    let mut acc : Lean.TSyntax `term ← `(TorchLean.SnocList.nil)
    for e in elems.getElems do
      acc ← `(TorchLean.SnocList.snoc $acc $e)
    return acc

end TorchLean
