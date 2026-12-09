/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.BoundOps.Lawful
public import TorchLean.Verify.Tensor

/-!
# VNN-LIB unsafe regions

A VNN-LIB property names the unsafe outputs `y` of a network: a disjunction of conjunctions of
linear rows $\mathrm{mat}\,y\leq\mathrm{rhs}$ (`Term`, `Property`). A verifier refutes a property
when every term has a row whose lower bound over the outputs lies strictly above the row's
right-hand side, so that no output satisfies the term.

`Property.refutedBy` is that test for every way of bounding rows. Its `RowBound` gives, for a
width, the lower bound of each row of that width, or `none` when it bounds no rows of that width,
and then the term is not refuted. It runs in a monad, so that a row bound may be a pass that fails,
and it stops at the first refuted row of a term and at the first term it does not refute. A
property with no terms has an empty unsafe region and is refuted; a term with no rows holds at
every output and is never refuted.

`RowBound.ofBox` bounds the rows over an output interval box with the directed arithmetic of
`BoundOps` (`rowLowerOnBox`), and a graph checker supplies its own row bounds, such as one backward
pass per row, which keeps correlations between outputs that a box loses. Over a scalar with lawful
bound operations, a refuted property has no real output in its unsafe region that the row bound
covers (`Property.refutedBy_sound`), and so none in the box (`Property.refutedBy_ofBox`). The
scalars include `ℝ`, the rounded reals `Rounded format` and, with the scoped instance of
`RationalAlgebraic`, `ℚ`. Lean `Float` has no lawful instance, so on `Float` the test is a
floating-point observation.
-/

@[expose] public section

namespace TorchLean.VNNLib

open CROWN

variable {α : Type} [Storage α] [Context α]

/-- One conjunction $\mathrm{mat}\,y\leq\mathrm{rhs}$ of a VNN-LIB disjunction, over outputs `y`
of width `cols`. -/
structure Term (α : Type) [Storage α] [Context α] where
  /-- Number of inequalities in this conjunction. -/
  rows : Nat
  /-- Width of the outputs. -/
  cols : Nat
  /-- Left-hand-side coefficients, one row per inequality. -/
  mat : Tensor α [rows, cols]
  /-- Right-hand-side thresholds. -/
  rhs : Tensor α [rows]

/-- A VNN-LIB unsafe region: a disjunction of conjunction terms. -/
abbrev Property (α : Type) [Storage α] [Context α] := Array (Term α)

/-- Lower bounds on linear rows of the outputs, computed in the monad `m`. For a width `cols` it is
`none` when it bounds no rows of that width, and otherwise the lower bound of each row. -/
abbrev RowBound (m : Type → Type) (α : Type) [Storage α] :=
  (cols : Nat) → Option (Tensor α [cols] → m α)

variable {m : Type → Type} [Monad m]

/-- Whether `bound` refutes `term`: it bounds rows of the term's width and the lower bound of some
row is strictly above that row's right-hand side. Rows are bounded in order up to the first that is
refuted. -/
def Term.refutedBy (bound : RowBound m α) (term : Term α) : m Bool :=
  match bound term.cols with
  | none => pure false
  | some lower => (List.finRange term.rows).anyM fun i => do
      return Context.isLess (term.rhs.getScalar i) (← lower (term.mat.unstack i))

/-- Whether `bound` refutes every term of `spec`, so that no output it covers lies in the unsafe
region. Terms are checked in order up to the first that is not refuted. -/
def Property.refutedBy (bound : RowBound m α) (spec : Property α) : m Bool :=
  spec.allM (Term.refutedBy bound)

/-- A lower bound of `row · y` over the box `lo ≤ y ≤ hi`: at each coordinate the smaller of the
two endpoint products, each rounded downward by `BoundOps.mulDown`, summed in order from zero
downward by `BoundOps.addDown`. -/
def rowLowerOnBox [BoundOps α] {n : Nat} (row lo hi : Tensor α [n]) : α :=
  (List.finRange n).foldl (fun acc j => BoundOps.addDown acc
    (min (BoundOps.mulDown (row.getScalar j) (lo.getScalar j))
      (BoundOps.mulDown (row.getScalar j) (hi.getScalar j)))) 0

/-- Rows bounded over the output box `box`: those of the box's width by `rowLowerOnBox` when the
box's bounds are ordered, and none otherwise. -/
def RowBound.ofBox [BoundOps α] (box : FlatBox α) : RowBound Id α := fun cols =>
  if h : box.dim = cols ∧ Box.isOrdered box.box.lo box.box.hi = true then
    some fun row => pure (rowLowerOnBox row (h.1 ▸ box.box.lo) (h.1 ▸ box.box.hi))
  else none

section Sound

variable [BoundOps α] [LawfulBoundOps α]

local notation "real" => LawfulBoundOps.toReal (α := α)

/-- The rows of `term` hold at the real outputs `y`: $\sum_j \mathrm{mat}_{ij}\,y_j \le
\mathrm{rhs}_i$ for every row `i`, with the entries read as reals. -/
def Term.Holds (term : Term α) (y : Fin term.cols → ℝ) : Prop :=
  ∀ i, ∑ j, real ((term.mat.unstack i).getScalar j) * y j ≤ real (term.rhs.getScalar i)

/-- A refuted property has no unsafe output among the outputs `outputs` that its row bound
covers: when every row bound of width `cols` is at most the real value of its row at each output
of `outputs cols`, no such output satisfies a term of the property. -/
theorem Property.refutedBy_sound {bound : RowBound Id α} {spec : Property α}
    (h : (spec.refutedBy bound).run = true) {outputs : (cols : Nat) → (Fin cols → ℝ) → Prop}
    (hbound : ∀ cols lower, bound cols = some lower → ∀ (row : Tensor α [cols]) y, outputs cols y →
      real (lower row).run ≤ ∑ j, real (row.getScalar j) * y j) :
    ∀ term ∈ spec, ∀ y, outputs term.cols y → ¬ term.Holds y := by
  intro term hterm y hy hholds
  change (spec.allM (m := Id) fun t => pure (t.refutedBy bound).run).run = true at h
  rw [Array.allM_pure, Id.run_pure, Array.all_eq_true'] at h
  have ht := h term hterm
  unfold Term.refutedBy at ht
  split at ht
  · simp at ht
  · rename_i lower hlower
    change ((List.finRange term.rows).anyM (m := Id) fun i => pure (Context.isLess
      (term.rhs.getScalar i) (lower (term.mat.unstack i)).run)).run = true at ht
    rw [List.anyM_pure, Id.run_pure, List.any_eq_true] at ht
    obtain ⟨i, -, hi⟩ := ht
    have hlt : term.rhs.getScalar i < (lower (term.mat.unstack i)).run := by
      simpa [Context.isLess, Context.isGreater] using hi
    have := (LawfulBoundOps.lt_iff _ _).1 hlt
    have := hbound term.cols lower hlower (term.mat.unstack i) y hy
    have := hholds i
    linarith

/-- `rowLowerOnBox` is at most the real value of its row at every real point of the box. -/
theorem rowLowerOnBox_le {n : Nat} (row lo hi : Tensor α [n]) (y : Fin n → ℝ)
    (hy : ∀ j, real (lo.getScalar j) ≤ y j ∧ y j ≤ real (hi.getScalar j)) :
    real (rowLowerOnBox row lo hi) ≤ ∑ j, real (row.getScalar j) * y j := by
  have hterm (j : Fin n) : real (min (BoundOps.mulDown (row.getScalar j) (lo.getScalar j))
      (BoundOps.mulDown (row.getScalar j) (hi.getScalar j))) ≤ real (row.getScalar j) * y j := by
    rw [LawfulBoundOps.toReal_min]
    have hl := LawfulBoundOps.mulDown_le (row.getScalar j) (lo.getScalar j)
    have hh := LawfulBoundOps.mulDown_le (row.getScalar j) (hi.getScalar j)
    rcases le_total 0 (real (row.getScalar j)) with hr | hr
    · exact (min_le_left _ _).trans (hl.trans (mul_le_mul_of_nonneg_left (hy j).1 hr))
    · exact (min_le_right _ _).trans (hh.trans (mul_le_mul_of_nonpos_left (hy j).2 hr))
  have key : ∀ (l : List (Fin n)) (acc : α), real (l.foldl (fun acc j => BoundOps.addDown acc
      (min (BoundOps.mulDown (row.getScalar j) (lo.getScalar j))
        (BoundOps.mulDown (row.getScalar j) (hi.getScalar j)))) acc) ≤
      real acc + (l.map fun j => real (row.getScalar j) * y j).sum := by
    intro l
    induction l with
    | nil => intro acc; simp
    | cons j l ih =>
      intro acc
      refine (ih _).trans ?_
      have := LawfulBoundOps.addDown_le acc (min (BoundOps.mulDown (row.getScalar j)
        (lo.getScalar j)) (BoundOps.mulDown (row.getScalar j) (hi.getScalar j)))
      have := hterm j
      simp only [List.map_cons, List.sum_cons]
      linarith
  have := key (List.finRange n) 0
  rw [LawfulBoundOps.toReal_zero, zero_add, ← List.ofFn_eq_map, List.sum_ofFn] at this
  exact this

/-- A property that `RowBound.ofBox box` refutes has no unsafe output in the box: at every real
point `y` of the box, each term of the box's width has a row that fails. -/
theorem Property.refutedBy_ofBox {box : FlatBox α} {spec : Property α}
    (h : (spec.refutedBy (RowBound.ofBox box)).run = true) (y : Fin box.dim → ℝ)
    (hy : ∀ j, real (box.box.lo.getScalar j) ≤ y j ∧ y j ≤ real (box.box.hi.getScalar j)) :
    ∀ term ∈ spec, ∀ hcols : box.dim = term.cols,
      ¬ term.Holds fun j => y (Fin.cast hcols.symm j) := by
  intro term hterm hcols
  refine Property.refutedBy_sound h
    (outputs := fun cols y' => ∃ hc : box.dim = cols, y' = fun j => y (Fin.cast hc.symm j)) ?_
    term hterm _ ⟨hcols, rfl⟩
  rintro cols lower hlower row _ ⟨hc, rfl⟩
  subst hc
  unfold RowBound.ofBox at hlower
  split at hlower
  · cases hlower
    exact rowLowerOnBox_le row _ _ _ hy
  · cases hlower

end Sound

end TorchLean.VNNLib
