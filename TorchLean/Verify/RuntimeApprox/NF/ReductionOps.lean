/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.NF.Elementwise.SafeDivSigmoid
public import TorchLean.Verify.RuntimeApprox.NF.Sum
public import TorchLean.Tensor.Reduce.Backward
public import TorchLean.Tensor.Reduce.Order

/-!
# NF Reduction Operators

NF (rounded) backend: error bounds for `Tensor.reduce .sum` and `Tensor.mean` over any axes of any
shape, in any reduction order.

An entry of a sum over `dims` in the order `order` evaluates the order's tree over its fiber
(`Tensor.reduce_sum_apply_eq_fold`). `NF.orderSumBoundState` evaluates the same tree on the rounded
terms paired with their budgets: each node adds its two children and grows the budget by their
errors and half an ULP of their exact sum (`NF.accumulationError`), so rounded addition is never
reassociated. In the left fold it is the sequential budget `NF.listSumBoundState`
(`NF.orderSumBoundState_leftFold`); every other order has the budget of its own tree.
`NF.approx_orderFold` bounds a rounded fold by the ideal fold in the same order, and
`NF.approx_reduce_sum` one entry of a sum. Over `ℝ` the ideal sum is the same in every order that
covers the fiber (`Tensor.reduce_sum_eq_leftFold_real`).

## Mean bound
A mean divides the rounded fiber sum `Σ̂` by the exact fiber size `n` with
`TorchLean.Algebraic.divNat`, which for `NF` rounds the exact real quotient `Σ̂ / n` once (the count
is never rounded first), so no denominator margin is needed (`NF.approx_divNat`). The budget
`NF.reduceMeanPointError` of an entry is `ulp(Σ̂ / n) / 2` plus the sum's budget divided by `n`, at
every nonempty fiber (`NF.approx_mean`).

`ApproxTensor.reduce_sum` and `ApproxTensor.mean` lift the entry bounds to whole tensors, with the
`Tensor.maxAbs` of the entry budgets as the tensor budget.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor
open Robustness

noncomputable section

section

open FloatLib FloatLib.Numerics FloatLib.Floats.Formats
open Flocq
open TorchLean.NF

variable {β : Radix} {fexp : ℤ → ℤ} [ValidExp fexp]
variable {rnd : ℝ → ℤ} [ValidRndToNearest rnd]

local notation "R" => NF β fexp rnd

/-! ## Sums in any order -/

/-- One rounded addition of two partial sums, each paired with its error budget: the rounded sum
and the budget `NF.accumulationError` of the addition. -/
def NF.sumStep (a b : R × ℝ) : R × ℝ :=
  (a.1 + b.1, accumulationError (β := β) (fexp := fexp) (rnd := rnd) a.1 b.1 a.2 b.2)

/-- Add the rounded terms `term i` over the tree of `order` at `n` terms, from `start`, carrying
the rounded sum and its absolute-error budget. -/
def NF.orderSumBoundState (order : ReduceOrder) (n : Nat) (term : Fin n → R)
    (termError : Fin n → ℝ) (start : R × ℝ) : R × ℝ :=
  order.fold n (sumStep (β := β) (fexp := fexp) (rnd := rnd)) start fun i => (term i, termError i)

/-- Error budget for a rounded sum in the order `order` beginning at an exact zero. -/
def NF.orderSumBound (order : ReduceOrder) (n : Nat) (term : Fin n → R)
    (termError : Fin n → ℝ) : ℝ :=
  (orderSumBoundState (β := β) (fexp := fexp) (rnd := rnd) order n term termError (0, 0)).2

omit [ValidRndToNearest rnd] in
/-- In the left fold the budget is the sequential one over the indices in increasing order. -/
theorem NF.orderSumBoundState_leftFold (n : Nat) (term : Fin n → R) (termError : Fin n → ℝ)
    (start : R × ℝ) :
    orderSumBoundState (β := β) (fexp := fexp) (rnd := rnd) .leftFold n term termError start =
      listSumBoundState (β := β) (fexp := fexp) (rnd := rnd) (List.finRange n) term termError
        start := by
  rw [orderSumBoundState, ReduceOrder.fold_leftFold]
  rfl

/-- If each leaf of a tree is a rounded term within its error of an ideal term, the tree evaluated
with `NF.sumStep` carries the rounded sum in the tree's order and a budget of its distance from the
ideal sum in the same order. -/
private theorem NF.approx_eval_sumStep {L : Type} (t : ReductionTree L) (ideal : L → ℝ)
    (rounded : L → R) (error : L → ℝ)
    (h : ∀ l ∈ t.leaves, |NF.toReal (rounded l) - ideal l| ≤ error l) :
    (t.eval (sumStep (β := β) (fexp := fexp) (rnd := rnd)) fun l => (rounded l, error l)).1 =
        t.eval (· + ·) rounded ∧
      |NF.toReal (t.eval (· + ·) rounded) - t.eval (· + ·) ideal| ≤
        (t.eval (sumStep (β := β) (fexp := fexp) (rnd := rnd))
          fun l => (rounded l, error l)).2 := by
  induction t with
  | leaf l => exact ⟨rfl, h l (by simp [ReductionTree.leaves])⟩
  | node a b ha hb =>
      obtain ⟨ha1, ha2⟩ := ha fun l hl => h l (by simp [ReductionTree.leaves, hl])
      obtain ⟨hb1, hb2⟩ := hb fun l hl => h l (by simp [ReductionTree.leaves, hl])
      refine ⟨?_, ?_⟩
      · simp only [ReductionTree.eval, sumStep, ha1, hb1]
      · simp only [ReductionTree.eval, sumStep, ha1, hb1]
        exact approx_add (β := β) (fexp := fexp) (rnd := rnd) ha2 hb2

/-- If each rounded term is within `termError` of its ideal value, the rounded sum in the order
`order` from zero is within `NF.orderSumBound` of the ideal sum in the same order. -/
theorem NF.approx_orderFold (order : ReduceOrder) {n : Nat} (ideal : Fin n → ℝ)
    (rounded : Fin n → R) (termError : Fin n → ℝ)
    (hTerm : ∀ i, |NF.toReal (rounded i) - ideal i| ≤ termError i) :
    |NF.toReal (order.fold n (· + ·) 0 rounded) - order.fold n (· + ·) 0 ideal| ≤
      orderSumBound (β := β) (fexp := fexp) (rnd := rnd) order n rounded termError := by
  have hleaf : ∀ l : Option (Fin n),
      (l.elim ((0 : R), (0 : ℝ)) fun i => (rounded i, termError i)) =
        (l.elim 0 rounded, l.elim 0 termError) := by
    rintro (_ | i) <;> rfl
  simp only [orderSumBound, orderSumBoundState, ReduceOrder.fold, hleaf]
  exact (approx_eval_sumStep (β := β) (fexp := fexp) (rnd := rnd) (order.tree n)
    (·.elim 0 ideal) (·.elim 0 rounded) (·.elim 0 termError) fun l _ => by
      cases l with
      | none => simp
      | some i => exact hTerm i).2

/-! ## Sums and means over any axes -/

/-- Error budget for one entry of `Tensor.reduce .sum` in the order `order`: the rounded sum of its
fiber in that order. -/
def NF.reduceSumPointError {s : Shape} (x : Tensor R s) (dims : List (Fin s.rank))
    (keepdim : Bool) (order : ReduceOrder) (error : ℝ) (o : (s.reduce dims keepdim).Coord) : ℝ :=
  orderSumBound (β := β) (fexp := fexp) (rnd := rnd) order (Shape.size (s.selectAxes dims))
    (fun i => x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i))) fun _ => error

/-- An entry of a rounded sum over `dims` in the order `order` is within `reduceSumPointError` of
the ideal sum in the same order. Over every axis but the output features of the cotangent, it is
the bias gradient of `Op.conv`. -/
theorem NF.approx_reduce_sum {s : Shape} {xI : Tensor ℝ s} {xR : Tensor R s} {error : ℝ}
    (hx : ApproxTensor (toSpec := NF.toReal) xI xR error) (dims : List (Fin s.rank))
    (keepdim : Bool) (order : ReduceOrder) (o : (s.reduce dims keepdim).Coord) :
    |NF.toReal ((Tensor.reduce .sum xR dims keepdim (order := order)) o) -
      (Tensor.reduce .sum xI dims keepdim (order := order)) o| ≤
      reduceSumPointError (β := β) (fexp := fexp) (rnd := rnd) xR dims keepdim order error o := by
  rw [reduce_sum_apply_eq_fold, reduce_sum_apply_eq_fold]
  exact approx_orderFold (β := β) (fexp := fexp) (rnd := rnd) order _ _ _
    fun _ => hx.abs_sub_le _

/-- Division by a positive count rounds the exact quotient once: if `xR` is within `error` of `x`,
then `Algebraic.divNat xR n` is within half an ULP of `toReal xR / n` plus `error / n` of
`x / n`. -/
theorem NF.approx_divNat {x : ℝ} {xR : R} {error : ℝ} {n : Nat} (hn : 0 < n)
    (hx : |NF.toReal xR - x| ≤ error) :
    |NF.toReal (Algebraic.divNat xR n) - x / n| ≤
      ulp β fexp (NF.toReal xR / n) / 2 + error / n := by
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hround := approx_ofReal (β := β) (fexp := fexp) (rnd := rnd) (NF.toReal xR / n)
  have hdiff : |NF.toReal xR / n - x / n| ≤ error / n := by
    rw [← sub_div, abs_div, abs_of_pos hnpos]
    exact div_le_div_of_nonneg_right hx hnpos.le
  exact (abs_sub_le _ _ _).trans (add_le_add hround hdiff)

/-- Error budget for one entry of `Tensor.mean` over a nonempty fiber in the order `order`: half an
ULP of the rounded fiber sum divided by the fiber size, plus the sum's budget divided by the size.
-/
def NF.reduceMeanPointError {s : Shape} (x : Tensor R s) (dims : List (Fin s.rank))
    (keepdim : Bool) (order : ReduceOrder) (error : ℝ) (o : (s.reduce dims keepdim).Coord) : ℝ :=
  ulp β fexp (NF.toReal ((Tensor.reduce .sum x dims keepdim (order := order)) o) /
      Shape.size (s.selectAxes dims)) / 2 +
    reduceSumPointError (β := β) (fexp := fexp) (rnd := rnd) x dims keepdim order error o /
      Shape.size (s.selectAxes dims)

/-- An entry of a rounded mean over a nonempty fiber in the order `order` is within
`reduceMeanPointError` of the ideal mean in the same order: the bound of the fiber sum, then one
rounding of its quotient by the exact fiber size (`NF.approx_divNat`). -/
theorem NF.approx_mean {s : Shape} {xI : Tensor ℝ s} {xR : Tensor R s} {error : ℝ}
    (hx : ApproxTensor (toSpec := NF.toReal) xI xR error) (dims : List (Fin s.rank))
    (keepdim : Bool) (order : ReduceOrder) (hfiber : 0 < Shape.size (s.selectAxes dims))
    (o : (s.reduce dims keepdim).Coord) :
    |NF.toReal ((Tensor.mean xR dims keepdim order) o) - (Tensor.mean xI dims keepdim order) o| ≤
      reduceMeanPointError (β := β) (fexp := fexp) (rnd := rnd) xR dims keepdim order error o := by
  simp only [Tensor.mean, Tensor.map_apply, ite_eq_right hfiber.ne', Context.divNat_real]
  exact approx_divNat (β := β) (fexp := fexp) (rnd := rnd) hfiber
    (approx_reduce_sum (β := β) (fexp := fexp) (rnd := rnd) hx dims keepdim order o)

/-- An entry of a tensor of budgets is at most its `Tensor.maxAbs`. -/
private theorem NF.le_maxAbs_ofCoordFn {s : Shape} (f : s.Coord → ℝ) (o : s.Coord) :
    f o ≤ Tensor.maxAbs (Tensor.ofCoordFn f : Tensor ℝ s) := by
  have h := Tensor.abs_apply_le_maxAbs (Tensor.ofCoordFn f : Tensor ℝ s) o
  rw [Tensor.get_ofCoordFn] at h
  exact (le_abs_self _).trans h

/-- The rounded sum over `dims` in the order `order` approximates the ideal sum in the same order
within the `Tensor.maxAbs` of its entry budgets `NF.reduceSumPointError`. -/
theorem ApproxTensor.reduce_sum {s : Shape} {xI : Tensor ℝ s} {xR : Tensor R s} {error : ℝ}
    (hx : ApproxTensor (toSpec := NF.toReal) xI xR error) (dims : List (Fin s.rank))
    (keepdim : Bool) (order : ReduceOrder) :
    ApproxTensor (toSpec := NF.toReal) (Tensor.reduce .sum xI dims keepdim (order := order))
      (Tensor.reduce .sum xR dims keepdim (order := order))
      (Tensor.maxAbs (Tensor.ofCoordFn
        (reduceSumPointError (β := β) (fexp := fexp) (rnd := rnd) xR dims keepdim order
          error))) :=
  approxTensor_of_forall (Tensor.maxAbs_nonneg _) fun o =>
    (approx_reduce_sum (β := β) (fexp := fexp) (rnd := rnd) hx dims keepdim order o).trans
      (le_maxAbs_ofCoordFn _ o)

/-- The rounded mean over nonempty fibers of `dims` in the order `order` approximates the ideal
mean in the same order within the `Tensor.maxAbs` of its entry budgets `NF.reduceMeanPointError`. -/
theorem ApproxTensor.mean {s : Shape} {xI : Tensor ℝ s} {xR : Tensor R s} {error : ℝ}
    (hx : ApproxTensor (toSpec := NF.toReal) xI xR error) (dims : List (Fin s.rank))
    (keepdim : Bool) (order : ReduceOrder) (hfiber : 0 < Shape.size (s.selectAxes dims)) :
    ApproxTensor (toSpec := NF.toReal) (Tensor.mean xI dims keepdim order)
      (Tensor.mean xR dims keepdim order)
      (Tensor.maxAbs (Tensor.ofCoordFn
        (reduceMeanPointError (β := β) (fexp := fexp) (rnd := rnd) xR dims keepdim order
          error))) :=
  approxTensor_of_forall (Tensor.maxAbs_nonneg _) fun o =>
    (approx_mean (β := β) (fexp := fexp) (rnd := rnd) hx dims keepdim order hfiber o).trans
      (le_maxAbs_ofCoordFn _ o)

end

end
end TorchLean
