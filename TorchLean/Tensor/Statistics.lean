/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.Backward
public import TorchLean.Tensor.Rescale

/-!
# Variance over any axes

`var x dims keepdim correction order rescale` is the variance of each fiber of `x` over `dims`.
With `rescale := false` it is the two-pass variance of the fiber (`var.fiber`): the mean is the sum
of the fiber's entries divided once by their number, and the sum of squared deviations is divided
once by that number less `correction` (`TorchLean.Algebraic.divNat`). An empty fiber divides by
one. With `correction = 0` this is the population variance. Both sums add in `order`
(`ReduceOrder.fold`), by default the left fold, which replays a loop that adds the entries in
row-major order. The left fold stalls in a narrow format once its partial sum outgrows the entries,
as binary16 does at `2048` over ones, and `.pairwise`, whose depth `⌈log₂ (n + 1)⌉` bounds the
rounding error of a fiber of `n` entries, does not. Under an associative and commutative addition
every order that covers the fiber gives the left fold, with or without rescaling
(`var_eq_leftFold`).

With the default `rescale := true`, `var` is the two-pass value wherever that is finite
(`var_eq_unscaled`), so it is finite wherever the two-pass value is (`isFinite_var`). Where the
two-pass value is not finite, `var` takes `var.fiber` of the fiber's entries divided by `2 ^ k` and
divides it twice by `1 / 2 ^ k`, each quotient rounded once, for the least `k` from `1` to
`Nat.log2 n + 2` that gives a finite value (`TorchLean.Context.rescale`), and keeps the two-pass
value when none does. In binary16 the deviations of `[181, -1447/8]` from its mean round to `±181`
and their squares to `32768`, whose sum `65536` overflows, so the two-pass value is `+∞`. At
`correction = 0` the variance is about `32738.4`, and `var` is `32768`, from the fiber halved.
`Tensor.layerNorm` asks for `rescale := false`, since it scales the fiber itself first.

Written by hand, the two passes take the divisor of `torch.var` (PyTorch 2.8 docs),
`max(0, N - correction)`, and its default `correction = 1`. The batch norm of
`TorchLean.NN.Layer.Norm` and `Tensor.layerNorm` pass `correction := 0`, the biased estimator that
the `BatchNorm1d` docs name for the batch statistics. An empty fiber gives `0` here and NaN in
torch. On `Float` the small counts agree with torch: `[5]` at `correction = 1` is `0 / 0`, a NaN,
and `[1, 3]` at `correction = 2` is `+∞`. No test compares `var` with torch, since the importer
lowers `torch.var` through other operators.

`var_unscaled_apply` reads an entry of the two-pass value through the two folds in the order, and
`var_apply` reads an entry of `var` as `Context.rescale` of the two-pass entry.
`castShape_var_unscaled_singleton_apply` reads the two-pass population variance over one axis in
the left fold, cast to the shape without that axis, as the two-pass variance of the vector along it.
-/

@[expose] public section

namespace TorchLean

/-- Under `NonemptyAxis axis s`, the extent of `s` along `axis` is positive. -/
theorem Shape.NonemptyAxis.extent_pos {axis : Nat} {s : Shape} (h : NonemptyAxis axis s)
    (hb : axis < s.rank) : 0 < s.extent ⟨axis, hb⟩ := by
  induction h with
  | zero => exact Nat.succ_pos _
  | succ _ ih => exact ih (Nat.lt_of_succ_lt_succ hb)

namespace Tensor

variable {α : Type} [Storage α] {s : Shape}

omit [Storage α] in
/-- The two-pass variance of `value`: the sum of squared deviations from the mean divided once by
`n - correction` (in `Nat`, so zero when `n ≤ correction`), or by one when `n = 0`. The mean
divides the sum once by `n`, or by one when `n = 0`. Both sums add from zero in `order`. -/
def var.fiber [Context α] {n : Nat} (value : Fin n → α) (correction : Nat)
    (order : ReduceOrder := .leftFold) : α :=
  let mean := Algebraic.divNat (order.fold n (· + ·) 0 value) (if n = 0 then 1 else n)
  Algebraic.divNat (order.fold n (· + ·) 0 fun i =>
      let difference := value i - mean
      difference * difference)
    (if n = 0 then 1 else n - correction)

/-- The variance of `x` over the axes `dims`: per fiber of `n` entries, the two-pass variance
`var.fiber`, the fiber's entries in row-major order, its sums in `order`. With `rescale` (the
default), where the two-pass value is not finite, the first finite `var.fiber y correction / c / c`
for `k = 1, ..., Nat.log2 n + 2`, where `y` is the entries divided by `2 ^ k` and `c = 1 / 2 ^ k`
(`Context.rescale`), or the two-pass value when none is finite. -/
def var [Context α] (x : Tensor α s)
    (dims : List (Fin s.rank)) (keepdim : Bool) (correction : Nat := 1)
    (order : ReduceOrder := .leftFold) (rescale : Bool := true) :
    Tensor α (s.reduce dims keepdim) :=
  Tensor.ofCoordFn fun o =>
    let value := fun i : Fin (Shape.size (s.selectAxes dims)) =>
      x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i))
    bif rescale then
      Context.rescale (var.fiber value correction order) value fun y c =>
        var.fiber y correction order / c / c
    else var.fiber value correction order

/-- An entry of `var x dims keepdim correction order (rescale := false)` is the sum in `order` of
squared deviations of its fiber from the fiber's mean, divided by the corrected count. -/
theorem var_unscaled_apply [Context α] (x : Tensor α s)
    (dims : List (Fin s.rank)) (keepdim : Bool) (correction : Nat) (order : ReduceOrder)
    (o : (s.reduce dims keepdim).Coord) :
    var x dims keepdim correction order false o =
      let n := Shape.size (s.selectAxes dims)
      let value := fun i : Fin n =>
        x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i))
      let mean := Algebraic.divNat (order.fold n (· + ·) 0 value) (if n = 0 then 1 else n)
      Algebraic.divNat (order.fold n (· + ·) 0 fun i =>
          let difference := value i - mean
          difference * difference)
        (if n = 0 then 1 else n - correction) :=
  Tensor.get_ofCoordFn _ o

/-- An entry of `var x dims keepdim correction order` is `Context.rescale` of the two-pass entry,
with the entries of its fiber and the two-pass variance of the scaled entries. -/
theorem var_apply [Context α] (x : Tensor α s)
    (dims : List (Fin s.rank)) (keepdim : Bool) (correction : Nat) (order : ReduceOrder)
    (o : (s.reduce dims keepdim).Coord) :
    var x dims keepdim correction order true o =
      Context.rescale (var x dims keepdim correction order false o)
        (fun i : Fin (Shape.size (s.selectAxes dims)) =>
          x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i)))
        fun y c => var.fiber y correction order / c / c := by
  simp only [var, Tensor.get_ofCoordFn, Bool.cond_true, Bool.cond_false]

/-- Under an associative and commutative addition, `var` in an order that covers the fiber is the
left fold, with or without rescaling. -/
theorem var_eq_leftFold [Context α] {order : ReduceOrder}
    (hassoc : ∀ x y z : α, x + y + z = x + (y + z)) (hcomm : ∀ x y : α, x + y = y + x)
    (x : Tensor α s) (dims : List (Fin s.rank)) (keepdim : Bool) (correction : Nat)
    (rescale : Bool) (hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    var x dims keepdim correction order rescale =
      var x dims keepdim correction .leftFold rescale := by
  apply Tensor.ext
  intro o
  simp only [var, var.fiber, Tensor.get_ofCoordFn, ReduceOrder.fold_eq_leftFold hcov hassoc hcomm]

/-- An entry of `var` is the two-pass entry when that is finite. -/
theorem var_eq_unscaled [Context α] (x : Tensor α s)
    (dims : List (Fin s.rank)) (keepdim : Bool) (correction : Nat) (order : ReduceOrder)
    (o : (s.reduce dims keepdim).Coord)
    (h : Context.isFinite (var x dims keepdim correction order false o) = true) :
    var x dims keepdim correction order true o = var x dims keepdim correction order false o := by
  rw [var_apply]
  exact Context.rescale_eq_self _ _ h

/-- An entry of `var` is finite where the two-pass entry is. -/
theorem isFinite_var [Context α] (x : Tensor α s)
    (dims : List (Fin s.rank)) (keepdim : Bool) (correction : Nat) (order : ReduceOrder)
    (o : (s.reduce dims keepdim).Coord)
    (h : Context.isFinite (var x dims keepdim correction order false o) = true) :
    Context.isFinite (var x dims keepdim correction order true o) = true := by
  rw [var_eq_unscaled x dims keepdim correction order o h]
  exact h

/-- An entry of the two-pass population variance over one axis in the left fold, read through a
cast to the shape without that axis, is the two-pass variance of the vector along the axis. The sum
of the vector and the sum of its squared deviations from the mean are each divided by the length,
or by one when the axis is empty. -/
theorem castShape_var_unscaled_singleton_apply [Context α]
    (x : Tensor α s) (dim : Fin s.rank)
    (q : s.reduce [dim] false = s.eraseIdx dim) (c : Shape.Coord (s.eraseIdx dim)) :
    castShape (var x [dim] false (correction := 0) (order := .leftFold) (rescale := false)) q c =
      let value := fun j : Fin (s.axisSize dim) =>
        x ((Shape.Coord.axisEquiv dim (shape := s)).symm (j, c))
      let count := if s.axisSize dim = 0 then 1 else s.axisSize dim
      let mean := Algebraic.divNat (sum (ofFn value)) count
      Algebraic.divNat (sum (ofFn fun j => (value j - mean) * (value j - mean))) count := by
  have hshape : ([s.axisSize dim] : Shape) = s.selectAxes [dim] := by
    rw [Shape.selectAxes_singleton, ← Shape.axisSize_eq_extent]
  have hsize : Shape.size (s.selectAxes [dim]) = s.axisSize dim := by
    rw [← hshape, Shape.size_eq_prod, List.prod_singleton]
  have hindex : ∀ {t u : Shape} (e : t = u) (c : u.Coord) (k : Nat),
      Shape.Coord.index (cast (congrArg Shape.Coord e.symm) c) k =
        Shape.Coord.index c k := by
    intro t u e c k
    subst e
    rfl
  have hsrc (r : Shape.Coord [s.axisSize dim]) (r' : (s.selectAxes [dim]).Coord)
      (hrr : ∀ k, Shape.Coord.index r k = Shape.Coord.index r' k) :
      (Shape.Coord.axisEquiv dim (shape := s)).symm (r.1, c) =
        s.reduceSource [dim] false (cast (congrArg Shape.Coord q.symm) c)
          r' := by
    apply Shape.Coord.ext_index
    intro k hk
    rw [Shape.index_reduceSource, dite_eq_left hk, Shape.Coord.index_axisEquiv_symm]
    by_cases hka : k = dim
    · have hd : (⟨k, hk⟩ : Fin s.rank) = dim := Fin.ext hka
      rw [ite_eq_left hka, hd, ite_eq_left (List.mem_singleton_self _), Shape.sortedAxes_singleton,
        List.idxOf_cons_self]
      exact hrr 0
    · have hd : (⟨k, hk⟩ : Fin s.rank) ≠ dim := fun e => hka (congrArg Fin.val e)
      rw [ite_eq_right hka, ite_eq_right (mt List.mem_singleton.mp hd), Shape.keptIndex,
        Bool.cond_false, Shape.idxOf_otherAxes_singleton s hd, hindex q]
      simp only [Fin.lt_def]
      split_ifs <;> rfl
  have hsum (f : α → α) :
      sum (ofFn fun j : Fin (s.axisSize dim) =>
          f (x ((Shape.Coord.axisEquiv dim (shape := s)).symm (j, c)))) =
        (List.finRange (Shape.size (s.selectAxes [dim]))).foldl
          (fun acc i => acc + f (x (s.reduceSource [dim] false
            (cast (congrArg Shape.Coord q.symm) c) (Shape.Coord.unlinearize i)))) 0 := by
    rw [sum_eq_foldl, Tensor.foldl_eq_fin_foldl, Fin.foldl_eq_finRange_foldl]
    simp only [Tensor.getFlat_eq_get, ofFn, Tensor.get_ofCoordFn]
    refine foldl_finRange_congr hshape
      (fun a (r : Shape.Coord [s.axisSize dim]) =>
        a + f (x ((Shape.Coord.axisEquiv dim (shape := s)).symm (r.1, c))))
      (fun a r' => a + f (x (s.reduceSource [dim] false
        (cast (congrArg Shape.Coord q.symm) c) r'))) ?_ 0
    intro a r r' hrr
    show a + f (x _) = a + f (x _)
    rw [hsrc r r' hrr]
  have hden : (if Shape.size (s.selectAxes [dim]) = 0 then 1
      else Shape.size (s.selectAxes [dim])) =
      (if s.axisSize dim = 0 then 1 else s.axisSize dim) := by
    rw [hsize]
  rw [castShape_apply, var_unscaled_apply]
  dsimp only
  simp only [ReduceOrder.fold_leftFold]
  rw [Nat.sub_zero, hden, ← hsum (fun v => v)]
  congr 1
  exact (hsum fun v => (v - Algebraic.divNat (sum (ofFn fun j : Fin (s.axisSize dim) =>
      x ((Shape.Coord.axisEquiv dim (shape := s)).symm (j, c))))
        (if s.axisSize dim = 0 then 1 else s.axisSize dim)) *
    (v - Algebraic.divNat (sum (ofFn fun j : Fin (s.axisSize dim) =>
      x ((Shape.Coord.axisEquiv dim (shape := s)).symm (j, c))))
        (if s.axisSize dim = 0 then 1 else s.axisSize dim))).symm

end Tensor

end TorchLean
