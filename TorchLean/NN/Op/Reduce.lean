/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.Fibers
public import TorchLean.NN.Tactic.OpDeriv
public import TorchLean.NN.FDeriv.Reindex
public import TorchLean.NN.Op.Pointwise.Everywhere
public import TorchLean.NN.Op.Pointwise.Domain
public import TorchLean.NN.Op.Pointwise.Binary
public import TorchLean.NN.Op.Pointwise.ForwardMode
public import TorchLean.Tensor.Op.Cert

/-!
# Derivative certificates of the reductions

We prove that the backward of `Op.cumsum`, `Op.reduce` and `Op.mean` is the adjoint of the
derivative of the forward in the value input. The reduction over `dims` reads the input at
`Shape.reduceSource o r` for an output coordinate `o` and a reduced coordinate `r`, and this map is
a bijection onto the input coordinates whose inverse sends `c` to the coordinate it broadcasts from
and to its indices along the listed axes. A sum is therefore `broadcastBackward` along
`Shape.reduceAxes` (`reduce_sum_eq_broadcastBackward`), whose adjoint is the broadcast that
`Tensor.reduceBackward` stores. A mean is a sum scaled by `meanDenominator`.

A cumulative sum along `dim` adds the entries of a fiber up to an index, and its stored backward
adds the gradient from an index up, so the adjoint identity is a swap of the two indices along
`dim`. A product is smooth, and its stored backward multiplies the gradient by the product of the
other entries of the fiber, which is its partial derivative. A maximum is differentiable exactly
where every fiber has a unique largest entry (`differentiableAt_reduce_max_iff`). There it agrees
near the input with the read of the largest entries, and the stored backward sends each gradient
to that entry. At a tie we move one of the tied entries along a line, on which the forward is a
translate of `max t 0`, and this function is not differentiable at zero
(`not_differentiableAt_reduce_max`, and `not_differentiableAt_reduce_min` at a tie of the smallest
entries). A minimum is the negated
maximum of the negated input (`reduce_min_eq_neg`), and its stored backward at `x` is that of the
maximum at `-x` (`reduceBackward_min_eq_neg`), so each statement about the minimum follows from the
one about the maximum. At every input, ties included, the stored backward splits the gradient at an
output evenly over the entries of its fiber equal to the extremum (`Op.reduce_backward_eq`).

The forward-mode rules of a sum and a mean are adjoint to their pullbacks at every input and in
every order that covers the fiber, registered as `algebraic` certificates
(`Op.reduce_sum_jvp_adjoint`, `Op.mean_jvp_adjoint`).
-/

@[expose] public section

open scoped RealInnerProductSpace

namespace TorchLean

namespace Tensor

variable {s : Shape}

/-! ## Fibers of a reduction -/

section Fibers

variable {dims : List (Fin s.rank)} {keepdim : Bool}

/-- A left fold from `a` that multiplies by `g i` at each `i` outside `p` is `a` times the product
of `g` over the indices outside `p`. -/
private theorem foldl_mul_ite_eq_prod {β : Type} [CommMonoid β] {n : Nat} (p : Fin n → Prop)
    [DecidablePred p] (g : Fin n → β) (a : β) :
    (List.finRange n).foldl (fun acc i => if p i then acc else acc * g i) a =
      a * ∏ i, if p i then 1 else g i := by
  rw [Fin.prod_univ_def, List.prod_eq_foldl, ← List.foldl_assoc (op := fun x y : β => x * y),
    mul_one, List.foldl_map]
  exact congrArg (fun step => List.foldl step a (List.finRange n))
    (funext fun acc => funext fun i => by rw [mul_ite, mul_one])

/-- Over a commutative monoid, an entry of a product over `dims` is the finite product of the
entries of its fiber. -/
theorem reduce_prod_apply_eq_prod {α : Type} [Storage α] [CommMonoid α] (x : Tensor α s)
    (dims : List (Fin s.rank)) (keepdim : Bool) (o : (s.reduce dims keepdim).Coord) :
    (reduce .prod x dims keepdim) o = ∏ r, x (s.reduceSource dims keepdim o r) := by
  have hfold : ∀ {n : Nat} (f : Fin n → α),
      (List.finRange n).foldl (fun acc i => acc * f i) 1 = ∏ i, f i := fun f => by
    rw [Fin.prod_univ_def, List.prod_eq_foldl, List.foldl_map]
  rw [reduce_prod_apply, hfold]
  exact (Shape.Coord.equivFin _).symm.prod_comp (fun r => x (s.reduceSource dims keepdim o r))

/-- The coordinates of the fiber of `c` other than `c` are read at reduced coordinates other than
`listedCoord dims c`. -/
private theorem prod_fiber_ite_eq {β : Type} [CommMonoid β] (c : s.Coord)
    (g : (s.selectAxes dims).Coord → β) :
    (∏ r, if s.reduceSource dims keepdim
        (broadcastSource (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim) c) r = c
      then 1 else g r) = ∏ r ∈ Finset.univ.erase (listedCoord dims c), g r := by
  rw [← Finset.prod_erase_mul _ _ (Finset.mem_univ (listedCoord dims c)),
    ite_eq_left (reduceSource_broadcastSource_listedCoord (dims := dims) (keepdim := keepdim) c),
    mul_one]
  refine Finset.prod_congr rfl fun r hr => ite_eq_right fun hc => Finset.ne_of_mem_erase hr ?_
  exact (listedCoord_reduceSource _ r).symm.trans (congrArg (listedCoord dims) hc)

end Fibers

/-! ## Sums and means -/

section Sum

variable (dims : List (Fin s.rank)) (keepdim : Bool)

/-- The real sum over `dims`, as a continuous linear map. -/
noncomputable def reduceSumCLM : Tensor ℝ s →L[ℝ] Tensor ℝ (s.reduce dims keepdim) :=
  LinearMap.toContinuousLinearMap
    { toFun := fun x => reduce .sum x dims keepdim
      map_add' := fun x y => Tensor.ext fun o => by
        simp only [reduce_sum_apply_eq_sum, Tensor.add_apply, Finset.sum_add_distrib]
      map_smul' := fun a x => Tensor.ext fun o => by
        simp only [reduce_sum_apply_eq_sum, Tensor.smul_apply, RingHom.id_apply, smul_eq_mul,
          Finset.mul_sum] }

/-- `reduceSumCLM dims keepdim` applied to `x` is `reduce .sum x dims keepdim`. -/
@[simp] theorem reduceSumCLM_apply (x : Tensor ℝ s) :
    reduceSumCLM dims keepdim x = reduce .sum x dims keepdim :=
  rfl

/-- Over the reals, the adjoint of a sum over `dims` is the broadcast back along
`Shape.reduceAxes`. -/
theorem inner_reduce_sum (u : Tensor ℝ s) (δ : Tensor ℝ (s.reduce dims keepdim)) :
    ⟪reduce .sum u dims keepdim, δ⟫ =
      ⟪u, broadcast δ s (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim)⟫ := by
  rw [reduce_sum_eq_broadcastBackward, real_inner_comm, ← inner_broadcast]
  exact real_inner_comm _ _

/-- Over the reals, a mean over `dims` is the sum over `dims` scaled by the inverse of
`meanDenominator (s.selectAxes dims)`. -/
theorem mean_eq_smul (x : Tensor ℝ s) :
    mean x dims keepdim =
      ((meanDenominator (s.selectAxes dims) : ℕ) : ℝ)⁻¹ • reduce .sum x dims keepdim := by
  refine Tensor.ext fun o => ?_
  simp only [mean, Tensor.map_apply, Context.divNat_real, Tensor.smul_apply, smul_eq_mul,
    meanDenominator]
  rw [div_eq_inv_mul]

/-- Over the reals, the stored pullback of a mean is the broadcast back scaled by the inverse of
`meanDenominator (s.selectAxes dims)`. -/
theorem meanBackward_eq_smul (δ : Tensor ℝ (s.reduce dims keepdim)) :
    meanBackward dims keepdim δ =
      ((meanDenominator (s.selectAxes dims) : ℕ) : ℝ)⁻¹ •
        broadcast δ s (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim) := by
  refine Tensor.ext fun c => ?_
  simp only [meanBackward, Tensor.map_apply, Context.divNat_real, Tensor.smul_apply,
    smul_eq_mul, meanDenominator]
  rw [div_eq_inv_mul]

/-- The real mean over `dims`, as a continuous linear map. -/
noncomputable def meanCLM : Tensor ℝ s →L[ℝ] Tensor ℝ (s.reduce dims keepdim) :=
  ((meanDenominator (s.selectAxes dims) : ℕ) : ℝ)⁻¹ • reduceSumCLM dims keepdim

/-- `meanCLM dims keepdim` applied to `x` is `mean x dims keepdim`. -/
@[simp] theorem meanCLM_apply (x : Tensor ℝ s) : meanCLM dims keepdim x = mean x dims keepdim :=
  (mean_eq_smul dims keepdim x).symm

/-- Over the reals, the adjoint of a mean over `dims` is `meanBackward`. -/
theorem inner_mean (u : Tensor ℝ s) (δ : Tensor ℝ (s.reduce dims keepdim)) :
    ⟪mean u dims keepdim, δ⟫ = ⟪u, meanBackward dims keepdim δ⟫ := by
  rw [mean_eq_smul, meanBackward_eq_smul, real_inner_smul_left, real_inner_smul_right,
    inner_reduce_sum]

/-- Over the reals, the adjoint of the sum over `dims` of a tangent scaled entrywise by `w` scales
the broadcast back entrywise by `w`. -/
theorem inner_reduce_sum_slopeCLM (w : s.Coord → ℝ) (u : Tensor ℝ s)
    (δ : Tensor ℝ (s.reduce dims keepdim)) :
    ⟪reduce .sum (Tensor.slopeCLM w u) dims keepdim, δ⟫ =
      ⟪u, Tensor.slopeCLM w (broadcast δ s (s.reduceAxes dims keepdim)
        (s.reduce_broadcastDims dims keepdim))⟫ := by
  rw [inner_reduce_sum]
  simp only [inner_eq_sum, Op.slopeCLM_apply]
  exact Finset.sum_congr rfl fun c _ => by ring

end Sum

/-! ## Products -/

section Prod

variable (dims : List (Fin s.rank)) (keepdim : Bool)

/-- The partial derivative of a real product over `dims` at `x` in the entry `c`, the product of
the other entries of the fiber of `c`. -/
noncomputable def reduceProdSlope (x : Tensor ℝ s) (c : s.Coord) : ℝ :=
  ∏ r ∈ Finset.univ.erase (listedCoord dims c),
    x (s.reduceSource dims keepdim
      (broadcastSource (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim) c) r)

/-- At the entry read at `o` and `r`, `reduceProdSlope` is the product of the entries of the fiber
of `o` read at the reduced coordinates other than `r`. -/
theorem reduceProdSlope_reduceSource (x : Tensor ℝ s) (o : (s.reduce dims keepdim).Coord)
    (r : (s.selectAxes dims).Coord) :
    reduceProdSlope dims keepdim x (s.reduceSource dims keepdim o r) =
      ∏ r' ∈ Finset.univ.erase r, x (s.reduceSource dims keepdim o r') := by
  rw [reduceProdSlope, listedCoord_reduceSource, broadcastSource_reduceSource]

/-- The derivative of the real product over `dims` at `x`: the sum over `dims` of the tangent
scaled entrywise by `reduceProdSlope`. -/
noncomputable def reduceProdDerivCLM (x : Tensor ℝ s) :
    Tensor ℝ s →L[ℝ] Tensor ℝ (s.reduce dims keepdim) :=
  (reduceSumCLM dims keepdim).comp (Tensor.slopeCLM (reduceProdSlope dims keepdim x))

/-- `reduceProdDerivCLM dims keepdim x` applied to `v` is the sum over `dims` of `v` scaled
entrywise by `reduceProdSlope`. -/
@[simp] theorem reduceProdDerivCLM_apply (x v : Tensor ℝ s) :
    reduceProdDerivCLM dims keepdim x v =
      reduce .sum (Tensor.slopeCLM (reduceProdSlope dims keepdim x) v) dims keepdim :=
  rfl

/-- The real product over `dims` has derivative `reduceProdDerivCLM dims keepdim x` at every `x`. -/
theorem hasFDerivAt_reduce_prod (x : Tensor ℝ s) :
    HasFDerivAt (fun y : Tensor ℝ s => reduce .prod y dims keepdim)
      (reduceProdDerivCLM dims keepdim x) x := by
  have hc : ∀ o : (s.reduce dims keepdim).Coord,
      HasFDerivAt (fun y : Tensor ℝ s => (reduce .prod y dims keepdim) o)
        (∑ r, (∏ r' ∈ Finset.univ.erase r, x (s.reduceSource dims keepdim o r')) •
          coordinateCLM (s.reduceSource dims keepdim o r)) x := fun o => by
    have h := HasFDerivAt.finsetProd (u := Finset.univ) (x := x)
      fun r _ => (coordinateCLM (s.reduceSource dims keepdim o r)).hasFDerivAt
    simp only [coordinateCLM_apply] at h
    simpa only [reduce_prod_apply_eq_prod] using h
  refine (hasFDerivAt_of_coordinates (fun y : Tensor ℝ s => reduce .prod y dims keepdim) _ x
    hc).congr_fderiv ?_
  refine ContinuousLinearMap.ext fun v => Tensor.ext fun o => ?_
  rw [assemble_apply, reduceProdDerivCLM_apply, reduce_sum_apply_eq_sum, sum_apply]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [IsSMulApply.smul_apply, coordinateCLM_apply, smul_eq_mul, Op.slopeCLM_apply,
    reduceProdSlope_reduceSource]

/-- Over the reals, the stored pullback of a product over `dims` at `x` scales the broadcast back
of the gradient entrywise by `reduceProdSlope`. -/
theorem reduceBackward_prod (x : Tensor ℝ s)
    (h : ReduceOp.prod = .max ∨ ReduceOp.prod = .min → ∀ d ∈ dims, 0 < s.extent d)
    (δ : Tensor ℝ (s.reduce dims keepdim)) :
    reduceBackward .prod x dims keepdim h δ =
      Tensor.slopeCLM (reduceProdSlope dims keepdim x)
        (broadcast δ s (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim)) := by
  refine Tensor.ext fun c => ?_
  simp only [reduceBackward, Tensor.get_ofCoordFn, Op.slopeCLM_apply]
  rw [List.foldl_map, foldl_mul_ite_eq_prod, mul_comm]
  congr 1
  refine ((Shape.Coord.equivFin _).symm.prod_comp (fun r =>
    if s.reduceSource dims keepdim (broadcastSource (s.reduceAxes dims keepdim)
      (s.reduce_broadcastDims dims keepdim) c) r = c then 1
    else x (s.reduceSource dims keepdim (broadcastSource (s.reduceAxes dims keepdim)
      (s.reduce_broadcastDims dims keepdim) c) r))).trans ?_
  exact prod_fiber_ite_eq c _

/-- Over the reals, a product over `dims` has at `x` the derivative `reduceProdDerivCLM` and the
stored pullback `reduceBackward .prod`. -/
theorem hasPullbackAt_reduce_prod (x : Tensor ℝ s) :
    HasPullbackAt (fun y : Tensor ℝ s => reduce .prod y dims keepdim)
      (reduceProdDerivCLM dims keepdim x) (fun δ => reduceBackward .prod x dims keepdim (by simp) δ)
      x where
  hasFDerivAt := hasFDerivAt_reduce_prod dims keepdim x
  inner_eq u δ := by
    rw [reduceProdDerivCLM_apply, inner_reduce_sum_slopeCLM, reduceBackward_prod]

end Prod

/-! ## Maxima and minima -/

section Extremum

variable (dims : List (Fin s.rank)) (keepdim : Bool)

/-- Over the reals, an entry ties an extremum exactly when they are equal. -/
private theorem isExtremumTie_real {a b : ℝ} : isExtremumTie a b = true ↔ a = b := by
  simp [isExtremumTie]

/-- Over the reals, an entry ties a negated extremum exactly when its negation ties the
extremum. -/
private theorem isExtremumTie_neg (a b : ℝ) : isExtremumTie a (-b) = isExtremumTie (-a) b :=
  Bool.eq_iff_iff.mpr (by rw [isExtremumTie_real, isExtremumTie_real]; exact neg_eq_iff_eq_neg.symm)

/-- In a fiber whose entry read at `r` differs from all its other entries, exactly one entry ties
the entry read at `r`. -/
private theorem countP_fiber_eq_one (x : Tensor ℝ s) (o : (s.reduce dims keepdim).Coord)
    (r : (s.selectAxes dims).Coord)
    (hr : ∀ r', r' ≠ r →
      x (s.reduceSource dims keepdim o r') ≠ x (s.reduceSource dims keepdim o r)) :
    ((List.finRange (Shape.size (s.selectAxes dims))).map fun i =>
        s.reduceSource dims keepdim o (Shape.Coord.unlinearize i)).countP
      (fun source => isExtremumTie (x source) (x (s.reduceSource dims keepdim o r))) = 1 := by
  have hunl : Shape.Coord.unlinearize (Shape.Coord.equivFin (s.selectAxes dims) r) = r :=
    (Shape.Coord.equivFin _).symm_apply_apply r
  rw [List.countP_map]
  refine (List.countP_congr fun i _ => ?_).trans (List.count_eq_one_of_mem
    (List.nodup_finRange _) (List.mem_finRange (Shape.Coord.equivFin (s.selectAxes dims) r)))
  show isExtremumTie (x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i)))
      (x (s.reduceSource dims keepdim o r)) = true ↔
    (i == Shape.Coord.equivFin (s.selectAxes dims) r) = true
  rw [isExtremumTie_real, beq_iff_eq]
  constructor
  · intro he
    by_contra hne
    refine hr _ (fun hi => hne ?_) he
    rw [← hi]
    exact ((Shape.Coord.equivFin _).apply_symm_apply i).symm
  · intro he
    rw [he, hunl]

/-- Over the reals, the entries of the fiber of `o` that tie `v` are as many as the reduced
coordinates `q` at which the fiber of `o` reads `v`. -/
private theorem countP_fiber_eq_card (x : Tensor ℝ s) (o : (s.reduce dims keepdim).Coord)
    (v : ℝ) :
    ((List.finRange (Shape.size (s.selectAxes dims))).map fun i =>
        s.reduceSource dims keepdim o (Shape.Coord.unlinearize i)).countP
      (fun source => isExtremumTie (x source) v) =
      (Finset.univ.filter fun q => x (s.reduceSource dims keepdim o q) = v).card := by
  rw [List.countP_map]
  refine (List.countP_congr (q := fun i =>
    decide (x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i)) = v))
    fun i _ => ?_).trans ?_
  · show isExtremumTie (x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i))) v = true ↔
      decide (x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i)) = v) = true
    rw [isExtremumTie_real, decide_eq_true_iff]
  · rw [← (List.nodup_finRange _).card_eq_countP (P := fun i =>
      x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i)) = v), List.toFinset_finRange]
    exact Finset.card_equiv (Shape.Coord.equivFin _).symm fun i => by
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      rfl

/-- A left fold of `max` from a value at most `v j`, over a list in which every value is at most
`v j`, is `v j` when `j` is in the list or the initial value is `v j`. -/
private theorem foldl_max_eq {ι : Type} (v : ι → ℝ) (j : ι) (hv : ∀ i, v i ≤ v j) :
    ∀ (l : List ι) (a : ℝ), a ≤ v j → (j ∈ l ∨ a = v j) →
      l.foldl (fun acc i => max acc (v i)) a = v j
  | [], _, _, h => h.resolve_left (by simp)
  | i :: l, a, ha, h => by
    rw [List.foldl_cons]
    refine foldl_max_eq v j hv l _ (max_le ha (hv i)) ?_
    rcases h with h | h
    · rcases List.mem_cons.mp h with h | h
      · exact Or.inr (by rw [← h]; exact max_eq_right ha)
      · exact Or.inl h
    · exact Or.inr (by rw [h]; exact max_eq_left (hv i))

/-- A left fold of `min` is the negated left fold of `max` over the negated values. -/
private theorem foldl_min_eq_neg {ι : Type} (v : ι → ℝ) (l : List ι) (a : ℝ) :
    l.foldl (fun acc i => min acc (v i)) a = -l.foldl (fun acc i => max acc (-v i)) (-a) := by
  rw [List.foldl_hom Neg.neg (g₁ := fun acc i => min acc (v i))
    (g₂ := fun acc i => max acc (-v i)) fun a i => max_neg_neg a (v i), neg_neg]

/-- Where the entry read at `r` is a largest entry of the fiber of `o`, the real maximum over `dims`
at `o` is that entry. -/
theorem reduce_max_apply_of_le (x : Tensor ℝ s) (hpos : ∀ d ∈ dims, 0 < s.extent d)
    (o : (s.reduce dims keepdim).Coord) (r : (s.selectAxes dims).Coord)
    (hr : ∀ q, x (s.reduceSource dims keepdim o q) ≤ x (s.reduceSource dims keepdim o r)) :
    (reduce .max x dims keepdim fun _ => hpos) o = x (s.reduceSource dims keepdim o r) := by
  have hunl : Shape.Coord.unlinearize (Shape.Coord.equivFin (s.selectAxes dims) r) = r :=
    (Shape.Coord.equivFin _).symm_apply_apply r
  have hv : ∀ i, x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i)) ≤
      x (s.reduceSource dims keepdim o
        (Shape.Coord.unlinearize (Shape.Coord.equivFin (s.selectAxes dims) r))) :=
    fun i => by
      rw [hunl]
      exact hr _
  rw [reduce_max_apply_of_maximum_self fun _ => by rw [Context.maximum_real, max_self]]
  simp only [Context.maximum_real]
  rw [foldl_max_eq (fun i => x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i))) _ hv
    _ _ (hv _) (Or.inl (List.mem_finRange _)), hunl]

/-- Where the entry read at `r` is larger than every other entry of the fiber of `o`, the real
maximum over `dims` at `o` is that entry. -/
theorem reduce_max_apply_of_lt (x : Tensor ℝ s) (hpos : ∀ d ∈ dims, 0 < s.extent d)
    (o : (s.reduce dims keepdim).Coord) (r : (s.selectAxes dims).Coord)
    (hr : ∀ r', r' ≠ r →
      x (s.reduceSource dims keepdim o r') < x (s.reduceSource dims keepdim o r)) :
    (reduce .max x dims keepdim fun _ => hpos) o = x (s.reduceSource dims keepdim o r) :=
  reduce_max_apply_of_le dims keepdim x hpos o r fun q => by
    by_cases hq : q = r
    · rw [hq]
    · exact (hr q hq).le

/-- Over the reals, a minimum over `dims` is the negated maximum of the negated input, so the
derivative, the points of differentiability and the stored pullback of a minimum are those of the
maximum at `-x`. -/
theorem reduce_min_eq_neg (x : Tensor ℝ s) (hpos : ∀ d ∈ dims, 0 < s.extent d) :
    (reduce .min x dims keepdim fun _ => hpos) = -reduce .max (-x) dims keepdim fun _ => hpos := by
  refine Tensor.ext fun o => ?_
  rw [Tensor.neg_apply, reduce_min_apply, reduce_max_apply]
  simp only [Context.minimum_real, Context.maximum_real, Tensor.neg_apply]
  exact foldl_min_eq_neg _ _ _

variable {dims keepdim} in
/-- Every fiber of `x` has an entry smaller than all its other entries exactly when every fiber of
`-x` has an entry larger than all its other entries. -/
private theorem uniqueMin_iff {x : Tensor ℝ s} :
    (∀ o, ∃ r, ∀ r', r' ≠ r →
      x (s.reduceSource dims keepdim o r) < x (s.reduceSource dims keepdim o r')) ↔
    ∀ o, ∃ r, ∀ r', r' ≠ r →
      (-x) (s.reduceSource dims keepdim o r') < (-x) (s.reduceSource dims keepdim o r) := by
  simp only [Tensor.neg_apply, neg_lt_neg_iff]

/-- The weight of the entry `c` in `reduceMaxDerivCLM`, which is the derivative of a real maximum
over `dims` at `x` when every fiber of `x` has a unique largest entry (`hasFDerivAt_reduce_max`):
one if `x c` is larger than every other entry of the fiber of `c`, zero otherwise. At `-x` it weighs
the unique smallest entries of `x`. -/
noncomputable def reduceMaxSlope (x : Tensor ℝ s) (c : s.Coord) : ℝ :=
  if ∀ r, r ≠ listedCoord dims c → x (s.reduceSource dims keepdim
      (broadcastSource (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim) c) r) <
      x c then 1 else 0

/-- At the entry read at `o` and `r`, `reduceMaxSlope` is one if that entry is larger than every
other entry of the fiber of `o`, zero otherwise. -/
theorem reduceMaxSlope_reduceSource (x : Tensor ℝ s) (o : (s.reduce dims keepdim).Coord)
    (r : (s.selectAxes dims).Coord) :
    reduceMaxSlope dims keepdim x (s.reduceSource dims keepdim o r) =
      if ∀ r', r' ≠ r →
        x (s.reduceSource dims keepdim o r') < x (s.reduceSource dims keepdim o r)
      then 1 else 0 := by
  rw [reduceMaxSlope, listedCoord_reduceSource, broadcastSource_reduceSource]

/-- The sum over `dims` of the tangent scaled entrywise by `reduceMaxSlope`, which is the
derivative of the real maximum at inputs whose fibers have unique largest entries
(`hasFDerivAt_reduce_max`). At `-x` it is the derivative of the real minimum at `x`
(`hasFDerivAt_reduce_min`). -/
noncomputable def reduceMaxDerivCLM (x : Tensor ℝ s) :
    Tensor ℝ s →L[ℝ] Tensor ℝ (s.reduce dims keepdim) :=
  (reduceSumCLM dims keepdim).comp (Tensor.slopeCLM (reduceMaxSlope dims keepdim x))

/-- `reduceMaxDerivCLM dims keepdim x` applied to `v` is the sum over `dims` of `v` scaled entrywise
by `reduceMaxSlope`. -/
@[simp] theorem reduceMaxDerivCLM_apply (x v : Tensor ℝ s) :
    reduceMaxDerivCLM dims keepdim x v =
      reduce .sum (Tensor.slopeCLM (reduceMaxSlope dims keepdim x) v) dims keepdim :=
  rfl

/-- At a real input each of whose fibers has an entry larger than all its other entries, the
maximum over `dims` has derivative `reduceMaxDerivCLM dims keepdim x`. -/
theorem hasFDerivAt_reduce_max (x : Tensor ℝ s) (hpos : ∀ d ∈ dims, 0 < s.extent d)
    (hx : ∀ o, ∃ r, ∀ r', r' ≠ r →
      x (s.reduceSource dims keepdim o r') < x (s.reduceSource dims keepdim o r)) :
    HasFDerivAt (fun y : Tensor ℝ s => reduce .max y dims keepdim fun _ => hpos)
      (reduceMaxDerivCLM dims keepdim x) x := by
  choose m hm using hx
  have hev : ∀ᶠ y in nhds x, ∀ o r, r ≠ m o →
      y (s.reduceSource dims keepdim o r) < y (s.reduceSource dims keepdim o (m o)) := by
    refine Filter.eventually_all.mpr fun o => Filter.eventually_all.mpr fun r => ?_
    by_cases hr : r = m o
    · exact Filter.Eventually.of_forall fun _ h => absurd hr h
    · exact ((coordinateCLM (s.reduceSource dims keepdim o r)).continuous.continuousAt.eventually_lt
        (coordinateCLM (s.reduceSource dims keepdim o (m o))).continuous.continuousAt
        (hm o r hr)).mono fun _ hy _ => hy
  refine ((Tensor.pullCLM fun o =>
    s.reduceSource dims keepdim o (m o)).hasFDerivAt.congr_of_eventuallyEq ?_).congr_fderiv ?_
  · filter_upwards [hev] with y hy
    refine Tensor.ext fun o => ?_
    rw [Tensor.pullCLM_apply, Tensor.pull_apply]
    exact reduce_max_apply_of_lt dims keepdim y hpos o (m o) (hy o)
  · refine ContinuousLinearMap.ext fun v => Tensor.ext fun o => ?_
    rw [Tensor.pullCLM_apply, Tensor.pull_apply, reduceMaxDerivCLM_apply, reduce_sum_apply_eq_sum]
    refine Eq.trans ?_ (Fintype.sum_eq_single (m o) fun r hr => ?_).symm
    · rw [Op.slopeCLM_apply, reduceMaxSlope_reduceSource, ite_eq_left (hm o), one_mul]
    · rw [Op.slopeCLM_apply, reduceMaxSlope_reduceSource,
        ite_eq_right fun hall => lt_asymm (hm o r hr) (hall (m o) (Ne.symm hr)), zero_mul]

/-- At a real input each of whose fibers has an entry smaller than all its other entries, the
minimum over `dims` has derivative `reduceMaxDerivCLM dims keepdim (-x)`. -/
theorem hasFDerivAt_reduce_min (x : Tensor ℝ s) (hpos : ∀ d ∈ dims, 0 < s.extent d)
    (hx : ∀ o, ∃ r, ∀ r', r' ≠ r →
      x (s.reduceSource dims keepdim o r) < x (s.reduceSource dims keepdim o r')) :
    HasFDerivAt (fun y : Tensor ℝ s => reduce .min y dims keepdim fun _ => hpos)
      (reduceMaxDerivCLM dims keepdim (-x)) x := by
  simp only [reduce_min_eq_neg dims keepdim _ hpos]
  refine ((hasFDerivAt_reduce_max dims keepdim (-x) hpos (uniqueMin_iff.mp
    hx)).comp x (hasFDerivAt_id x).neg).neg.congr_fderiv (ContinuousLinearMap.ext fun v => ?_)
  simp only [IsNegApply.neg_apply, ContinuousLinearMap.comp_apply, ContinuousLinearMap.id_apply,
    map_neg, neg_neg]

/-- Moving an input along the tensor that is one at the entry read at `o` and `r` and zero
elsewhere moves only that entry of the fiber of `o`. -/
private theorem exists_fiber_line (x : Tensor ℝ s) (o : (s.reduce dims keepdim).Coord)
    (r : (s.selectAxes dims).Coord) :
    ∃ e : Tensor ℝ s, ∀ (t : ℝ) q, (x + t • e) (s.reduceSource dims keepdim o q) =
      x (s.reduceSource dims keepdim o q) + if q = r then t else 0 := by
  refine ⟨(coordinateEquiv s).symm fun c => if c = s.reduceSource dims keepdim o r then 1 else 0,
    fun t q => ?_⟩
  rw [← coordinateCLM_apply (s.reduceSource dims keepdim o q) (x + t • _), map_add, map_smul,
    coordinateCLM_apply, coordinateCLM_apply, coordinateEquiv_symm_apply, smul_eq_mul]
  by_cases hq : q = r
  · rw [ite_eq_left (congrArg (s.reduceSource dims keepdim o) hq), ite_eq_left hq, mul_one]
  · rw [ite_eq_right fun h => hq ((listedCoord_reduceSource o q).symm.trans
      ((congrArg (listedCoord dims) h).trans (listedCoord_reduceSource o r))), ite_eq_right hq,
      mul_zero]

/-- A real maximum over `dims` is not differentiable at an input with a fiber whose largest entry,
read at `r`, is also read at another `r'`. -/
theorem not_differentiableAt_reduce_max (x : Tensor ℝ s) (hpos : ∀ d ∈ dims, 0 < s.extent d)
    (o : (s.reduce dims keepdim).Coord) {r r' : (s.selectAxes dims).Coord} (hne : r' ≠ r)
    (hle : ∀ q, x (s.reduceSource dims keepdim o q) ≤ x (s.reduceSource dims keepdim o r))
    (heq : x (s.reduceSource dims keepdim o r') = x (s.reduceSource dims keepdim o r)) :
    ¬ DifferentiableAt ℝ (fun y : Tensor ℝ s => reduce .max y dims keepdim fun _ => hpos) x := by
  intro hd
  obtain ⟨e, hy⟩ := exists_fiber_line dims keepdim x o r
  have hline : ∀ t : ℝ, (reduce .max (x + t • e) dims keepdim fun _ => hpos) o =
      x (s.reduceSource dims keepdim o r) + max t 0 := fun t => by
    rcases le_total 0 t with ht | ht
    · have hm : ∀ q, (x + t • e) (s.reduceSource dims keepdim o q) ≤
          (x + t • e) (s.reduceSource dims keepdim o r) := fun q => by
        rw [hy, hy, ite_eq_left rfl]
        by_cases hq : q = r
        · exact le_of_eq (by rw [ite_eq_left hq, hq])
        · rw [ite_eq_right hq, add_zero]
          linarith [hle q]
      rw [reduce_max_apply_of_le dims keepdim _ hpos o r hm, hy, ite_eq_left rfl, max_eq_left ht]
    · have hm : ∀ q, (x + t • e) (s.reduceSource dims keepdim o q) ≤
          (x + t • e) (s.reduceSource dims keepdim o r') := fun q => by
        rw [hy, hy, ite_eq_right hne, add_zero, heq]
        by_cases hq : q = r
        · rw [ite_eq_left hq, hq]
          linarith
        · rw [ite_eq_right hq, add_zero]
          exact hle q
      rw [reduce_max_apply_of_le dims keepdim _ hpos o r' hm, hy, ite_eq_right hne, add_zero, heq,
        max_eq_right ht, add_zero]
  have hd0 : DifferentiableAt ℝ (fun y : Tensor ℝ s => reduce .max y dims keepdim fun _ => hpos)
      (x + (0 : ℝ) • e) := by
    rwa [zero_smul, add_zero]
  have hl : DifferentiableAt ℝ (fun t : ℝ => x + t • e) 0 := by fun_prop
  have hg : DifferentiableAt ℝ (fun t : ℝ => x (s.reduceSource dims keepdim o r) + max t 0) 0 :=
    (DifferentiableAt.fun_comp' (0 : ℝ) (coordinateCLM o).differentiableAt
      (DifferentiableAt.fun_comp' (f := fun t : ℝ => x + t • e) (0 : ℝ) hd0
        hl)).congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => (hline t).symm)
  refine not_differentiableAt_abs_zero ?_
  have habs : ((fun t => |t|) : ℝ → ℝ) = fun t =>
      2 * (x (s.reduceSource dims keepdim o r) + max t 0) -
        2 * x (s.reduceSource dims keepdim o r) - t := funext fun t => by
    rcases le_total 0 t with ht | ht
    · rw [abs_of_nonneg ht, max_eq_left ht]
      ring
    · rw [abs_of_nonpos ht, max_eq_right ht]
      ring
  show DifferentiableAt ℝ (fun t : ℝ => |t|) 0
  rw [habs]
  exact ((hg.const_mul 2).sub_const _).sub differentiableAt_id

variable {dims keepdim} in
/-- A real minimum over `dims` is differentiable at `x` exactly when the maximum is differentiable
at `-x`. -/
private theorem differentiableAt_reduce_min_iff_max {x : Tensor ℝ s}
    {hpos : ∀ d ∈ dims, 0 < s.extent d} :
    DifferentiableAt ℝ (fun y : Tensor ℝ s => reduce .min y dims keepdim fun _ => hpos) x ↔
      DifferentiableAt ℝ (fun y : Tensor ℝ s => reduce .max y dims keepdim fun _ => hpos) (-x) := by
  simp only [reduce_min_eq_neg dims keepdim _ hpos, differentiableAt_fun_neg_iff]
  exact (ContinuousLinearEquiv.neg ℝ).comp_right_differentiableAt_iff
    (f := fun y : Tensor ℝ s => reduce .max y dims keepdim fun _ => hpos)

/-- A real minimum over `dims` is not differentiable at an input with a fiber whose smallest
entry, read at `r`, is also read at another `r'`. -/
theorem not_differentiableAt_reduce_min (x : Tensor ℝ s) (hpos : ∀ d ∈ dims, 0 < s.extent d)
    (o : (s.reduce dims keepdim).Coord) {r r' : (s.selectAxes dims).Coord} (hne : r' ≠ r)
    (hle : ∀ q, x (s.reduceSource dims keepdim o r) ≤ x (s.reduceSource dims keepdim o q))
    (heq : x (s.reduceSource dims keepdim o r') = x (s.reduceSource dims keepdim o r)) :
    ¬ DifferentiableAt ℝ (fun y : Tensor ℝ s => reduce .min y dims keepdim fun _ => hpos) x := by
  rw [differentiableAt_reduce_min_iff_max]
  exact not_differentiableAt_reduce_max dims keepdim (-x) hpos o hne
    (fun q => by simpa only [Tensor.neg_apply, neg_le_neg_iff] using hle q)
    (by simp only [Tensor.neg_apply, heq])

variable {dims keepdim} in
/-- A real maximum over `dims` is differentiable at `x` exactly when every fiber of `x` has an
entry larger than all its other entries. -/
theorem differentiableAt_reduce_max_iff {x : Tensor ℝ s} (hpos : ∀ d ∈ dims, 0 < s.extent d) :
    DifferentiableAt ℝ (fun y : Tensor ℝ s => reduce .max y dims keepdim fun _ => hpos) x ↔
      ∀ o, ∃ r, ∀ r', r' ≠ r →
        x (s.reduceSource dims keepdim o r') < x (s.reduceSource dims keepdim o r) := by
  refine ⟨fun hd o => ?_, fun hx =>
    (hasFDerivAt_reduce_max dims keepdim x hpos hx).differentiableAt⟩
  obtain ⟨r, -, hr⟩ := Finset.exists_max_image Finset.univ
    (fun q => x (s.reduceSource dims keepdim o q))
    ⟨Shape.Coord.unlinearize ⟨0, Shape.size_selectAxes_pos hpos⟩, Finset.mem_univ _⟩
  exact ⟨r, fun r' hr' => (hr r' (Finset.mem_univ _)).lt_of_ne fun heq =>
    not_differentiableAt_reduce_max dims keepdim x hpos o hr' (fun q => hr q (Finset.mem_univ _))
      heq hd⟩

variable {dims keepdim} in
/-- A real minimum over `dims` is differentiable at `x` exactly when every fiber of `x` has an
entry smaller than all its other entries. -/
theorem differentiableAt_reduce_min_iff {x : Tensor ℝ s} (hpos : ∀ d ∈ dims, 0 < s.extent d) :
    DifferentiableAt ℝ (fun y : Tensor ℝ s => reduce .min y dims keepdim fun _ => hpos) x ↔
      ∀ o, ∃ r, ∀ r', r' ≠ r →
        x (s.reduceSource dims keepdim o r) < x (s.reduceSource dims keepdim o r') := by
  rw [differentiableAt_reduce_min_iff_max, differentiableAt_reduce_max_iff, uniqueMin_iff]

/-- An entry of the stored pullback of a real maximum, with the fiber read through
`broadcastSource`. -/
private theorem reduceBackward_max_apply (x : Tensor ℝ s)
    (h : ReduceOp.max = .max ∨ ReduceOp.max = .min → ∀ d ∈ dims, 0 < s.extent d)
    (δ : Tensor ℝ (s.reduce dims keepdim)) (c : s.Coord) :
    reduceBackward .max x dims keepdim h δ c =
      if isExtremumTie (x c) (broadcast (reduce .max x dims keepdim fun _ => h (Or.inl rfl)) s
          (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim) c) then
        Algebraic.divNat
          (broadcast δ s (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim) c)
          (((List.finRange (Shape.size (s.selectAxes dims))).map fun i =>
              s.reduceSource dims keepdim (broadcastSource (s.reduceAxes dims keepdim)
                (s.reduce_broadcastDims dims keepdim) c) (Shape.Coord.unlinearize i)).countP
            fun source => isExtremumTie (x source)
              (broadcast (reduce .max x dims keepdim fun _ => h (Or.inl rfl)) s
                (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim) c))
      else 0 :=
  Tensor.get_ofCoordFn _ c

/-- An entry of the stored pullback of a real minimum, with the fiber read through
`broadcastSource`. -/
private theorem reduceBackward_min_apply (x : Tensor ℝ s)
    (h : ReduceOp.min = .max ∨ ReduceOp.min = .min → ∀ d ∈ dims, 0 < s.extent d)
    (δ : Tensor ℝ (s.reduce dims keepdim)) (c : s.Coord) :
    reduceBackward .min x dims keepdim h δ c =
      if isExtremumTie (x c) (broadcast (reduce .min x dims keepdim fun _ => h (Or.inr rfl)) s
          (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim) c) then
        Algebraic.divNat
          (broadcast δ s (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim) c)
          (((List.finRange (Shape.size (s.selectAxes dims))).map fun i =>
              s.reduceSource dims keepdim (broadcastSource (s.reduceAxes dims keepdim)
                (s.reduce_broadcastDims dims keepdim) c) (Shape.Coord.unlinearize i)).countP
            fun source => isExtremumTie (x source)
              (broadcast (reduce .min x dims keepdim fun _ => h (Or.inr rfl)) s
                (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim) c))
      else 0 :=
  Tensor.get_ofCoordFn _ c

/-- Over the reals, the stored pullback of a minimum over `dims` at `x` is the stored pullback of
the maximum at `-x`. -/
theorem reduceBackward_min_eq_neg (x : Tensor ℝ s)
    (h : ReduceOp.min = .max ∨ ReduceOp.min = .min → ∀ d ∈ dims, 0 < s.extent d)
    (δ : Tensor ℝ (s.reduce dims keepdim)) :
    reduceBackward .min x dims keepdim h δ =
      reduceBackward .max (-x) dims keepdim (fun _ => h (Or.inr rfl)) δ := by
  refine Tensor.ext fun c => ?_
  rw [reduceBackward_min_apply, reduceBackward_max_apply, reduce_min_eq_neg]
  simp only [broadcast_eq_pull, Tensor.pull_apply, Tensor.neg_apply, isExtremumTie_neg]

/-- At every real input, the stored pullback of a maximum over `dims` gives the entry read at `o`
and `r` the gradient at `o` divided by the number of entries of the fiber of `o` equal to it when it
is a largest entry of that fiber, and zero otherwise. -/
theorem reduceBackward_max_reduceSource (x : Tensor ℝ s)
    (h : ReduceOp.max = .max ∨ ReduceOp.max = .min → ∀ d ∈ dims, 0 < s.extent d)
    (δ : Tensor ℝ (s.reduce dims keepdim)) (o : (s.reduce dims keepdim).Coord)
    (r : (s.selectAxes dims).Coord) :
    reduceBackward .max x dims keepdim h δ (s.reduceSource dims keepdim o r) =
      if ∀ q, x (s.reduceSource dims keepdim o q) ≤ x (s.reduceSource dims keepdim o r) then
        δ o / (Finset.univ.filter fun q =>
          x (s.reduceSource dims keepdim o q) = x (s.reduceSource dims keepdim o r)).card
      else 0 := by
  rw [reduceBackward_max_apply]
  simp only [broadcast_eq_pull, Tensor.pull_apply, broadcastSource_reduceSource]
  obtain ⟨m, -, hm⟩ := Finset.exists_max_image Finset.univ
    (fun q => x (s.reduceSource dims keepdim o q))
    ⟨Shape.Coord.unlinearize ⟨0, Shape.size_selectAxes_pos (h (Or.inl rfl))⟩, Finset.mem_univ _⟩
  rw [reduce_max_apply_of_le dims keepdim x (h (Or.inl rfl)) o m
    (fun q => hm q (Finset.mem_univ _)), countP_fiber_eq_card dims keepdim x o,
    Context.divNat_real]
  by_cases hr : ∀ q, x (s.reduceSource dims keepdim o q) ≤ x (s.reduceSource dims keepdim o r)
  · have he : x (s.reduceSource dims keepdim o r) = x (s.reduceSource dims keepdim o m) :=
      le_antisymm (hm r (Finset.mem_univ _)) (hr m)
    rw [ite_eq_left (isExtremumTie_real.mpr he), ite_eq_left hr, he]
  · have hne : ¬isExtremumTie (x (s.reduceSource dims keepdim o r))
        (x (s.reduceSource dims keepdim o m)) = true := fun ht =>
      hr fun q => (hm q (Finset.mem_univ _)).trans_eq (isExtremumTie_real.mp ht).symm
    rw [ite_eq_right hne, ite_eq_right hr]

/-- At every real input, the stored pullback of a minimum over `dims` gives the entry read at `o`
and `r` the gradient at `o` divided by the number of entries of the fiber of `o` equal to it when it
is a smallest entry of that fiber, and zero otherwise. -/
theorem reduceBackward_min_reduceSource (x : Tensor ℝ s)
    (h : ReduceOp.min = .max ∨ ReduceOp.min = .min → ∀ d ∈ dims, 0 < s.extent d)
    (δ : Tensor ℝ (s.reduce dims keepdim)) (o : (s.reduce dims keepdim).Coord)
    (r : (s.selectAxes dims).Coord) :
    reduceBackward .min x dims keepdim h δ (s.reduceSource dims keepdim o r) =
      if ∀ q, x (s.reduceSource dims keepdim o r) ≤ x (s.reduceSource dims keepdim o q) then
        δ o / (Finset.univ.filter fun q =>
          x (s.reduceSource dims keepdim o q) = x (s.reduceSource dims keepdim o r)).card
      else 0 := by
  rw [reduceBackward_min_eq_neg, reduceBackward_max_reduceSource]
  simp only [Tensor.neg_apply, neg_le_neg_iff, neg_inj]

/-- At a real input each of whose fibers has an entry larger than all its other entries, the
stored pullback of a maximum over `dims` scales the broadcast back of the gradient entrywise by
`reduceMaxSlope`. -/
theorem reduceBackward_max (x : Tensor ℝ s)
    (h : ReduceOp.max = .max ∨ ReduceOp.max = .min → ∀ d ∈ dims, 0 < s.extent d)
    (hx : ∀ o, ∃ r, ∀ r', r' ≠ r →
      x (s.reduceSource dims keepdim o r') < x (s.reduceSource dims keepdim o r))
    (δ : Tensor ℝ (s.reduce dims keepdim)) :
    reduceBackward .max x dims keepdim h δ =
      Tensor.slopeCLM (reduceMaxSlope dims keepdim x)
        (broadcast δ s (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim)) := by
  choose m hm using hx
  refine Tensor.ext fun c => ?_
  obtain ⟨o, r, rfl⟩ : ∃ o r, s.reduceSource dims keepdim o r = c :=
    ⟨_, _, reduceSource_broadcastSource_listedCoord c⟩
  rw [reduceBackward_max_apply, Op.slopeCLM_apply]
  simp only [broadcast_eq_pull, Tensor.pull_apply, broadcastSource_reduceSource]
  rw [reduce_max_apply_of_lt dims keepdim x (h (Or.inl rfl)) o (m o) (hm o),
    reduceMaxSlope_reduceSource]
  by_cases hr : r = m o
  · subst hr
    rw [ite_eq_left (isExtremumTie_real.mpr rfl), ite_eq_left (hm o),
      countP_fiber_eq_one dims keepdim x o (m o) fun r' hr' => (hm o r' hr').ne,
      Context.divNat_real, Nat.cast_one, div_one, one_mul]
  · rw [ite_eq_right fun ht => (hm o r hr).ne (isExtremumTie_real.mp ht),
      ite_eq_right fun hall => lt_asymm (hm o r hr) (hall (m o) (Ne.symm hr)), zero_mul]

/-- Over the reals, a maximum over `dims` at an input each of whose fibers has an entry larger than
all its other entries has the derivative `reduceMaxDerivCLM` and the stored pullback
`reduceBackward .max`. -/
theorem hasPullbackAt_reduce_max (x : Tensor ℝ s) (hpos : ∀ d ∈ dims, 0 < s.extent d)
    (hx : ∀ o, ∃ r, ∀ r', r' ≠ r →
      x (s.reduceSource dims keepdim o r') < x (s.reduceSource dims keepdim o r)) :
    HasPullbackAt (fun y : Tensor ℝ s => reduce .max y dims keepdim fun _ => hpos)
      (reduceMaxDerivCLM dims keepdim x)
      (fun δ => reduceBackward .max x dims keepdim (fun _ => hpos) δ) x where
  hasFDerivAt := hasFDerivAt_reduce_max dims keepdim x hpos hx
  inner_eq u δ := by
    rw [reduceMaxDerivCLM_apply, inner_reduce_sum_slopeCLM, reduceBackward_max dims keepdim x _ hx]

/-- Over the reals, a minimum over `dims` at an input each of whose fibers has an entry smaller
than all its other entries has the derivative `reduceMaxDerivCLM` at `-x` and the stored pullback
`reduceBackward .min`. -/
theorem hasPullbackAt_reduce_min (x : Tensor ℝ s) (hpos : ∀ d ∈ dims, 0 < s.extent d)
    (hx : ∀ o, ∃ r, ∀ r', r' ≠ r →
      x (s.reduceSource dims keepdim o r) < x (s.reduceSource dims keepdim o r')) :
    HasPullbackAt (fun y : Tensor ℝ s => reduce .min y dims keepdim fun _ => hpos)
      (reduceMaxDerivCLM dims keepdim (-x))
      (fun δ => reduceBackward .min x dims keepdim (fun _ => hpos) δ) x where
  hasFDerivAt := hasFDerivAt_reduce_min dims keepdim x hpos hx
  inner_eq u δ := by
    rw [reduceMaxDerivCLM_apply, inner_reduce_sum_slopeCLM, reduceBackward_min_eq_neg,
      reduceBackward_max dims keepdim (-x) _ (uniqueMin_iff.mp hx)]

end Extremum

/-! ## Cumulative sums -/

section Cumsum

variable {α : Type} [Storage α] [AddCommMonoid α]

/-- Over a commutative additive monoid, an entry of `cumsum x dim` is the sum of the entries of
its fiber along `dim` with index at most its own. -/
theorem cumsum_apply_eq_sum (x : Tensor α s) (dim : Fin s.rank) (c : s.Coord) :
    (cumsum x dim) c = ∑ i, if i ≤ Shape.Coord.get c dim then x (Shape.Coord.update c dim i)
      else 0 := by
  have hfold : ∀ {n : Nat} (f : Fin n → α),
      (List.finRange n).foldl (fun acc i => acc + f i) 0 = ∑ i, f i := fun f => by
    rw [Fin.sum_univ_def, List.sum_eq_foldl, List.foldl_map]
  rw [cumsum_apply, foldl_ofFn, hfold, ← Finset.sum_filter]
  have hc := (Shape.Coord.get c dim).isLt
  refine Finset.sum_nbij' (fun i => Fin.castLE hc i)
    (fun j => ⟨min j.val (Shape.Coord.get c dim).val, by omega⟩) ?_ ?_ ?_ ?_ ?_
  · intro i _
    have hi := i.isLt
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Fin.le_iff_val_le_val,
      Fin.val_castLE]
    omega
  · intro j _
    exact Finset.mem_univ _
  · intro i _
    have hi := i.isLt
    exact Fin.ext (by simp only [Fin.val_castLE]; omega)
  · intro j hj
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Fin.le_iff_val_le_val] at hj
    exact Fin.ext (by simp only [Fin.val_castLE]; omega)
  · intro i _
    rfl

omit [AddCommMonoid α] in
/-- Flipping along the single axis `dim` reads the reversed index along `dim`. -/
private theorem flip_singleton_apply (y : Tensor α s) (dim : Fin s.rank) (c : s.Coord) :
    flip y [dim] c = y (Shape.Coord.update c dim (Shape.Coord.get c dim).rev) := by
  rw [flip_apply]
  congr 1
  apply Shape.Coord.ext
  intro d
  rw [Shape.Coord.get_ofFun]
  by_cases hd : d = dim
  · subst hd
    rw [ite_eq_left (List.mem_singleton_self _), Shape.Coord.get_update_self]
  · rw [ite_eq_right fun h => hd (List.mem_singleton.mp h), Shape.Coord.get_update_of_ne _ _ hd]

/-- Over a commutative additive monoid, an entry of `cumsumBackward g dim` is the sum of the
entries of its fiber along `dim` with index at least its own. -/
theorem cumsumBackward_apply_eq_sum (g : Tensor α s) (dim : Fin s.rank) (c : s.Coord) :
    cumsumBackward g dim c =
      ∑ j, if Shape.Coord.get c dim ≤ j then g (Shape.Coord.update c dim j) else 0 := by
  rw [cumsumBackward_apply, flip_singleton_apply, cumsum_apply_eq_sum]
  simp only [flip_singleton_apply, Shape.Coord.update_update, Shape.Coord.get_update_self]
  refine Fintype.sum_equiv Fin.revPerm _ _ fun i => ?_
  rw [Fin.revPerm_apply]
  exact if_congr Fin.le_rev_iff rfl rfl

end Cumsum

/-- The real cumulative sum along `dim`, as a continuous linear map. -/
noncomputable def cumsumCLM (dim : Fin s.rank) : Tensor ℝ s →L[ℝ] Tensor ℝ s :=
  LinearMap.toContinuousLinearMap
    { toFun := fun x => cumsum x dim
      map_add' := fun x y => Tensor.ext fun c => by
        simp only [cumsum_apply_eq_sum, Tensor.add_apply, ← Finset.sum_add_distrib, ite_add_ite,
          add_zero]
      map_smul' := fun a x => Tensor.ext fun c => by
        simp only [cumsum_apply_eq_sum, Tensor.smul_apply, RingHom.id_apply, smul_eq_mul,
          Finset.mul_sum, mul_ite, mul_zero] }

/-- `cumsumCLM dim` applied to `x` is `cumsum x dim`. -/
@[simp] theorem cumsumCLM_apply (dim : Fin s.rank) (x : Tensor ℝ s) :
    cumsumCLM dim x = cumsum x dim :=
  rfl

/-- Over the reals, the adjoint of the cumulative sum along `dim` is `cumsumBackward`. -/
theorem inner_cumsum (dim : Fin s.rank) (u δ : Tensor ℝ s) :
    ⟪cumsum u dim, δ⟫ = ⟪u, cumsumBackward δ dim⟫ := by
  rw [inner_eq_sum, inner_eq_sum]
  simp only [cumsum_apply_eq_sum, cumsumBackward_apply_eq_sum, Finset.sum_mul, Finset.mul_sum,
    ite_mul, mul_ite, zero_mul, mul_zero]
  rw [← Fintype.sum_prod_type', ← Fintype.sum_prod_type']
  have hinv : Function.Involutive fun p : s.Coord × Fin (s.extent dim) =>
      (Shape.Coord.update p.1 dim p.2, Shape.Coord.get p.1 dim) := fun p => by
    simp only [Shape.Coord.update_update, Shape.Coord.update_get, Shape.Coord.get_update_self]
  refine Fintype.sum_equiv (hinv.toPerm _) _ _ fun p => ?_
  simp only [Function.Involutive.coe_toPerm, Shape.Coord.update_update, Shape.Coord.update_get,
    Shape.Coord.get_update_self]

end Tensor

namespace HasPullbackAt

open Tensor

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {s : Shape} {x : E}
  {f : E → Tensor ℝ s} {Df : E →L[ℝ] Tensor ℝ s} {bf : Tensor ℝ s → E}

/-- A sum over `dims`, pulled back by the broadcast back along `Shape.reduceAxes`. -/
@[fun_prop]
theorem reduce_sum (dims : List (Fin s.rank)) (keepdim : Bool) (hf : HasPullbackAt f Df bf x) :
    HasPullbackAt (fun y => Tensor.reduce .sum (f y) dims keepdim)
      ((reduceSumCLM dims keepdim).comp Df)
      (fun δ => bf (Tensor.broadcast δ s (s.reduceAxes dims keepdim)
        (s.reduce_broadcastDims dims keepdim))) x := by
  simpa only [reduceSumCLM_apply] using
    clm (reduceSumCLM dims keepdim)
      (fun δ => Tensor.broadcast δ s (s.reduceAxes dims keepdim)
        (s.reduce_broadcastDims dims keepdim))
      (fun u δ => by rw [reduceSumCLM_apply, inner_reduce_sum]) hf

/-- A real product over `dims`, pulled back by the stored `reduceBackward .prod` at `f x`. -/
@[fun_prop]
theorem reduce_prod (dims : List (Fin s.rank)) (keepdim : Bool) (hf : HasPullbackAt f Df bf x) :
    HasPullbackAt (fun y => Tensor.reduce .prod (f y) dims keepdim)
      ((reduceProdDerivCLM dims keepdim (f x)).comp Df)
      (fun δ => bf (Tensor.reduceBackward .prod (f x) dims keepdim (by simp) δ)) x :=
  (hasPullbackAt_reduce_prod dims keepdim (f x)).comp hf

/-- A real maximum over `dims`, at a point where each fiber of `f x` has an entry larger than all
its other entries, pulled back by the stored `reduceBackward .max` at `f x`. -/
@[fun_prop]
theorem reduce_max (dims : List (Fin s.rank)) (keepdim : Bool)
    (hpos : ∀ d ∈ dims, 0 < s.extent d)
    (hx : ∀ o, ∃ r, ∀ r', r' ≠ r →
      f x (s.reduceSource dims keepdim o r') < f x (s.reduceSource dims keepdim o r))
    (hf : HasPullbackAt f Df bf x) :
    HasPullbackAt (fun y => Tensor.reduce .max (f y) dims keepdim fun _ => hpos)
      ((reduceMaxDerivCLM dims keepdim (f x)).comp Df)
      (fun δ => bf (Tensor.reduceBackward .max (f x) dims keepdim (fun _ => hpos) δ)) x :=
  (hasPullbackAt_reduce_max dims keepdim (f x) hpos hx).comp hf

/-- A real minimum over `dims`, at a point where each fiber of `f x` has an entry smaller than all
its other entries, pulled back by the stored `reduceBackward .min` at `f x`. -/
@[fun_prop]
theorem reduce_min (dims : List (Fin s.rank)) (keepdim : Bool)
    (hpos : ∀ d ∈ dims, 0 < s.extent d)
    (hx : ∀ o, ∃ r, ∀ r', r' ≠ r →
      f x (s.reduceSource dims keepdim o r) < f x (s.reduceSource dims keepdim o r'))
    (hf : HasPullbackAt f Df bf x) :
    HasPullbackAt (fun y => Tensor.reduce .min (f y) dims keepdim fun _ => hpos)
      ((reduceMaxDerivCLM dims keepdim (-f x)).comp Df)
      (fun δ => bf (Tensor.reduceBackward .min (f x) dims keepdim (fun _ => hpos) δ)) x :=
  (hasPullbackAt_reduce_min dims keepdim (f x) hpos hx).comp hf

/-- A mean over `dims`, pulled back by `meanBackward`. -/
@[fun_prop]
theorem mean (dims : List (Fin s.rank)) (keepdim : Bool) (hf : HasPullbackAt f Df bf x) :
    HasPullbackAt (fun y => Tensor.mean (f y) dims keepdim) ((meanCLM dims keepdim).comp Df)
      (fun δ => bf (Tensor.meanBackward dims keepdim δ)) x := by
  simpa only [meanCLM_apply] using
    clm (meanCLM dims keepdim) (meanBackward dims keepdim)
      (fun u δ => by rw [meanCLM_apply, inner_mean]) hf

/-- A cumulative sum along `dim`, pulled back by `cumsumBackward`. -/
@[fun_prop]
theorem cumsum (dim : Fin s.rank) (hf : HasPullbackAt f Df bf x) :
    HasPullbackAt (fun y => Tensor.cumsum (f y) dim) ((cumsumCLM dim).comp Df)
      (fun δ => bf (Tensor.cumsumBackward δ dim)) x := by
  simpa only [cumsumCLM_apply] using
    clm (cumsumCLM dim) (fun δ => cumsumBackward δ dim)
      (fun u δ => by rw [cumsumCLM_apply, inner_cumsum]) hf

end HasPullbackAt

namespace Op

/-! ## Certificates -/

/-- The backward of `Op.cumsum dim order` is the adjoint of the derivative of its forward at every
input, in every order that covers the length of the axis. -/
@[op_cert TorchLean.Op.cumsum derivative]
theorem cumsum_backward_eq_adjoint {s : Shape} (dim : Fin s.rank) (order : Tensor.ReduceOrder)
    (hcov : order.Covers (s.extent dim)) (x δ : Tensor ℝ s) :
    DifferentiableAt ℝ (fun x' =>
        (((Op.cumsum dim order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).forward (x', ())).1) x ∧
    (((Op.cumsum dim order).rule? (α := ℝ)
      |>.get (by cases order <;> rfl)).backward (x, ()) (δ, ())).1 =
      (fderiv ℝ (fun x' =>
        (((Op.cumsum dim order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).forward (x', ())).1) x).adjoint δ := by
  op_deriv [Tensor.cumsum_eq_leftFold_real _ dim hcov]

/-- The backward of `Op.mean dims keepdim order` is the adjoint of the derivative of its forward
at every input, in every order that covers the fiber. -/
@[op_cert TorchLean.Op.mean derivative]
theorem mean_backward_eq_adjoint {s : Shape} (dims : List (Fin s.rank)) (keepdim : Bool)
    (order : Tensor.ReduceOrder) (hcov : order.Covers (Shape.size (s.selectAxes dims)))
    (x : Tensor ℝ s) (δ : Tensor ℝ (s.reduce dims keepdim)) :
    DifferentiableAt ℝ (fun x' =>
        (((Op.mean dims keepdim order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).forward (x', ())).1) x ∧
    (((Op.mean dims keepdim order).rule? (α := ℝ)
      |>.get (by cases order <;> rfl)).backward (x, ()) (δ, ())).1 =
      (fderiv ℝ (fun x' =>
        (((Op.mean dims keepdim order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).forward (x', ())).1) x).adjoint δ := by
  op_deriv [Tensor.mean_eq_leftFold_real _ dims keepdim hcov]

/-- The backward of `Op.reduce op dims keepdim h order` is the adjoint of the derivative of its
forward at `x`, in every order that covers the fiber, for a sum or a product at every input. For a
maximum (a minimum) we assume that every fiber of `x` has an entry larger (smaller) than all its
other entries, which is exactly where the forward is differentiable
(`differentiableAt_reduce_max_iff`, `differentiableAt_reduce_min_iff`). -/
@[op_cert TorchLean.Op.reduce derivative]
theorem reduce_backward_eq_adjoint {s : Shape} (op : Tensor.ReduceOp) (dims : List (Fin s.rank))
    (keepdim : Bool) (h : op = .max ∨ op = .min → ∀ d ∈ dims, 0 < s.extent d)
    (order : Tensor.ReduceOrder) (hcov : order.Covers (Shape.size (s.selectAxes dims)))
    (x : Tensor ℝ s)
    (hmax : op = .max → ∀ o, ∃ r, ∀ r', r' ≠ r →
      x (s.reduceSource dims keepdim o r') < x (s.reduceSource dims keepdim o r))
    (hmin : op = .min → ∀ o, ∃ r, ∀ r', r' ≠ r →
      x (s.reduceSource dims keepdim o r) < x (s.reduceSource dims keepdim o r'))
    (δ : Tensor ℝ (s.reduce dims keepdim)) :
    DifferentiableAt ℝ (fun x' =>
        (((Op.reduce op dims keepdim h order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).forward (x', ())).1) x ∧
    (((Op.reduce op dims keepdim h order).rule? (α := ℝ)
      |>.get (by cases order <;> rfl)).backward (x, ()) (δ, ())).1 =
      (fderiv ℝ (fun x' =>
        (((Op.reduce op dims keepdim h order).rule? (α := ℝ)
          |>.get (by cases order <;> rfl)).forward (x', ())).1) x).adjoint δ := by
  simp only [Op.rule?_reduce, Option.get_some]
  cases op with
  | sum =>
    simp only [Tensor.reduce_sum_eq_leftFold_real _ dims keepdim hcov]
    apply HasPullbackAt.derivCert
    · fun_prop
    · rfl
  | prod => op_deriv [Tensor.reduce_prod_eq_leftFold_real _ dims keepdim hcov]
  | max =>
    simp only [Tensor.reduce_max_eq_leftFold_real _ dims keepdim (h (Or.inl rfl)) hcov]
    exact HasPullbackAt.derivCert
      (Tensor.hasPullbackAt_reduce_max dims keepdim x (h (Or.inl rfl)) (hmax rfl)) rfl
  | min =>
    simp only [Tensor.reduce_min_eq_leftFold_real _ dims keepdim (h (Or.inr rfl)) hcov]
    exact HasPullbackAt.derivCert
      (Tensor.hasPullbackAt_reduce_min dims keepdim x (h (Or.inr rfl)) (hmin rfl)) rfl

/-- At every real input, the stored backward of a maximum (a minimum) over `dims` gives the entry
read at `o` and `r` the value `δ o` divided by the number of entries of the fiber of `o` equal to it
when it is a largest (smallest) entry of that fiber, and zero otherwise. At a tie the tied entries
thus split `δ o` evenly, so `x = (1, 1)` reduced over its one axis with `δ = 1` gets
`(1 / 2, 1 / 2)`. -/
@[op_cert TorchLean.Op.reduce convention]
theorem reduce_backward_eq {s : Shape} (op : Tensor.ReduceOp) (dims : List (Fin s.rank))
    (keepdim : Bool) (h : op = .max ∨ op = .min → ∀ d ∈ dims, 0 < s.extent d)
    (order : Tensor.ReduceOrder) (x : Tensor ℝ s)
    (δ : Tensor ℝ (s.reduce dims keepdim)) (o : (s.reduce dims keepdim).Coord)
    (r : (s.selectAxes dims).Coord) :
    (op = .max →
      (((Op.reduce op dims keepdim h order).rule? (α := ℝ)
        |>.get (by cases order <;> rfl)).backward (x, ()) (δ, ())).1
          (s.reduceSource dims keepdim o r) =
        if ∀ q, x (s.reduceSource dims keepdim o q) ≤ x (s.reduceSource dims keepdim o r) then
          δ o / (Finset.univ.filter fun q =>
            x (s.reduceSource dims keepdim o q) = x (s.reduceSource dims keepdim o r)).card
        else 0) ∧
    (op = .min →
      (((Op.reduce op dims keepdim h order).rule? (α := ℝ)
        |>.get (by cases order <;> rfl)).backward (x, ()) (δ, ())).1
          (s.reduceSource dims keepdim o r) =
        if ∀ q, x (s.reduceSource dims keepdim o r) ≤ x (s.reduceSource dims keepdim o q) then
          δ o / (Finset.univ.filter fun q =>
            x (s.reduceSource dims keepdim o q) = x (s.reduceSource dims keepdim o r)).card
        else 0) := by
  simp only [Op.rule?_reduce, Option.get_some]
  constructor
  · rintro rfl
    exact Tensor.reduceBackward_max_reduceSource dims keepdim x h δ o r
  · rintro rfl
    exact Tensor.reduceBackward_min_reduceSource dims keepdim x h δ o r

/-- The forward-mode rule of a sum over `dims` is adjoint to its pullback, in every order that
covers the fiber. -/
@[op_cert TorchLean.Op.reduce algebraic]
theorem reduce_sum_jvp_adjoint {s : Shape} (dims : List (Fin s.rank)) (keepdim : Bool)
    (order : Tensor.ReduceOrder) (hcov : order.Covers (Shape.size (s.selectAxes dims)))
    (x dx : Tensor ℝ s) (δ : Tensor ℝ (s.reduce dims keepdim)) :
    let rule := (Op.reduce .sum dims keepdim (fun h => absurd h (by decide)) order).rule? (α := ℝ)
      |>.get (by cases order <;> rfl)
    Tensor.dotProduct ((rule.jvp?.get rfl) (x, ()) (dx, ())).1 δ =
      Tensor.dotProduct dx (rule.backward (x, ()) (δ, ())).1 := by
  intro rule
  show Tensor.dotProduct (Tensor.reduce .sum dx dims keepdim (order := order)) δ =
    Tensor.dotProduct dx
      (Tensor.broadcast δ s (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim))
  rw [Tensor.reduce_sum_eq_leftFold_real _ dims keepdim hcov, Tensor.dot_eq_inner,
    Tensor.dot_eq_inner, Tensor.inner_reduce_sum]

/-- The forward-mode rule of a mean over `dims` is adjoint to its pullback, in every order that
covers the fiber. -/
@[op_cert TorchLean.Op.mean algebraic]
theorem mean_jvp_adjoint {s : Shape} (dims : List (Fin s.rank)) (keepdim : Bool)
    (order : Tensor.ReduceOrder) (hcov : order.Covers (Shape.size (s.selectAxes dims)))
    (x dx : Tensor ℝ s) (δ : Tensor ℝ (s.reduce dims keepdim)) :
    let rule := (Op.mean dims keepdim order).rule? (α := ℝ) |>.get (by cases order <;> rfl)
    Tensor.dotProduct ((rule.jvp?.get rfl) (x, ()) (dx, ())).1 δ =
      Tensor.dotProduct dx (rule.backward (x, ()) (δ, ())).1 := by
  intro rule
  show Tensor.dotProduct (Tensor.mean dx dims keepdim order) δ =
    Tensor.dotProduct dx (Tensor.meanBackward dims keepdim δ)
  rw [Tensor.mean_eq_leftFold_real _ dims keepdim hcov, Tensor.dot_eq_inner,
    Tensor.dot_eq_inner, Tensor.inner_mean]

end Op

end TorchLean
