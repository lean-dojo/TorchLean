/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.FlatBox.Affine
public import TorchLean.Verify.CROWN.FlatBox.Directed
public import TorchLean.Verify.CROWN.FlatBox.Enclosure
public import TorchLean.Verify.CROWN.Activation.ReLU
public import TorchLean.Tensor.Algebra.Real
public import TorchLean.Tensor.LinearAlgebra.Matrix
public import TorchLean.Tensor.Layers.Linear

/-!
# Affine bounds at an input point and the real α-CROWN relaxation lemmas

`FlatAffineBounds.evalAt` and `EnclosesAtInput` read affine bounds at a designated input point,
where `Linear.forward` evaluates each affine form. The remaining declarations are the real lemmas
behind α-CROWN soundness: the sign-split rule of a linear layer (`encloses_linear_signSplit`), its
row-by-row form over leading axes (`enclosesAtInput_linearRows`), the α lower and triangle upper
relaxations of ReLU and their phase versions (`phaseRelaxLowerScalar_sound`,
`phaseRelaxUpperScalar_sound`, `phaseRelax_sound_of_le`), the consistency of the phases a node
gets (`ReLU.phases?_consistent`), and the propagation of the phase relaxations through affine
bounds (`enclosesAtInput_relu_phase`). A node without phases has every neuron `unstable`, so one
transfer covers both. The statements involve tensors, boxes and affine forms, and no operator graph
appears in them.
-/

@[expose] public section

namespace TorchLean.CROWN.FlatAffineBounds
noncomputable section

/-- Evaluate affine lower/upper bounds at a concrete input point, yielding a `FlatBox`. -/
def evalAt {α : Type} [Storage α] [Context α]
    (b : FlatAffineBounds α) (x : Tensor α [b.inDim]) : FlatBox α :=
  ⟨b.outDim,
    Linear.forward (α := α) (inDim := b.inDim) (outDim := b.outDim) b.affine.lo x,
    Linear.forward (α := α) (inDim := b.inDim) (outDim := b.outDim) b.affine.hi x⟩

end
end TorchLean.CROWN.FlatAffineBounds

namespace TorchLean.CROWN.Graph
open Tensor
noncomputable section

/-- Enclosure of a real node value `v` by an affine bound `b` evaluated at the designated input `x`.

It holds when `b.inDim = ctx.inputDim` and the box `FlatAffineBounds.evalAt b x'` has width
`v.shape` and encloses each entry of `v` (`Directed.RowEncloses`), for the cast `x'` of `x` along
that equation. Every bound of a well-formed CROWN certificate meets the dimension condition.
-/
def EnclosesAtInput (ctx : AffineContext) (x : Tensor ℝ [ctx.inputDim])
    (b : FlatAffineBounds ℝ) (v : FlatTensor ℝ) : Prop :=
  ∃ h : b.inDim = ctx.inputDim,
    Directed.RowEncloses
        (FlatAffineBounds.evalAt (α := ℝ) b (Tensor.castDim (α := ℝ) h.symm x)) v.shape
      fun i => getAtOrZero v.tensor [i]

end
end TorchLean.CROWN.Graph

namespace TorchLean.Activation
noncomputable section

/-- Scaling an input by a coefficient in `[0, 1]` never exceeds its ReLU. -/
theorem mul_le_relu (alpha input : Real)
    (alphaNonnegative : 0 ≤ alpha) (alphaAtMostOne : alpha ≤ 1) :
    alpha * input ≤ Activation.relu (α := Real) input := by
  by_cases inputNonpositive : input ≤ 0
  · have : alpha * input ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos alphaNonnegative inputNonpositive
    simpa [Activation.relu_eq_max, max_eq_right inputNonpositive] using this
  · have inputNonnegative : 0 ≤ input := le_of_not_ge inputNonpositive
    simpa [Activation.relu_eq_max, max_eq_left inputNonnegative] using
      mul_le_of_le_one_left inputNonnegative alphaAtMostOne

end
end TorchLean.Activation

namespace TorchLean.CROWN
open ReLU
open TorchLean.Tensor
noncomputable section

/-- The alpha-CROWN scalar lower relaxation under-approximates ReLU throughout `[lower, upper]`. -/
theorem ReLU.alphaRelaxLowerScalar_sound
    (lower upper alpha input : Real)
    (lowerBound : lower ≤ input) (upperBound : input ≤ upper)
    (alphaNonnegative : 0 ≤ alpha) (alphaAtMostOne : alpha ≤ 1) :
    let relaxation := alphaRelaxLowerScalar (α := Real) lower upper alpha
    relaxation.slope * input + relaxation.bias ≤
      Activation.relu (α := Real) input := by
  unfold alphaRelaxLowerScalar
  by_cases upperPositive : upper > 0
  · by_cases lowerPositive : lower > 0
    · have inputPositive : 0 < input := lt_of_lt_of_le lowerPositive lowerBound
      have inputNonnegative : 0 ≤ input := le_of_lt inputPositive
      simp [upperPositive, lowerPositive, Activation.relu_eq_max,
        max_eq_left inputNonnegative]
    · simpa [upperPositive, lowerPositive] using
        Activation.mul_le_relu alpha input alphaNonnegative alphaAtMostOne
  · have inputNonpositive : input ≤ 0 := le_trans upperBound (le_of_not_gt upperPositive)
    simp [upperPositive, Activation.relu_eq_max, max_eq_right inputNonpositive]

/-- Over `ℝ`, `phaseConsistentScalar?` accepts `[l, u]` under `ph` exactly when `l ≤ u`, with
`u ≤ 0` for `inactive` and `0 ≤ l` for `active`. -/
theorem ReLU.phaseConsistentScalar?_eq_some_iff (l u : ℝ) (ph : ReLU.Phase) :
    phaseConsistentScalar? (α := ℝ) l u ph = some () ↔
      l ≤ u ∧ match ph with
        | .inactive => u ≤ 0
        | .active => 0 ≤ l
        | .unstable => True := by
  cases ph <;>
    simp only [phaseConsistentScalar?, Context.isAtMost_iff, Bool.and_eq_true, Bool.and_true,
      Option.ite_none_right_eq_some, and_true]

/-- An accepted inactive phase has nonpositive upper endpoint. -/
theorem ReLU.upper_nonpos_of_inactive (l u : ℝ)
    (h : phaseConsistentScalar? (α := ℝ) l u ReLU.Phase.inactive = some ()) :
    u ≤ 0 :=
  ((phaseConsistentScalar?_eq_some_iff l u _).1 h).2

/-- An accepted active phase has nonnegative lower endpoint. -/
theorem ReLU.lower_nonneg_of_active (l u : ℝ)
    (h : phaseConsistentScalar? (α := ℝ) l u ReLU.Phase.active = some ()) :
    0 ≤ l :=
  ((phaseConsistentScalar?_eq_some_iff l u _).1 h).2

/-- For `x ∈ [l, u]` and a phase that `phaseConsistentScalar?` accepts on `[l, u]`, the upper
relaxation of that phase lies above `relu x`.

Both stable phases need the check. The inactive relaxation is the zero line, which lies above
`relu` on `[l, u]` because the check gives `u ≤ 0`. The active relaxation is the identity, which
lies above `relu` there because the check gives `0 ≤ l`. -/
theorem ReLU.phaseRelaxUpperScalar_sound
    (l u x : ℝ) (hlx : l ≤ x) (hxu : x ≤ u) (ph : ReLU.Phase)
    (hcons : phaseConsistentScalar? (α := ℝ) l u ph = some ()) :
    let rp := phaseRelaxUpperScalar (α := ℝ) l u ph
    Activation.relu (α := ℝ) x ≤ rp.slope * x + rp.bias := by
  cases ph with
  | inactive =>
      have hu0 : u ≤ 0 := upper_nonpos_of_inactive (l := l) (u := u) hcons
      have hxle : x ≤ 0 := le_trans hxu hu0
      simp [phaseRelaxUpperScalar, Activation.relu_eq_max, max_eq_right hxle]
  | active =>
      have hl0 : 0 ≤ l := lower_nonneg_of_active (l := l) (u := u) hcons
      have hxnonneg : 0 ≤ x := le_trans hl0 hlx
      simp [phaseRelaxUpperScalar, Activation.relu_eq_max, max_eq_left hxnonneg]
  | unstable =>
      simpa [phaseRelaxUpperScalar] using
        (ReLU.relaxUpperScalar_sound (l := l) (u := u) (x := x) hlx hxu)

/-- For `x ∈ [l, u]`, a slope `a ∈ [0, 1]` and a phase that `phaseConsistentScalar?` accepts on
`[l, u]`, the lower relaxation of that phase lies below `relu x`.

The slope `a` is the α of α-CROWN. On an unstable neuron every slope in the unit interval gives a
valid lower line, so an optimizer may pick whichever one tightens the final bound. -/
theorem ReLU.phaseRelaxLowerScalar_sound
    (l u a x : ℝ) (hlx : l ≤ x) (hxu : x ≤ u)
    (ha0 : 0 ≤ a) (ha1 : a ≤ 1)
    (ph : ReLU.Phase) (hcons : phaseConsistentScalar? (α := ℝ) l u ph = some ()) :
    let rp := phaseRelaxLowerScalar (α := ℝ) l u a ph
    rp.slope * x + rp.bias ≤ Activation.relu (α := ℝ) x := by
  cases ph with
  | inactive =>
      have hu0 : u ≤ 0 := upper_nonpos_of_inactive (l := l) (u := u) hcons
      have hxle : x ≤ 0 := le_trans hxu hu0
      -- The relaxation is the zero line, and `relu x = 0` because `x ≤ 0`.
      simp [phaseRelaxLowerScalar, Activation.relu_eq_max, max_eq_right hxle]
  | active =>
      have hl0 : 0 ≤ l := lower_nonneg_of_active (l := l) (u := u) hcons
      have hxnonneg : 0 ≤ x := le_trans hl0 hlx
      simp [phaseRelaxLowerScalar, Activation.relu_eq_max, max_eq_left hxnonneg]
  | unstable =>
      simpa [phaseRelaxLowerScalar] using
        (alphaRelaxLowerScalar_sound
          (lower := l) (upper := u) (alpha := a) (input := x) hlx hxu ha0 ha1)

end
end TorchLean.CROWN

namespace TorchLean
open Tensor
open scoped BigOperators
open CROWN
open CROWN.ReLU
noncomputable section
open Graph
open CROWN.Directed (RowEncloses)

/-- The box with endpoints `lo` and `hi` encloses the entries of `x` (`RowEncloses`) exactly when
every coordinate of `x` lies between those of `lo` and `hi`. -/
theorem CROWN.Graph.encloses_iff_getScalar {n : Nat}
    {lo hi x : Tensor ℝ [n]} :
    RowEncloses ⟨n, lo, hi⟩ n (fun i => getAtOrZero x [i]) ↔
      ∀ i : Fin n, getScalar lo i ≤ getScalar x i ∧ getScalar x i ≤ getScalar hi i := by
  rw [Directed.rowEncloses_iff]
  simp only [getAtOrZero_eq_getScalar]
  rfl

/-- A linear layer with zero bias is a plain matrix-vector product.

The forward pass bounds a sum over any axes as a linear layer with its 0/1 fiber matrix
`sumMatrix` and a zero bias, and `alphaRule?_encloses` removes that bias with this lemma. -/
theorem Linear.forward_zero_bias {m n : Nat}
    (W : Tensor ℝ [m, n])
    (x : Tensor ℝ [n]) :
    forward (α := ℝ)
        { weight := W
          bias := Tensor.full (α := ℝ) (.dim m .scalar) (0 : ℝ) } x
      =
      Tensor.contract W x _ _ [m] .matvec := by
  -- `Linear.forward` adds the bias to the matrix-vector product, so a zero bias drops out.
  simp [forward]

/-- Casting the output dimension of the bounds and the width of the value to a common `outDim'`
preserves `EnclosesAtInput`. -/
theorem CROWN.Graph.enclosesAtInput_castOut (ctx : AffineContext) (x : Tensor ℝ [ctx.inputDim])
    (xin : FlatAffineBounds ℝ) (vp : FlatTensor ℝ) {outDim' : Nat}
    (hout : xin.outDim = outDim') (hvout : vp.shape = outDim') :
    EnclosesAtInput ctx x xin vp →
      EnclosesAtInput ctx x
        { inDim := xin.inDim
          outDim := outDim'
          affine.lo := TorchLean.Linear.castOutput (α := ℝ) (n := xin.inDim) (m := xin.outDim)
            (m' := outDim') hout xin.affine.lo
          affine.hi := TorchLean.Linear.castOutput (α := ℝ) (n := xin.inDim) (m := xin.outDim)
            (m' := outDim') hout xin.affine.hi }
        ⟨outDim', Tensor.castDim (α := ℝ) hvout vp.tensor⟩ := by
  intro hpar
  obtain ⟨hinDim, henc⟩ := hpar
  obtain ⟨n, v⟩ := vp
  change n = outDim' at hvout
  -- Once `outDim'` and the width are identified with `xin.outDim`, the casts run along `rfl`, so
  -- the cast bounds are `xin` itself and the parent enclosure is the goal up to unfolding.
  subst hvout hout
  exact ⟨hinDim, henc⟩

/-- Entries of the positive part of a matrix: the entry where it is positive, else zero. -/
theorem CROWN.IBP.get2_matPos {m n : Nat}
    (W : Tensor ℝ [m, n]) (i : Fin m) (j : Fin n) :
    Tensor.get2 (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) i j =
      (if Tensor.get2 W i j > 0 then Tensor.get2 W i j else 0) := by
  simpa only [CROWN.IBP.matPos] using
    Tensor.get2_map (fun w : ℝ => if w > 0 then w else 0) W i j

/-- Entries of the negative part of a matrix: the entry where it is not positive, else zero. -/
theorem CROWN.IBP.get2_matNeg {m n : Nat}
    (W : Tensor ℝ [m, n]) (i : Fin m) (j : Fin n) :
    Tensor.get2 (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) i j =
      (if Tensor.get2 W i j > 0 then 0 else Tensor.get2 W i j) := by
  simpa only [CROWN.IBP.matNeg] using
    Tensor.get2_map (fun w : ℝ => if w > 0 then 0 else w) W i j

/-- One term of the interval upper bound: `w * x` is at most `w⁺ * u + w⁻ * l`.

Over `x ∈ [l, u]` the product `w * x` is largest at `u` when `w > 0` and at `l` otherwise. Summed
over a row, this bound and its lower companion give `encloses_linear_signSplit`. -/
theorem CROWN.Graph.signSplit_term_upper (w l u x : ℝ) (hlx : l ≤ x) (hxu : x ≤ u) :
    w * x ≤ (if 0 < w then w else 0) * u + (if 0 < w then 0 else w) * l := by
  by_cases hw : 0 < w
  · have hw0 : 0 ≤ w := le_of_lt hw
    have : w * x ≤ w * u := mul_le_mul_of_nonneg_left hxu hw0
    simpa [hw, add_assoc, add_left_comm, add_comm] using this
  · have hw0 : w ≤ 0 := le_of_not_gt hw
    have : w * x ≤ w * l := mul_le_mul_of_nonpos_left hlx hw0
    simpa [hw, add_assoc, add_left_comm, add_comm] using this

/-- The lower-bound companion: `w⁺ * l + w⁻ * u` is at most `w * x`. -/
theorem CROWN.Graph.signSplit_term_lower (w l u x : ℝ) (hlx : l ≤ x) (hxu : x ≤ u) :
    (if 0 < w then w else 0) * l + (if 0 < w then 0 else w) * u ≤ w * x := by
  by_cases hw : 0 < w
  · have hw0 : 0 ≤ w := le_of_lt hw
    have : w * l ≤ w * x := mul_le_mul_of_nonneg_left hlx hw0
    simpa [hw, add_assoc, add_left_comm, add_comm] using this
  · have hw0 : w ≤ 0 := le_of_not_gt hw
    have : w * u ≤ w * x := mul_le_mul_of_nonpos_left hxu hw0
    simpa [hw, add_assoc, add_left_comm, add_comm] using this

/-- Over `ℝ`, interval bound propagation through an affine layer is sound.

The positive and negative parts of `W` are applied to opposite endpoints, so the resulting box
encloses `W x + b` for every `x` in the input box. The affine transfer through a linear layer
applies it to the box of the incoming affine bounds at the input point
(`enclosesAtInput_linear`). -/
theorem CROWN.Graph.encloses_linear_signSplit {m n : Nat}
    (W : Tensor ℝ [m, n])
    (b : Tensor ℝ [m])
    (lo hi x : Tensor ℝ [n])
    (hx : RowEncloses ⟨n, lo, hi⟩ n fun i => getAtOrZero x [i]) :
    RowEncloses
      ⟨m,
          ((Tensor.contract (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) lo _ _ [m] .matvec) +
              (Tensor.contract (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) hi _ _ [m] .matvec)) +
            b,
          ((Tensor.contract (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) hi _ _ [m] .matvec) +
              (Tensor.contract (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) lo _ _ [m] .matvec)) +
            b⟩
      m fun i => getAtOrZero (Tensor.contract W x _ _ [m] .matvec + b) [i] := by
  classical
  have hx' := (encloses_iff_getScalar (lo := lo) (hi := hi) (x := x)).1 hx
  refine (encloses_iff_getScalar (n := m) (lo := _) (hi := _) (x := _)).2 ?_
  intro i
  -- Expand all mat-vec products into finite sums.
  have hW :
      Tensor.getScalar (Tensor.contract W x _ _ [m] .matvec) i =
        ∑ k : Fin n, (Tensor.get2 W i k) * (Tensor.getScalar x k) := by
    simpa using (Tensor.getScalar_contract_matvec_eq_sum (A := W) (v := x) (i := i))
  have hPos_lo :
      Tensor.getScalar
          (Tensor.contract (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) lo _ _ [m]
              .matvec) i =
        ∑ k : Fin n,
          (Tensor.get2 (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) i k) *
            (Tensor.getScalar lo k) := by
    simpa using
      (Tensor.getScalar_contract_matvec_eq_sum
        (A := CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) (v := lo) (i := i))
  have hNeg_hi :
      Tensor.getScalar
          (Tensor.contract (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) hi _ _ [m]
              .matvec) i =
        ∑ k : Fin n,
          (Tensor.get2 (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) i k) *
            (Tensor.getScalar hi k) := by
    simpa using
      (Tensor.getScalar_contract_matvec_eq_sum
        (A := CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) (v := hi) (i := i))
  have hPos_hi :
      Tensor.getScalar
          (Tensor.contract (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) hi _ _ [m]
              .matvec) i =
        ∑ k : Fin n,
          (Tensor.get2 (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) i k) *
            (Tensor.getScalar hi k) := by
    simpa using
      (Tensor.getScalar_contract_matvec_eq_sum
        (A := CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) (v := hi) (i := i))
  have hNeg_lo :
      Tensor.getScalar
          (Tensor.contract (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) lo _ _ [m]
              .matvec) i =
        ∑ k : Fin n,
          (Tensor.get2 (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) i k) *
            (Tensor.getScalar lo k) := by
    simpa using
      (Tensor.getScalar_contract_matvec_eq_sum
        (A := CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) (v := lo) (i := i))

  have hUpperTerm :
      ∀ k : Fin n,
        (Tensor.get2 W i k) * (Tensor.getScalar x k) ≤
          (Tensor.get2 (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) i k) *
            (Tensor.getScalar hi k) +
          (Tensor.get2 (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) i k) *
            (Tensor.getScalar lo k) := by
    intro k
    have hk := hx' k
    have hpos := IBP.get2_matPos (W := W) i k
    have hneg := IBP.get2_matNeg (W := W) i k
    have := signSplit_term_upper (w := Tensor.get2 W i k) (l := Tensor.getScalar lo k)
      (u := Tensor.getScalar hi k)
      (x := Tensor.getScalar x k) hk.1 hk.2
    simpa [hpos, hneg, mul_add, add_mul, add_assoc, add_left_comm, add_comm] using this

  have hLowerTerm :
      ∀ k : Fin n,
        (Tensor.get2 (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) i k) *
          (Tensor.getScalar lo k) +
          (Tensor.get2 (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) i k) *
            (Tensor.getScalar hi k)
            ≤ (Tensor.get2 W i k) * (Tensor.getScalar x k) := by
    intro k
    have hk := hx' k
    have hpos := IBP.get2_matPos (W := W) i k
    have hneg := IBP.get2_matNeg (W := W) i k
    have := signSplit_term_lower (w := Tensor.get2 W i k) (l := Tensor.getScalar lo k)
      (u := Tensor.getScalar hi k)
      (x := Tensor.getScalar x k) hk.1 hk.2
    simpa [hpos, hneg, mul_add, add_mul, add_assoc, add_left_comm, add_comm] using this

  have hUpperSum :
      (∑ k : Fin n, (Tensor.get2 W i k) * (Tensor.getScalar x k)) ≤
        (∑ k : Fin n,
          ((Tensor.get2 (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) i k) *
            (Tensor.getScalar hi k) +
           (Tensor.get2 (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) i k) *
             (Tensor.getScalar lo k))) := by
    classical
    simpa using (Finset.sum_le_sum (s := Finset.univ) (fun k _ => hUpperTerm k))

  have hLowerSum :
      (∑ k : Fin n,
        ((Tensor.get2 (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) i k) *
          (Tensor.getScalar lo k) +
         (Tensor.get2 (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) i k) *
           (Tensor.getScalar hi k)))
          ≤ (∑ k : Fin n, (Tensor.get2 W i k) * (Tensor.getScalar x k)) := by
    classical
    simpa using (Finset.sum_le_sum (s := Finset.univ) (fun k _ => hLowerTerm k))

  have hlo :
      Tensor.getScalar
          (((Tensor.contract (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) lo _ _ [m] .matvec) +
              (Tensor.contract (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) hi _ _ [m] .matvec)) +
            b) i
        ≤
  Tensor.getScalar (Tensor.contract W x _ _ [m] .matvec + b) i := by
    -- Rewrite `sum (a+b)` into `sum a + sum b` to match `getScalar` expansions.
    have hLowerSum' :
        (∑ k : Fin n,
            (Tensor.get2 (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) i k) *
              (Tensor.getScalar lo k)) +
          (∑ k : Fin n,
            (Tensor.get2 (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) i k) *
              (Tensor.getScalar hi k))
            ≤ (∑ k : Fin n, (Tensor.get2 W i k) * (Tensor.getScalar x k)) := by
      simpa only [Finset.sum_add_distrib] using hLowerSum
    have hLowerSum_swapped :
        (∑ k : Fin n,
            (Tensor.get2 (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) i k) *
              (Tensor.getScalar hi k)) +
          (∑ k : Fin n,
            (Tensor.get2 (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) i k) *
              (Tensor.getScalar lo k))
          ≤ (∑ k : Fin n, (Tensor.get2 W i k) * (Tensor.getScalar x k)) := by
      simpa [add_comm, add_left_comm, add_assoc] using hLowerSum'
    simp [getScalar_add, hW, hPos_lo, hNeg_hi, hLowerSum_swapped, add_comm]

  have hhi :
      Tensor.getScalar (Tensor.contract W x _ _ [m] .matvec + b) i
        ≤
      Tensor.getScalar
          (((Tensor.contract (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) hi _ _ [m] .matvec) +
              (Tensor.contract (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) lo _ _ [m] .matvec)) +
            b) i := by
    have hUpperSum' :
        (∑ k : Fin n, (Tensor.get2 W i k) * (Tensor.getScalar x k)) ≤
          (∑ k : Fin n,
              (Tensor.get2 (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) i k) *
                (Tensor.getScalar hi k)) +
            (∑ k : Fin n,
              (Tensor.get2 (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) i k) *
                (Tensor.getScalar lo k)) := by
      simpa only [Finset.sum_add_distrib] using hUpperSum
    have hUpperSum_swapped :
        (∑ k : Fin n, (Tensor.get2 W i k) * (Tensor.getScalar x k)) ≤
          (∑ k : Fin n,
              (Tensor.get2 (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) i k) *
                (Tensor.getScalar lo k)) +
            (∑ k : Fin n,
              (Tensor.get2 (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) i k) *
                (Tensor.getScalar hi k)) := by
      simpa [add_comm, add_left_comm, add_assoc] using hUpperSum'
    simp [getScalar_add, hW, hPos_hi, hNeg_lo, hUpperSum_swapped, add_comm]

  exact ⟨hlo, hhi⟩

/-- The upper ReLU relaxation `relaxUpperScalar l u` has nonnegative slope in each of its three
cases.

Multiplying both sides of an inequality by a nonnegative slope keeps its direction, which the
transfer proofs need (`phaseRelax_sound_of_le`). -/
theorem CROWN.ReLU.relaxUpperScalar_slope_nonneg (l u : ℝ) :
    0 ≤ (CROWN.ReLU.relaxUpperScalar (α := ℝ) l u).slope := by
  unfold CROWN.ReLU.relaxUpperScalar
  by_cases hu : u > 0
  · by_cases hlpos : l > 0
    · simp [hu, hlpos]
    · have hden : 0 < (u - l) := by
        have hl0 : l ≤ 0 := le_of_not_gt hlpos
        linarith
      have : 0 ≤ u / (u - l) := by
        have : 0 ≤ u := le_of_lt hu
        exact div_nonneg this (le_of_lt hden)
      simp [hu, hlpos, this]
  · simp [hu]

/-- The α lower relaxation `alphaRelaxLowerScalar l u a` has nonnegative slope when `a ≥ 0`. -/
theorem CROWN.ReLU.alphaRelaxLowerScalar_slope_nonneg (l u a : ℝ) (ha0 : 0 ≤ a) :
    0 ≤ (alphaRelaxLowerScalar (α := ℝ) l u a).slope := by
  unfold alphaRelaxLowerScalar
  by_cases hu : u > 0
  · by_cases hlpos : l > 0
    · simp [hu, hlpos]
    · simp [hu, hlpos, ha0]
  · simp [hu]

/-- Nonnegative slope for the upper relaxation under any phase constraint. -/
theorem CROWN.ReLU.phaseRelaxUpperScalar_slope_nonneg (l u : ℝ) (ph : ReLU.Phase) :
    0 ≤ (phaseRelaxUpperScalar (α := ℝ) l u ph).slope := by
  cases ph <;> simp [phaseRelaxUpperScalar, ReLU.relaxUpperScalar_slope_nonneg]

/-- Nonnegative slope for the lower relaxation under any phase constraint and `a ≥ 0`. -/
theorem CROWN.ReLU.phaseRelaxLowerScalar_slope_nonneg (l u a : ℝ) (ph : ReLU.Phase) (ha0 : 0 ≤ a) :
    0 ≤ (phaseRelaxLowerScalar (α := ℝ) l u a ph).slope := by
  cases ph <;> simp [phaseRelaxLowerScalar, alphaRelaxLowerScalar_slope_nonneg, ha0]

/-- The default α vector is a `0`/`1` vector, hence lies in `[0, 1]` coordinatewise. -/
theorem CROWN.ReLU.defaultAlphaVector_range {n : Nat}
    (lo hi : Tensor ℝ [n]) :
    ∀ i : Fin n, (0 : ℝ) ≤ getScalar (defaultAlphaVector (α := ℝ) (n := n) lo hi) i ∧
      getScalar (defaultAlphaVector (α := ℝ) (n := n) lo hi) i ≤ (1 : ℝ) := by
  classical
  intro i
  by_cases h : getScalar hi i > -getScalar lo i
  · simp [defaultAlphaVector, h]
  · simp [defaultAlphaVector, h]

/-- The slopes `slopes?` gives lie in `[0, 1]`: the default ones by `defaultAlphaVector_range`, and
supplied ones because `slopes?` checks every entry. -/
theorem CROWN.ReLU.slopes?_range {alpha : Array (Option (FlatTensor ℝ))} {id : Nat}
    {preB : FlatBox ℝ} {αt : Tensor ℝ [preB.dim]} (h : slopes? alpha id preB = some αt) :
    ∀ i : Fin preB.dim, (0 : ℝ) ≤ getScalar αt i ∧ getScalar αt i ≤ 1 := by
  unfold slopes? at h
  split at h
  · cases h
    exact defaultAlphaVector_range preB.box.lo preB.box.hi
  · split at h
    · rename_i αv _ hα
      split at h
      · rename_i hall
        cases h
        intro i
        rw [Tensor.getScalar_castDim]
        simpa only [Bool.and_eq_true, Context.isAtMost_iff] using
          List.all_eq_true.mp hall (Fin.cast hα.symm i) (List.mem_finRange _)
      · cases h
    · cases h

/-- Coordinate `i` of `phaseRelaxLowerVector lo hi αv ph` is the lower relaxation of the phase of
`ph` at `i` with the endpoints and slope at `i`, so the scalar soundness lemmas above apply to
whole layers. -/
theorem CROWN.ReLU.getScalar_phaseRelaxLowerVector {n : Nat} (lo hi αv : Tensor ℝ [n])
    (ph : Tensor ReLU.Phase [n]) (i : Fin n) :
    getScalar (phaseRelaxLowerVector (α := ℝ) lo hi αv ph) i =
      phaseRelaxLowerScalar (α := ℝ) (getScalar lo i) (getScalar hi i) (getScalar αv i)
        (getScalar ph i) := by
  simp [phaseRelaxLowerVector]

/-- Coordinate `i` of `phaseRelaxUpperVector lo hi ph` is the upper relaxation of the phase of `ph`
at `i` with the endpoints at `i`. -/
theorem CROWN.ReLU.getScalar_phaseRelaxUpperVector {n : Nat} (lo hi : Tensor ℝ [n])
    (ph : Tensor ReLU.Phase [n]) (i : Fin n) :
    getScalar (phaseRelaxUpperVector (α := ℝ) lo hi ph) i =
      phaseRelaxUpperScalar (α := ℝ) (getScalar lo i) (getScalar hi i) (getScalar ph i) := by
  simp [phaseRelaxUpperVector]

/-- The phases `phases?` gives are consistent with every interval of `preB` that is not empty:
supplied ones because `phases?` checks every entry, and the default `unstable` ones because that
phase asks only `l ≤ u`. -/
theorem CROWN.ReLU.phases?_consistent {phases : Array (Option (Array ReLU.Phase))} {id : Nat}
    {preB : FlatBox ℝ} {ph : Tensor ReLU.Phase [preB.dim]} (h : phases? phases id preB = some ph)
    (i : Fin preB.dim) (hle : getScalar preB.box.lo i ≤ getScalar preB.box.hi i) :
    phaseConsistentScalar? (α := ℝ) (getScalar preB.box.lo i) (getScalar preB.box.hi i)
      (getScalar ph i) = some () := by
  unfold phases? at h
  split at h
  · cases h
    simpa [phaseConsistentScalar?_eq_some_iff] using hle
  · split at h
    · split at h
      · rename_i hall
        cases h
        obtain ⟨_, hs⟩ := Option.isSome_iff_exists.mp
          (List.all_eq_true.mp hall i (List.mem_finRange i))
        rw [Tensor.getScalar_ofFn]
        exact hs
      · cases h
    · cases h

/-- Propagating an affine form through a ReLU relaxation acts at each coordinate as
`slope * value + bias`, with the slope and bias of the relaxation at that coordinate.

`propagateAffine` scales each row of the matrix by its slope and maps the constant through the
relaxation, and this lemma brings that whole-matrix operation down to the per-neuron reasoning of
the soundness proofs. -/
theorem Linear.forward_propagateAffine
    {inDim hidDim : Nat}
    (relax : Tensor (ReLU.Relaxation ℝ) [hidDim])
    (aff : Linear ℝ inDim hidDim)
    (x : Tensor ℝ [inDim]) (i : Fin hidDim) :
    getScalar
        (Linear.forward (α := ℝ) (inDim := inDim) (outDim := hidDim)
          (CROWN.ReLU.propagateAffine (α := ℝ)
            (inDim := inDim) (hidDim := hidDim) relax aff) x) i
      =
      (let rp := getScalar relax i
       rp.slope *
          getScalar
            (Linear.forward (α := ℝ) (inDim := inDim) (outDim := hidDim) aff x)
            i +
        rp.bias) := by
  classical
  let rp := getScalar relax i
  let propagated :=
    CROWN.ReLU.propagateAffine (α := ℝ)
      (inDim := inDim) (hidDim := hidDim) relax aff
  have hget2 (j : Fin inDim) :
      Tensor.get2 propagated.weight i j = Tensor.get2 aff.weight i j * rp.slope := by
    simp [propagated, rp, CROWN.ReLU.propagateAffine]
  have hc :
      getScalar propagated.bias i = rp.slope * getScalar aff.bias i + rp.bias := by
    simp [propagated, rp, CROWN.ReLU.propagateAffine]
  have hscale :
      (∑ k : Fin inDim, (Tensor.get2 aff.weight i k * rp.slope) * getScalar x k) =
        rp.slope * (∑ k : Fin inDim, Tensor.get2 aff.weight i k * getScalar x k) := by
    calc
      (∑ k : Fin inDim, (Tensor.get2 aff.weight i k * rp.slope) * getScalar x k) =
          ∑ k : Fin inDim, rp.slope * (Tensor.get2 aff.weight i k * getScalar x k) := by
            apply Finset.sum_congr rfl
            intro k _
            ring
      _ = rp.slope * (∑ k : Fin inDim, Tensor.get2 aff.weight i k * getScalar x k) := by
            exact (Finset.mul_sum _ _ _).symm
  change getScalar
      (Linear.forward (α := ℝ) propagated x) i =
    rp.slope * getScalar (Linear.forward (α := ℝ) aff x) i + rp.bias
  simp only [Linear.forward]
  rw [congrFun (Tensor.getScalar_add _ _) i,
    congrFun (Tensor.getScalar_add _ _) i]
  rw [Tensor.getScalar_contract_matvec_eq_sum
      (A := propagated.weight) (v := x) (i := i),
    Tensor.getScalar_contract_matvec_eq_sum
      (A := aff.weight) (v := x) (i := i)]
  simp_rw [hget2]
  rw [hc, hscale]
  ring

/-- Matrix-vector multiplication is additive in the matrix. -/
theorem Tensor.add_contract_matvec {m n : Nat}
    (A B : Tensor ℝ [m, n])
    (x : Tensor ℝ [n]) :
    Tensor.contract (A + B) x _ _ [m] .matvec =
      Tensor.contract A x _ _ [m] .matvec +
        Tensor.contract B x _ _ [m] .matvec := by
  classical
  apply Tensor.ext_vector
  intro i
  rw [congrFun (Tensor.getScalar_add _ _) i]
  simp only [Tensor.getScalar_contract_matvec_eq_sum]
  simp [Tensor.add_def, add_mul, Finset.sum_add_distrib]

/-- The zero matrix sends every vector to zero. `CROWN.FlatAffineBounds.evalAt_const` applies this
to the zero coefficient matrices of `FlatAffineBounds.const`. -/
theorem Tensor.zero_contract_matvec {m n : Nat}
    (x : Tensor ℝ [n]) :
    Tensor.contract (Tensor.full (α := ℝ) (.dim m (.dim n .scalar)) (0 : ℝ)) x _ _ [m] .matvec =
      Tensor.full (α := ℝ) (.dim m .scalar) (0 : ℝ) := by
  classical
  apply Tensor.ext_vector
  intro i
  -- Expand the matrix-vector coordinate as a finite sum, whose terms are all zero.
  rw [Tensor.getScalar_contract_matvec_eq_sum
    (A := Tensor.full (α := ℝ) (.dim m (.dim n .scalar)) (0 : ℝ)) (v := x) (i := i)]
  simp

/-- The identity affine certificate acts as the identity on inputs. -/
theorem Linear.contract_matvec_identity {n : Nat}
    (x : Tensor ℝ [n]) :
    Tensor.contract (Linear.identity (α := ℝ) n).weight x _ _ [n] .matvec = x := by
  classical
  apply Tensor.ext_vector
  intro i
  rw [Tensor.getScalar_contract_matvec_eq_sum
    (A := (Linear.identity (α := ℝ) n).weight) (v := x) (i := i)]
  simp [Linear.identity, Tensor.get2_eye]

/-- The identity bounds certificate evaluates to the degenerate box `[x, x]`.

It is the base case of every certificate chain, in which the input bounds itself. -/
theorem CROWN.FlatAffineBounds.evalAt_identity {n : Nat} (x : Tensor ℝ [n]) :
    FlatAffineBounds.evalAt (α := ℝ) (FlatAffineBounds.identity (α := ℝ) n) x =
    ⟨n, x, x⟩ := by
  classical
  have hMat :
      Tensor.contract (Linear.identity (α := ℝ) n).weight x _ _ [n] .matvec = x :=
    Linear.contract_matvec_identity (n := n) x
  have hC :
      (Linear.identity (α := ℝ) n).bias = Tensor.full (α := ℝ) (.dim n .scalar) (0 : ℝ) := by
    simp [Linear.identity]
  ext <;> simp [FlatAffineBounds.evalAt, FlatAffineBounds.identity, AffineBounds.identity,
    Linear.forward, hMat, hC]

/-- A constant bounds certificate evaluates to its own endpoints, ignoring the input. -/
theorem CROWN.FlatAffineBounds.evalAt_const {inDim outDim : Nat}
    (lo hi : Tensor ℝ [outDim]) (x : Tensor ℝ [inDim]) :
    FlatAffineBounds.evalAt (α := ℝ) (FlatAffineBounds.const (α := ℝ) inDim outDim lo hi) x =
      ⟨outDim,
        lo,
        hi⟩ := by
  classical
  ext <;> simp [FlatAffineBounds.evalAt, FlatAffineBounds.const, Linear.forward,
      Tensor.zero_contract_matvec]

/-- Evaluating the composition of a linear layer with two incoming affine forms distributes over the
pair: matrices compose, constants are pushed through, and the bias is added once at the end. -/
theorem Linear.forward_linear_pair
    {inDim n m : Nat}
    (W₁ W₂ : Tensor ℝ [m, n])
    (aff₁ aff₂ : Linear ℝ inDim n)
    (b : Tensor ℝ [m])
    (x : Tensor ℝ [inDim]) :
    Linear.forward (α := ℝ)
        { weight := (Tensor.matmul W₁ aff₁.weight + Tensor.matmul W₂ aff₂.weight)
          bias := (Tensor.contract W₁ aff₁.bias _ _ [m] .matvec +
                Tensor.contract W₂ aff₂.bias _ _ [m] .matvec) + b } x =
      (Tensor.contract W₁ (Linear.forward (α := ℝ) aff₁ x) _ _ [m] .matvec +
          Tensor.contract W₂ (Linear.forward (α := ℝ) aff₂ x) _ _ [m] .matvec) +
        b := by
  simp only [Linear.forward, Tensor.add_contract_matvec, Tensor.contract_matvec_assoc,
    Tensor.contract_matvec_add]
  rw [(add_assoc (a := _) (b := _) (c := b)).symm]
  apply congrArg (fun z => z + b)
  exact add_add_add_comm _ _ _ _

/-- Evaluating at `x` the bounds that `FlatAffineBounds.linear` builds from an incoming affine bound
gives the sign-split box of the evaluated endpoints.

With it, the affine transfer reduces to the interval rule that `encloses_linear_signSplit` proves
sound. The incoming bound is cast along `hout`, because its width equals `n` only up to a proof. -/
theorem CROWN.FlatAffineBounds.evalAt_linear
    {n m : Nat}
    (W : Tensor ℝ [m, n])
    (b : Tensor ℝ [m])
    (xB : FlatAffineBounds ℝ)
    (hout : xB.outDim = n)
    (x : Tensor ℝ [xB.inDim]) :
    FlatAffineBounds.evalAt (α := ℝ)
        (FlatAffineBounds.linear (α := ℝ) (n := n) (m := m) W b xB hout) x =
      ⟨m,
          let l := Linear.forward (α := ℝ) (inDim := xB.inDim) (outDim := n)
            (Linear.castOutput (α := ℝ) (n := xB.inDim) (m := xB.outDim) (m' := n) hout
              xB.affine.lo) x
          let u := Linear.forward (α := ℝ) (inDim := xB.inDim) (outDim := n)
            (Linear.castOutput (α := ℝ) (n := xB.inDim) (m := xB.outDim) (m' := n) hout
              xB.affine.hi) x
          ((Tensor.contract (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) l _ _ [m] .matvec) +
              (Tensor.contract (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) u _ _ [m] .matvec)) +
            b,
          let l := Linear.forward (α := ℝ) (inDim := xB.inDim) (outDim := n)
            (Linear.castOutput (α := ℝ) (n := xB.inDim) (m := xB.outDim) (m' := n) hout
              xB.affine.lo) x
          let u := Linear.forward (α := ℝ) (inDim := xB.inDim) (outDim := n)
            (Linear.castOutput (α := ℝ) (n := xB.inDim) (m := xB.outDim) (m' := n) hout
              xB.affine.hi) x
          ((Tensor.contract (CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W) u _ _ [m] .matvec) +
              (Tensor.contract (CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W) l _ _ [m] .matvec)) +
            b⟩ := by
  classical
  let xLo :=
    Linear.castOutput (α := ℝ) (n := xB.inDim) (m := xB.outDim) (m' := n) hout xB.affine.lo
  let xHi :=
    Linear.castOutput (α := ℝ) (n := xB.inDim) (m := xB.outDim) (m' := n) hout xB.affine.hi
  let Wpos := CROWN.IBP.matPos (α := ℝ) (s := [m, n]) W
  let Wneg := CROWN.IBP.matNeg (α := ℝ) (s := [m, n]) W
  have hlo := Linear.forward_linear_pair Wpos Wneg xLo xHi b x
  have hhi := Linear.forward_linear_pair Wpos Wneg xHi xLo b x
  unfold FlatAffineBounds.evalAt FlatAffineBounds.linear AffineBounds.linear
  dsimp only
  refine FlatBox.ext rfl (heq_of_eq ?_) (heq_of_eq ?_)
  · exact hlo
  · exact hhi

end
end TorchLean

namespace TorchLean.CROWN
open Tensor
open Graph
open ReLU
open CROWN.Directed (RowEncloses)

/-- The constant affine bounds of a box `B0` enclose a flat value `v` at every input point when
`B0` encloses `v`. -/
theorem Graph.enclosesAtInput_const {ctx : AffineContext} {x : Tensor ℝ [ctx.inputDim]}
    {B0 : FlatBox ℝ} {v : FlatTensor ℝ}
    (hEnc : RowEncloses B0 v.shape fun i => getAtOrZero v.tensor [i]) :
    EnclosesAtInput ctx x
      (FlatAffineBounds.const (α := ℝ) ctx.inputDim B0.dim B0.box.lo B0.box.hi) v := by
  refine ⟨rfl, ?_⟩
  have hBoxEval :
      FlatAffineBounds.evalAt (α := ℝ)
          (FlatAffineBounds.const (α := ℝ) ctx.inputDim B0.dim B0.box.lo B0.box.hi)
        (Tensor.castDim (α := ℝ) rfl x) = B0 := by
    cases B0
    exact CROWN.FlatAffineBounds.evalAt_const _ _ _
  exact (congrArg (fun B => RowEncloses B v.shape fun i => getAtOrZero v.tensor [i]) hBoxEval).mpr
      hEnc

/-- If `xin` encloses `vp` at `x`, the box of `xin` cast to width `n` and evaluated at the cast
input encloses the entries of `vp` cast to width `n`. It is `enclosesAtInput_castOut` unpacked to
one box, the form that the linear and ReLU transfers use. -/
theorem Graph.encloses_castOut {ctx : AffineContext} {x : Tensor ℝ [ctx.inputDim]}
    {xin : FlatAffineBounds ℝ} {vp : FlatTensor ℝ} {n : Nat}
    (hout : xin.outDim = n) (hvn : vp.shape = n) (hinDim : xin.inDim = ctx.inputDim)
    (hpar : EnclosesAtInput ctx x xin vp) :
    RowEncloses
      ⟨n,
        Linear.forward (α := ℝ) (inDim := xin.inDim) (outDim := n)
          (Linear.castOutput (α := ℝ) (n := xin.inDim) (m := xin.outDim) (m' := n) hout
            xin.affine.lo)
          (Tensor.castDim (α := ℝ) hinDim.symm x),
        Linear.forward (α := ℝ) (inDim := xin.inDim) (outDim := n)
          (Linear.castOutput (α := ℝ) (n := xin.inDim) (m := xin.outDim) (m' := n) hout
            xin.affine.hi)
          (Tensor.castDim (α := ℝ) hinDim.symm x)⟩
      n fun i => getAtOrZero (Tensor.castDim (α := ℝ) hvn vp.tensor) [i] := by
  obtain ⟨_, henc⟩ := enclosesAtInput_castOut ctx x xin vp hout hvn hpar
  exact henc

/-- Sign-splitting transfer through `y = W x + bv`: if the affine bounds `xin` enclose the parent
value `vp` at `x`, then `FlatAffineBounds.linear W bv xin hout` encloses `W · vp + bv`. -/
theorem Graph.enclosesAtInput_linear {ctx : AffineContext} {x : Tensor ℝ [ctx.inputDim]}
    {xin : FlatAffineBounds ℝ} {vp : FlatTensor ℝ} {n m : Nat}
    (W : Tensor ℝ [m, n]) (bv : Tensor ℝ [m])
    (hout : xin.outDim = n) (hvIn : vp.shape = n)
    (hpar : EnclosesAtInput ctx x xin vp) :
    EnclosesAtInput ctx x
      (FlatAffineBounds.linear (α := ℝ) (n := n) (m := m) W bv xin hout)
      ⟨m,
        Linear.forward (α := ℝ) { weight := W, bias := bv }
          (Tensor.castDim (α := ℝ) hvIn vp.tensor)⟩ := by
  have hinDim := hpar.1
  have hxCast := encloses_castOut hout hvIn hinDim hpar
  have hy := encloses_linear_signSplit (m := m) (n := n) W bv _ _ _ hxCast
  refine ⟨hinDim, ?_⟩
  have hbox := CROWN.FlatAffineBounds.evalAt_linear W bv xin hout
    (Tensor.castDim (α := ℝ) hinDim.symm x)
  exact (congrArg (fun B => RowEncloses B m fun i => getAtOrZero (Linear.forward (α := ℝ)
    { weight := W, bias := bv } (Tensor.castDim (α := ℝ) hvIn vp.tensor)) [i]) hbox).mpr hy

/-- Output `j` of `rowForm aff r` is output `r * n + j` of `aff`. -/
theorem FlatAffineBounds.forward_rowForm {inDim rows n : Nat} (aff : Linear ℝ inDim (rows * n))
    (r : Fin rows) (x : Tensor ℝ [inDim]) (j : Fin n) :
    getScalar (Linear.forward (α := ℝ) (FlatAffineBounds.rowForm aff r) x) j =
      getScalar (Linear.forward (α := ℝ) aff x)
        ⟨r.val * n + j.val, FlatBox.rowIndex_lt r.isLt j.isLt⟩ := by
  simp only [Linear.forward, congrFun (Tensor.getScalar_add _ _) _,
    Tensor.getScalar_contract_matvec_eq_sum, FlatAffineBounds.rowForm, Tensor.getScalar_ofFn,
    get2_eq_getScalar_unstack, Tensor.unstack_stackLeading]

/-- Output `k` of `ofRowForms form` is output `k % m` of `form (k / m)`. -/
theorem FlatAffineBounds.forward_ofRowForms {inDim rows m : Nat}
    (form : Fin rows → Linear ℝ inDim m) (x : Tensor ℝ [inDim]) (k : Fin (rows * m)) :
    getScalar (Linear.forward (α := ℝ) (FlatAffineBounds.ofRowForms form) x) k =
      getScalar (Linear.forward (α := ℝ) (form k.divNat) x) k.modNat := by
  simp only [Linear.forward, congrFun (Tensor.getScalar_add _ _) _,
    Tensor.getScalar_contract_matvec_eq_sum, FlatAffineBounds.ofRowForms, Tensor.getScalar_ofFn,
    get2_eq_getScalar_unstack, Tensor.unstack_stackLeading]

/-- If `xin`, of `rows * n` outputs, encloses `vp` at `x`, then row `r` of `xin` encloses row `r`
of `vp`. -/
theorem Graph.enclosesAtInput_row {ctx : AffineContext} {x : Tensor ℝ [ctx.inputDim]}
    {xin : FlatAffineBounds ℝ} {vp : FlatTensor ℝ} {rows n : Nat}
    (hpar : EnclosesAtInput ctx x xin vp) (hout : xin.outDim = rows * n) (r : Fin rows) :
    EnclosesAtInput ctx x (xin.row hout r)
      ⟨n,
        Tensor.ofFn fun j : Fin n => getAtOrZero vp.tensor [r.val * n + j.val]⟩ := by
  obtain ⟨din, dout, lo, hi⟩ := xin
  obtain ⟨hin, hdim, henc⟩ := hpar
  dsimp only at hout hdim
  subst hout
  refine ⟨hin, rfl, fun (j : Fin n) => ?_⟩
  have hlt := FlatBox.rowIndex_lt r.isLt j.isLt
  have h := henc ⟨r.val * n + j.val, Nat.lt_of_lt_of_eq hlt hdim⟩
  have hcast (a : Linear ℝ din (rows * n)) (e : rows * n = rows * n) :
      Linear.castOutput e a = a := rfl
  simp only [FlatAffineBounds.evalAt, FlatAffineBounds.row, getAtOrZero_eq_getScalar _ ⟨_, hlt⟩,
    getAtOrZero_eq_getScalar _ j, hcast, FlatAffineBounds.forward_rowForm,
    Tensor.getScalar_ofFn] at h ⊢
  exact h

/-- Transfer through a linear layer over leading axes: if `xin`, of `rows * n` outputs, encloses
`vp` at `x`, then `FlatAffineBounds.linearRows rows W bv xin hout` encloses every `y` whose row `r`
is `W` times row `r` of `vp` plus `bv`. -/
theorem Graph.enclosesAtInput_linearRows {ctx : AffineContext} {x : Tensor ℝ [ctx.inputDim]}
    {xin : FlatAffineBounds ℝ} {vp y : FlatTensor ℝ} {rows n m : Nat}
    (W : Tensor ℝ [m, n]) (bv : Tensor ℝ [m])
    (hpar : EnclosesAtInput ctx x xin vp) (hout : xin.outDim = rows * n) (hy : y.shape = rows * m)
    (hval : ∀ (r : Fin rows) (i : Fin m), getAtOrZero y.tensor [r.val * m + i.val] =
      (∑ j : Fin n, get2 W i j * getAtOrZero vp.tensor [r.val * n + j.val]) + bv.getScalar i) :
    EnclosesAtInput ctx x (FlatAffineBounds.linearRows rows W bv xin hout) y := by
  obtain ⟨dy, ty⟩ := y
  dsimp only at hy hval
  subst hy
  refine ⟨hpar.1, ?_⟩
  simp only [FlatAffineBounds.evalAt, FlatAffineBounds.linearRows, Array.getElem_ofFn]
  refine Directed.rowEncloses_iff.2 fun k => ?_
  obtain ⟨_, _, hrow⟩ :=
    enclosesAtInput_linear W bv rfl rfl (enclosesAtInput_row hpar hout k.divNat)
  have e : k.val = k.divNat.val * m + k.modNat.val := (Nat.div_add_mod' k.val m).symm
  have hyk : getAtOrZero ty [k.val] =
      getAtOrZero (Linear.forward (α := ℝ) { weight := W, bias := bv }
        (Tensor.castDim (α := ℝ) rfl (Tensor.ofFn fun j : Fin n =>
          getAtOrZero vp.tensor [k.divNat.val * n + j.val]))) [k.modNat.val] := by
    rw [e, hval, getAtOrZero_eq_getScalar _ k.modNat, Tensor.castDim_self]
    simp only [Linear.forward, congrFun (Tensor.getScalar_add _ _) _,
      Tensor.getScalar_contract_matvec_eq_sum, Tensor.getScalar_ofFn]
  rw [FlatAffineBounds.forward_ofRowForms, FlatAffineBounds.forward_ofRowForms, hyk,
    ← getAtOrZero_eq_getScalar, ← getAtOrZero_eq_getScalar]
  exact hrow k.modNat

/-- At a neuron with `z ∈ [l, u]`, a slope `a ∈ [0, 1]` and a phase `ph` that
`phaseConsistentScalar?` accepts on `[l, u]`, the lower relaxation of `ph` at a lower estimate
`lAff ≤ z` lies below `relu z`, and the upper one at an upper estimate `z ≤ uAff` lies above it:
both slopes are nonnegative. -/
theorem ReLU.phaseRelax_sound_of_le (l u a lAff uAff z : ℝ) (ph : ReLU.Phase) (hl : l ≤ z)
    (hu : z ≤ u) (ha0 : 0 ≤ a) (ha1 : a ≤ 1)
    (hcons : phaseConsistentScalar? (α := ℝ) l u ph = some ()) (hlz : lAff ≤ z)
    (hzu : z ≤ uAff) :
    (phaseRelaxLowerScalar (α := ℝ) l u a ph).slope * lAff +
        (phaseRelaxLowerScalar (α := ℝ) l u a ph).bias ≤ Activation.relu (α := ℝ) z ∧
      Activation.relu (α := ℝ) z ≤
        (phaseRelaxUpperScalar (α := ℝ) l u ph).slope * uAff +
          (phaseRelaxUpperScalar (α := ℝ) l u ph).bias :=
  ⟨le_trans (add_le_add (mul_le_mul_of_nonneg_left hlz
      (phaseRelaxLowerScalar_slope_nonneg l u a ph ha0)) le_rfl)
      (phaseRelaxLowerScalar_sound l u a z hl hu ha0 ha1 ph hcons),
    le_trans (phaseRelaxUpperScalar_sound l u z hl hu ph hcons)
      (add_le_add (mul_le_mul_of_nonneg_left hzu (phaseRelaxUpperScalar_slope_nonneg l u ph))
        le_rfl)⟩

end TorchLean.CROWN

namespace TorchLean.CROWN.Graph
open Tensor
open TorchLean.CROWN.ReLU
noncomputable section
open CROWN.Directed (RowEncloses)

/--
Enclosure of `relu z` by phase relaxations propagated through affine bounds on `z`.

Here `xLo` and `xHi` are the parent's affine lower and upper bounds, already cast to the IBP
dimension `n` and evaluated at the input `x'`, and `lo` and `hi` form the IBP box. The slopes `αt`
lie in `[0, 1]`, and each phase of `ph` is consistent with its interval when that is not empty, as
`ReLU.phases?_consistent` gives. At each index the lower relaxation applied to the affine lower
bound sits below `relu (z i)` and the upper one applied to the affine upper bound above it.
-/
theorem encloses_relu_propagateAffine {inDim n : Nat}
    (xLo xHi : Linear ℝ inDim n) (x' : Tensor ℝ [inDim])
    (lo hi z αt : Tensor ℝ [n]) (ph : Tensor ReLU.Phase [n])
    (hαrange : ∀ i : Fin n, (0 : ℝ) ≤ getScalar αt i ∧ getScalar αt i ≤ (1 : ℝ))
    (hcons : ∀ i : Fin n, getScalar lo i ≤ getScalar hi i →
      phaseConsistentScalar? (α := ℝ) (getScalar lo i) (getScalar hi i) (getScalar ph i) = some ())
    (hzAff : RowEncloses
      ⟨n,
        Linear.forward (α := ℝ) (inDim := inDim) (outDim := n) xLo x',
        Linear.forward (α := ℝ) (inDim := inDim) (outDim := n) xHi x'⟩ n
      fun j => getAtOrZero z [j])
    (hzIbp : RowEncloses ⟨n, lo, hi⟩ n fun j => getAtOrZero z [j]) :
    RowEncloses
      ⟨n,
        Linear.forward (α := ℝ) (inDim := inDim) (outDim := n)
          (CROWN.ReLU.propagateAffine (α := ℝ) (inDim := inDim) (hidDim := n)
            (phaseRelaxLowerVector lo hi αt ph) xLo) x',
        Linear.forward (α := ℝ) (inDim := inDim) (outDim := n)
          (CROWN.ReLU.propagateAffine (α := ℝ) (inDim := inDim) (hidDim := n)
            (phaseRelaxUpperVector lo hi ph) xHi) x'⟩
      n fun j => getAtOrZero (Tensor.relu (α := ℝ) z) [j] := by
  refine (encloses_iff_getScalar (n := n)).2 fun i => ?_
  obtain ⟨hzLo, hzHi⟩ := encloses_iff_getScalar.1 hzAff i
  obtain ⟨hzIlo, hzIhi⟩ := encloses_iff_getScalar.1 hzIbp i
  rw [Linear.forward_propagateAffine, Linear.forward_propagateAffine, Tensor.relu,
    Tensor.getScalar_map, getScalar_phaseRelaxLowerVector, getScalar_phaseRelaxUpperVector]
  exact phaseRelax_sound_of_le _ _ _ _ _ _ (getScalar ph i) hzIlo hzIhi (hαrange i).1 (hαrange i).2
    (hcons i (le_trans hzIlo hzIhi)) hzLo hzHi

/--
Soundness of the ReLU rule at one node.

The parent value `vp` is enclosed by its certificate entry `xin` (evaluated at `x`) and by its
IBP box `preB`. The node's bounds are the relaxations of the phases `ph` for `preB` with the slopes
`αt` propagated through `xin` cast to `preB.dim`, and they enclose `relu vp`.
-/
theorem enclosesAtInput_relu_phase
    (ctx : AffineContext) (x : Tensor ℝ [ctx.inputDim])
    (xin : FlatAffineBounds ℝ) (vp : FlatTensor ℝ) (preB : FlatBox ℝ)
    (hout : xin.outDim = preB.dim)
    (αt : Tensor ℝ [preB.dim]) (ph : Tensor ReLU.Phase [preB.dim])
    (hαrange : ∀ i : Fin preB.dim, (0 : ℝ) ≤ getScalar αt i ∧ getScalar αt i ≤ (1 : ℝ))
    (hcons : ∀ i : Fin preB.dim, getScalar preB.box.lo i ≤ getScalar preB.box.hi i →
      phaseConsistentScalar? (α := ℝ) (getScalar preB.box.lo i) (getScalar preB.box.hi i)
        (getScalar ph i) = some ())
    (hpar : EnclosesAtInput ctx x xin vp)
    (hibp : RowEncloses preB vp.shape fun i => getAtOrZero vp.tensor [i]) :
    EnclosesAtInput ctx x
      { inDim := xin.inDim
        outDim := preB.dim
        affine.lo := CROWN.ReLU.propagateAffine (α := ℝ)
          (inDim := xin.inDim) (hidDim := preB.dim)
          (phaseRelaxLowerVector preB.box.lo preB.box.hi αt ph)
          (TorchLean.Linear.castOutput (α := ℝ) hout xin.affine.lo)
        affine.hi := CROWN.ReLU.propagateAffine (α := ℝ)
          (inDim := xin.inDim) (hidDim := preB.dim)
          (phaseRelaxUpperVector preB.box.lo preB.box.hi ph)
          (TorchLean.Linear.castOutput (α := ℝ) hout xin.affine.hi) }
      ⟨vp.shape, Tensor.relu (α := ℝ) vp.tensor⟩ := by
  obtain ⟨n, v⟩ := vp
  obtain rfl : preB.dim = n := hibp.1
  obtain ⟨hinDim, hzAff⟩ := enclosesAtInput_castOut ctx x xin ⟨preB.dim, v⟩ hout rfl hpar
  rw [Tensor.castDim_self] at hzAff
  exact ⟨hinDim, encloses_relu_propagateAffine _ _ _ preB.box.lo preB.box.hi v αt ph hαrange hcons
    hzAff hibp⟩

end
end TorchLean.CROWN.Graph
