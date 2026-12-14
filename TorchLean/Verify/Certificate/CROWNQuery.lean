/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.Rational
public import TorchLean.Verify.Tensor
public import TorchLean.NN.Sequential
public import TorchLean.NN.Layer.Activation
public import TorchLean.NN.Layer.Recurrent
public import TorchLean.NN.Sequential.Composition
public import TorchLean.Tensor.Tactic.Verify
public import TorchLean.Verify.CROWN.FlatBox.Affine.Real
public import TorchLean.Verify.Monotonicity
public import TorchLean.Verify.CROWN.FlatBox.Real

/-!
# Exact CROWN output-query checks

`CROWNQuery.check` recomputes the affine bounds of a dense/ReLU network over an input box in
rational arithmetic and checks strict or non-strict output inequalities against them. Its soundness
theorem `CROWNQuery.check_sound` states the inequalities for the network's `nn.Sequential` model
evaluated over the reals by the pure interpreter (`nn.Sequential.forwardState` at `Id`), at every
point of the box. Every transfer and the final query check are proved here, with no external
soundness premise.

We wrote the propagation by hand from the forward mode of auto_LiRPA (Algorithm 1). It starts from
the identity forms (`AffineBounds.identity`), and a linear layer gets the affine row of their Table
6 (`AffineBounds.linear`, proved by `linear_encloses`). These are the operations of the graph
passes, at `ℚ` and with both lengths in the type of `AffineBounds ℚ n m`. Before a ReLU both forms
are bounded over the input box (`AffineBounds.evalOnBox`), and an unstable neuron gets the lower
line `y = α z` of α-CROWN's Eq. (5) with the triangle's chord above (`reluBounds`). The certificate
supplies α and Lean never tunes it. `propagate` gives `none` when `checkAlpha` finds a slope outside
`[0, 1]`, and `reluBounds_encloses` rests on `ReLU.phaseRelax_sound_of_le` at the unstable phase
for the lower line and on `ReLU.chordUpper_sound` for the chord.
The query's rows (`Inequalities`) act as one more linear layer on the output forms before
`checkUpper` bounds them over the box (`Inequalities.check`, proved by `Inequalities.check_sound`);
the finite artifact route of `Certificate.FiniteArtifact` ends with the same stage on its supplied
bounds. Every step is exact in `ℚ` except the slope of each chord, which `check` rounds down to a
multiple of `2⁻ᵇ` for the query's `slopeBits = some b` (`floorDyadic`, `b = 64` by default), and
the chord's bias is then the larger of its two end gaps (`ReLU.chordUpper`), so the line stays above
ReLU. The exact slope `u / (u - l)` puts the denominator of every pre-activation bound into the
next layer's forms, so the bit length of the coefficients grows geometrically with depth; with
dyadic slopes it grows by about `b` plus the bits of the layer's weights per layer. A dyadic
slope with at most `b` fractional bits is kept as it is, and then the chord is the exact one.
`slopeBits = none` keeps every slope exact, as the finite artifact route does for the transfer it
compares supplied bounds with.

References:
- auto_LiRPA: Xu et al., "Automatic Perturbation Analysis for Scalable Certified Robustness and
  Beyond", NeurIPS 2020, arXiv:2002.12920, Sec. 3.1 (Algorithm 1) and App. A.1 (Table 6).
- α-CROWN: Xu et al., "Fast and Complete: Enabling Complete Neural Network Verification with Rapid
  and Massively Parallel Incomplete Verifiers", ICLR 2021, arXiv:2011.13824, Sec. 2.3, Eq. (5).
-/

@[expose] public section

open scoped TorchLean.nn.Sequential

namespace TorchLean.Certificate.CROWNQuery

open Tensor Linear
open CROWN Graph
open Rational
open ReLU
open scoped RationalAlgebraic

/-- Whether the upper endpoint of every row of `upper` over the box `input` is negative when
`strict` is set and nonpositive otherwise. -/
def checkUpper {n m : Nat} (strict : Bool) (upper : Linear ℚ n m)
    (input : Box ℚ [n]) : Bool :=
  let bounds := IBP.linear upper.weight input ⟨upper.bias, upper.bias⟩
  (List.finRange m).all fun i =>
    if strict then decide (bounds.hi.getScalar i < 0)
    else decide (bounds.hi.getScalar i ≤ 0)

/-- Interval bounds of an exact affine form over the input box enclose its real evaluation. -/
theorem affine_interval_encloses {n m : Nat} (a : Linear ℚ n m)
    (input : Box ℚ [n]) (x : Tensor ℝ [n])
    (hx : Directed.RowEncloses
      ⟨n, realTensor input.lo, realTensor input.hi⟩ n fun i => getAtOrZero x [i]) :
    ∀ i, (realTensor (IBP.linear a.weight input ⟨a.bias, a.bias⟩).lo).getScalar i ≤
      (Linear.forward (realAffine a) x).getScalar i ∧
      (Linear.forward (realAffine a) x).getScalar i ≤
        (realTensor (IBP.linear a.weight input ⟨a.bias, a.bias⟩).hi).getScalar i := by
  have h := IBP.linear_sound_real
    (realTensor a.weight) (realBox input) (Box.point (realTensor a.bias))
    x (realTensor a.bias) ((encloses_iff_getScalar (x := x)).mp hx) (Box.contains_point_self _)
  have hm := realBox_linear a.weight input ⟨a.bias, a.bias⟩
  have hlo := congrArg Box.lo hm
  have hhi := congrArg Box.hi hm
  simp only [realBox] at hlo hhi
  intro i
  have hi := h i
  change (IBP.linear (realTensor a.weight) (realBox input)
      (Box.point (realTensor a.bias))).lo.getScalar i ≤ _ ∧
    _ ≤ (IBP.linear (realTensor a.weight) (realBox input)
      (Box.point (realTensor a.bias))).hi.getScalar i at hi
  simp only [realBox, Box.point] at hi
  rw [← hlo, ← hhi] at hi
  exact hi

/-- Every accepted upper form is nonpositive throughout the real input box, and negative when
`strict` is set. -/
theorem checkUpper_sound {n m : Nat} (strict : Bool) (upper : Linear ℚ n m)
    (input : Box ℚ [n]) (h : checkUpper strict upper input = true)
    (x : Tensor ℝ [n])
    (hx : Directed.RowEncloses
      ⟨n, realTensor input.lo, realTensor input.hi⟩ n fun i => getAtOrZero x [i]) (i : Fin m) :
    if strict then (Linear.forward (realAffine upper) x).getScalar i < 0
    else (Linear.forward (realAffine upper) x).getScalar i ≤ 0 := by
  have hi := (affine_interval_encloses upper input x hx i).2
  simp only [realTensor_getScalar] at hi
  have hcheck := (List.all_eq_true.mp h) i (List.mem_finRange i)
  cases strict with
  | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at hcheck ⊢
      have hr : (((IBP.linear upper.weight input ⟨upper.bias, upper.bias⟩).hi.getScalar i : ℚ)
        : ℝ) ≤ 0 := by exact_mod_cast of_decide_eq_true hcheck
      exact hi.trans hr
  | true =>
      simp only [↓reduceIte] at hcheck ⊢
      have hr : (((IBP.linear upper.weight input ⟨upper.bias, upper.bias⟩).hi.getScalar i : ℚ)
        : ℝ) < 0 := by exact_mod_cast of_decide_eq_true hcheck
      exact hi.trans_lt hr

/-- The bounds `b` enclose `y` at the real input `x`: in every coordinate, the lower form at `x` is
at most `y` and the upper form at least `y`. -/
def Encloses {n m : Nat} (b : AffineBounds ℚ n m) (x : Tensor ℝ [n])
    (y : Tensor ℝ [m]) : Prop :=
  ∀ i, (Linear.forward (realAffine b.lo) x).getScalar i ≤ y.getScalar i ∧
    y.getScalar i ≤ (Linear.forward (realAffine b.hi) x).getScalar i

/-- `q` rounded down to a multiple of `2⁻ᵇⁱᵗˢ`: `⌊q · 2ᵇⁱᵗˢ⌋ / 2ᵇⁱᵗˢ`. -/
def floorDyadic (bits : Nat) (q : ℚ) : ℚ :=
  (⌊q * 2 ^ bits⌋ : ℚ) / 2 ^ bits

/-- A chord slope at the precision `bits`: rounded down to a multiple of `2⁻ᵇ` (`floorDyadic`) at
`some b`, and kept exact at `none`. -/
def roundSlope : Option Nat → ℚ → ℚ
  | some b, q => floorDyadic b q
  | none, q => q

/-- Rounding a slope keeps a nonnegative rational nonnegative. -/
theorem roundSlope_nonneg (bits : Option Nat) {q : ℚ} (h : 0 ≤ q) : 0 ≤ roundSlope bits q := by
  cases bits with
  | none => exact h
  | some b =>
      have hf : (0 : ℤ) ≤ ⌊q * 2 ^ b⌋ := Int.floor_nonneg.2 (mul_nonneg h (by positivity))
      exact div_nonneg (by exact_mod_cast hf) (by positivity)

/-- Push affine bounds through ReLU with every neuron `unstable`: the α lower relaxation of
`ReLU.phaseRelaxLowerVector`, and above it the line `ReLU.chordUpper` at the slope of
`ReLU.relaxUpperScalar` at the precision `bits` (`roundSlope`). -/
def reluBounds {n m : Nat} (bits : Option Nat) (b : AffineBounds ℚ n m) (input : Box ℚ [n])
    (alpha : Tensor ℚ [m]) : AffineBounds ℚ n m :=
  let pre := b.evalOnBox input
  let ph : Tensor ReLU.Phase [m] := Tensor.ofFn fun _ => .unstable
  ⟨ReLU.propagateAffine (ReLU.phaseRelaxLowerVector pre.lo pre.hi alpha ph) b.lo,
   ReLU.propagateAffine (Tensor.ofFn fun i =>
      let l := pre.lo.getScalar i
      let u := pre.hi.getScalar i
      ReLU.chordUpper l u (roundSlope bits (ReLU.relaxUpperScalar l u).slope)) b.hi⟩

/-- The identity bounds enclose `x` at `x`. -/
theorem identity_encloses {n : Nat} (x : Tensor ℝ [n]) :
    Encloses (AffineBounds.identity n) x x := by
  have h := CROWN.FlatAffineBounds.evalAt_identity x
  have hr := realAffineBounds_identity n
  simp only [realAffineBounds, CROWN.FlatAffineBounds.identity, AffineBounds.identity] at hr
  injection hr with _ _ hr
  injection hr with hloAff hhiAff
  simp only [FlatAffineBounds.evalAt, CROWN.FlatAffineBounds.identity,
    AffineBounds.identity] at h
  injection h with _ h
  injection h with hlo hhi
  intro i
  constructor
  · simpa [AffineBounds.identity, ← hloAff] using
      le_of_eq (congrArg (fun t => t.getScalar i) hlo)
  · simpa [AffineBounds.identity, ← hhiAff] using
      le_of_eq (congrArg (fun t => t.getScalar i) hhi).symm

/-- If `b` encloses `y` at `x`, then `b.linear w bias` encloses the product of `w` with `y`
plus `bias` at `x`, with `w` and `bias` read as reals. -/
theorem linear_encloses {n m k : Nat} (b : AffineBounds ℚ n m)
    (w : Tensor ℚ [k, m]) (bias : Tensor ℚ [k]) (x : Tensor ℝ [n])
    (y : Tensor ℝ [m]) (h : Encloses b x y) :
    Encloses (b.linear w bias) x
      (Tensor.contract (realTensor w) y _ _ [k] .matvec + realTensor bias) := by
  have hbox := encloses_iff_getScalar.mpr h
  have hs := encloses_linear_signSplit (realTensor w) (realTensor bias) _ _ y hbox
  have hs' := encloses_iff_getScalar.mp hs
  rw [← Linear.forward_linear_pair (IBP.matPos (realTensor w)) (IBP.matNeg (realTensor w))
    (realAffine b.lo) (realAffine b.hi) (realTensor bias) x] at hs'
  rw [← Linear.forward_linear_pair (IBP.matPos (realTensor w)) (IBP.matNeg (realTensor w))
    (realAffine b.hi) (realAffine b.lo) (realTensor bias) x] at hs'
  simp only [Encloses, AffineBounds.linear,
    realAffine_eq, realTensor_add, realTensor_matmul,
    realTensor_contract_matvec, realTensor_matPos, realTensor_matNeg]
  exact hs'

/-- For `x` in the box `input` and `b` enclosing `y` at `x`, every coordinate of `y` lies in
the box `b.evalOnBox input`, read as reals. -/
theorem evalOnBox_encloses {n m : Nat} (b : AffineBounds ℚ n m) (input : Box ℚ [n])
    (x : Tensor ℝ [n]) (y : Tensor ℝ [m])
    (hx : Directed.RowEncloses
      ⟨n, realTensor input.lo, realTensor input.hi⟩ n fun i => getAtOrZero x [i])
    (hy : Encloses b x y) :
    ∀ i, (realTensor (b.evalOnBox input).lo).getScalar i ≤ y.getScalar i ∧
      y.getScalar i ≤ (realTensor (b.evalOnBox input).hi).getScalar i := by
  intro i
  exact ⟨((affine_interval_encloses b.lo input x hx i).1).trans (hy i).1,
    (hy i).2 |>.trans (affine_interval_encloses b.hi input x hx i).2⟩

/-- Every proposed ReLU lower slope lies in `[0, 1]`, as the relaxation soundness requires. -/
def checkAlpha {m : Nat} (alpha : Tensor ℚ [m]) : Bool :=
  (List.finRange m).all fun i => decide (0 ≤ alpha.getScalar i ∧ alpha.getScalar i ≤ 1)

/-- When `checkAlpha alpha` holds, every entry of `alpha` lies in `[0, 1]`. -/
theorem checkAlpha_sound {m : Nat} (alpha : Tensor ℚ [m]) (h : checkAlpha alpha = true)
    (i : Fin m) : 0 ≤ (realTensor alpha).getScalar i ∧ (realTensor alpha).getScalar i ≤ 1 := by
  have hq := of_decide_eq_true (List.all_eq_true.mp h i (List.mem_finRange i))
  simp only [realTensor_getScalar]
  exact_mod_cast hq

/-- For `x` in the box `input`, `b` enclosing `y` at `x` and slopes `alpha` that pass
`checkAlpha`, the bounds `reluBounds bits b input alpha` enclose `Tensor.relu y` at `x`, at every
precision `bits`. -/
theorem reluBounds_encloses {n m : Nat} (bits : Option Nat) (b : AffineBounds ℚ n m)
    (input : Box ℚ [n]) (alpha : Tensor ℚ [m]) (ha : checkAlpha alpha = true)
    (x : Tensor ℝ [n]) (y : Tensor ℝ [m])
    (hx : Directed.RowEncloses
      ⟨n, realTensor input.lo, realTensor input.hi⟩ n fun i => getAtOrZero x [i])
    (hy : Encloses b x y) :
    Encloses (reluBounds bits b input alpha) x (Tensor.relu y) := by
  have hpre := evalOnBox_encloses b input x y hx hy
  intro i
  have hai := checkAlpha_sound alpha ha i
  have hcons := (phaseConsistentScalar?_eq_some_iff _ _ ReLU.Phase.unstable).2
    ⟨(hpre i).1.trans (hpre i).2, trivial⟩
  have hlow := (phaseRelax_sound_of_le _ _ _ _ _ _ _ (hpre i).1 (hpre i).2 hai.1 hai.2 hcons
    (hy i).1 (hy i).2).1
  dsimp only [reluBounds]
  simp only [realAffine_propagate, map_realRelax_phaseRelaxLowerVector,
    Linear.forward_propagateAffine, getScalar_phaseRelaxLowerVector, Tensor.getScalar_ofFn,
    Tensor.relu, Tensor.getScalar_map, realRelax]
  refine ⟨hlow, ?_⟩
  simp only [realTensor_getScalar] at hpre
  simp only [Activation.relu_eq_max]
  set L := (b.evalOnBox input).lo.getScalar i
  set U := (b.evalOnBox input).hi.getScalar i
  set c := ReLU.chordUpper L U (roundSlope bits (ReLU.relaxUpperScalar L U).slope)
  have hline : max (y.getScalar i) 0 ≤ (c.slope : ℝ) * y.getScalar i + (c.bias : ℝ) :=
    ReLU.chordUpper_sound L U _ (hpre i).1 (hpre i).2
  have hs : (0 : ℝ) ≤ (c.slope : ℝ) := by
    have h0 := ReLU.relaxUpperScalar_slope_nonneg (L : ℝ) (U : ℝ)
    rw [← realRelax_relaxUpperScalar] at h0
    simp only [realRelax] at h0
    have h : 0 ≤ c.slope := roundSlope_nonneg bits (by exact_mod_cast h0)
    exact_mod_cast h
  nlinarith [mul_le_mul_of_nonneg_left (hy i).2 hs]

/-- Affine bounds on a tensor of shape `s` over inputs of length `n`. CROWN propagates dense and
ReLU layers on vectors, so only a vector shape has bounds. -/
def VecBounds (n : Nat) : Shape → Type
  | [m] => AffineBounds ℚ n m
  | _ => PEmpty

/-- The bounds `b` enclose `y` at the real input `x` (`Encloses` at the vector shape). -/
def VecBounds.Encloses {n : Nat} : {s : Shape} → VecBounds n s → Tensor ℝ [n] → Tensor ℝ s → Prop
  | [_], b, x, y => CROWNQuery.Encloses b x y
  | [], b, _, _ | _ :: _ :: _, b, _, _ => PEmpty.elim b

/-- `reluBounds` at a vector shape, and `none` when a slope lies outside `[0, 1]`. -/
def VecBounds.relu {n : Nat} (bits : Option Nat) : {s : Shape} → VecBounds n s → Box ℚ [n] →
    Tensor ℚ s → Option (VecBounds n s)
  | [_], b, input, alpha => if checkAlpha alpha then some (reluBounds bits b input alpha) else none
  | [], b, _, _ | _ :: _ :: _, b, _, _ => PEmpty.elim b

/-- `reluBounds_encloses` at a vector shape. -/
theorem VecBounds.relu_encloses {n : Nat} (bits : Option Nat) {s : Shape} (b : VecBounds n s)
    (input : Box ℚ [n]) (alpha : Tensor ℚ s) (out : VecBounds n s)
    (h : b.relu bits input alpha = some out)
    (x : Tensor ℝ [n]) (y : Tensor ℝ s)
    (hx : Directed.RowEncloses
      ⟨n, realTensor input.lo, realTensor input.hi⟩ n fun i => getAtOrZero x [i])
    (hy : b.Encloses x y) : out.Encloses x (Tensor.relu y) := by
  match s, b, alpha, out, h, y, hy with
  | [_], b, alpha, out, h, y, hy =>
      simp only [VecBounds.relu] at h
      split at h
      · rename_i ha
        cases h
        exact reluBounds_encloses bits b input alpha ha x y hx hy
      · contradiction
  | [], b, _, _, _, _, _ | _ :: _ :: _, b, _, _, _, _, _ => exact PEmpty.elim b

/-- The slopes of a network: a proposed lower-relaxation slope for each coordinate of each ReLU,
and nothing at the other layers. -/
abbrev Slopes {s t : Shape} (layers : Monotonicity.Certificate s t) : Type :=
  layers.Annotated (fun _ => Unit) (fun _ _ => Unit) (Tensor ℚ ·)

/-- A dense/ReLU network: exact layers and a proposed lower-relaxation slope at each ReLU. -/
structure Network (n m : Nat) where
  /-- The layers. -/
  layers : Monotonicity.Certificate [n] [m]
  /-- The slopes of the ReLUs. -/
  slopes : Slopes layers

/-- Propagate the bounds `b` through the layers with the CROWN transfers in rational arithmetic,
the chord slopes at the precision `bits` (`roundSlope`), and `none` at a ReLU on a non-vector shape
or with a slope outside `[0, 1]`. -/
def propagate {n : Nat} (bits : Option Nat) :
    {s t : Shape} → {layers : Monotonicity.Certificate s t} →
    Slopes layers → VecBounds n s → Box ℚ [n] → Option (VecBounds n t)
  | _, _, _, .id _, b, _ => some b
  | _, _, _, .linear (layer := layer) _, b, _ =>
      some (AffineBounds.linear layer.weight layer.bias b)
  | _, _, _, .relu alpha, b, input => VecBounds.relu bits b input alpha
  | _, _, _, .comp first rest, b, input => do
      let mid ← propagate bits first b input
      propagate bits rest mid input

/-- If `b` encloses `y` at an input `x` of the box and propagation succeeds, the result encloses
the layers' output on `y` at `x`, at every precision `bits`. -/
theorem propagate_sound {n : Nat} (bits : Option Nat) {s t : Shape}
    {layers : Monotonicity.Certificate s t}
    (slopes : Slopes layers) (b : VecBounds n s) (input : Box ℚ [n]) (out : VecBounds n t)
    (h : propagate bits slopes b input = some out) (x : Tensor ℝ [n]) (y : Tensor ℝ s)
    (hx : Directed.RowEncloses
      ⟨n, realTensor input.lo, realTensor input.hi⟩ n fun i => getAtOrZero x [i])
    (hy : b.Encloses x y) :
    out.Encloses x (layers.model.forwardState (m := Id) .eval layers.params y) := by
  induction slopes with
  | id _ =>
      simp only [propagate, Option.some.injEq] at h
      subst h
      exact hy
  | @linear _ _ layer _ =>
      simp only [propagate] at h
      cases h
      exact linear_encloses b layer.weight layer.bias x y hy
  | relu alpha => exact VecBounds.relu_encloses bits b input alpha out h x y hx hy
  | @comp _ _ _ first rest sf sr hf hr =>
      simp only [propagate, Option.bind_eq_bind] at h
      obtain ⟨mid, hm, ht⟩ := Option.bind_eq_some_iff.mp h
      rw [Monotonicity.Certificate.forwardState_comp]
      exact hr mid out ht (first.model.forwardState (m := Id) .eval first.params y)
        (hf b mid hm y hy)

/-- Affine output inequalities on vectors of length `m`: each row of `rows.weight * y + rows.bias`
negative when `strict` is set and nonpositive otherwise. Both exact safety routes end with them:
the network query (`CROWNQuery`) recomputes the output bounds, and the finite artifact
(`FiniteArtifact.Decoded`) checks supplied ones. -/
structure Inequalities (m : Nat) where
  /-- The number of inequalities. -/
  numConstraints : Nat
  /-- The rows `weight * y + bias` of the inequalities. -/
  rows : Linear ℚ m numConstraints
  /-- Whether each row must be negative, rather than nonpositive. -/
  strict : Bool

namespace Inequalities

/-- The inequalities hold at the real output `y`. -/
def Holds {m : Nat} (q : Inequalities m) (y : Tensor ℝ [m]) : Prop :=
  ∀ i : Fin q.numConstraints,
    let result := Tensor.contract (realTensor q.rows.weight) y _ _ [q.numConstraints] .matvec +
      realTensor q.rows.bias
    if q.strict then result.getScalar i < 0 else result.getScalar i ≤ 0

/-- Reject a reversed input box and empty input, output, or query dimensions. -/
def isWellFormed {n m : Nat} (q : Inequalities m) (input : Box ℚ [n]) : Bool :=
  decide (0 < n ∧ 0 < m ∧ 0 < q.numConstraints) &&
    Box.isOrdered input.lo input.hi

/-- Whether the rows, applied to the output bounds `out` as one more linear layer, pass
`checkUpper` over the input box. -/
def check {n m : Nat} (q : Inequalities m) (out : AffineBounds ℚ n m) (input : Box ℚ [n]) :
    Bool :=
  checkUpper q.strict (out.linear q.rows.weight q.rows.bias).hi input

/-- If the rows pass `check` on bounds that enclose `y` at an input `x` of the box, the
inequalities hold at `y`. -/
theorem check_sound {n m : Nat} (q : Inequalities m) (out : AffineBounds ℚ n m)
    (input : Box ℚ [n]) (h : q.check out input = true) (x : Tensor ℝ [n])
    (hx : Directed.RowEncloses
      ⟨n, realTensor input.lo, realTensor input.hi⟩ n fun i => getAtOrZero x [i])
    (y : Tensor ℝ [m]) (hy : Encloses out x y) : q.Holds y := by
  intro i
  have hi := (linear_encloses out q.rows.weight q.rows.bias x y hy i).2
  have hu := checkUpper_sound q.strict _ input h x hx i
  cases hstrict : q.strict <;> simp only [hstrict, Bool.false_eq_true, ↓reduceIte] at hu ⊢
  · exact hi.trans hu
  · exact hi.trans_lt hu

/-- Well-formed inequalities have nonempty input, output and query dimensions. -/
theorem isWellFormed_nonempty {n m : Nat} (q : Inequalities m) (input : Box ℚ [n])
    (h : q.isWellFormed input = true) : 0 < n ∧ 0 < m ∧ 0 < q.numConstraints := by
  simp only [isWellFormed, Bool.and_eq_true] at h
  exact of_decide_eq_true h.1

end Inequalities

end TorchLean.Certificate.CROWNQuery

namespace TorchLean.Certificate
open TorchLean.Certificate.CROWNQuery
open TorchLean.CROWN
open scoped TorchLean.RationalAlgebraic

/-- A safety query: a network, an input box, a conjunction of affine output inequalities and the
precision of the chord slopes. -/
structure CROWNQuery (n m : Nat) where
  /-- The network. -/
  network : Network n m
  /-- The input box. -/
  input : Box ℚ [n]
  /-- The output inequalities. -/
  output : CROWNQuery.Inequalities m
  /-- The precision of the chord slopes: rounded down to multiples of `2⁻ᵇ` at `some b`, exact at
  `none` (`CROWNQuery.roundSlope`). -/
  slopeBits : Option Nat := some 64

end TorchLean.Certificate

namespace TorchLean.Certificate.CROWNQuery
open Tensor Linear
open CROWN Graph
open Rational
open ReLU
open scoped RationalAlgebraic

/-- The executable safety check of a query: the inequalities are well formed over the box
(`Inequalities.isWellFormed`), and the bounds recomputed from the identity at the input through the
network, at the query's slope precision, pass `Inequalities.check` over the box. No externally
supplied affine bounds are trusted. -/
def check {n m : Nat} (q : CROWNQuery n m) : Bool :=
  q.output.isWellFormed q.input &&
    match propagate (n := n) q.slopeBits q.network.slopes (AffineBounds.identity n) q.input with
    | none => false
    | some out => q.output.check out q.input

/-- Every real input in the decoded box satisfies every decoded output inequality. -/
def Safe {n m : Nat} (q : CROWNQuery n m) : Prop :=
  ∀ x : Tensor ℝ [n],
    Directed.RowEncloses ⟨n, realTensor q.input.lo, realTensor q.input.hi⟩ n
      (fun i => getAtOrZero x [i]) →
    q.output.Holds (q.network.layers.model.forwardState (m := Id) .eval q.network.layers.params x)

/-- An accepted query is safe, with no unproved transfer or coverage premise. -/
@[verify] theorem check_sound {n m : Nat} (q : CROWNQuery n m) (h : q.check = true) : q.Safe := by
  simp only [check, Bool.and_eq_true] at h
  obtain ⟨_, hc⟩ := h
  cases hp : propagate (n := n) q.slopeBits q.network.slopes (AffineBounds.identity n) q.input with
  | none => simp [hp] at hc
  | some out =>
      intro x hx
      exact q.output.check_sound out q.input (by simpa [hp] using hc) x hx _
        (propagate_sound q.slopeBits q.network.slopes (AffineBounds.identity n) q.input out hp x
          x hx (identity_encloses x))

end TorchLean.Certificate.CROWNQuery

namespace TorchLean.Monotonicity
open Tensor Linear
open TorchLean.Certificate.Rational
open scoped TorchLean.RationalAlgebraic

/-- Exact rational execution of a certificate agrees with its real execution on the interpreted
input. -/
theorem Certificate.realTensor_forwardState {s t : Shape}
    (cert : Certificate s t) (x : Tensor ℚ s) :
    realTensor (cert.model.forwardState (m := Id) .eval (cert.params (α := ℚ)) x) =
      cert.model.forwardState (m := Id) .eval (cert.params (α := ℝ)) (realTensor x) := by
  have cast_id {s : Shape} (t : Tensor ℚ s) : Tensor.map (fun q : ℚ => (q : ℚ)) t = t := by
    apply Tensor.ext
    intro coordinate
    simp only [Tensor.map_apply]
  induction cert with
  | id s => rfl
  | linear layer =>
      change realTensor (forward ⟨Tensor.map (fun q : ℚ => (q : ℚ)) layer.weight,
          Tensor.map (fun q : ℚ => (q : ℚ)) layer.bias⟩ x) =
        forward ⟨realTensor layer.weight, realTensor layer.bias⟩ (realTensor x)
      simp only [forward, cast_id, realTensor_add, realTensor_contract_matvec]
  | relu s => exact realTensor_relu x
  | comp first rest hf hr =>
      rw [Certificate.forwardState_comp, Certificate.forwardState_comp]
      exact (hr _).trans (congrArg _ (hf x))

end TorchLean.Monotonicity
