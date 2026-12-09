/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.LayerNorm.Derivatives
public import TorchLean.Verify.CROWN.LayerNorm.Enclosure
public import TorchLean.NN.Norm.LayerNorm.Hessian
public import TorchLean.Verify.CROWN.Op.Directed

/-!
# Enclosure by the directed LayerNorm derivative sequence

Successful row evaluation bounds the real first and mixed differentials. The proof follows
the executable centering, mean, reciprocal, and directed arithmetic operations, then applies
the analytic row derivative bounds. Stored affine parameters and epsilon are fixed.
-/

public section

namespace TorchLean.CROWN.LayerNorm

open TorchLean.CROWN.Graph
open TorchLean.Tensor
open TorchLean.CROWN.BoundOps
open FloatLib.Numerics (Interval)
open TorchLean.CROWN.Op.Directed (symBounds_mem)
open TorchLean.RowNorm
open TorchLean.Tape.LawfulNode.Matmul
open scoped BigOperators
open TorchLean.Shape (size)

noncomputable section

variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
variable [NonlinearBoundOps α] [LawfulNonlinearBoundOps α]

local notation "value" => LawfulBoundOps.toReal (α := α)

/-- Successful centering bounds the real centered row, including the directed mean error. -/
theorem centeredRadii?_encloses
    {n : Nat} (hn : 0 < n) (bounds : Fin n → Interval α) (f : Fin n → ℝ)
    (hb : ∀ j, LawfulBoundOps.Contains (bounds j) (f j))
    {radii : Fin n → α} (hout : CROWN.LayerNorm.centeredRadii? bounds = some radii) :
    ∀ j, |f j - (∑ k, f k) / n| ≤ value (radii j) := by
  unfold CROWN.LayerNorm.centeredRadii? at hout
  obtain ⟨_, _, hout⟩ := Option.bind_eq_some_iff.mp hout
  obtain ⟨⟨meanLo, meanHi⟩, hmean, hout⟩ := Option.bind_eq_some_iff.mp hout
  have hm := Interval.mean?_encloses hn bounds f hb hmean
  have hpoint := Tensor.sequenceFinM_get_of_eq_some hout
  intro j
  obtain ⟨centered, hcentered, hj⟩ := Option.bind_eq_some_iff.mp (hpoint j)
  have heq := Interval.ofFiniteEndpoints?_eq_of_eq_some hcentered
  subst centered
  have hjEq := Option.some.inj hj
  rw [← hjEq]
  obtain ⟨hlo, hhi⟩ := sub_encloses (hb j) hm
  exact Interval.abs_le_absUpper hlo hhi

/-- The successful radius mean bounds the exact mean of any enclosed nonnegative row. -/
theorem meanRadius?_encloses
    {n : Nat} (hn : 0 < n) (radii : Fin n → α) (f : Fin n → ℝ)
    (hf : ∀ j, 0 ≤ f j ∧ f j ≤ value (radii j))
    {result : α} (hout : CROWN.LayerNorm.meanRadius? radii = some result) :
    0 ≤ (∑ j, f j) / n ∧ (∑ j, f j) / n ≤ value result := by
  unfold CROWN.LayerNorm.meanRadius? at hout
  obtain ⟨⟨lo, hi⟩, hmean, hout⟩ := Option.bind_eq_some_iff.mp hout
  have heq := Option.some.inj hout
  subst result
  refine ⟨div_nonneg (Finset.sum_nonneg fun j _ => (hf j).1) (Nat.cast_nonneg n), ?_⟩
  have hb (j : Fin n) : LawfulBoundOps.Contains ⟨0, radii j⟩ (f j) := by
    simpa only [LawfulBoundOps.Contains, LawfulBoundOps.toReal_zero (α := α)] using hf j
  exact (Interval.mean?_encloses hn _ f hb hmean).2

omit [NonlinearBoundOps α] [LawfulNonlinearBoundOps α] in
private theorem nonneg_mulUp {a b : α} {x y : ℝ}
    (hx : 0 ≤ x ∧ x ≤ value a) (hy : 0 ≤ y ∧ y ≤ value b) :
    0 ≤ x * y ∧ x * y ≤ value (mulUp a b) :=
  ⟨mul_nonneg hx.1 hy.1,
    (mul_le_mul hx.2 hy.2 hy.1 (hx.1.trans hx.2)).trans (LawfulBoundOps.le_mulUp _ _)⟩

omit [NonlinearBoundOps α] [LawfulNonlinearBoundOps α] in
private theorem nonneg_addUp {a b : α} {x y : ℝ}
    (hx : 0 ≤ x ∧ x ≤ value a) (hy : 0 ≤ y ∧ y ≤ value b) :
    0 ≤ x + y ∧ x + y ≤ value (addUp a b) :=
  ⟨add_nonneg hx.1 hy.1, (add_le_add hx.2 hy.2).trans (LawfulBoundOps.le_addUp _ _)⟩

omit [LawfulNonlinearBoundOps α] in
/-- A successful derivative row has strictly positive interpreted epsilon. -/
theorem derivRow?_epsilon_pos
    {n : Nat}
    (input left right mixed : Fin n → Interval α) (gamma : Tensor α [n]) (epsilon : α)
    {result : (Tensor α [n] × Tensor α [n]) × (Tensor α [n] × Tensor α [n])}
    (hout : LayerNorm.derivRow? input left right mixed gamma epsilon = some result) :
    0 < value epsilon := by
  unfold LayerNorm.derivRow? at hout
  obtain ⟨_, _, hout⟩ := Option.bind_eq_some_iff.mp hout
  split at hout
  · contradiction
  · rename_i h
    have hpos : (0 : α) < epsilon := by simpa using h
    simpa only [LawfulBoundOps.toReal_zero (α := α)] using
      (LawfulBoundOps.lt_iff 0 epsilon).mp hpos

/--
The actual directed row sequence encloses the analytic first and mixed differentials.

Only scalar operation laws, literal interpretations, the four upstream row enclosures,
and a successful return are assumed. Every intermediate radius is bounded in this proof.
-/
theorem derivRow?_encloses
    (htwo : value (2 : α) = 2) (hthree : value (3 : α) = 3)
    (hfour : value (4 : α) = 4) {m n : Nat} (hn : 0 < n)
    (input left right mixed : Fin n → Interval α) (gamma : Tensor α [n]) (epsilon : α)
    (X A B C : Vec (Shape.size [m, n])) (i : Fin m)
    (hx : ∀ j, LawfulBoundOps.Contains (input j) (X (idxMN i j)))
    (ha : ∀ j, LawfulBoundOps.Contains (left j) (A (idxMN i j)))
    (hb : ∀ j, LawfulBoundOps.Contains (right j) (B (idxMN i j)))
    (hc : ∀ j, LawfulBoundOps.Contains (mixed j) (C (idxMN i j)))
    {firstLo firstHi mixedLo mixedHi : Tensor α [n]}
    (hout : LayerNorm.derivRow? input left right mixed gamma epsilon =
      some ((firstLo, firstHi), (mixedLo, mixedHi))) :
    ∀ j,
      (value (firstLo.getScalar j) ≤
          value (gamma.getScalar j) * normalizedDerivCLM X (value epsilon) i j A ∧
        value (gamma.getScalar j) * normalizedDerivCLM X (value epsilon) i j A ≤
          value (firstHi.getScalar j)) ∧
      (value (mixedLo.getScalar j) ≤
          value (gamma.getScalar j) * normalizedMixed X A B C (value epsilon) i j ∧
        value (gamma.getScalar j) * normalizedMixed X A B C (value epsilon) i j ≤
          value (mixedHi.getScalar j)) := by
  have hε := CROWN.LayerNorm.derivRow?_epsilon_pos input left right mixed gamma epsilon hout
  unfold LayerNorm.derivRow? at hout
  obtain ⟨_, _, hout⟩ := Option.bind_eq_some_iff.mp hout
  split at hout
  · contradiction
  · obtain ⟨⟨rootLo, rootHi⟩, hroot, hout⟩ := Option.bind_eq_some_iff.mp hout
    obtain ⟨_, _, hout⟩ := Option.bind_eq_some_iff.mp hout
    split at hout
    · contradiction
    · obtain ⟨⟨reciprocalLo, t⟩, hreciprocal, hout⟩ := Option.bind_eq_some_iff.mp hout
      obtain ⟨_, _, hout⟩ := Option.bind_eq_some_iff.mp hout
      -- `t` bounds `1 / sqrt ε` above; `ht3` and `ht5` bound its cube and fifth power.
      have hpoint (a : α) {x : ℝ} (h : value a = x) : LawfulBoundOps.Contains (.point a) x :=
        ⟨h.le, h.ge⟩
      have hrootBounds := LawfulNonlinearBoundOps.encloses.sqrt hroot (hpoint epsilon rfl)
      have htBounds := LawfulNonlinearBoundOps.encloses.div hreciprocal
        (hpoint 1 (LawfulBoundOps.toReal_one (α := α))) hrootBounds
      have ht : 0 ≤ (Real.sqrt (value epsilon))⁻¹ ∧
          (Real.sqrt (value epsilon))⁻¹ ≤ value t :=
        ⟨inv_nonneg.mpr (Real.sqrt_nonneg _), by simpa only [one_div] using htBounds.2⟩
      have ht3 := nonneg_mulUp (nonneg_mulUp ht ht) ht
      have ht5 := nonneg_mulUp (nonneg_mulUp ht3 ht) ht
      simp only [← pow_succ, ← pow_two] at ht3 ht5
      obtain ⟨u, huResult, hout⟩ := Option.bind_eq_some_iff.mp hout
      obtain ⟨a, haResult, hout⟩ := Option.bind_eq_some_iff.mp hout
      obtain ⟨b, hbResult, hout⟩ := Option.bind_eq_some_iff.mp hout
      obtain ⟨c, hcResult, hout⟩ := Option.bind_eq_some_iff.mp hout
      -- `u`, `a`, `b` and `c` bound the centered input and the three centered differentials.
      have hu := CROWN.LayerNorm.centeredRadii?_encloses hn input _ hx huResult
      have hca := CROWN.LayerNorm.centeredRadii?_encloses hn left _ ha haResult
      have hcb := CROWN.LayerNorm.centeredRadii?_encloses hn right _ hb hbResult
      have hcc := CROWN.LayerNorm.centeredRadii?_encloses hn mixed _ hc hcResult
      replace hu : ∀ j, |centered X i j| ≤ value (u j) := by
        simpa only [centered, Fintype.expect_eq_sum_div_card, Fintype.card_fin] using hu
      replace hca : ∀ j, |centered A i j| ≤ value (a j) := by
        simpa only [centered, Fintype.expect_eq_sum_div_card, Fintype.card_fin] using hca
      replace hcb : ∀ j, |centered B i j| ≤ value (b j) := by
        simpa only [centered, Fintype.expect_eq_sum_div_card, Fintype.card_fin] using hcb
      replace hcc : ∀ j, |centered C i j| ≤ value (c j) := by
        simpa only [centered, Fintype.expect_eq_sum_div_card, Fintype.card_fin] using hcc
      have hu0 j : 0 ≤ value (u j) ∧ value (u j) ≤ value (u j) :=
        ⟨(abs_nonneg _).trans (hu j), le_rfl⟩
      have ha0 j : 0 ≤ value (a j) ∧ value (a j) ≤ value (a j) :=
        ⟨(abs_nonneg _).trans (hca j), le_rfl⟩
      have hb0 j : 0 ≤ value (b j) ∧ value (b j) ≤ value (b j) :=
        ⟨(abs_nonneg _).trans (hcb j), le_rfl⟩
      have hc0 j : 0 ≤ value (c j) ∧ value (c j) ≤ value (c j) :=
        ⟨(abs_nonneg _).trans (hcc j), le_rfl⟩
      have htwoBounds : 0 ≤ (2 : ℝ) ∧ 2 ≤ value (2 : α) := by
        rw [htwo]
        norm_num
      -- `qLeft`, `qRight` and `qMixed` bound `varianceFirstRadius` and `varianceMixedRadius`.
      obtain ⟨qLeft, hqLeft, hout⟩ := Option.bind_eq_some_iff.mp hout
      obtain ⟨qRight, hqRight, hout⟩ := Option.bind_eq_some_iff.mp hout
      obtain ⟨qMixed, hqMixed, hout⟩ := Option.bind_eq_some_iff.mp hout
      have hqL := CROWN.LayerNorm.meanRadius?_encloses hn _ _
        (fun j => nonneg_mulUp htwoBounds (nonneg_mulUp (hu0 j) (ha0 j))) hqLeft
      have hqR := CROWN.LayerNorm.meanRadius?_encloses hn _ _
        (fun j => nonneg_mulUp htwoBounds (nonneg_mulUp (hu0 j) (hb0 j))) hqRight
      have hqM := CROWN.LayerNorm.meanRadius?_encloses hn _ _
        (fun j => nonneg_mulUp htwoBounds
          (nonneg_addUp (nonneg_mulUp (ha0 j) (hb0 j))
            (nonneg_mulUp (hu0 j) (hc0 j)))) hqMixed
      rw [← Finset.mul_sum] at hqL hqR hqM
      change 0 ≤ varianceFirstRadius (fun j => value (u j)) (fun j => value (a j)) ∧
        varianceFirstRadius (fun j => value (u j)) (fun j => value (a j)) ≤ value qLeft at hqL
      change 0 ≤ varianceFirstRadius (fun j => value (u j)) (fun j => value (b j)) ∧
        varianceFirstRadius (fun j => value (u j)) (fun j => value (b j)) ≤ value qRight at hqR
      change 0 ≤ varianceMixedRadius (fun j => value (u j)) (fun j => value (a j))
          (fun j => value (b j)) (fun j => value (c j)) ∧
        varianceMixedRadius (fun j => value (u j)) (fun j => value (a j))
          (fun j => value (b j)) (fun j => value (c j)) ≤ value qMixed at hqM
      -- With `1/2` and `3/4` rounded up, `hrL`, `hrR` and `hrM` bound `invStdFirstRadius` and
      -- `inverseMixedRadius`.
      obtain ⟨⟨halfLo, halfHi⟩, hhalf, hout⟩ := Option.bind_eq_some_iff.mp hout
      obtain ⟨⟨threeQuartersLo, threeQuartersHi⟩, hthreeQuarters, hout⟩ :=
        Option.bind_eq_some_iff.mp hout
      have hhalfBounds := LawfulNonlinearBoundOps.encloses.div hhalf
        (hpoint 1 (LawfulBoundOps.toReal_one (α := α))) (hpoint 2 htwo)
      have hthreeQuartersBounds := LawfulNonlinearBoundOps.encloses.div hthreeQuarters
        (hpoint 3 hthree) (hpoint 4 hfour)
      have hhalfUpper : 0 ≤ (1 / 2 : ℝ) ∧ (1 / 2 : ℝ) ≤ value halfHi :=
        ⟨by norm_num, hhalfBounds.2⟩
      have hthreeQuartersUpper : 0 ≤ (3 / 4 : ℝ) ∧ (3 / 4 : ℝ) ≤ value threeQuartersHi :=
        ⟨by norm_num, hthreeQuartersBounds.2⟩
      have hrL := nonneg_mulUp (nonneg_mulUp hhalfUpper ht3) hqL
      have hrR := nonneg_mulUp (nonneg_mulUp hhalfUpper ht3) hqR
      have hrM := nonneg_addUp
        (nonneg_mulUp (nonneg_mulUp (nonneg_mulUp hthreeQuartersUpper ht5) hqL) hqR)
        (nonneg_mulUp (nonneg_mulUp hhalfUpper ht3) hqM)
      obtain ⟨radii, hradii, hout⟩ := Option.bind_eq_some_iff.mp hout
      have hpoint := Tensor.sequenceFinM_get_of_eq_some hradii
      have houtEq := Option.some.inj hout
      cases houtEq
      -- At entry `j` both intervals are symmetric about `0`, with radius `|γ j|` times a bound on
      -- the analytic differential.
      intro j
      simp only [Tensor.getScalar_ofFn]
      have hj := hpoint j
      obtain ⟨scale, hscale, hj⟩ := Option.bind_eq_some_iff.mp hj
      have hscaleEq := Interval.ofFiniteEndpoints?_eq_of_eq_some hscale
      subst scale
      have hs := Interval.abs_le_absUpper (le_refl (value (gamma.getScalar j)))
        (le_refl (value (gamma.getScalar j)))
      have hs0 := And.intro (abs_nonneg (value (gamma.getScalar j))) hs
      have hfirst := nonneg_mulUp hs0
        (nonneg_addUp (nonneg_mulUp (ha0 j) ht) (nonneg_mulUp (hu0 j) hrL))
      have hsecond := nonneg_mulUp hs0
        (nonneg_addUp
          (nonneg_addUp (nonneg_mulUp (hc0 j) ht) (nonneg_mulUp (ha0 j) hrR))
          (nonneg_addUp (nonneg_mulUp (hb0 j) hrL) (nonneg_mulUp (hu0 j) hrM)))
      have hfirstAnalytic := mul_le_mul_of_nonneg_left
        (abs_normalizedDerivCLM_le_centered hε X A i j _ _ hu hca)
            (abs_nonneg (value (gamma.getScalar j)))
      have hsecondAnalytic := mul_le_mul_of_nonneg_left
        (abs_normalizedMixed_le hε X A B C i j _ _ _ _ hu hca hcb hcc)
        (abs_nonneg (value (gamma.getScalar j)))
      have hfirstAbs := hfirstAnalytic.trans hfirst.2
      have hsecondUpper := hsecond.2
      simp only [← add_assoc] at hsecondUpper
      have hsecondAbs := hsecondAnalytic.trans hsecondUpper
      rw [← abs_mul] at hfirstAbs hsecondAbs
      obtain ⟨firstBounds, hfirstBounds, hj⟩ := Option.bind_eq_some_iff.mp hj
      obtain ⟨secondBounds, hsecondBounds, hj⟩ := Option.bind_eq_some_iff.mp hj
      have hfirstEq := Interval.ofFiniteEndpoints?_eq_of_eq_some hfirstBounds
      have hsecondEq := Interval.ofFiniteEndpoints?_eq_of_eq_some hsecondBounds
      subst firstBounds
      subst secondBounds
      have hjEq := Option.some.inj hj
      rw [← hjEq]
      exact ⟨symBounds_mem rfl hfirstAbs, symBounds_mem rfl hsecondAbs⟩

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/--
Successful derivative evaluation contains the actual derivatives of the composed affine row.

The input intervals enclose the upstream value and its actual first and mixed derivatives.
Differentiability of the left differential supplies the mixed chain rule. No premise assumes
a bound on either output derivative or on any computed intermediate radius.
-/
theorem derivRow?_sound
    (htwo : value (2 : α) = 2) (hthree : value (3 : α) = 3)
    (hfour : value (4 : α) = 4) {m n : Nat} (hn : 0 < n)
    (input left right mixed : Fin n → Interval α) (gamma : Tensor α [n]) (epsilon : α)
    (X : E → Vec (Shape.size [m, n])) (p v w : E)
    (hX : ∀ q, DifferentiableAt ℝ X q)
    (DA : E →L[ℝ] Vec (Shape.size [m, n]))
    (hA : HasFDerivAt (fun q => fderiv ℝ X q v) DA p)
    (i : Fin m) (beta : Fin n → ℝ)
    (hx : ∀ j, LawfulBoundOps.Contains (input j) (X p (idxMN i j)))
    (ha : ∀ j, LawfulBoundOps.Contains (left j) (fderiv ℝ X p v (idxMN i j)))
    (hb : ∀ j, LawfulBoundOps.Contains (right j) (fderiv ℝ X p w (idxMN i j)))
    (hc : ∀ j, LawfulBoundOps.Contains (mixed j) (DA w (idxMN i j)))
    {firstLo firstHi mixedLo mixedHi : Tensor α [n]}
    (hout : LayerNorm.derivRow? input left right mixed gamma epsilon =
      some ((firstLo, firstHi), (mixedLo, mixedHi))) :
    ∀ j, let y := fun q => value (gamma.getScalar j) * normalized (X q) (value epsilon) i j + beta j
      (value (firstLo.getScalar j) ≤ fderiv ℝ y p v ∧
        fderiv ℝ y p v ≤ value (firstHi.getScalar j)) ∧
      (value (mixedLo.getScalar j) ≤ fderiv ℝ (fun q => fderiv ℝ y q v) p w ∧
        fderiv ℝ (fun q => fderiv ℝ y q v) p w ≤ value (mixedHi.getScalar j)) := by
  have hε := CROWN.LayerNorm.derivRow?_epsilon_pos input left right mixed gamma epsilon hout
  have hrow := CROWN.LayerNorm.derivRow?_encloses htwo hthree hfour hn
    input left right mixed gamma epsilon (X p) (fderiv ℝ X p v) (fderiv ℝ X p w)
    (DA w) i hx ha hb hc hout
  intro j
  dsimp only
  have hfirst :
      fderiv ℝ (fun q => value (gamma.getScalar j) * normalized (X q) (value epsilon) i j + beta j)
          p v =
        value (gamma.getScalar j) *
            normalizedDerivCLM (X p) (value epsilon) i j (fderiv ℝ X p v) := by
    have hd : HasFDerivAt
        (fun q => value (gamma.getScalar j) * normalized (X q) (value epsilon) i j + beta j)
        (value (gamma.getScalar j) •
          (normalizedDerivCLM (X p) (value epsilon) i j).comp (fderiv ℝ X p)) p :=
      (((hasFDerivAt_normalized (X p) i j (rowVar_add_pos hε _ i)).comp p
          (hX p).hasFDerivAt).const_mul
        (value (gamma.getScalar j))).add_const (beta j)
    exact congrArg (fun D : E →L[ℝ] ℝ => D v) hd.fderiv
  rw [hfirst, fderiv_fderiv_affine_normalized_comp hε X p v w hX DA hA]
  exact hrow j

/-- Exact real endpoints need no additional scalar or literal interpretation assumptions. -/
theorem derivRow?_sound_real
    {m n : Nat} (hn : 0 < n)
    (input left right mixed : Fin n → Interval ℝ) (gamma : Tensor ℝ [n]) (epsilon : ℝ)
    (X : E → Vec (Shape.size [m, n])) (p v w : E)
    (hX : ∀ q, DifferentiableAt ℝ X q)
    (DA : E →L[ℝ] Vec (Shape.size [m, n]))
    (hA : HasFDerivAt (fun q => fderiv ℝ X q v) DA p)
    (i : Fin m) (beta : Fin n → ℝ)
    (hx : ∀ j, (input j).lo ≤ X p (idxMN i j) ∧ X p (idxMN i j) ≤ (input j).hi)
    (ha : ∀ j, (left j).lo ≤ fderiv ℝ X p v (idxMN i j) ∧
      fderiv ℝ X p v (idxMN i j) ≤ (left j).hi)
    (hb : ∀ j, (right j).lo ≤ fderiv ℝ X p w (idxMN i j) ∧
      fderiv ℝ X p w (idxMN i j) ≤ (right j).hi)
    (hc : ∀ j, (mixed j).lo ≤ DA w (idxMN i j) ∧ DA w (idxMN i j) ≤ (mixed j).hi)
    {firstLo firstHi mixedLo mixedHi : Tensor ℝ [n]}
    (hout : LayerNorm.derivRow? input left right mixed gamma epsilon =
      some ((firstLo, firstHi), (mixedLo, mixedHi))) :
    ∀ j, let y := fun q => gamma.getScalar j * normalized (X q) epsilon i j + beta j
      (firstLo.getScalar j ≤ fderiv ℝ y p v ∧ fderiv ℝ y p v ≤ firstHi.getScalar j) ∧
      (mixedLo.getScalar j ≤ fderiv ℝ (fun q => fderiv ℝ y q v) p w ∧
        fderiv ℝ (fun q => fderiv ℝ y q v) p w ≤ mixedHi.getScalar j) :=
  CROWN.LayerNorm.derivRow?_sound (α := ℝ) rfl rfl rfl hn
    input left right mixed gamma epsilon X p v w hX DA hA i beta hx ha hb hc hout

end

end TorchLean.CROWN.LayerNorm
