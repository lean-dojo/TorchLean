/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Stable.Certificate
import TorchLean.Verify.RuntimeApprox.InverseTrigonometric

/-!
# Programs that round once

A target (`Target n`) is a real function `F` of `n` inputs on a domain `D`, with a comparator that
compares `F` at every rational point of `D` with every rational. In a configured binary format,
`t.once d x` rounds the target once at the finite inputs `x` of `D` through
`ConfiguredBinary.Elementary.roundOnce`, and `t.program` is the program that returns it; with a
sign policy `t.program zeroSign` returns a zero of the sign `zeroSign d x` instead where that is
given. A program computes the target (`Target.Computes`) when it reads as `F` over ℝ on `D` and, at
every finite input of `D` in an IEEE format, its result has the real value of `t.once d x` where
that is finite and is `t.once d x` elsewhere. `t.program zeroSign` computes `t` for every sign
policy (`computes_program`).

In every IEEE binary format, a program that computes a target
* at the finite inputs of `D`, returns the nearest-even rounding of `F` wherever `|F| < Θ`
  (`Computes.roundsOnce`), so a finite zero wherever `F` is zero (`Computes.zeroExact`), and the
  infinity of the sign of `F` wherever `Θ ≤ |F|` (`Computes.overflows`);
* covers `D` with no gap: every input is a zero, below, above or band input with the outcome of
  its part (`Computes.covers`);
* has the certificate of `OnceRounding.claim` on `D`, with budget `(u, max 0 (η - u * |F|))` and
  band `(η, Θ)`, given a point of `D` with coordinates in `{-1, 0, 1}` where `1/4 < |F| ≤ 1`
  (`Computes.certificate`). Such a point is a finite input of every IEEE format
  (`Binary.isFinite_and_toReal_ofSign`), and its answer lies in the band (`mem_band`).

In every configured binary format, `t.program zeroSign` returns the zero of the sign `zeroSign d x`,
or `+0` where that is not given, at the finite inputs of `D` where `F` is zero (`program_zero`).

The repair `t.repair p` of a program `p` returns the result of `p` where it is finite and not zero
(`repair_eq`), and the result of `t.program` where it is zero or not finite (`repair_eq_program`).
In every IEEE binary format, its result is finite and not zero at the finite inputs of `D` where
`|F|` lies in the band `(η, Θ)` (`repair_finite`), and at every finite input of `D` it is rejected
exactly where `p` is rejected with a result that is finite and not zero (`rejected_repair_iff`).

Targets come from functions that are rational at the rational points of the domain (`ofRat`) and
from ratios `(α * exp r + β) / (γ * exp r + δ)` whose coefficients and exponent are rational at the
rational points (`ofExp`). The reciprocal square root `(√x)⁻¹` on `x > 0` is a target (`rsqrt`), and
FloatLib's `rSqrt` computes it (`computes_rsqrt`), with a certificate (`certificate_rsqrt`). The
floor of a quotient `⌊a / b⌋` on `b ≠ 0` is a rational target (`floorDiv`). Floor division rounded
once (`floorDivProgram`) is `floorDiv.program` with the sign policy of IEEE 754 division: a zero
result is the zero signed by the exclusive or of the sign bits of `a` and `b`. It has a certificate
(`certificate_floorDiv`), and in every configured binary format it returns that signed zero at the
finite inputs where `b ≠ 0` and `⌊a / b⌋ = 0` (`floorDivProgram_zero`).

The results hold for every target. Those on `Computes` hold for every program that computes it,
and those on `repair` for every program.
-/

@[expose] public section

namespace TorchLean.Stable

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats.Formats.BinaryInterchange.Model.Transcendentals.Certified (overflowThreshold)
open NumberSystem (Value isFinite toReal valid)

variable {n : ℕ}

/-- The value `-1`, `0` or `1` of a configured binary format, by a sign. -/
def Binary.ofSign (d : Binary.Descriptor) : SignType → Value d
  | .zero => (0 : ExecFloat (Configured.Family d.format d.code d.plan))
  | .neg => (-1 : ExecFloat (Configured.Family d.format d.code d.plan))
  | .pos => (1 : ExecFloat (Configured.Family d.format d.code d.plan))

/-- In an IEEE format the value of a sign is finite and denotes the sign. -/
theorem Binary.isFinite_and_toReal_ofSign {d : Binary.Descriptor} (hd : valid d) (s : SignType) :
    isFinite (Binary.ofSign d s) = true ∧ toReal (Binary.ofSign d s) = s := by
  have h1 := ExecFloat.Binary.isFinite_one (format := d.format) (plan := d.plan) (code := d.code) hd
  have h2 := ExecFloat.Binary.toReal_one (format := d.format) (plan := d.plan) (code := d.code) hd
  cases s
  · exact ⟨ExecFloat.Binary.isFinite_zero, ExecFloat.Binary.toReal_zero⟩
  · refine ⟨(ExecFloat.Binary.isFinite_neg _).trans h1, ?_⟩
    show Model.toReal (ExecFloat.Binary.toModel
      (-1 : ExecFloat (Configured.Family d.format d.code d.plan))) = -1
    rw [ExecFloat.Binary.toModel_neg, Model.toReal_neg _ h1]
    exact congrArg Neg.neg h2
  · exact ⟨h1, h2⟩

/-- In an IEEE format every magnitude in `(1/4, 1]` lies in the band `(η, Θ)`. -/
theorem mem_band {d : Binary.Descriptor} (hd : valid d) {y : ℝ} (h1 : 1 / 4 < |y|) (h3 : |y| ≤ 1) :
    |y| ∈ OnceRounding.band d := by
  have hη : Model.underflowErrorAt d.format ≤ (2 : ℝ) ^ (-2 : ℤ) :=
    Model.underflowErrorAt_le_zpow d.format (by
      have := d.format.exponentBias_pos
      have := d.format.fracWidth_pos
      simp only [FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent,
        Int.ofNat_eq_natCast]
      omega)
  have hΘ := Model.Transcendentals.CorrectlyRounded.one_lt_overflowThreshold (fmt := d.format) hd
  have h4 : (2 : ℝ) ^ (-2 : ℤ) = 1 / 4 := by norm_num
  exact ⟨(hη.trans_eq h4).trans_lt h1, h3.trans_lt hΘ⟩

/-- A real function of `n` inputs on a domain, with a comparator of its values at the rational
points of the domain. -/
structure Target (n : ℕ) where
  /-- The real function. -/
  toFun : (Fin n → ℝ) → ℝ
  /-- The domain. -/
  domain : Set (Fin n → ℝ)
  /-- The comparator: at a rational point `q` of the domain, `compare q` compares `F q` with
  rationals. -/
  compare : (Fin n → ℚ) → ℚ → Ordering
  /-- At the rational points of the domain, `compare` compares `F` with rationals. -/
  compare_eq : ∀ q : Fin n → ℚ, (fun i => (q i : ℝ)) ∈ domain →
    ∀ b : ℚ, compare q b = cmp (toFun fun i => (q i : ℝ)) (b : ℝ)

namespace Target

variable (t : Target n)

/-- `ConfiguredBinary.Elementary.roundOnce` of the comparator at the inputs `x` of format `d`: at
finite inputs whose real values lie in the domain, the target rounded once to nearest even
(`once_eq`), and the invalid result when an input is not finite. -/
def once (d : Binary.Descriptor) (x : Fin n → Value d) : Model d.format :=
  ConfiguredBinary.Elementary.roundOnce t.compare d.format fun i => ExecFloat.Binary.toModel (x i)

/-- The program that returns `t.once`, the target rounded once at the finite inputs of the
domain, except that where `zeroSign d x` is a sign bit and `t.once d x` is zero it returns the zero
of that sign. By default it returns `t.once` everywhere. -/
noncomputable def program
    (zeroSign : ∀ d : Binary.Descriptor, (Fin n → Value d) → Option Bool := fun _ _ => none) :
    Program Binary.Descriptor n where
  real := t.toFun
  float d x := ExecFloat.Binary.ofModel <| (zeroSign d x).elim (t.once d x) fun s =>
    if Model.isZero (t.once d x) then Model.zero d.format s else t.once d x

/-- `p` computes the target: it reads as `F` over ℝ on the domain, and at every finite input of
the domain in an IEEE format its result has the real value of `t.once` where that is finite and
is `t.once` elsewhere. -/
structure Computes (p : Program Binary.Descriptor n) : Prop where
  /-- The program reads as `F` over ℝ on the domain. -/
  real : ∀ v ∈ t.domain, p.real v = t.toFun v
  /-- Where `t.once` is finite, the result is finite with its real value. -/
  finite : ∀ d : Binary.Descriptor, valid d → ∀ x ∈ finiteInputs (fun _ => t.domain) d,
    Model.isFinite (t.once d x) = true →
      isFinite (p.float d x) = true ∧ toReal (p.float d x) = Model.toReal (t.once d x)
  /-- Where `t.once` is not finite, the result is `t.once`. -/
  infinite : ∀ d : Binary.Descriptor, valid d → ∀ x ∈ finiteInputs (fun _ => t.domain) d,
    Model.isFinite (t.once d x) = false → ExecFloat.Binary.toModel (p.float d x) = t.once d x

/-- The program that returns `t.once`, with zeros of any sign, computes the target. -/
theorem computes_program
    (zeroSign : ∀ d : Binary.Descriptor, (Fin n → Value d) → Option Bool := fun _ _ => none) :
    t.Computes (t.program zeroSign) := by
  have he : ∀ d x, ExecFloat.Binary.toModel ((t.program zeroSign).float d x) =
      (zeroSign d x).elim (t.once d x) fun s =>
        if Model.isZero (t.once d x) then Model.zero d.format s else t.once d x :=
    fun _ _ => ExecFloat.Binary.toModel_ofModel _
  refine ⟨fun _ _ => rfl, fun d _ x _ h => ?_, fun d _ x _ h => ?_⟩
  · show Model.isFinite (ExecFloat.Binary.toModel ((t.program zeroSign).float d x)) = true ∧
      Model.toReal (ExecFloat.Binary.toModel ((t.program zeroSign).float d x)) = _
    rw [he]
    cases zeroSign d x with
    | none => exact ⟨h, rfl⟩
    | some s =>
      by_cases hz : Model.isZero (t.once d x) = true
      · rw [Option.elim_some, ite_eq_left hz]
        exact ⟨Model.isFinite_eq_true_of_isZero_eq_true _ (Model.isZero_zero _ _),
          (Model.toReal_zero _ _).trans (Model.toReal_eq_zero_of_isZero _ hz).symm⟩
      · rw [Option.elim_some, ite_eq_right hz]
        exact ⟨h, rfl⟩
  · have hz : ¬Model.isZero (t.once d x) = true := fun hz =>
      absurd (Model.isFinite_eq_true_of_isZero_eq_true _ hz) (by rw [h]; decide)
    rw [he]
    cases zeroSign d x with
    | none => rfl
    | some s => exact ite_eq_right hz

/-- At a finite input of the domain, `t.once` is `roundSigned` of a comparator of the answer. -/
theorem once_eq {d : Binary.Descriptor} {x : Fin n → Value d}
    (hx : x ∈ finiteInputs (fun _ => t.domain) d) :
    ∃ c : ℚ → Ordering, (∀ b : ℚ, c b = cmp (t.toFun (toReal ∘ x)) (b : ℝ)) ∧
      t.once d x = ConfiguredBinary.Elementary.roundSigned d.format c := by
  have hq :
      (fun i =>
        (ConfiguredBinary.Elementary.rats (fun i => ExecFloat.Binary.toModel (x i)) i : ℝ)) =
        toReal ∘ x :=
    funext
      (ConfiguredBinary.Elementary.rats_cast (x := fun i => ExecFloat.Binary.toModel (x i)) hx.1)
  refine ⟨t.compare (ConfiguredBinary.Elementary.rats fun i => ExecFloat.Binary.toModel (x i)),
    fun b => ?_, ConfiguredBinary.Elementary.roundOnce_eq t.compare hx.1⟩
  rw [t.compare_eq (ConfiguredBinary.Elementary.rats fun i => ExecFloat.Binary.toModel (x i))
      (hq ▸ hx.2) b, hq]

/-- At a finite input of the domain where `F` is zero, `t.once` is `+0`. -/
theorem once_zero {d : Binary.Descriptor} {x : Fin n → Value d}
    (hx : x ∈ finiteInputs (fun _ => t.domain) d)
    (h0 : t.toFun (toReal ∘ x) = 0) : t.once d x = Model.zero d.format false := by
  obtain ⟨c, hc, he⟩ := t.once_eq hx
  have hs : decide ((0 : ℝ) < 0) = false := decide_eq_false (lt_irrefl 0)
  rw [he, ConfiguredBinary.Elementary.roundSigned_eq_round hc, h0, abs_zero, hs]
  exact ConfiguredBinary.InverseTrigonometric.round_cmp_zero false

/-- At a finite input of the domain where `F` is zero, the program that rounds the target once
returns the zero of the sign `zeroSign d x`, and `+0` where that is not given. -/
theorem program_zero {zeroSign : ∀ d : Binary.Descriptor, (Fin n → Value d) → Option Bool}
    {d : Binary.Descriptor} {x : Fin n → Value d}
    (hx : x ∈ finiteInputs (fun _ => t.domain) d)
    (h0 : t.toFun (toReal ∘ x) = 0) :
    ExecFloat.Binary.toModel ((t.program zeroSign).float d x) =
      Model.zero d.format ((zeroSign d x).getD false) := by
  refine (ExecFloat.Binary.toModel_ofModel _).trans ?_
  have hz := t.once_zero hx h0
  cases zeroSign d x with
  | none => exact hz
  | some s =>
    rw [Option.elim_some, ite_eq_left (by rw [hz]; exact Model.isZero_zero _ _)]
    rfl

variable {t} {p : Program Binary.Descriptor n}

/-- In every IEEE format, at the finite inputs of the domain where `|F| < Θ`, a program that
computes a target returns the nearest-even rounding of `F`. -/
theorem Computes.roundsOnce (h : t.Computes p) :
    RoundsOnce p t.toFun {d | valid d} fun _ => t.domain := by
  intro d hd x hx hfin
  have hd' : d.format.isIEEE = true := hd
  obtain ⟨c, hc, he⟩ := t.once_eq hx
  obtain ⟨h1, h2⟩ := ConfiguredBinary.Elementary.roundSigned_eq_roundAt hd' hc hfin
  rw [← he] at h1 h2
  obtain ⟨h3, h4⟩ := h.finite d hd x hx h1
  exact ⟨h3, h4.trans h2⟩

/-- In every IEEE format, at the finite inputs of the domain where `Θ ≤ |F|`, a program that
computes a target returns the infinity of the sign of `F`. -/
theorem Computes.overflows (h : t.Computes p) :
    Overflows p t.toFun {d | valid d} fun _ => t.domain := by
  intro d hd x hx hfin
  have hd' : d.format.isIEEE = true := hd
  obtain ⟨c, hc, he⟩ := t.once_eq hx
  have hΘ : (overflowThreshold d.format : ℝ) ≤ |t.toFun (toReal ∘ x)| := not_lt.mp hfin
  have ho := ConfiguredBinary.Elementary.roundSigned_eq_nativeOverflow hd' hc hΘ
  rw [← he] at ho
  have hinf : Model.isFinite (t.once d x) = false := by
    rw [ho]
    exact Model.isFinite_nativeOverflow hd' _
  exact (h.infinite d hd x hx hinf).trans ho

/-- In every IEEE format, at the finite inputs of the domain where `F` is zero, a program that
computes a target returns a finite zero. -/
theorem Computes.zeroExact (h : t.Computes p) :
    ZeroExact p t.toFun {d | valid d} fun _ => t.domain :=
  h.roundsOnce.zeroExact fun _ hd => hd

/-- In an IEEE format, a program that computes a target covers its domain with no gap. -/
theorem Computes.covers (h : t.Computes p) {d : Binary.Descriptor} (hd : valid d) :
    Covers p t.toFun d t.domain (OnceRounding.claim t.toFun fun _ => t.domain) ∅ := by
  have hc := Covers.of_roundsOnce hd
    (fun g hg => h.roundsOnce g (by rw [Set.mem_singleton_iff.mp hg]; exact hd))
    (fun g hg => h.overflows g (by rw [Set.mem_singleton_iff.mp hg]; exact hd)) h.real
  have h0 : {v ∈ t.domain | |t.toFun v| ∈ OnceRounding.holes d} = ∅ :=
    Set.eq_empty_of_forall_notMem fun v hv => Set.notMem_empty _ hv.2
  rwa [h0] at hc

/-- A program that computes a target has the certificate of `OnceRounding.claim` on the domain in
every IEEE binary format, given a point of the domain with coordinates in `{-1, 0, 1}` where
`1/4 < |F| ≤ 1`. -/
theorem Computes.certificate (h : t.Computes p) (s : Fin n → SignType)
    (hD : (fun i => (s i : ℝ)) ∈ t.domain) (h1 : 1 / 4 < |t.toFun fun i => (s i : ℝ)|)
    (h3 : |t.toFun fun i => (s i : ℝ)| ≤ 1) :
    Certificate p t.toFun {d | valid d} (OnceRounding.claim t.toFun fun _ => t.domain) :=
  Certificate.of_roundsOnce h.roundsOnce (fun _ _ => h.real)
    ⟨⟨Binary.binary32, FloatFormat.isIEEE_binary32⟩, fun _ hd => hd⟩ fun d hd => by
      have hx : toReal ∘ (fun i => Binary.ofSign d (s i)) = fun i => (s i : ℝ) :=
        funext fun i => (Binary.isFinite_and_toReal_ofSign hd (s i)).2
      refine ⟨fun i => Binary.ofSign d (s i),
          ⟨fun i => (Binary.isFinite_and_toReal_ofSign hd (s i)).1, ?_⟩, ?_⟩
      · rw [hx]
        exact hD
      · rw [hx]
        exact mem_band hd h1 h3

/-! ## Repair -/

variable (t)

/-- The program that returns the result of `p` where it is finite and not zero, and the result of
`t.program`, the target rounded once, where it is zero or not finite. -/
noncomputable def repair (p : Program Binary.Descriptor n) : Program Binary.Descriptor n where
  real := p.real
  float d x :=
    if isFinite (p.float d x) && !Model.isZero (ExecFloat.Binary.toModel (p.float d x)) then
      p.float d x
    else t.program.float d x

/-- Where the result of `p` is finite and not zero, `t.repair p` returns it. -/
theorem repair_eq {d : Binary.Descriptor} {x : Fin n → Value d} (hf : isFinite (p.float d x) = true)
    (h0 : toReal (p.float d x) ≠ 0) : (t.repair p).float d x = p.float d x := by
  have hz : Model.isZero (ExecFloat.Binary.toModel (p.float d x)) = false :=
    Bool.eq_false_iff.mpr fun hz => h0 (Model.toReal_eq_zero_of_isZero _ hz)
  simp [repair, hf, hz]

/-- Where the result of `p` is zero or not finite, `t.repair p` returns the target rounded once. -/
theorem repair_eq_program {d : Binary.Descriptor} {x : Fin n → Value d}
    (h : isFinite (p.float d x) = true → toReal (p.float d x) = 0) :
    (t.repair p).float d x = t.program.float d x := by
  cases hf : isFinite (p.float d x)
  · simp [repair, hf]
  · have hz : Model.isZero (ExecFloat.Binary.toModel (p.float d x)) = true :=
      (Model.isZero_eq_true_iff_toReal_eq_zero (ExecFloat.Binary.toModel (p.float d x)) hf).mpr
        (h hf)
    simp [repair, hf, hz]

/-- In every IEEE binary format, at the finite inputs of the domain where `|F|` lies in the band
`(η, Θ)`, the result of `t.repair p` is finite and not zero, for every program `p`. -/
theorem repair_finite (p : Program Binary.Descriptor n) {d : Binary.Descriptor} (hd : valid d)
    {x : Fin n → Value d} (hx : x ∈ finiteInputs (fun _ => t.domain) d)
    (hb : |t.toFun (toReal ∘ x)| ∈ OnceRounding.band d) :
    isFinite ((t.repair p).float d x) = true ∧ toReal ((t.repair p).float d x) ≠ 0 := by
  by_cases h : isFinite (p.float d x) = true ∧ toReal (p.float d x) ≠ 0
  · rw [t.repair_eq h.1 h.2]
    exact h
  · rw [t.repair_eq_program fun hf => not_not.mp fun h0 => h ⟨hf, h0⟩]
    obtain ⟨h1, h2, -⟩ := (t.computes_program.covers hd).band.excludes (Set.mem_singleton d) hx hb
    exact ⟨h1, left_ne_zero_of_mul h2.ne'⟩

variable {t} in
/-- In every IEEE binary format, at the finite inputs of the domain, `t.repair p` is rejected
exactly where `p` is rejected with a result that is finite and not zero. -/
theorem rejected_repair_iff {d : Binary.Descriptor} (hd : valid d) {x : Fin n → Value d}
    (hx : x ∈ finiteInputs (fun _ => t.domain) d) :
    Rejected (t.repair p) t.toFun d x ↔
      Rejected p t.toFun d x ∧ isFinite (p.float d x) = true ∧ toReal (p.float d x) ≠ 0 := by
  by_cases h : isFinite (p.float d x) = true ∧ toReal (p.float d x) ≠ 0
  · have he : ∀ q : Program Binary.Descriptor n, q.real = p.real → q.float d x = p.float d x →
        (Rejected q t.toFun d x ↔ Rejected p t.toFun d x) := fun q hr hf => by
      unfold Rejected
      rw [hr, hf]
    rw [he (t.repair p) rfl (t.repair_eq h.1 h.2)]
    exact ⟨fun hr => ⟨hr, h⟩, And.left⟩
  · refine iff_of_false (fun hr => ?_) fun hr => h hr.2
    obtain ⟨h1, -, h3, h4⟩ := hr
    rw [t.repair_eq_program fun hf => not_not.mp fun h0 => h ⟨hf, h0⟩] at h4
    exact (t.computes_program.covers hd).band.not_rejected (Set.mem_singleton d) hx h3
      ⟨h1, rfl, h3, h4⟩

end Target

/-! ## Targets -/

namespace Target

/-- The target of a function whose value at each rational point `q` of `D` is the rational
`val q`. -/
def ofRat (F : (Fin n → ℝ) → ℝ) (D : Set (Fin n → ℝ)) (val : (Fin n → ℚ) → ℚ)
    (hF : ∀ q : Fin n → ℚ, (fun i => (q i : ℝ)) ∈ D → F (fun i => (q i : ℝ)) = val q) :
    Target n where
  toFun := F
  domain := D
  compare q b := cmp (val q) b
  compare_eq q hq b := by
    rw [hF q hq]
    exact (Rat.cast_strictMono.cmp_map_eq _ _).symm

/-- The target of a function that is `(α * exp r + β) / (γ * exp r + δ)` at the rational points
of `D`, with coefficients and exponent that are rational at each rational point. -/
def ofExp (F : (Fin n → ℝ) → ℝ) (D : Set (Fin n → ℝ)) (α β γ δ r : (Fin n → ℚ) → ℚ)
    (hF : ∀ q : Fin n → ℚ, (fun i => (q i : ℝ)) ∈ D → F (fun i => (q i : ℝ)) =
      ((α q : ℝ) * Real.exp (r q) + β q) / ((γ q : ℝ) * Real.exp (r q) + δ q)) :
    Target n where
  toFun := F
  domain := D
  compare q := ConfiguredBinary.Elementary.expRatioCompare (α q) (β q) (γ q) (δ q) (r q)
  compare_eq q hq b := by
    rw [hF q hq]
    exact ConfiguredBinary.Elementary.expRatioCompare_eq _ _ _ _ _ b

/-- The reciprocal square root `(√x)⁻¹` on `x > 0`, compared through exact squares. -/
noncomputable def rsqrt : Target 1 where
  toFun v := (Real.sqrt (v 0))⁻¹
  domain := {v | 0 < v 0}
  compare q := Formats.Posit.Model.RootRounding.compareRoot (q 0)⁻¹ 2
  compare_eq q hq b := by
    have h0 : (0 : ℝ) < q 0 := hq
    show Formats.Posit.Model.RootRounding.compareRoot (q 0)⁻¹ 2 b = cmp (Real.sqrt (q 0))⁻¹ (b : ℝ)
    refine Formats.Posit.Model.RootRounding.compareRoot_eq_real _ 2 _
      (inv_nonneg.mpr (Real.sqrt_nonneg _)) two_ne_zero ?_ b
    rw [inv_pow, Real.sq_sqrt h0.le, Rat.cast_inv]

/-- FloatLib's reciprocal square root, as a program of one input. -/
noncomputable def rsqrtProgram : Program Binary.Descriptor 1 where
  real v := (Real.sqrt (v 0))⁻¹
  float d x := ExecFloat.Binary.rSqrt (format := d.format) (plan := d.plan) (code := d.code) (x 0)

/-- FloatLib's `rSqrt` computes the reciprocal square root on `x > 0`. -/
theorem computes_rsqrt : rsqrt.Computes rsqrtProgram := by
  have he : ∀ d : Binary.Descriptor, ∀ x ∈ finiteInputs (fun _ => rsqrt.domain) d,
      ExecFloat.Binary.toModel (rsqrtProgram.float d x) = rsqrt.once d x := by
    intro d x hx
    have hpos : 0 < Model.toReal (ExecFloat.Binary.toModel (x 0)) := hx.2
    refine (ExecFloat.Binary.toModel_rSqrt _).trans ?_
    rw [ConfiguredBinary.Elementary.rsqrt_eq_roundSigned (hx.1 0) hpos]
    exact (ConfiguredBinary.Elementary.roundOnce_eq rsqrt.compare hx.1).symm
  refine ⟨fun _ _ => rfl, fun d _ x hx h => ?_, fun d _ x hx _ => he d x hx⟩
  show Model.isFinite (ExecFloat.Binary.toModel (rsqrtProgram.float d x)) = true ∧
    Model.toReal (ExecFloat.Binary.toModel (rsqrtProgram.float d x)) = _
  rw [he d x hx]
  exact ⟨h, rfl⟩

/-- FloatLib's `rSqrt` has the certificate of `OnceRounding.claim` on `x > 0` in every IEEE binary
format. -/
theorem certificate_rsqrt :
    Certificate rsqrtProgram rsqrt.toFun {d | valid d}
    (OnceRounding.claim rsqrt.toFun fun _ => rsqrt.domain) := by
  refine computes_rsqrt.certificate (fun _ => .pos) ?_ ?_ ?_ <;> norm_num [rsqrt]

/-- The floor of a quotient `⌊a / b⌋` on `b ≠ 0`, a rational target. -/
noncomputable def floorDiv : Target 2 :=
  ofRat (fun v => (⌊v 0 / v 1⌋ : ℝ)) {v | v 1 ≠ 0} (fun q => (⌊q 0 / q 1⌋ : ℚ)) fun q _ => by
    show (⌊(q 0 : ℝ) / q 1⌋ : ℝ) = ((⌊q 0 / q 1⌋ : ℚ) : ℝ)
    rw [← Rat.cast_div, Rat.floor_cast, Rat.cast_intCast]

/-- Floor division rounded once: `floorDiv.once`, except that a zero result is the zero signed by
the exclusive or of the sign bits of `a` and `b`, as IEEE 754 signs `a / b`. A format without a
signed zero returns its one zero. It computes the target (`computes_program`). -/
noncomputable def floorDivProgram : Program Binary.Descriptor 2 :=
  floorDiv.program fun _ x => some <|
    Bool.xor (Model.signBit (ExecFloat.Binary.toModel (x 0)))
      (Model.signBit (ExecFloat.Binary.toModel (x 1)))

/-- In every configured binary format, at finite inputs `a` and `b` with `b ≠ 0` and
`⌊a / b⌋ = 0`, floor division rounded once returns the zero signed by the exclusive or of the sign
bits of `a` and `b`. -/
theorem floorDivProgram_zero {d : Binary.Descriptor} {x : Fin 2 → Value d}
    (hx : ∀ i, isFinite (x i) = true)
    (hb : toReal (x 1) ≠ 0) (h0 : ⌊toReal (x 0) / toReal (x 1)⌋ = 0) :
    ExecFloat.Binary.toModel (floorDivProgram.float d x) = Model.zero d.format
      (Bool.xor (Model.signBit (ExecFloat.Binary.toModel (x 0)))
        (Model.signBit (ExecFloat.Binary.toModel (x 1)))) :=
  floorDiv.program_zero ⟨hx, hb⟩ (by
    show ((⌊toReal (x 0) / toReal (x 1)⌋ : ℤ) : ℝ) = 0
    rw [h0, Int.cast_zero])

/-- Floor division rounded once has the certificate of `OnceRounding.claim` on `b ≠ 0` in every IEEE
binary format. -/
theorem certificate_floorDiv :
    Certificate floorDivProgram floorDiv.toFun {d | valid d}
    (OnceRounding.claim floorDiv.toFun fun _ => floorDiv.domain) := by
  refine (floorDiv.computes_program _).certificate (fun _ => .pos) ?_ ?_ ?_ <;>
    norm_num [floorDiv, ofRat]

end Target

end TorchLean.Stable
