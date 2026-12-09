/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Stable.Criterion
public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Tensor.Context.Real
public import Mathlib.Basic.Real.Sign

/-!
# Certificates of informative programs

A number system (`NumberSystem`) gives each format a value type, finiteness, a real reading and a
validity condition. A program (`Program`) has a reading over ℝ and one in every format. A claim
(`Claim`) gives each format a domain of real inputs, a set `finiteAnswers` of answers with finite
results, a band of scale values, a mixed budget `(relative, absolute)` and a `grade`.

`Bounds p F m S c` says that in every format of `S` the program `p` computes `F` over ℝ on the
domain, that its result is finite and within the mixed budget of `F` wherever the answer lies in
`finiteAnswers`, and that the budget is at most `grade * m` with `grade < 1` wherever the scale `m`
lies in the positive band, whose answers lie in `finiteAnswers`. `Certificate p F S c m` adds that
`S` is a nonempty set of valid formats, each with a finite input whose scale lies in the band. The
scale `m` defaults to `|F|`, and with it, at an input whose answer lies in the band, the result is
finite, has the sign of the answer and is within `grade * |F|` of it (`Bounds.excludes`).

A number system with a once-rounding (`OnceRounding`) carries its error theory: a mixed budget
wherever the rounding is finite, informative on a positive band, and no informative finite value
below the band. `RoundsOnce` says that a program returns the rounding of its answer wherever that
rounding is finite. With the real equality and a band witness it gives the certificate of
`OnceRounding.claim`, whose budget and grade are the rounding's (`Certificate.of_roundsOnce`).
`Covers` splits the inputs of a domain into zero, below, above, band and gap parts, with the
outcomes of the zero, above and band parts. With the real equality, `RoundsOnce` and `Overflows`
imply `Covers`, with the inputs whose answers lie in a hole as the gap (`Covers.of_roundsOnce`).
A program is rejected at a finite input (`Rejected`) when it reads as the answer over ℝ there, the
answer's magnitude lies in the band, and the result is not finite or is no closer to the answer than
its magnitude. A result whose real value is zero or has the sign opposite to the answer is no closer
to it than its magnitude (`Rejected.of_mul_nonpos`). No input of a certificate's band is rejected
(`Bounds.not_rejected`).

The configured binary formats form a number system (`Binary.Descriptor`), valid at the IEEE
descriptors, with a once-rounding: nearest-even rounding, whose answers with finite rounding are
those below the overflow threshold `Θ` in magnitude, with the budget of `roundAt_mixedError`, the
band `(η, Θ)` and no holes. In an IEEE format a program that reads as the answer over ℝ is rejected
at a finite input iff some finite value is closer to the answer than its magnitude, the answer is
below `Θ` in magnitude, and the result is no closer to the answer than its magnitude
(`Binary.rejected_iff`). An answer at or above `Θ` in magnitude lies outside the band, so it is
never rejected. `Program.ofContext` reads a program written against TorchLean's `Context` over ℝ and
in every configured binary format.

The generic results hold for every number system, program and claim, and the binary results for
every configured binary format, IEEE where stated.
-/

@[expose] public section

namespace TorchLean.Stable

open FloatLib.Numerics

universe u

/-- A number system: a value type per format, finiteness, a real reading, and the formats where
its theorems hold. -/
class NumberSystem (A : Type u) where
  /-- The values of format `f`. -/
  Value : A → Type
  /-- Whether a value is finite. -/
  isFinite : {f : A} → Value f → Bool
  /-- The real number that a value denotes. -/
  toReal : {f : A} → Value f → ℝ
  /-- The formats where the theorems of the number system hold. -/
  valid : A → Prop

open NumberSystem (Value isFinite toReal valid)

variable {A : Type u} {n : ℕ}

/-- A program with `n` inputs, read over ℝ and in every format of a number system. -/
structure Program (A : Type u) [NumberSystem A] (n : ℕ) where
  /-- The reading over ℝ. -/
  real : (Fin n → ℝ) → ℝ
  /-- The reading in format `f`. -/
  float : (f : A) → (Fin n → Value f) → Value f

/-- The finite inputs of format `f` whose real values lie in `D f`. -/
def finiteInputs [NumberSystem A] (D : A → Set (Fin n → ℝ)) (f : A) : Set (Fin n → Value f) :=
  {x | (∀ i, isFinite (x i) = true) ∧ toReal ∘ x ∈ D f}

/-- What a certificate claims in each format: a domain, the answers whose results are finite, a
band of scale values, a mixed budget and a grade. -/
structure Claim (A : Type u) (n : ℕ) where
  /-- The domain of real inputs. -/
  domain : A → Set (Fin n → ℝ)
  /-- The answers whose results are finite. -/
  finiteAnswers : A → Set ℝ
  /-- The scale values where the budget is graded. -/
  band : A → Set ℝ
  /-- The relative part of the mixed budget. -/
  relative : A → (Fin n → ℝ) → ℝ
  /-- The absolute part of the mixed budget. -/
  absolute : A → (Fin n → ℝ) → ℝ
  /-- The grade. -/
  grade : A → (Fin n → ℝ) → ℝ

/-- On the formats `S`, `p` computes `F` over ℝ on the domain, its result is finite and within the
mixed budget `(relative, absolute)` of `F` wherever the answer lies in `finiteAnswers`, and that
budget is at most `grade * m` with `grade < 1` wherever `m` lies in the positive set `band`, whose
answers lie in `finiteAnswers`. -/
structure Bounds [NumberSystem A] (p : Program A n) (F m : (Fin n → ℝ) → ℝ)
    (S : Set A) (c : Claim A n) :
    Prop where
  /-- The program computes `F` over ℝ on the domain. -/
  real : ∀ f ∈ S, ∀ v ∈ c.domain f, p.real v = F v
  /-- The band is positive. -/
  pos : ∀ f ∈ S, ∀ y ∈ c.band f, 0 < y
  /-- An answer whose scale lies in the band lies in `finiteAnswers`. -/
  finiteAnswers_of_band : ∀ f ∈ S, ∀ v ∈ c.domain f, m v ∈ c.band f → F v ∈ c.finiteAnswers f
  /-- Where the answer lies in `finiteAnswers`, the result is finite and within the mixed budget. -/
  bound : ∀ f ∈ S, ∀ x ∈ finiteInputs c.domain f, F (toReal ∘ x) ∈ c.finiteAnswers f →
    isFinite (p.float f x) = true ∧
      MixedError (toReal (p.float f x)) (F (toReal ∘ x)) (c.relative f (toReal ∘ x))
          (c.absolute f (toReal ∘ x))
  /-- Where the scale lies in the band, the budget is at most `grade * m`, with `grade < 1`. -/
  informative : ∀ f ∈ S, ∀ v ∈ c.domain f, m v ∈ c.band f →
    c.relative f v * |F v| + c.absolute f v ≤ c.grade f v * m v ∧ c.grade f v < 1

/-- `Bounds` with the scale `m` on a nonempty set of valid formats, each with a finite input in the
band. The scale defaults to `|F|`, which measures band and grade against the answer. -/
structure Certificate [NumberSystem A] (p : Program A n) (F : (Fin n → ℝ) → ℝ)
    (S : Set A) (c : Claim A n) (m : (Fin n → ℝ) → ℝ := fun v => |F v|) :
    Prop extends Bounds p F m S c where
  /-- The formats form a nonempty set of valid formats. -/
  nonempty_valid : S.Nonempty ∧ ∀ f ∈ S, valid f
  /-- Each format has a finite input of the domain whose scale lies in the band. -/
  witness : ∀ f ∈ S, ∃ x ∈ finiteInputs c.domain f, m (toReal ∘ x) ∈ c.band f

section NumberSystem

variable [NumberSystem A] {p : Program A n} {F m : (Fin n → ℝ) → ℝ} {S : Set A} {c : Claim A n}

/-- With the scale `|F|`, at an input whose answer lies in the band, the result is finite, has the
sign of the answer, and is within `grade * |F|` of it. -/
theorem Bounds.excludes (h : Bounds p F (fun v => |F v|) S c) {f : A} (hf : f ∈ S)
    {x : Fin n → Value f} (hx : x ∈ finiteInputs c.domain f) (hb : |F (toReal ∘ x)| ∈ c.band f) :
    isFinite (p.float f x) = true ∧ 0 < toReal (p.float f x) * F (toReal ∘ x) ∧
      |toReal (p.float f x) - F (toReal ∘ x)| ≤ c.grade f (toReal ∘ x) * |F (toReal ∘ x)| := by
  obtain ⟨hfin, hmix⟩ := h.bound f hf x hx (h.finiteAnswers_of_band f hf _ hx.2 hb)
  obtain ⟨ht, hκ⟩ := h.informative f hf _ hx.2 hb
  have ht' : Tight (c.grade f (toReal ∘ x)) (F (toReal ∘ x)) (c.relative f (toReal ∘ x))
      (c.absolute f (toReal ∘ x)) := ht
  have hF : F (toReal ∘ x) ≠ 0 := abs_pos.mp (h.pos f hf _ hb)
  exact ⟨hfin, (informative_iff_excludes_sign hmix.r_nonneg hmix.a_nonneg).mp
    (ht'.informative hκ hF) _ hmix, ht'.abs_sub_le hmix⟩

end NumberSystem

/-- The once-rounding of a number system with its error theory: a mixed budget wherever the
rounding is finite, informative on the band, and no informative finite value below it. -/
class OnceRounding (A : Type u) extends NumberSystem A where
  /-- The once-rounding of a real answer, read as a real. -/
  round : A → ℝ → ℝ
  /-- The answers whose rounding is finite. -/
  finiteAnswers : A → Set ℝ
  /-- The magnitudes where the rounding is informative. -/
  band : A → Set ℝ
  /-- The magnitudes where no finite value is informative. -/
  below : A → Set ℝ
  /-- The magnitudes outside zero, the band, `below` and the answers without finite rounding. -/
  holes : A → Set ℝ
  /-- The relative part of the rounding's mixed budget. -/
  relative : A → ℝ → ℝ
  /-- The absolute part of the rounding's mixed budget. -/
  absolute : A → ℝ → ℝ
  /-- The largest finite magnitude. -/
  maxFinite : A → ℝ
  /-- The result for an answer without finite rounding, by the sign of the answer. -/
  overflow : (f : A) → Bool → Value f → Prop
  /-- The rounding has the mixed budget wherever it is finite. -/
  mixed : ∀ {f : A} {y : ℝ},
      valid f → y ∈ finiteAnswers f → MixedError (round f y) y (relative f y) (absolute f y)
  /-- On the band the rounding is finite and its budget is informative. -/
  informative : ∀ {f : A} {y : ℝ}, valid f → |y| ∈ band f →
    y ∈ finiteAnswers f ∧ Informative y (relative f y) (absolute f y)
  /-- The band is positive. -/
  pos : ∀ {f : A} {y : ℝ}, valid f → y ∈ band f → 0 < y
  /-- Zero has a finite rounding, and it is zero. -/
  zero : ∀ {f : A}, valid f → 0 ∈ finiteAnswers f ∧ round f 0 = 0
  /-- Every answer is zero, below, without finite rounding, in the band or in a hole. -/
  split : ∀ {f : A} {y : ℝ}, valid f →
    y = 0 ∨ |y| ∈ below f ∨ y ∉ finiteAnswers f ∨ |y| ∈ band f ∨ |y| ∈ holes f
  /-- Below the band, no finite value is closer to the answer than its magnitude. -/
  no_informative : ∀ {f : A} {y : ℝ}, valid f → |y| ∈ below f → ∀ v : Value f,
    isFinite v = true → |y| ≤ |toReal v - y|
  /-- A finite value is at most `maxFinite` in magnitude. -/
  abs_toReal_le_maxFinite : ∀ {f : A}, valid f → ∀ v :
      Value f, isFinite v = true → |toReal v| ≤ maxFinite f

section OnceRounding

variable [OnceRounding A]

/-- The claim of the once-rounding on the domain `D`: the format's `finiteAnswers` and band, the
rounding's budget `(relative, absolute)` at the answer, and the grade
`(relative * |F| + absolute) / |F|`. -/
noncomputable def OnceRounding.claim (F : (Fin n → ℝ) → ℝ)
    (D : A → Set (Fin n → ℝ)) : Claim A n where
  domain := D
  finiteAnswers := OnceRounding.finiteAnswers
  band := OnceRounding.band
  relative f v := OnceRounding.relative f (F v)
  absolute f v := OnceRounding.absolute f (F v)
  grade f v := (OnceRounding.relative f (F v) * |F v| + OnceRounding.absolute f (F v)) / |F v|

/-- `p` is rejected at the input `x` of format `f`: the inputs are finite, `p` reads as `F` over ℝ
there, the answer's magnitude lies in the band, on which the once-rounding of a valid format is
finite and informative, and the result of `p` is not finite or is no closer to the answer than its
magnitude. -/
def Rejected (p : Program A n) (F : (Fin n → ℝ) → ℝ) (f : A) (x : Fin n → Value f) : Prop :=
  (∀ i, isFinite (x i) = true) ∧ p.real (toReal ∘ x) = F (toReal ∘ x) ∧
    |F (toReal ∘ x)| ∈ OnceRounding.band f ∧ (isFinite (p.float f x) = false ∨
      |F (toReal ∘ x)| ≤ |toReal (p.float f x) - F (toReal ∘ x)|)

variable (p : Program A n) (F : (Fin n → ℝ) → ℝ) (S : Set A) (D : A → Set (Fin n → ℝ))

/-- Where the answer has a finite rounding, the result is finite and is that rounding. -/
def RoundsOnce : Prop :=
  ∀ f ∈ S, ∀ x ∈ finiteInputs D f, F (toReal ∘ x) ∈ OnceRounding.finiteAnswers f →
    isFinite (p.float f x) = true ∧ toReal (p.float f x) = OnceRounding.round f (F (toReal ∘ x))

/-- Where the answer is zero, the result is a finite zero. -/
def ZeroExact : Prop :=
  ∀ f ∈ S, ∀ x ∈ finiteInputs D f, F (toReal ∘ x) = 0 →
    isFinite (p.float f x) = true ∧ toReal (p.float f x) = 0

/-- Where the answer has no finite rounding, the result is the overflow value of its sign. -/
def Overflows : Prop :=
  ∀ f ∈ S, ∀ x ∈ finiteInputs D f, F (toReal ∘ x) ∉ OnceRounding.finiteAnswers f →
    OnceRounding.overflow f (decide (F (toReal ∘ x) < 0)) (p.float f x)

/-- Where the answer has no finite rounding, the result is the largest finite value with the
sign of the answer. -/
def Saturates : Prop :=
  ∀ f ∈ S, ∀ x ∈ finiteInputs D f, F (toReal ∘ x) ∉ OnceRounding.finiteAnswers f →
    isFinite (p.float f x) = true ∧ toReal (p.float f x) = Real.sign (F (toReal ∘ x)) *
        OnceRounding.maxFinite f

/-- In format `f`, `p` computes `F` over ℝ on `D₀`, every input of `D₀` outside `gap` is a zero,
below, above or band input, and the zero, above and band inputs have the outcomes of their parts.
-/
structure Covers (f : A) (D₀ : Set (Fin n → ℝ)) (c : Claim A n) (gap : Set (Fin n → ℝ)) :
    Prop where
  /-- The format is valid. -/
  valid : valid f
  /-- The program computes `F` over ℝ on `D₀`. -/
  real : ∀ v ∈ D₀, p.real v = F v
  /-- Every input of `D₀` outside the gap is a zero, below, above or band input. -/
  split : ∀ v ∈ D₀ \ gap,
    F v = 0 ∨ |F v| ∈ OnceRounding.below f ∨ F v ∉ OnceRounding.finiteAnswers f ∨
        (v ∈ c.domain f ∧ |F v| ∈ c.band f)
  /-- At a zero answer the result is a finite zero. -/
  zero : ZeroExact p F {f} fun _ => D₀ \ gap
  /-- At an answer without finite rounding the result overflows or saturates. -/
  above : Overflows p F {f} (fun _ => D₀ \ gap) ∨ Saturates p F {f} fun _ => D₀ \ gap
  /-- The bounds of the claim hold, with the scale `|F|`. -/
  band : Bounds p F (fun v => |F v|) {f} c

variable {p F S D}

/-- A program that rounds once, with the real equality on `D` in valid formats, has the bounds of
`OnceRounding.claim`. -/
theorem Bounds.of_roundsOnce (h : RoundsOnce p F S D)
    (hreal : ∀ f ∈ S, ∀ v ∈ D f, p.real v = F v) (hS : ∀ f ∈ S, valid f) :
    Bounds p F (fun v => |F v|) S (OnceRounding.claim F D) where
  real := hreal
  pos f hf _ hy := OnceRounding.pos (hS f hf) hy
  finiteAnswers_of_band f hf _ _ hb := (OnceRounding.informative (hS f hf) hb).1
  bound f hf x hx hfin := by
    obtain ⟨h1, h2⟩ := h f hf x hx hfin
    refine ⟨h1, ?_⟩
    rw [h2]
    exact OnceRounding.mixed (hS f hf) hfin
  informative f hf v _ hb := by
    dsimp only [OnceRounding.claim] at hb ⊢
    have hF : 0 < |F v| := OnceRounding.pos (hS f hf) hb
    refine ⟨(div_mul_cancel₀ _ hF.ne').ge, ?_⟩
    rw [div_lt_one hF]
    exact (OnceRounding.informative (hS f hf) hb).2

/-- A program that rounds once, with the real equality on `D`, on a nonempty set of valid formats
each with a finite input whose answer lies in the band, has the certificate of `OnceRounding.claim`.
-/
theorem Certificate.of_roundsOnce (h : RoundsOnce p F S D)
    (hreal : ∀ f ∈ S, ∀ v ∈ D f, p.real v = F v) (hS : S.Nonempty ∧ ∀ f ∈ S, valid f)
    (hw : ∀ f ∈ S, ∃ x ∈ finiteInputs D f, |F (toReal ∘ x)| ∈ OnceRounding.band f) :
    Certificate p F S (OnceRounding.claim F D) :=
  { Bounds.of_roundsOnce h hreal hS.2 with nonempty_valid := hS, witness := hw }

/-- In valid formats a program that rounds once returns a finite zero at a zero answer. -/
theorem RoundsOnce.zeroExact (h : RoundsOnce p F S D) (hS : ∀ f ∈ S, valid f) :
    ZeroExact p F S D := by
  intro f hf x hx h0
  obtain ⟨hfin, hround⟩ := OnceRounding.zero (hS f hf)
  obtain ⟨h1, h2⟩ := h f hf x hx (by rw [h0]; exact hfin)
  exact ⟨h1, by rw [h2, h0, hround]⟩

/-- In a valid format a program that rounds once on `D₀`, overflows at the answers of `D₀` without
finite rounding and computes `F` over ℝ on `D₀` covers `D₀`, with the claim `OnceRounding.claim` on
`D₀` and the gap of the inputs whose answers lie in a hole. -/
theorem Covers.of_roundsOnce {f : A} {D₀ : Set (Fin n → ℝ)} (hf : NumberSystem.valid f)
    (h : RoundsOnce p F {f} fun _ => D₀) (ho : Overflows p F {f} fun _ => D₀)
    (hreal : ∀ v ∈ D₀, p.real v = F v) :
    Covers p F f D₀ (OnceRounding.claim F fun _ => D₀) {v ∈ D₀ | |F v| ∈ OnceRounding.holes f} where
  valid := hf
  real := hreal
  split v hv := by
    rcases OnceRounding.split (y := F v) hf with h0 | hb | hfin | hband | hh
    · exact Or.inl h0
    · exact Or.inr (Or.inl hb)
    · exact Or.inr (Or.inr (Or.inl hfin))
    · exact Or.inr (Or.inr (Or.inr ⟨hv.1, hband⟩))
    · exact absurd ⟨hv.1, hh⟩ hv.2
  zero g hg x hx :=
    h.zeroExact (fun _ hg => Set.mem_singleton_iff.mp hg ▸ hf) g hg x ⟨hx.1, hx.2.1⟩
  above := Or.inl fun g hg x hx => ho g hg x ⟨hx.1, hx.2.1⟩
  band := Bounds.of_roundsOnce h (fun _ _ => hreal) fun _ hg => Set.mem_singleton_iff.mp hg ▸ hf

/-- With the scale `|F|`, a program is not rejected at an input whose answer lies in the band of
its bounds. -/
theorem Bounds.not_rejected {c : Claim A n} (h : Bounds p F (fun v => |F v|) S c) {f : A}
    (hf : f ∈ S) {x : Fin n → Value f} (hx : x ∈ finiteInputs c.domain f)
    (hb : |F (toReal ∘ x)| ∈ c.band f) :
    ¬Rejected p F f x := fun hr => by
  obtain ⟨h1, -, h3⟩ := h.excludes hf hx hb
  have h4 := mul_lt_mul_of_pos_right (h.informative f hf _ hx.2 hb).2 (h.pos f hf _ hb)
  rcases hr.2.2.2 with h5 | h5
  · exact absurd (h5.symm.trans h1) (by decide)
  · linarith

/-- A program is rejected at finite inputs where it reads as `F` over ℝ, the answer's magnitude
lies in the band, and the product of the result and the answer is at most zero. -/
theorem Rejected.of_mul_nonpos {f : A} {x : Fin n → Value f} (hx : ∀ i, isFinite (x i) = true)
    (hp : p.real (toReal ∘ x) = F (toReal ∘ x)) (hb : |F (toReal ∘ x)| ∈ OnceRounding.band f)
    (hv : toReal (p.float f x) * F (toReal ∘ x) ≤ 0) : Rejected p F f x :=
  ⟨hx, hp, hb, Or.inr (sq_le_sq.mp (by nlinarith [sq_nonneg (toReal (p.float f x))]))⟩

end OnceRounding

/-! ## Configured binary formats -/

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats.Formats.BinaryInterchange.Model.Transcendentals.Certified (overflowThreshold)

/-- A configured binary format: its descriptor, storage plan and code type, with their codec. -/
structure Binary.Descriptor where
  /-- The format descriptor. -/
  format : FloatFormat
  /-- The storage plan. -/
  plan : Configured.StoragePlan format
  /-- The type that stores the values. -/
  code : Type
  /-- The codec between the stored values and the model of the format. -/
  [codec : ExecFloat.ModelCodec plan (Model format) code]

attribute [instance] Binary.Descriptor.codec

/-- The configured binary formats as a number system, valid at the IEEE descriptors. -/
noncomputable instance : NumberSystem Binary.Descriptor where
  Value d := ExecFloat (Configured.Family d.format d.code d.plan)
  isFinite x := ExecFloat.Binary.isFinite x
  toReal x := ExecFloat.Binary.toReal x
  valid d := d.format.isIEEE = true

/-- A program written once against `Storage` and `Context`, read over ℝ and in every configured
binary format. -/
noncomputable def Program.ofContext (p : ∀ {α : Type} [Storage α] [Context α], (Fin n → α) → α) :
    Program Binary.Descriptor n :=
  ⟨p, fun d => p (α := ExecFloat (Configured.Family d.format d.code d.plan))⟩

/-- Nearest-even rounding in a configured binary format, with the laws of `OnceRounding` at the IEEE
descriptors: the answers with finite rounding are those below the overflow threshold `Θ` in
magnitude, the mixed budget is `(u, max 0 (η - u * |y|))`, informative on the band `(η, Θ)`, no
finite value is closer than its magnitude to an answer on `(0, η]`, and there are no holes. The
overflow value of a sign is `nativeOverflow` of that sign, the infinity of that sign in an IEEE
format. -/
noncomputable instance : OnceRounding Binary.Descriptor where
  toNumberSystem := inferInstance
  round d y := Model.roundAt d.format y
  finiteAnswers d := {y | |y| < overflowThreshold d.format}
  band d := Set.Ioo (Model.underflowErrorAt d.format) (overflowThreshold d.format)
  below d := Set.Ioc 0 (Model.underflowErrorAt d.format)
  holes _ := ∅
  relative d _ := Model.unitRoundoffAt d.format
  absolute d y := max 0 (Model.underflowErrorAt d.format - Model.unitRoundoffAt d.format * |y|)
  maxFinite d := Model.toReal (Model.posMaxFinite d.format)
  overflow d s v := ExecFloat.Binary.toModel v = Model.nativeOverflow d.format s
  mixed _ _ := roundAt_mixedError _ _
  informative _ hy := ⟨hy.2, roundAt_informative_iff.mpr hy.1⟩
  pos _ hy := (Model.underflowErrorAt_pos _).trans hy.1
  zero hd := by
    refine ⟨?_, Model.roundAt_zero _⟩
    show |(0 : ℝ)| < _
    rw [abs_zero]
    exact (Model.toReal_posMaxFinite_pos _).trans (posMaxFinite_lt_overflowThreshold hd)
  split := by
    intro d y _
    rcases eq_or_ne y 0 with h0 | h0
    · exact Or.inl h0
    rcases le_or_gt |y| (Model.underflowErrorAt d.format) with hη | hη
    · exact Or.inr (Or.inl ⟨abs_pos.mpr h0, hη⟩)
    rcases le_or_gt (overflowThreshold d.format : ℝ) |y| with hΘ | hΘ
    · exact Or.inr (Or.inr (Or.inl (not_lt.mpr hΘ)))
    · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨hη, hΘ⟩)))
  no_informative := by
    intro d y _ hy v hv
    exact no_informative_below hy.2 (ExecFloat.Binary.toModel v) hv
  abs_toReal_le_maxFinite := by
    intro d _ v hv
    exact Model.abs_toReal_le_posMaxFinite_of_isFinite (ExecFloat.Binary.toModel v) hv

/-- In an IEEE format, `p` is rejected at `x` iff the inputs are finite, `p` reads as `F` over ℝ
there, some finite value is closer to the answer than its magnitude, the answer is below `Θ` in
magnitude, and the result is no closer to the answer than its magnitude. -/
theorem Binary.rejected_iff {n : ℕ} {p : Program Binary.Descriptor n} {F : (Fin n → ℝ) → ℝ}
    {d : Binary.Descriptor} (hd : valid d) {x : Fin n → Value d} :
    Rejected p F d x ↔ (∀ i, isFinite (x i) = true) ∧ p.real (toReal ∘ x) = F (toReal ∘ x) ∧
      (∃ v : Value d, isFinite v = true ∧ |toReal v - F (toReal ∘ x)| < |F (toReal ∘ x)|) ∧
        |F (toReal ∘ x)| < overflowThreshold d.format ∧
          |F (toReal ∘ x)| ≤ |toReal (p.float d x) - F (toReal ∘ x)| := by
  have hd' : d.format.isIEEE = true := hd
  have hv : (∃ v : Value d, isFinite v = true ∧ |toReal v - F (toReal ∘ x)| < |F (toReal ∘ x)|) ↔
      Model.underflowErrorAt d.format < |F (toReal ∘ x)| := by
    refine ⟨fun ⟨v, hv, hlt⟩ =>
      (exists_informative_iff hd').mp ⟨ExecFloat.Binary.toModel v, hv, hlt⟩, fun h => ?_⟩
    obtain ⟨m, hm, hlt⟩ := (exists_informative_iff hd').mpr h
    let v : ExecFloat (Configured.Family d.format d.code d.plan) := ExecFloat.Binary.ofModel m
    have he : ExecFloat.Binary.toModel v = m := ExecFloat.Binary.toModel_ofModel _
    refine ⟨v, ?_, ?_⟩
    · show Model.isFinite (ExecFloat.Binary.toModel v) = true
      rw [he]
      exact hm
    · show |Model.toReal (ExecFloat.Binary.toModel v) - _| < _
      rw [he]
      exact hlt
  unfold Rejected
  refine and_congr_right fun _ => and_congr_right fun _ => ?_
  rw [hv, ← and_assoc]
  refine and_congr_right fun _ => or_iff_right_of_imp fun h => ?_
  have h0 : toReal (p.float d x) = 0 := Model.toReal_eq_zero_of_isFinite_eq_false h
  rw [h0, zero_sub, abs_neg]

/-- binary32 with its default storage plan and code. -/
def Binary.binary32 : Binary.Descriptor where
  format := FloatFormat.binary32
  plan := Configured.StoragePlan.forKnownWidth _ 32 rfl
  code := Configured.Code (Configured.StoragePlan.forKnownWidth FloatFormat.binary32 32 rfl)

end TorchLean.Stable
