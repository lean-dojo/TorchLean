/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import FloatLib.Floats.Formats.BinaryInterchange.Configured.MixedError.Rounding
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Real
public import FloatLib.Floats.Formats.IEEE754.Native.Roundoff
public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Verify.Floats.Rounded
public import TorchLean.Tensor.Movement
public meta import TorchLean.Verify.RuntimeApprox.Roundoff.Rules
public import FloatLib.Tactic.Roundoff.Extension
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Elementwise

/-!
# Broadcast reductions for `roundoff`

`Tensor.broadcastBackward` sums a tensor over the axes a broadcast at a placement created, one
nested sum per axis, by recursion on the shapes and the placement. For shapes that are not literal
the recursion has no fixed depth, so `roundoff` cannot unfold it. The bound here holds for every
pair of shapes and every placement. It runs the same reduction on `TrackedSum` terms, which carry
the reference of each term and a bound on its error. Adding two of them adds the error bounds and
half an ulp at the computed sum. The budget is the error of the tracked reduction, which depends on
the computed partial sums through their decoded values, and the bound holds when the computed
reduction is finite. The bound is also registered with `roundoff_read`, so the analysis also unfolds
a reduction between literal shapes.

The import of a native binary32 reduction is the binary32 reduction of the imports when that is
finite (`toReal_ofFloat32_broadcastBackward`), since a finite configured sum has finite operands, so
the same bound holds for it (`abs_ofFloat32_broadcastBackward_sub_le`). A reduction of the rounded
reals `Rounded format` runs on `RoundedSum` terms, whose sum adds half an ulp at the real sum of
the values. The rounded reals have no upper exponent bound, so that bound has no finiteness
premise (`abs_broadcastBackward_val_sub_le`).
-/

public section

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

variable (format plan code) in
/-- A configured partial sum with the exact sum of the references of its terms and a bound on its
error against that sum. -/
structure TrackedSum where
  /-- The computed partial sum. -/
  value : Value
  /-- The exact sum of the references of its terms. -/
  reference : ℝ
  /-- A bound on the distance from `value` to `reference`. -/
  error : ℝ

namespace TrackedSum

/-- The empty sum: its computed value, reference and error bound are all `0`. -/
instance : Zero (TrackedSum format plan code) := ⟨⟨0, 0, 0⟩⟩

/-- The sum of two tracked sums adds their error bounds and half an ulp at the computed sum. -/
noncomputable instance : Add (TrackedSum format plan code) where
  add a b := ⟨a.value + b.value, a.reference + b.reference,
    a.error + b.error + Model.halfUlpAt format
      (ExecFloat.Binary.toReal a.value + ExecFloat.Binary.toReal b.value)⟩

/-- The entries of `tensor` as tracked sums, each with its reference and its error bound. -/
noncomputable def terms [Storage Value] {shape : Shape} (tensor : Tensor Value shape)
    (reference error : shape.Coord → ℝ) : Tensor (TrackedSum format plan code) shape :=
  Tensor.ofCoordFn fun c => ⟨tensor c, reference c, error c⟩

/-- A tracked sum is sound when, if its value is finite, it is within its error bound of its
reference. -/
def IsSound (sum : TrackedSum format plan code) : Prop :=
  ExecFloat.Binary.isFinite sum.value = true →
    |ExecFloat.Binary.toReal sum.value - sum.reference| ≤ sum.error

/-- The zero tracked sum is sound. -/
theorem isSound_zero : (0 : TrackedSum format plan code).IsSound := fun _ => by
  change |ExecFloat.Binary.toReal (0 : Value) - 0| ≤ 0
  rw [ExecFloat.Binary.toReal_zero, sub_zero, abs_zero]

/-- The sum of two sound tracked sums is sound. -/
theorem IsSound.add (hformat : format.isIEEE = true) {a b : TrackedSum format plan code}
    (ha : a.IsSound) (hb : b.IsSound) : (a + b).IsSound := by
  intro finite
  change ExecFloat.Binary.isFinite (a.value + b.value) = true at finite
  have operands := finite
  unfold ExecFloat.Binary.isFinite at operands
  rw [ExecFloat.Binary.toModel_hAdd a.value b.value] at operands
  obtain ⟨fa, fb⟩ := Model.isFinite_of_isFinite_add hformat operands
  have rounding := ExecFloat.Binary.abs_toReal_add_sub_le finite
  have ea := ha fa
  have eb := hb fb
  change |ExecFloat.Binary.toReal (a.value + b.value) - (a.reference + b.reference)| ≤
    a.error + b.error + Model.halfUlpAt format
      (ExecFloat.Binary.toReal a.value + ExecFloat.Binary.toReal b.value)
  rw [abs_le] at rounding ea eb ⊢
  constructor <;> linarith [rounding.1, rounding.2, ea.1, ea.2, eb.1, eb.2]

end TrackedSum

/-- A finite broadcast reduction at a placement, of terms with known references and error bounds,
differs from the same reduction of the references by at most the error of the tracked reduction. -/
theorem abs_broadcastBackward_sub_le [Storage Value] (hformat : format.isIEEE = true)
    {s₁ s₂ : Shape} (dims : Fin s₁.rank → Fin s₂.rank)
    (h : Shape.BroadcastDims s₁ s₂ dims)
    (tensor : Tensor Value s₂) (reference error : s₂.Coord → ℝ)
    (hterms : ∀ c, |ExecFloat.Binary.toReal (tensor c) - reference c| ≤ error c) (c : s₁.Coord)
    (hfinite : ExecFloat.Binary.isFinite (Tensor.broadcastBackward dims h tensor c) = true) :
    |ExecFloat.Binary.toReal (Tensor.broadcastBackward dims h tensor c) -
        Tensor.broadcastBackward dims h (Tensor.ofCoordFn reference) c| ≤
      (Tensor.broadcastBackward dims h (TrackedSum.terms tensor reference error) c).error := by
  have project {β : Type} [Storage β] [Add β] [Zero β] (f : TrackedSum format plan code → β)
      (zero : f 0 = 0) (add : ∀ a b, f (a + b) = f a + f b) :
      f (Tensor.broadcastBackward dims h (TrackedSum.terms tensor reference error) c) =
        Tensor.broadcastBackward dims h
            (Tensor.map f (TrackedSum.terms tensor reference error)) c :=
    by rw [← Tensor.map_broadcastBackward f zero add, Tensor.map_apply]
  have values : Tensor.map TrackedSum.value (TrackedSum.terms tensor reference error) = tensor :=
    Tensor.ext fun c => by
      rw [Tensor.map_apply, TrackedSum.terms, Tensor.get_ofCoordFn]
  have references : Tensor.map TrackedSum.reference (TrackedSum.terms tensor reference error) =
      Tensor.ofCoordFn reference :=
    Tensor.ext fun c => by
      rw [Tensor.map_apply, TrackedSum.terms, Tensor.get_ofCoordFn,
        Tensor.get_ofCoordFn]
  have value : (Tensor.broadcastBackward dims h (TrackedSum.terms tensor reference error) c).value =
      Tensor.broadcastBackward dims h tensor c := by
    rw [project TrackedSum.value rfl fun _ _ => rfl, values]
  have sum :
      (Tensor.broadcastBackward dims h (TrackedSum.terms tensor reference error) c).reference =
        Tensor.broadcastBackward dims h (Tensor.ofCoordFn reference) c := by
    rw [project TrackedSum.reference rfl fun _ _ => rfl, references]
  have sound := Tensor.broadcastBackward_induction TrackedSum.IsSound
    (fun _ _ => TrackedSum.IsSound.add hformat) TrackedSum.isSound_zero dims h
    (TrackedSum.terms tensor reference error)
    (fun c _ => by
      rw [TrackedSum.terms, Tensor.get_ofCoordFn]
      exact hterms c) c (by rw [value]; exact hfinite)
  rw [← value, ← sum]
  exact sound

attribute [roundoff_rule, roundoff_read] abs_broadcastBackward_sub_le

section Native

open ExecFloat.Binary (toReal isFinite ofFloat32)

/-- The import of a native binary32 broadcast reduction is the binary32 reduction of the imports,
when that reduction is finite. It holds at any storage of the two scalars. -/
theorem toReal_ofFloat32_broadcastBackward {_ : Storage Float32} {_ : Storage Binary32}
    {s₁ s₂ : Shape} (dims : Fin s₁.rank → Fin s₂.rank) (h : Shape.BroadcastDims s₁ s₂ dims)
    (tensor : Tensor Float32 s₂) (c : s₁.Coord)
    (hresult : isFinite (Tensor.broadcastBackward dims h
      (Tensor.map (fun x => (ofFloat32 x : Binary32)) tensor) c) = true) :
    toReal (ofFloat32 (Tensor.broadcastBackward dims h tensor c) : Binary32) =
      toReal (Tensor.broadcastBackward dims h
        (Tensor.map (fun x => (ofFloat32 x : Binary32)) tensor) c) := by
  let pairs : Tensor (Float32 × Binary32) s₂ :=
    Tensor.ofCoordFn fun c => (tensor c, ofFloat32 (tensor c))
  have first : Tensor.map Prod.fst pairs = tensor :=
    Tensor.ext fun c => by rw [Tensor.map_apply, Tensor.get_ofCoordFn]
  have second :
      Tensor.map Prod.snd pairs = Tensor.map (fun x => (ofFloat32 x : Binary32)) tensor :=
    Tensor.ext fun c => by rw [Tensor.map_apply, Tensor.map_apply, Tensor.get_ofCoordFn]
  have native :
      (Tensor.broadcastBackward dims h pairs c).1 = Tensor.broadcastBackward dims h tensor c := by
    rw [← first, ← Tensor.map_broadcastBackward Prod.fst rfl (fun _ _ => rfl), Tensor.map_apply]
  have imported : (Tensor.broadcastBackward dims h pairs c).2 =
      Tensor.broadcastBackward dims h
          (Tensor.map (fun x => (ofFloat32 x : Binary32)) tensor) c := by
    rw [← second, ← Tensor.map_broadcastBackward Prod.snd rfl (fun _ _ => rfl), Tensor.map_apply]
  have sound := Tensor.broadcastBackward_induction
    (fun a : Float32 × Binary32 => isFinite a.2 = true → (ofFloat32 a.1 : Binary32) = a.2)
    (fun a b ha hb finite => by
      obtain ⟨fa, fb⟩ := ExecFloat.Binary.isFinite_of_isFinite_add finite
      change (ofFloat32 (a.1 + b.1) : Binary32) = a.2 + b.2
      rw [ExecFloat.Binary.ofFloat32_add_of_isFinite a.1 b.1
        ((ExecFloat.Binary.isFinite_ofFloat32 a.1).symm.trans (ha fa ▸ fa))
        ((ExecFloat.Binary.isFinite_ofFloat32 b.1).symm.trans (hb fb ▸ fb)), ha fa, hb fb])
    (fun _ => ofFloat32_zero) dims h pairs (fun c _ => by rw [Tensor.get_ofCoordFn]) c
  rw [native, imported] at sound
  exact congrArg toReal (sound hresult)

/-- A native binary32 broadcast reduction whose imported reduction is finite differs from the
reduction of the references by at most the error of the tracked reduction of the imports. The
storage of `Float32` is an implicit argument, so that matching the reduction gives the storage an
analysis abstracts; the imports use the storage of `Binary32`. -/
@[roundoff_rule]
theorem abs_ofFloat32_broadcastBackward_sub_le {_ : Storage Float32} {s₁ s₂ : Shape}
    (dims : Fin s₁.rank → Fin s₂.rank) (h : Shape.BroadcastDims s₁ s₂ dims)
    (tensor : Tensor Float32 s₂) (reference error : s₂.Coord → ℝ)
    (hterms : ∀ c, |toReal (ofFloat32 (tensor c) : Binary32) - reference c| ≤ error c)
    (c : s₁.Coord)
    (hfinite : isFinite (Tensor.broadcastBackward dims h
      (Tensor.map (fun x => (ofFloat32 x : Binary32)) tensor) c) = true) :
    |toReal (ofFloat32 (Tensor.broadcastBackward dims h tensor c) : Binary32) -
        Tensor.broadcastBackward dims h (Tensor.ofCoordFn reference) c| ≤
      (Tensor.broadcastBackward dims h (TrackedSum.terms
        (Tensor.map (fun x => (ofFloat32 x : Binary32)) tensor) reference error) c).error := by
  rw [toReal_ofFloat32_broadcastBackward dims h tensor c hfinite]
  exact abs_broadcastBackward_sub_le (by decide) dims h _ reference error
    (fun c => by rw [Tensor.map_apply]; exact hterms c) c hfinite

end Native

section Rounded

variable {format : FloatFormat}

variable (format) in
/-- A rounded partial sum with the exact sum of the references of its terms and a bound on its
error against that sum. -/
structure RoundedSum where
  /-- The computed partial sum. -/
  value : Rounded format
  /-- The exact sum of the references of its terms. -/
  reference : ℝ
  /-- A bound on the distance from the value of `value` to `reference`. -/
  error : ℝ

namespace RoundedSum

/-- The empty sum: its value, reference and error bound are all `0`. -/
noncomputable instance : Zero (RoundedSum format) := ⟨⟨0, 0, 0⟩⟩

/-- The sum of two rounded sums adds their error bounds and half an ulp at the real sum of their
values. -/
noncomputable instance : Add (RoundedSum format) where
  add a b := ⟨a.value + b.value, a.reference + b.reference,
    a.error + b.error + Model.halfUlpAt format (a.value.val + b.value.val)⟩

/-- The entries of `tensor` as rounded sums, each with its reference and its error bound. -/
noncomputable def terms [Storage (Rounded format)] {shape : Shape}
    (tensor : Tensor (Rounded format) shape) (reference error : shape.Coord → ℝ) :
    Tensor (RoundedSum format) shape :=
  Tensor.ofCoordFn fun c => ⟨tensor c, reference c, error c⟩

/-- A rounded sum is sound when its value is within its error bound of its reference. -/
def IsSound (sum : RoundedSum format) : Prop := |sum.value.val - sum.reference| ≤ sum.error

/-- The zero rounded sum is sound. -/
theorem isSound_zero : (0 : RoundedSum format).IsSound := by
  change |(0 : Rounded format).val - 0| ≤ 0
  rw [Rounded.val_zero, sub_zero, abs_zero]

/-- The sum of two sound rounded sums is sound. -/
theorem IsSound.add {a b : RoundedSum format} (ha : a.IsSound) (hb : b.IsSound) :
    (a + b).IsSound := by
  change |(a.value + b.value).val - (a.reference + b.reference)| ≤
    a.error + b.error + Model.halfUlpAt format (a.value.val + b.value.val)
  rw [Rounded.val_add]
  have rounding := Model.abs_roundAt_sub_le format (a.value.val + b.value.val)
  unfold IsSound at ha hb
  rw [abs_le] at rounding ha hb ⊢
  constructor <;> linarith [rounding.1, rounding.2, ha.1, ha.2, hb.1, hb.2]

end RoundedSum

/-- A broadcast reduction of rounded reals at a placement, of terms with known references and error
bounds, differs from the same reduction of the references by at most the error of the tracked
reduction. -/
theorem abs_broadcastBackward_val_sub_le [Storage (Rounded format)] {s₁ s₂ : Shape}
    (dims : Fin s₁.rank → Fin s₂.rank) (h : Shape.BroadcastDims s₁ s₂ dims)
    (tensor : Tensor (Rounded format) s₂) (reference error : s₂.Coord → ℝ)
    (hterms : ∀ c, |(tensor c).val - reference c| ≤ error c) (c : s₁.Coord) :
    |(Tensor.broadcastBackward dims h tensor c).val -
        Tensor.broadcastBackward dims h (Tensor.ofCoordFn reference) c| ≤
      (Tensor.broadcastBackward dims h (RoundedSum.terms tensor reference error) c).error := by
  have project {β : Type} [Storage β] [Add β] [Zero β] (f : RoundedSum format → β)
      (zero : f 0 = 0) (add : ∀ a b, f (a + b) = f a + f b) :
      f (Tensor.broadcastBackward dims h (RoundedSum.terms tensor reference error) c) =
        Tensor.broadcastBackward dims h
            (Tensor.map f (RoundedSum.terms tensor reference error)) c :=
    by rw [← Tensor.map_broadcastBackward f zero add, Tensor.map_apply]
  have values : Tensor.map RoundedSum.value (RoundedSum.terms tensor reference error) = tensor :=
    Tensor.ext fun c => by
      rw [Tensor.map_apply, RoundedSum.terms, Tensor.get_ofCoordFn]
  have references : Tensor.map RoundedSum.reference (RoundedSum.terms tensor reference error) =
      Tensor.ofCoordFn reference :=
    Tensor.ext fun c => by
      rw [Tensor.map_apply, RoundedSum.terms, Tensor.get_ofCoordFn,
        Tensor.get_ofCoordFn]
  have value : (Tensor.broadcastBackward dims h (RoundedSum.terms tensor reference error) c).value =
      Tensor.broadcastBackward dims h tensor c := by
    rw [project RoundedSum.value rfl fun _ _ => rfl, values]
  have sum :
      (Tensor.broadcastBackward dims h (RoundedSum.terms tensor reference error) c).reference =
        Tensor.broadcastBackward dims h (Tensor.ofCoordFn reference) c := by
    rw [project RoundedSum.reference rfl fun _ _ => rfl, references]
  have sound := Tensor.broadcastBackward_induction RoundedSum.IsSound
    (fun _ _ => RoundedSum.IsSound.add) RoundedSum.isSound_zero dims h
    (RoundedSum.terms tensor reference error)
    (fun c => by
      rw [RoundedSum.terms, Tensor.get_ofCoordFn]
      exact hterms c) c
  rw [← value, ← sum]
  exact sound

attribute [roundoff_rule, roundoff_read] abs_broadcastBackward_val_sub_le

end Rounded

end TorchLean.Roundoff
