/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.ConfiguredBinary.Erf
public import FloatLib.Floats.Formats.IEEE754.Native.Roundoff
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Codec.Observation

/-!
# The native error function for `roundoff`

The error function of Lean's `Float32` and `Float` (`float32Erf`, `floatErf`) is FloatLib's
`Model.erf` to nearest even at the binary32 or binary64 value of the argument's word, sent back
through `Float32.ofBits` or `Float.ofBits`. For every input `x`, the import of `Erf.erf x` into
`Binary32` or `Binary64` is the configured error function of the import of `x` with its NaN
canonicalized (`toModel_ofFloat32_erf`, `toModel_ofFloat_erf`). So it has the same real value
(`toReal_ofFloat32_erf`, `toReal_ofFloat_erf`) and is finite when the configured value is
(`isFinite_ofFloat32_erf`, `isFinite_ofFloat_erf`). These are proved from Lean's logical models of
the two carriers and FloatLib's codec, with no contract.

As `roundoff_rule`s these let the analysis read a native error function as the configured one,
whose rounding FloatLib bounds (`Model.erf_finite_rounding`). Every route that applies the native
error function, such as native `Tensor.erf`, `Op.erf` and the exact GELU `Op.gelu .none`, then has
a theorem. `native_erf_rules` writes the five theorems of each carrier from one template.
-/

public section

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange

namespace TorchLean.Roundoff

open ExecFloat.Binary (toReal isFinite ofFloat32 ofFloat toModel)

set_option hygiene false in
/-- `native_erf_rules carrier word import model format target`: for the native carrier `carrier`
(`Float32` or `Float`), whose words are `word`, whose import into the configured `target` is
`import` and reads the word of Lean's packed model through `model`, the five theorems of the native
error function below, named after `import`. -/
local macro "native_erf_rules " carrier:ident word:ident conv:ident model:ident format:ident
    target:ident : command => do
  let n (s : String) := Lean.mkIdent (Lean.Name.mkSimple s)
  let c := conv.getId.toString
  let m := model.getId.toString
  let roundTrip := n s!"{m}_ofBits_toNatBits"
  let ofNatBits := n s!"ofNatBits_toBits_{c}"
  let toModelErf := n s!"toModel_{c}_erf"
  let toRealErf := n s!"toReal_{c}_erf"
  let isFiniteErf := n s!"isFinite_{c}_erf"
  let modelOfBits := Lean.mkIdent (carrier.getId ++ `Model ++ `ofBits)
  let wordOfNat := Lean.mkIdent (word.getId ++ `ofNat)
  let wordToBitVecOfNat := Lean.mkIdent (word.getId ++ `toBitVec_ofNat)
  let toBits := Lean.mkIdent (carrier.getId ++ `toBits)
  let toModelConv := Lean.mkIdent (`ExecFloat.Binary ++ Lean.Name.mkSimple s!"toModel_{c}")
  let modelPack := Lean.mkIdent (`Model ++ Lean.Name.mkSimple s!"{m}_pack")
  let modelFn := Lean.mkIdent (`Model ++ model.getId)
  let fmt := Lean.mkIdent (`FloatFormat ++ format.getId)
  `(
  /-- A word of the format sent to the native carrier through its bits and imported again is that
  word with its NaN canonicalized. -/
  theorem $roundTrip (r : Model $fmt) :
      $modelFn ($modelOfBits ($wordOfNat r.toNatBits)) = Model.canonicalizeModel r := by
    have hb : ($wordOfNat r.toNatBits).toBitVec = r.bits := by
      apply BitVec.eq_of_toNat_eq
      simp only [Model.toNatBits, $wordToBitVecOfNat:ident]
      exact Nat.mod_eq_of_lt r.bits.isLt
    unfold Model.canonicalizeModel Model.toModel $modelOfBits:ident Model.toModelBits
    rw [$modelPack:ident, hb]
    rfl

  /-- The word of a native value, read as a natural, is its import. -/
  theorem $ofNatBits (x : $carrier) :
      (Model.ofNatBits x.toBits.toNat : Model $fmt) = toModel ($conv x : $target) := by
    rw [$toModelConv:ident]
    unfold Model.ofNatBits Model.ofBits FloatFormat.ofWordNat $modelFn:ident Model.ofModelBits
      $toBits:ident
    congr 1
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_ofNat]
    exact Nat.mod_eq_of_lt x.toModel.toBits.toBitVec.isLt

  /-- The import of the native error function is the configured error function of the import,
  its NaN canonicalized. -/
  theorem $toModelErf (x : $carrier) :
      toModel ($conv (Erf.erf x) : $target) =
        Model.canonicalizeModel (toModel (Erf.erf ($conv x : $target))) := by
    rw [show toModel (Erf.erf ($conv x : $target)) =
        Model.erf (toModel ($conv x : $target)) .nearest from
      FloatLib.Floats.Formats.BinaryInterchange.Roundoff.decode_unary
        (fun m => Model.erf m .nearest) ($conv x : $target)]
    show $modelFn ($modelOfBits _) = _
    rw [$ofNatBits:ident, $roundTrip:ident]
    rfl

  /-- The import of the native error function has the real value of the configured error function
  of the import, for every input. -/
  @[roundoff_rule] theorem $toRealErf (x : $carrier) :
      toReal ($conv (Erf.erf x) : $target) = toReal (Erf.erf ($conv x : $target)) := by
    unfold toReal
    rw [$toModelErf:ident, Model.toReal_canonicalizeModel (by decide)]

  /-- The import of the native error function is finite when the configured error function of the
  import is. -/
  @[roundoff_rule] theorem $isFiniteErf {x : $carrier}
      (hresult : isFinite (Erf.erf ($conv x : $target)) = true) :
      isFinite ($conv (Erf.erf x) : $target) = true := by
    unfold isFinite at hresult ⊢
    rwa [$toModelErf:ident, Model.isFinite_canonicalizeModel (by decide)])

native_erf_rules Float32 UInt32 ofFloat32 ofFloat32Model binary32 Binary32
native_erf_rules Float UInt64 ofFloat ofFloatModel binary64 Binary64

end TorchLean.Roundoff
