/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Context
public import FloatLib.Floats.Formats.BinaryInterchange.Configured
public import FloatLib.Floats.Formats.BinaryInterchange.Transcendentals.Erf

/-!
# The error function of binary values

`configuredBinaryErf` is the `Erf` instance of every configured binary format: FloatLib's
`Model.erf x .nearest`, lifted to configured values through the format's codec
(`ExecFloat.ModelCodec.liftUnary`). With it `Op.erf` and the exact GELU `Op.gelu .none` have rules
at every configured format, and so at every binary element type of the IR's reference runtime
(`TorchLean.IR.Reference.capabilities`). `floatErf` and `float32Erf` are the same function at Lean's
host `Float` and `Float32`, through their interchange words, so the CPU tapes and the checked
interpreter at those scalars have the rules too.

FloatLib proves, for an IEEE descriptor and a finite argument `x`
(`FloatLib.Floats.Formats.BinaryInterchange.Transcendentals.Erf`):

* `Model.erf_finite_rounding`: the result is finite and within `u |erf x| + 2 η` of `erf x`, with
  the unit roundoff `u` and the underflow allowance `η` of the format to nearest even, whether or
  not an enclosure decided the rounding. Here `erf` is `FloatLib.Numerics.erf`, the integral
  `2 / √π ∫₀ˣ exp (-t²) dt`, which `TorchLean.erf` restates with the same definition.
* `Model.erf_eq_roundReal`: where `Model.erfCertified x` holds, the result is `erf x` rounded once
  to nearest even.

The special values are those of C23 F.10.8.1: `erf (±0) = ±0`, `erf (±∞) = ±1`, and a NaN gives that
NaN quieted. For a descriptor that is not IEEE (the float8 encodings without infinities) FloatLib
states no bound, and the value is still its limit rounding.

PyTorch's and XLA's CPU kernels compute `erf` with their own approximations, which are not
correctly rounded, so the IR's words can differ from theirs in the last places. The exact GELU of
the IR is `Context.geluErf` over this `erf`: PyTorch's order of operations, each operation rounded
once, with `erf` within the bound above.
-/

@[expose] public section

namespace TorchLean

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

/-- The error function of a configured format: FloatLib's `Model.erf` to nearest even, correctly
rounded where an enclosure certifies it and within `u |erf x| + 2 η` of `erf x` at every finite
argument of an IEEE format. -/
instance configuredBinaryErf : Erf (ExecFloat (Configured.Family format code plan)) :=
  ⟨ExecFloat.ModelCodec.liftUnary (Model := Model format) (plan := plan) (Model.erf · .nearest)⟩

/-- The error function of Lean's `Float`, IEEE binary64: FloatLib's `Model.erf` to nearest even at
the binary64 value of its word (`Float.toBits`), so the same function as at the configured binary64
format, a NaN result canonicalized by `Float.ofBits`. -/
instance floatErf : Erf Float :=
  ⟨fun x => Float.ofBits (UInt64.ofNat
    (Model.erf (Model.ofNatBits x.toBits.toNat : Model .binary64) .nearest).toNatBits)⟩

/-- The error function of Lean's `Float32`, IEEE binary32: FloatLib's `Model.erf` to nearest even
at the binary32 value of its word, as `floatErf` at binary64. -/
instance float32Erf : Erf Float32 :=
  ⟨fun x => Float32.ofBits (UInt32.ofNat
    (Model.erf (Model.ofNatBits x.toBits.toNat : Model .binary32) .nearest).toNatBits)⟩

end TorchLean
