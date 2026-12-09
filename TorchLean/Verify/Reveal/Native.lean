/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Reveal.Binary

/-!
# Probes as native floats

`TorchLean.Reveal.Binary` proves the probe laws in FloatLib's model of a binary format. A kernel
that runs outside Lean takes and returns native values, so this module gives the same probe values
as Lean's `Float` and `Float32`, and parameters that fit the common formats.

## Example

```lean
import TorchLean.Verify.Reveal.Native

open TorchLean.Reveal

-- The probe values of binary32 as `Float32`: a unit, the large value and the run length.
#eval let p := float32 .binary32; (p.unit, p.big, p.chunk)

-- Units added to the large value are absorbed; the one added after it cancels is counted.
#eval let p := float32 .binary32; p.read (p.big + p.unit + p.unit + p.negBig + p.unit)
```

## Contents

- `Params`: the exponent of the unit, the exponent of the large value, and the run length.
- `Params.binary64`, `binary32`, `binary16`, `bfloat16`: parameters that fit the format
  (`fits_binary64` and the others, proved by `decide`). The binary16 and bfloat16 parameters fit
  binary32 too, and the binary32 parameters binary64, so they also serve a kernel that adds its
  inputs in the wider format.
- `Params.ofName?`: these by the format's name.
- `float p` and `float32 p`: the probe of `p` as native values. A result is read through an exact
  widening to `Float` as its whole number of units.

## Revealing the tree of your own kernel

Take the parameters of the format your kernel adds in and pass `float p` as the probe of a
`TorchLean.Reveal.Kernel` (`TorchLean.Reveal.Run`), for a kernel in Lean, in a library or in another
process. Its `Kernel.reveal` rejects a record unless every probe counts the units outside the meet
of its two entries in the revealed tree (`Probe.check`); no theorem proves this of native values.
When a kernel reads its inputs in a narrower format than it adds in, take the parameters of the
narrower one if they fit the wider one, as those of binary16 and bfloat16 fit binary32.

## Trust

The values here are those of `Binary.probe` in the format, and the laws are proved in FloatLib's
model (`Binary.laws`). Lean's `Float` and `Float32` are native machine floats, which no theorem
here relates to the model; a tree revealed from them is a measurement.
-/

@[expose] public section

open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

namespace TorchLean.Reveal

/-- The parameters of a binary probe: units `2 ^ unit`, the large value `2 ^ big`, and runs of
`chunk` entries. -/
structure Params where
  /-- The exponent of a unit. -/
  unit : Int
  /-- The exponent of the large value. -/
  big : Int
  /-- The run length. -/
  chunk : Nat
  deriving Repr, DecidableEq

namespace Params

/-- Units of one, the large value `2 ^ 1000`, runs of `2 ^ 40`. -/
def binary64 : Params := ⟨0, 1000, 2 ^ 40⟩

/-- Units of one, the large value `2 ^ 100`, runs of `2 ^ 20`. -/
def binary32 : Params := ⟨0, 100, 2 ^ 20⟩

/-- Units of `2 ^ -24`, the least subnormal, the large value `2 ^ 14`, runs of `1024`. -/
def binary16 : Params := ⟨-24, 14, 1024⟩

/-- Units of one, the large value `2 ^ 60`, runs of `128`. -/
def bfloat16 : Params := ⟨0, 60, 128⟩

/-- The parameters of a format by its name: `binary64`, `binary32`, `binary16` or `bfloat16`, or
the common spellings `float64`, `float32`, `float16` and `bf16`. -/
def ofName? : String → Option Params
  | "binary64" | "float64" | "double" => some binary64
  | "binary32" | "float32" | "float" => some binary32
  | "binary16" | "float16" | "half" => some binary16
  | "bfloat16" | "bf16" => some bfloat16
  | _ => none

/-- Whether the parameters fit `format`: `Binary.Fits` there. -/
abbrev Fit (p : Params) (format : FloatFormat) : Prop :=
  Binary.Fits format p.big p.unit p.chunk

/-- The binary64 parameters fit binary64. -/
theorem fits_binary64 : binary64.Fit FloatFormat.binary64 := by
  constructor <;> decide +kernel

/-- The binary32 parameters fit binary32. -/
theorem fits_binary32 : binary32.Fit FloatFormat.binary32 := by
  constructor <;> decide +kernel

/-- The binary32 parameters fit binary64, for a kernel that adds binary32 inputs in binary64. -/
theorem fits_binary32_binary64 : binary32.Fit FloatFormat.binary64 := by
  constructor <;> decide +kernel

/-- The binary16 parameters fit binary16. -/
theorem fits_binary16 : binary16.Fit FloatFormat.binary16 := by
  constructor <;> decide +kernel

/-- The binary16 parameters fit binary32, for a kernel that adds binary16 inputs in binary32. -/
theorem fits_binary16_binary32 : binary16.Fit FloatFormat.binary32 := by
  constructor <;> decide +kernel

/-- The bfloat16 parameters fit bfloat16. -/
theorem fits_bfloat16 : bfloat16.Fit FloatFormat.bfloat16 := by
  constructor <;> decide +kernel

/-- The bfloat16 parameters fit binary32, for a kernel that adds bfloat16 inputs in binary32. -/
theorem fits_bfloat16_binary32 : bfloat16.Fit FloatFormat.binary32 := by
  constructor <;> decide +kernel

end Params

/-- The units in a native value: `x / 2 ^ u`, if it is a whole number at least zero and below
`2 ^ 53`. -/
def nativeUnits (u : Int) (x : Float) : Option Nat :=
  let r := Float.scaleB x (-u)
  if 0 ≤ r ∧ r < 9007199254740992 ∧ r.floor == r then some r.toUInt64.toNat else none

/-- The probe of `p` in a native carrier, given its conversions from and to `Float`. The values
are powers of two and zero, exact in every format that `p` fits. -/
def native {α : Type} (ofFloat : Float → α) (toFloat : α → Float) (p : Params) : Probe α where
  zero := ofFloat 0
  unit := ofFloat (Float.scaleB 1 p.unit)
  big := ofFloat (Float.scaleB 1 p.big)
  negBig := ofFloat (-Float.scaleB 1 p.big)
  read x := nativeUnits p.unit (toFloat x)
  chunk := p.chunk

/-- The probe of `p` as `Float` values. -/
def float (p : Params) : Probe Float := native id id p

/-- The probe of `p` as `Float32` values. The parameters must fit binary32, as those of
`binary32`, `binary16` and `bfloat16` do. With those of `binary64` the large value is an infinity
in binary32, every probe result is then no whole number of units, and the reveal fails. -/
def float32 (p : Params) : Probe Float32 := native Float.toFloat32 Float32.toFloat p

end TorchLean.Reveal
