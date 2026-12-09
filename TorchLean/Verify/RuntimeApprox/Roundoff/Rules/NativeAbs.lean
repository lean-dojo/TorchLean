/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Elementwise
public import FloatLib.Tactic.Roundoff.Extension

/-!
# The native absolute value for `roundoff`

The import of the native absolute value (`MathFunctions.abs`, Lean's `Float32.abs`) of a `Float32`
value of finite import is finite, with the absolute real value of the import
(`isFinite_ofFloat32_abs_of_import`, `toReal_ofFloat32_abs_of_import`, instances of
`isFinite_ofFloat32_abs` and `toReal_ofFloat32_abs`, for every input). As `roundoff_rule`s they let
the analysis read the native absolute value, as in native `Op.abs`, `Op.smoothAbs`, `Op.l1Loss`,
`Op.huberLoss` and the derivatives of `Op.atan2` and the unclamped `Op.sqrt`. They are registered
`scoped` in `TorchLean.Roundoff.NativeMagnitude`, not globally as those of `Native.lean`: active in
every coverage module, they turn the native forward of `Op.layerNorm` from unsupported to over the
heartbeat budget. The coverage modules of these operators import this one and open the namespace
(`open scoped TorchLean.Roundoff.NativeMagnitude`), so that a module that imports one of them
analyzes its routes without these rules.
-/

public section

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open ExecFloat.Binary (toReal isFinite ofFloat32)
open FloatLib.Numerics (MathFunctions)

/-- The import of the native absolute value of a value of finite import is finite. -/
theorem isFinite_ofFloat32_abs_of_import {x : Float32}
    (hx : isFinite (ofFloat32 x : Binary32) = true) :
    isFinite (ofFloat32 (MathFunctions.abs x) : Binary32) = true :=
  isFinite_ofFloat32_abs ((ExecFloat.Binary.isFinite_ofFloat32 x).symm.trans hx)

/-- The import of the native absolute value of a value of finite import has the absolute real
value of the import. -/
theorem toReal_ofFloat32_abs_of_import {x : Float32}
    (hx : isFinite (ofFloat32 x : Binary32) = true) :
    toReal (ofFloat32 (MathFunctions.abs x) : Binary32) = |toReal (ofFloat32 x : Binary32)| :=
  toReal_ofFloat32_abs ((ExecFloat.Binary.isFinite_ofFloat32 x).symm.trans hx)

namespace NativeMagnitude

attribute [scoped roundoff_rule] isFinite_ofFloat32_abs_of_import toReal_ofFloat32_abs_of_import

end NativeMagnitude

end TorchLean.Roundoff
