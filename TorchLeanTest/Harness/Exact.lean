/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Tensor.FromFloat
public import TorchLean.Tensor.TensorPack

/-!
# Binary128 references for model tests

A model's `Float` values convert to binary128 without rounding (`wideOfFloat`, `toWide`,
`packToWide`), so a test can run the same model in binary128 from the same inputs and compare the
`Float` run with it. `floatOfRat` rounds a rational once to binary64.
-/

@[expose] public section

namespace TorchLeanTest.Harness.Exact

open TorchLean
open FloatLib.Floats

/-- `q` rounded once to the nearest binary64 number. -/
def floatOfRat (q : ℚ) : Float :=
  ExecFloat.Binary.toFloat (ExecFloat.Binary.ofRat q : Binary64)

/-- Binary128, the reference scalar of models with a transcendental operator. -/
abbrev Wide := Binary128

/-- The binary128 number equal to a binary64 one; a NaN stays a NaN and an infinity the same
infinity. -/
def wideOfFloat (x : Float) : Wide := TorchLean.ofFloat x

/-- The rational value of a finite `Float` (exactly, through `wideOfFloat`), `none` for a NaN or an
infinity. -/
def ratOfFloat (x : Float) : Option ℚ := ExecFloat.Binary.toRat? (wideOfFloat x)

/-- The binary128 values of a `Float` tensor, without rounding (`wideOfFloat`). -/
def toWide {s : Shape} (x : Tensor Float s) : Tensor Wide s := Tensor.map wideOfFloat x

/-- `toWide` on every tensor of a pack. -/
def packToWide {ss : List Shape} (p : TensorPack Float ss) : TensorPack Wide ss :=
  Pack.map (fun t => toWide t) p

end TorchLeanTest.Harness.Exact
