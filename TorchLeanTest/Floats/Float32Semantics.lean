/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.DeepDives.Floats.Float32Semantics

/-!
# A whole MLP in native binary32 and in FloatLib's binary32

`run` makes the forward and reverse pass of the `float32_semantics` example, a dense `2 → 3 → 1`
network with ReLU at fixed parameters, in native `Float32` and in FloatLib's `Binary32`. Both round
to nearest binary32 on the same graph from the same literals, so the 16 entries of the output and of
the parameter and input gradients must be finite and have the same bits in both.
-/

@[expose] public section

namespace TorchLeanTest.Floats.Float32Semantics

open TorchLean
open TorchLeanExamples.DeepDives.Floats.Float32Semantics
open FloatLib.Floats (Binary32)
open FloatLib.Floats.ExecFloat (Binary)

/-- The entries of a pass in order: the output, the gradients of the hidden weight and bias, of the
output weight and bias, and of the input. -/
def run.entries {α : Type} [Storage α] (p : Pass α) : Array α :=
  p.output.toArray ++ p.hiddenWeightGrad.toArray ++ p.hiddenBiasGrad.toArray ++
    p.outputWeightGrad.toArray ++ p.outputBiasGrad.toArray ++ p.inputGrad.toArray

/-- Fail unless every entry of the native `Float32` pass is finite and has the bits of the
`Binary32` one. -/
def run : IO Unit := do
  let native := run.entries (← forwardBackward (α := Float32) "Float32")
  let configured := run.entries (← forwardBackward (α := Binary32) "Binary32")
  let nativeBits := native.map (·.toBits)
  let configuredBits := configured.map Binary.toBits32
  unless native.size == 16 && native.all (·.isFinite) && nativeBits == configuredBits do
    throw <| IO.userError
      s!"float32_semantics: Float32 bits {nativeBits}, Binary32 bits {configuredBits}"
  IO.println "  float32_semantics: the 16 entries of Float32 and Binary32 agree bit for bit"

end TorchLeanTest.Floats.Float32Semantics
