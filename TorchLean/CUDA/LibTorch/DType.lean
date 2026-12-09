/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

/-!
# Tape Buffer Storage Tags

`LibTorch.DType` names the storage format of a tape buffer. It imports nothing, so a module can
name a buffer's format without importing the CUDA buffer handle of
`TorchLean.CUDA.LibTorch.Trusted`. `DType.name` is a tag's name, and
`TorchLean.CUDA.LibTorch.Buffer` gives each tag its native code (`DType.code`).
-/

@[expose] public section

namespace TorchLean
namespace LibTorch

/-- Storage tag of a tape buffer, the native boundary's name for its format. Native buffers hold
binary32, binary64, IEEE binary16 (`float16`) or ATen's bfloat16, one tag per run precision,
and an encoded buffer keeps its scalars in their own format, with the complete format descriptor on
its handle. The native code receives the constructor index (`DType.code`), so new dtypes are
appended. -/
inductive DType where
  /-- Native binary32 scalars. -/
  | float32
  /-- Native binary64 scalars. -/
  | float64
  /-- Scalars in a configured format, with the format descriptor on the handle. -/
  | encoded
  /-- Native IEEE binary16 scalars. -/
  | float16
  /-- Native bfloat16 scalars: binary32's exponent range with 8 significand bits. -/
  | bfloat16
  deriving Repr, DecidableEq, BEq, Nonempty

/-- The tag's name, as torch names the dtype (`float32`, `float64`, `float16`, `bfloat16`), and
`encoded` for an encoded buffer: the name profiles tag spans with (`Profiler.Dim.dtype`). -/
def DType.name : DType → String
  | .float32 => "float32"
  | .float64 => "float64"
  | .encoded => "encoded"
  | .float16 => "float16"
  | .bfloat16 => "bfloat16"

end LibTorch
end TorchLean
