/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Buffer
public import TorchLean.Tensor.Datatype

/-!
# Boolean masks for the LibTorch bridge

The LibTorch bridge reads a buffer in row-major order, the last axis fastest. A `Float` tensor
already is such a buffer, which `Tensor.to tensor FloatArray` exposes and `Tensor.reshape?` reads
back at a shape. A Boolean mask is stored as a row-major `Array Bool` (`Tensor.toArray`, no copy),
which `LibTorch.uploadMask` hands to the device cache of masks (`Buffer.ofMask`): `1` for `true`
and `0` for `false`, reused for the same mask object or the same entries while its entry is
cached.
-/

@[expose] public section

namespace TorchLean
namespace LibTorch

/-- A `TorchLean.Tensor Bool s` mask as a device buffer of `dtype`, `1` for `true` and `0` for
`false` in row-major order, through the device cache of masks (`Buffer.ofMask`): a mask that is the
same object as, or has the entries of, one uploaded before is not uploaded again while its entry
is cached, outside replay regions. -/
def uploadMask {s : Shape} (mask : Tensor Bool s) (dtype : DType) : Buffer :=
  Buffer.ofMask mask.toArray dtype

end LibTorch
end TorchLean
