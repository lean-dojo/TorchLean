/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Buffer

/-!
# Flat layouts of several buffers

`Buffer.flatten` lays several buffers of one dtype out as one, each at a multiple of 512 bytes with
zeros between them, the layout in which `Buffer.meanUpdates` and `Buffer.adamSteps` update their
groups, and `Buffer.unflatten` takes the parts back out. An elementwise operation on the flat
buffer computes, at each part, what it computes on that part alone, so a computation of several
buffers runs as one launch per operation. Parts that `unflatten` returned as views are read where
they are by the next `flatten`, so a state kept that way is not copied from one step to the next.
The entrywise optimizer step of the eager CUDA trainer (`Session.entrywiseStepCUDA`) uses them.
-/

@[expose] public section

namespace TorchLean.LibTorch.Buffer

/-- The buffers `parts`, of one dtype on one device, as one flat buffer: each part at a multiple of
512 bytes, with zeros between them. Parts that are already the parts of a flat buffer in this
layout, as `unflatten` returns them, are read where they are, without a copy; one part is returned
as it is. An empty array, two dtypes or two devices give an error. -/
@[never_extract, extern "torchlean_cuda_buffer_flatten"]
opaque flatten (parts : @& Array Buffer) : Buffer

/-- The parts of `flat` in `flatten`'s layout for buffers of the sizes of `like`, in order: views
of `flat`, or each a copy of its own when `copy`. `like` gives only the sizes and the dtype. -/
@[never_extract, extern "torchlean_cuda_buffer_unflatten"]
opaque unflatten (flat : @& Buffer) (like : @& Array Buffer) (copy : Bool) : Array Buffer

end TorchLean.LibTorch.Buffer
