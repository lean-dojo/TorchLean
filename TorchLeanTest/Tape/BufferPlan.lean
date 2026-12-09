/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session.Lifecycle
public meta import TorchLean.NN.Session.Lifecycle

/-!
# The device buffer of a configured scalar

A configured binary format such as `Configured32` is stored on the device as its packed bit
patterns (an `encoded` buffer), which are copied without conversion. A native scalar such as
`Float` is stored in a native dtype, and a transfer may request a different one, rounding each
value once.

`TensorTransfer.bufferPlan` chooses the buffer before any data moves, so this check runs at
elaboration time, without a GPU. It confirms that requesting a native dtype (`float64`) for a
configured scalar is an error. Honoring the request would silently convert the packed bit patterns
to another format.
-/

@[expose] public section

namespace TorchLeanTest.Tape.BufferPlan

open TorchLean
open FloatLib.Floats

/-- Binary32 as a configured format, with FloatLib's software arithmetic. -/
abbrev Configured32 := ExecFloat.Binary (exponentBits := 8) (fractionBits := 23)

#guard (TensorTransfer.bufferPlan Configured32 (some .float64)).toOption.isNone

end TorchLeanTest.Tape.BufferPlan
