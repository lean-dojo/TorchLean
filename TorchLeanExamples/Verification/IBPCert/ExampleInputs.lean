/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.IBP

/-!
# IBP certificate example inputs

The deterministic center and input box of the IBP certificate example.
-/

@[expose] public section

namespace TorchLeanExamples.Verification.IBPCert.ExampleInputs
open TorchLean

open CROWN
open TorchLean.Tensor

/-- Center vector `[1, 2, ..., dim]`, used by the IBP certificate example. -/
def naturalCenter (dim : Nat) : Tensor Float [dim] :=
  Tensor.ofFn fun i => Float.ofNat (i.val + 1)

/-- The $L^\infty$ box of a nonnegative radius `eps` around the center vector
$[1,2,\ldots,\mathrm{dim}]$ (`FlatBox.linfBox`). -/
def naturalBox (dim : Nat) (eps : Float) : FlatBox Float :=
  FlatBox.linfBox (naturalCenter dim) (Tensor.full [dim] eps)

end TorchLeanExamples.Verification.IBPCert.ExampleInputs
