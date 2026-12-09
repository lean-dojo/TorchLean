/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

import TorchLean.Verify.Coverage.TensorComposites.Normalization
meta import TorchLean.Verify.Coverage.TensorComposites.Normalization

/-!
# The reuse of an imported propagation theorem

`TorchLean/Verify/Coverage/TensorComposites/Normalization.lean` declares the mixed propagation
theorem of `TorchLean.Tensor.abs`. `#roundoff_propagation` on `abs` in a module that imports it
applies that theorem. The check expects it to declare no constant, neither a theorem
of its own nor a lemma of an analysis.
-/

meta section

namespace TorchLeanTest.Verification.RoundoffReuse

open Lean Elab Command

run_cmd do
  let count := fun (environment : Environment) =>
    environment.constants.foldStage2 (fun count _ _ => count + 1) (0 : Nat)
  let before := count (← getEnv)
  elabCommand (← `(command| #roundoff_propagation
    $(mkIdent `mixed) := $(mkIdent `TorchLean.Tensor.abs)))
  let after := count (← getEnv)
  unless after == before do
    throwError "#roundoff_propagation declared {after - before} constants"

end TorchLeanTest.Verification.RoundoffReuse

end
