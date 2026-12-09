/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.NN.CustomOp
public import TorchLean.Verify.RuntimeApprox.Roundoff

/-!
# Roundoff bounds of operators declared by `custom_op`

In a file that imports this module, `custom_op f` also declares `f.mixedError`, the
`roundoff mixed theorem` of the formula in every IEEE format of FloatLib's configured arithmetic,
and registers it as a `roundoff_rule`, so the analysis of a computation that applies `f` uses it.
A formula outside the analysis is reported as information and has no bound. An operator declared
in a file without this import has no bound.
-/

public meta section

namespace TorchLean.CustomOp

open Lean Elab Command
open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange

/-- Elaborate `custom_op` with the roundoff bound of the formula. -/
@[command_elab customOp]
def elabCustomOpRoundoff : CommandElab := elabWith <| some fun f name arity => do
  let xs := (Array.range arity).map fun i => mkIdent (Name.mkSimple s!"x{i}")
  let (format, plan, code) := (mkIdent `format, mkIdent `plan, mkIdent `code)
  let bound := mkIdentFrom f (f.getId ++ `mixedError)
  let arguments : Array Term ←
    xs.mapM fun x => `(($x : ExecFloat (Configured.Family $format $code $plan)))
  let declaration ← `(command| roundoff mixed theorem $bound :=
    fun {$format : FloatFormat} {$plan : Configured.StoragePlan $format} {$code : Type}
        [ExecFloat.ModelCodec $plan (Model $format) $code] $arguments*
        ($(mkIdent `hformat) : FloatFormat.isIEEE $format = true) =>
      ExecFloat.Binary.toReal ($(mkCIdent name) $xs*))
  if (← elabFirst s!"roundoff bound for {f.getId}" [declaration]).isSome then
    elabCommand (← `(attribute [roundoff_rule] $bound))

end TorchLean.CustomOp

end
