/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.NN.Op.Pointwise.Domain

/-!
# `op_cert` rejects premises that refute each other

`@[op_cert TorchLean.Op.relu derivative]` rejects a true theorem in the canonical form of the
certificate of `relu` under the premises `s.rank < 3` and `5 < s.rank`, which `omega` refutes
after `simp_all` leaves them open, and registers it nowhere.
-/

@[expose] public section

namespace TorchLeanTest.Verification.OpCert

open TorchLean

/--
error: op_cert: TorchLeanTest.Verification.OpCert.relu_refuted is not a derivative certificate of
TorchLean.Op.relu at the inputs [0]: the premises [hx, h₁, h₂] are rejected by rule (d):
`simp_all` or `omega` refutes them
-/
#guard_msgs in
/-- The certificate of `relu` under two premises on the rank that contradict each other. -/
@[op_cert TorchLean.Op.relu derivative]
theorem relu_refuted {s : Shape} (x δ : Tensor ℝ s) (hx : ∀ c, x c ≠ 0) (h₁ : s.rank < 3)
    (h₂ : 5 < s.rank) : type_of% (Op.relu_backward_eq_adjoint x δ hx) :=
  absurd h₂ (by omega)

open Lean in
run_meta do
  let env ← getEnv
  if (Op.certExtension.getState env).any (·.certificate == ``relu_refuted) ||
      (Op.derivEntry? env ``relu_refuted).isSome then
    throwError "relu_refuted is registered"

end TorchLeanTest.Verification.OpCert
