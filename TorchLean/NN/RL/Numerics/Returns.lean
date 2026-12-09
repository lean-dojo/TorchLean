/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.Numerics.Types

/-!
# Checked Discounted Returns

This module holds the checked arithmetic of the RL numerics, in any configured FloatLib binary
format, and the value-learning recurrences built on it: the one-step discounted backup and
fixed-horizon discounted returns. A checked operation fails with an error naming the operation as
soon as its result is not finite. `discountedBackup_eq_ok` turns a successful backup into the
finiteness hypotheses of the rounding chains in `TorchLean.Verify.RuntimeApprox.RL.Backup`.

The checked recurrences are the `RL.LabelledArithmetic` programs that also define the specs, run
in the checked `arithmetic`. `RL.discountedBackup` is one step of the return recursion (3.9) of
Sutton and Barto, and `RL.discountedReturns` runs it from the last reward back. The default
`bootstrap` of 0 is their $G_T = 0$, and like `RL.discountedReturns` the checked scan takes optional
`done` flags. An error names the routine and the failing operation and carries no step index. In an
IEEE format, `RL.Checked.toReal_of_discountedBackup` gives the real value of a successful backup,
with the product and the sum each rounded once. No theorem covers the checked
`discountedReturns`.

## Main declarations

* `requireFinite`, `add`, `sub`, `mul`, `exp`, `min` and
  `max`: the checked primitives.
* `arithmetic`: the checked arithmetic of the recurrences.
* `discountedBackup` and `discountedReturns`: the checked recurrences.
* `discountedBackup_eq_ok`: a successful backup equals `TorchLean.RL.discountedBackup`, and every
  value it computed is finite.

Reference: Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., MIT Press, 2018),
Section 3.3, eqs. (3.8) and (3.9): http://incompleteideas.net/book/the-book-2nd.html
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat (Binary)

namespace TorchLean
namespace RL
namespace Checked

open TorchLean.Tensor
open FloatLib.Floats.Formats.BinaryInterchange

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-!
## Checked primitives
-/

/-- `.ok ()` when `x` is finite, otherwise an error naming `label` and `x`. -/
def requireFinite (label : String) (x : Value) : Except String Unit :=
  if Binary.isFinite x = true then
    .ok ()
  else
    .error s!"RL numerics: non-finite value at {label}: {x}"

/-- The sum `ExecFloat.add x y` when it is finite, otherwise an error naming `label`. -/
def add
    [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)]
    [ExecFloat.Add (Configured.Family format code plan)]
    (label : String) (x y : Value) : Except String Value :=
  let z := ExecFloat.add x y
  (requireFinite label z).map fun _ => z

/-- The difference `ExecFloat.sub x y` when it is finite, otherwise an error naming `label`. -/
def sub
    [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)]
    [ExecFloat.Sub (Configured.Family format code plan)]
    (label : String) (x y : Value) : Except String Value :=
  let z := ExecFloat.sub x y
  (requireFinite label z).map fun _ => z

/-- The product `ExecFloat.mul x y` when it is finite, otherwise an error naming `label`. -/
def mul
    [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)]
    [ExecFloat.Mul (Configured.Family format code plan)]
    (label : String) (x y : Value) : Except String Value :=
  let z := ExecFloat.mul x y
  (requireFinite label z).map fun _ => z

/--
`CorrectlyRounded.exp x` when it is finite, otherwise an error naming `label`. In an IEEE format
a finite result for a finite `x` is the nearest-even rounding of the real exponential.
-/
def exp (label : String) (x : Value) : Except String Value :=
  let z := Binary.CorrectlyRounded.exp x
  (requireFinite label z).map fun _ => z

/--
The IEEE 754-2019 `minimum` of `x` and `y` when it is finite, otherwise an error naming `label`.
-/
protected def min (label : String) (x y : Value) : Except String Value :=
  let z := Min.min x y
  (requireFinite label z).map fun _ => z

/--
The IEEE 754-2019 `maximum` of `x` and `y` when it is finite, otherwise an error naming `label`.
-/
protected def max (label : String) (x y : Value) : Except String Value :=
  let z := Max.max x y
  (requireFinite label z).map fun _ => z

/-!
## Checked recurrences
-/

/--
The checked arithmetic of the RL recurrences: an input passes when it is finite, and an operation
returns the result of `add` or `mul` when it is finite. A failure names the routine and the
operation, as `discountedBackup/mul(gamma,bootstrap)`.
-/
def arithmetic
    [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)]
    [ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Mul (Configured.Family format code plan)] :
    RL.LabelledArithmetic (Except String) Value Value where
  lift x := x
  check routine operation x := (requireFinite s!"{routine}/{operation}" x).map fun _ => x
  add routine operation := add s!"{routine}/{operation}"
  mul routine operation := mul s!"{routine}/{operation}"

/--
`RL.discountedBackup` in the checked `arithmetic`: the reward when `done`, otherwise
`reward + gamma * bootstrap`. A terminal step checks only the reward and reads neither `gamma` nor
`bootstrap`.
-/
def discountedBackup
    [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)]
    [ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Mul (Configured.Family format code plan)]
    (reward gamma bootstrap : Value) (done : Bool) :
    Except String Value :=
  arithmetic.discountedBackup "discountedBackup" reward gamma bootstrap done

/--
If the checked backup of any routine returns `.ok out`, then every value it computed is finite (the
reward at a terminal step, otherwise the product `gamma * bootstrap` and the sum) and `out` is the
spec-layer `discountedBackup`. `discountedBackup` is the routine `"discountedBackup"`.
-/
theorem discountedBackup_eq_ok
    [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)]
    [ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Mul (Configured.Family format code plan)]
    {routine : String} (reward gamma bootstrap : Value) (done : Bool) (out : Value)
    (h : arithmetic.discountedBackup routine reward gamma bootstrap done = .ok out) :
    (if done then Binary.isFinite reward = true
      else Binary.isFinite (ExecFloat.mul gamma bootstrap) = true ∧
        Binary.isFinite (ExecFloat.add reward (ExecFloat.mul gamma bootstrap)) = true) ∧
      out = RL.discountedBackup (α := Value) reward gamma bootstrap done := by
  rw [RL.discountedBackup]
  cases done with
  | true =>
      cases hr : Binary.isFinite reward with
      | false =>
          simp [RL.LabelledArithmetic.discountedBackup, arithmetic, requireFinite, Except.map,
            hr] at h
      | true =>
          simp only [RL.LabelledArithmetic.discountedBackup, arithmetic, requireFinite,
            Except.map, hr, ite_true] at h
          exact ⟨rfl, (Except.ok.inj h).symm⟩
  | false =>
      have hmul : Binary.isFinite (ExecFloat.mul gamma bootstrap) = true := by
        cases hf : Binary.isFinite (ExecFloat.mul gamma bootstrap) with
        | true => rfl
        | false =>
            simp [RL.LabelledArithmetic.discountedBackup, arithmetic, mul, requireFinite,
              Except.map, Bind.bind, Except.bind, hf] at h
      have hadd :
          Binary.isFinite (ExecFloat.add reward (ExecFloat.mul gamma bootstrap)) = true := by
        cases hf : Binary.isFinite (ExecFloat.add reward (ExecFloat.mul gamma bootstrap)) with
        | true => rfl
        | false =>
            simp [RL.LabelledArithmetic.discountedBackup, arithmetic, mul, add, requireFinite,
              Except.map, Bind.bind, Except.bind, hmul, hf] at h
      have hok : arithmetic.discountedBackup routine reward gamma bootstrap false =
          .ok (ExecFloat.add reward (ExecFloat.mul gamma bootstrap)) := by
        simp [RL.LabelledArithmetic.discountedBackup, arithmetic, mul, add, requireFinite,
          Except.map, Bind.bind, Except.bind, hmul, hadd]
      exact ⟨⟨hmul, hadd⟩, Except.ok.inj (h.symm.trans hok)⟩

/--
`RL.discountedReturns` in the checked `arithmetic`, over a fixed horizon. With `dones := some d`
step `i` is terminal when `d[i]` holds, and without `dones` no step is.
-/
def discountedReturns
    [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)]
    [ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Mul (Configured.Family format code plan)]
    {n : Nat} (gamma : Value) (rewards : Tensor Value [n]) (bootstrap : Value := (0 : Value))
    (dones : Option (Tensor Bool [n]) := none) :
    Except String (Tensor Value [n]) :=
  arithmetic.discountedReturns gamma rewards bootstrap dones


end Checked
end RL
end TorchLean
