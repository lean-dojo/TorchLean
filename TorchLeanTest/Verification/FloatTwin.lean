/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Native

/-!
# The statement of a `with_float_twin` law

`with_float_twin` declares the binary64 twin of a binary32 law by renaming (`Float32` becomes
`Float`, and so on) and then checks the elaborated statement of the twin for any remaining binary32
declaration. A local name for `Float32` contains no `Float32` in its spelling, so the renaming
leaves it unchanged, and the twin would still be a statement about binary32. These tests check that
the command rejects such a twin for an abbreviation of `Float32`, a definition of `Float32` at
`Type`, and a definition of `Float32` at a type that is itself defined as `Type`.
-/

public section

namespace TorchLeanTest.Verification.FloatTwin

open scoped TorchLean.Roundoff

/-- An abbreviation of `Float32` whose name the renaming leaves unchanged. -/
abbrev Carrier := Float32

/--
error: with_float_twin: the statement of the twin names `Carrier`, which unfolds to `Float32`
-/
#guard_msgs in
with_float_twin
/-- A law at `Float32` whose statement also mentions `Carrier`. -/
theorem carrier_eq_float32 (x : Float32) (y : Carrier) : x = x ∧ y = y := ⟨rfl, rfl⟩

/-- A definition of `Float32` at `Type` whose name the renaming leaves unchanged. -/
def DefinedCarrier : Type := Float32

/--
error: with_float_twin: the statement of the twin names `DefinedCarrier`, which unfolds to `Float32`
-/
#guard_msgs in
with_float_twin
/-- A law at `Float32` whose statement also mentions `DefinedCarrier`. -/
theorem definedCarrier_eq_float32 (x : Float32) (y : DefinedCarrier) : x = x ∧ y = y := ⟨rfl, rfl⟩

/-- `Type` under another name, exposed so that a statement can take its values as types. -/
@[expose] def Universe := Type

/-- A definition of `Float32` at `Universe`, a definition of `Type`, whose name the renaming
leaves unchanged. -/
def WrappedCarrier : Universe := Float32

/--
error: with_float_twin: the statement of the twin names `WrappedCarrier`, which unfolds to `Float32`
-/
#guard_msgs in
with_float_twin
/-- A law at `Float32` whose statement also mentions `WrappedCarrier`. -/
theorem wrappedCarrier_eq_float32 (x : Float32) (y : WrappedCarrier) : x = x ∧ y = y := ⟨rfl, rfl⟩

end TorchLeanTest.Verification.FloatTwin
