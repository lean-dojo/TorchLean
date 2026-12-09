/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

/-!
# A private matcher with the same name as one in `TorchLeanTest.Verification.RoundoffMatcher`

`Input.pick` is private to this module, as the `Input.pick` of
`TorchLeanTest/Verification/RoundoffMatcher.lean` is to that one, so their matchers have the same
name once the private prefixes are removed, and their splitters and equations, realized in one
module, have the same names. That module checks that `restoreDeclarations` realizes them again from
the right matcher.
-/

namespace TorchLeanTest.Verification.RoundoffMatcherTwin

/-- The argument of both `Input.pick`s, which live in its namespace, so that their names coincide.
-/
structure Input where
  /-- The number that `Input.pick` matches on. -/
  n : Nat

/-- A private definition of this module, with overlapping patterns, compiled to a matcher private to
this module whose splitter does not use it. -/
private def Input.pick (i : Input) : Bool :=
  match i with
  | ⟨0⟩ => true
  | _ => false

end TorchLeanTest.Verification.RoundoffMatcherTwin
