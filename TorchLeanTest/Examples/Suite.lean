/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Harness
public import TorchLeanTest.Examples.Supervised
public import TorchLeanTest.Examples.Vision
public import TorchLeanTest.Examples.Sequence
public import TorchLeanTest.Examples.Generative
public import TorchLeanTest.Examples.Operators

/-!
# The example models

The checks of `families` train example models of `TorchLeanExamples`, grouped by family, on the
host, where each must learn. Every model but the physics-informed network gives a CUDA check, which
repeats its training or its first updates on CUDA, from the same initial parameters, against the
host run. The main suite runs every family with the rest of its checks (`Harness.runChecks`);
`nn_tests_suite examples` runs them alone, and `nn_tests_suite examples <family> …` only the named
families.
-/

@[expose] public section

namespace TorchLeanTest.Examples.Suite
open TorchLeanTest.Harness (Check)

/-- Every family of example models under the name `nn_tests_suite examples` selects it by, with its
checks, in the order `nn_tests_suite examples` runs them. -/
def families : List (String × List Check) :=
  [ ("sequence", Sequence.checks)
  , ("vision", Vision.checks)
  , ("generative", Generative.checks)
  , ("supervised", Supervised.checks)
  , ("operators", Operators.checks) ]

/-- The checks of `family`, each named `examples <family>: <check>`. -/
def named (family : String × List Check) : List Check :=
  family.2.map fun check => { check with name := s!"examples {family.1}: {check.name}" }

/-- The checks of the families named in `names`, of every family when there are none, failing on an
unknown name. -/
def select (names : List String) : IO (List Check) := do
  if names.isEmpty then return families.flatMap named
  let chosen ← names.mapM fun name =>
    match families.find? (·.1 == name) with
    | some family => pure family
    | none => throw <| IO.userError
        s!"unknown example family {name}; expected one of {families.map (·.1)}"
  pure (chosen.flatMap named)

end TorchLeanTest.Examples.Suite
