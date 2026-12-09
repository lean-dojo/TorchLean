/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Harness.Process

/-!
# The bundled certificate checks of `verify -- all`

`verify -- all` runs every checker of the `verify` executable that takes no arguments on the
artifact bundled with it: the IBP certificate of a ReLU MLP, the camera-box projection
certificate, the PINN residual certificate, the piecewise-polynomial certificate and a converted
α,β-CROWN leaf artifact. These are the only runs of four of those checkers on an artifact they must
accept, so the suite runs the built executable, as a user would, and requires every accept line.
-/

@[expose] public section

namespace TorchLeanTest.Verification.Bundled

open TorchLeanTest.Harness.Process

/-- Each bundled check, with the line its checker prints when it accepts the artifact. -/
def accepted : List (String × String) :=
  [ ("ibp-cert", "IBP certificate accepted")
  , ("camera-box3d-cert", "3D camera-box certificate accepted")
  , ("pinn-cert", "PINN artifact replay matched Lean's recomputed residual bounds")
  , ("spline-cert", "Piecewise polynomial certificate accepted by the exact rational check")
  , ("abcrown-leaf", "[artifact] consistent: the leaves cover the root") ]

/-- Run `verify -- all` and require that it exits with 0, runs every bundled check and prints the
accept line of each. -/
def run : IO Unit := do
  let verify ← executable "verify" "TORCHLEAN_VERIFY"
  let output ← runChecked "verify -- all" verify #["all"]
  for (tool, line) in accepted do
    unless output.stdout.contains s!"== {tool} ==" && output.stdout.contains line do
      throw <| IO.userError s!"verify -- all: {tool} did not print \"{line}\"\n{output.stdout}"
  IO.println s!"  verify -- all: {accepted.length} bundled certificates accepted"

end TorchLeanTest.Verification.Bundled
