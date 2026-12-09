/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Verification.IBPCert.ExampleInputs
public import TorchLean.NN.IR.Builder

/-!
# IBP certificate check for a small MLP

A compact end-to-end example of checking an IBP certificate for a small MLP in TorchLean's
graph-based verifier. `mlp` builds the graph of registered operators with its weights, and the
input box is `ExampleInputs.naturalBox 3 1.0`. The JSON certificate, checked against the bounds
Lean recomputes, is exported from Python by
`TorchLeanExamples/Verification/IBPCert/export_cert.py`.

Run it through the unified CLI registry:

- `scripts/lake.sh exe verify -- ibp-cert [path]`

Without `path`, the CLI uses the bundled certificate
`TorchLeanExamples/Verification/IBPCert/mlp_cert.json`.
-/

@[expose] public section


namespace TorchLeanExamples.Verification.IBPCert.MLP
open TorchLean
open TorchLeanExamples.Verification.IBPCert.ExampleInputs

open TorchLean.Tensor

/-- The `3 → 4 → 2` ReLU MLP of the IBP certificate example as a graph of registered operators
(`IR.Graph.mlp`), with its fixed Float weights and biases as constants. -/
def mlp : Except String (IR.Graph × IR.Payload Float) :=
  IR.Graph.mlp (fun n => ⟨_, _, Op.relu (s := [n])⟩)
    #[⟨3, 4, ⟨Tensor.ofCoordFn fun (i, j, _) => Float.ofNat (1 + i.val + j.val),
        Tensor.ofFn fun i => Float.ofNat (i.val + 1)⟩⟩,
      ⟨4, 2, ⟨Tensor.ofCoordFn fun (i, j, _) => Float.ofNat (2 + i.val + j.val),
        Tensor.ofFn fun i => Float.ofNat i.val⟩⟩]

/-- Check whether the output bounds in the certificate JSON at `path` contain the IBP bounds that
Lean recomputes for `mlp`, and return the checker's report, which rejects the certificate when
they do not. -/
def verify (path : String) : IO Certificate.Report := do
  let (g, P) ← IO.ofExcept mlp
  -- A radius-1 box around [1, 2, 3] at the graph input.
  Certificate.IBP.check g P [naturalBox 3 1.0] 0 path

end TorchLeanExamples.Verification.IBPCert.MLP
