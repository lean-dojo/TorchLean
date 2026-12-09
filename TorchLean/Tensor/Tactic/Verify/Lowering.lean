/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Tactic.Verify
public import TorchLean.Tensor.Einops.Lowering.Einsum

/-!
# Verification rules for program lowering

Import this module to prove with `verify` that an einsum plan preserves semantics. It tags
`Lowering.einsum_eq_denoteEinsum` and `Lowering.einsumKernel_eq_denoteEinsum` as `@[verify]` rules,
which equate the lowering of an already checked plan with its tensor semantics. The parser,
native compilation and external kernels need evidence of their own.
-/

public meta section

attribute [verify]
  TorchLean.Einops.Lowering.einsum_eq_denoteEinsum
  TorchLean.Einops.Lowering.einsumKernel_eq_denoteEinsum
