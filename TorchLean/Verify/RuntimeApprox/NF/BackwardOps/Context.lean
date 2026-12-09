/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Graph.Forward
public import TorchLean.Verify.RuntimeApprox.NF.ShapeOps

/-!
# NF Backward Approximation Backend

A reverse-mode node scatters its parent cotangents into an otherwise-zero context: one parent
with `TensorPack.single`, and several with `TensorPack.add` of singles, in the order the node lists
them, so that two parents at one position add up (`Tape.LawfulNode.add`, `Tape.ArmArgs.scatter`).
Two lemmas bound every such context. `RuntimeApprox.ApproxCtx.single`, at every runtime scalar whose
zero reads as `0`, bounds a write at one position, which keeps its error at its position.
`RuntimeApprox.ApproxCtx.add` bounds a sum of two contexts by `NF.ctxAddBound`, which reads both
runtime addends and so charges the rounding of the sum, at coincident positions too. Reverse-mode
accumulation charges the same bound where the contributions of several consumers of one node
combine.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor
open Robustness

noncomputable section

open FloatLib FloatLib.Numerics FloatLib.Floats.Formats
open Flocq

variable {β : Radix} {fexp : ℤ → ℤ} [ValidExp fexp]
variable {rnd : ℝ → ℤ} [ValidRndToNearest rnd]

local notation "R" => NF β fexp rnd

/-! ## Context-wise addition bound, used by global backprop accumulation -/

/--
Context-wise addition bound (NF runtime vs spec): `RuntimeApprox.ctxAddBoundOf` at the bound of
`ApproxTensor.add`, so entry `i` is the `Tensor.maxAbs` of `addBoundTensor` for slot `i` of the two
contexts. Reverse-mode accumulation charges it each time a node's contribution is added to the
running seed, which is where the contributions of several consumers of one node combine.
-/
def NF.ctxAddBound : {Δ : List Shape} → RuntimeApprox.ErrorBounds Δ → RuntimeApprox.ErrorBounds Δ →
    TensorPack R Δ → TensorPack R Δ → RuntimeApprox.ErrorBounds Δ :=
  RuntimeApprox.ctxAddBoundOf fun ex ey x y =>
    Tensor.maxAbs (addBoundTensor (β := β) (fexp := fexp) (rnd := rnd) ex ey x y)

/--
Soundness of context-wise addition under `ApproxCtx` (`RuntimeApprox.ApproxCtx.add_of` at
`ApproxTensor.add`).

If `xS ~ xR ± epsx` and `yS ~ yR ± epsy`, then `(xS + yS) ~ (xR + yR)` with error bounded by
`ctxAddBound epsx epsy xR yR`.
-/
theorem RuntimeApprox.ApproxCtx.add {Δ : List Shape} :
    ∀ (xS yS : TensorPack ℝ Δ) (xR yR : TensorPack R Δ)
      (epsx epsy : RuntimeApprox.ErrorBounds Δ),
      RuntimeApprox.ApproxCtx (α := R) (toSpec := NF.toReal) xS xR epsx →
      RuntimeApprox.ApproxCtx (α := R) (toSpec := NF.toReal) yS yR epsy →
        RuntimeApprox.ApproxCtx (α := R) (toSpec := NF.toReal)
          (TensorPack.add (α := ℝ) xS yS)
          (TensorPack.add (α := R) xR yR)
          (NF.ctxAddBound (β := β) (fexp := fexp) (rnd := rnd) epsx epsy xR yR) :=
  RuntimeApprox.ApproxCtx.add_of fun hx hy =>
    ApproxTensor.add (β := β) (fexp := fexp) (rnd := rnd) hx hy

end

end TorchLean
