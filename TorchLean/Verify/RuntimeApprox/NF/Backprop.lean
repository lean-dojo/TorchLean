/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.NF.BackwardOps.Context
public import TorchLean.Verify.RuntimeApprox.Graph.Backward

/-!
# NF Backpropagation Approximation

The end-to-end theorem for the rounded NF reverse-mode backend. Given approximate inputs and
seeds, a graph built from local approximation contracts produces a rounded reverse-pass context
within the propagated bounds of the supplied spec reverse pass. Derivative correctness of that
spec pass is a separate premise when interpreting the result as a gradient guarantee.
-/
@[expose] public section

namespace TorchLean
namespace NF

open TorchLean.Tensor

noncomputable section

open FloatLib FloatLib.Numerics FloatLib.Floats.Formats
open Flocq

variable {β : Radix} {fexp : ℤ → ℤ} [ValidExp fexp]
variable {rnd : ℝ → ℤ} [ValidRndToNearest rnd]

local notation "R" => NF β fexp rnd

-- ---------------------------------------------------------------------------
-- Global reverse-mode bound (specialized to NF accumulation)
-- ---------------------------------------------------------------------------

/--
End-to-end NF reverse-mode bound for a well-typed reverse graph: the reverse pass of its
executable graph at `NF` is within the propagated bounds of the reverse pass at `ℝ`. The bound
compares two evaluations of the same recorded backward rules; that the rules at `ℝ` compute the
derivative is a separate statement, which this theorem neither uses nor proves.

The theorem composes the node-local approximation bounds with the NF context-addition bound
`ctxAddBound`, which charges the rounding of each addition of a node's contribution to the running
seed. Its premises are the input and seed approximations within `epsIn` and `epsSeed` and the
premises of the node bounds (`RuntimeApprox.evalPremises`, `RuntimeApprox.backpropPremises`).
-/
theorem backprop_approx {ΔR ΔA : Type} {dR : ΔR} {dA : ΔA} {Γ : List Shape} {ss : SnocList Shape}
    (g : SnocGraph (RuntimeApprox.RevNode (α := R) NF.toReal dR dA) Γ ss) :
    ∀ (xS : TensorPack ℝ Γ) (xR : TensorPack R Γ) (epsIn : RuntimeApprox.ErrorBounds Γ)
      (seedS : TensorPack ℝ (Γ ++ ss))
      (seedR : TensorPack R (Γ ++ ss)) (epsSeed : RuntimeApprox.ErrorBounds (Γ ++ ss)),
      RuntimeApprox.ApproxCtx (α := R) (toSpec := NF.toReal) xS xR epsIn →
      RuntimeApprox.ApproxCtx (α := R) (toSpec := NF.toReal) seedS seedR epsSeed →
      RuntimeApprox.evalPremises (g.map RuntimeApprox.RevNode.toFwdNode) epsIn xR →
      RuntimeApprox.backpropPremises epsIn xR
          (ctxAddBound (β := β) (fexp := fexp) (rnd := rnd)) g epsSeed seedR →
        RuntimeApprox.ApproxCtx (α := R) (toSpec := NF.toReal)
          (Tape.GraphData.backpropCtx
            ((g.map RuntimeApprox.RevNode.toFwdNode).map RuntimeApprox.FwdNode.real) xS dR seedS)
          (Tape.GraphData.backpropCtx
            ((g.map RuntimeApprox.RevNode.toFwdNode).map RuntimeApprox.FwdNode.runtime) xR dA
            seedR)
          (RuntimeApprox.backpropBounds g epsIn xR epsSeed seedR
            (ctxAddBound (β := β) (fexp := fexp) (rnd := rnd))) := by
  intro xS xR epsIn seedS seedR epsSeed hx hseed hforward hreverse
  exact RuntimeApprox.backprop_approx (α := R) (toSpec := NF.toReal) g
    (addBound := ctxAddBound (β := β) (fexp := fexp) (rnd := rnd))
    (addSound := fun {Δ} =>
        RuntimeApprox.ApproxCtx.add (β := β) (fexp := fexp) (rnd := rnd) (Δ := Δ))
    xS xR epsIn seedS seedR epsSeed hx hseed hforward hreverse

end

end NF
end TorchLean
