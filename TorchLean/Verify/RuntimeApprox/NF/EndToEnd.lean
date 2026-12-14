/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Graph.Autograd
public import TorchLean.Verify.RuntimeApprox.NF.Backprop
public import TorchLean.Verify.RuntimeApprox.OptimizerContract

/-!
# NF end-to-end bounds of executable graphs

The bounds of `NF` executions of `TorchLean.Tape.GraphData`, the executable form of recorded
programs. An approximation graph `g` (a `SnocGraph` of `RevNode`s) that runs as the executable
graphs `gR` at `ℝ` and `gA` at `NF` (`RuntimeApprox.GraphRuns`) bounds their passes:
`RuntimeApprox.GraphRuns.eval_approx` the forward pass at any runtime scalar, and
`backprop_approx_graphData` the reverse pass at `NF`, whose accumulation `ctxAddBound` bounds. The
theorems below take one gradient from it and apply an optimizer contract.

These are mathematical computations over real-valued rounding models; native CPU and GPU execution
needs its own correspondence with them.
-/

@[expose] public section

namespace TorchLean
namespace NF

open TorchLean.Tensor

open Tape

noncomputable section

open FloatLib FloatLib.Numerics FloatLib.Floats.Formats
open Flocq

variable {β : Radix} {fexp : ℤ → ℤ} [ValidExp fexp]
variable {rnd : ℝ → ℤ} [ValidRndToNearest rnd]

local notation "R" => NF β fexp rnd

variable {ΔR ΔA : Type} {dR : ΔR} {dA : ΔA}

/--
Reverse-pass bound of executable `NF` graphs: if the approximation graph `g` runs as `gR` at `dR`
and `gA` at `dA`, the inputs and seeds are approximated and the premises of the node bounds hold,
`GraphData.backpropCtx` of `gA` approximates that of `gR` within the bounds of `g`, with the
accumulation bounded by `ctxAddBound`.
-/
theorem backprop_approx_graphData {Γ : List Shape} {ss : SnocList Shape}
    {gR : GraphData ℝ ΔR Γ ss} {gA : GraphData R ΔA Γ ss}
    {g : SnocGraph (RuntimeApprox.RevNode (α := R) NF.toReal dR dA) Γ ss}
    (h : RuntimeApprox.GraphRuns (RuntimeApprox.RevNode.Runs dR dA) gR gA g) :
    ∀ (xS : TensorPack ℝ Γ) (xR : TensorPack R Γ) (epsIn : RuntimeApprox.ErrorBounds Γ)
      (seedS : TensorPack ℝ (Γ ++ ss))
      (seedR : TensorPack R (Γ ++ ss)) (epsSeed : RuntimeApprox.ErrorBounds (Γ ++ ss)),
      RuntimeApprox.ApproxCtx (α := R) (toSpec := NF.toReal) xS xR epsIn →
      RuntimeApprox.ApproxCtx (α := R) (toSpec := NF.toReal) seedS seedR epsSeed →
      RuntimeApprox.evalPremises (g.map RuntimeApprox.RevNode.toFwdNode) epsIn xR →
      RuntimeApprox.backpropPremises epsIn xR
          (ctxAddBound (β := β) (fexp := fexp) (rnd := rnd)) g epsSeed seedR →
        RuntimeApprox.ApproxCtx (α := R) (toSpec := NF.toReal)
          (gR.backpropCtx xS dR seedS) (gA.backpropCtx xR dA seedR)
          (RuntimeApprox.backpropBounds g epsIn xR epsSeed seedR
            (ctxAddBound (β := β) (fexp := fexp) (rnd := rnd))) := by
  intro xS xR epsIn seedS seedR epsSeed hx hseed hforward hreverse
  obtain ⟨rfl, rfl⟩ := h.toFwd.eq
  exact backprop_approx g xS xR epsIn seedS seedR epsSeed hx hseed hforward hreverse

/-- Extract one typed gradient and its numerical error from executable reverse mode.

The optimizer theorem below takes its gradient bound from this projection, which shows that entry
`i` of an approximated heterogeneous context is itself approximated. -/
theorem gradient_approx_graphData {Γ : List Shape} {ss : SnocList Shape}
    {gR : GraphData ℝ ΔR Γ ss} {gA : GraphData R ΔA Γ ss}
    {g : SnocGraph (RuntimeApprox.RevNode (α := R) NF.toReal dR dA) Γ ss}
    (h : RuntimeApprox.GraphRuns (RuntimeApprox.RevNode.Runs dR dA) gR gA g)
    (i : Fin Γ.length)
    (xS : TensorPack ℝ Γ) (xR : TensorPack R Γ) (epsIn : RuntimeApprox.ErrorBounds Γ)
    (seedS : TensorPack ℝ (Γ ++ ss)) (seedR : TensorPack R (Γ ++ ss))
    (epsSeed : RuntimeApprox.ErrorBounds (Γ ++ ss))
    (hx : RuntimeApprox.ApproxCtx (α := R)
      (toSpec := NF.toReal) xS xR epsIn)
    (hseed : RuntimeApprox.ApproxCtx (α := R)
      (toSpec := NF.toReal) seedS seedR epsSeed)
    (hforward : RuntimeApprox.evalPremises (g.map RuntimeApprox.RevNode.toFwdNode) epsIn xR)
    (hreverse : RuntimeApprox.backpropPremises epsIn xR
      (ctxAddBound (β := β) (fexp := fexp) (rnd := rnd)) g epsSeed seedR) :
    ApproxTensor (α := R) (toSpec := NF.toReal)
      (Pack.get (gR.backpropCtx xS dR seedS) i) (Pack.get (gA.backpropCtx xR dA seedR) i)
      (Pack.get
        (RuntimeApprox.backpropBounds g epsIn xR epsSeed seedR
          (ctxAddBound (β := β) (fexp := fexp) (rnd := rnd))) i) :=
  RuntimeApprox.ApproxCtx.get
    (α := R) (toSpec := NF.toReal)
    (backprop_approx_graphData (β := β) (fexp := fexp) (rnd := rnd)
      h xS xR epsIn seedS seedR epsSeed hx hseed hforward hreverse) i

/-!
## A typed backward-and-update step

The seed context represents the cotangent supplied by a loss. The theorem below takes one gradient
from the reverse pass and applies a proved numerical optimizer contract to parameter tensors of
the matching shape. Those tensors need not equal context entry `i`, so a caller who claims an
update at the differentiated parameter proves that identification. Models with several parameter
tensors apply the theorem once per index.
-/

/-- One optimizer step after executable reverse mode stays within the contract's budgets. Under the
hypotheses of `backprop_approx_graphData`, parameters and optimizer state within `paramsError` and
`stateError`, and the contract's step assumptions, the `NF` update with the `NF` gradient at entry
`i` is within `nextError` of the exact-real update with the exact-real reverse-pass gradient of
`gR`, for both the parameters and the optimizer state. That this exact-real gradient is the
derivative of the loss is a separate statement about `gR`, not proved here.

The theorem is polymorphic in the shape and the optimizer, so no optimizer needs its own graph
theorem. `assumptionsHold` is trivial for globally sound updates such as SGD and records domain
conditions for updates such as AdamW, whose square root and division must stay away from
singularities. -/
theorem update_approx_graphData {Γ : List Shape} {ss : SnocList Shape}
    {gR : GraphData ℝ ΔR Γ ss} {gA : GraphData R ΔA Γ ss}
    {g : SnocGraph (RuntimeApprox.RevNode (α := R) NF.toReal dR dA) Γ ss}
    (h : RuntimeApprox.GraphRuns (RuntimeApprox.RevNode.Runs dR dA) gR gA g)
    (i : Fin Γ.length)
    (contract : optim.Contract R
      (NF.toReal))
    (xS : TensorPack ℝ Γ) (xR : TensorPack R Γ) (epsIn : RuntimeApprox.ErrorBounds Γ)
    (seedS : TensorPack ℝ (Γ ++ ss)) (seedR : TensorPack R (Γ ++ ss))
    (epsSeed : RuntimeApprox.ErrorBounds (Γ ++ ss))
    (paramsS : Tensor ℝ (Γ.get i)) (paramsR : Tensor R (Γ.get i)) (paramsError : ℝ)
    (stateS : contract.ExactState (Γ.get i))
    (stateR : contract.RuntimeState (Γ.get i))
    (stateError : contract.StateError (Γ.get i))
    (assumptions : contract.StepAssumptions (Γ.get i))
    (hx : RuntimeApprox.ApproxCtx (α := R)
      (toSpec := NF.toReal) xS xR epsIn)
    (hseed : RuntimeApprox.ApproxCtx (α := R)
      (toSpec := NF.toReal) seedS seedR epsSeed)
    (hforward : RuntimeApprox.evalPremises (g.map RuntimeApprox.RevNode.toFwdNode) epsIn xR)
    (hreverse : RuntimeApprox.backpropPremises epsIn xR
      (ctxAddBound (β := β) (fexp := fexp) (rnd := rnd)) g epsSeed seedR)
    (hparams : ApproxTensor (α := R)
      (toSpec := NF.toReal)
      paramsS paramsR paramsError)
    (hstate : contract.stateApprox stateS stateR stateError)
    (hAssumptions :
      let exactGradients := gR.backpropCtx xS dR seedS
      let runtimeGradients := gA.backpropCtx xR dA seedR
      let gradientError := Pack.get
        (RuntimeApprox.backpropBounds g epsIn xR epsSeed seedR
          (ctxAddBound (β := β) (fexp := fexp) (rnd := rnd))) i
      contract.assumptionsHold stateS stateR stateError paramsS paramsR paramsError
        (Pack.get exactGradients i)
        (Pack.get runtimeGradients i)
        gradientError assumptions) :
    let exactGradients := gR.backpropCtx xS dR seedS
    let runtimeGradients := gA.backpropCtx xR dA seedR
    let gradientError := Pack.get
      (RuntimeApprox.backpropBounds g epsIn xR epsSeed seedR
        (ctxAddBound (β := β) (fexp := fexp) (rnd := rnd))) i
    let nextError := contract.nextError stateError paramsError gradientError
      stateR paramsR (Pack.get runtimeGradients i) assumptions
    contract.stateApprox
        (contract.updateExact
          stateS paramsS (Pack.get exactGradients i)).state
        (contract.updateRuntime
          stateR paramsR (Pack.get runtimeGradients i)).state
        nextError.optimizerStateError ∧
      ApproxTensor (α := R) (toSpec := NF.toReal)
        (contract.updateExact
          stateS paramsS (Pack.get exactGradients i)).parameters
        (contract.updateRuntime
          stateR paramsR (Pack.get runtimeGradients i)).parameters
        nextError.parameterError := by
  dsimp only
  exact contract.update_sound assumptions hstate hparams
    (gradient_approx_graphData (β := β) (fexp := fexp) (rnd := rnd)
      h i xS xR epsIn seedS seedR epsSeed hx hseed hforward hreverse) hAssumptions

/-! ## Architecture-independent reporting -/

/-- Proof-free numerical summary of one forward/backward/update step.

The arrays retain typed-context order, and `parameterIndex` is the position of the selected
parameter in the input context `Γ`.
-/
structure TrainingStepTrace where
  /-- The name of the optimizer. -/
  optimizerName : String
  /-- The position of the selected parameter in `Γ`. -/
  parameterIndex : Nat
  /-- The forward error bound of each value, in context order. -/
  forwardErrors : Array ℝ
  /-- The backward error bound of each value, in context order. -/
  backwardErrors : Array ℝ
  /-- The error bound of the gradient of the selected parameter. -/
  gradientError : ℝ
  /-- The error bound of the updated parameter. -/
  parameterError : ℝ
  /-- The error bounds of the optimizer state, as the named numbers of `stateErrorReport`. -/
  optimizerStateErrors : Array (String × ℝ)
  /-- The step assumptions, as the named numbers of `assumptionReport`. -/
  assumptions : Array (String × ℝ)

/-- Assemble a mathematical report of the propagated error budgets.

The report carries no proofs. Its gradient is that of the runtime executable graph of `g`. The
theorems above give its fields their meaning, and `update_approx_graphData` covers the update when
the input, seed, parameter, optimizer-state, and step assumptions hold. The real-valued fields and
NF calculations are noncomputable, so showing the numbers in a CLI or a serialized artifact needs a
separate executable representation.
-/
def traceTrainingStep {Γ : List Shape} {ss : SnocList Shape}
    (g : SnocGraph (RuntimeApprox.RevNode (α := R) NF.toReal dR dA) Γ ss) (i : Fin Γ.length)
    (contract : optim.Contract R
      (NF.toReal))
    (xR : TensorPack R Γ) (epsIn : RuntimeApprox.ErrorBounds Γ)
    (seedR : TensorPack R (Γ ++ ss)) (epsSeed : RuntimeApprox.ErrorBounds (Γ ++ ss))
    (paramsR : Tensor R (Γ.get i)) (paramsError : ℝ)
    (stateR : contract.RuntimeState (Γ.get i))
    (stateError : contract.StateError (Γ.get i))
    (assumptions : contract.StepAssumptions (Γ.get i)) : TrainingStepTrace :=
  let forwardErrors := RuntimeApprox.evalBounds (g.map RuntimeApprox.RevNode.toFwdNode) epsIn xR
  let backwardErrors := RuntimeApprox.backpropBounds g epsIn xR epsSeed seedR
    (ctxAddBound (β := β) (fexp := fexp) (rnd := rnd))
  let runtimeGradients := GraphData.backpropCtx
    ((g.map RuntimeApprox.RevNode.toFwdNode).map RuntimeApprox.FwdNode.runtime) xR dA seedR
  let gradientError := Pack.get backwardErrors i
  let nextError := contract.nextError stateError paramsError gradientError
    stateR paramsR (Pack.get runtimeGradients i) assumptions
  { optimizerName := contract.name
    parameterIndex := i.val
    forwardErrors := forwardErrors.toArray
    backwardErrors := backwardErrors.toArray
    gradientError
    parameterError := nextError.parameterError
    optimizerStateErrors := contract.stateErrorReport nextError.optimizerStateError
    assumptions := contract.assumptionReport assumptions }

end
end NF
end TorchLean
