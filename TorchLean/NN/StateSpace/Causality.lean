/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.StateSpace.Scan
public import TorchLean.NN.Models.Mamba.Block
public import TorchLean.NN.Models.Mamba.Recurrence
public import TorchLean.NN.Models.S4
public import TorchLean.NN.Ops.Pure

/-!
# Causality of S4/Mamba-style recurrent blocks

A state-space sequence model is causal: appending tokens to a sequence leaves the outputs already
emitted for its prefix unchanged. It holds for the projected diagonal run
`Dynamics.DiagonalSSM.projectedRun` at every gate, so at once for the runs of the two parameter
records this module imports, `S4` (ungated) and the compact `Mamba.DiagonalBlock` (gated by
`sigmoid(gateProj x)`), and for the selective Mamba recurrence `Mamba.run` under the pure
interpreter at every `Mamba.Schedule` and rate tensor, each by the scan lemma
`scanArray_append_outputs_take`.

A runtime may compute the selective scan in chunks or in parallel, and it must then refine these
runs. `TorchLean.StateSpace.scanStates_append` shows how consecutive chunks of each fiber of
`Tensor.selectiveScan` compose. Native kernels and reordered floating-point arithmetic are outside
these statements.

References:
* Albert Gu and Tri Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces",
  COLM 2024.
* Tri Dao and Albert Gu, "Transformers are SSMs: Generalized Models and Efficient Algorithms
  Through Structured State Space Duality", ICML 2024.
-/

@[expose] public section

namespace TorchLean

open Mamba
open StateSpace (scanArray_append_outputs_take)

/--
Prefix causality of a projected diagonal run, S4's ungated and the diagonal Mamba block's gated.

Appending future tokens `ys` to a processed sequence `xs` cannot change the outputs for `xs`, the
recurrent counterpart of a causal attention mask.
-/
theorem Dynamics.DiagonalSSM.projectedRun_causal {α : Type} [Storage α] [Add α] [Mul α] [Zero α]
    {inputDim stateDim outputDim : Nat} (m : Dynamics.DiagonalSSM α stateDim)
    (inProj : Tensor α [stateDim, inputDim]) (outProj : Tensor α [outputDim, stateDim])
    (gate : Option (Tensor α [inputDim] → Tensor α [stateDim])) (h0 : Tensor α [stateDim])
    (xs ys : Array (Tensor α [inputDim])) :
    (m.projectedRun inProj outProj gate h0 (xs ++ ys)).2.take xs.size =
      (m.projectedRun inProj outProj gate h0 xs).2 :=
  scanArray_append_outputs_take _ h0 xs ys

/-! ## The selective Mamba recurrence

Under the pure interpreter `Ops Id α`, `Mamba.run` is a stateful scan of `Mamba.step` with the
rates computed once, `exp(logA)` or the tensor passed as `rates`, so it inherits the scan laws:
chunks compose, every token emits one output, and appended tokens leave the outputs of the prefix
unchanged. The state carries the convolution history, so a continued chunk sees the same
newest-first tokens as one long run. Each law holds at every `Schedule`.
-/

section Selective

open Ops

variable {α : Type} [Storage α] [Context α]
variable {inputWidth innerWidth stateWidth outputWidth kernelWidth : Nat}

/-- An empty chunk returns the state unchanged and emits nothing, under any interpreter. -/
@[simp] theorem Mamba.run_empty {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (parameters : Parameters (Ref (m := m) (α := α))
      inputWidth innerWidth stateWidth outputWidth kernelWidth)
    (state : State (Ref (m := m) (α := α)) innerWidth stateWidth) (schedule : Schedule := {})
    (rates : Option (Ref (m := m) (α := α) [innerWidth, stateWidth]) := none) :
    run parameters state #[] schedule rates = pure (state, #[]) :=
  rfl

/-- Under the pure interpreter, `run` is the scan of `step` at `schedule`, with the rates `rates`
or else `exp(logA)`. -/
theorem Mamba.run_eq_scanArray
    (parameters : Parameters (Ref (m := Id) (α := α))
      inputWidth innerWidth stateWidth outputWidth kernelWidth)
    (state : State (Ref (m := Id) (α := α)) innerWidth stateWidth)
    (xs : Array (Ref (m := Id) (α := α) [inputWidth])) (schedule : Schedule := {})
    (rates : Option (Ref (m := Id) (α := α) [innerWidth, stateWidth]) := none) :
    run (m := Id) parameters state xs schedule rates =
      StateSpace.scanArray (fun state x => step (m := Id) parameters state x schedule
        (some (rates.getD (Id.run (Ops.apply (m := Id) (α := α) .exp (parameters.logA, ())))))
        ) state xs := by
  unfold run
  split
  · next h =>
    obtain rfl := Array.isEmpty_iff.mp h
    rfl
  · cases rates <;> rfl

/-- Under the pure interpreter, `run` emits one output per token. -/
@[simp] theorem Mamba.run_outputs_size
    (parameters : Parameters (Ref (m := Id) (α := α))
      inputWidth innerWidth stateWidth outputWidth kernelWidth)
    (state : State (Ref (m := Id) (α := α)) innerWidth stateWidth)
    (xs : Array (Ref (m := Id) (α := α) [inputWidth])) (schedule : Schedule := {})
    (rates : Option (Ref (m := Id) (α := α) [innerWidth, stateWidth]) := none) :
    (run (m := Id) parameters state xs schedule rates).2.size = xs.size := by
  rw [run_eq_scanArray _ _ _ schedule rates]
  exact StateSpace.scanArray_outputs_size _ state xs

/-- Under the pure interpreter, running `xs ++ ys` is running `xs`, then `ys` from the state, hidden
state and convolution history, that `xs` reached. -/
theorem Mamba.run_append
    (parameters : Parameters (Ref (m := Id) (α := α))
      inputWidth innerWidth stateWidth outputWidth kernelWidth)
    (state : State (Ref (m := Id) (α := α)) innerWidth stateWidth)
    (xs ys : Array (Ref (m := Id) (α := α) [inputWidth])) (schedule : Schedule := {})
    (rates : Option (Ref (m := Id) (α := α) [innerWidth, stateWidth]) := none) :
    run (m := Id) parameters state (xs ++ ys) schedule rates =
      let first := run (m := Id) parameters state xs schedule rates
      let second := run (m := Id) parameters first.1 ys schedule rates
      (second.1, first.2 ++ second.2) := by
  simp only [run_eq_scanArray _ _ _ schedule rates]
  exact StateSpace.scanArray_append _ state xs ys

/--
Selective Mamba prefix causality.

Under the pure interpreter, appending future tokens `ys` to `xs` cannot change the outputs for
`xs`, from any hidden state and convolution history, at every schedule and rate tensor. From the
empty history `⟨h0, #[]⟩` it is the causality of a fresh sequence.
-/
theorem Mamba.run_causal
    (parameters : Parameters (Ref (m := Id) (α := α))
      inputWidth innerWidth stateWidth outputWidth kernelWidth)
    (state : State (Ref (m := Id) (α := α)) innerWidth stateWidth)
    (xs ys : Array (Ref (m := Id) (α := α) [inputWidth])) (schedule : Schedule := {})
    (rates : Option (Ref (m := Id) (α := α) [innerWidth, stateWidth]) := none) :
    (run (m := Id) parameters state (xs ++ ys) schedule rates).2.take xs.size =
      (run (m := Id) parameters state xs schedule rates).2 := by
  simp only [run_eq_scanArray _ _ _ schedule rates]
  exact scanArray_append_outputs_take _ state xs ys

end Selective

end TorchLean
