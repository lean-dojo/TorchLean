/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.LibTorch.TreeSum
public import TorchLean.Verify.Reveal.Binary

/-!
# Revealing a tree sum in Lean

An example of `TorchLean.Reveal.Binary.reveal_fold` at a fold of a library: the schedule of
`TorchLean.Verify.LibTorch.TreeSum`. Revealing `reduceSumTree` over `n` entries gives the canonical
tree of `(sumOrder n).tree n` with its padding leaves pruned (`reveal_reduceSumTree`). The padding
leaves are the `+0` that the partial sums of the schedule start from; a probe cannot see them,
since adding `+0` changes no probe sum.

So a native sum that agrees with `reduceSumTree` on the probes reveals this tree.
`TorchLeanTest/CUDA/ReduceTree.lean` reveals a native binary32 sum and compares its tree with it.
The comparison is a measurement of the native sum on the probes, not a proof about the native sum
on other inputs.

To do the same for your own fold in Lean, prove that it is `ReduceOrder.fold` of the rounded
addition in some order, from a finite zero, as `reduceSumTree_eq_fold` does here, and apply
`Binary.reveal_fold` at that order.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)
open TorchLean.Tensor (ReduceOrder)

namespace TorchLeanExamples.Reveal.Sum

open TorchLean TorchLean.LibTorch

open FloatLib.Floats.Formats.BinaryInterchange

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- The schedule over a list of `n` values read as entries `0, …, n - 1` is `sumOrder n`. -/
private theorem fold_ofFn {β : Type*} {n : Nat} (step : β → β → β) (start : β) (x : Fin n → β) :
    (sumOrder (List.ofFn x).length).fold (List.ofFn x).length step start ((List.ofFn x)[·]) =
      (sumOrder n).fold n step start x := by
  have key : ∀ (xs : List β) (h : xs.length = n),
      (sumOrder xs.length).fold xs.length step start (xs[·]) =
        (sumOrder n).fold n step start fun i => xs[i.val]'(h ▸ i.isLt) := by
    intro xs h
    subst h
    rfl
  rw [key _ List.length_ofFn]
  congr 1
  funext i
  simp

/-- **The revealed tree of the deterministic CUDA sum.** In a format where `probe e u chunk` fits,
revealing `reduceSumTree` over `n` entries gives the canonical tree of `(sumOrder n).tree n`
without its padding leaves. -/
theorem reveal_reduceSumTree {m : Type → Type} [Monad m] [LawfulMonad m]
    [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add] {e u : ℤ} {chunk : Nat}
    (h : Reveal.Binary.Fits format e u chunk) (n : Nat) :
    Reveal.reveal ((Reveal.Binary.probe e u chunk).labels (m := m)
        fun xs => pure (xs.map fun x : Fin n → Value =>
          reduceSumTree (format := format) (plan := plan) (code := code) (List.ofFn x)))
        (List.finRange n) =
      pure ((ReduceOrder.prune id ((sumOrder n).tree n)).map fun t => (Reveal.canon t, [])) := by
  have hx : ∀ x : Fin n → Value,
      reduceSumTree (format := format) (plan := plan) (code := code) (List.ofFn x) =
        (sumOrder n).fold n (· + ·) ExecFloat.Binary.zero x := by
    intro x
    rw [reduceSumTree_eq_fold, fold_ofFn]
  have hfin : ExecFloat.Binary.isFinite (ExecFloat.Binary.zero : Value) = true := by
    unfold ExecFloat.Binary.isFinite ExecFloat.Binary.zero
    rw [ExecFloat.Binary.toModel_ofModel]
    exact Model.isFinite_eq_true_of_isZero_eq_true _ (Model.isZero_zero format false)
  simp only [hx]
  exact Reveal.Binary.reveal_fold h hfin (by simp [ExecFloat.Binary.zero]) (sumOrder n) n

end TorchLeanExamples.Reveal.Sum
