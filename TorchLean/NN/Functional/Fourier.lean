/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Program
public import TorchLean.Tensor.Layers.RealFFT
public import TorchLean.NN.Ops.Pure

/-!
# Differentiable real Fourier transforms

Real and imaginary coordinates sit in a final axis of length two, so models can use real FFTs
without changing the scalar type. Under `SpectralPath.automatic` the CPU tape and the pure and
graph interpreters run the registered `Op.rfft` and `Op.irfft` by their rule, `Tensor.rfft` and
`Tensor.irfft`, and eager CUDA execution runs cuFFT and its packed-real adjoint.
`SpectralPath.denseReference` records products with the specification matrices
`RealFFT.forwardMatrix` and `RealFFT.inverseMatrix` instead. `IR.record` records those products on
both paths. `rfft` passes `Op.rfft` the rows `[b, n]` and receives the bins `[b, n / 2 + 1, 2]`,
and `irfft` passes `Op.irfft` the bins `[b, n / 2 + 1, 2]` and receives the rows `[b, n]`. In both
the operand is rank two and its axis `1` already has the extent that the transform length `n`
expects, so the operator neither trims nor pads it, and the recorder lowers it to the product of
`Fourier.denseRFFT` or `Fourier.denseIRFFT`. At a CPU scalar the two paths give
the same values, because the rule sums in the order of the matrix product
(`Tensor.rfft_eq_reshape_matmul` and `Tensor.irfft_eq_matmul_reshape`, and at the pure interpreter
`Fourier.denseRFFT_eq_rfft` and `Fourier.denseIRFFT_eq_irfft`). On CUDA cuFFT and the dense matrix
product round differently. Both paths have JVP and VJP rules, so their higher derivatives are
available through dual scalars.
-/

@[expose] public section

open TorchLean.Shape (size size_append)

namespace TorchLean.nn.functional

open Ops

/-- Execution path of a Fourier transform. The choice changes neither normalization nor spectral
parameters. -/
inductive SpectralPath where
  /-- Run `Op.rfft` and `Op.irfft`. -/
  | automatic
  /-- Run the dense matrix products `Fourier.denseRFFT` and `Fourier.denseIRFFT`. -/
  | denseReference
  deriving BEq, DecidableEq, Repr

variable {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]

namespace Fourier

/--
Dense reference transform, a product with `RealFFT.forwardMatrix n`, which `nn.functional.rfft`
records under `SpectralPath.denseReference`.
-/
def denseRFFT {batch n : Nat} (x : Ref (m := m) (α := α) [batch, n]) :
    m (Ref (m := m) (α := α) [batch, n / 2 + 1, 2]) := do
  let basis ← Ops.const (m := m) (RealFFT.forwardMatrix (α := α) n)
  let packed : Ref (m := m) (α := α) [batch, (n / 2 + 1) * 2] ← Ops.apply
      (.matmul (batchA := []) (batchB := []) (batch := []) false false (fun h => nomatch h)
        (fun h => nomatch h) Shape.BroadcastTo.proof Shape.BroadcastTo.proof) (x, basis, ())
  Ops.apply (.reshape (by simp)) (packed, ())

/-- Dense normalized inverse, a product with `RealFFT.inverseMatrix n` for output length `n`. -/
def denseIRFFT {batch n : Nat} (x : Ref (m := m) (α := α) [batch, n / 2 + 1, 2]) :
    m (Ref (m := m) (α := α) [batch, n]) := do
  let packed ← Ops.apply
      (.reshape (t := [batch, (n / 2 + 1) * 2]) (by simp)) (x, ())
  let basis ← Ops.const (m := m) (RealFFT.inverseMatrix (α := α) n)
  Ops.apply
      (.matmul (batchA := []) (batchB := []) (batch := []) false false (fun h => nomatch h)
        (fun h => nomatch h) Shape.BroadcastTo.proof Shape.BroadcastTo.proof) (packed, basis, ())

/-- At the pure interpreter the dense transform is `Tensor.rfft` along the last axis. -/
theorem denseRFFT_eq_rfft {b n : Nat} (x : Tensor α [b, n]) :
    denseRFFT (m := Id) (α := α) x = Tensor.rfft x ⟨1, Nat.one_lt_two⟩ n := by
  have h (broadcast : Shape.CanBroadcastTo [] []) :
      Tensor.batchMatmul broadcast broadcast x (RealFFT.forwardMatrix n) =
        Tensor.matmul x (RealFFT.forwardMatrix n) := by
    simp only [Tensor.batchMatmul, Tensor.broadcast_self, Tensor.matmulCommonBatch_scalar]
  rw [Tensor.rfft_eq_reshape_matmul]
  exact congrArg (fun t => Tensor.reshape t [b, n / 2 + 1, 2] (by simp))
    (h Shape.BroadcastTo.proof)

/-- At the pure interpreter the dense inverse is `Tensor.irfft` along the last axis. -/
theorem denseIRFFT_eq_irfft {b n : Nat} (x : Tensor α [b, n / 2 + 1, 2]) :
    denseIRFFT (m := Id) (α := α) x =
      Tensor.irfft (s := [b, n / 2 + 1]) x ⟨1, Nat.one_lt_two⟩ n := by
  have h (broadcast : Shape.CanBroadcastTo [] []) (packed : Tensor α [b, (n / 2 + 1) * 2]) :
      Tensor.batchMatmul broadcast broadcast packed (RealFFT.inverseMatrix n) =
        Tensor.matmul packed (RealFFT.inverseMatrix n) := by
    simp only [Tensor.batchMatmul, Tensor.broadcast_self, Tensor.matmulCommonBatch_scalar]
  rw [Tensor.irfft_eq_matmul_reshape]
  exact h Shape.BroadcastTo.proof _

end Fourier

/--
Unnormalized real Fourier transform along the last axis, with every leading batch axis kept.

The last coordinate is `(real, imaginary)` and the phase convention is `exp(-2*pi*i*k*t/n)`, as in
`torch.fft.rfft`. The witness `0 < n` rules out the undefined length-zero transform, and an empty
batch is allowed. The result is differentiable on both paths.
-/
def rfft {batch : Shape} {n : Nat} (hn : 0 < n)
    (x : Ref (m := m) (α := α) (batch ++ [n])) (path : SpectralPath := .automatic) :
    m (Ref (m := m) (α := α) (batch ++ [n / 2 + 1, 2])) := do
  let rows ← Ops.apply
      (.reshape (t := [Shape.size batch, n]) (by simp [Shape.size_append])) (x, ())
  let packed : Ref (m := m) (α := α) [Shape.size batch, n / 2 + 1, 2] ← match path with
    | .automatic =>
      Ops.apply (.rfft (s := [Shape.size batch, n]) ⟨1, Nat.one_lt_two⟩ n hn) (rows, ())
    | .denseReference => Fourier.denseRFFT rows
  Ops.apply (.reshape (by simp [Shape.size_append])) (packed, ())

/--
Normalized inverse real transform with output length `n`, as `torch.fft.irfft` with `n`.

Interior bins are completed by conjugate symmetry. In exact real arithmetic the imaginary DC
coordinate and, for even `n`, the imaginary Nyquist coordinate contribute zero and have zero
derivatives. The rule `Tensor.irfft` and the dense path multiply them by zero, so a NaN or an
infinity there makes the output NaN. The length is a parameter because lengths such as four and
five store the same number of bins.
-/
def irfft {batch : Shape} {n : Nat} (hn : 0 < n)
    (x : Ref (m := m) (α := α) (batch ++ [n / 2 + 1, 2]))
    (path : SpectralPath := .automatic) : m (Ref (m := m) (α := α) (batch ++ [n])) := do
  let rows ← Ops.apply
      (.reshape (t := [Shape.size batch, n / 2 + 1, 2]) (by simp [Shape.size_append]))
      (x, ())
  let values : Ref (m := m) (α := α) [Shape.size batch, n] ← match path with
    | .automatic =>
      Ops.apply (.irfft (s := [Shape.size batch, n / 2 + 1]) ⟨1, Nat.one_lt_two⟩ n hn) (rows, ())
    | .denseReference => Fourier.denseIRFFT rows
  Ops.apply (.reshape (by simp [Shape.size_append])) (values, ())

end TorchLean.nn.functional
