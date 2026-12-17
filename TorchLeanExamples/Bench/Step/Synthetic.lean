/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Data.Dataset

/-!
# Synthetic minibatches of the step benchmarks

Every framework of a comparison builds the same minibatch from the same integer hash, so all of them
see identical inputs and labels: entry `i` of stream `k` is SplitMix64 of
`i + k * 0x9E3779B97F4A7C15` (wrapping), and its top 24 bits give a uniform value in `[0, 1)` that
binary32 holds exactly. A NumPy twin computes the same values in a few lines; the PyTorch and JAX
twins of the comparisons read them that way.
-/

@[expose] public section

open TorchLean

namespace TorchLeanExamples.Bench.Step.Synthetic

/-- The SplitMix64 finalizer. -/
def mix (z : UInt64) : UInt64 :=
  let z := (z ^^^ (z >>> 30)) * 0xBF58476D1CE4E5B9
  let z := (z ^^^ (z >>> 27)) * 0x94D049BB133111EB
  z ^^^ (z >>> 31)

/-- The top 24 bits of entry `index` of stream `stream`. -/
def draw (stream index : Nat) : Nat :=
  (mix (index.toUInt64 + stream.toUInt64 * 0x9E3779B97F4A7C15) >>> 40).toNat

/-- Entry `index` of stream `stream`, uniform in `[0, 1)`. -/
def uniform (stream index : Nat) : Float :=
  (draw stream index).toFloat / 16777216.0

/-- A tensor of stream `stream`, uniform in `[0, 1)`, in row-major order. -/
def unitTensor (stream : Nat) {s : Shape} : Tensor Float s :=
  Tensor.ofFlatFn fun i => uniform stream i.val

/-- A tensor of stream `stream`, uniform in `[-1, 1)`, in row-major order. -/
def symmetricTensor (stream : Nat) {s : Shape} : Tensor Float s :=
  Tensor.ofFlatFn fun i => 2.0 * uniform stream i.val - 1.0

/-- The tensor of class indices `label i % classes` at every row-major entry `i`. -/
def labelTensor (classes : Nat) (h : 0 < classes) (label : Nat → Nat) {s : Shape} :
    Tensor (Fin classes) s :=
  Tensor.ofFlatFn fun i => ⟨label i.val % classes, Nat.mod_lt _ h⟩

/-- The one-hot rows of `labelTensor classes h label`: a tensor of shape `s ++ [classes]` whose
entry `i` is one exactly when `i % classes` is the class of row `i / classes`. -/
def oneHotTensor (classes : Nat) (label : Nat → Nat) {s : Shape} : Tensor Float s :=
  Tensor.ofFlatFn fun i =>
    if label (i.val / classes) % classes == i.val % classes then 1.0 else 0.0

/-- The labels of the classifiers: entry `p` of stream 2. -/
def classLabel (p : Nat) : Nat :=
  draw 2 p

/-- Token `p` of the language-model batch, at row-major position `p = b * sequence + t`: entry `p`
of stream 3. -/
def token (p : Nat) : Nat :=
  draw 3 p

/-- The next-token label of position `p = b * sequence + t` of the language-model batch: the token
at `p + 1` inside the row, and for the last position of row `b` entry `b` of stream 4. -/
def nextToken (sequence p : Nat) : Nat :=
  if (p + 1) % sequence == 0 then draw 4 (p / sequence) else token (p + 1)

/-- The dataset of the one sample `sample`, the whole minibatch of a model that owns its batch
axis. -/
def single {σ τ : Shape} {classes indices : Option Nat}
    (sample : Sample.Supervised (Sample.Entry Float indices) σ τ (Sample.Entry Float classes)) :
    TorchLean.Data.Dataset σ τ classes indices :=
  .float (pure (TorchLean.Data.SampleStream.mk 1 fun _ => sample))

end TorchLeanExamples.Bench.Step.Synthetic
