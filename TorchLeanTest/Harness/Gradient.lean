/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.TensorTransfer
public import TorchLean.Tensor.Constructors.Checked
public import TorchLean.Tensor.TensorPack
public import TorchLeanTest.Harness

/-!
# Tensor comparisons and central differences

`bump` perturbs one entry of a tensor and leaves every other entry unchanged (a `-0` stays `-0`),
for the finite differences of every check, and `packBits` lists the binary64 bit patterns of a
pack's entries.
`tensorOfArray` builds the tensor of a fixture from an array and rejects an array of the wrong size,
and `packOfFn` builds a pack from a function of the tensor and the entry. `assertTensorApprox` and
`assertPackApprox` compare `Float` tensors entry by entry (absolute tolerance `1e-3` unless given).
`checkPack` compares the tape gradient of a scalar function of a pack of tensors, for every
argument, with central differences of the function, one entry at a time. At step `h` the central
difference of a function whose third derivative is bounded by `M` is within `M h² / 6` of the
derivative, plus the rounding error of the two evaluations divided by `2 h`, about
`2⁻⁵³ |f| / h`.
-/

@[expose] public section

namespace TorchLeanTest
open TorchLean
namespace Harness.Gradient

/-- The flat entry `j` of `t` moved by `δ`, the others unchanged. -/
def bump {β : Type} [Storage β] [Add β] {s : Shape} (t : Tensor β s) (j : Nat) (δ : β) :
    Tensor β s :=
  Tensor.ofFlatFn fun i =>
    if i.val = j then Tensor.getFlat t i + δ else Tensor.getFlat t i

/-- The tensor of shape `s` with the row-major entries `entries`: an error unless there are
`Shape.size s` of them (`Tensor.ofArray?`), so that a fixture with an entry too few or too many is
rejected rather than padded or cut. -/
def tensorOfArray {β : Type} [Storage β] {s : Shape} (entries : Array β) :
    Except String (Tensor β s) :=
  match Tensor.ofArray? s entries with
  | some t => pure t
  | none => throw s!"{entries.size} entries for a tensor of shape {s}, which has {Shape.size s}"

/-- The pack on `ss` whose `k`-th tensor has the row-major entry `entry k i` at `i`, every tensor
filled by its own size. -/
def packOfFn {β : Type} [Storage β] (entry : Nat → Nat → β) : (ss : List Shape) → TensorPack β ss
  | [] => .nil
  | _ :: ss =>
      .cons (Tensor.ofFlatFn fun i => entry 0 i.val) (packOfFn (fun k => entry (k + 1)) ss)

/-- The binary64 bit patterns of every entry of a pack, each widened by
`TensorTransfer.readFloatTensor`, tensor after tensor, row-major (`TensorPack.bits` of the widened
values). -/
def packBits {α : Type} [Storage α] [TensorTransfer α] {ss : List Shape}
    (values : TensorPack α ss) : IO (Array UInt64) := do
  pure (TensorPack.bits (← Pack.mapM (fun x => TensorTransfer.readFloatTensor x) values))

/-- `Harness.assertFloatArrayApprox` on the row-major entries of `x` and `y`. -/
def assertTensorApprox {s : Shape} (msg : String) (x y : Tensor Float s) (tol : Float := 1e-3) :
    IO Unit :=
  Harness.assertFloatArrayApprox msg ⟨x.toArray⟩ ⟨y.toArray⟩ tol

/-- `assertTensorApprox` on each pair of tensors of two packs, naming each by its position counted
from `position`. -/
def assertPackApprox (label : String) (tol : Float) :
    {ss : List Shape} → TensorPack Float ss → TensorPack Float ss → (position : Nat) → IO Unit
  | [], .nil, .nil, _ => pure ()
  | _ :: _, .cons x xs, .cons y ys, position => do
      assertTensorApprox s!"{label}: argument {position}" x y tol
      assertPackApprox label tol xs ys (position + 1)

/-- Throw unless, for every entry of every tensor of `args`, the central difference at step `h` of
`f` along that entry is within `tol` of the same entry of `gradients`. Messages name each tensor by
its position counted from `position`. -/
def checkPack (label : String) (h tol : Float) :
    {ss : List Shape} → (TensorPack Float ss → Float) → TensorPack Float ss →
      TensorPack Float ss → (position : Nat) → IO Unit
  | [], _, .nil, .nil, _ => pure ()
  | s :: _, f, .cons x xs, .cons g gs, position => do
      let reported := g.toArray
      for j in [0:Shape.size s] do
        let difference :=
          (f (.cons (bump x j h) xs) - f (.cons (bump x j (-h)) xs)) / (2 * h)
        Harness.assertApprox s!"{label}: argument {position}, entry {j}" difference reported[j]!
          tol
      checkPack label h tol (fun rest => f (.cons x rest)) xs gs (position + 1)

end Harness.Gradient
end TorchLeanTest
