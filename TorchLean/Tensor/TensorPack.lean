/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Arithmetic
public import TorchLean.Tensor.Pack

/-!
# Tensor packs

`TorchLean.TensorPack α shapes` is `Pack (fun s => Tensor α s) shapes`: one tensor for every
shape in `shapes`. Unlike a tensor, whose entries all have one element type and one rectangular
shape, a tensor pack may contain tensors of different ranks and extents, each with a statically
known shape. The `TensorPack` namespace holds the operations that need tensors: `fill`, `add`,
`stackLeading`, `bits` and printing. Lean prints a `Pack` operation on a tensor pack in prefix form,
as in `Pack.append xs ys`.

Tensor packs are the common representation for model parameters, gradients and typed graph
contexts. Ordinary supervised data uses the named `Sample.Supervised` record and becomes a pack only
at the graph-runtime boundary. This module holds the datatypes and their representation-independent
operations, so those layers do not depend on autograd proofs or a particular runtime.
-/

@[expose] public section

namespace TorchLean

/-- A pack holding one tensor for every shape in its shape list. -/
abbrev TensorPack (α : Type) [TorchLean.Storage α] : List Shape → Type :=
  Pack (fun s => TorchLean.Tensor α s)

/-- `words` followed by the binary64 bit representations of the entries of `x`, row-major. -/
def Tensor.bitsInto {s : Shape} (x : Tensor Float s) (words : Array UInt64) : Array UInt64 :=
  Tensor.foldl (fun words v => words.push v.toBits) words x

/-- The binary64 bit representations of the entries of `x`, row-major: two tensors have the same
entries word for word exactly when these arrays agree. -/
def Tensor.bits {s : Shape} (x : Tensor Float s) : Array UInt64 := x.bitsInto #[]

namespace TensorPack

variable {α : Type} [TorchLean.Storage α]

/-- Stack a family of packs, giving every parameter tensor the same leading axes. -/
def stackLeading (leading : Shape) :
    {shapes : List Shape} → (Fin leading.size → TensorPack α shapes) →
      TensorPack α (shapes.map (leading ++ ·))
  | [], _ => .nil
  | shape :: shapes, rows =>
      let first : Tensor α (Shape.dim leading.size shape) :=
        Tensor.stackLeading fun index => (rows index).head
      .cons (Tensor.reshape first (leading ++ shape) (Shape.size_append leading shape).symm)
        (stackLeading leading (shapes := shapes) fun index => (rows index).tail)

/-- Evaluate a family of packs in row-major order and stack every parameter tensor. -/
def stackLeadingM {m : Type → Type} [Monad m] (leading : Shape) {shapes : List Shape}
    (f : Fin leading.size → m (TensorPack α shapes)) :
    m (TensorPack α (shapes.map (leading ++ ·))) := do
  let rows ← Tensor.sequenceFinM f
  pure (stackLeading leading rows)

/-- Construct a tensor pack whose every entry contains `value`. -/
def fill (value : α) {ss : List Shape} : TensorPack α ss :=
  Pack.fill fun s => TorchLean.Tensor.full s value

/-- Print every tensor in a pack in state order, with its statically known shape. -/
instance [Repr α] {shapes : List Shape} : Repr (TensorPack α shapes) where
  reprPrec tensors _ :=
    let rec entries : {ss : List Shape} → TensorPack α ss → List Std.Format
      | [], .nil => []
      | shape :: _, .cons tensor rest =>
          (Std.Format.text (toString shape) ++ ":" ++ Std.Format.line ++ repr tensor) ::
            entries rest
    Std.Format.bracket "["
      (Std.Format.joinSep (entries tensors) ("," ++ Std.Format.line))
      "]"

/-- Add two tensor packs pointwise. -/
def add [Add α] {ss : List Shape}
    (xs ys : TensorPack α ss) : TensorPack α ss :=
  Pack.zipWith (· + ·) xs ys

/-- `words` followed by the binary64 bit representations of every entry of a `Float` pack, tensor
after tensor, row-major (`Tensor.bitsInto` of each). One walk down the pack, so the cost is linear
in the number of tensors and entries. -/
def bitsInto : {shapes : List Shape} → TensorPack Float shapes → Array UInt64 → Array UInt64
  | [], .nil, words => words
  | _ :: _, .cons x rest, words => bitsInto rest (x.bitsInto words)

/-- The binary64 bit representations of every entry of a `Float` pack, tensor after tensor,
row-major (`Tensor.bitsInto` of each): two runs left the same state exactly when these arrays
agree. -/
def bits {shapes : List Shape} (state : TensorPack Float shapes) : Array UInt64 :=
  bitsInto state #[]

/-- `bits` reads the tensors in pack order: it is the left fold of `Tensor.bitsInto` over the
positions of the pack. -/
theorem bits_eq_foldl {shapes : List Shape} (state : TensorPack Float shapes) :
    bits state =
      (List.finRange shapes.length).foldl (fun words i => (state.get i).bitsInto words) #[] := by
  suffices h : ∀ {ss : List Shape} (xs : TensorPack Float ss) (words : Array UInt64),
      bitsInto xs words =
        (List.finRange ss.length).foldl (fun words i => (xs.get i).bitsInto words) words from
    h state #[]
  intro ss xs
  induction xs with
  | nil => intro words; rfl
  | cons x rest ih =>
      intro words
      simp only [bitsInto, List.length_cons, List.finRange_succ, List.foldl_cons, List.foldl_map]
      exact ih _

end TensorPack
end TorchLean
