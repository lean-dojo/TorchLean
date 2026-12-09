/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Check.ParseShape
public import TorchLean.Tensor.Native.Construction
public import TorchLean.Tensor.Einops.Lowering.Einsum
public import TorchLean.Tensor.Einops.Lowering.Pack
public import TorchLean.Tensor.Einops.Lowering.Reduce
public import TorchLean.Tensor.Einops.Lowering.TransformFusion

/-!
# The lowering table of `einops` and `einops?`

Each entry names a lowering, the number of its arguments, the positions of its runtime tensor
inputs, its `einops?` family, its denotation and its correctness theorem. `einops?` reads the
table to find, classify and report applications. `einops` reads it to recognize and rewrite them.
-/

public meta section

namespace TorchLean.Einops

open Lean

/-- A lowering that `einops` and `einops?` recognize, or the `parse_shape` metadata check. -/
structure LoweringEntry where
  /-- The lowering constant. -/
  head : Name
  /-- The number of arguments of a complete application, implicit ones included. -/
  arity : Nat
  /-- The positions of the runtime tensor inputs among those arguments. -/
  tensorArguments : Array Nat
  /-- The family that `einops?` reports, absent outside the reported families. -/
  family? : Option String := none
  /-- The semantics that `correctness` identifies the lowering with. -/
  denotation : Name := .anonymous
  /-- Further semantic constants whose presence in a target shows the family. -/
  stages : Array Name := #[]
  /-- The correctness theorem of the lowering, anonymous for the metadata check. -/
  correctness : Name := .anonymous
  /-- Correctness theorems for one final checked operation, keyed by its report label. -/
  operationCorrectness : List (String × Name) := []

namespace LoweringEntry

/-- Whether an expression applies the lowering to exactly `arity` arguments. -/
def isApp (entry : LoweringEntry) (expression : Expr) : Bool :=
  expression.isAppOfArity entry.head entry.arity

end LoweringEntry

namespace Report

/-- A declaration name as reports print it, relative to `TorchLean.Einops`. -/
def relativeName (name : Name) : String :=
  (name.replacePrefix `TorchLean.Einops .anonymous).toString

end Report

namespace LoweringEntry

/-- The fused shape transformation, one source read per output entry. -/
def transformFused : LoweringEntry where
  head := ``Lowering.transformFused
  arity := 10
  tensorArguments := #[9]
  correctness := ``Lowering.transformFused_eq_pull
  operationCorrectness := [
    ("rearrange", ``Lowering.transformFused_eq_rearrange),
    ("expand", ``Lowering.transformFused_eq_expand)]

/-- The rearrange lowering. -/
def rearrange : LoweringEntry where
  head := ``Lowering.rearrange
  arity := 4
  tensorArguments := #[3]
  family? := some "rearrange"
  denotation := ``Semantics.denoteRearrange
  correctness := ``Lowering.rearrange_eq_denoteRearrange

/-- The expand lowering. -/
def expand : LoweringEntry where
  head := ``Lowering.expand
  arity := 4
  tensorArguments := #[3]
  family? := some "expand"
  denotation := ``Semantics.denoteExpand
  correctness := ``Lowering.expand_eq_denoteExpand

/-- The reduction lowering through an ordered fold with a finalizer. -/
def reduceFold : LoweringEntry where
  head := ``Lowering.reduceFold
  arity := 12
  tensorArguments := #[9]
  family? := some "reduction"
  denotation := ``Semantics.denoteOrderedReduce
  correctness := ``Lowering.reduceFold_eq_denoteOrderedReduce

/-- The reduction lowering through an ordered fold from the first value of each fiber. -/
def reduceNonemptyFold : LoweringEntry where
  head := ``Lowering.reduceNonemptyFold
  arity := 8
  tensorArguments := #[5]
  family? := some "reduction"
  denotation := ``Semantics.denoteOrderedReduceNonempty
  correctness := ``Lowering.reduceNonemptyFold_eq_denoteOrderedReduceNonempty

/-- The reduction lowering through an aggregate of each fiber. -/
def reduce : LoweringEntry where
  head := ``Lowering.reduce
  arity := 9
  tensorArguments := #[6]
  family? := some "reduction"
  denotation := ``Semantics.denoteReduce
  correctness := ``Lowering.reduce_eq_denoteReduce

/-- The reduction lowering through an aggregate of each nonempty fiber. -/
def reduceNonempty : LoweringEntry where
  head := ``Lowering.reduceNonempty
  arity := 10
  tensorArguments := #[7]
  family? := some "reduction"
  denotation := ``Semantics.denoteReduceNonempty
  correctness := ``Lowering.reduceNonempty_eq_denoteReduceNonempty

/-- The einsum lowering through a generated kernel. -/
def einsumKernel : LoweringEntry where
  head := ``Lowering.einsumKernel
  arity := 12
  tensorArguments := #[7]
  family? := some "einsum"
  denotation := ``Semantics.denoteEinsum
  stages := #[``Semantics.einsumProduct]
  correctness := ``Lowering.einsumKernel_eq_denoteEinsum

/-- The fused einsum lowering, its reduction order last. Its correctness theorem and its report are
those of the left fold, the order the `einsum` elaborator writes; the report reads no other
order. -/
def einsum : LoweringEntry where
  head := ``Lowering.einsum
  arity := 9
  tensorArguments := #[7]
  family? := some "einsum"
  denotation := ``Semantics.denoteEinsum
  correctness := ``Lowering.einsum_eq_denoteEinsum

/-- The pack lowering. -/
def pack : LoweringEntry where
  head := ``Lowering.pack
  arity := 4
  tensorArguments := #[3]
  family? := some "pack/unpack"
  denotation := ``Semantics.denotePack
  correctness := ``Lowering.pack_eq_denotePack

/-- The unpack lowering. -/
def unpack : LoweringEntry where
  head := ``Lowering.unpack
  arity := 4
  tensorArguments := #[3]
  family? := some "pack/unpack"
  denotation := ``Semantics.denoteUnpack
  correctness := ``Lowering.unpack_eq_denoteUnpack

/-- The `parse_shape` metadata check, which has no tensor input. -/
def parseShape : LoweringEntry where
  head := ``ParseShape.check
  arity := 2
  tensorArguments := #[]

/-- The native kernel wrapper around a reference program, which `einops?` looks through. -/
def nativeTensorKernel : LoweringEntry where
  head := ``Native.tensorKernel
  arity := 8
  tensorArguments := #[3]
  correctness := ``Native.tensorKernel_eq_reference

end LoweringEntry

/-- The applications that `einops?` reports, with each family contiguous and in report order. -/
def reportedLowerings : Array LoweringEntry := #[
  LoweringEntry.transformFused, LoweringEntry.rearrange, LoweringEntry.expand,
  LoweringEntry.reduceFold, LoweringEntry.reduceNonemptyFold, LoweringEntry.reduce,
  LoweringEntry.reduceNonempty, LoweringEntry.einsumKernel, LoweringEntry.einsum,
  LoweringEntry.pack, LoweringEntry.unpack, LoweringEntry.parseShape]

end TorchLean.Einops
