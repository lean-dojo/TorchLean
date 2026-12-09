/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Shape

/-!
# Optimizer Checkpoint Schemas

An optimizer checkpoint is meaningful only for the parameter layout that produced it. A
`Schema` records that layout: the parameter shapes in module order, their trainability
flags and the slots that share storage. A checkpoint of device optimizer state holds its schema
as words (`Session.OptimizerState.schemaWords`), compared with the destination's before any
state is installed.
-/

@[expose] public section

open TorchLean.Shape (size)

namespace TorchLean.Checkpoint

/-- Ordered parameter metadata shared by backend-owned optimizer checkpoints. -/
structure Schema where
  /-- Parameter shapes in module order. -/
  shapes : Array Shape
  /-- Whether each corresponding parameter is trainable. -/
  requiresGrad : Array Bool
  /--
  First trainable slot sharing each parameter's storage, with `none` at frozen slots.

  An absent map describes independent parameters. A present map keeps the original slot numbers:
  `[p, p, q]` has representatives `[0, 0, 2]`, so its moment entries have keys `0` and `2`. The
  trainer builds this map from storage identity.
  -/
  representatives : Option (Array (Option Nat)) := none

namespace Schema

/-- Optimizer slot for a trainable parameter, or `none` for a frozen or invalid slot. -/
def representative? (schema : Schema) (index : Nat) : Option Nat :=
  match schema.representatives with
  | none => if schema.requiresGrad[index]? == some true then some index else none
  | some representatives => (representatives[index]?).getD none

/--
Check the ordered metadata and the storage-sharing map, when there is one.

Every array has one entry per parameter. A slot has no representative exactly when it is frozen,
and a representative is trainable, has the same shape, comes at or before its aliases and
represents itself. Together these conditions exclude cycles and chains, and keep frozen slots out
of optimizer history.
-/
def isWellFormed (schema : Schema) : Bool := Id.run do
  unless schema.shapes.size == schema.requiresGrad.size do return false
  if let some representatives := schema.representatives then
    unless representatives.size == schema.shapes.size do return false
  for index in [0:schema.shapes.size] do
    match schema.representative? index with
    | none =>
        if schema.requiresGrad[index]? != some false then return false
    | some representative =>
        unless schema.requiresGrad[index]? == some true &&
            representative ≤ index &&
            schema.requiresGrad[representative]? == some true &&
            schema.shapes[representative]? == schema.shapes[index]? &&
            schema.representative? representative == some representative do
          return false
  return true

/-- Whether the slot `index` is its own representative and so owns a moment entry. -/
def isRepresentative (schema : Schema) (index : Nat) : Bool :=
  schema.representative? index == some index

/-- Number of distinct moment entries required by this layout. -/
def optimizerStateCount (schema : Schema) : Nat :=
  (List.range schema.shapes.size).countP schema.isRepresentative

end Schema
end TorchLean.Checkpoint
