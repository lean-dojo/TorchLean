/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session.Lifecycle
public import TorchLean.NN.Session.Parameters

/-!
# Shared Parameter Gradients

Each `use` records the value observed at that call. Optimizers combine the cotangents of leaves
whose parameter storage is shared, then update that storage once. Grouping at the optimizer keeps a
fresh read after a parameter change independent of the snapshots already on the tape.
-/

@[expose] public section

namespace TorchLean.Session

/-- The parameter leaves that share one storage, in recording order, with the first leaf retained
as the optimizer key. -/
structure ParameterStorage (α : Type) [Storage α] where
  /-- Leaf id of the first registration, the optimizer key of the storage. -/
  id : Nat
  /-- The parameter registered at `id`. -/
  parameter : SomeParam α
  /-- Leaf ids of all registrations of the storage, in recording order. -/
  leaves : Array Nat

/-- Collect the trainable registrations by storage identity without touching tensor data.

Eager updates, generic optimizers and checkpoint schemas use the same storage-identity index,
`Param.Cells.canonicalIndices`. A storage with one leaf borrows its gradient unchanged, and only a
parameter that is actually shared needs gradient addition. The first leaf is the optimizer key, so
parameter slots keep their order.
-/
def groupByStorage {α : Type} [Storage α]
    (parameters : Std.HashMap Nat (SomeParam α)) :
    IO (Array (ParameterStorage α)) := do
  let ordered := ((parameters.toList.filter fun entry => entry.2.requiresGrad).mergeSort
    (fun left right => left.1 ≤ right.1)).toArray
  let slots ← Param.Cells.canonicalIndices (ordered.map fun (_, parameter) => some parameter.cells)
  let mut groups : Array (ParameterStorage α) := #[]
  let mut groupBySlot : Array Nat := Array.emptyWithCapacity ordered.size
  for index in [:ordered.size] do
    let some (id, parameter) := ordered[index]?
      | throw <| IO.userError "torch: parameter registration index out of bounds"
    let some slot := slots[index]?
      | throw <| IO.userError "torch: canonical parameter slot missing"
    match slot with
    | some canonical =>
        if canonical < index then
          let some groupIndex := groupBySlot[canonical]?
            | throw <| IO.userError "torch: parameter storage index out of bounds"
          groups := groups.modify groupIndex fun group =>
            { group with leaves := group.leaves.push id }
          groupBySlot := groupBySlot.push groupIndex
        else if canonical == index then
          groupBySlot := groupBySlot.push groups.size
          groups := groups.push { id, parameter, leaves := #[id] }
        else
          throw <| IO.userError "torch: invalid canonical parameter slot"
    | none =>
        groupBySlot := groupBySlot.push groups.size
        groups := groups.push { id, parameter, leaves := #[id] }
  pure groups

/-- The storages of the current eager recording, by the shared storage-identity contract. -/
def parameterStorages {α : Type} [Storage α] (session : Session α) :
    IO (Array (ParameterStorage α)) := do
  groupByStorage (← session.paramsByLeaf.get)

end TorchLean.Session

namespace TorchLean.Param.Cells

/-- The parameter of a storage, for the parameter synchronization helpers. -/
def toParam {α : Type} [Storage α] (storage : Param.Cells α) : Param α storage.shape :=
  { residency := storage.residency }

end TorchLean.Param.Cells

namespace TorchLean.Session

/-- Read the current parameter value that a CUDA update starts from.

Cotangents belong to the recorded computation, but an optimizer changes the current parameter
storage, which differs from every leaf snapshot if the parameter changed after its last `use`. The
storage's current device value is shared here (`Param.getCUDAValue`), uploaded only when the
device holds none.
-/
def ParameterStorage.cudaValue {α : Type} [Storage α] [TensorTransfer α]
    (group : ParameterStorage α) : IO LibTorch.SomeBuffer :=
  Param.getCUDAValue group.parameter.param

/-- Borrow a singleton CUDA gradient or own the temporary sum of shared-leaf cotangents.

The input map is borrowed throughout. Intermediate sums and the final sum are released on success
and on failure, so the optimizer action must not retain that temporary gradient.
-/
def withCUDAStorageGradient {α β : Type} [Storage α]
    (group : ParameterStorage α) (gradients : LibTorch.Tape.SparseGradMap)
    (action : LibTorch.SomeBuffer → IO β) : IO β := do
  let first ← match gradients.get? group.id with
    | some gradient => pure gradient
    | none => throw <| IO.userError "torch: missing CUDA gradient during grouped update"
  if group.leaves.size == 1 then
    action first
  else
    let owned ← IO.mkRef (none : Option LibTorch.SomeBuffer)
    try
      let mut total := first
      for id in group.leaves.toList.drop 1 do
        let gradient ← match gradients.get? id with
          | some gradient => pure gradient
          | none => throw <| IO.userError "torch: missing shared CUDA gradient"
        let next ← IO.ofExcept <| LibTorch.SomeBuffer.add total gradient
        let previous ← owned.swap (some next)
        if let some previous := previous then
          LibTorch.SomeBuffer.release previous
        discard <| IO.ofExcept <| (LibTorch.SomeBuffer.validate next).mapError
          (s!"torch: shared parameter gradient sum: " ++ ·)
        total := next
      action total
    finally
      if let some value ← owned.get then
        LibTorch.SomeBuffer.release value

end TorchLean.Session
