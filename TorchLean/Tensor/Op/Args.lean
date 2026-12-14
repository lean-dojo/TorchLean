/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Port
public import TorchLean.Tensor.Arithmetic

/-!
# The arguments of a registered operator in a model

A model runs a registered operator (`TorchLean.Op`) through an interpreter's references and data
(`TorchLean.Ops.apply`), with one argument per input port. A value or detached port
takes a reference, and an index, Boolean or integer port takes data. A frozen port takes either
fixed data or a recorded reference whose value receives no gradient (`Frozen`).
`Ref` and `Data` are the interpreter's reference and data types. A list of ports takes its
arguments as nested pairs ending in `Unit`, as in `Values`. Every interpreter takes its arguments in
this family (`Port.Args`), with its own frozen arguments and data. `Port.FrozenArg` is "a recorded
reference or fixed data": a model's call and the typed graph take it at a frozen port, and the CPU
and CUDA tapes and a session take it at every frozen, index, Boolean and integer port, so a
comparison's Boolean output recorded at a tape position can be the mask of a later operator
(`TorchLean.Tape.Args`). An interpreter returns the outputs of an operator in the family
`Port.Outs`: a reference for a value output and data for an index, Boolean or integer output, which
on the tapes and in a session is again a `Port.FrozenArg` (`TorchLean.Tape.Outs`).
-/

@[expose] public section

namespace TorchLean

/-- A recorded reference whose value is read without a gradient, or fixed data: the argument of a
frozen port, and on the tapes and in a session the argument and output of an index, Boolean or
integer port too. -/
inductive Port.FrozenArg (Ref Data : Shape → Type) (s : Shape) where
  /-- Fixed data. -/
  | data (x : Data s)
  /-- A recorded reference, read without a gradient. -/
  | ref (x : Ref s)

/-- The arguments of a list of ports over the references `Ref`, the frozen arguments `Frozen` and
the data `Data` of an interpreter, as nested pairs ending in `Unit`: a reference for a value or
detached port, `Frozen` for a frozen port, data for an index, Boolean or integer port. A model's
call takes `Frozen := Port.FrozenArg Ref (Data α)`. -/
abbrev Port.Args (Ref Frozen : Shape → Type) (ps : List Port)
    (Data : (β : Type) → [Storage β] → Shape → Type := fun β _ s => Tensor β s) : Type :=
  List.TProd (Port.Slot Ref Frozen Ref Data) ps

/-- The outputs of a list of ports over the references `Ref` and the data `Data` of an interpreter,
as nested pairs ending in `Unit`: a reference for a value port, data for an index, Boolean or
integer port, and `Unit` for a frozen or detached port, which no operator of the table outputs. The
CPU and CUDA tapes return the node id of a value output, and a session a reference to the node. -/
abbrev Port.Outs (Ref : Shape → Type) (ps : List Port)
    (Data : (β : Type) → [Storage β] → Shape → Type := fun β _ s => Tensor β s) : Type :=
  List.TProd (Port.Slot Ref (fun _ => Unit) (fun _ => Unit) Data) ps

/-- The outputs `xs` with `f` applied to the reference of each value output and `g` to the data of
each index, Boolean or integer output. -/
def Port.Outs.map {Ref Ref' : Shape → Type} {Data Data' : (β : Type) → [Storage β] → Shape → Type}
    (f : ∀ {s}, Ref s → Ref' s) (g : ∀ {β : Type} [Storage β] {s}, Data β s → Data' β s)
    (ps : List Port) (xs : Port.Outs Ref ps Data) : Port.Outs Ref' ps Data' :=
  List.TProd.map (Port.Slot.map (value' := Ref') (frozen' := fun _ => Unit)
    (detached' := fun _ => Unit) (data' := Data') f (fun _ => ()) (fun _ => ()) g) ps xs

/-- The fixed data or reference `x` with `f` applied to the reference. -/
def Port.FrozenArg.mapRef {Ref Ref' Data : Shape → Type} {s : Shape} (f : Ref s → Ref' s) :
    Port.FrozenArg Ref Data s → Port.FrozenArg Ref' Data s
  | .data x => .data x
  | .ref x => .ref (f x)

/-- The reference of `x` under `f`, `none` for fixed data. -/
def Port.FrozenArg.ref? {Ref Data : Shape → Type} {s : Shape} {κ : Type} (f : Ref s → κ) :
    Port.FrozenArg Ref Data s → Option κ
  | .data _ => none
  | .ref x => some (f x)

namespace List.TProd

/-- A tuple lists one entry per component. -/
@[simp] theorem length_toList {ι κ : Type*} {β : ι → Type*} (f : ∀ i, β i → κ) :
    (l : List ι) → (xs : List.TProd β l) → (toList f l xs).length = l.length
  | [], _ => rfl
  | _ :: l, xs => congrArg (· + 1) (length_toList f l xs.2)

end List.TProd

/-- The reference of a value or detached argument under `f`, and `none` at the other ports. -/
def Port.Slot.ref? {Ref Frozen : Shape → Type} {Data : (β : Type) → [Storage β] → Shape → Type}
    {κ : Type} (f : ∀ {s}, Ref s → κ) : (p : Port) → Port.Slot Ref Frozen Ref Data p → Option κ
  | ⟨.value, _⟩, x => some (f x)
  | ⟨.frozen, _⟩, _ => none
  | ⟨.detached, _⟩, x => some (f x)
  | ⟨.index _, _⟩, _ => none
  | ⟨.bool, _⟩, _ => none
  | ⟨.integer _ _, _⟩, _ => none

namespace Port.Args

variable {Ref Frozen : Shape → Type} {Data : (β : Type) → [Storage β] → Shape → Type}

/-- The references of the value and detached arguments under `f`, and `none` at the other ports,
one entry per port. -/
def refs {κ : Type} (f : ∀ {s}, Ref s → κ) (ps : List Port) (args : Port.Args Ref Frozen ps Data) :
    List (Option κ) :=
  List.TProd.toList (Port.Slot.ref? f) ps args

@[simp] theorem refs_nil {κ : Type} (f : ∀ {s}, Ref s → κ) (args : Port.Args Ref Frozen [] Data) :
    refs f [] args = [] :=
  rfl

@[simp] theorem refs_cons {κ : Type} (f : ∀ {s}, Ref s → κ) (p : Port) (ps : List Port)
    (args : Port.Args Ref Frozen (p :: ps) Data) :
    refs f (p :: ps) args = Port.Slot.ref? f p args.1 :: refs f ps args.2 :=
  rfl

/-- Port arguments over tensors, read as the values of the ports. A frozen port, whether it holds
fixed data or a reference, and a detached port give their tensors detached (`Tensor.detach`), as
`TypedGraph.GraphM.ResolvedArgs.read` reads them: over dual scalars they carry no tangent, as the
registered forward-mode and reverse rules give them none. Over a scalar that detaches nothing
(`Algebraic.detach?` is `none`) every port gives its tensor as it is. -/
def values {α : Type} [Storage α] [Context α] (ps : List Port)
    (args : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ps) :
    Port.Values α ps :=
  List.TProd.map (Port.Slot.map (fun x => x)
    (fun | .data x => Tensor.detach x | .ref x => Tensor.detach x) (fun x => Tensor.detach x)
    (fun x => x)) ps args

end Port.Args

end TorchLean
