/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Data.Prod.TProd
public import TorchLean.Tensor.Datatype
public meta import Lean.Meta.Basic

/-!
# Ports of registered operators

A registered operator (`TorchLean.Op`) is indexed by the list of its input ports and the list of its
output ports. A port is an element kind and a shape: a tensor of the model's scalar, a frozen tensor
of the scalar that receives no gradient, a detached tensor of the scalar read from a recorded node
without a gradient, a tensor of indices, a tensor of Booleans, or a tensor of integer words. Index
and Boolean ports let an operator take an index tensor (`gather`, `scatter`) or a mask (`select`),
or return one (`sort`, `topk`, the comparisons), which a list of scalar tensor shapes cannot say. An
integer port holds words `BitVec width` of a signed or an unsigned type, for the operators on the
bits of integers (`bitwiseAnd`, the shifts, `bitcast`). `Port.irShape` is the shape of the integer
tensor that holds an index port's tuples, one component per entry, in the layout of the IR and the
operators `encodeIndex` and `decodeIndex`. `Port.IndexTuple.ofComponents` builds a tuple from its
components, failing at one outside its bound, and `Port.IndexTuple.components` lists them. The
scalar kind `Port.Kind.scalar` carries a role (`Port.Role`: value, frozen or detached), which no
other kind has, and `Port.Kind.isScalar` holds there.

`frozen` is the static role of an input that never receives a contribution: a scalar attribute of
the operator (an epsilon, a slope, clamp bounds), passed as data because the operator value does not
know the scalar type, or an input that the operator does not differentiate (the operands of a
comparison). A recorder accepts a value where a frozen input is expected. A rule's `jvp?` ignores
the tangent of a frozen input, while its forward evaluated at dual numbers propagates that tangent:
clamping `0` of tangent `0` below the frozen bound `1` of tangent `1` gives the tangent `1` there
and `0` by `jvp?`. `Op.Rule.DualTangent` compares the two at zero frozen tangents (`Port.dualize`).
`detached` is a value that the recorder reads from a recorded node and records as a parent, which
receives no contribution (the teacher of `distillLoss`, as PyTorch's `detach`). An input is active
when its port is a value port and its parent requires a gradient.

`Port.Carrier`, `Port.Tangent` and `Port.Grad` are built by `Port.Slot` from one family of types for
each scalar kind and one for the index, Boolean and integer kinds. Over a list of ports, `Values`,
`Tangents`, `Grads` and `Flags` are Mathlib's `List.TProd`, nested pairs ending in `Unit`, so the
values of `[p, q]` are `p.Carrier α × (q.Carrier α × Unit)` by definition. Tangents and cotangents
exist for value ports only, and a frozen, detached, index, Boolean or integer port has `Unit` there.
`Flags` holds one Boolean per input, the runtime `requiresGrad` of each parent, and `Grads` the
contributions a prepared pullback sends: `some` for an active value port, `none` for an inactive
one. `Port.Grads.mask` keeps the contributions of the inputs whose flag is set.

When the inputs of an operator are a mapped list `l.map g`, as for `Op.cat` and `Op.special`, the
inputs by position form a family over `Fin l.length`. `List.TProd.parts` reads a tuple of
`List.TProd` over `l.map g` as that family, `List.TProd.ofParts` builds the tuple from it, and
`List.TProd.parts_ofParts` says that the first undoes the second. The inputs of `Op.mulDivJet` are
a replicated list `List.replicate n p`, which is no mapped list at a variable `n`;
`List.TProd.replicateParts` and `List.TProd.ofReplicateParts` are the same pair over it, a family
over `Fin n`.
-/

@[expose] public section

namespace TorchLean

/-- The role of a port of the model's scalar: a value, the scalar held without a gradient, or the
scalar of a recorded node read without a gradient. Only the scalar has a role; an index, Boolean or
integer port has no gradient whatever it holds. -/
inductive Port.Role where
  /-- The model's scalar. -/
  | value
  /-- The model's scalar held without a gradient: an attribute such as an epsilon, a slope or a
  clamp bound, or an input that the operator does not differentiate. -/
  | frozen
  /-- The model's scalar read from a recorded node without a gradient: the node is a parent and
  receives no contribution. -/
  | detached
  deriving DecidableEq, Repr, Inhabited

/-- The element kind of a port: the model's scalar at a role, an index tuple with the given bounds,
a Boolean, or an integer word. The kind is semantic, independent of the buffer representation that
`TorchLean.LibTorch.DType` names. -/
inductive Port.Kind where
  /-- The model's scalar at `role`. -/
  | scalar (role : Port.Role)
  /-- A tuple of indices, one below each bound, as `IndexTuple bounds` (a single index for one
  bound). -/
  | index (bounds : List Nat)
  /-- A Boolean. -/
  | bool
  /-- A word of `width` bits of an integer type, two's complement when `signed`. -/
  | integer (signed : Bool) (width : Nat)
  deriving DecidableEq, Inhabited

/-- The model's scalar. -/
@[match_pattern] abbrev Port.Kind.value : Port.Kind := .scalar .value

/-- The model's scalar held without a gradient. -/
@[match_pattern] abbrev Port.Kind.frozen : Port.Kind := .scalar .frozen

/-- The model's scalar read from a recorded node without a gradient. -/
@[match_pattern] abbrev Port.Kind.detached : Port.Kind := .scalar .detached

/-- `repr` spells a scalar kind by its role, `TorchLean.Port.Kind.value` for `.scalar .value`, as
the kinds are written in source. -/
instance : Repr Port.Kind where
  reprPrec
    | .value, _ => "TorchLean.Port.Kind.value"
    | .frozen, _ => "TorchLean.Port.Kind.frozen"
    | .detached, _ => "TorchLean.Port.Kind.detached"
    | .index bounds, prec => Repr.addAppParen ("TorchLean.Port.Kind.index " ++ reprArg bounds) prec
    | .bool, _ => "TorchLean.Port.Kind.bool"
    | .integer signed width, prec =>
        Repr.addAppParen ("TorchLean.Port.Kind.integer " ++ reprArg signed ++ " " ++ reprArg width)
          prec

/-- Whether a port kind carries the model's scalar: a value, frozen or detached port. -/
def Port.Kind.isScalar : Kind → Bool
  | .scalar _ => true
  | _ => false

/-- The elements of an index port with `bounds`: `Fin n` for one bound `n`, so a single index is a
`Fin` as `Tensor.sort` and `Tensor.embedding` use it, and otherwise one index below each bound, as
`Tensor.gather` and `Tensor.scatter` read them over several axes. -/
abbrev Port.IndexTuple : List Nat → Type
  | [n] => Fin n
  | bounds => (k : Fin bounds.length) → Fin (bounds.get k)

namespace Port.IndexTuple

/-- The index tuple below `bounds` whose `k`-th component is `component k`, or an error when a
component is negative or reaches its bound. -/
def ofComponents : (bounds : List Nat) → (Nat → Int) → Except String (Port.IndexTuple bounds)
  | [], _ => .ok fun k => k.elim0
  | [n], component =>
      if h : 0 ≤ component 0 ∧ component 0 < n then .ok ⟨(component 0).toNat, by omega⟩
      else .error s!"index {component 0} is outside [0, {n})"
  | n :: m :: rest, component =>
      if h : ∀ k : Fin (n :: m :: rest).length,
          0 ≤ component k ∧ component k < ((n :: m :: rest).get k : Int) then
        .ok fun k => ⟨(component k).toNat, by have := h k; omega⟩
      else .error s!"an index tuple has a component outside its bounds {n :: m :: rest}"

/-- `ofComponents bounds component` fails when any one component `component k` is negative or
reaches its bound `bounds.get k`. In particular it fails at every `component` when a bound is
zero. -/
theorem ofComponents_isOk {bounds : List Nat} (component : Nat → Int) (k : Fin bounds.length)
    (h : ¬(0 ≤ component k ∧ component k < (bounds.get k : Int))) :
    (ofComponents bounds component).isOk = false := by
  rcases bounds with _ | ⟨n, _ | ⟨m, rest⟩⟩
  · exact k.elim0
  · obtain ⟨_ | _, hk⟩ := k
    · simp only [ofComponents]
      split
      · exact absurd ‹_› h
      · rfl
    · simp at hk
  · simp only [ofComponents]
    split
    · rename_i hall
      exact absurd (hall k) h
    · rfl

/-- The components of an index tuple, in order. -/
def components : (bounds : List Nat) → Port.IndexTuple bounds → List Nat
  | [], _ => []
  | [_], tuple => [tuple.val]
  | n :: m :: rest, tuple => List.ofFn fun k : Fin (n :: m :: rest).length => (tuple k).val

/-- The tuple whose components are all zero, below positive bounds. -/
def zero : (bounds : List Nat) → (∀ b ∈ bounds, 0 < b) → Port.IndexTuple bounds
  | [], _ => fun k => k.elim0
  | [n], h => ⟨0, h n (by simp)⟩
  | _ :: _ :: _, h => fun _ => ⟨0, h _ (List.get_mem _ _)⟩

end Port.IndexTuple

/-- An input or output of an operator: an element kind and a shape. -/
structure Port where
  /-- The element kind. -/
  kind : Port.Kind
  /-- The shape. -/
  shape : Shape
  deriving DecidableEq, Repr, Inhabited

namespace Port

/-- A port of scalar values of `shape`. -/
abbrev value (shape : Shape) : Port := ⟨.value, shape⟩

/-- A port of scalar values of `shape` that receives no gradient. -/
abbrev frozen (shape : Shape) : Port := ⟨.frozen, shape⟩

/-- A port of scalar values of `shape` read from a recorded node that receives no gradient. -/
abbrev detached (shape : Shape) : Port := ⟨.detached, shape⟩

/-- A port of `shape` whose entries are index tuples below `bounds`. -/
abbrev index (bounds : List Nat) (shape : Shape) : Port := ⟨.index bounds, shape⟩

/-- A port of Booleans of `shape`. -/
abbrev bool (shape : Shape) : Port := ⟨.bool, shape⟩

/-- A port of `shape` whose entries are words of `width` bits, of a signed integer type when
`signed`. -/
abbrev integer (signed : Bool) (width : Nat) (shape : Shape) : Port :=
  ⟨.integer signed width, shape⟩

/-- The port at Booleans: a value, frozen or detached port becomes the Boolean port of its
shape, and an index, Boolean or integer port stays. The ports of an operator that takes an element
(`Op.Element`) at Booleans are its ports at the scalar under this map (`Op.scalarForm?`). -/
def atBool : Port → Port
  | ⟨.scalar _, s⟩ => ⟨.bool, s⟩
  | ⟨.index bounds, s⟩ => ⟨.index bounds, s⟩
  | ⟨.bool, s⟩ => ⟨.bool, s⟩
  | ⟨.integer signed width, s⟩ => ⟨.integer signed width, s⟩

/-- The shape of the IR tensor that carries a port of a registered operator: the port's shape, with
a trailing axis holding the components of an index tuple unless the port has exactly one bound.
Component `k` of the tuple at coordinate `c` is the entry at flat position
`flat(c) * bounds.length + k`. A port with no bounds has empty tuples and a trailing axis of
extent zero. -/
def irShape : Port → Shape
  | ⟨.index bounds, s⟩ => if bounds.length = 1 then s else s ++ [bounds.length]
  | p => p.shape

/-- The family of types at a port: `value s`, `frozen s` and `detached s` at a value, frozen and
detached port of shape `s`, and `data β s` at an index, Boolean or integer port of shape `s` with
entries in `β`. -/
abbrev Slot (value frozen detached : Shape → Type)
    (data : (β : Type) → [Storage β] → Shape → Type := fun β _ s => Tensor β s) : Port → Type
  | ⟨.value, s⟩ => value s
  | ⟨.frozen, s⟩ => frozen s
  | ⟨.detached, s⟩ => detached s
  | ⟨.index bounds, s⟩ => data (IndexTuple bounds) s
  | ⟨.bool, s⟩ => data Bool s
  | ⟨.integer _ width, s⟩ => data (BitVec width) s

section SlotMap

variable {value frozen detached value' frozen' detached' : Shape → Type}
  {data data' : (β : Type) → [Storage β] → Shape → Type}

/-- The slot `x` with `onValue`, `onFrozen`, `onDetached` or `onData` applied, by the kind of
the port. -/
def Slot.map (onValue : ∀ {s}, value s → value' s) (onFrozen : ∀ {s}, frozen s → frozen' s)
    (onDetached : ∀ {s}, detached s → detached' s)
    (onData : ∀ {β : Type} [Storage β] {s}, data β s → data' β s) :
    (p : Port) → Slot value frozen detached data p → Slot value' frozen' detached' data' p
  | ⟨.value, _⟩, x => onValue x
  | ⟨.frozen, _⟩, x => onFrozen x
  | ⟨.detached, _⟩, x => onDetached x
  | ⟨.index _, _⟩, x => onData x
  | ⟨.bool, _⟩, x => onData x
  | ⟨.integer _ _, _⟩, x => onData x

/-- `Slot.map` with actions in the monad `m`. -/
def Slot.mapM {m : Type → Type} (onValue : ∀ {s}, value s → m (value' s))
    (onFrozen : ∀ {s}, frozen s → m (frozen' s)) (onDetached : ∀ {s}, detached s → m (detached' s))
    (onData : ∀ {β : Type} [Storage β] {s}, data β s → m (data' β s)) :
    (p : Port) → Slot value frozen detached data p → m (Slot value' frozen' detached' data' p)
  | ⟨.value, _⟩, x => onValue x
  | ⟨.frozen, _⟩, x => onFrozen x
  | ⟨.detached, _⟩, x => onDetached x
  | ⟨.index _, _⟩, x => onData x
  | ⟨.bool, _⟩, x => onData x
  | ⟨.integer _ _, _⟩, x => onData x

end SlotMap

/-- The tensors a port carries over the scalar `α`. -/
abbrev Carrier (α : Type) [Storage α] : Port → Type :=
  Slot (fun s => Tensor α s) (fun s => Tensor α s) (fun s => Tensor α s)

/-- The tangent or cotangent of a port: a tensor of the scalar for a value port, `Unit` for a
frozen, detached, index, Boolean or integer port. -/
abbrev Tangent (α : Type) [Storage α] : Port → Type :=
  Slot (fun s => Tensor α s) (fun _ => Unit) (fun _ => Unit) (fun _ _ _ => Unit)

/-- A contribution a prepared pullback sends to one input: an optional tensor for a value port,
`none` when the input needs no gradient, and `Unit` for a frozen, detached, index, Boolean or
integer port. -/
abbrev Grad (α : Type) [Storage α] : Port → Type :=
  Slot (fun s => Option (Tensor α s)) (fun _ => Unit) (fun _ => Unit) (fun _ _ _ => Unit)

/-- The contribution of an input whose dense gradient is `g`: `some g` when `active`, `none`
otherwise. -/
def select {α : Type} [Storage α] : (p : Port) → Bool → p.Tangent α → p.Grad α
  | ⟨.value, _⟩, active, g => if active then some g else none
  | ⟨.frozen, _⟩, _, _ => ()
  | ⟨.detached, _⟩, _, _ => ()
  | ⟨.index _, _⟩, _, _ => ()
  | ⟨.bool, _⟩, _, _ => ()
  | ⟨.integer _ _, _⟩, _, _ => ()

/-- The contribution `g` to an input when `active`, nothing otherwise. -/
def mask {α : Type} [Storage α] : (p : Port) → Bool → p.Grad α → p.Grad α
  | ⟨.value, _⟩, active, g => if active then g else none
  | ⟨.frozen, _⟩, _, _ => ()
  | ⟨.detached, _⟩, _, _ => ()
  | ⟨.index _, _⟩, _, _ => ()
  | ⟨.bool, _⟩, _, _ => ()
  | ⟨.integer _ _, _⟩, _, _ => ()

end Port

namespace List.TProd

universe u v

section Map

variable {ι : Type*} {β γ δ : ι → Type*}

/-- The tuple with `f` applied to every component. -/
def map (f : ∀ i, β i → γ i) : (l : List ι) → List.TProd β l → List.TProd γ l
  | [], _ => PUnit.unit
  | i :: l, xs => (f i xs.1, map f l xs.2)

/-- The tuple of `f` on the components of two tuples. -/
def zipWith (f : ∀ i, β i → γ i → δ i) :
    (l : List ι) → List.TProd β l → List.TProd γ l → List.TProd δ l
  | [], _, _ => PUnit.unit
  | i :: l, xs, ys => (f i xs.1 ys.1, zipWith f l xs.2 ys.2)

/-- The list of `f` on the components, in order. -/
def toList {κ : Type*} (f : ∀ i, β i → κ) : (l : List ι) → List.TProd β l → List κ
  | [], _ => []
  | i :: l, xs => f i xs.1 :: toList f l xs.2

@[simp] theorem map_cons (f : ∀ i, β i → γ i) (i : ι) (l : List ι) (xs : List.TProd β (i :: l)) :
    map f (i :: l) xs = (f i xs.1, map f l xs.2) :=
  rfl

@[simp] theorem zipWith_cons (f : ∀ i, β i → γ i → δ i) (i : ι) (l : List ι)
    (xs : List.TProd β (i :: l)) (ys : List.TProd γ (i :: l)) :
    zipWith f (i :: l) xs ys = (f i xs.1 ys.1, zipWith f l xs.2 ys.2) :=
  rfl

@[simp] theorem toList_nil {κ : Type*} (f : ∀ i, β i → κ) (xs : List.TProd β []) :
    toList f [] xs = [] :=
  rfl

@[simp] theorem toList_cons {κ : Type*} (f : ∀ i, β i → κ) (i : ι) (l : List ι)
    (xs : List.TProd β (i :: l)) : toList f (i :: l) xs = f i xs.1 :: toList f l xs.2 :=
  rfl

end Map

/-- `map` with actions in the monad `m`, run on the components in order. -/
def mapM {ι : Type*} {m : Type u → Type v} [Monad m] {β γ : ι → Type u}
    (f : ∀ i, β i → m (γ i)) : (l : List ι) → List.TProd β l → m (List.TProd γ l)
  | [], _ => pure PUnit.unit
  | i :: l, xs => do
      let x ← f i xs.1
      pure (x, ← mapM f l xs.2)

@[simp] theorem mapM_nil {ι : Type*} {m : Type u → Type v} [Monad m] {β γ : ι → Type u}
    (f : ∀ i, β i → m (γ i)) (xs : List.TProd β []) : mapM f [] xs = pure PUnit.unit :=
  rfl

@[simp] theorem mapM_cons {ι : Type*} {m : Type u → Type v} [Monad m] {β γ : ι → Type u}
    (f : ∀ i, β i → m (γ i)) (i : ι) (l : List ι) (xs : List.TProd β (i :: l)) :
    mapM f (i :: l) xs = (do
      let x ← f i xs.1
      pure (x, ← mapM f l xs.2)) :=
  rfl

variable {ι κ : Type*} {β : κ → Type*} (g : ι → κ)

/-- The components of a tuple over `l.map g`, by position in `l`. -/
def parts : (l : List ι) → List.TProd β (l.map g) → (i : Fin l.length) → β (g (l.get i))
  | [], _, i => i.elim0
  | _ :: _, (x, _), ⟨0, _⟩ => x
  | _ :: rest, (_, xs), ⟨k + 1, h⟩ => parts rest xs ⟨k, Nat.lt_of_succ_lt_succ h⟩

/-- The tuple over `l.map g` whose component at position `i` of `l` is `xs i`. -/
def ofParts : (l : List ι) → ((i : Fin l.length) → β (g (l.get i))) → List.TProd β (l.map g)
  | [], _ => PUnit.unit
  | _ :: rest, xs => (xs ⟨0, Nat.zero_lt_succ _⟩, ofParts rest fun i => xs i.succ)

/-- The components of the tuple built from a family are the family. -/
@[simp] theorem parts_ofParts : (l : List ι) → (xs : (i : Fin l.length) → β (g (l.get i))) →
    parts g l (ofParts g l xs) = xs
  | [], _ => funext fun i => i.elim0
  | _ :: rest, xs => funext fun
    | ⟨0, _⟩ => rfl
    | ⟨k + 1, hk⟩ => congrFun (parts_ofParts rest fun i => xs i.succ) ⟨k, Nat.lt_of_succ_lt_succ hk⟩

/-- The components of a tuple over `List.replicate n p`, by position. -/
def replicateParts (p : κ) : (n : Nat) → List.TProd β (List.replicate n p) → Fin n → β p
  | 0, _, i => i.elim0
  | _ + 1, (x, _), ⟨0, _⟩ => x
  | n + 1, (_, xs), ⟨k + 1, h⟩ => replicateParts p n xs ⟨k, Nat.lt_of_succ_lt_succ h⟩

/-- The tuple over `List.replicate n p` whose component at position `i` is `xs i`. -/
def ofReplicateParts (p : κ) : (n : Nat) → (Fin n → β p) → List.TProd β (List.replicate n p)
  | 0, _ => PUnit.unit
  | n + 1, xs => (xs 0, ofReplicateParts p n fun i => xs i.succ)

/-- The components of the tuple built from a family over a replicated list are the family. -/
@[simp] theorem replicateParts_ofReplicateParts (p : κ) : (n : Nat) → (xs : Fin n → β p) →
    replicateParts p n (ofReplicateParts p n xs) = xs
  | 0, _ => funext fun i => i.elim0
  | n + 1, xs => funext fun
    | ⟨0, _⟩ => rfl
    | ⟨k + 1, hk⟩ =>
      congrFun (replicateParts_ofReplicateParts p n fun i => xs i.succ)
        ⟨k, Nat.lt_of_succ_lt_succ hk⟩

end List.TProd

/-- The values of a list of ports, as nested pairs ending in `Unit`. -/
abbrev Port.Values (α : Type) [Storage α] : List Port → Type := List.TProd (Port.Carrier α)

/-- The tangents or cotangents of a list of ports, as nested pairs ending in `Unit`. -/
abbrev Port.Tangents (α : Type) [Storage α] : List Port → Type := List.TProd (Port.Tangent α)

/-- The contributions of a prepared pullback to a list of input ports. -/
abbrev Port.Grads (α : Type) [Storage α] : List Port → Type := List.TProd (Port.Grad α)

/-- One flag per input port: whether that input needs a gradient. -/
abbrev Port.Flags : List Port → Type := List.TProd fun _ => Bool

namespace Port.Flags

/-- The flags that mark every input as needing a gradient. -/
def all (ps : List Port) : Port.Flags ps :=
  List.TProd.mk ps fun _ => true

@[simp] theorem all_cons (p : Port) (ps : List Port) : all (p :: ps) = (true, all ps) :=
  rfl

/-- The flag of the input at a given position. -/
def isSet : (ps : List Port) → Port.Flags ps → Fin ps.length → Bool
  | _ :: _, (flag, _), ⟨0, _⟩ => flag
  | _ :: ps, (_, flags), ⟨k + 1, h⟩ => isSet ps flags ⟨k, Nat.lt_of_succ_lt_succ h⟩

end Port.Flags

namespace Port.Tangents

/-- The contributions of the active inputs: each dense gradient where its flag is set. -/
def select {α : Type} [Storage α] (ps : List Port) (flags : Port.Flags ps)
    (gs : Port.Tangents α ps) : Port.Grads α ps :=
  List.TProd.zipWith (fun p => p.select) ps flags gs

@[simp] theorem select_cons {α : Type} [Storage α] (p : Port) (ps : List Port)
    (flags : Port.Flags (p :: ps)) (gs : Port.Tangents α (p :: ps)) :
    select (p :: ps) flags gs = (p.select flags.1 gs.1, select ps flags.2 gs.2) :=
  rfl

end Port.Tangents

namespace Port.Grads

/-- The contributions `gs` at the inputs whose flag is set, and nothing at the others. -/
def mask {α : Type} [Storage α] (ps : List Port) (flags : Port.Flags ps)
    (gs : Port.Grads α ps) : Port.Grads α ps :=
  List.TProd.zipWith (fun p => p.mask) ps flags gs

@[simp] theorem mask_cons {α : Type} [Storage α] (p : Port) (ps : List Port)
    (flags : Port.Flags (p :: ps)) (gs : Port.Grads α (p :: ps)) :
    mask (p :: ps) flags gs = (p.mask flags.1 gs.1, mask ps flags.2 gs.2) :=
  rfl

end Port.Grads

/-! ## Port kinds in meta code -/

namespace Port

open Lean Meta

/-- A port kind reduced to its constructor, and the role of a scalar kind reduced as well. -/
meta def whnfKind (kind : Expr) : MetaM Expr := do
  let kind ← whnf kind
  if kind.isAppOfArity ``TorchLean.Port.Kind.scalar 1 then
    return mkApp (mkConst ``TorchLean.Port.Kind.scalar) (← whnf kind.appArg!)
  return kind

/-- Whether a port kind reduced by `whnfKind` is the scalar at the role `role`
(`TorchLean.Port.Role.value`, `frozen` or `detached`). -/
meta def isScalarAt (kind : Expr) (role : Name) : Bool :=
  kind.isAppOfArity ``TorchLean.Port.Kind.scalar 1 && kind.appArg!.isConstOf role

end Port

end TorchLean
