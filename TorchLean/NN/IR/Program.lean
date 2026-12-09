/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Backend
public import TorchLean.NN.IR.Eval
public import TorchLean.NN.IR.Scalar
public import TorchLean.Tensor.Op.Storage

/-!
# Typed programs of registered operators

A typed program (`IR.Program`) is the representation in which TorchLean loads a program captured
from PyTorch, JAX or StableHLO. Like an operator graph (`IR.Graph`) it is a list of steps in
evaluation order, a step's id being its position, and a list of outputs; what it adds is types.
Each step carries a scalar (`Typed`): the element type of its numeric ports (value, frozen and
detached ports), or none for a step without one. Boolean, integer and index ports carry their
elements natively (`Bool`, `BitVec width`, `Port.IndexTuple bounds`), so they need no scalar. A
`PortType` pairs a port with its scalar and is the type of each value a program reads or writes.

A step (`Step`) is one of

* an input, constant or operator node of `IR.Graph` (`node`);
* a conversion of one output to another element type, with an IEEE rounding mode (`cast`);
* a call of a registered implementation with its declared signature (`call`);
* JAX's `platform_index`, the index of the choice that names the device the program runs on
  (`platform`);
* the dense pullback of an operator's rule, from the operator's inputs and the cotangents of its
  outputs to the cotangents of its inputs (`pullback`);
* a check left to run time, which passes a value on where a Boolean holds and fails where it does
  not (`assert`).

`PortType.ofPort` gives the type of an output from its port and its step's scalar,
`PortType.dtype?` its element type (none for indices), and `PortType.ofDType?` the type of a value
from its element type and shape. `Step.operands` lists the outputs a step reads and
`Step.mapOperands` replaces them (`Step.operands_mapOperands`). `argumentTypes` and `resultTypes`
give a program's signature, and `checkArguments` checks values of given types against its
arguments.

A program is interpreted under a runtime (`IR.Program.Machine`), which supplies for each scalar
element type the carrier, storage, arithmetic and optional capabilities, together with the
conversions between element types and the decoder of interchange words. `Machine.reference` uses
the reference carriers of `TorchLean.NN.IR.Scalar` and `IR.Reference.cast`. `IR.Program.check R`
is the type check of a program under `R`, and `Payload.check` checks its constants, custom
programs and calls against it. Both are checks of the program as loaded; neither says that the
capture translated the source program faithfully.

The payload (`Payload`) holds what the steps need beyond their syntax: for each step (`Content`)
the constant of a constant step, the custom operation of a custom step or the implementation of a
call, and nothing at any other step; and the device the program runs on (`Backend.Device`), which
the platform steps read. The device is part of a program's meaning, since XLA resolves JAX's
`platform_index` when it compiles a program for a device, and the loaders bind it with the payload,
the CPU unless a caller names another.

`IR.Program.run R P args` checks the program and the payload, then runs every step in order,
unused ones included. An input or a constant is read at its port. An operator runs at its step's
scalar: a custom operation by its checked program, and another operator by `Op.invoke` with the
scalar's arithmetic and capabilities. Where the scalar has no arithmetic or the step has no
scalar, the operator runs by its storage forward `Op.storageForward?`, the rule at `Float` of an
operator whose ports are all Boolean, integer or index ports, so no `Context` is built. A
conversion runs entry by entry with `R.cast`, a call by the payload's implementation, whose result
must have the step's type, a pullback by `Op.pullback` with the scalar's arithmetic and
capabilities, and an assertion fails with its message where its Boolean is false. The run merges
the conversion flags of every step, and `IR.Program.eval` reads the outputs.

`TorchLean.NN.IR.Program.Graph` runs a program whose steps are all operator-graph nodes, with one
scalar or none, as its operator graph, and `TorchLean.NN.IR.Program.Step` states the steps of
`bitcast`, `decodeIndex` and `encodeIndex` and an operator step as the operator's invocation.
-/

@[expose] public section

namespace TorchLean

open Port
open FloatLib.Floats.ExecFloat (ConversionStatus)
open FloatLib.Floats.Formats.BinaryInterchange.Model (IEEERoundingMode)

/-- Whether an integer port has a positive width, and `true` at every other port, which has no
width. -/
def Port.isWidthPositive (p : Port) : Bool :=
  match p.kind with
  | .integer _ width => 0 < width
  | _ => true

/-- A traversal of a nonempty list reads at a nonempty list of ports exactly when its first action's
result reads at the first port and the rest at the rest. -/
theorem Port.Values.mapM_ofErased_cons {α : Type} [Storage α] {δ : Type}
    (h : δ → Except String (ErasedValue α)) (p : Port) (ps : List Port) (a : δ) (l : List δ)
    (x : p.Carrier α) (xs : Port.Values α ps) :
    (List.mapM h (a :: l) >>= Port.Values.ofErased (p :: ps)) = .ok (x, xs) ↔
      (h a >>= p.read) = .ok x ∧ (l.mapM h >>= Port.Values.ofErased ps) = .ok xs := by
  rw [List.mapM_cons]
  cases ha : h a with
  | error e => simp [bind, Except.bind]
  | ok y =>
    cases hl : l.mapM h with
    | error e => simp [bind, Except.bind]
    | ok ys =>
      simp only [bind, Except.bind, pure, Except.pure, Port.Values.ofErased]
      cases p.read y <;> cases Port.Values.ofErased ps ys <;> simp

/-- Reading two traversals at the ports of a list succeeds with the same values exactly when,
port by port, reading their actions' results at the port does. -/
theorem Port.Values.ofErased_mapM_congr {α : Type} [Storage α] {β γ : Type}
    {f : Port × β → Except String (ErasedValue α)} {g : γ → Except String (ErasedValue α)} :
    ∀ {l : List (Port × β)} {bs : List γ},
      List.Forall₂ (fun pa b => ∀ x, (f pa >>= pa.1.read) = .ok x ↔
        (g b >>= pa.1.read) = .ok x) l bs →
      ∀ xs, (l.mapM f >>= Port.Values.ofErased (l.map Prod.fst)) = .ok xs ↔
        (bs.mapM g >>= Port.Values.ofErased (l.map Prod.fst)) = .ok xs := by
  intro l bs hl
  induction hl with
  | nil => intro xs; rfl
  | cons hab _ ih =>
      rintro ⟨x, xs⟩
      exact (mapM_ofErased_cons f _ _ _ _ x xs).trans
        ((and_congr (hab x) (ih xs)).trans (mapM_ofErased_cons g _ _ _ _ x xs).symm)

/-- A traversal of port-value pairs that reads at their ports succeeds only where each pair's
action reads at its port. -/
theorem Port.Values.mapM_ofErased_mem {α : Type} [Storage α] {δ : Type}
    (h : Port × δ → Except String (ErasedValue α)) :
    ∀ {l : List (Port × δ)} {ps : List Port}, l.map Prod.fst = ps → ∀ {xs : Port.Values α ps},
      (l.mapM h >>= Port.Values.ofErased ps) = .ok xs → ∀ pv ∈ l, ∃ x, (h pv >>= pv.1.read) = .ok x
  | [], _, _, _, _ => by simp
  | (p, a) :: l, _, rfl, xs, hl => by
      obtain ⟨ha, hl⟩ := (mapM_ofErased_cons h p (l.map Prod.fst) (p, a) l xs.1 xs.2).1 hl
      intro pv hpv
      rcases List.mem_cons.1 hpv with rfl | hpv
      · exact ⟨xs.1, ha⟩
      · exact mapM_ofErased_mem h rfl hl pv hpv

namespace IR.Program

/-- The type of one entry at an element type: `Bool` for Booleans, `BitVec width` for an integer
type of known width, and the runtime's carrier otherwise. -/
abbrev Entry (Scalar : DType → Type) : DType → Type
  | .bool => Bool
  | .integer _ (some width) => BitVec width
  | dtype => Scalar dtype

/-- The entries of the reference carriers are the reference carriers. -/
theorem entry_reference (d : DType) : Entry Reference.Carrier d = Reference.Carrier d := by
  cases d with
  | integer _ width => cases width <;> rfl
  | _ => rfl

/-- `Reference.cast` on the entries of the reference carriers. -/
def Entry.referenceCast (source target : DType) (rounding : IEEERoundingMode)
    (x : Entry Reference.Carrier source) :
    Except String (Entry Reference.Carrier target × ConversionStatus) :=
  (Reference.cast source target rounding (cast (entry_reference source) x)).map
    fun (y, flags) => (cast (entry_reference target).symm y, flags)

/-- A runtime of typed programs: a carrier, storage, arithmetic and capabilities per scalar
element type, conversions between element types, and the reader of interchange words. -/
structure Machine where
  /-- The carrier of each scalar element type. -/
  Carrier : DType → Type
  /-- The storage of each carrier. -/
  storage : (d : DType) → Storage (Carrier d)
  /-- Whether the runtime implements an element type. -/
  isSupported : DType → Bool
  /-- The arithmetic of a scalar element type, if it has one. -/
  arithmetic : (d : DType) → Option (Context (Carrier d))
  /-- The optional capabilities of a scalar element type. -/
  capabilities : (d : DType) → Op.Capabilities (Carrier d)
  /-- Convert one element and return the conversion flags it raises, or an error. -/
  protected cast : (source target : DType) → IEEERoundingMode → Entry Carrier source →
    Except String (Entry Carrier target × ConversionStatus)
  /-- Decode one interchange word of a scalar element type. -/
  read : (d : DType) → Nat → Except String (Carrier d)

namespace Machine

/-- The carrier at a step's scalar, and `Empty` at a step without one, which reads no scalar. -/
abbrev CarrierAt (R : Machine) : Option DType → Type
  | some d => R.Carrier d
  | none => Empty

/-- The storage of `CarrierAt`. -/
abbrev storageAt (R : Machine) : (d : Option DType) → Storage (R.CarrierAt d)
  | some d => R.storage d
  | none => instArrayStorage Empty

/-- The reference runtime: configured binary arithmetic, native Booleans and integer words, and
`Reference.cast` between them. -/
def reference : Machine where
  Carrier := Reference.Carrier
  storage := Reference.storage
  isSupported := Reference.isSupported
  arithmetic := Reference.arithmetic
  capabilities := Reference.capabilities
  cast := Entry.referenceCast
  read := Reference.read

/-- The check of the scalar `d` of step `i`: a valid element type other than Boolean or integer
that `R` supports. -/
def checkScalar (R : Machine) (i : Nat) (d : DType) : Except String Unit := do
  d.check
  unless d.isScalar do throw s!"IR check: step {i}: {d} is a port sort, not a scalar"
  unless R.isSupported d do throw s!"IR check: step {i}: unsupported scalar {d}"

/-- The scalar check passes exactly at a valid scalar element type that `R` supports. -/
theorem checkScalar_eq_ok {R : Machine} {i : Nat} {d : DType} :
    R.checkScalar i d = .ok () ↔
      d.check = .ok () ∧ d.isScalar = true ∧ R.isSupported d = true := by
  unfold checkScalar
  cases hc : d.check with
  | error e => simp [bind, Except.bind]
  | ok u =>
      cases u
      cases hs : d.isScalar <;> cases hr : R.isSupported d <;>
        simp [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw]

end Machine

/-- The element type at a port: the port, and the scalar of a value, frozen or detached port. -/
structure PortType where
  /-- The port. -/
  port : Port
  /-- The scalar of a value, frozen or detached port, and none for any other port. -/
  scalar : Option DType
  deriving DecidableEq, Repr

namespace PortType

/-- The type of a port `p` of a step with scalar `d`: `d` only where the port carries it. -/
def ofPort (d : Option DType) (p : Port) : PortType :=
  { port := p, scalar := if p.kind.isScalar then d else none }

/-- The element type of a typed port: its scalar, `.bool`, or its port's integer type, and none at
an index port. -/
def dtype? (t : PortType) : Option DType :=
  match t.port.kind with
  | .value | .frozen | .detached => t.scalar
  | .bool => some .bool
  | .integer signed width => some (.integer signed (some width))
  | .index _ => none

/-- The type of a value of element type `d` at shape `s`: a Boolean port, an integer port of the
type's positive width, or a value port at the scalar `d`. It is `none` at an unbounded integer type,
a zero width or an element type that is no scalar. -/
def ofDType? (d : DType) (s : Shape) : Option PortType :=
  match d with
  | .bool => some ⟨.bool s, none⟩
  | .integer signed (some width) =>
      if 0 < width then some ⟨.integer signed width s, none⟩ else none
  | d => if d.isScalar then some ⟨.value s, some d⟩ else none

/-- A type that `ofDType? d s` returns has element type `d` and shape `s`, and it is no integer
port of width zero. -/
theorem ofDType?_eq_some {d : DType} {s : Shape} {t : PortType}
    (h : ofDType? d s = some t) :
    t.dtype? = some d ∧ t.port.shape = s ∧ t.port.isWidthPositive = true := by
  unfold ofDType? at h
  split at h
  · cases h
    exact ⟨rfl, rfl, rfl⟩
  · split at h
    · cases h
      simp_all [dtype?, Port.isWidthPositive]
    · cases h
  · split at h
    · cases h
      exact ⟨rfl, rfl, rfl⟩
    · cases h

/-- The tensors of a typed port under runtime `R`. -/
abbrev Carrier (R : Machine) (t : PortType) : Type :=
  @Port.Carrier (R.CarrierAt t.scalar) (R.storageAt t.scalar) t.port

/-- The check of a declared argument or result type at step `i`: a positive integer width, and a
scalar exactly at a value, frozen or detached port, a valid scalar element type that `R`
supports. -/
def check (t : PortType) (R : Machine) (i : Nat) : Except String Unit := do
  unless t.port.isWidthPositive do throw s!"IR check: step {i}: an integer port of width zero"
  match t.scalar, t.port.kind.isScalar with
  | some d, true => R.checkScalar i d
  | none, false => pure ()
  | _, _ => throw s!"IR check: step {i}: a declared type with a scalar exactly at value ports"

/-- A typed port as the type checks print it: `float32 [2, 1]`, or the bounds and shape of an index
port. -/
def describe (t : PortType) : String :=
  match t.port.kind, t.dtype? with
  | .index bounds, _ => s!"index tuples below {bounds} {t.port.shape}"
  | _, some d => s!"{d} {t.port.shape}"
  | _, none => s!"a value without a scalar {t.port.shape}"

end PortType

/-- A type that `ofDType? d s` returns is `PortType.ofPort` of its scalar and its port. -/
theorem PortType.ofPort_of_ofDType {d : DType} {s : Shape} {τ : PortType}
    (h : PortType.ofDType? d s = some τ) : PortType.ofPort τ.scalar τ.port = τ := by
  unfold ofDType? at h
  split at h
  · cases h
    rfl
  · split at h
    · cases h
      rfl
    · cases h
  · split at h
    · cases h
      simp [PortType.ofPort, Kind.isScalar]
    · cases h

/-- One step of a typed program: an operator-graph node, a conversion of its source's elements
to the element type of `port`, a registered call with its declared signature, a platform index, an
operator's pullback, or an assertion. -/
inductive Step where
  /-- An input, constant or operator node. -/
  | node (n : IR.Node)
  /-- Convert the output `source` with `rounding` to `port`. -/
  | cast (rounding : IEEERoundingMode) (source : Ref) (port : Port)
  /-- Call `name` on `args`, whose declared types are `signature`, returning `port`. -/
  | call (name : Lean.Name) (args : Array Ref) (signature : List PortType) (port : Port)
  /-- The position in `choices` of the last choice that names the device the program runs on, or
  else of the last default, `none`, as an `int32` scalar (`Step.platformPort`): JAX's
  `platform_index`. -/
  | platform (choices : List (Option (List Backend.Device)))
  /-- The cotangents of the inputs of the operator `o` on the outputs `inputs`, where the outputs in
  entry `k` of `cotangents` sum to the cotangent of output `k` of `o` (none, or no entry `k` at
  all, for zero): the dense pullback of `o`'s rule (`Op.pullback`), one value per input of `o` at
  its shape (`Step.pullbackPorts`), zero at an input that is not a value. -/
  | pullback (o : Operator) (inputs : Array Ref) (cotangents : Array (Array Ref))
  /-- The output `value`, at `port`, where the Boolean scalar `holds` is true, and a failure with
  `message` where it is false: PyTorch's `_assert_scalar` of a check that torch.export leaves to
  the run, such as that a size read from data is in its range. -/
  | assert (holds value : Ref) (port : Port) (message : String)
  deriving DecidableEq, Repr

/-- The ports of the results of a pullback of an operator with input ports `ins`: a value port of
the shape of each input. -/
def Step.pullbackPorts (ins : List Port) : List Port := ins.map fun q => .value q.shape

/-- The port of a platform step's index: an `int32` scalar, as JAX's `platform_index` returns. -/
abbrev Step.platformPort : Port := .integer true 32 []

/-- The position of the last of `choices` that names `device`, or else of the last default,
`none`, and none where neither exists: the choice that JAX's `platform_index` selects when XLA
compiles the program for `device`. -/
def Step.platformChoice (choices : List (Option (List Backend.Device)))
    (device : Backend.Device) : Option Nat :=
  let positions (p : Option (List Backend.Device) → Bool) :=
    choices.zipIdx.filterMap fun (c, k) => if p c then some k else none
  (positions (·.any (·.contains device))).getLast? <|> (positions (·.isNone)).getLast?

/-- The ports a step produces. -/
def Step.outs : Step → List Port
  | .node n => n.outs
  | .cast _ _ port | .call _ _ _ port | .assert _ _ port _ => [port]
  | .platform _ => [Step.platformPort]
  | .pullback ⟨ins, _, _⟩ _ _ => Step.pullbackPorts ins

/-- The ports of a step that can carry its scalar: an operator's input and output ports, the port
of an input or constant, the result port of a conversion, call or assertion, a platform step's
integer port, which carries none, and a pullback's operator ports and result ports. -/
def Step.ports : Step → List Port
  | .node (.input _ p) | .node (.const p) => [p]
  | .node (.op ⟨ins, outs, _⟩ _) => ins ++ outs
  | .cast _ _ port | .call _ _ _ port | .assert _ _ port _ => [port]
  | .platform _ => [Step.platformPort]
  | .pullback ⟨ins, outs, _⟩ _ _ => ins ++ outs ++ Step.pullbackPorts ins

/-- The ports of a step that must have a positive width where they are integer ports: its ports
and, for a call, the ports of its declared parameters. -/
def Step.widthPorts (n : Step) : List Port :=
  match n with
  | .call _ _ signature _ => n.ports ++ signature.map (·.port)
  | _ => n.ports

/-- The name, input shapes and output shape of a custom operation step, and none for any other
step. -/
def Step.custom? : Step → Option (String × List Shape × Shape)
  | .node (.op ⟨_, _, .custom name inputs output⟩ _) => some (name, inputs, output)
  | _ => none

/-- The outputs a step reads, in order: an operator's inputs, a conversion's source, a call's
arguments, a pullback's inputs and then its cotangents, and an assertion's Boolean and then its
value. An input, a constant and a platform step read none. -/
def Step.operands : Step → Array Ref
  | .node (.op _ refs) | .call _ refs _ _ => refs
  | .cast _ source _ => #[source]
  | .pullback _ inputs cotangents => inputs ++ cotangents.flatten
  | .assert holds value _ _ => #[holds, value]
  | .node _ | .platform _ => #[]

/-- The step that reads output `f r` wherever `n` reads an output `r`. -/
def Step.mapOperands (f : Ref → Ref) : Step → Step
  | .node (.op o refs) => .node (.op o (refs.map f))
  | .cast rounding source port => .cast rounding (f source) port
  | .call name args signature port => .call name (args.map f) signature port
  | .pullback o inputs cotangents => .pullback o (inputs.map f) (cotangents.map (·.map f))
  | .assert holds value port message => .assert (f holds) (f value) port message
  | n => n

/-- A step with its operands mapped by `f` reads the images under `f` of its operands, in the same
order. -/
@[simp] theorem Step.operands_mapOperands (f : Ref → Ref) (n : Step) :
    (n.mapOperands f).operands = n.operands.map f := by
  rcases n with (_ | _ | _) | _ | _ | _ | _ | _ <;>
    simp [Step.operands, Step.mapOperands, Array.map_flatten]

/-- A typed step: a step with its scalar. -/
structure Typed where
  /-- The step. -/
  step : Step
  /-- The scalar of the step's value, frozen and detached ports, none for a step without them. -/
  scalar : Option DType
  deriving DecidableEq, Repr

instance : Ports Typed := ⟨(·.step.outs)⟩

end IR.Program

/-- A typed program: a graph of typed steps (`nodes`, in evaluation order, a step's id being its
position, each with its scalar, and its outputs, in order, repeats allowed). -/
structure IR.Program extends Graph Program.Typed
  deriving DecidableEq, Repr

namespace IR.Program

open TorchLean.Port.Values (mapM_ofErased_cons)

variable (p : Program)

/-- The scalar of step `i`, none past the last step. -/
def scalar (i : Nat) : Option DType := (p.nodes[i]?).bind (·.scalar)

/-- The type of output `r` of a step before step `i`. -/
def typeBefore (i : Nat) (r : Ref) : Option PortType :=
  (p.portBefore i r).map (PortType.ofPort (p.scalar r.node))

/-- The input index of each input step, in step order. -/
def inputIndices : List Nat :=
  p.nodes.toList.filterMap fun n => match n.step with | .node (.input k _) => some k | _ => none

/-- The number of arguments. -/
def arity : Nat := p.inputIndices.length

/-- The step reading argument `k`. -/
def input? (k : Nat) : Option Nat :=
  p.nodes.findIdx? fun n => match n.step with | .node (.input k' _) => k' == k | _ => false

/-- The types of the arguments of the program, block `k` of a flow, in argument order: the type of
the input step reading each, or an error for an argument no input step reads. -/
def argumentTypes (k : Nat) : Except String (List PortType) :=
  (List.range p.arity).mapM fun j => do
    let missing := s!"IR types: block {k} has no input step for argument {j}"
    let some i := p.input? j | throw missing
    let some ⟨.node (.input _ port), _⟩ := p.nodes[i]? | throw missing
    pure (PortType.ofPort (p.scalar i) port)

/-- The types of the results of the program, block `k` of a flow, in order, or an error for a
result naming an output the program does not have. -/
def resultTypes (k : Nat) : Except String (List PortType) :=
  p.outputs.toList.mapM fun r => do
    let some t := p.typeBefore p.nodes.size r |
      throw s!"IR types: block {k} returns output {r.out} of step {r.node}, which it lacks"
    pure t

/-- The check that values of types `ts` can be the arguments of the program, block `k` of a flow,
as `Program.run` and its input steps read them: one value per argument, each at a port the step's
port accepts (`Port.isCompatibleWithSource`) and at the step's scalar. A program with an argument no
input step reads fails (`argumentTypes`). -/
def checkArguments (k : Nat) (ts : List PortType) : Except String Unit := do
  unless ts.length = p.arity do
    throw s!"IR types: block {k} takes {p.arity} values, given {ts.length}"
  for (j, e, t) in (List.range ts.length).zip ((← p.argumentTypes k).zip ts) do
    unless e.port.isCompatibleWithSource t.port && e.scalar == t.scalar do
      throw s!"IR types: block {k} reads argument {j} at {e.describe}, given {t.describe}"

/-- The check of a step's scalar: present exactly when the step has a value, frozen or detached
port, and then a valid element type other than Boolean or integer that `R` supports. -/
def checkScalar (R : Machine) (i : Nat) (n : Step) : Except String Unit :=
  match p.scalar i, n.ports.any (·.kind.isScalar) with
  | some d, true => R.checkScalar i d
  | none, false => pure ()
  | some _, false => throw s!"IR check: step {i}: a scalar for a step without value ports"
  | none, true => throw s!"IR check: step {i}: no scalar for a step with value ports"

/-- The check of step `i`: an operator-graph node passes `Node.check` and reads its value, frozen
and detached inputs at its own scalar. A conversion reads a Boolean, integer or scalar output and
writes one of the same shape, at types that `R` supports, and a call matches its declared
signature. A platform step reads nothing and passes. A pullback reads its operator's inputs as an
operator node does, at most one entry of cotangents per output of the operator, and each cotangent
at the value port of its output's shape and the step's scalar. An assertion reads a Boolean scalar
and a value at its port and, for a port that carries a scalar, at its own scalar. -/
def checkStep (R : Machine) (i : Nat) : Step → Except String Unit
  | .node n => do
      n.check (p.portBefore i) "step" i
      if let .op ⟨ins, _, _⟩ refs := n then
        for (r, q) in refs.toList.zip ins do
          if q.kind.isScalar && p.scalar r.node != p.scalar i then
            throw s!"IR check: step {i}: output {r.out} of step {r.node} has another scalar"
  | .cast _ r port => do
      let some t := p.typeBefore i r |
        throw s!"IR check: step {i}: no earlier output {r.out} of step {r.node}"
      let some source := t.dtype? | throw s!"IR check: step {i}: a conversion of indices"
      unless port.kind matches .value | .bool | .integer .. do
        throw s!"IR check: step {i}: a conversion to {repr port}"
      let some target := (PortType.ofPort (p.scalar i) port).dtype? |
        throw s!"IR check: step {i}: a conversion without a target scalar"
      unless port.shape = t.port.shape do
        throw s!"IR check: step {i}: a conversion changes the shape"
      unless R.isSupported source && R.isSupported target do
        throw s!"IR check: step {i}: unsupported conversion {source} to {target}"
  | .call name refs signature _ => do
      if name.isAnonymous then throw s!"IR check: step {i}: a call without a name"
      unless refs.size = signature.length do
        throw s!"IR check: step {i}: {refs.size} arguments for {signature.length} parameters"
      for s in signature do s.check R i
      for (r, s) in refs.toList.zip signature do
        match p.typeBefore i r with
        | some t =>
            unless s.port.isCompatibleWithSource t.port && s.scalar == t.scalar do
              throw s!"IR check: step {i}: output {r.out} of step {r.node} does not match \
                its declared type"
        | none => throw s!"IR check: step {i}: no earlier output {r.out} of step {r.node}"
  | .platform _ => pure ()
  | .pullback o refs cotangents => do
      (IR.Node.op o refs).check (p.portBefore i) "step" i
      for (r, q) in refs.toList.zip o.1 do
        if q.kind.isScalar && p.scalar r.node != p.scalar i then
          throw s!"IR check: step {i}: output {r.out} of step {r.node} has another scalar"
      unless cotangents.size ≤ o.2.1.length do
        throw s!"IR check: step {i}: {cotangents.size} cotangents for {o.2.1.length} outputs"
      for (rs, q) in cotangents.toList.zip o.2.1 do
        for r in rs do
          unless p.portBefore i r == some (.value q.shape) && p.scalar r.node == p.scalar i do
            throw s!"IR check: step {i}: output {r.out} of step {r.node} is not a cotangent \
              of {repr q}"
  | .assert holds value port _ => do
      unless p.portBefore i holds == some ⟨.bool, []⟩ do
        throw s!"IR check: step {i}: output {holds.out} of step {holds.node} is not a Boolean \
          scalar"
      unless p.portBefore i value == some port do
        throw s!"IR check: step {i}: output {value.out} of step {value.node} is not at {repr port}"
      if port.kind.isScalar && p.scalar value.node != p.scalar i then
        throw s!"IR check: step {i}: output {value.out} of step {value.node} has another scalar"

/-- The structural check of a typed program under `R`, first error first: the scalar
(`checkScalar`) and positive integer widths (`widthPorts`) at every step, then each step by
`checkStep` in step order and outputs naming existing outputs (`Graph.checkWith`), then nonempty
outputs, then input indices `0, ..., arity - 1`, each once. -/
def check (R : Machine) : Except String Unit := do
  for i in List.range p.nodes.size do
    match p.nodes[i]? with
    | some n => do
        p.checkScalar R i n.step
        unless n.step.widthPorts.all (·.isWidthPositive) do
          throw s!"IR check: step {i}: an integer port of width zero"
    | none => pure ()
  p.checkWith "step" fun i n => p.checkStep R i n.step
  if p.outputs.isEmpty then throw "IR check: a program without outputs"
  let indices := p.inputIndices
  unless (List.range indices.length).all fun k => indices.count k == 1 do
    throw "IR check: the input indices are not 0, ..., arity - 1, each once"

/-- A value of a typed program under `R`: its type and its tensor. -/
structure Value (R : Machine) where
  /-- The type. -/
  type : PortType
  /-- The tensor. -/
  tensor : type.Carrier R

/-- A registered call: its declared argument and result types and its implementation. -/
structure Call (R : Machine) where
  /-- The argument types. -/
  inputs : List PortType
  /-- The result type. -/
  output : PortType
  /-- The implementation, with the conversion flags it raises. -/
  run : Array (Value R) → Except String (Value R × ConversionStatus)

/-- A registered custom operation: its scalar, input shapes and output shape, and its checked
program at that scalar. -/
structure CustomOp (R : Machine) where
  /-- The scalar. -/
  scalar : DType
  /-- The input shapes. -/
  inputs : List Shape
  /-- The output shape. -/
  output : Shape
  /-- The checked program. -/
  program : Kernel.Program (R.Carrier scalar)

/-- The data a step of a loaded program needs beyond its syntax: the constant of a constant step,
the registered custom operation of a custom step, the implementation of a call, or nothing. -/
inductive Content (R : Machine) where
  /-- Nothing, at a step that reads no constant, custom operation or call. -/
  | none
  /-- The constant of a constant step. -/
  | const (v : Value R)
  /-- The registered custom operation of a custom step. -/
  | custom (c : CustomOp R)
  /-- The implementation of a call. -/
  | call (c : Call R)

/-- The payload of a typed program: the content of each step and the device the program runs on,
which its platform steps read. -/
structure Payload (R : Machine) where
  /-- The content of each step. -/
  contents : Array (Content R)
  /-- The device the program runs on. -/
  device : Backend.Device := .cpu

/-- The content of step `i`, nothing past the last step. -/
def Payload.content {R : Machine} (P : Payload R) (i : Nat) : Content R :=
  P.contents[i]?.getD .none

/-- The constant of step `i`, if its content is one. -/
def Payload.const? {R : Machine} (P : Payload R) (i : Nat) : Option (Value R) :=
  match P.content i with
  | .const v => some v
  | _ => none

/-- The custom operation of step `i`, if its content is one. -/
def Payload.custom? {R : Machine} (P : Payload R) (i : Nat) : Option (CustomOp R) :=
  match P.content i with
  | .custom c => some c
  | _ => none

/-- The implementation of the call of step `i`, if its content is one. -/
def Payload.call? {R : Machine} (P : Payload R) (i : Nat) : Option (Call R) :=
  match P.content i with
  | .call c => some c
  | _ => none

/-- Registered implementations: custom operations by their wire name, calls by name. -/
structure Env (R : Machine) where
  /-- The custom operations. -/
  custom : String → Option (CustomOp R)
  /-- The calls. -/
  call : Lean.Name → Option (Call R)

/-- The check of a payload against a program: one content per step, a constant exactly at each
constant step with the step's type, a custom operation exactly at each custom step with the step's
scalar, input shapes and output shape, a call exactly at each call step with the declared
signature and result type, and nothing at every other step. -/
def Payload.check {R : Machine} (P : Payload R) (p : Program) : Except String Unit := do
  unless P.contents.size = p.nodes.size do
    throw s!"IR payload: {P.contents.size} contents for {p.nodes.size} steps"
  for i in [0:p.nodes.size] do
    match p.nodes[i]? with
    | some n => do
        match n.step, n.step.custom?, P.content i with
        | .node (.const port), _, .const v =>
            unless v.type = PortType.ofPort n.scalar port do
              throw s!"IR payload: step {i}: a constant of another type"
        | .node (.const _), _, _ => throw s!"IR payload: step {i}: no constant"
        | _, some (_, inputs, output), .custom c =>
            unless some c.scalar = n.scalar && c.inputs = inputs && c.output = output do
              throw s!"IR payload: step {i}: a custom operation of another scalar or interface"
        | _, some _, _ => throw s!"IR payload: step {i}: no custom operation"
        | .call _ _ signature port, _, .call c =>
            unless c.inputs = signature && c.output = PortType.ofPort n.scalar port do
              throw s!"IR payload: step {i}: a call of another signature"
        | .call .., _, _ => throw s!"IR payload: step {i}: no call"
        | _, _, .none => pure ()
        | _, _, _ => throw s!"IR payload: step {i}: a constant, custom operation or call for a \
            step that reads none"
    | none => pure ()

namespace Machine

/-- The storage of the entries of an element type: the runtime's at a scalar type, Lean's at
Booleans and integer words. -/
@[instance_reducible]
def entryStorage (R : Machine) : (d : DType) → Storage (Entry R.Carrier d)
  | .bool => inferInstanceAs (Storage Bool)
  | .integer _ (some width) => inferInstanceAs (Storage (BitVec width))
  | .integer signed none => R.storage (.integer signed none)
  | .context => R.storage .context
  | .binary format => R.storage (.binary format)
  | .decimal format => R.storage (.decimal format)
  | .posit bits => R.storage (.posit bits)
  | .rational => R.storage .rational
  | .real => R.storage .real
  | .complex component => R.storage (.complex component)
  | .named name parameters => R.storage (.named name parameters)

/-- At a scalar element type the entries are the runtime's carrier, with its storage. -/
theorem entry_carrier (R : Machine) {d : DType} (h : d.isScalar = true) :
    (⟨Entry R.Carrier d, R.entryStorage d⟩ : Σ α : Type, Storage α) =
      ⟨R.Carrier d, R.storage d⟩ := by
  cases d with
  | bool => simp [DType.isScalar] at h
  | integer _ width => simp [DType.isScalar] at h
  | _ => rfl

/-- The conversion of every entry of a tensor of `source` entries to `target`, in row-major order,
the conversion flags merged. -/
def castTensor (R : Machine) (source target : DType) (rounding : IEEERoundingMode) {s : Shape}
    (x : @Tensor (Entry R.Carrier source) s (R.entryStorage source)) :
    Except String (@Tensor (Entry R.Carrier target) s (R.entryStorage target) × ConversionStatus) :=
  letI := R.entryStorage source
  letI := R.entryStorage target
  let compute : StateT ConversionStatus (Except String) (Tensor (Entry R.Carrier target) s) :=
    Tensor.generateFlatM s fun index => do
      let value := Tensor.getFlat x index
      let (converted, flags) ← R.cast source target rounding value
      modify fun accumulated => accumulated.merge flags
      pure converted
  compute.run {}

end Machine

/-- A tensor transported along an equality of carriers with their storage. -/
def transportTensor {a b : Σ α : Type, Storage α} (h : a = b) {s : Shape} (x : @Tensor a.1 s a.2) :
    @Tensor b.1 s b.2 :=
  h ▸ x

/-- Transporting a tensor back along an equality of carriers undoes transporting it. -/
@[simp] theorem transportTensor_symm {a b : Σ α : Type, Storage α} (h : a = b) {s : Shape}
    (x : @Tensor a.1 s a.2) : transportTensor h.symm (transportTensor h x) = x := by
  subst h
  rfl

/-- Transporting a tensor along two equalities transports it along their composite. -/
@[simp] theorem transportTensor_transportTensor {a b c : Σ α : Type, Storage α}
    (h : a = b) (h' : b = c)
    {s : Shape} (x : @Tensor a.1 s a.2) :
    transportTensor h' (transportTensor h x) = transportTensor (h.trans h') x := by
  subst h h'
  rfl

/-- Transporting a tensor along an equality of a carrier with itself keeps it. -/
@[simp] theorem transportTensor_self {a : Σ α : Type, Storage α} (h : a = a) {s : Shape}
    (x : @Tensor a.1 s a.2) : transportTensor h x = x :=
  rfl

/-- Converting the entries of a tensor transported along an equality of carriers, by a
conversion that agrees with another up to transports, is converting the tensor's entries by the
other and transporting the result. -/
theorem convert_transportTensor {a b c e : Σ α : Type, Storage α} (ha : a = c) (hb : b = e)
    {s : Shape} (f : a.1 → Except String (b.1 × ConversionStatus))
    (g : c.1 → Except String (e.1 × ConversionStatus))
    (hfg : ∀ x, g (cast (congrArg Sigma.fst ha) x) =
      (f x).map fun (y, flags) => (cast (congrArg Sigma.fst hb) y, flags))
    (x : @Tensor a.1 s a.2) :
    (letI := c.2
     letI := e.2
     (Tensor.generateFlatM s fun index => do
        let value := Tensor.getFlat (transportTensor ha x) index
        let (converted, flags) ← g value
        modify fun accumulated => accumulated.merge flags
        pure converted : StateT ConversionStatus (Except String) (Tensor e.1 s)).run {}) =
      (letI := a.2
       letI := b.2
       (Tensor.generateFlatM s fun index => do
          let value := Tensor.getFlat x index
          let (converted, flags) ← f value
          modify fun accumulated => accumulated.merge flags
          pure converted : StateT ConversionStatus (Except String) (Tensor b.1 s)).run {}).map
        fun (y, flags) => (transportTensor hb y, flags) := by
  subst ha hb
  obtain rfl : g = f := funext fun x => (hfg x).trans (by cases f x <;> rfl)
  exact (congrFun Except.map_id _).symm

namespace Value

variable {R : Machine}

/-- The value as an erased value at the scalar `d`, with its port and tensor. A value at a value,
frozen or detached port reads only at its own scalar, and a Boolean, integer or index value reads
at any. -/
def toErased (v : Value R) (d : Option DType) :
    Except String (@ErasedValue (R.CarrierAt d) (R.storageAt d)) :=
  match v with
  | ⟨⟨⟨.index bounds, s⟩, _⟩, x⟩ => pure ⟨.index bounds s, x⟩
  | ⟨⟨⟨.bool, s⟩, _⟩, x⟩ => pure ⟨.bool s, x⟩
  | ⟨⟨⟨.integer signed width, s⟩, _⟩, x⟩ => pure ⟨.integer signed width s, x⟩
  | ⟨⟨p, e⟩, x⟩ =>
      if h : e = d then pure (h ▸ (⟨p, x⟩ : @ErasedValue (R.CarrierAt e) (R.storageAt e)))
      else throw s!"IR: a value at {repr e} read at {repr d}"

/-- The value of an erased value at the scalar `d`. -/
def ofErased (d : Option DType) : @ErasedValue (R.CarrierAt d) (R.storageAt d) → Value R
  | ⟨⟨.index bounds, s⟩, x⟩ => ⟨⟨.index bounds s, none⟩, x⟩
  | ⟨⟨.bool, s⟩, x⟩ => ⟨⟨.bool s, none⟩, x⟩
  | ⟨⟨.integer signed width, s⟩, x⟩ => ⟨⟨.integer signed width s, none⟩, x⟩
  | ⟨p, x⟩ => ⟨⟨p, d⟩, x⟩

/-- The value of an erased value has the type of its port at the scalar. -/
theorem type_ofErased (d : Option DType) (w : @ErasedValue (R.CarrierAt d) (R.storageAt d)) :
    (ofErased d w).type = PortType.ofPort d w.1 := by
  rcases w with ⟨⟨dt, s⟩, x⟩
  cases dt <;> rfl

/-- The entries of a Boolean, integer or scalar value as entries of its element type. -/
def entries (v : Value R) :
    Except String (Σ d : DType, Σ s : Shape, @Tensor (Entry R.Carrier d) s (R.entryStorage d)) :=
  match v with
  | ⟨⟨⟨.bool, s⟩, _⟩, x⟩ => pure ⟨.bool, s, x⟩
  | ⟨⟨⟨.integer signed width, s⟩, _⟩, x⟩ => pure ⟨.integer signed (some width), s, x⟩
  | ⟨⟨⟨.index _, _⟩, _⟩, _⟩ => throw "IR: a conversion of indices"
  | ⟨⟨⟨_, _⟩, none⟩, _⟩ => throw "IR: a value without a scalar"
  | ⟨⟨⟨.value, s⟩, some d⟩, x⟩ | ⟨⟨⟨.frozen, s⟩, some d⟩, x⟩
  | ⟨⟨⟨.detached, s⟩, some d⟩, x⟩ =>
      if h : d.isScalar then
        pure ⟨d, s, transportTensor (R.entry_carrier h).symm
          (x : @Tensor (R.Carrier d) s (R.storage d))⟩
      else throw s!"IR: {d} is a port sort, not a scalar"

/-- The value of type `t` holding entries of `target` of shape `s`, where `t` is a Boolean,
integer or scalar port of that element type and shape. -/
def ofEntries (t : PortType) (target : DType) {s : Shape}
    (y : @Tensor (Entry R.Carrier target) s (R.entryStorage target)) : Except String (Value R) :=
  if hs : t.port.shape = s then
    match t, target, hs, y with
    | ⟨⟨.bool, _⟩, _⟩, .bool, rfl, y => pure ⟨⟨.bool _, none⟩, y⟩
    | ⟨⟨.integer signed width, _⟩, _⟩, .integer signed' (some width'), rfl, y =>
        if h : signed = signed' ∧ width = width' then by
          obtain ⟨rfl, rfl⟩ := h
          exact pure ⟨⟨.integer signed width _, none⟩, y⟩
        else throw "IR: a conversion to another integer type"
    | ⟨⟨.value, _⟩, some d⟩, target, rfl, y =>
        if h : target = d ∧ d.isScalar then by
          obtain ⟨rfl, hd⟩ := h
          exact pure ⟨⟨.value _, some target⟩, (transportTensor (R.entry_carrier hd) y :
            @Tensor (R.Carrier target) _ (R.storage target))⟩
        else throw "IR: a conversion to another scalar"
    | _, _, _, _ => throw "IR: a conversion to a port without its element type"
  else throw "IR: a conversion changes the shape"

/-- Entries of an element type and shape make a value of the type of that element type and
shape, whose entries they are. -/
theorem ofEntries_ofDType {d : DType} {s : Shape} {τ : Program.PortType}
    (hτ : Program.PortType.ofDType? d s = some τ)
    (y : @Tensor (Program.Entry R.Carrier d) s (R.entryStorage d)) :
    ∃ w, Value.ofEntries τ d y = .ok w ∧ w.type = τ ∧ w.entries = .ok ⟨d, s, y⟩ := by
  unfold Program.PortType.ofDType? at hτ
  split at hτ
  · cases hτ
    exact ⟨⟨⟨.bool s, none⟩, y⟩, by simp [Value.ofEntries, pure, Except.pure], rfl, rfl⟩
  · split at hτ
    · cases hτ
      rename_i signed width _
      exact ⟨⟨⟨.integer signed width s, none⟩, y⟩, by simp [Value.ofEntries, pure, Except.pure],
        rfl, rfl⟩
    · cases hτ
  · split at hτ
    · cases hτ
      rename_i hd
      refine ⟨⟨⟨.value s, some d⟩, transportTensor (R.entry_carrier hd) y⟩,
        by simp [Value.ofEntries, hd, pure, Except.pure], rfl, ?_⟩
      simp [Value.entries, hd, pure, Except.pure]
    · cases hτ

/-- A value of the type of an element type and shape is made back from its entries. -/
theorem ofEntries_entries {w : Value R} {d : DType} {s : Shape}
    {y : @Tensor (Program.Entry R.Carrier d) s (R.entryStorage d)}
    (hτ : Program.PortType.ofDType? d s = some w.type) (he : w.entries = .ok ⟨d, s, y⟩) :
    Value.ofEntries w.type d y = .ok w := by
  obtain ⟨τ, x⟩ := w
  simp only at hτ ⊢
  unfold Program.PortType.ofDType? at hτ
  split at hτ
  · cases hτ
    simp [Value.entries, pure, Except.pure] at he
    subst he
    simp [Value.ofEntries, pure, Except.pure]
  · split at hτ
    · cases hτ
      simp [Value.entries, pure, Except.pure] at he
      subst he
      simp [Value.ofEntries, pure, Except.pure]
    · cases hτ
  · split at hτ
    · cases hτ
      rename_i hd
      simp [Value.entries, hd, pure, Except.pure] at he
      subst he
      simp [Value.ofEntries, hd, pure, Except.pure]
    · cases hτ

end Value

/-- The outputs of operator `o` of step `i` at the scalar `d`, without arithmetic: its storage
forward after its attribute check and the reading of its inputs, or an error where it has none. -/
def runStorage (R : Machine) (i : Nat) (d : Option DType) {ins outs : List Port}
    (o : Op ins outs) (inputs : List (@ErasedValue (R.CarrierAt d) (R.storageAt d))) :
    Except String (List (@ErasedValue (R.CarrierAt d) (R.storageAt d))) := do
  letI := R.storageAt d
  do
  let some f := o.storageForward? |
    throw s!"IR: step {i} ({(Op.encode ⟨_, _, o⟩).tag}): no arithmetic at {repr d} \
      and no rule without arithmetic"
  o.check
  let xs ← Port.Values.ofErased ins inputs
  pure (Port.Values.toErased outs (← f _ xs))

/-- The outputs of the operator of step `i` at the scalar `d` on the outputs `refs` of earlier
steps, which are read first. A custom operation runs its checked program. Another operator is
invoked at the scalar's arithmetic and capabilities after the operator-level stages of every
checked runner (`Op.checkedRule`), its attributes and then its rule, and where it has no rule there
(a capability it reads is absent or does not fit) the error names the step, the operator and the
scalar. Without arithmetic, or without a scalar, the operator runs its storage forward. -/
def runOp (R : Machine) (P : Payload R) (earlier : Array (List (Value R))) (i : Nat)
    (refs : Array Ref) :
    (d : Option DType) → Operator →
    Except String (List (@ErasedValue (R.CarrierAt d) (R.storageAt d)))
  | some e, ⟨_, _, .custom name shapes output⟩ => do
      let some c := P.custom? i |
        throw s!"IR: custom {name}: no checked program for step {i}"
      if h : c.scalar = e then
        letI := R.storage e
        do
        let values ← refs.mapM fun r => do
            ErasedValue.toSomeTensor (← (← r.read earlier).toErased (some e))
        pure [⟨.value output, ← customOutput (h ▸ c.program) name shapes output values⟩]
      else throw s!"IR: custom {name}: a program at another scalar for step {i}"
  | some e, ⟨_, _, o⟩ => do
      let inputs ← refs.toList.mapM fun r => do (← r.read earlier).toErased (some e)
      match R.arithmetic e with
      | some ctx =>
          letI := R.storage e
          letI := ctx
          letI := R.capabilities e
          do
          let _ ← o.checkedRule (α := R.Carrier e)
            s!"IR: step {i} ({(Op.encode ⟨_, _, o⟩).tag}): no rule at {e}"
          o.invoke (pure inputs)
      | none => runStorage R i (some e) o inputs
  | none, ⟨_, _, o⟩ => do
      let inputs ← refs.toList.mapM fun r => do (← r.read earlier).toErased none
      runStorage R i none o inputs

/-- The outputs of step `i` from the arguments and the outputs of earlier steps, with the flags a
conversion or a call raises. An input reads its argument and a constant its payload value at its
port (`Port.read`), an operator runs by `runOp`, a conversion converts every entry with `R.cast`, a
call runs the payload's implementation, whose result must have the step's type, and a platform step
gives the position of its choice for the payload's device (`Step.platformChoice`). A pullback runs
`Op.pullback` at its scalar's arithmetic and capabilities, and fails where the scalar has none. An
assertion gives its value where its Boolean holds and fails with its message where it does not. -/
def step (R : Machine) (P : Payload R) (args : Array (Value R))
    (earlier : Array (List (Value R))) (i : Nat) :
    Step → Except String (List (Value R) × ConversionStatus)
  | .node (.input k port) => do
      let some a := args[k]? | throw s!"IR: no input {k}"
      letI := R.storageAt (p.scalar i)
      do
      let x ← port.read (← a.toErased (p.scalar i))
      pure ([Value.ofErased (p.scalar i) ⟨port, x⟩], {})
  | .node (.const port) => do
      let some a := P.const? i | throw s!"IR: no constant for step {i}"
      letI := R.storageAt (p.scalar i)
      do
      let x ← port.read (← a.toErased (p.scalar i))
      pure ([Value.ofErased (p.scalar i) ⟨port, x⟩], {})
  | .node (.op o refs) => do
      let results ← runOp R P earlier i refs (p.scalar i) o
      pure (results.map (Value.ofErased (p.scalar i)), {})
  | .cast rounding r port => do
      let ⟨source, _, x⟩ ← (← r.read earlier).entries
      let t := PortType.ofPort (p.scalar i) port
      let some target := t.dtype? | throw s!"IR: step {i}: a conversion without a target scalar"
      let (y, flags) ← R.castTensor source target rounding x
      pure ([← Value.ofEntries t target y], flags)
  | .call name refs _ port => do
      let some c := P.call? i | throw s!"IR: no implementation of {name} for step {i}"
      let (v, flags) ← c.run (← refs.mapM (·.read earlier))
      unless v.type = PortType.ofPort (p.scalar i) port do
        throw s!"IR: step {i}: {name} returned a value of another type"
      pure ([v], flags)
  | .platform choices => do
      let some k := Step.platformChoice choices P.device
        | throw s!"IR: step {i}: no choice for the device {P.device.cliName}"
      pure ([⟨⟨Step.platformPort, none⟩,
        (Tensor.scalar (BitVec.ofNat 32 k) : Tensor (BitVec 32) [])⟩], {})
  | .pullback ⟨_, _, o⟩ refs cotangents => do
      let some e := p.scalar i | throw s!"IR: step {i}: a pullback without a scalar"
      let read (r : Ref) := do (← r.read earlier).toErased (some e)
      let inputs ← refs.toList.mapM read
      let gs ← cotangents.toList.mapM (·.toList.mapM read)
      let some ctx := R.arithmetic e |
        throw s!"IR: step {i} ({(Op.encode ⟨_, _, o⟩).tag}): a pullback without arithmetic at {e}"
      letI := R.storage e
      letI := ctx
      letI := R.capabilities e
      do
      let results ← o.pullback inputs gs
      pure (results.map (Value.ofErased (some e)), {})
  | .assert holds value _ message => do
      let ⟨⟨.bool, .scalar⟩, x⟩ ← (← holds.read earlier).toErased none
        | throw s!"IR: step {i}: an assertion of a value that is not a Boolean scalar"
      unless Tensor.item x do throw s!"IR: step {i}: {message}"
      pure ([← value.read earlier], {})

/-- Checks the program, the payload and the number of arguments, then runs every step in order,
unused ones included, and returns the outputs of each step with the conversion flags of all the
steps merged. Each step runs by `step`, `Program.step` by default; a caller that changes values
around a step (XLA's emulation flushing subnormals) passes its own. -/
def run (R : Machine) (P : Payload R) (args : Array (Value R))
    (step : Array (List (Value R)) → Nat → Step →
      Except String (List (Value R) × ConversionStatus) := p.step R P args) :
    Except String (Array (List (Value R)) × ConversionStatus) := do
  p.check R
  P.check p
  unless args.size = p.arity do
    throw s!"IR: {args.size} arguments for {p.arity} inputs"
  (runFrom (m := StateT ConversionStatus (Except String)) (fun earlier i n => do
      let (vs, raised) ← liftM (step earlier i n)
      modify (·.merge raised)
      pure vs) #[] (p.nodes.toList.map (·.step))).run {}

/-- The values of the program's outputs, in order, and the conversion flags of its run. -/
def eval (R : Machine) (P : Payload R) (args : Array (Value R)) :
    Except String (List (Value R) × ConversionStatus) := do
  let (values, flags) ← p.run R P args
  pure (← p.outputs.toList.mapM (·.read values), flags)

end IR.Program

end TorchLean
