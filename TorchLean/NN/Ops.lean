/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce
public import TorchLean.Tensor.Layers.Pooling
public import TorchLean.Tensor.Conversion
public import TorchLean.Tensor.Numeric.InverseTrig
public import TorchLean.NN.Curried
public import TorchLean.Tensor.TensorPack
public import TorchLean.Tensor.Op.Args
public import TorchLean.Tensor.Op.Need
public import TorchLean.NN.StateRole

/-!
# Backend Operation Interface

`Ops` supplies the tensor primitives for models shared by eager and typed graph execution.
`Ref` and `DataRef` are the reference types of the interpreter. `applyAll` runs or records a
registered operator (`TorchLean.Op`) from one argument per input port (`TorchLean.Port.Args`), at a
scalar that has the capability the operator needs (`TorchLean.Op.Supported`), and returns every
output (`TorchLean.Port.Outs`): a reference at a value output and data at an index, Boolean or
integer output. `Ops.apply` is its value output, for an operator whose first output is a value.
The type of `applyAll` asks only for that capability, so an interpreter fails with an error on an
operator it does not support. The typed graph, the eager CPU tape and the checked pure
interpreter do not support an operator without a rule in `Op.rule?` (`.custom`). The eager CUDA
tape does not support one without a CUDA entry for its attributes, from LibTorch or generated
(`.gelu` has one at `.tanh` only). The verifier recorder (`TorchLean.IR.record`) does not support
one without a rule in the table (`Op.isRuleAdmissible`) or whose rule reads an optional
capability.

`applyRandom` is `Ops.apply` on a random operator (`TorchLean.Op.Random`) at the interpreter's next
random key, `atomic` runs several recordings as one tape transaction, and `fail` reports an error
in the interpreter's own way.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

/--
Tensor operations shared by eager and typed graph execution.

A model is polymorphic over this class. Eager instances execute and record a tape, and typed graph
instances build reusable graph data. Each must preserve the corresponding operator's forward and
VJP semantics. The pure instance at `Id` (Ops/Pure.lean) is a total denotation, not a
checked interpreter; the one at `Except String` beside it is the checked pure interpreter.
`applyAll` takes any registered operator and its port arguments and returns all its outputs. The
eager instance on its CPU tape, the typed-graph instance and the checked pure interpreter run its
rule `Op.rule?` with the call site's capability record `supported.caps` (the eager CUDA tape runs
the operator's selected CUDA entry, LibTorch's or a generated one). The verifier recorder lowers
only operators of its fragment whose lowering reads no optional capability.
-/
class Ops (m : Type → Type) (α : Type) [Storage α] [Context α] where
  /-- A differentiable tensor handle, indexed by its shape. -/
  Ref : Shape → Type
  /-- Backend representation of non-differentiable tensor data. -/
  DataRef : (β : Type) → [Storage β] → Shape → Type
  /-- Lift fixed non-differentiable data into the backend representation. -/
  dataConst : {β : Type} → [Storage β] → {s : Shape} → (x : Tensor β s) → DataRef β s
  /-- Apply a pure transformation to non-differentiable data. -/
  mapData : {β γ : Type} → [Storage β] → [Storage γ] → {s₁ s₂ : Shape} →
      (f : Tensor β s₁ → Tensor γ s₂) → (x : DataRef β s₁) → DataRef γ s₂
  /--
  Run a layer's buffer update (`nn.BufferEffect.afterForward`) on its state references, whose roles
  are given, and its actual forward input: read the state, run the update, a program of this
  interpreter that receives the interpreter's lift of `IO` actions and its host reader of
  references, and write the entries of the result at the buffers (`StateRole.buffer`) back to their
  storage, leaving the recorded values that differentiation reads unchanged. Only the eager runtime
  has this hook, and runs the update with its own operators. The pure interpreter, the typed graph
  builder and the IR recorder interpret the value of a forward only.
  -/
  updateBuffers? : Option ({ss : List Shape} → {s : Shape} → StateRoles ss → Pack Ref ss → Ref s →
    (((∀ {β : Type}, IO β → m β) → (∀ {t : Shape}, Ref t → m (Tensor α t)) → Pack Ref ss →
      Ref s → m (Pack Ref ss))) → m Unit) := none
  /--
  The rescaled retry of the statistics of rows as one step of the interpreter: from rows
  `x : [c, n]` and the plain mean and two-pass population variance of each row,
  `some (mean, variance)` where each plain value that is not finite becomes, where the row's largest
  magnitude `max |x|` is finite, its value from the row scaled by that magnitude, and every other
  value is kept (the steps are those of `BatchNorm.runningStatistics`). `none` leaves the steps to
  the caller, who runs them with `applyAll`. The eager runtime answers on a CUDA session with one
  device kernel (`LibTorch.Buffer.rescaledMoments`) and on the CPU with `none`; the other
  interpreters have no such step.
  -/
  rescaledMoments? : Option ({c n : Nat} → Ref [c, n] → Ref [c] → Ref [c] →
    m (Option (Ref [c] × Ref [c]))) := none
  /-- Record a fixed tensor value. -/
  const : {s : Shape} → (t : Tensor α s) → m (Ref s)
  /-- Inspect a scalar for eager control flow. The comparison is not differentiated, and the tape
  records only the selected branch. Static graph builders reject this dynamic observation. -/
  observe : Ref Shape.scalar → m α
  /-- Run or record the registered operator `op` on `args` and return its outputs: a reference at
  each value output and data at each index, Boolean or integer output. The eager instance on its
  CPU tape and the typed-graph instance run `Op.rule?` with the call site's capability record
  `supported.caps`. The eager CUDA tape runs the operator's LibTorch entry. The verifier recorder
  does not read that record: it records only operators with a rule in the table whose rule reads no
  optional capability (`TorchLean.IR.record`), and fails on the others. -/
  applyAll {ins outs : List Port} (op : Op ins outs) [supported : Op.Supported α op]
      (args : Port.Args Ref (Port.FrozenArg Ref (DataRef α)) ins DataRef) :
      m (Port.Outs Ref outs DataRef)
  /-- `Ops.apply` on the random operator `op` at the next key of the interpreter's stream under
  `seed`. The pure instance, which keeps no stream, uses the first key under `seed` on every
  call. -/
  applyRandom {ins : List Port} {s : Shape} (op : Op.Random ins [.value s]) (seed : Nat)
      (args : Port.Args Ref (Port.FrozenArg Ref (DataRef α)) ins DataRef) : m (Ref s)
  /-- Run `act` as one tape transaction. When `act` succeeds, every node it recorded stays on the
  tape: a reshape, a convolution and a reshape stay three nodes. When `act` fails, the eager
  instance restores only its tape, as `Session.atomic` does: the random counter, backend
  selections and the other session state keep what `act` changed. The default is `act` itself, for
  interpreters whose failed recording keeps no state. -/
  atomic {β : Type} (act : m β) : m β := act
  /-- Report the error `message` in the interpreter's own way: an exception of the eager session's
  `IO`, the error of the typed graph builder, of the verifier recorder and of the checked pure
  interpreter. The total denotation at `Id` returns and ignores it, as it ignores every other
  failure. An interpreter layered on another one, such as the forward-mode interpreter `Dual.M`,
  reports through it what only it can see, an operator with no forward rule. -/
  fail : String → m PUnit

/-- The value output of the registered operator `op` on `args`, an operator whose first output is
a value: the first component of `Ops.applyAll`. An index, Boolean or integer output after it is
dropped. The storage and the context are implicit, as in the projections of `Ops`: they are those
of the instance `self`. -/
def Ops.apply {m : Type → Type} {α : Type} {_ : Storage α} {_ : Context α} [self : Ops m α]
    [Functor m] {ins rest : List Port} {s : Shape} (op : Op ins (.value s :: rest))
    [Op.Supported α op]
    (args : Port.Args (Ref (m := m) (α := α)) (Port.FrozenArg (Ref (m := m) (α := α))
      (DataRef (m := m) (α := α) α)) ins (DataRef (m := m) (α := α))) :
    m (Ref (m := m) (α := α) s) :=
  (fun outs => outs.1) <$> Ops.applyAll op args

variable {m : Type → Type} {α : Type} [Storage α] [Context α] [Ops (m := m) (α := α)]

/-- The reference `x` at an equal shape. -/
def Ops.Ref.cast {s t : Shape} (h : s = t) (x : Ref (m := m) (α := α) s) :
    Ref (m := m) (α := α) t :=
  h ▸ x

end TorchLean
