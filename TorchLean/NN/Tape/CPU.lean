/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Tape
public import TorchLean.Tensor.SomeTensor

/-!
# CPU tape values

The eager CPU tape is `Tape (Tape.Value α)`: the one tape of `TorchLean.NN.Tape`, storing at each
position an erased port value (`Tape.Value`): a shape-erased tensor of the scalar
(`TorchLean.SomeTensor α`), or the data of an index, Boolean or integer output with its port. A
gradient is a tensor of the scalar: `GradValue` adds and checks tensors and refuses data, and
`GradZero` gives the zero tensor of a value's shape. `Tape.requireValue`, `Tape.requireData` and
`Tape.requireGrad` read a node's tensor, a node's data at a port and an upstream gradient. The
typed-graph lowering (`TorchLean.NN.Tape.Lowering`) builds tapes of `SomeTensor α` itself, whose
contexts hold scalar tensors only; `SomeTensor α` keeps its instances for them.

Design goals:
- Works for arbitrary `Tensor α s` shapes using `TorchLean.SomeTensor` values.
- Supports DAGs (shared subexpressions): gradients are accumulated by summation.
- Preserves typed tensors at operator boundaries and reports dynamic shape mismatches as errors.

Analytic correctness theorems for supported operations, stated over `ℝ`, live in modules such as
`TorchLean.NN.FDeriv` and those under `TorchLean/NN/Op/Pointwise/` and
`TorchLean/NN/Tape/Lowering/`. `TorchLean.NN.Tape.Apply.Correctness` proves what the CPU tape
records for each registered operator, at any scalar, and runtime checks cover the rest of the
integration between those operations and the tape. The eager session of `TorchLean.NN.Session` and
the modules under `TorchLean/NN/Session/` hold the imperative frontend over this engine.

References (PyTorch / background reading):
- PyTorch docs: `torch.autograd` and "Autograd mechanics":
  https://pytorch.org/docs/stable/autograd.html https://pytorch.org/docs/stable/notes/autograd.html
- "micrograd" (small autograd engine, useful for intuition): https://github.com/karpathy/micrograd
-/

@[expose] public section


namespace TorchLean

open TorchLean.Tensor

namespace SomeTensor

/--
Accumulate two packed tensors by elementwise addition, with a dynamic shape check.

When two paths send gradients to the same parent, the CPU sweeps sum them with this function,
which is how the tape supports DAGs.
-/
def add {α : Type} [Storage α] [Add α]
  (a b : SomeTensor α) : Result (SomeTensor α) := by
  if h : a.shape = b.shape then
    let b' : Tensor α a.shape := b.cast h.symm
    exact .ok (SomeTensor.ofTensor (a.tensor + b'))
  else
    exact .error "autograd: gradient shape mismatch during accumulation"

end SomeTensor

/-- CPU gradients are shape-erased tensors, with no device checks, so `check` keeps its default. -/
instance {α : Type} [Storage α] [Add α] : GradValue (SomeTensor α) where
  shape v := v.shape
  retag g _ h := SomeTensor.ofTensor (g.cast h)
  add := SomeTensor.add

/-- The CPU zero gradient of a value. -/
instance {α : Type} [Storage α] [Zero α] : GradZero (SomeTensor α) where
  zerosLike v := SomeTensor.ofTensor (Tensor.full v.shape (0 : α))

/-- The gradient shape of a CPU gradient is its tensor shape. -/
@[simp] theorem GradValue.shape_someTensor {α : Type} [Storage α] [Add α]
    (v : SomeTensor α) : GradValue.shape v = v.shape := rfl

/-- Retagging a CPU gradient casts its tensor to the shape of `v`. -/
@[simp] theorem GradValue.retag_someTensor {α : Type} [Storage α] [Add α]
    (g v : SomeTensor α) (h : GradValue.shape g = GradValue.shape v) :
    GradValue.retag g v h = SomeTensor.ofTensor (g.cast h) := rfl

/-- The device check of a CPU gradient succeeds. -/
@[simp] theorem GradValue.check_someTensor {α : Type} [Storage α] [Add α]
    (g v : SomeTensor α) : GradValue.check g v = .ok () := rfl

/-- CPU gradients are summed with `SomeTensor.add`. -/
@[simp] theorem GradValue.add_someTensor {α : Type} [Storage α] [Add α]
    (a b : SomeTensor α) : GradValue.add a b = SomeTensor.add a b := rfl

/-- The CPU zero gradient of `v` is the zero tensor of its shape. -/
@[simp] theorem GradZero.zerosLike_someTensor {α : Type} [Storage α] [Zero α]
    (v : SomeTensor α) :
    GradZero.zerosLike v = SomeTensor.ofTensor (Tensor.full v.shape (0 : α)) := rfl

/-- A value of the eager CPU tape: a tensor of the scalar, which a gradient can reach, or the data
`x` of an index, Boolean or integer output at its port `p`, which no gradient reaches. -/
inductive Tape.Value (α : Type) [Storage α] where
  /-- A tensor of the scalar. -/
  | tensor (x : SomeTensor α)
  /-- The data of the port `p`. -/
  | data (p : Port) (x : p.Carrier α)

namespace Tape.Value

variable {α : Type} [Storage α]

/-- The tensor `x` as a tape value. -/
@[simp] abbrev ofTensor {s : Shape} (x : Tensor α s) : Tape.Value α :=
  .tensor (SomeTensor.ofTensor x)

/-- The shape of a value: the tensor's, or the port's. -/
def shape : Tape.Value α → Shape
  | .tensor x => x.shape
  | .data p _ => p.shape

/-- The error of a data value where a gradient is expected. -/
def dataGradient : String := "autograd: a data value has no gradient"

/-- `g` at the shape of `v`, for two tensors of one shape; any other `g` unchanged. -/
def retag : (g v : Tape.Value α) → g.shape = v.shape → Tape.Value α
  | .tensor g, .tensor _, h => .tensor (SomeTensor.ofTensor (g.cast h))
  | g, _, _ => g

/-- The sum of two tensor gradients (`SomeTensor.add`); data is an error. -/
def add [Add α] : Tape.Value α → Tape.Value α → Result (Tape.Value α)
  | .tensor a, .tensor b => .tensor <$> SomeTensor.add a b
  | _, _ => throw dataGradient

/-- A value as a tensor: the tensor itself, and the zero tensor of the port's shape for data, which
is what a dense sweep's gradient of a data node is, since no gradient reaches one (the sweeps give
every node `GradZero.zerosLike` of its value, a tensor, when nothing reached it). -/
def toSomeTensor [Zero α] : Tape.Value α → SomeTensor α
  | .tensor x => x
  | .data p _ => SomeTensor.ofTensor (Tensor.full p.shape (0 : α))

end Tape.Value

/-- CPU gradients are tensors of the scalar: a data value is neither a gradient nor a value with
one, and the sweeps never reach a data node, which needs no gradient. -/
instance {α : Type} [Storage α] [Add α] : GradValue (Tape.Value α) where
  shape := Tape.Value.shape
  retag := Tape.Value.retag
  check
    | .tensor _, .tensor _ => pure ()
    | _, _ => throw Tape.Value.dataGradient
  add := Tape.Value.add

/-- The CPU zero gradient of a value: the zero tensor of its shape. -/
instance {α : Type} [Storage α] [Zero α] : GradZero (Tape.Value α) where
  zerosLike v := .tensor (SomeTensor.ofTensor (Tensor.full v.shape (0 : α)))

/-- Two tensor gradients are summed with `SomeTensor.add`. -/
@[simp] theorem GradValue.add_tensor {α : Type} [Storage α] [Add α] (a b : SomeTensor α) :
    GradValue.add (Tape.Value.tensor a) (.tensor b) = .tensor <$> SomeTensor.add a b := rfl

/-- The CPU zero gradient of `v` is the zero tensor of its shape. -/
@[simp] theorem GradZero.zerosLike_value {α : Type} [Storage α] [Zero α] (v : Tape.Value α) :
    GradZero.zerosLike v = .tensor (SomeTensor.ofTensor (Tensor.full v.shape (0 : α))) := rfl

/-!
## Typed reads

`Tape.requireValue` and `Tape.requireGrad` read a node value and an upstream gradient at the shape
an operation expects, and fail on a mismatch.
-/

namespace Tape

/--
Read a typed tensor value from a tape node id.

It is the main dynamic check of the eager runtime, and fails if the id is invalid or the stored
runtime shape differs from the expected dependent shape `s`.
-/
def requireValue {α : Type} [Storage α] {s : Shape}
  (t : Tape (Value α)) (id : Nat) : Result (Tensor α s) := by
  match t.getValue? id with
  | none => exact .error "autograd: invalid node id"
  | some (.tensor any) =>
    if h : any.shape = s then
      exact .ok (any.cast h)
    else
      exact .error "autograd: shape mismatch"
  | some (.data _ _) => exact .error "autograd: a data node where a tensor is expected"

/-- Read the data of port `p` from a tape node id: the node must hold data of that port. -/
def requireData {α : Type} [Storage α] (t : Tape (Value α)) (p : Port) (id : Nat) :
    Result (p.Carrier α) :=
  match t.getValue? id with
  | none => .error "autograd: invalid node id"
  | some (.tensor _) => .error "autograd: a tensor node where data is expected"
  | some (.data q x) =>
    if h : q = p then .ok (h ▸ x)
    else .error s!"autograd: data of port {repr q} where {repr p} is expected"

/--
Read a typed upstream gradient tensor from a tape value.

The backward analogue of `Tape.requireValue`: it checks that the upstream gradient is a tensor of
the expected shape `τ` and then performs the dependent cast.
-/
def requireGrad {α : Type} [Storage α] {τ : Shape} :
    (dLdyAny : Value α) → Result (Tensor α τ)
  | .tensor dLdyAny =>
    if h : dLdyAny.shape = τ then .ok (dLdyAny.cast h)
    else .error "autograd: upstream gradient shape mismatch"
  | .data _ _ => .error Value.dataGradient

