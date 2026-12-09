/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Layer
public import TorchLean.NN.Functional

/-!
# Operator layers

`op o` is the parameter-free layer of one registered operator `o` with one value input, such as
`op .square`, and `activation k` the layer of an activation kind, which `Activation.Kind.forward`
runs through its registered operator. `sum` adds every entry. `dropout` is inverted dropout
through `Op.dropout` in training mode and the identity in evaluation mode.
-/

@[expose] public section

namespace TorchLean
namespace nn.Layer

open TorchLean.Tensor
open Ops

/--
The parameter-free layer of the registered operator `o` on one value input. Its forward pass is
one `Ops.apply o` call, which returns the value output of `o` and drops any index or Boolean
output after it. `validateConfig` runs `Op.check` on the attributes of `o`, and whether `o` runs
is up to the interpreter. The hypothesis `o.need = .none` supplies the empty capability record at
every scalar type.

PyTorch analogues: the parameter-free modules such as `torch.nn.ReLU`, `torch.nn.Softmax(dim)` and
`torch.nn.Flatten`, written `op .relu`, `op (.softmax d)` and `op (.reshape h)`.
-/
def op {σ τ : Shape} {rest : List Port} (o : Op [.value σ] (.value τ :: rest))
    (h : o.need = .none := by rfl) : Layer σ τ :=
  { kind := (Op.encode ⟨_, _, o⟩).tag
    stateShapes := []
    init := .nil
    validateConfig := o.check
    forward := fun _ {α} _ _ => fun {m} _ _ => fun x =>
      letI : Op.Supported α o :=
        { caps := Op.Need.Supplied.empty.caps
          available := by rw [h]; trivial }
      Ops.apply (m := m) (α := α) o (x, ()) }

/--
Sum-reduce the axes `dims` of the input, every axis when `dims` is `none`, to a scalar at the
defaults (no parameters): `nn.functional.sum`.

PyTorch analogy: `x.sum(dim, keepdim)`, and `x.sum()` at the defaults.
-/
def sum {s : Shape} (dims : Option (List (Fin s.rank)) := none) (keepdim : Bool := false)
    (order : Tensor.ReduceOrder := .leftFold) :
    Layer s (functional.reductionShape s dims keepdim) :=
  { kind := "Sum"
    stateShapes := []
    init := .nil
    forward := fun _ {α} _ _ =>
      fun {m} _ _ =>
        fun x => functional.sum (m := m) (α := α) x dims keepdim order
  }

/--
Dropout layer controlled by `Mode`, with the drop probability `p` of its configuration, which
`validateConfig` requires to be finite and in `[0, 1]`: `nn.functional.dropout x p seed`, in
training in `Mode.train` and the identity in `Mode.eval`. In training it runs `Op.dropout` on a
uniform sample drawn under `seed`, and at the two ends it draws no key: at `p = 0` it returns its
input, and at `p = 1` every entry is `+0`.

PyTorch analogy: `torch.nn.Dropout(p)` / `torch.nn.functional.dropout(x, p, training=...)`.
-/
def dropout {s : Shape} (p : Float) (seed : Nat := 0) : Layer s s :=
  { kind := s!"Dropout(p={p})"
    stateShapes := []
    init := .nil
    validateConfig :=
      if functional.isInUnitInterval p then
        pure ()
      else
        .error s!"Dropout: probability must be finite and in [0, 1], got {p}"
    forward := fun mode {α} _ _ =>
      fun {m} _ _ =>
        fun x => functional.dropout (m := m) (α := α) (s := s) x p seed (training := mode == .train)
  }

/-- The parameter-free layer `functional.narrow x dim start length`: the `length` entries from
`start` along `dim`. PyTorch analogue: `torch.narrow(x, dim, start, length)` as a layer. -/
def narrow {s : Shape} (dim : Fin s.rank) (start length : Nat)
    (h : start + length ≤ s.extent dim) : Layer s (s.set dim length) :=
  { kind := s!"Narrow({dim}, {start}, {length})"
    stateShapes := []
    init := .nil
    forward := fun _ {α} _ _ => fun {m} _ _ => fun x =>
      functional.narrow (m := m) (α := α) x dim start length h }

end nn.Layer
end TorchLean

namespace TorchLean.Activation.Kind

/-- Hardtanh needs `minVal ≤ maxVal`; every other kind is valid. -/
def validate : Activation.Kind → Except String Unit
  | .hardtanh minVal maxVal =>
      if minVal ≤ maxVal then pure ()
      else throw s!"Hardtanh: min {minVal} exceeds max {maxVal}"
  | _ => pure ()

/-- The kind's name in layer descriptions, PyTorch's module name. -/
def name : Activation.Kind → String
  | .relu => "ReLU"
  | .geluTanh => "GELU(approximate='tanh')"
  | .silu => "SiLU"
  | .tanh => "Tanh"
  | .sigmoid => "Sigmoid"
  | .hardtanh minVal maxVal => s!"Hardtanh({minVal}, {maxVal})"
  | .leakyReLU negativeSlope => s!"LeakyReLU({negativeSlope})"
  | .elu alpha => s!"ELU({alpha})"

/-- The activation of `x` by its registered operator: `Op.relu`, `Op.gelu .tanh`, `Op.silu`,
`Op.tanh` and `Op.sigmoid`, and for the kinds with parameters `Op.clamp`, `Op.leakyReLU` and
`Op.elu` with the parameters as frozen scalars (ELU's two scales one). -/
def forward {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Ops (m := m) (α := α)] [Functor m] {s : Shape}
    (k : Activation.Kind) (x : Ops.Ref (m := m) (α := α) s) : m (Ops.Ref (m := m) (α := α) s) :=
  match k with
  | .relu => Ops.apply (m := m) (α := α) (.relu (s := s)) (x, ())
  | .geluTanh => Ops.apply (m := m) (α := α) (.gelu (s := s) .tanh) (x, ())
  | .silu => Ops.apply (m := m) (α := α) (.silu (s := s)) (x, ())
  | .tanh => Ops.apply (m := m) (α := α) (.tanh (s := s)) (x, ())
  | .sigmoid => Ops.apply (m := m) (α := α) (.sigmoid (s := s)) (x, ())
  | .hardtanh minVal maxVal => Ops.apply (m := m) (α := α) (.clamp (s := s))
      (x, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar (minVal : α))),
        .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar (maxVal : α))), ())
  | .leakyReLU negativeSlope => Ops.apply (m := m) (α := α) (.leakyReLU (s := s))
      (x, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar (negativeSlope : α))), ())
  | .elu alpha => Ops.apply (m := m) (α := α) (.elu (s := s))
      (x, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar (alpha : α))),
        .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar (1 : α))),
        .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar (1 : α))), ())

end TorchLean.Activation.Kind

namespace TorchLean.nn.Layer

/-- The parameter-free layer of an activation kind, `Activation.Kind.forward`. PyTorch analogues:
`torch.nn.ReLU`, `GELU(approximate='tanh')`, `SiLU`, `Tanh`, `Sigmoid`, `Hardtanh`, `ReLU6`,
`LeakyReLU` and `ELU`. -/
def activation {s : Shape} (k : Activation.Kind) : Layer s s :=
  { kind := k.name
    stateShapes := []
    init := .nil
    validateConfig := k.validate
    forward := fun _ {α} _ _ => fun {m} _ _ => fun x => k.forward (m := m) (α := α) x }

end TorchLean.nn.Layer
