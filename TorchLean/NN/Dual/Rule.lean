/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Dual
public import TorchLean.Tensor.Op.Table.Elementwise

/-!
# Dual numbers against the forward-mode rules

Running the forward of an operator's rule at the dual scalar `Dual α` on dual inputs gives, in the
tangents of its outputs, the operator's registered forward-mode rule `jvp?` at the scalar `α`.
`Port.dualize` pairs one input with its tangent: a value port becomes the dual tensor
`DualTensor.withTangents`, a frozen or detached port takes zero tangents (`Dual.ofPrimal`) and an
index, Boolean or integer port is passed unchanged. `Port.tangentOf` reads the tangent of one
output: `DualTensor.tangent` at a value port and `()` elsewhere. `Port.Values.dualize` and
`Port.Values.tangents` lift them to the inputs and outputs of a rule, and `Op.Rule.DualTangent`
states the agreement.

It holds for every scalar, as an equality of floating-point programs and not only over the reals,
at `sigmoid`, `tanh`, `exp`, `abs`, `sin`, `cos`, `log`, `detach`, `straightThrough`, `neg`, `add`,
`sub`, `mul` and `square` (`Op.dualTangent_sigmoid`, `Op.dualTangent_tanh`, `Op.dualTangent_exp`,
`Op.dualTangent_abs`, `Op.dualTangent_sin`, `Op.dualTangent_cos`, `Op.dualTangent_log`,
`Op.dualTangent_detach`, `Op.dualTangent_straightThrough`, `Op.dualTangent_neg`,
`Op.dualTangent_add`, `Op.dualTangent_sub`, `Op.dualTangent_mul` and `Op.dualTangent_square`, one
tactic proving each). The other arms are not covered here. At `relu`, `softplus`, `silu`,
`reciprocal` and `maximum` the dual instances compute the same derivative by a different program
(the dual quotient `1 / x` against `-x' / x / x`, the dual `max` against `reluDeriv`), so the two
agree only up to rounding or away from a kink; the remaining arms (reductions, movement, linear
algebra, convolution, normalization, attention, losses) carry tensor-level rules that this file does
not reduce.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

namespace Port

variable {α : Type} [Storage α] [Context α]

/-- One input of a rule with its tangent, at the dual scalar: a value port pairs the two
(`DualTensor.withTangents`), a frozen or detached port takes zero tangents and an index, Boolean or
integer port is unchanged. -/
def dualize : (p : Port) → p.Carrier α → p.Tangent α → p.Carrier (Dual α)
  | ⟨.value, _⟩, x, dx => DualTensor.withTangents x dx
  | ⟨.frozen, _⟩, x, _ => Tensor.map Dual.ofPrimal x
  | ⟨.detached, _⟩, x, _ => Tensor.map Dual.ofPrimal x
  | ⟨.index _, _⟩, x, _ => x
  | ⟨.bool, _⟩, x, _ => x
  | ⟨.integer _ _, _⟩, x, _ => x

/-- The tangent of one output of a rule at the dual scalar: `DualTensor.tangent` at a value port,
`()` at the others. -/
def tangentOf : (p : Port) → p.Carrier (Dual α) → p.Tangent α
  | ⟨.value, _⟩, x => DualTensor.tangent x
  | ⟨.frozen, _⟩, _ => ()
  | ⟨.detached, _⟩, _ => ()
  | ⟨.index _, _⟩, _ => ()
  | ⟨.bool, _⟩, _ => ()
  | ⟨.integer _ _, _⟩, _ => ()

/-- The inputs of a rule with their tangents, at the dual scalar, port by port (`Port.dualize`). -/
def Values.dualize :
    (ports : List Port) → Port.Values α ports → Port.Tangents α ports → Port.Values (Dual α) ports
  | [], _, _ => ()
  | p :: ports, (x, xs), (dx, dxs) => (p.dualize x dx, Values.dualize ports xs dxs)

/-- The tangents of the outputs of a rule at the dual scalar, port by port (`Port.tangentOf`). -/
def Values.tangents : (ports : List Port) → Port.Values (Dual α) ports → Port.Tangents α ports
  | [], _ => ()
  | p :: ports, (x, xs) => (p.tangentOf x, Values.tangents ports xs)

end Port

/-- The rule `dual` at the dual scalar computes the forward-mode rule of `rule`: `rule` has a
`jvp?`, and the output tangents of `dual.forward` on the dualized inputs are that `jvp?`. -/
def Op.Rule.DualTangent {α : Type} [Storage α] [Context α] {ins outs : List Port}
    (dual : Op.Rule (Dual α) ins outs) (rule : Op.Rule α ins outs) : Prop :=
  ∃ jvp, rule.jvp? = some jvp ∧ ∀ xs dxs,
    Port.Values.tangents outs (dual.forward (Port.Values.dualize ins xs dxs)) = jvp xs dxs

namespace Op

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α] [Op.Capabilities (Dual α)]
  {s : Shape}

/-- `Op.Rule.DualTangent` at a pointwise arm with one or two inputs: destructures the inputs and
their tangents, unfolds `Op.rule?` once (`simp` with it would build every equation lemma of the
definition) and compares one coordinate. -/
local macro "dual_tangent" : tactic => `(tactic| (
  first
  | refine ⟨_, rfl, fun ⟨x, ()⟩ ⟨dx, ()⟩ => ?_⟩
  | refine ⟨_, rfl, fun ⟨x, y, ()⟩ ⟨dx, dy, ()⟩ => ?_⟩
  unfold Op.rule?
  simp only [Option.get, Port.Values.dualize, Port.Values.tangents, Port.dualize, Port.tangentOf]
  congr 1
  apply Tensor.ext
  intro c
  simp [DualTensor.tangent, DualTensor.withTangents, Tensor.sigmoidBackward,
    Tensor.tanhBackward, Tensor.squareBackward, Tensor.exp, Tensor.sin, Tensor.cos, Tensor.abs,
    Tensor.log, Tensor.neg, Tensor.sign, Tensor.detach, Algebraic.detach?, Tensor.straightThrough,
    Algebraic.straightThrough?, Algebraic.square, Dual.ofPrimal]
  try rfl))

/-- The dual forward of `sigmoid` computes its `jvp?`. -/
theorem dualTangent_sigmoid :
    (((Op.sigmoid (s := s)).rule? (α := Dual α)).get rfl).DualTangent
      (((Op.sigmoid (s := s)).rule? (α := α)).get rfl) := by
  dual_tangent

/-- The dual forward of `tanh` computes its `jvp?`. -/
theorem dualTangent_tanh :
    (((Op.tanh (s := s)).rule? (α := Dual α)).get rfl).DualTangent
      (((Op.tanh (s := s)).rule? (α := α)).get rfl) := by
  dual_tangent

/-- The dual forward of `exp` computes its `jvp?`. -/
theorem dualTangent_exp :
    (((Op.exp (s := s)).rule? (α := Dual α)).get rfl).DualTangent
      (((Op.exp (s := s)).rule? (α := α)).get rfl) := by
  dual_tangent

/-- The dual forward of `abs` computes its `jvp?`. -/
theorem dualTangent_abs :
    (((Op.abs (s := s)).rule? (α := Dual α)).get rfl).DualTangent
      (((Op.abs (s := s)).rule? (α := α)).get rfl) := by
  dual_tangent

/-- The dual forward of `sin` computes its `jvp?`. -/
theorem dualTangent_sin :
    (((Op.sin (s := s)).rule? (α := Dual α)).get rfl).DualTangent
      (((Op.sin (s := s)).rule? (α := α)).get rfl) := by
  dual_tangent

/-- The dual forward of `cos` computes its `jvp?`. -/
theorem dualTangent_cos :
    (((Op.cos (s := s)).rule? (α := Dual α)).get rfl).DualTangent
      (((Op.cos (s := s)).rule? (α := α)).get rfl) := by
  dual_tangent

/-- The dual forward of `log` computes its `jvp?`. -/
theorem dualTangent_log :
    (((Op.log (s := s)).rule? (α := Dual α)).get rfl).DualTangent
      (((Op.log (s := s)).rule? (α := α)).get rfl) := by
  dual_tangent

/-- The dual forward of `detach` computes its `jvp?`. -/
theorem dualTangent_detach :
    (((Op.detach (s := s)).rule? (α := Dual α)).get rfl).DualTangent
      (((Op.detach (s := s)).rule? (α := α)).get rfl) := by
  dual_tangent

/-- The dual forward of `straightThrough` computes its `jvp?`. -/
theorem dualTangent_straightThrough :
    (((Op.straightThrough (s := s)).rule? (α := Dual α)).get rfl).DualTangent
      (((Op.straightThrough (s := s)).rule? (α := α)).get rfl) := by
  dual_tangent

/-- The dual forward of `neg` computes its `jvp?`. -/
theorem dualTangent_neg :
    (((Op.neg (s := s)).rule? (α := Dual α)).get rfl).DualTangent
      (((Op.neg (s := s)).rule? (α := α)).get rfl) := by
  dual_tangent

/-- The dual forward of `add` computes its `jvp?`. -/
theorem dualTangent_add :
    (((Op.add (s := s)).rule? (α := Dual α)).get rfl).DualTangent
      (((Op.add (s := s)).rule? (α := α)).get rfl) := by
  dual_tangent

/-- The dual forward of `sub` computes its `jvp?`. -/
theorem dualTangent_sub :
    (((Op.sub (s := s)).rule? (α := Dual α)).get rfl).DualTangent
      (((Op.sub (s := s)).rule? (α := α)).get rfl) := by
  dual_tangent

/-- The dual forward of `mul` computes its `jvp?`. -/
theorem dualTangent_mul :
    (((Op.mul (s := s)).rule? (α := Dual α)).get rfl).DualTangent
      (((Op.mul (s := s)).rule? (α := α)).get rfl) := by
  dual_tangent

/-- The dual forward of `square` computes its `jvp?`. -/
theorem dualTangent_square :
    (((Op.square (s := s)).rule? (α := Dual α)).get rfl).DualTangent
      (((Op.square (s := s)).rule? (α := α)).get rfl) := by
  dual_tangent

end Op

end TorchLean
