/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Verification.ODE.AST

/-!
# PINN Residual Syntax

The PINN residual language: `ODE.AST.Arith` over the solution `u` and its first and second partial
derivatives along the axes, with no operation beyond sums, differences, products and negations
(`isResidualOp`). Its interval evaluator is `Arith.eval` on the primitive bounds of a box
(`PrimitiveBounds.get?`: `u`, `u_x`, `u_y`, `u_xx`, ...), in host `Float` with the outward-widened
operations of `BoundOps`: `ODE.AST.Ival.add` and `ODE.AST.Ival.sub` for sums and differences, and
`Interval.mul` for products. A missing primitive, an infinite or NaN endpoint and a lower
endpoint above its upper one give `none`.

The axes are `x` and `y` for 2D workflows, and 1D workflows ignore `y`.

References:
- PINNs: `https://arxiv.org/abs/1711.10561`
- Interval/CROWN-style primitive bounds used by the surrounding workflows:
  `https://arxiv.org/abs/1811.00866`
-/

@[expose] public section


namespace TorchLeanExamples.Verification.PINN.PDEAST
open TorchLean
open TorchLeanExamples.Verification.ODE.AST (Arith Op)

/-- Coordinate axis used by the PDE residual language. -/
inductive Axis where
/-- The axis `x`. -/
| x
/-- The axis `y`. -/
| y
  deriving DecidableEq, Repr

/-- The leaves of a PDE residual: the solution and its partial derivatives. -/
inductive Primitive where
/-- The solution value `u(x, y)`. -/
| u
/-- The first partial derivative of `u` along the axis `a`. -/
| du (a : Axis)
/-- The second partial derivative of `u` along the axis `a`. -/
| d2u (a : Axis)
  deriving DecidableEq, Repr

/-- Expressions for scalar PDE residuals: `Arith` over the primitives. Evaluation returns
intervals, matching the bounds that the surrounding PINN checker works with. -/
abbrev Expr := Arith Primitive

/-- Whether PDE residuals allow an operation of `Op`: they allow none, as they have only sums,
differences, products and negations. -/
def isResidualOp : Op → Bool := fun _ => false

/-- Primitive interval bounds supplied to the PDE expression evaluator. -/
structure PrimitiveBounds where
  /-- Enclosure for the solution value `u` itself. -/
  u    : Option (Float × Float)
  /-- Enclosure for `∂u/∂x`. -/
  duX  : Option (Float × Float)
  /-- Enclosure for `∂u/∂y`. -/
  duY  : Option (Float × Float)
  /-- Enclosure for `∂²u/∂x²`. -/
  d2uX : Option (Float × Float)
  /-- Enclosure for `∂²u/∂y²`. Every field is optional because a residual needs only the
  derivatives its PDE mentions, and evaluating a missing one returns `none` with no default
  substituted. -/
  d2uY : Option (Float × Float)

/-- The bound of a primitive, used as the leaf bounds of `Arith.eval`. -/
def PrimitiveBounds.get? (p : PrimitiveBounds) : Primitive → Option (Float × Float)
  | .u => p.u
  | .du .x => p.duX
  | .du .y => p.duY
  | .d2u .x => p.d2uX
  | .d2u .y => p.d2uY

end TorchLeanExamples.Verification.PINN.PDEAST
