/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Context
public import TorchLean.Tensor.FromFloat
public import TorchLean.Tensor.OfFn -- shake: keep
public import TorchLean.Tensor.LinearAlgebra.Identity -- shake: keep
public import TorchLean.Verify.CROWN.FlatBox.Transfer

/-!
# Interval Expression Syntax

The interval expressions of the ODE and PINN checkers: `Arith ι`, arithmetic over leaves `ι`, and
its one interval evaluator `Arith.eval`. ODE right-hand sides are `Arith` over the time and state
of an initial value problem (`Expr`),

$$
u'(t)=f(t,u(t)),
$$

and PINN residuals are `Arith` over the solution and its partial derivatives
(`PINN.PDEAST.Expr`). Each language declares which operations of `Op` it allows, and the
evaluator returns `none` on any other.

The evaluator works on `α × α` endpoint pairs. Constants are converted outward from their binary64
bounds, sums and differences use the outward `BoundOps` operations, products use
`Interval.mul`, and division, `sin`, `cos`, `exp` and `log` (the functions of the benchmarks
in arXiv:2601.19818) use `NonlinearBoundOps`. The result is `none` when an operation has no
enclosure in the chosen arithmetic, such as `exp` and `log` under host `Float`, when a leaf has no
bound, or when an endpoint is infinite or NaN or a lower endpoint is above its upper one.

No theorem in this module states that the computed pairs enclose the exact-real expression. That
argument goes through the enclosure lemma of each operation, such as `Interval.mul_encloses`.
-/

@[expose] public section


open FloatLib.Numerics (Interval MathFunctions)

namespace TorchLeanExamples.Verification.ODE.AST
open TorchLean

open CROWN

/-- The operations of `Arith` besides constants, leaves, sums, differences, products and negations.
A language declares which of them it allows: ODE right-hand sides allow all of them (`isRhsOp`),
PINN residuals none. -/
inductive Op where
  /-- Division. -/
  | div
  /-- The sine. -/
  | sin
  /-- The cosine. -/
  | cos
  /-- The exponential. -/
  | exp
  /-- The natural logarithm. -/
  | log
  deriving DecidableEq, Repr

/--
Arithmetic over the leaves `ι`: real constants between two `Float` bounds, leaves, addition,
subtraction, multiplication, division, negation and the scalar functions `sin`, `cos`, `exp` and
`log`. ODE right-hand sides take the leaves `t` and `u` (`Expr`), PINN residuals the solution and
its partial derivatives (`PINN.PDEAST.Expr`). We keep the language this small so the checker is easy
to inspect, and it covers the benchmark equations of the ODE and PINN certificates.
-/
inductive Arith (ι : Type) where
  /-- A real constant known to lie between the binary64 values `lo` and `hi`. -/
  | const (lo hi : Float)
  /-- The leaf `x`. -/
  | leaf (x : ι)
  /-- The sum `a + b`. -/
  | add (a b : Arith ι)
  /-- The difference `a - b`. -/
  | sub (a b : Arith ι)
  /-- The product `a * b`. -/
  | mul (a b : Arith ι)
  /-- The quotient `a / b`. -/
  | div (a b : Arith ι)
  /-- The negation `-a`. -/
  | neg (a : Arith ι)
  /-- The sine of `a`. -/
  | sin (a : Arith ι)
  /-- The cosine of `a`. -/
  | cos (a : Arith ι)
  /-- The exponential of `a`. -/
  | exp (a : Arith ι)
  /-- The natural logarithm of `a`. -/
  | log (a : Arith ι)
  deriving Repr

/-- Whether `e` has a leaf that satisfies `p`. -/
def Arith.anyLeaf {ι : Type} (p : ι → Bool) : Arith ι → Bool
  | .const .. => false
  | .leaf x => p x
  | .add a b | .sub a b | .mul a b | .div a b => a.anyLeaf p || b.anyLeaf p
  | .neg a | .sin a | .cos a | .exp a | .log a => a.anyLeaf p

/-- The variables of an ODE right-hand side $f(t,u)$. -/
inductive Var where
  /-- The time variable `t`. -/
  | t
  /-- The state variable `u`. -/
  | u
  deriving DecidableEq, Repr

/-- ODE right-hand sides $f(t,u)$: `Arith` over the time and state variables. -/
abbrev Expr := Arith Var

/-- Whether ODE right-hand sides allow an operation: they allow every `Op`. -/
def isRhsOp : Op → Bool := fun _ => true

/--
An evaluation environment for `Expr`. Both `t` and `u` are intervals `(lo,hi)`, so every
expression evaluates to an interval.
-/
structure Env (α : Type) where
  /-- Interval for the independent time variable `t`. -/
  t : α × α
  /-- Interval for the current state value `u(t)`. -/
  u : α × α

/-- The interval of a variable in `env`, used as the leaf bounds of `Arith.eval`; never `none`. -/
def Env.get? {α : Type} (env : Env α) : Var → Option (α × α)
  | .t => some env.t
  | .u => some env.u

/-!
Interval primitives used by `eval`. They are written against the scalar interfaces `Context α` and
`BoundOps α`, so the same expression evaluates under `Float`, `Binary32` or another executable
scalar.
-/
namespace Ival

/-- Add two closed intervals, the lower endpoint by `BoundOps.addDown` and the upper by
`BoundOps.addUp`. -/
@[inline] def add {α : Type} [Storage α] [Context α] [BoundOps α] (x y : α × α) :
    α × α :=
  let (xl, xh) := x; let (yl, yh) := y; (BoundOps.addDown xl yl, BoundOps.addUp xh yh)

/-- Subtract closed intervals as $[x_l-y_h, x_h-y_l]$, the lower endpoint by `BoundOps.subDown`
and the upper by `BoundOps.subUp`. -/
@[inline] def sub {α : Type} [Storage α] [Context α] [BoundOps α] (x y : α × α) :
    α × α :=
  let (xl, xh) := x; let (yl, yh) := y; (BoundOps.subDown xl yh, BoundOps.subUp xh yl)

/-- Negate a closed interval by swapping and negating endpoints. -/
@[inline] def neg {α : Type} [Storage α] [Context α] (x : α × α) : α × α :=
  let (xl, xh) := x; (-xh, -xl)

/-- The pair `x` as an `Interval`, the type the bound-propagation operations take. -/
@[inline] def toInterval {α : Type} (x : α × α) : Interval α := ⟨x.1, x.2⟩

/-- The endpoints of `I` when `Interval.ofFiniteEndpoints?` accepts it. -/
@[inline] def finite? {α : Type} [Storage α] [Context α] (I : Interval α) : Option (α × α) :=
  (Interval.ofFiniteEndpoints? I).map fun J => (J.lo, J.hi)


end Ival

/-- The maximum expression depth: the default fuel of `Arith.eval` and the parsers' limit. -/
def maxDepth : Nat := 512

/--
Interval evaluation of `e` with the leaves `leaf` and the operations `ops`: `none` when `e` has an
operation outside `ops` or a leaf that `leaf` does not bound, when a division, `sin`, `cos`, `exp`
or `log` enclosure fails, when a node's pair fails `Interval.ofFiniteEndpoints?` (an infinite or NaN
endpoint, or a lower endpoint above the upper one), or when `e` is deeper than `fuel`.

Structural recursion on `Arith` would already be total. The fuel caps the accepted expression
depth, and deeper expressions return `none` unevaluated.
-/
def Arith.eval {α ι : Type} [Storage α] [Context α] [BoundOps α] [NonlinearBoundOps α]
    [FromFloat α] (ops : Op → Bool) (leaf : ι → Option (α × α)) (e : Arith ι)
    (fuel : Nat := maxDepth) : Option (α × α) :=
  match fuel with
  | 0 => none
  | fuel + 1 =>
    match e with
    | .const lo hi =>
      Ival.finite? ⟨ofFloat lo (mode := .down), ofFloat hi (mode := .up)⟩
    | .leaf x => do Ival.finite? (Ival.toInterval (← leaf x))
    | .add a b => do
      let x ← eval ops leaf a fuel
      let y ← eval ops leaf b fuel
      Ival.finite? (Ival.toInterval (Ival.add x y))
    | .sub a b => do
      let x ← eval ops leaf a fuel
      let y ← eval ops leaf b fuel
      Ival.finite? (Ival.toInterval (Ival.sub x y))
    | .mul a b => do
      let x ← eval ops leaf a fuel
      let y ← eval ops leaf b fuel
      Ival.finite? (Interval.mul (Ival.toInterval x) (Ival.toInterval y))
    | .div a b => do
      guard (ops .div)
      let x ← eval ops leaf a fuel
      let y ← eval ops leaf b fuel
      Ival.finite? (← NonlinearBoundOps.divBounds (Ival.toInterval x) (Ival.toInterval y))
    | .neg a => do
      let x ← eval ops leaf a fuel
      Ival.finite? (Ival.toInterval (Ival.neg x))
    | .sin a => do
      guard (ops .sin)
      let x ← eval ops leaf a fuel
      Ival.finite? (← NonlinearBoundOps.sinBounds (Ival.toInterval x))
    | .cos a => do
      guard (ops .cos)
      let x ← eval ops leaf a fuel
      Ival.finite? (← NonlinearBoundOps.cosBounds (Ival.toInterval x))
    | .exp a => do
      guard (ops .exp)
      let x ← eval ops leaf a fuel
      Ival.finite? (← NonlinearBoundOps.expBounds (Ival.toInterval x))
    | .log a => do
      guard (ops .log)
      let x ← eval ops leaf a fuel
      Ival.finite? (← NonlinearBoundOps.logBounds (Ival.toInterval x))

end TorchLeanExamples.Verification.ODE.AST
