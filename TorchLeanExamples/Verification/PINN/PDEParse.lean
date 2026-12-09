/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Verification.PINN.PDEAST
public import TorchLeanExamples.Verification.ODE.Parse

/-!
# PINN Residual Parser

The PINN residual language: `ODE.AST.Arith.parse` over the PDE AST (`Expr`) with no operation of
`Op` (`isResidualOp`), so without division or function calls.

Derivative names accept both compact and subscript-style spellings:
`u`, `ux`, `uy`, `ut`, `uxx`, `uyy`, `utt`, `u_x`, `u_y`, `u_t`, `u_xx`, `u_yy`, and `u_tt`.
For 1D-in-time PINN examples, the parser treats `t` as the second axis, so `u_t` is the same
primitive as `u_y`. Any other identifier takes its value `v` from `env : String → Option Float`
and becomes `Arith.const v v`.

References:
- PINNs (motivation for residual expressions): `https://arxiv.org/abs/1711.10561`
-/

@[expose] public section

namespace TorchLeanExamples.Verification.PINN.PDEParse
open TorchLean
open TorchLeanExamples.Verification.PINN.PDEAST

/-- The PDE primitive denoted by a built-in identifier, consulted before the constants of `env`. -/
def builtinIdent? : String → Option Expr
  | "u" => some (.leaf .u)
  | "ux" | "u_x" => some (.leaf (.du .x))
  | "uy" | "ut" | "u_y" | "u_t" => some (.leaf (.du .y))
  | "uxx" | "u_xx" => some (.leaf (.d2u .x))
  | "uyy" | "utt" | "u_yy" | "u_tt" => some (.leaf (.d2u .y))
  | _ => none

/-- Parse a residual string such as `"uxx + uyy"` into an `Expr`: `Arith.parse` with no
operation of `Op` (`isResidualOp`), the primitives of `builtinIdent?`, and the constant `env id`
for any other identifier `id`. -/
def parseExpr (env : String → Option Float) (s : String) : Except String Expr :=
  ODE.AST.Arith.parse isResidualOp
    (fun id => builtinIdent? id <|> (env id).map fun v => .const v v) s

end TorchLeanExamples.Verification.PINN.PDEParse
