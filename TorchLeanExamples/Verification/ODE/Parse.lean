/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Verification.ODE.AST
public import TorchLeanExamples.Verification.ODE.ArithParse

/-!
# ODE Expression Parser

`Arith.parse` reads the text of an `Arith` language, ODE right-hand sides and PINN residuals, with
the arithmetic parser of `ArithParse`; `parseExpr` reads ODE right-hand sides into
`TorchLeanExamples.Verification.ODE.AST.Expr`.
-/

@[expose] public section

namespace TorchLeanExamples.Verification.ODE.AST
open TorchLean

/-- The node count of `e` as a tree plus `n`, or a number above `cap` once the count passes `cap`.
From there the walk skips every right operand, so it visits at most `cap` nodes and one path of
`e`, even when the powers of `e` share one subtree many times. -/
def Arith.sizeUpTo {ι : Type} (cap : Nat) : Arith ι → Nat → Nat
  | .add a b, n | .sub a b, n | .mul a b, n | .div a b, n =>
    let n := a.sizeUpTo cap (n + 1)
    if n > cap then n else b.sizeUpTo cap n
  | .neg a, n | .sin a, n | .cos a, n | .exp a, n | .log a, n => a.sizeUpTo cap (n + 1)
  | _, n => n + 1

/-- The function `name` of `ops` applied to `arg`: `sin`, `cos`, `exp` or `log` when `ops` has
it, `none` otherwise. -/
def Arith.call? {ι : Type} (ops : Op → Bool) (name : String) (arg : Arith ι) : Option (Arith ι) :=
  match name with
  | "sin" => if ops .sin then some (.sin arg) else none
  | "cos" => if ops .cos then some (.cos arg) else none
  | "exp" => if ops .exp then some (.exp arg) else none
  | "log" => if ops .log then some (.log arg) else none
  | _ => none

/-- The grammar of the `Arith ι` language with the operations `ops` and the atoms `ident?`:
division when `ops` has it, and calls when `ops` has a function. -/
def Arith.grammar {ι : Type} (ops : Op → Bool) (ident? : String → Option (Arith ι)) :
    ArithParse.Grammar (Arith ι) where
  const := .const
  neg := .neg
  add := .add
  sub := .sub
  mul := .mul
  div? := if ops .div then some .div else none
  ident? := ident?
  call? := if [Op.sin, .cos, .exp, .log].any ops then some (call? ops) else none

/-- Parse `s` in the `Arith ι` language with the operations `ops` and the atoms `ident?`, by
`ArithParse.parse` on `Arith.grammar`. A text with an exponent above `maxDepth` is an error before
parsing. A parsed expression of more than 100000 nodes once its powers are expanded is an error, and
so is one with more than `maxDepth` nodes on a path from the root, which `Arith.eval` does not
evaluate at its default fuel. -/
def Arith.parse {ι : Type} (ops : Op → Bool) (ident? : String → Option (Arith ι)) (s : String) :
    Except String (Arith ι) := do
  if ArithParse.hasPowAbove s maxDepth then
    throw s!"parser: exponent above {maxDepth}, deeper than the evaluator accepts"
  let e ← ArithParse.parse (grammar ops ident?) s
  if e.sizeUpTo 100000 0 > 100000 then
    throw "parser: more than 100000 nodes once powers are expanded"
  if isDeeperThan maxDepth e then
    throw s!"parser: deeper than {maxDepth} nodes once powers are expanded"
  pure e
where
  /-- `isDeeperThan depth e`: whether `e` has more than `depth` nodes on a path from its root. The
  walk stops `depth` nodes down, so it recurses at most `depth + 1` calls deep. -/
  isDeeperThan : Nat → Arith ι → Bool
    | 0, _ => true
    | depth + 1, .add a b | depth + 1, .sub a b | depth + 1, .mul a b | depth + 1, .div a b =>
      isDeeperThan depth a || isDeeperThan depth b
    | depth + 1, .neg a | depth + 1, .sin a | depth + 1, .cos a | depth + 1, .exp a
    | depth + 1, .log a => isDeeperThan depth a
    | _ + 1, _ => false

end TorchLeanExamples.Verification.ODE.AST

namespace TorchLeanExamples.Verification.ODE.Parse
open TorchLean
open TorchLeanExamples.Verification.ODE.AST

/-- Parse an ODE right-hand side such as `"sin(t) + u^2"` into an `Expr`: `Arith.parse` with the
operations `isRhsOp` allows (division and the functions `sin`, `cos`, `exp` and `log`) and the
atoms `t`, `u` and `pi` (the enclosure of $\pi$ between the binary64 values with bit patterns
`0x400921FB54442D18` and `0x400921FB54442D19`). -/
def parseExpr (s : String) : Except String Expr :=
  Arith.parse isRhsOp
    (fun
      | "t" => some (.leaf .t)
      | "u" => some (.leaf .u)
      | "pi" =>
        some (.const (Float.ofBits 0x400921FB54442D18) (Float.ofBits 0x400921FB54442D19))
      | _ => none)
    s

end TorchLeanExamples.Verification.ODE.Parse
