/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Conversion
import Lean.Data.Json.Basic
import Lean.Data.Json.Parser
import Mathlib.Data.String.Defs

/-!
# Export Core

PyTorch code generation helpers.

The PyTorch exporters share the string-building helpers of this module, which write readable
Python `nn.Module` code, optionally with weights embedded.

Design note (PyTorch export APIs, for context only):

PyTorch also has *graph capture* / *serialization* mechanisms such as ONNX export and
`torch.export`, which produce IR-like artifacts intended for execution in other runtimes. The
TorchLean exporters built on these helpers emit auditable Python source for parity checks and
round-trip tests.

## References

- PyTorch ONNX export: https://pytorch.org/docs/stable/onnx.html
- PyTorch `torch.export`: https://pytorch.org/docs/stable/export.html
-/

@[expose] public section


namespace TorchLean
namespace PyTorch

open TorchLean.Tensor

/-- Join an array of lines with newline separators. -/
def joinLines (xs : Array String) : String := String.intercalate "\n" xs.toList
/-- Render a Lean `Bool` as the corresponding Python literal. -/
def boolLiteral (b : Bool) : String :=
  if b then "True" else "False"
/-- Indent a line by `n` spaces. -/
def indent (n : Nat) (s : String) : String :=
  String.replicate n ' ' ++ s

/-!
## Literals

The general IR exporter writes shapes, floats and tensors as Python literals.
-/

/--
Render a `Shape` as a Python tuple literal.

Examples:
- `.scalar` becomes `"()"`,
- a 1D shape becomes `"(n,)"` (note the trailing comma),
- higher-rank shapes become `"(d0, d1, ...)"`.
-/
def shapeLiteral (s : Shape) : String :=
  let dims : List Nat := s
  match dims with
  | [] => "()"
  | [n] => s!"({n},)"
  | _ => "(" ++ String.intercalate ", " (dims.map (fun n => toString n)) ++ ")"

/-- Render a Python float expression preserving every finite binary64 value and signed zero.

A decimal string of at most 24 characters is kept when it parses back to the original bits.
Otherwise the expression uses Python's built-in `float.fromhex` with the exact integer significand
and binary exponent. Infinities and NaN use the constructors `float('inf')`, `float('-inf')` and
`float('nan')`. Lean's float model has one NaN, the word `0x7ff8000000000000` (`Float.ofBits`
canonicalizes every NaN), and `float('nan')` is that word.
-/
def floatLiteral (value : Float) : String :=
  let bits := value.toBits
  let negative := bits >>> 63 != 0
  if value.isNaN then
    "float('nan')"
  else if value.isInf then
    if negative then "float('-inf')" else "float('inf')"
  else if value == 0 then
    if negative then "-0.0" else "0.0"
  else
    let decimal := toString value
    let parsed := (Lean.Json.parse decimal).bind Lean.Json.getNum?
    if decimal.length ≤ 24 &&
        (match parsed with
        | .ok number => number.toFloat.toBits == bits
        | .error _ => false) then
      decimal
    else
      let fraction := (bits &&& 0x000fffffffffffff).toNat
      let biasedExponent := ((bits >>> 52) &&& 0x7ff).toNat
      let significand := if biasedExponent = 0 then fraction else 2^52 + fraction
      let exponent : Int := if biasedExponent = 0 then -1074 else (biasedExponent : Int) - 1075
      let hex := String.ofList (Nat.toDigits 16 significand)
      let sign := if negative then "-" else ""
      s!"float.fromhex('{sign}0x{hex}p{exponent}')"

/--
Convert a float tensor to a Python list literal without rounding its binary64 elements.

The recursive printer serves examples and small regression tests and is not tuned for speed.
-/
def tensorLiteral {s : Shape} (t : Tensor Float s) : String :=
  match s with
  | .scalar => floatLiteral (item t)
  | .dim n _ =>
      let elems := (List.finRange n).map (fun i =>
        tensorLiteral (Tensor.unstack t i))
      s!"[" ++ String.intercalate ", " elems ++ "]"

end PyTorch
end TorchLean
