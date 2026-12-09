/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

-- shake: keep-all

public import FloatLib.Floats.Formats.IEEE754.Native
public import TorchLean.NN.Dual
public import TorchLean.Tensor.Complex
public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Tensor.FromFloat
public import TorchLean.NN.CLI.Command
public import TorchLean.Tensor.HalfPrecision
public import TorchLean.NN.Session.Config
public import TorchLean.NN.TensorTransfer

/-!
# Runtime Arithmetic

A runnable command chooses one element arithmetic for the whole run: native, reference IEEE in
software, or complex numbers over software binary32. `Precision` selects the format of the real
modes: binary32, binary64, binary16, or bfloat16. `Arithmetic` records the choice and
`Arithmetic.withRuntime` runs a program at the matching element type. `FromFloat`, defined in
`TorchLean.Tensor.FromFloat`, converts Lean binary64 `Float` values in any IEEE 754-2019 rounding
direction and supplies scalar-specific rounding for parameter validation.

`withRuntime` handles all three modes. The runtime-selected `trainer.open` and `trainer.train`
paths accept only the two real modes, and `trainer.open (.cpu α)` takes its scalar as an argument
and runs on CPU. Complex training uses `autograd.Complex.grad` for a real objective and `nn.sgdStep`
on complex state, and its predictions and `Checkpoint.State` keep both components.

Model definitions are polymorphic over the `Context α` interface. The arithmetic choice
does not replace that mathematical interface. It selects a concrete executable element
representation that satisfies it. Proof-only models such as `ℝ` and rounded-real binary32 are
selected directly in theorems rather than through a command-line flag.
-/

@[expose] public section


namespace TorchLean

open FloatLib.Floats

/--
The element arithmetic of a runnable program, set by the `--arithmetic` flag or
`Trainer.RunConfig.arithmetic`. Where PyTorch picks a dtype per tensor, this one choice covers
every tensor in the run, in the format selected by `Precision`:

- `native` uses Lean's `Float32` or `Float`, or `Half` or `BFloat16`, on CPU and CUDA storage of
  the same format on GPU,
- `ieee` uses FloatLib's configured software IEEE-754 arithmetic of the same format,
- `complex` uses TorchLean's complex representation with binary32 real and imaginary components.
-/
inductive Arithmetic where
  | native
  | ieee
  | complex
  deriving Repr, DecidableEq

namespace Arithmetic

/-- The `--arithmetic` value that names this mode, which `parse` reads back. -/
def cliName : Arithmetic → String
  | .native => "native"
  | .ieee => "ieee"
  | .complex => "complex"

/-- Print a one-line `[TorchLean] arithmetic: ...` banner for the selected mode. -/
def printBanner : Arithmetic → IO Unit
  | .native =>
      IO.println "[TorchLean] arithmetic: native binary32"
  | .ieee =>
      IO.println "[TorchLean] arithmetic: IEEE-754 binary32 reference"
  | .complex =>
      IO.println "[TorchLean] arithmetic: complex over executable IEEE-754 binary32"

instance : ToString Arithmetic where
  toString := cliName

/-- Parse an `--arithmetic` value: `native`, `ieee` or `complex`. -/
def parse (value : String) : Except String Arithmetic :=
  match value with
  | "native" => pure .native
  | "ieee" => pure .ieee
  | "complex" => pure .complex
  | _ => throw s!"unknown --arithmetic {value} (supported: native | ieee | complex)"

/--
Parse and remove `--arithmetic` (as `--arithmetic ieee` or `--arithmetic=ieee`), returning the
mode and the other arguments in order. `default` applies when the flag is absent.
-/
def parseAndStrip (arguments : List String) (default : Arithmetic := .native) :
    Except String (Arithmetic × List String) :=
  TorchLean.CLI.takeParsedFlag arguments "arithmetic" default.cliName parse

end Arithmetic

namespace Precision

/-- Parse the value of `--precision`. -/
def parse (value : String) : Except String Precision :=
  match value with
  | "binary32" | "float32" | "fp32" => pure .binary32
  | "binary64" | "float64" | "fp64" => pure .binary64
  | "binary16" | "float16" | "fp16" | "half" => pure .binary16
  | "bfloat16" | "bf16" => pure .bfloat16
  | _ =>
    throw s!"unknown --precision {value} (supported: binary32 | binary64 | binary16 | bfloat16)"

/-- Parse and remove `--precision`, using `default` when the flag is absent. -/
def parseAndStrip (arguments : List String) (default : Precision := .binary32) :
    Except String (Precision × List String) :=
  TorchLean.CLI.takeParsedFlag arguments "precision" default.cliName parse

end Precision

namespace Arithmetic

/-- Log a short description of the selected arithmetic semantics in `precision`. -/
def printBannerAt (arithmetic : Arithmetic) (precision : Precision) : IO Unit :=
  match precision, arithmetic with
  | .binary32, _ | _, .complex => arithmetic.printBanner
  | _, .native => IO.println s!"[TorchLean] arithmetic: native {precision.cliName}"
  | _, .ieee => IO.println s!"[TorchLean] arithmetic: IEEE-754 {precision.cliName} reference"

/--
Run `continuation` at the element type that `arithmetic` and `precision` select: in binary32
(the default), `Float32` for `native`, software binary32 (`ExecFloat.Binary` with 8 exponent and 23
fraction bits) for `ieee`, and `TorchLean.ComplexScalar` over that type for `complex`; in binary64,
binary16 and bfloat16, `Float`, `Native.Half` or `Native.BFloat16` for `native` and the
`ExecFloat.Binary` of the format for `ieee`. Complex arithmetic exists in binary32 only. A program
generic in `α` passes itself as `withRuntime arithmetic @run`.
-/
def withRuntime
    (arithmetic : Arithmetic)
    (continuation :
      ∀ {α : Type}, [TorchLean.Storage α] → [Context α] → [ToString α] → [FromFloat α] → IO Unit)
    (precision : Precision := .binary32) :
    IO Unit := do
  match arithmetic, precision with
  | .native, .binary32 =>
      continuation (α := Float32)
  | .native, .binary64 =>
      continuation (α := Float)
  | .ieee, .binary32 =>
      continuation (α := ExecFloat.Binary (exponentBits := 8) (fractionBits := 23))
  | .ieee, .binary64 =>
      continuation (α := ExecFloat.Binary (exponentBits := 11) (fractionBits := 52))
  | .native, .binary16 =>
      continuation (α := Native.Half)
  | .native, .bfloat16 =>
      continuation (α := Native.BFloat16)
  | .ieee, .binary16 =>
      continuation (α := ExecFloat.Binary (exponentBits := 5) (fractionBits := 10))
  | .ieee, .bfloat16 =>
      continuation (α := ExecFloat.Binary (exponentBits := 8) (fractionBits := 7))
  | .complex, .binary32 =>
      continuation
        (α := TorchLean.ComplexScalar (ExecFloat.Binary (exponentBits := 8) (fractionBits := 23)))
  | .complex, _ =>
      throw <| IO.userError "complex arithmetic supports binary32 only"

end Arithmetic

end TorchLean
