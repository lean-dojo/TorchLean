/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Emit.Correctness
public import TorchLean.CUDA.Kernel.Scalar

/-!
# Certified custom-operation programs

A `Program` keeps the Lean function supplied to the frontend together with a proof that its typed
expression gives the same result at every output index, failed reads included. `Elementwise n f`
ties that reference to a scalar function `f` of `n` scalars (`Fn`), applied to inputs `0` to `n - 1`
read in order (`Reader.apply`); unary and binary tensor functions are its instances of one and two
inputs (`Elementwise.reference_eq_unary`, `Elementwise.reference_eq_binary`).
`Program.eval_targetLower_eq_reference` and `Program.eval_emitLower_eq_reference` carry the
certificate through scoping and through CUDA name allocation.

The certificate is about Lean semantics. `Kernel.CUDA.denotes_emit` relates it to the rendered
native source, and its compilation by the runtime compiler (NVRTC, or hipRTC in a ROCm build) and
device execution sit behind the foreign-code boundary of `TorchLean.CUDA.Kernel.Launch`.
-/

@[expose] public section

namespace TorchLean.Kernel

/-- Evaluate one output element using a supplied arithmetic implementation and input reader. -/
def Expr.evalAt {α : Type} (arithmetic : Arithmetic α) (expr : Expr α [.index] .scalar)
    (read : Reader α) (index : UInt64) : Except Error α :=
  expr.eval arithmetic read (Env.output index)

/-- A frontend result: the typed `expression`, the original Lean function as `reference`, and a
proof that both give the same result for every reader and output index. -/
structure Program (α : Type) where
  /-- The scalar type that the device computes with, whose arithmetic is that of `expression` and
  of its certificate. -/
  scalar : Scalar α
  /-- The Lean function given to the frontend. -/
  reference : Reader α → UInt64 → Except Error α
  /-- The typed expression of one output entry. -/
  expression : Expr α [.index] .scalar
  /-- `expression` gives `reference` for every reader and output index. -/
  evalAt_eq_reference :
      ∀ read index, Expr.evalAt scalar.arithmetic expression read index = reference read index

/-- Scalar functions of `n` scalars: `α` for none, and `α → Fn α n` for `n + 1`. -/
abbrev Fn (α : Type) : Nat → Type
  | 0 => α
  | n + 1 => α → Fn α n

/-- `f` applied to the inputs `start` to `start + n - 1` of `read` at `index`, read in that order
up to the first that fails. -/
def Reader.apply {α : Type} (read : Reader α) (index : UInt64) :
    (n start : Nat) → Fn α n → Except Error α
  | 0, _, f => pure f
  | n + 1, start, f => do
    let x ← read start index
    Reader.apply read index n (start + 1) (f x)

/-- A program whose reference reads inputs `0` to `n - 1` at the output index, in that order, and
applies the scalar function `f` of `n` scalars. -/
structure Elementwise {α : Type} (n : Nat) (f : Fn α n) where
  /-- The certified program. -/
  program : Program α
  /-- The reference reads inputs `0` to `n - 1` at the output index, in order, and applies `f`. -/
  reference_eq : ∀ read index, program.reference read index = Reader.apply read index n 0 f

/-- A program of one input reads input `0` at the output index and applies `f`. -/
theorem Elementwise.reference_eq_unary {α : Type} {f : α → α} (elementwise : Elementwise 1 f)
    (read : Reader α) (index : UInt64) :
    elementwise.program.reference read index = (do
      let x ← read 0 index
      pure (f x)) :=
  elementwise.reference_eq read index

/-- A program of two inputs reads inputs `0` and `1` at the output index, in that order, and
applies `f`. -/
theorem Elementwise.reference_eq_binary {α : Type} {f : α → α → α}
    (elementwise : Elementwise 2 f) (read : Reader α) (index : UInt64) :
    elementwise.program.reference read index = (do
      let x ← read 0 index
      let y ← read 1 index
      pure (f x y)) :=
  elementwise.reference_eq read index

/-- The scoped target before CUDA name allocation preserves the original source function. -/
theorem Program.eval_targetLower_eq_reference {α : Type} (program : Program α) (read : Reader α)
    (index : UInt64) :
    (Target.lower program.expression).eval program.scalar.arithmetic read (Env.output index) =
      program.reference read index := by
  rw [Target.eval_lower]
  exact program.evalAt_eq_reference read index

/-- The named statements consumed by CUDA rendering preserve the original Lean function.

Only the output index has to be initialized (`hIndex`). Every other local may hold any value: the
allocation proof shows that none of them affects the result. Read failures carry through, and the
scalar arithmetic follows the supplied operation order. Rendering, runtime compilation and GPU
execution are separate boundaries.
-/
theorem Program.eval_emitLower_eq_reference {α : Type} (program : Program α) (read : Reader α)
    (index : UInt64) (locals : Kernel.CUDA.Locals α) (hIndex : locals.get .index = index) :
    let ((statement, result), _) :=
      (Kernel.CUDA.lower Kernel.CUDA.Names.output (Target.lower program.expression)).run 0
    (statement.eval program.scalar.arithmetic read locals).run.map (·.map (·.get result)) =
      some (program.reference read index) := by
  have hNames : ∀ {t : Ty} (v : Var [.index] t),
      (Kernel.CUDA.Names.output.get v).Before 0 := by
    intro t v
    cases v with
    | zero => trivial
    | succ v => nomatch v
  have hScope : ∀ {t : Ty} (v : Var [.index] t),
      locals.get (Kernel.CUDA.Names.output.get v) = (Env.output index).get v := by
    intro t v
    cases v with
    | zero => exact hIndex
    | succ v => nomatch v
  have h := Kernel.CUDA.eval_lower (Target.lower program.expression) Kernel.CUDA.Names.output 0
    locals (Env.output index) hNames hScope program.scalar.arithmetic read
  rw [program.eval_targetLower_eq_reference] at h
  exact h

end TorchLean.Kernel
