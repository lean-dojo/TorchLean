/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Emit
public import TorchLean.CUDA.Kernel.Emit.Binary

/-!
# Native execution of generated custom operations

A `Launch` is one generated kernel: the CUDA source of a typed expression in a scalar format,
emitted once by `Launch.of`, `Kernel.CUDA.emit` for a native format and `Kernel.CUDA.emitBinary`
for a configured binary one, and the number of operands the source reads. Its operands are indexed
reads, so they may have any sizes. Where the operands live is the transport's choice, and the same
launch runs on either: `Launch.runBytes` uploads complete words from host byte arrays and returns
the output's words, and `Launch.runBuffers` (`TorchLean.CUDA.LibTorch.Buffer`) reads resident
buffers stored in the launch's format and returns a fresh buffer. Both hand the source to the one
native launcher, `torchlean::run_kernel`, which checks every operand's device, storage and layout
before it launches, the empty output included. The source is always generated from a typed
expression, never caller-supplied text. The native bridge compiles it with the runtime compiler
(NVRTC, or hipRTC in a ROCm build) under a fixed floating-point policy, caches a bounded number of
modules per process (keyed by source and context) and launches on LibTorch's current stream. Input
buffers and the module stay alive until the bounds record has been checked.

The launcher is trusted foreign code, and no Lean theorem covers the runtime compiler or device
execution. LibTorch keeps ownership of tensor storage and of its own numerical operations. CPU-only
builds link the same symbols, which return an ordinary error instead of running CUDA.
-/

@[expose] public section

namespace TorchLean.Kernel

/-- A generated kernel ready to run: its scalar format, the number of operands it reads, its
CUDA source, emitted for that format and operand count, and whether it reads every operand only at
the output index. Only `Launch.of` makes one. -/
structure Launch where
  private mk ::
  /-- The format of the operands' and the output's scalars. -/
  format : ScalarFormat
  /-- The number of operands. -/
  inputs : Nat
  /-- The CUDA source. -/
  source : String
  /-- Whether every load of the expression reads its operand at the output index and nowhere
  else (`Expr.readsAt 0`, whose meaning `Expr.eval_eq_of_readsAt` states): over operands of the
  output's size such a kernel reads nothing out of bounds, so its launch needs no bounds record. -/
  pointwise : Bool

/-- The launch of `expr` over `inputs` operands in `format`, whose scalars `bits` encodes as words
of the format. It fails when the expression reads an operand past `inputs` or uses an operation the
format's emitter does not support. -/
@[no_expose] def Launch.of {α : Type} (format : ScalarFormat) (bits : α → Nat) (inputs : Nat)
    (expr : Expr α [.index] .scalar) : Except String Launch :=
  match format with
  | .native native => do
    let source ← Kernel.CUDA.emit native (fun x => (bits x).toUInt64) inputs expr
    pure ⟨format, inputs, source.text, expr.readsAt 0⟩
  | .binary binary => do
    let source ← Kernel.CUDA.emitBinary binary bits inputs expr
    pure ⟨format, inputs, source, expr.readsAt 0⟩

/-- The launch of `expr` over `inputs` operands of the scalar type of `scalar`, in its format and
with its words. -/
def Launch.ofScalar {α : Type} (scalar : Scalar α) (inputs : Nat)
    (expr : Expr α [.index] .scalar) : Except String Launch :=
  Launch.of scalar.precision (fun x => (scalar.toBits x).toNat) inputs expr

@[never_extract, extern "torchlean_kernel_run_bytes"]
private opaque executeBytes (source : @& String) (format : UInt32) (width : UInt64)
    (inputs : @& Array ByteArray) (count : UInt64) : IO ByteArray

/-- Run `launch` at `count` output indices over operands given as complete scalar words, each
`launch.format.bytes` little-endian bytes (`Scalar.packArray`), and return the output's words in
the same layout. Wide binary values never pass through native floats. -/
@[no_expose] def Launch.runBytes (launch : Launch) (inputs : Array ByteArray) (count : UInt64) :
    IO ByteArray := do
  unless inputs.size == launch.inputs do
    throw (IO.userError s!"kernel: {inputs.size} operands for a launch of {launch.inputs}")
  executeBytes launch.source launch.format.tag launch.format.bytes.toUInt64 inputs count

end TorchLean.Kernel
