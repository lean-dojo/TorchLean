/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Report
public import TorchLean.NN.Trainer.Results
public import TorchLean.NN.Sequential.Execution -- shake: keep
public import TorchLean.Verify.CROWN.Arithmetic -- shake: keep

/-!
# Running `trained.verify`

The public `trained.verify` operation, `Trainer.TrainedModel.verify`, and the code behind it. The
result's lowered model goes to `Verification.forLowered`, which checks the center and radius,
encloses the requested ball in a box of the model's scalar type, runs the chosen algorithm, reads
the output box into binary64 with its lower endpoints rounded down and its upper endpoints up
(`EndpointRead`), and returns it as a validated `Verification.Report`. A request for `alphaCROWN`
is rejected with an error, because its forward pass needs an exact context. Directed CROWN's
backward sweep relaxes ReLU and the products linearly (`CROWN.Op.outputBoxCROWN?`), and it
discharges the coefficient at a sigmoid or tanh against the activation's interval box.

At host `Float` and binary32, which have no `LawfulBoundOps` instance, no theorem says the bounds
enclose the recorded verifier graph. Native slices and selections copy source entries unchanged,
but no finite-precision theorem identifies the whole lowered graph with the source model, so
applying a report to the original execution needs that correspondence argument.

A call reads `trained.verify center (radius := r)`, and the input region is the L∞ ball of radius
`r` around `center`. Verifier graphs are built directly with `IR.lowerForward`, which
`TorchLean.Verify.CROWN.Arithmetic` imports with the bound passes.
-/

@[expose] public section

namespace TorchLean

namespace Verification

open FloatLib.Floats
open FloatLib.Floats.Formats.BinaryInterchange

/--
Reads of a runtime scalar into binary64 for the endpoints of a `Report`: `readDown x` is at most `x`
and `readUp x` at least `x`, so a box read endpoint by endpoint encloses the box it was read from. A
read for display, such as `TensorTransfer.readFloatTensor`, has no direction and is not one.
-/
class EndpointRead (α : Type) where
  /-- The binary64 value of `x`, rounded toward `-∞` when `x` has none. -/
  readDown : α → Float
  /-- The binary64 value of `x`, rounded toward `+∞` when `x` has none. -/
  readUp : α → Float

/-- A binary64 endpoint is its own read. -/
instance : EndpointRead Float := ⟨id, id⟩

/-- Every binary32 value is a binary64 value, and the widening is exact. -/
instance : EndpointRead Float32 := ⟨Float32.toFloat, Float32.toFloat⟩

/-- A value of a configured binary format is converted to binary64 by one rounding of its exact
value in the endpoint's direction (`Model.cast`). The conversion is exact when the value is
representable in binary64, as every binary32 value is. -/
instance (priority := 100) configuredEndpointRead
    {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code] :
    EndpointRead (ExecFloat (Configured.Family format code plan)) :=
  let read (mode : Model.IEEERoundingMode) (x : ExecFloat (Configured.Family format code plan)) :
      Float :=
    ExecFloat.Binary.toFloat (ExecFloat.Binary.ofModel
      (Model.cast format .binary64 (ExecFloat.Binary.toModel x) mode) : Binary64)
  ⟨read .down, read .up⟩

/-- Read a box of the runtime scalar as the host-`Float` box that a `Report` carries: the lower
endpoints toward `-∞` and the upper endpoints toward `+∞`, so the read box encloses the box. -/
def readBounds {α : Type} [TorchLean.Storage α] [EndpointRead α]
    (box : CROWN.FlatBox α) : CROWN.FlatBox Float :=
  ⟨box.dim, box.box.lo.map EndpointRead.readDown, box.box.hi.map EndpointRead.readUp⟩

/--
Enclose the requested binary64 ball, then convert its endpoints to the runtime scalar. The radius
must be nonnegative (`FlatBox.linfBox`); `forLowered` checks it with `validateRadius`.

Converting the center and the radius first and subtracting afterwards could shrink the region,
most of all when the subtraction cancels most of the center. Instead the binary64 box is rounded
outward, its lower endpoints convert toward `-∞` and its upper endpoints toward `+∞`, so the result
contains the binary64 ball.
-/
def inputBoxFromFloat {α : Type} [TorchLean.Storage α] [FromFloat α] {σ : Shape}
    (center : Tensor Float σ) (radius : Float) : CROWN.FlatBox α :=
  let box := CROWN.FlatBox.linfBox center (Tensor.full σ radius)
  ⟨box.dim,
    Tensor.map (fun x => ofFloat (α := α) x (mode := .down)) box.box.lo,
    Tensor.map (fun x => ofFloat (α := α) x (mode := .up)) box.box.hi⟩

/--
Bound the lowering `lowered` of a trained model over the L∞ ball of radius `radius` around
`center`, and check the requested property on those bounds.

The bounds are computed on the lowered model's graph of registered operators
(`IR.LoweredGraph`, `CROWN.Op`), so applying them to the source model needs a
separate correspondence argument. Every input node of the graph must have the shape of `center`: a
center of another shape is rejected even when it has as many entries, so reading it flat needs an
explicit reshape. A request for `alphaCROWN` throws a user error: alpha-CROWN reassociates scalar
arithmetic, which needs the exact algebra `LawfulContext α` this generic entry point does not ask
for, and running another algorithm in its place would change the request silently.
-/
def forLowered {σ : Shape} {α : Type}
    [TorchLean.Storage α] [Context α]
    [FromFloat α] [EndpointRead α]
    [CROWN.BoundOps α]
    [CROWN.NonlinearBoundOps α]
    (lowered : Thunk (Except String (IR.LoweredGraph α))) :
    (center : Tensor Float σ) →
    (radius : Float) →
    (property : Property) →
    (algorithm : Algorithm) →
    IO Report :=
  fun centerFloat radius property algorithm => do
    IO.ofExcept (validateRadius radius)
    IO.ofExcept (validateCenter centerFloat)

    let imported ← IO.ofExcept lowered.get
    let inputBox := inputBoxFromFloat (α := α) centerFloat radius
    unless imported.graph.nodes.all (fun | .input _ p => p.shape == σ | _ => true) &&
        CROWN.BoundRun.isValidInputList imported.graph [inputBox] do
      throw <| IO.userError
        s!"verification center of shape {σ} does not fit the graph inputs"
    let outputBox ←
    match algorithm with
      | .ibp =>
          IO.ofExcept (CROWN.BoundRun.outputBox imported.graph
            (CROWN.Op.IntervalTable.ibp imported.graph imported.payload inputBox).boxes)
      | .crown =>
          IO.ofExcept (CROWN.Op.outputBoxCROWN? imported.graph imported.payload inputBox)
      | .alphaCROWN =>
          throw <| IO.userError <|
            "alpha-CROWN needs an exact context (`LawfulContext α`), which `trained.verify` " ++
            "does not have: use `(algorithm := .crown)`, or call " ++
            "`CROWN.Op.outputBoxAlphaCROWN?` at an exact scalar"

    IO.ofExcept <| Report.fromBounds radius (readBounds outputBox)
      (property := property)
      (algorithm := algorithm)

end Verification

/--
Bound the trained model over the L∞ ball of radius `radius` around `center`, and check the
requested property on those bounds.

`property` and `algorithm` have defaults, so checking output bounds needs only `center` and
`radius`. It throws a user error when the result carries no lowered model, as results of
`.cpu α` sessions do.
-/
opaque Trainer.TrainedModel.verify {α : Type} [Storage α] {σ τ : Shape}
    (result : Trainer.TrainedModel σ τ α)
    (center : Tensor Float σ)
    (radius : Float)
    (property : Verification.Property := .outputBounds)
    (algorithm : Verification.Algorithm := .crown) :
    IO Verification.Report :=
  match Trainer.TrainedModel.lowered? result with
  | some (.native lowered) =>
      Verification.forLowered lowered center radius property algorithm
  | some (.ieee lowered) =>
      Verification.forLowered lowered center radius property algorithm
  | none => throw <| IO.userError "verification is unavailable for this result's scalar/runtime"

end TorchLean
