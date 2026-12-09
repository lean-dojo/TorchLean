/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module
public import TorchLean.Verify.CROWN.BoundOps
public import TorchLean.Verify.CROWN.FlatBox
public meta import TorchLean.Tensor.Einops.Elab.Einsum
public meta import TorchLean.Tensor.Einops.Elab.Pack
public meta import TorchLean.Tensor.Literal
public meta import TorchLean.Tensor.Einops.Elab.Transform
public meta import TorchLean.Tensor.Tactic.Einops.Report
public import TorchLean.Tensor.Reduce.Fold
public import TorchLean.Verify.Tensor


/-!
# Verification requests and reports

The vocabulary of trained-model verification: the bound algorithm, the output property and the
`Report` that `trained.verify center (radius := r)` returns. The input region is the L∞ ball of
radius `r` around `center`, and the report keeps the choices with the bounds they produced.
-/

@[expose] public section

namespace TorchLean

namespace Verification

/-- Bound-propagation algorithm used to construct a verification report. -/
inductive Algorithm where
  /-- Fast interval bound propagation. -/
  | ibp
  /-- Directed CROWN: the backward pass met with interval propagation (`CROWN.Op.outputBoxCROWN?`),
  which rounds coefficients and constants outward at a rounded scalar. -/
  | crown
  /-- Fixed-relaxation alpha-CROWN with the ReLU phases IBP proves, without beta splits or a
  branch-and-bound search. Its forward pass `CROWN.Op.outputBoxAlphaCROWN?` needs the exact algebra
  `LawfulContext α`, which `trained.verify` does not ask for, so `trained.verify` runs directed
  CROWN for it at every scalar and the report says `CROWN`. -/
  | alphaCROWN
  deriving DecidableEq, Repr

namespace Algorithm

/-- Human-readable method name used in reports. -/
def name : Algorithm → String
  | .ibp => "IBP"
  | .crown => "CROWN"
  | .alphaCROWN => "Alpha-CROWN (IBP phases)"

/-- An algorithm prints as its report name, `Algorithm.name`. -/
instance : ToString Algorithm where
  toString := name

end Algorithm

/--
Output property checked against the computed bounds.

`outputBounds` asks for the enclosure and nothing more. `topLabel label` asks whether the computed
bounds show that class `label` wins everywhere on the input region. At a scalar without
`LawfulBoundOps`, such as host `Float` or binary32, no theorem says the bounds enclose the model.
-/
inductive Property where
  /-- Return the output enclosure without an additional assertion. -/
  | outputBounds
  /-- Check that flattened output `label` stays strictly above every other output. -/
  | topLabel (label : Nat)
  deriving DecidableEq, Repr

namespace Property

/-- Human-readable property description used in reports. -/
def name : Property → String
  | .outputBounds => "output bounds"
  | .topLabel label => s!"top label {label}"

/-- A property prints as its description, `Property.name`. -/
instance : ToString Property where
  toString := name

end Property

/-- Reject a radius that is not finite or has its sign bit set before verification begins. Testing
the sign bit rejects `-0.0` along with the negative radii, which matters because a negative decimal
of small magnitude, such as `-1e-400`, rounds to `-0.0`. -/
def validateRadius (radius : Float) : Except String Unit := do
  unless radius.isFinite && !Numeric.HostFloat.signBit radius do
    throw s!"verification radius must be +0.0 or a finite positive number, got {radius}"

/-- Reject an input-region center with a NaN or infinite entry before verification begins. -/
def validateCenter {σ : Shape} (center : Tensor Float σ) : Except String Unit := do
  unless Tensor.foldl (fun finite value => finite && value.isFinite) true center do
    throw "verification center must have finite entries"

/-- Result of evaluating the output property `property` on valid bounds. The property selects the
constructor, so a result always answers the property it was evaluated for. -/
inductive Result : Property → Type where
  /-- The report contains an output enclosure but no additional assertion. -/
  | outputBounds : Result .outputBounds
  /-- The two endpoints a top-label check compares: `lower`, the lower bound of output `label`, and
  `competitor`, the largest upper bound among the other outputs. -/
  | topLabel {label : Nat} (lower competitor : Float) : Result (.topLabel label)
  deriving Repr

namespace Result

/-- A lower bound on `lower - competitor`: their binary64 difference moved one value down
(`BoundOps.subDown`), since the nearest difference can lie above the exact one. -/
def margin {label : Nat} : Result (.topLabel label) → Float
  | .topLabel lower competitor => CROWN.BoundOps.subDown lower competitor

/-- Whether `lower` lies strictly above `competitor`, compared exactly: the bounds separate output
`label` from every other output. This compares the bounds alone; that they enclose the model's
outputs is not part of the result (see `Report`). -/
def separated {label : Nat} : Result (.topLabel label) → Bool
  | .topLabel lower competitor => competitor < lower

/-- One-line rendering of a verification result. -/
def summary : {property : Property} → Result property → String
  | .outputBounds, _ => "output bounds"
  | .topLabel label, result =>
      s!"label={label} margin={result.margin} separated={result.separated}"

/-- A result prints as its one-line rendering, `Result.summary`. -/
instance {property : Property} : ToString (Result property) where
  toString := summary

/-- Evaluate `property` against componentwise output bounds, after checking that every endpoint is
finite and that `lo ≤ hi` in every coordinate. -/
def fromBounds (property : Property) (bounds : CROWN.FlatBox Float) :
    Except String (Result property) := do
  unless (List.finRange bounds.dim).all fun index =>
      bounds.box.lo[index].isFinite && bounds.box.hi[index].isFinite do
    throw "verification returned a non-finite output bound"
  unless CROWN.Box.isOrdered bounds.box.lo bounds.box.hi do
    throw "verification returned an output interval with lower bound above upper bound"
  evaluate property
where
  /-- The property evaluated on bounds already checked. -/
  evaluate : (property : Property) → Except String (Result property)
    | .outputBounds => pure .outputBounds
    | .topLabel label => do
        let index : Fin bounds.dim ←
          if h : label < bounds.dim then pure ⟨label, h⟩
          else throw s!"class label {label} is out of bounds for {bounds.dim} outputs"
        let competitor ←
          match bounds.maxOther? index with
          | some value => pure value
          | none => throw "top-label verification requires at least two output classes"
        pure (.topLabel bounds.box.lo[index] competitor)

end Result

/--
Complete report returned by `trained.verify`: the request, the bounds the selected algorithm
produced, and the property evaluated on them.

`checked` and `evaluated` record that the radius passed `validateRadius` and that `result` is
`Result.fromBounds property bounds`, so every report has passed the checks of `Report.fromBounds`.
They concern the numbers alone. That `bounds` enclose the model's outputs on the input region is
not recorded: at a scalar without `LawfulBoundOps`, such as host `Float` or binary32, no theorem
says so.
-/
structure Report where
  /-- Radius of the checked input region around the supplied center tensor. -/
  radius : Float
  /-- Output property evaluated from the output enclosure. -/
  property : Property
  /-- Bound-propagation algorithm that produced the enclosure. -/
  algorithm : Algorithm
  /-- Output enclosure produced by the selected algorithm. -/
  bounds : CROWN.FlatBox Float
  /-- The property evaluated from the output enclosure. -/
  result : Result property
  /-- The radius is finite and its sign bit is clear. -/
  checked : validateRadius radius = .ok ()
  /-- The bounds are finite and ordered, and `result` is the property evaluated on them. -/
  evaluated : Result.fromBounds property bounds = .ok result

namespace Report

/--
Build a report after checking that the radius is finite with a clear sign bit, that the bounds are
finite with `lo ≤ hi`, and that the property can be evaluated.

Whether the bounds enclose the model's outputs is the caller's responsibility. These run-time
checks look only at the numbers and cannot establish it.
-/
def fromBounds (radius : Float) (bounds : CROWN.FlatBox Float)
    (property : Property := .outputBounds)
    (algorithm : Algorithm := .crown) :
    Except String Report :=
  match checked : validateRadius radius, evaluated : Result.fromBounds property bounds with
  | .ok (), .ok result => pure { radius, property, algorithm, bounds, result, checked, evaluated }
  | .error e, _ | .ok (), .error e => throw e

/-- One-line human-readable verification summary. -/
def summary (report : Report) : String :=
  let header :=
    s!"{report.algorithm} radius={report.radius} " ++
      s!"lower={reprStr report.bounds.box.lo} upper={reprStr report.bounds.box.hi}"
  match report.property, report.result with
  | .outputBounds, _ => header
  | .topLabel _, result => s!"{header} {result.summary}"

/-- Print the concise verification summary. -/
def printSummary (report : Report) : IO Unit :=
  IO.println report.summary

/-- A report prints as its one-line summary, `Report.summary`. -/
instance : ToString Report where
  toString := summary

end Report

end Verification

end TorchLean
