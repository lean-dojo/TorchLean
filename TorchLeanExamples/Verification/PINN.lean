/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Verification.ODE.AST
public import TorchLeanExamples.Verification.PINN.Architecture
public import TorchLean.NN.Json
public import TorchLean.NN.IR.Tangent
public import TorchLean.Verify.CROWN.Op.Exec
public import TorchLean.Verify.Report
public import TorchLean.Tensor.Constructors
public import TorchLean.Tensor.Literal

/-!
# PINN Verification Helpers

Helpers shared by the PINN verification workflows:
- a dimension-parameterized tanh MLP as a graph of registered operators with deterministic
  parameters,
- the graph's first and second tangents along a direction input (`Derivatives.ofGraph`, from
  `TorchLean.IR.Graph.tangent`) and their interval bounds,
- interval and finite-difference residual helpers,
- JSON parsing for the certificate schema of the bundled examples.

The checks read the tangents as directional derivatives, and no theorem relates a tangent graph to
a derivative.

Users run the workflows through the curated entrypoints:
- `scripts/lake.sh exe verify -- pinn-cert [TorchLeanExamples/Verification/PINN/pinn_cert.json]`
- `scripts/lake.sh exe verify -- pinn-dataset-check --dataset=PATH.json [--weights=WEIGHTS.json]`

References:
- PINNs (physics-informed neural nets): `https://arxiv.org/abs/1711.10561`
- CROWN (linear bound propagation): `https://arxiv.org/abs/1811.00866`
- IBP (interval bound propagation): `https://arxiv.org/abs/1810.12715`
-/

@[expose] public section


namespace TorchLeanExamples.Verification.PINN
open TorchLean

open CROWN
open TorchLean.Tensor
open Lean
open Lean.Json

/-- Parse an interval object `{ "lo": ..., "hi": ... }` with finite, ordered endpoints. -/
def parseInterval (ctx : String) (j : Json) :
    Except String (FloatLib.Numerics.Interval Float) := do
  let o ← Json.object ctx j
  let lower ← Json.finiteFloat s!"{ctx}.lo" (← Json.field ctx "lo" o)
  let upper ← Json.finiteFloat s!"{ctx}.hi" (← Json.field ctx "hi" o)
  if lower ≤ upper then
    pure { lo := lower, hi := upper }
  else
    throw s!"{ctx}: lower endpoint {lower} exceeds upper endpoint {upper}"

/-- Parse the parallel finite arrays `lo` and `hi`, each of length `expected`, into ordered
intervals. -/
def parseIntervals (ctx : String) (j : Json) (expected : Nat) :
    Except String (Array (FloatLib.Numerics.Interval Float)) := do
  let o ← Json.object ctx j
  let lowerEndpoints ←
    Json.finiteFloats s!"{ctx}.lo" (← Json.field ctx "lo" o)
  let upperEndpoints ←
    Json.finiteFloats s!"{ctx}.hi" (← Json.field ctx "hi" o)
  if h : lowerEndpoints.size = expected ∧ upperEndpoints.size = expected then
    let intervals := Array.ofFn (fun (i : Fin expected) =>
      have hLower : i.val < lowerEndpoints.size := by
        rw [h.1]
        exact i.isLt
      have hUpper : i.val < upperEndpoints.size := by
        rw [h.2]
        exact i.isLt
      { lo := lowerEndpoints[i.val]'hLower
        hi := upperEndpoints[i.val]'hUpper })
    intervals.mapIdxM fun i interval =>
      if interval.lo ≤ interval.hi then
        pure interval
      else
        throw (s!"{ctx}[{i}]: lower endpoint {interval.lo} " ++
          s!"exceeds upper endpoint {interval.hi}")
  else
    throw s!"{ctx}: length mismatch (expected {expected})"

/-- One finite-difference sample from a PINN certificate. -/
structure SolutionBounds where
  /-- Coordinate at the center of the finite-difference stencil. -/
  point : Float
  /-- Solution enclosure at `point - spacing`. -/
  previous : FloatLib.Numerics.Interval Float
  /-- Solution enclosure at `point`. -/
  center : FloatLib.Numerics.Interval Float
  /-- Solution enclosure at `point + spacing`. -/
  next : FloatLib.Numerics.Interval Float
  deriving Repr

/-- Parse one finite-difference `u_bounds` entry. -/
def parseSolutionBounds (ctx : String) (j : Json) :
    Except String SolutionBounds := do
  let o ← Json.object ctx j
  let x ← Json.finiteFloat s!"{ctx}.x" (← Json.field ctx "x" o)
  let previous ← parseInterval s!"{ctx}.u_minus" (← Json.field ctx "u_minus" o)
  let center ← parseInterval s!"{ctx}.u" (← Json.field ctx "u" o)
  let next ← parseInterval s!"{ctx}.u_plus" (← Json.field ctx "u_plus" o)
  pure { point := x, previous, center, next }

/-- Configuration parsed from a PINN certificate JSON. -/
structure CertificateConfig where
  /-- The PDE residual expression, parsed with `parseExpr` during replay. -/
  pde : String
  /-- Grid spacing used by the exported finite-difference residual. -/
  spacing : Float
  /-- Input perturbation radius for interval checking. -/
  radius : Float
  /-- Number of sample points encoded in `points`. -/
  pointCount : Nat
  /--
  Sample points as a length-`pointCount` 1D tensor, the analogue of a `torch.Tensor` of sample
  coordinates loaded from a JSON or CSV list.
  -/
  points : Tensor Float [pointCount]

/-- A parsed and validated PINN certificate artifact. -/
structure Certificate where
  /-- Model and sampling configuration. -/
  config : CertificateConfig
  /-- Finite-difference residual intervals at each sample point, which the replay compares within
  `certTol` with the enclosure `finiteDifferenceResidual?`; the comparison is not a containment
  check. -/
  residualBounds : Array (FloatLib.Numerics.Interval Float)
  /-- Residual enclosures at each sample point from the PDE expression on derivative bounds. -/
  derivativeResidualBounds : Array (FloatLib.Numerics.Interval Float)
  /-- Solution enclosures for each three-point finite-difference stencil. -/
  solutionBounds : Array SolutionBounds

/--
Absolute tolerance for PINN artifact replay comparisons through `TorchLean.Numeric.isCloseAbs`.
It is a comparison policy, and no proof relates it to rounding or finite-difference truncation
error.
-/
def certTol : Float := 1e-5

/-- The reference scalar-output PINN architecture at an arbitrary input dimension. -/
def referenceArch (inputDim : Nat) : Architecture :=
  { inputDim := inputDim
    hiddenDims := #[16, 16]
    outputDim := 1
    activation := .tanh }

/--
Deterministic reference layers at an arbitrary input dimension.

The values mirror the bundled exporter and serve as demonstration parameters. Production checks
should load trained weights through
`TorchLeanExamples.Verification.PINN.PyTorch.Load.Checkpoint.ofJson?`.
-/
def referenceLayers {α : Type} [Storage α] [Context α] (inputDim : Nat) :
    Array (SomeLinear α) :=
  let firstWeight : Tensor α [16, inputDim] :=
    Tensor.stackLeading fun i => Tensor.stackLeading fun j =>
      let base := ((i.val + 1 : Nat) : α) * ((1 / 2) * (1 / 10))
      Tensor.scalar <| if j.val = 0 then base * 2 else base
  let eight : α := 4 * 2
  let firstBias : Tensor α [16] :=
    Tensor.stackLeading fun i =>
      Tensor.scalar <| (1 / 2) * (1 / 10) * ((i.val : Nat) : α) -
        (1 / 2) * (1 / 10) * eight
  let middleWeight : Tensor α [16, 16] :=
    Tensor.stackLeading fun i => Tensor.stackLeading fun j =>
      Tensor.scalar <| if i = j then 1 else (1 / 2) * (1 / 10)
  let middleBias : Tensor α [16] := Tensor.stackLeading fun _ => Tensor.scalar 0
  let hundredth : α := (1 / 10) * (1 / 10)
  let outputWeight : Tensor α [1, 16] :=
    Tensor.stackLeading fun _ => Tensor.stackLeading fun j =>
      Tensor.scalar <| (1 / 10) + hundredth * ((j.val : Nat) : α)
  let outputBias : Tensor α [1] := Tensor.stackLeading fun _ => Tensor.scalar 0
  #[{ inDim := inputDim, outDim := 16, layer := { weight := firstWeight, bias := firstBias } },
    { inDim := 16, outDim := 16, layer := { weight := middleWeight, bias := middleBias } },
    { inDim := 16, outDim := 1, layer := { weight := outputWeight, bias := outputBias } }]

/-- The reference PINN at the requested input dimension as a graph of registered operators, with
the reference layers as constants. -/
def referenceGraph {α : Type} [Storage α] [Context α] (inputDim : Nat) :
    Except String (IR.Graph × IR.Payload α) :=
  (referenceArch inputDim).toGraph (referenceLayers inputDim)

/--
Read the box of graph output `i` of a propagation pass as a scalar interval.

The output must have one entry, and the interval is its only coordinate, read exactly
(`FlatBox.toScalarBox`). A missing box or an output with another number of entries is reported with
`ctx` as the message prefix, so callers can name the failing pass.
-/
def outputInterval (ctx : String) (G : IR.Graph) (boxes : Array (Option (FlatBox Float)))
    (i : Nat) : Except String (FloatLib.Numerics.Interval Float) :=
  match BoundRun.outputBox G boxes i >>= FlatBox.toScalarBox with
  | .ok box => .ok { lo := box.lo.item, hi := box.hi.item }
  | .error msg => .error s!"{ctx}: {msg}"

/-- A PINN graph with its tangents along a direction: `graph` reads the PINN's input at graph
input `0` and a direction of the same size at graph input `1`. Graph output `0` is the PINN's
value, `1` its tangent along the direction and, when `hasSecond`, `3` the tangent of output `1`.
-/
structure Derivatives (α : Type) [Storage α] where
  /-- The PINN and its tangents. -/
  graph : IR.Graph
  /-- Its constants. -/
  payload : IR.Payload α
  /-- Whether `graph` has output `3`, the second tangent. -/
  hasSecond : Bool

/--
Extend the PINN graph `G` with payload `P` by graph input `1`, a direction of the shape of input
`0`, and take its tangent along that input (`IR.Graph.tangent`). With `second`, the tangent of
that graph, seeded with the first tangents of `G`'s nodes, adds the second tangents, and when it
fails (at an operator without a tangent rule, say) the first tangent graph is kept with
`hasSecond := false`. Without `second` it is not taken.

`G` must have one output, of one entry, and no input but input `0`: the tangent graph puts each
output's tangent after all of `G`'s outputs, so outputs `1` and `3` are the tangents only for one
output, and input `1` must be free for the direction.
-/
def Derivatives.ofGraph {α : Type} [Storage α] [Context α] (G : IR.Graph)
    (P : IR.Payload α) (second : Bool := true) : Except String (Derivatives α) := do
  let some (.input _ p) := G.nodes.find? (· matches .input 0 _)
    | throw "PINN graph has no input 0"
  let #[output] := G.outputs
    | throw s!"PINN graph has {G.outputs.size} outputs; its derivatives need one"
  match G.portBefore G.nodes.size output with
  | some q =>
      unless q.shape.size = 1 do
        throw s!"PINN graph output has {q.shape.size} entries; its derivatives need one"
  | none => throw "PINN graph output names no node output"
  if let some (.input k _) := G.nodes.find? (· matches .input (_ + 1) _) then
    throw s!"PINN graph has input {k}; its derivatives need input 0 alone"
  let direction : IR.Ref := ⟨G.nodes.size, 0⟩
  let G₀ : IR.Graph := { G with nodes := G.nodes.push (.input 1 p) }
  let seed (j : Nat) : Option IR.Ref :=
    match G₀.nodes[j]? with
    | some (.input 0 _) => some direction
    | _ => none
  let (G₁, P₁, first) ← G₀.tangent P seed
  unless second do return { graph := G₁, payload := P₁, hasSecond := false }
  match G₁.tangent P₁ fun j => if j < G₀.nodes.size then (first[j]?).join else none with
  | .ok (G₂, P₂, _) => pure { graph := G₂, payload := P₂, hasSecond := true }
  | .error _ => pure { graph := G₁, payload := P₁, hasSecond := false }

/--
Enclose graph outputs `1` and `3` of `D`, the first and second tangents along input axis `axis`,
with one interval pass over `D.graph` from the input box `xB`. A `none` component means the pass
produced no box at that output, or `D` has no second tangent.
-/
def axisDerivativeBounds (D : Derivatives Float) (xB : FlatBox Float) (inDim : Nat)
    (axis : Fin inDim) :
    Option (FloatLib.Numerics.Interval Float) × Option (FloatLib.Numerics.Interval Float) :=
  let direction : FlatBox Float := ⟨_, Box.point (Tensor.oneHot (α := Float) inDim (.scalar axis))⟩
  let boxes := Op.runIBP D.graph D.payload (Op.inputSeeds D.graph [xB, direction])
  let intervalAt (i : Nat) : Option (FloatLib.Numerics.Interval Float) :=
    (outputInterval "derivative" D.graph boxes i).toOption
  (intervalAt 1, if D.hasSecond then intervalAt 3 else none)

/-- Parse a PINN certificate JSON, requiring a PDE string, a positive spacing `h`, a radius `eps`
that passes `Verification.validateRadius`, at least one point and bound arrays with one entry per
point. `Json.asFloat?` reads a zero as `+0.0`, so the radius `-0.0`, which `validateRadius`
rejects, comes only from a negative decimal. -/
def parseCertificate (j : Json) : Except String Certificate := do
  let o ← Json.object "PINN certificate" j
  let po ← Json.object "PINN certificate.pinn"
    (← Json.field "PINN certificate" "pinn" o)
  -- The PDE expression is required. A default such as `u''(x) = 0` would use prime and equality
  -- syntax that `parseExpr` rejects, so a missing field could only fail later with a parse error.
  let pdeStr ←
    match Std.TreeMap.Raw.get? po "pde" with
    | some (.str s) => pure s
    | some Json.null | none => throw "PINN certificate.pinn.pde: missing PDE expression string"
    | some _ => throw "PINN certificate.pinn.pde: expected string"
  let spacing ← Json.finiteFloat "PINN certificate.pinn.h"
    (← Json.field "PINN certificate.pinn" "h" po)
  let radius ← Json.finiteFloat "PINN certificate.pinn.eps"
    (← Json.field "PINN certificate.pinn" "eps" po)
  unless spacing > 0.0 do
    throw s!"PINN certificate.pinn.h: expected a positive spacing, got {spacing}"
  Verification.validateRadius radius |>.mapError ("PINN certificate.pinn.eps: " ++ ·)
  let pointValues ← Json.finiteFloats "PINN certificate.pinn.points"
    (← Json.field "PINN certificate.pinn" "points" po)
  let pointCount := pointValues.size
  unless pointCount > 0 do
    throw "PINN certificate.pinn.points: expected at least one sample point"
  let points : Tensor Float [pointCount] := Tensor.from pointValues
  let rb ← Json.field "PINN certificate" "residual_bounds" o
  let residualBounds ← parseIntervals "PINN certificate.residual_bounds" rb pointCount
  let derivJ ← Json.field "PINN certificate" "residual_bounds_deriv" o
  let derivativeResidualBounds ←
    parseIntervals "PINN certificate.residual_bounds_deriv" derivJ pointCount
  let solutionJson ← Json.array "PINN certificate.u_bounds"
    (← Json.field "PINN certificate" "u_bounds" o)
  let solutionBounds ← solutionJson.mapIdxM fun i entry =>
    parseSolutionBounds s!"PINN certificate.u_bounds[{i}]" entry
  unless solutionBounds.size = pointCount do
    throw
      s!"PINN certificate.u_bounds: expected {pointCount} entries, got {solutionBounds.size}"
  pure
    { config := { pde := pdeStr, spacing, radius, pointCount, points }
      residualBounds
      derivativeResidualBounds
      solutionBounds }

/-- Bounds on the central second difference $(u(x+h)-2u(x)+u(x-h))/h^2$, with `spacing` as $h$,
from intervals for the three stencil values, by `ODE.AST.Arith.eval`: every operation, the square
of $h$ and the quotient included, is rounded outward, so the result contains the quotient at every
choice of the three values in their intervals. `none` when an interval is not finite and ordered,
when the enclosure of $h^2$ does not avoid zero, or when a bound overflows. -/
def finiteDifferenceResidual? (previous center next : FloatLib.Numerics.Interval Float)
    (spacing : Float) : Option (FloatLib.Numerics.Interval Float) := do
  let h : ODE.AST.Arith (FloatLib.Numerics.Interval Float) := .const spacing spacing
  let numerator : ODE.AST.Arith (FloatLib.Numerics.Interval Float) :=
    .add (.sub (.leaf next) (.mul (.const 2 2) (.leaf center))) (.leaf previous)
  let (lo, hi) ← (ODE.AST.Arith.div numerator (.mul h h)).eval (· == .div)
    fun v => some (v.lo, v.hi)
  pure { lo, hi }

end TorchLeanExamples.Verification.PINN
