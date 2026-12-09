/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Verification.PINN
public import TorchLeanExamples.Verification.PINN.PDEParse
public import TorchLeanExamples.Verification.PINN.ResidualAffine
public import TorchLean.NN.CLI.Command -- shake: keep
public import TorchLeanExamples.Verification.PINN.PyTorch.Model -- shake: keep

/-!
# PINN CLI

An interactive tool that bounds the PDE residual of a trained physics-informed neural network
(PINN) over a box of inputs. It
- parses a compact PDE mini-language (`PDEAST.Expr`, read by `PDEParse.parseExpr`),
- evaluates that expression using interval bounds for `u`, `du` and `d2u`,
- computes those primitive bounds by IBP/CROWN-style propagation on the network's graph of
  registered operators and its tangent graphs (`ofGraph`), built once per model and only for the
  derivatives the expression reads (`prepare`),
- optionally tightens bounds by splitting the input box into pieces that cover it
  (`Graph.Refinement.bound`).

Use it to inspect residual bounds while iterating on a PDE expression or an input box. A stable
artifact for docs, papers or CI comes from the certificate checker:
`scripts/lake.sh exe verify -- pinn-cert [TorchLeanExamples/Verification/PINN/pinn_cert.json]`

Run this CLI via the unified verification dispatcher:
`scripts/lake.sh exe verify -- pinn-cli -- [flags] "<PDE>" x eps`
or for 2D:
`scripts/lake.sh exe verify -- pinn-cli -- [flags] "<PDE>" x y eps`

Examples:
- `scripts/lake.sh exe verify -- pinn-cli -- "u_xx + u" 0.0 0.1`
- `scripts/lake.sh exe verify -- pinn-cli -- "u_t - u_xx" 0.0 0.0 0.05`

References:
- PINNs: `https://arxiv.org/abs/1711.10561`
- IBP: `https://arxiv.org/abs/1810.12715`
- CROWN: `https://arxiv.org/abs/1811.00866`
-/

@[expose] public section


namespace TorchLeanExamples.Verification.PINN.CLI
open TorchLean
open TorchLeanExamples.Verification.PINN.PDEAST
open TorchLeanExamples.Verification.PINN.ResidualAffine
open TorchLeanExamples.Verification.PINN.PyTorch.Load
open TorchLeanExamples.Verification.PINN.PDEParse

open CROWN
open Derivatives
open TorchLean.Tensor

/-- Bound method for the PINN output value, selected by `--method`: interval-only (`ibp`), the
output's box in full CROWN (`crown-fwd`) or the backward objective (`crown-bwd`). -/
inductive BoundMethod
  /-- The IBP interval alone (`ibp`). -/
  | ibp
  /-- The output box of full CROWN (`crown-fwd`). -/
  | crownFwd
  /-- The CROWN backward objective (`crown-bwd` or `crown`). -/
  | crownBwd

instance : ToString BoundMethod :=
  ⟨fun
    | .ibp => "ibp"
    | .crownFwd => "crown-fwd"
    | .crownBwd => "crown-bwd"⟩

/-- The PINN graph `G` with payload `P`, prepared once for the primitive bounds of a residual on
any input box (`prepare`): the width of its input vector, the primitives the residual reads and,
when it reads a derivative, its tangent graphs. -/
structure Prepared where
  /-- The PINN graph. -/
  graph : IR.Graph
  /-- Its constants. -/
  payload : IR.Payload Float
  /-- The width of its input vector, positive. -/
  inDim : Nat
  /-- Whether the residual reads the primitive. -/
  reads : Primitive → Bool
  /-- The tangent graphs (`Derivatives.ofGraph`), with the second tangents when the residual reads
  a second derivative, or `none` when it reads no derivative or the tangents fail. -/
  derivatives? : Option (Derivatives Float)

/-- Prepare the PINN graph `G` with payload `P`, for 1D and 2D models, for the primitive bounds of
the residual `expr`: read its input width and build the tangent graphs only when `expr` reads a
derivative, and their second tangents only when it reads a second derivative. -/
def prepare (G : IR.Graph) (P : IR.Payload Float) (expr : PDEAST.Expr) :
    Except String Prepared := do
  let inDim : Nat ←
    match G.nodes.find? (· matches .input 0 _) with
    | some (.input _ p) =>
      match p.shape with
      | .dim n .scalar => pure n
      | _ => throw "PINN input node must have a one-dimensional vector shape"
    | _ => throw "PINN graph has no input node"
  unless 0 < inDim do throw "PINN input dimension must be positive"
  let reads (leaf : Primitive) := expr.anyLeaf (· == leaf)
  -- When `Derivatives.ofGraph` fails, every derivative bound is `none`.
  let derivatives? :=
    if [Primitive.du .x, .du .y, .d2u .x, .d2u .y].any reads then
      (ofGraph G P (reads (.d2u .x) || reads (.d2u .y))).toOption
    else none
  pure { graph := G, payload := P, inDim, reads, derivatives? }

/-- The primitive bounds of `prepared` over the input box `xB`: `u` by IBP or, with `crown-fwd` or
`crown-bwd`, by CROWN whenever it gives a bound, and each first or second derivative the residual
reads, by one interval pass over the tangent graphs along its axis. A derivative the residual does
not read, or without a tangent graph, is `none`, never zero. -/
def Prepared.boundsAt (prepared : Prepared) (xB : FlatBox Float)
    (uMethod : BoundMethod := .ibp) : Except String PrimitiveBounds := do
  let G := prepared.graph
  let P := prepared.payload
  let table := Op.IntervalTable.ibp G P xB
  let ibp := table.boxes
  let uBox ← outputInterval "IBP failed at output" G ibp 0
  let endpoints (iv? : Option (FloatLib.Numerics.Interval Float)) : Option (Float × Float) :=
    iv?.map fun iv => (iv.lo, iv.hi)
  let along (axis : Axis) (index : Nat) : Option (Float × Float) × Option (Float × Float) :=
    match prepared.derivatives? with
    | some D =>
      let (readsFirst, readsSecond) := (prepared.reads (.du axis), prepared.reads (.d2u axis))
      if h : index < prepared.inDim ∧ (readsFirst || readsSecond) then
        let (first, second) := axisDerivativeBounds D xB prepared.inDim ⟨index, h.1⟩
        (if readsFirst then endpoints first else none,
          if readsSecond then endpoints second else none)
      else (none, none)
    | none => (none, none)
  let (duX, d2uX) := along .x 0
  let (duY, d2uY) := along .y 1
  let base : PrimitiveBounds :=
    { u := some (uBox.lo, uBox.hi), duX := duX, duY := duY, d2uX := d2uX, d2uY := d2uY }
  match uMethod with
  | .ibp => pure base
  | .crownFwd =>
    match crownOutputBoundsNodewise table with
    | some (al, ah) => pure { base with u := some (al, ah) }
    | none => pure base
  | .crownBwd =>
    match crownUBoundsBackward table with
    | some (al, ah) => pure { base with u := some (al, ah) }
    | none => pure base

/-- The residual bounds of `pinn-cli`: the residual `expr` over the input box `box`, from the
primitive bounds that `bounds` computes on each box, refined by `Graph.Refinement.bound` with
at most `2 ^ (box.dim * splitDepth) - 1` splits, so at most `2 ^ (box.dim * splitDepth)` pieces.
Each split cuts a box at the computed cut `lo / 2 + hi / 2` of its widest axis among those where
that cut lies strictly inside (`FlatBox.split?`), so the pieces cover `box`. The cut is the
midpoint up to rounding: in binary64, with `δ` the least positive subnormal, `[δ, 5δ]` is cut at
`2δ` and not at its midpoint `3δ`, and `[1, 1 + 2^-52]` is not cut, since its cut rounds to an
endpoint. The budget is shared by the whole split tree, not counted per axis: an axis without an
interior cut is skipped, and the others take its cuts. The hull of the bounds of two halves is
intersected with the bounds of the box they cut, is the bound alone when that box has none, and
is replaced by them when the two are disjoint or a half has none. -/
def residual (bounds : FlatBox Float → Except String PrimitiveBounds) (splitDepth : Nat)
    (expr : PDEAST.Expr) (box : FlatBox Float) : Except String (Float × Float) := do
  let enclose (piece : FlatBox Float) : Option (FlatBox Float) := do
    let (lo, hi) ← expr.eval isResidualOp (← (bounds piece).toOption).get?
    pure ⟨1, Tensor.full [1] lo, Tensor.full [1] hi⟩
  match Graph.Refinement.bound enclose box (2 ^ (box.dim * splitDepth) - 1) with
  | some r =>
    if h : 0 < r.dim then pure (r.box.lo.getScalar ⟨0, h⟩, r.box.hi.getScalar ⟨0, h⟩)
    else throw "PDE evaluation failed: no residual bound"
  | none =>
    let _ ← bounds box
    throw "PDE evaluation failed: a primitive is missing, or a bound is not a finite interval"

/--
Load optional PyTorch-exported PINN weights for the exploratory CLI.

If the file cannot be read or parsed, does not match the expected shapes, has the wrong input
dimension or more than one output (the PDE is of a scalar `u`), the CLI prints a warning and falls
back to the given built-in graph and payload. That permissive fallback suits `pinn-cli` as an
interactive inspection tool, while stable certificate checkers should reject bad artifacts.
-/
def loadWeightsOrDefault
    (weights? : Option String)
    (expectedInputDim : Nat)
    (default : IR.Graph × IR.Payload Float) :
    IO (IR.Graph × IR.Payload Float) := do
  match weights? with
  | none => pure default
  | some path => do
      try
        let j ← Json.readFile path
        match Checkpoint.ofJson? j with
        | some sd =>
            if sd.inputDim ≠ expectedInputDim then
              IO.eprintln <|
                (s!"[PINN] Loaded weights expect input dim={sd.inputDim}; using " ++
                  s!"built-in {expectedInputDim}D weights.")
              pure default
            else if sd.outputDim ≠ 1 then
              IO.eprintln <|
                (s!"[PINN] Loaded weights have {sd.outputDim} outputs; using " ++
                  "built-in weights with one output.")
              pure default
            else
              IO.ofExcept (Checkpoint.toGraph (fun x => x) sd)
        | none =>
            IO.eprintln <|
              ("[PINN] Weights JSON did not match expected shapes; falling back to " ++
                "built-in weights")
            pure default
      catch e =>
        IO.eprintln s!"[PINN] Failed to parse weights JSON: {e}; falling back to built-in weights"
        pure default

/-- Parse a `--method` value, ignoring case, with `crown` as an alias of `crown-bwd`. -/
def BoundMethod.parse? (s : String) : Option BoundMethod :=
  match s.toLower with
  | "ibp" => some .ibp
  | "crown" => some .crownBwd
  | "crown-fwd" => some .crownFwd
  | "crown-bwd" => some .crownBwd
  | _ => none

/-- Parsed options for the PINN residual CLI. -/
structure Options where
  /-- Bound propagation method used for the output interval. -/
  method : BoundMethod := .ibp
  /-- Optional PyTorch-exported PINN weights JSON. -/
  weights? : Option String := none
  /-- The split budget: at most `2 ^ (dim * splitDepth) - 1` splits of an input box with `dim`
  axes (`0` for no splitting), shared by all its pieces (`CLI.residual`). -/
  splitDepth : Nat := 0

/-- Parse recognized flags and return the remaining positional arguments. -/
def parseFlags (args : List String) : Except String (Options × List String) := do
  let args := CLI.dropDashDash args
  let (weights?, args) ← CLI.takeFlagValue? args "weights"
  let (splitDepth, args) ← CLI.takeNatFlag args "split-depth" (default := 0)
  let (method, args) ←
    CLI.takeParsedFlag args "method" (default := "ibp") fun s =>
      match BoundMethod.parse? s with
      | some method => pure method
      | none => throw s!"--method: expected ibp, crown, crown-fwd, or crown-bwd; got `{s}`"
  pure ({ method := method, weights? := weights?, splitDepth := splitDepth }, args)

/--
Entry point of the interactive PINN residual-bounding tool `pinn-cli`. Certificate checking goes
through
`scripts/lake.sh exe verify -- pinn-cert [TorchLeanExamples/Verification/PINN/pinn_cert.json]`.

Run it in 1D or 2D as
```text
scripts/lake.sh exe verify -- pinn-cli -- [--method=ibp|crown-fwd|crown-bwd] [--split-depth=N]
  [--weights=PATH.json] "<PDE>" x eps
scripts/lake.sh exe verify -- pinn-cli -- [flags] "<PDE>" x y eps
```
-/
def boundResidual (args : List String) : IO Unit := do
  let (options, rest) ←
    match parseFlags args with
    | .ok parsed => pure parsed
    | .error e => throw <| IO.userError e
  let usage :=
    "Usage:\n  lake exe verify -- pinn-cli -- " ++
      "[--method=ibp|crown-fwd|crown-bwd] [--split-depth=N] " ++
      "[--weights=path.json] \"<PDE>\" x eps   " ++
      " # 1D\n  lake exe verify -- pinn-cli -- " ++
      "[--method=ibp|crown-fwd|crown-bwd] [--split-depth=N] " ++
      "[--weights=path.json] \"<PDE>\" x y eps " ++
      " # 2D"
  -- The PDE, the one or two coordinates of the center and the radius.
  let (pdeStr, coordinateStrs, epsStr) ←
    match rest with
    | [pdeStr, xStr, epsStr] => pure (pdeStr, [xStr], epsStr)
    | [pdeStr, xStr, yStr, epsStr] => pure (pdeStr, [xStr, yStr], epsStr)
    | _ => throw <| IO.userError usage
  let (some coordinates, some eps) := (coordinateStrs.mapM CLI.parseFloatLit?,
      CLI.parseFloatLit? epsStr)
    | throw <| IO.userError s!"invalid float input(s): {coordinateStrs}, eps={epsStr}"
  unless coordinates.all (·.isFinite) do
    throw <| IO.userError s!"the coordinates must be finite, got {coordinates}"
  IO.ofExcept (Verification.validateRadius eps)
  let expr ←
    match parseExpr (fun _ => none) pdeStr with
    | .ok e => pure e
    | .error msg => throw <| IO.userError s!"Parse error: {msg}"
  let (g, payload) ← loadWeightsOrDefault options.weights? coordinates.length
    (← IO.ofExcept (referenceGraph coordinates.length))
  let center : Tensor Float [coordinates.length] :=
    Tensor.stackLeading fun i => Tensor.scalar coordinates[i]
  let prepared ← IO.ofExcept (prepare g payload expr)
  let (lo, hi) ← IO.ofExcept <| residual (prepared.boundsAt · options.method)
    options.splitDepth expr (FlatBox.linfBox center (Tensor.full _ eps))
  let point := match coordinates with
    | [x] => s!"x={x}"
    | _ => s!"(x,y)=({",".intercalate (coordinates.map toString)})"
  IO.println <|
    s!"PDE='{pdeStr}' at {point}, eps={eps}, method={options.method}, " ++
      s!"splitDepth={options.splitDepth}: residual ∈ [{lo},{hi}]"

end TorchLeanExamples.Verification.PINN.CLI
