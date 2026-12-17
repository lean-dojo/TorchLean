/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Verification.ODE.Verify
public import TorchLeanExamples.Verification.PINN
public import TorchLeanTest.Harness.Exact
public import TorchLeanTest.Harness.Model
public import TorchLeanTest.Harness.Rule

/-!
# Checkpoints in the PyTorch state-dictionary layout build operator graphs

`run` reads PINN checkpoints in the PyTorch state-dictionary layout and builds their graphs of
registered operators: the bundled `zero_mlp` and `zero_siren` files under
`TorchLeanExamples/Verification/ODE/`, and a tanh and a ReLU checkpoint written here. The ODE
corridor graphs with their tangent graphs are built from the MLP, SIREN, tanh and ReLU files on the
direct path and from the MLP, tanh and ReLU files on the TorchLean model path. Each must load and
build (`Graph.Builder.build`, which runs `Graph.check`), and `run` fails when one is rejected. `run`
also checks that `Graph.tangent` accepts a seed only from a value output of the seeded input's
shape, and:

* `checkRoutes`: both ODE routes lower the same layer chain that a checkpoint loads. For the tanh
  and the ReLU checkpoint at four times, the two corridor graphs give `u(t)` and `u'(t)` within
  `1e-12` of `jet` in binary128, the chain through `Linear.forward` with the activation and its
  derivative on the checkpoint's weights, and interval propagation over the box of radius `1/8`
  around each time encloses that value and derivative at nine points of the box, which tests the
  ReLU network alone, since the host enclosure of `tanh` is `[-1, 1]`. The checkpoint's layers and
  architecture have the file's widths;
* `checkRefusals`: `LinearChain.ofLayers` rejects no layers and widths that do not chain,
  `Checkpoint.ofJson?` a state dict whose widths do not chain and an unknown activation, both ODE
  routes a network with two outputs, and the TorchLean model route the SIREN file.

Whether another checkpoint builds depends on its own graph, payload and outputs, and a built graph
says nothing about a certificate's soundness.
-/

@[expose] public section

namespace TorchLeanTest.Verification.BuilderImport
open TorchLean TorchLean.Tensor
open TorchLeanTest.Harness.Exact (Wide floatOfRat wideOfFloat)
open TorchLeanTest.Harness.Model (readValue readValues)

/-- The number of nodes of a built graph of registered operators. -/
def builtSize {α : Type} [Storage α] (model : Except String (IR.Graph × IR.Payload α)) :
    Except String Nat :=
  model.map (·.1.nodes.size)

/-- A PINN checkpoint with two tanh hidden layers of width 3. -/
def tanhCheckpoint : String :=
  "{\"meta\": {\"activation\": \"tanh\"}, " ++
  "\"layers.0.weight\": [[0.5], [-0.25], [1.0]], \"layers.0.bias\": [0.1, 0.0, -0.1], " ++
  "\"layers.1.weight\": [[0.3, -0.2, 0.1], [0.0, 0.4, -0.5], [0.2, 0.2, 0.2]], " ++
  "\"layers.1.bias\": [0.0, 0.1, 0.0], " ++
  "\"layers.2.weight\": [[1.0, -1.0, 0.5]], \"layers.2.bias\": [0.0]}"

/-- A PINN checkpoint with one ReLU hidden layer of width 2. -/
def reluCheckpoint : String :=
  "{\"meta\": {\"activation\": \"relu\"}, " ++
  "\"layers.0.weight\": [[1.0], [-1.0]], \"layers.0.bias\": [0.0, 0.5], " ++
  "\"layers.1.weight\": [[0.5, 0.25]], \"layers.1.bias\": [0.0]}"

/-- A checkpoint with one ReLU hidden layer of width 2 and two outputs. -/
def twoOutputCheckpoint : String :=
  "{\"meta\": {\"activation\": \"relu\"}, " ++
  "\"layers.0.weight\": [[1.0], [-1.0]], \"layers.0.bias\": [0.0, 0.5], " ++
  "\"layers.1.weight\": [[0.5, 0.25], [1.0, 0.0]], \"layers.1.bias\": [0.0, 0.0]}"

/-- A state dict whose second layer reads three inputs after a layer of two outputs. -/
def unchainedCheckpoint : String :=
  "{\"layers.0.weight\": [[1.0], [-1.0]], \"layers.0.bias\": [0.0, 0.5], " ++
  "\"layers.1.weight\": [[0.5, 0.25, 1.0]], \"layers.1.bias\": [0.0]}"

/-- A one-layer checkpoint with an activation the loader does not know. -/
def geluCheckpoint : String :=
  "{\"meta\": {\"activation\": \"gelu\"}, " ++
  "\"layers.0.weight\": [[1.0]], \"layers.0.bias\": [0.0]}"

/-- The PINN graph of a checkpoint file. -/
def pinnCheckpoint (path : System.FilePath) : IO (Except String Nat) := do
  let j ← Json.readFile path
  match TorchLeanExamples.Verification.PINN.PyTorch.Load.Checkpoint.ofJson? j with
  | some sd =>
      pure
          (builtSize
          (TorchLeanExamples.Verification.PINN.PyTorch.Load.Checkpoint.toGraph
          (α := Float) (fun x => x) sd))
  | none => pure (.error s!"cannot load {path}")

/-- The ODE corridor graph with its tangent graph of a checkpoint file. -/
def odeCheckpoint (backend : TorchLeanExamples.Verification.ODE.Verify.ModelImport)
    (path : System.FilePath) : IO (Except String Nat) := do
  let m ← TorchLeanExamples.Verification.ODE.Verify.loadModelFloat backend path.toString
  pure (.ok m.graph.nodes.size)

/-- Every checkpoint case, by name, with the number of nodes of its operator graph. -/
def cases (tanhPath reluPath : System.FilePath) : List (String × IO (Except String Nat)) :=
  let ode : System.FilePath := "TorchLeanExamples/Verification/ODE"
  [ ("PINN checkpoint zero_mlp", pinnCheckpoint (ode / "zero_mlp.json")),
    ("PINN checkpoint zero_siren", pinnCheckpoint (ode / "zero_siren.json")),
    ("PINN checkpoint tanh", pinnCheckpoint tanhPath),
    ("PINN checkpoint ReLU", pinnCheckpoint reluPath),
    ("ODE direct zero_mlp", odeCheckpoint .graph (ode / "zero_mlp.json")),
    ("ODE direct zero_siren", odeCheckpoint .graph (ode / "zero_siren.json")),
    ("ODE direct tanh", odeCheckpoint .graph tanhPath),
    ("ODE direct ReLU", odeCheckpoint .graph reluPath),
    ("ODE torchlean zero_mlp", odeCheckpoint .program (ode / "zero_mlp.json")),
    ("ODE torchlean tanh", odeCheckpoint .program tanhPath),
    ("ODE torchlean ReLU", odeCheckpoint .program reluPath) ]

/-- The value and the derivative along `dx` of the layer chain `c` at `x`, through
`Linear.forward`, with the activation `act` of derivative `act'` between consecutive layers. -/
def jet {α : Type} [Storage α] [Context α] (act act' : α → α) :
    {inDim outDim : Nat} → PyTorch.LinearChain α inDim outDim → Tensor α [inDim] →
      Tensor α [inDim] → Tensor α [outDim] × Tensor α [outDim]
  | _, _, .last l, x, dx => (l.forward x, linearPart l dx)
  | _, _, .cons l tail, x, dx =>
      let z := l.forward x
      jet act act' tail (Tensor.map act z)
        (Tensor.zipWith (fun a d => act' a * d) z (linearPart l dx))
where
  /-- `W dx`, the layer without its bias. -/
  linearPart {i o : Nat} (l : Linear α i o) (dx : Tensor α [i]) : Tensor α [o] :=
    ({ weight := l.weight, bias := Tensor.full [o] 0 } : Linear α i o).forward dx

/-- `u` and `u'` of `jet` at the time `t` on the binary128 chain `c`, read exactly. -/
def jetAt (act act' : Wide → Wide) {inDim outDim : Nat} (c : PyTorch.LinearChain Wide inDim outDim)
    (label : String) (t : Wide) : IO (Array ℚ) := do
  let (u, du) := jet act act' c (Tensor.full _ t) (Tensor.full _ 1)
  readValues label (u.toArray ++ du.toArray)

/-- The outputs `u(t)` and `u'(t)` of a corridor model, each read as a scalar. -/
def corridorAt (m : TorchLeanExamples.Verification.ODE.Verify.CorridorModel Float) (t : Float) :
    IO (Array Float) := do
  let values ← IO.ofExcept (Harness.Rule.evalAt m.graph [⟨.value [1], Tensor.full [1] t⟩] m.payload)
  values.toArray.mapM fun v => do
    let some y := (← IO.ofExcept v.toSomeTensor).tensor.toArray[0]?
      | throw <| IO.userError "corridor graph: an empty output"
    pure y

/-- The widths of a checkpoint's layers, in order. -/
def widths (sd : TorchLeanExamples.Verification.PINN.PyTorch.Load.Checkpoint) :
    Array (Nat × Nat) :=
  sd.layers.layers.map fun l => (l.inDim, l.outDim)

/-- `checkRoutes` of the module doc, on the tanh checkpoint at `tanhPath` and the ReLU checkpoint
at `reluPath`, at times whose boxes stay away from the ReLU network's kinks `0` and `1/2`.

The weights convert to binary128 exactly. No roundoff theorem covers these graphs, so the tolerance
is stated. The values and derivatives of `jet` there are below `3` (checked). Each output of a
corridor graph takes under a hundred roundings and `Float.tanh` calls, each off by at most
`4 · 2^-53 · 3` on values below `3` if the C library's `tanh` is within two units of `2^-52`, which
no standard guarantees. The layers (rows of `|W|` summing to at most `2.5`) and the activations
(slopes at most `1`, `|tanh''| < 1`) amplify each by at most `5`, so the error is below
`100 · 5 · 4 · 2^-53 · 3 < 7e-13`, inside `1e-12`. The largest gap measured is `1.9e-16`.

The containment compares the propagated `Float` bounds with `jet` exactly. Lean's `Float.tanh` has
no proved error bound, so the host enclosure of `tanh` is `[-1, 1]` and the tanh network's
intervals are the same on every box (`±2.5` for the value); the ReLU network's value intervals
depend on the box. -/
def checkRoutes (tanhPath reluPath : System.FilePath) : IO Unit := do
  let tanh (z : Wide) : Wide := FloatLib.Numerics.MathFunctions.tanh z
  let tanh' (z : Wide) : Wide := 1 - tanh z * tanh z
  let relu (z : Wide) : Wide := if z > 0 then z else 0
  let relu' (z : Wide) : Wide := if z > 0 then 1 else 0
  let cases := [(tanhPath, tanh, tanh', #[(1, 3), (3, 3), (3, 1)]),
    (reluPath, relu, relu', #[(1, 2), (2, 1)])]
  for (path, act, act', expected) in cases do
    let some sd := TorchLeanExamples.Verification.PINN.PyTorch.Load.Checkpoint.ofJson?
        (← Json.readFile path)
      | throw <| IO.userError s!"cannot load {path}"
    unless widths sd == expected && sd.arch.linearDims == expected do
      throw <| IO.userError s!"{path}: widths {widths sd} and {sd.arch.linearDims}, not {expected}"
    let chain := sd.layers.map wideOfFloat
    let routes := [("direct", TorchLeanExamples.Verification.ODE.Verify.ModelImport.graph),
      ("torchlean", .program)]
    for (route, backend) in routes do
      let m ← TorchLeanExamples.Verification.ODE.Verify.loadModelFloat backend path.toString
      for t in #[-0.75, -0.2, 0.25, 0.9] do
        let place := s!"{path}, {route} route at {t}"
        let reference ← jetAt act act' chain place (wideOfFloat t)
        unless reference.all fun q => |q| < 3 do
          throw <| IO.userError s!"{place}: binary128 u and u' {reference.map floatOfRat}"
        let graph ← readValues place (← corridorAt m t)
        unless graph.size == 2 && (graph.zip reference).all fun (a, b) => |a - b| ≤ 1 / 10 ^ 12 do
          throw <| IO.userError s!"{place}: u and u' {graph.map floatOfRat}, binary128 \
            {reference.map floatOfRat}"
        let (lo, hi) := (t - 0.125, t + 0.125)
        let box : CROWN.FlatBox Float := ⟨1, ⟨Tensor.full [1] lo, Tensor.full [1] hi⟩⟩
        let boxes := CROWN.Op.runIBP m.graph m.payload (CROWN.Op.inputSeeds m.graph [box])
        let bounds ← #[0, 1].mapM fun k => do
          let I ← IO.ofExcept
            (TorchLeanExamples.Verification.PINN.outputInterval place m.graph boxes k)
          pure (← readValue s!"{place}: output {k}" I.lo, ← readValue s!"{place}: output {k}" I.hi)
        let (a, b) := (← readValue place lo, ← readValue place hi)
        for k in [0:9] do
          let z : ℚ := a + (b - a) * k / 8
          let exact ← jetAt act act' chain place (z : Wide)
          unless (exact.zip bounds).all fun (y, l, h) => l ≤ y && y ≤ h do
            throw <| IO.userError s!"{place}: binary128 u and u' {exact.map floatOfRat} at \
              {floatOfRat z}, outside {bounds.map fun (l, h) => (floatOfRat l, floatOfRat h)}"

/-- Whether loading the corridor model of `path` along `backend` throws. -/
def odeRefused (backend : TorchLeanExamples.Verification.ODE.Verify.ModelImport)
    (path : System.FilePath) : IO Bool :=
  try
    discard <| TorchLeanExamples.Verification.ODE.Verify.loadModelFloat backend path.toString
    pure false
  catch _ => pure true

/-- `checkRefusals` of the module doc; the two-output checkpoint is written under `dir`. -/
def checkRefusals (dir : System.FilePath) : IO Unit := do
  let layer (i o : Nat) : SomeLinear Float :=
    { inDim := i, outDim := o
      layer := { weight := Tensor.full [o, i] 1, bias := Tensor.full [o] 0 } }
  let chained := fun (layers : Array (SomeLinear Float)) =>
    match PyTorch.LinearChain.ofLayers layers with
    | .ok ⟨_, _, c⟩ => some (c.layers.map fun l => (l.inDim, l.outDim))
    | .error _ => none
  unless chained #[] == none && chained #[layer 1 2, layer 3 1] == none &&
      chained #[layer 1 2, layer 2 1] == some #[(1, 2), (2, 1)] do
    throw <| IO.userError "LinearChain.ofLayers: unexpected acceptance"
  for (name, text) in [("unchained", unchainedCheckpoint), ("gelu", geluCheckpoint)] do
    let json ← IO.ofExcept (Lean.Json.parse text)
    if (TorchLeanExamples.Verification.PINN.PyTorch.Load.Checkpoint.ofJson? json).isSome then
      throw <| IO.userError s!"Checkpoint.ofJson? accepted the {name} checkpoint"
  let twoPath := dir / "two_outputs.json"
  IO.FS.writeFile twoPath twoOutputCheckpoint
  let siren : System.FilePath := "TorchLeanExamples/Verification/ODE/zero_siren.json"
  unless (← odeRefused .graph twoPath) && (← odeRefused .program twoPath) &&
      (← odeRefused .program siren) do
    throw <| IO.userError "an ODE route accepted a two-output network or the TorchLean route sin"

/-- The entries of a value port's tensor, or none. -/
def entries : ErasedValue Float → Option (Array Float)
  | ⟨⟨.value, _⟩, y⟩ => some (Tensor.toArray y)
  | _ => none

/-- `G` with payload `Q`, with every broadcast of a one-entry constant `x` to the shape `t`
replaced by the constant `Tensor.full t x`, built here from `x` and `t`: the form of the
forward-mode rules' constants before `Tangent.State.fill` broadcast them. -/
def materialized (G : IR.Graph) (Q : IR.Payload Float) : IR.Graph × IR.Payload Float :=
  let full (i : Nat) : Option (ErasedValue Float) :=
    match (G.nodes[i]? : Option IR.Node) with
    | some (.op ⟨_, _, @Op.broadcast _ t _ _ .scalar⟩ refs) =>
        match refs.toList with
        | [r] => (Q.const? r.node).bind entries |>.bind fun xs =>
            if xs.size = 1 then some ⟨Port.value t, Tensor.full t (xs.getD 0 0)⟩ else none
        | _ => none
    | _ => none
  ({ G with nodes := G.nodes.mapIdx fun i n =>
      match full i with
      | some v => .const v.1
      | none => n },
   { Q with const? := fun i => (full i).orElse fun _ => Q.const? i })

/-- The constants of the forward-mode rules: the tangent graph of `tanh (linear x)` at a batch of
64 rows of 20 features into 5 adds the tanh rule's `1` as one scalar broadcast to `[64, 5]`
(`Tangent.State.fill`), so no constant of the graph has more entries than the weight, and the
linear rule's zero bias as a constant of 5 entries (`Tangent.State.constant`), from which interval
propagation reads it. The one broadcast scalar is `1`. Against the same graph with each broadcast
materialized as the full constant of its scalar (`materialized`), the graph's outputs and the
interval boxes of the value and the tangent have the same words. -/
def checkTangentConstants : IO Unit := do
  let weight : Tensor Float [5, 20] := Tensor.ofFlatFn fun i => (i.val % 7).toFloat / 8 - 0.3
  let bias : Tensor Float [5] := Tensor.ofFlatFn fun i => i.val.toFloat / 4
  let g : IR.Graph :=
    ⟨#[.input 0 (.value [64, 20]), .const (.value [5, 20]), .const (.value [5]),
      .op ⟨_, _, Op.linear (lead := [64]) (inDim := 20) (outDim := 5)⟩ #[⟨1, 0⟩, ⟨2, 0⟩, ⟨0, 0⟩],
      .op ⟨_, _, Op.tanh (s := [64, 5])⟩ #[⟨3, 0⟩], .input 1 (.value [64, 20])], #[⟨4, 0⟩]⟩
  let P : IR.Payload Float :=
    { const? := fun i => if i = 1 then some ⟨.value [5, 20], weight⟩
        else if i = 2 then some ⟨.value [5], bias⟩ else none }
  let (G, Q, _) ← IO.ofExcept (g.tangent P fun j => if j = 0 then some ⟨5, 0⟩ else none)
  let sizes := (List.range G.nodes.size).filterMap fun i => (Q.const? i).map (·.1.shape.size)
  unless sizes.all (· ≤ 100) && sizes.contains 1 && sizes.contains 5 do
    throw <| IO.userError s!"tangent constants of sizes {sizes}"
  let x : Tensor Float [64, 20] := Tensor.ofFlatFn fun i => ((i.val * 37) % 101).toFloat / 50 - 1
  let d : Tensor Float [64, 20] := Tensor.ofFlatFn fun i => ((i.val * 13) % 17).toFloat / 9 - 0.9
  let inputs : List (ErasedValue Float) := [⟨.value [64, 20], x⟩, ⟨.value [64, 20], d⟩]
  -- The broadcast scalars are the tanh rule's `1`.
  let scalars := (List.range G.nodes.size).filterMap fun i =>
    match (G.nodes[i]? : Option IR.Node) with
    | some (.op ⟨_, _, .broadcast _ _⟩ refs) =>
        refs.toList.head?.bind fun r => (Q.const? r.node).bind entries
    | _ => none
  unless scalars == [#[1]] do
    throw <| IO.userError s!"the broadcast constants of the tangent graph are {scalars}"
  let (G', Q') := materialized G Q
  unless G'.nodes.size == G.nodes.size && G'.nodes != G.nodes do
    throw <| IO.userError "the tangent graph has no broadcast constant to materialize"
  let outputs ← IO.ofExcept (G.eval Q inputs)
  let outputs' ← IO.ofExcept (G'.eval Q' inputs)
  unless outputs.length == 2 && outputs.length == outputs'.length &&
      (outputs.zip outputs').all fun (y, y') => match entries y, entries y' with
        | some a, some b => Harness.isBitwiseEqual a b
        | _, _ => false do
    throw <| IO.userError "the tangent graph's outputs differ from the materialized graph's"
  let flat (t : Tensor Float [64, 20]) : Tensor Float [1280] :=
    Tensor.ofFlatFn fun i => t.toArray.getD i.val 0
  let xBox := CROWN.FlatBox.linfBox (flat x) (Tensor.full [1280] (1 / 64))
  let direction : CROWN.FlatBox Float := ⟨1280, CROWN.Box.point (flat d)⟩
  let boxes := CROWN.Op.runIBP G Q (CROWN.Op.inputSeeds G [xBox, direction])
  let boxes' := CROWN.Op.runIBP G' Q' (CROWN.Op.inputSeeds G' [xBox, direction])
  for i in [0, 1] do
    match (CROWN.BoundRun.outputBox G boxes i).toOption,
        (CROWN.BoundRun.outputBox G' boxes' i).toOption with
    | some B, some B' =>
      unless Harness.isBitwiseEqual B.box.lo.toArray B'.box.lo.toArray &&
          Harness.isBitwiseEqual B.box.hi.toArray B'.box.hi.toArray do
        throw <| IO.userError s!"the interval box of output {i} differs from the materialized one"
    | _, _ => throw <| IO.userError s!"output {i} of the tangent graph has no interval box"

/-- Check which tangent seeds `Graph.tangent` accepts, write the tanh and ReLU checkpoints under
`.lake/build/tmp/builder-import`, build every case of `cases` and print its node count, and fail
when a case is rejected, and check the constants of the forward-mode rules
(`checkTangentConstants`). -/
def run : IO Unit := do
  -- A seed is accepted only from a value output of the seeded input's shape.
  for port in [Port.value [2], Port.value [3], Port.bool [2]] do
    let g : IR.Graph := ⟨#[.input 0 (.value [2]), .input 1 port], #[⟨0, 0⟩]⟩
    let result := g.tangent ({} : IR.Payload Float)
      (fun j => if j = 0 then some ⟨1, 0⟩ else none)
    unless result.isOk = (port == Port.value [2]) do
      throw <| IO.userError s!"unexpected tangent seed acceptance at {repr port}"
  let dir : System.FilePath := ".lake/build/tmp/builder-import"
  IO.FS.createDirAll dir
  let tanhPath := dir / "tanh_mlp.json"
  IO.FS.writeFile tanhPath tanhCheckpoint
  let reluPath := dir / "relu_mlp.json"
  IO.FS.writeFile reluPath reluCheckpoint
  let mut refused : Array String := #[]
  for (name, size) in cases tanhPath reluPath do
    match ← (try size catch e => pure (.error (toString e))) with
    | .ok n => IO.println s!"  {name}: {n} operator nodes"
    | .error e => refused := refused.push s!"{name}: {e}"
  unless refused.isEmpty do
    throw <| IO.userError s!"builder graphs refused: {refused}"
  checkRoutes tanhPath reluPath
  checkRefusals dir
  checkTangentConstants

end TorchLeanTest.Verification.BuilderImport
