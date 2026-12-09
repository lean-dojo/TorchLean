/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Lean.Data.Json.FromToJson.Basic
public import TorchLean.NN.IR.Builder
public import TorchLean.NN.IR.Tangent
public import TorchLean.NN.PyTorch.Export.IR
public import TorchLean.NN.Subprocess
public import TorchLeanTest.Harness

/-!
# PyTorch parity of emitted modules at special values

Runs the module that `TorchLean.PyTorch.emit` writes for SiLU and both GELU formulas in binary64 at
`±∞`, `±0`, a NaN and four finite points. It compares the result with the graph's evaluation in
`Float`, where `run.reference.erf` supplies the error function that `Float` lacks. The results
agree bit for bit at `±∞` and `±0`, both are NaNs at the NaN, and elsewhere both are finite and
agree to a relative `1e-12`. Each formula reads its own input, so that the autograd slope at that
input comes from that formula alone, and at `-∞` and `+∞` the slope must be exactly `+0` and `1`.
`run.checkCases` then runs the modules of its cases in binary64 and binary32. They are the extrema
at every pair and
`relu` at each of `±0`, `±1`, `±∞` and a NaN, a product whose regrouped partial products overflow, a
mean over an empty axis, the values and indices of `topk` at ties, the draws of key `0`, `mulDiv` at
triples where it selects its factors and where it rounds the exact `a b / c` once, the first and
second tangent graphs of `y ↦ 1 / y` along the constant seed `1`, which have `mulDiv` and
`mulDivTangent` nodes, and matrix products whose vector operands have batch axes or whose batch is
wider than the operands'. Their results must equal `Graph.eval`'s bit for bit in `Float` and
`Float32`, a NaN matching any NaN.

Each graph is emitted at `nativeKernels := false` first (`emitted`). That must reject exactly the
graphs that have a row in `PyTorch.nativeRow?`, the operators whose PyTorch kernel or gradient is
not known to agree with TorchLean's, and those graphs then run as written at
`nativeKernels := true`. `topk` is the one case without such a row. When Python has no PyTorch at
the release that `scripts/checks/frontends.py` specifies or a later one, both checks are skipped, or
fail under `TORCHLEAN_REQUIRE_INTEROP=1`.
-/

@[expose] public section

open Lean

namespace TorchLeanTest
open TorchLean
namespace Interop.IRPyTorch

/-- The points: `-∞`, `+∞`, `-0`, `+0`, a NaN and four finite inputs. -/
def points : Array Float := #[-1 / 0, 1 / 0, -0.0, 0, 0 / 0, 1, -1, 30, -30]

/-- `erf x` in binary64: `±1` where `|x| ≥ 6`, to which `erf` rounds, and otherwise the series
`2 / √π · exp (-x²) · Σ (2x²)ⁿ x / (2n + 1)!!` to `n = 128`, whose terms have the sign of `x`. -/
def run.reference.erf (x : Float) : Float := Id.run do
  if x ≥ 6 then return 1
  if x ≤ -6 then return -1
  let mut term := x
  let mut sum := x
  for n in [0:128] do
    term := term * (2 * x * x) / (2 * n.toFloat + 3)
    sum := sum + term
  return 1.1283791670955126 * Float.exp (-(x * x)) * sum

/-- Inputs `0`, `1` and `2`, each `[9]`, read by SiLU, the tanh GELU and the exact GELU in that
order, whose results are concatenated. -/
def activationsGraph : Except String IR.Graph :=
  let b : IR.Graph.Builder := {}
  let (b, x) := b.input 0 (.value [9])
  let (b, u) := b.input 1 (.value [9])
  let (b, v) := b.input 2 (.value [9])
  let (b, silu) := b.op (Op.silu (s := [9])) [x]
  let (b, geluTanh) := b.op (Op.gelu (s := [9]) .tanh) [u]
  let (b, gelu) := b.op (Op.gelu (s := [9]) .none) [v]
  let (b, y) := b.op (Op.cat (s := [9]) ⟨0, by decide⟩ [9, 9, 9])
    (silu ++ geluTanh ++ gelu)
  b.build #[y.headD x]

/-- The graph's outputs in `Float` with `points` at each input and `reference.erf` for the error
function. -/
def run.reference : Except String (List (ErasedValue Float)) :=
  letI : Erf Float := ⟨reference.erf⟩
  activationsGraph >>= fun g => g.eval ({} : IR.Payload Float)
    (List.replicate 3 ⟨.value [9], Tensor.ofFlatFn fun i => points[i.val]!⟩)

/-- The scratch directory of the check. -/
def workDir : System.FilePath :=
  Subprocess.directory "irpytorch_parity"

/-- The module `PyTorch.emit` writes for `g` with constants `P`, of class `name` at the dtype
`dtype` and without a training script. It first emits at `nativeKernels := false`, which must
reject `g` when `native` and write it otherwise; a rejected `g` is then written at
`nativeKernels := true`. -/
def emitted (g : IR.Graph) (P : IR.Payload Float) (native : Bool)
    (name := "ExportedIRModel") (dtype := "torch.float64") : Except String String := do
  let emit (nativeKernels : Bool) := PyTorch.emit ⟨g, P, #[], #[]⟩
    { className := name, dtypeExpr := dtype, includeTrainingSkeleton := false, nativeKernels }
  match emit false, native with
  | .ok module, false => pure module
  | .error _, true => emit true
  | .ok _, true => throw s!"{name}: written at nativeKernels := false, which should refuse it"
  | .error e, false => throw s!"{name}: refused at nativeKernels := false: {e}"

/-- The Python file `run` runs: the emitted module, then `run.script`. -/
def run.scriptPath : System.FilePath :=
  workDir / "parity.py"

/-- The module at `points` in binary64, a leaf tensor of them at each input, and the autograd
slope of each formula at `-∞` and `+∞` with respect to its own input, printed as bit patterns. -/
def run.script : String :=
  String.intercalate "\n"
    [ "import json"
    , "import struct"
    , s!"WORDS = {(points.map (·.toBits.toNat)).toList}"
    , "n = len(WORDS)"
    , "xs = [torch.tensor([struct.unpack('<d', struct.pack('<Q', w))[0] for w in WORDS],"
    , "    dtype=torch.float64, requires_grad=True) for _ in range(3)]"
    , "y = ExportedIRModel()(*xs)"
    , "slopes = []"
    , "for k in range(3):"
    , "    (g,) = torch.autograd.grad(y[k * n:(k + 1) * n].sum(), xs[k], retain_graph=True)"
    , "    slopes += g[:2].tolist()"
    , "def words(values):"
    , "    return [struct.unpack('<Q', struct.pack('<d', v))[0] for v in values]"
    , "print(json.dumps({'values': words(y.detach().tolist()), 'slopes': words(slopes)}))"
    ]

/-! ## Selections, a product over axes, an empty mean and the random nodes -/

/-- The selection points: `±0`, `±1`, `±∞` and a NaN. -/
def run.checkCases.program.cases.specials : Array Float := #[0, -0.0, 1, -1, 1 / 0, -1 / 0, 0 / 0]

/-- An input `[7]` placed along each axis of `[7, 7]`, so that entry `(i, j)` pairs entries `i`
and `j`. The graph concatenates `maximum`, `minimum`, `fmax` and `fmin` of the pairs, `amax` and
`amin` over each pair and the `relu` of the first placement, in that order. -/
def run.checkCases.program.cases.extremaGraph : Except String IR.Graph :=
  let b : IR.Graph.Builder := {}
  let (b, x) := b.input 0 (.value [7])
  let (b, a) := b.op (Op.broadcast (s := [7]) (t := [7, 7])
    (fun _ => ⟨0, by decide⟩) (by decide)) [x]
  let (b, c) := b.op (Op.broadcast (s := [7]) (t := [7, 7])
    (fun _ => ⟨1, by decide⟩) (by decide)) [x]
  let (b, mx) := b.op (Op.maximum (s := [7, 7])) (a ++ c)
  let (b, mn) := b.op (Op.minimum (s := [7, 7])) (a ++ c)
  let (b, fx) := b.op (Op.fmax (s := [7, 7])) (a ++ c)
  let (b, fn) := b.op (Op.fmin (s := [7, 7])) (a ++ c)
  let (b, a1) := b.op (Op.broadcast (s := [7]) (t := [7, 7, 1])
    (fun _ => ⟨0, by decide⟩) (by decide)) [x]
  let (b, c1) := b.op (Op.broadcast (s := [7]) (t := [7, 7, 1])
    (fun _ => ⟨1, by decide⟩) (by decide)) [x]
  let (b, pairs) := b.op (Op.cat (s := [7, 7, 1]) ⟨2, by decide⟩ [1, 1]) (a1 ++ c1)
  let (b, ax) := b.op (Op.reduce (s := [7, 7, 2]) .max [⟨2, by decide⟩] false
    (by decide)) pairs
  let (b, an) := b.op (Op.reduce (s := [7, 7, 2]) .min [⟨2, by decide⟩] false
    (by decide)) pairs
  let (b, r) := b.op (Op.relu (s := [7, 7])) a
  let (b, y) := b.op (Op.cat (s := [7, 7]) ⟨0, by decide⟩ [7, 7, 7, 7, 7, 7, 7])
    (mx ++ mn ++ fx ++ fn ++ ax ++ an ++ r)
  b.build #[y.headD x]

/-- An input `[2, 3, 2]` read by the product over axes `0` and `2`, kept with extent one. -/
def run.checkCases.program.cases.productGraph : Except String IR.Graph :=
  let b : IR.Graph.Builder := {}
  let (b, x) := b.input 0 (.value [2, 3, 2])
  let (b, y) := b.op (Op.reduce (s := [2, 3, 2]) .prod
    [⟨0, by decide⟩, ⟨2, by decide⟩] true (by decide)) [x]
  b.build #[y.headD x]

/-- An input `[2, 0]` read by its mean over axis `1`. -/
def run.checkCases.program.cases.meanGraph : Except String IR.Graph :=
  let b : IR.Graph.Builder := {}
  let (b, x) := b.input 0 (.value [2, 0])
  let (b, y) := b.op (Op.mean (s := [2, 0]) [⟨1, by decide⟩] false) [x]
  b.build #[y.headD x]

/-- An input `[9]` read by its `8` largest and its `4` smallest entries, concatenated as the
largest values, their indices, the smallest values and their indices. -/
def run.checkCases.program.cases.topkGraph : Except String IR.Graph :=
  let b : IR.Graph.Builder := {}
  let (b, x) := b.input 0 (.value [9])
  let (b, large) := b.op (Op.topk (s := [9]) 8 ⟨0, by decide⟩ (by decide) true) [x]
  let (b, small) := b.op (Op.topk (s := [9]) 4 ⟨0, by decide⟩ (by decide) false) [x]
  let (b, i) := b.op (Op.cast (s := [8]) (.index 9)) (large.drop 1)
  let (b, j) := b.op (Op.cast (s := [4]) (.index 9)) (small.drop 1)
  let (b, y) := b.op (Op.cat (s := [8]) ⟨0, by decide⟩ [8, 8, 4, 4])
    (large.take 1 ++ i ++ small.take 1 ++ j)
  b.build #[y.headD x]

/-- A scalar input `p` broadcast to a scalar, then the uniform draws of `[2, 3]` from key `0` and
the Bernoulli mask of `[2, 3]` from key `0` with keep probability `p`, concatenated. -/
def run.checkCases.program.cases.drawsGraph : Except String IR.Graph :=
  let b : IR.Graph.Builder := {}
  let (b, p) := b.input 0 (.value .scalar)
  let (b, q) := b.op (Op.broadcast (s := .scalar) (t := .scalar) (fun i => i.elim0)
    (Shape.BroadcastDims.scalar .scalar)) [p]
  let (b, u) := b.op (Op.rand (s := [2, 3]) 0) []
  let (b, m) := b.op (Op.bernoulli (s := [2, 3]) 0) q
  let (b, y) := b.op (Op.cat (s := [2, 3]) ⟨0, by decide⟩ [2, 2]) (u ++ m)
  b.build #[y.headD p]

/-- An input `[2, 3]` read as a batch of two left vectors against its broadcast to two `3 × 2`
matrices. `torch.matmul` reads a left operand of rank two as a matrix. -/
def run.checkCases.program.cases.vectorBatchGraph : Except String IR.Graph :=
  let b : IR.Graph.Builder := {}
  let (b, x) := b.input 0 (.value [2, 3])
  let (b, r) := b.op (Op.broadcast (s := [2, 3]) (t := [2, 3, 2])
    (fun i => if i.val = 0 then ⟨0, by decide⟩ else ⟨1, by decide⟩) (by decide)) [x]
  let (b, y) := b.op (Op.matmul (batchA := [2]) (batchB := [2]) (batch := [2]) (m := 1) (n := 3)
    (p := 2) true false (fun _ => rfl) (fun h => nomatch h) (by decide) (by decide)) (x :: r)
  b.build #[y.headD x]

/-- An input `[2, 3]` broadcast to two `2 × 3` matrices and read as a batch of two right vectors,
then each row's dot product with itself, scaled by the sum of the input. -/
def run.checkCases.program.cases.batchVectorGraph : Except String IR.Graph :=
  let b : IR.Graph.Builder := {}
  let (b, x) := b.input 0 (.value [2, 3])
  let (b, l) := b.op (Op.broadcast (s := [2, 3]) (t := [2, 2, 3])
    (fun i => if i.val = 0 then ⟨0, by decide⟩ else ⟨2, by decide⟩) (by decide)) [x]
  let (b, mv) := b.op (Op.matmul (batchA := [2]) (batchB := [2]) (batch := [2]) (m := 2) (n := 3)
    (p := 1) false true (fun h => nomatch h) (fun _ => rfl) (by decide) (by decide)) (l ++ [x])
  let (b, s) := b.op (Op.reduce (s := [2, 3]) .sum [⟨0, by decide⟩, ⟨1, by decide⟩] false
    (by decide)) [x]
  let (b, dots) := b.op (Op.scaledMatmul (batchA := [2]) (batchB := [2]) (batch := [2]) (m := 1)
    (n := 3) (p := 1) true true (fun _ => rfl) (fun _ => rfl) (by decide) (by decide))
    (x :: x :: s)
  let (b, flat) := b.op (Op.reshape (s := [2, 2]) (t := [4]) (by decide)) mv
  let (b, y) := b.op (Op.cat (s := [2]) ⟨0, by decide⟩ [4, 2]) (flat ++ dots)
  b.build #[y.headD x]

/-- An input `[3, 3]` times itself, with the unbatched operands broadcast to the batch `[2]`.
`torch.matmul` returns the one product `[3, 3]`. -/
def run.checkCases.program.cases.widerBatchGraph : Except String IR.Graph :=
  let b : IR.Graph.Builder := {}
  let (b, x) := b.input 0 (.value [3, 3])
  let (b, y) := b.op (Op.matmul (batchA := []) (batchB := []) (batch := [2]) (m := 3) (n := 3)
    (p := 3) false false (fun h => nomatch h) (fun h => nomatch h) (by decide) (by decide))
    [x, x]
  b.build #[y.headD x]

/-- The `mulDiv` points: the largest finite binary64 and binary32 values, `3`, `-1/2`,
`2^-600`, `2^600`, `+0` and a NaN. In binary64 at `(M, 3, 3)` the quotient `M / 3` rounds up and
the result is `M`, and at `(2^600, 2^-600, 2^-600)` only `a * (b / c)` stays in range. -/
def run.checkCases.program.cases.mulDivPoints : Array Float :=
  #[Float.ofBits 0x7FEFFFFFFFFFFFFF, Float.ofBits 0x47EFFFFFE0000000, 3, -0.5,
    Float.scaleB 1 (-600), Float.scaleB 1 600, 0, 0 / 0]

/-- An input `[8]` placed along each axis of `[8, 8, 8]`, so that entry `(i, j, k)` is the triple
of entries `i`, `j` and `k`, read by `mulDiv`. -/
def run.checkCases.program.cases.mulDivGraph : Except String IR.Graph :=
  let b : IR.Graph.Builder := {}
  let (b, x) := b.input 0 (.value [8])
  let (b, p) := b.op (Op.broadcast (s := [8]) (t := [8, 8, 8])
    (fun _ => ⟨0, by decide⟩) (by decide)) [x]
  let (b, q) := b.op (Op.broadcast (s := [8]) (t := [8, 8, 8])
    (fun _ => ⟨1, by decide⟩) (by decide)) [x]
  let (b, r) := b.op (Op.broadcast (s := [8]) (t := [8, 8, 8])
    (fun _ => ⟨2, by decide⟩) (by decide)) [x]
  let (b, y) := b.op (Op.mulDiv (s := [8, 8, 8])) (p ++ q ++ r)
  b.build #[y.headD x]

/-- The tangent graph of `y ↦ 1 / y` on an input `[6]` along the constant seed `1`, with the
numerator and the seed one constant in `α`, and its payload. Its output is the tangent
`-(mulDiv 1 (1 / y) y)`, or with `second` the tangent `2 / y³` of that along the same seed, from
the tangent graph of the tangent graph. -/
def run.checkCases.program.cases.reciprocal.tangent (α : Type) [Storage α] [Context α]
    (second : Bool) : Except String (IR.Graph × IR.Payload α) := do
  let b : IR.Graph.Builder := {}
  let (b, y) := b.input 0 (.value [6])
  let (b, P, one) := b.constValue ({} : IR.Payload α) ⟨.value [6], Tensor.full [6] 1⟩
  let (b, q) := b.op (Op.div (s := [6]) .none) [one, y]
  let seed (j : Nat) : Option IR.Ref := if j = 0 then some one else none
  let (g, P, _) ← (← b.build #[q.headD y]).tangent P seed
  let (g, P, _) ← if second then g.tangent P seed else pure (g, P, #[])
  pure ({ g with outputs := g.outputs.extract (g.outputs.size - 1) g.outputs.size }, P)

/-- The reciprocal points: `2`, `-3`, `1/2`, `2^-600`, `-∞` and a NaN. -/
def run.checkCases.program.cases.reciprocal.points : Array Float :=
  #[2, -3, 0.5, Float.scaleB 1 (-600), -1 / 0, 0 / 0]

/-- The first draw of key `0`, a keep probability equal to the draw it meets. -/
def run.checkCases.program.cases.firstDraw : Float :=
  Random.sampleUnit (Random.sampleNat 0 0) (2 ^ 32)

/-- A graph whose exported module is run, the shape of its input, its inputs, each run in binary64
and, entry by entry through `Float.toFloat32`, in binary32, and whether it has a row of
`PyTorch.nativeRow?`. -/
structure Case where
  /-- The graph. -/
  graph : Except String IR.Graph
  /-- The shape of its input. -/
  shape : Shape
  /-- The inputs, each in row-major order. -/
  inputs : List (Array Float)
  /-- Whether the graph has a row of `PyTorch.nativeRow?`, so that it is written only at
  `nativeKernels := true`. -/
  native : Bool
  /-- The constants of the graph in binary64. -/
  payload64 : IR.Payload Float
  /-- The constants of the graph in binary32. -/
  payload32 : IR.Payload Float32

/-- The case of `reciprocal.tangent` at `second` on `reciprocal.points`. -/
def run.checkCases.program.cases.reciprocal (second : Bool) : Case :=
  match reciprocal.tangent Float second, reciprocal.tangent Float32 second with
  | .ok (g, P), .ok (_, Q) => ⟨.ok g, [6], [reciprocal.points], true, P, Q⟩
  | .error e, _ | _, .error e => ⟨.error e, [6], [], true, {}, {}⟩

/-- The cases: the extrema and `relu` at every pair of `cases.specials`, the product at fibers
whose regrouped partial products overflow (`2⁻¹⁰²³ · 1 · 2¹⁰²³ · 2` in binary64,
`2⁻¹⁴⁹ · 1 · 2¹²⁷ · 2` in binary32) and the mean over an empty axis. They end with `topk` at ties
of `+0` and `-0`, of `1`, of `3` and of two NaNs, the draws at keep probabilities `±0`, `1`,
`1 / 2`, a NaN, `-1`, `2`, `+∞`, the first draw and `3 / 4`, `mulDiv` at the triples of
`cases.mulDivPoints` and the two tangents of the reciprocal at `reciprocal.points`, then the matrix
products whose vector operands have batch axes or whose batch is wider than the broadcast of the
operands'. Every graph but `cases.topkGraph` has a row of `PyTorch.nativeRow?`: a broadcast, an
extremum, a reduction or a mean over an axis, a division or a matrix product. -/
def run.checkCases.program.cases : List Case :=
  [ ⟨cases.extremaGraph, [7], [cases.specials], true, {}, {}⟩
  , ⟨cases.productGraph, [2, 3, 2],
      [ #[Float.ofBits 0x0008000000000000, 1, 1, 2, -1, 0, Float.ofBits 0x7fe0000000000000, 2, 3,
          4, 1, -0.0]
      , #[Float.ofBits 0x36a0000000000000, 1, 1, 2, -1, 0, Float.ofBits 0x47e0000000000000, 2, 3,
          4, 1, -0.0] ], true, {}, {}⟩
  , ⟨cases.meanGraph, [2, 0], [#[]], true, {}, {}⟩
  , ⟨cases.topkGraph, [9], [#[1, 0 / 0, 0, 3, -0.0, 1, 0 / 0, -1 / 0, 3]], false, {}, {}⟩
  , ⟨cases.drawsGraph, .scalar,
      ([0, -0.0, 1, 0.5, 0 / 0, -1, 2, 1 / 0, cases.firstDraw, 0.75].map fun p => #[p]),
      true, {}, {}⟩
  , ⟨cases.mulDivGraph, [8], [cases.mulDivPoints], true, {}, {}⟩
  , cases.reciprocal false
  , cases.reciprocal true
  , ⟨cases.vectorBatchGraph, [2, 3], [#[1, 2, 3, 4, 5, 6]], true, {}, {}⟩
  , ⟨cases.batchVectorGraph, [2, 3], [#[1, 2, 3, 4, 5, 6]], true, {}, {}⟩
  , ⟨cases.widerBatchGraph, [3, 3], [#[1, -2, 3, 4, 5, -6, 7, 8, 9]], true, {}, {}⟩ ]

/-- The bit patterns of the value output of `g` with constants `P` in `α`, on the input of shape `s`
with entries `x`. -/
def run.checkCases.program.evalWords {α : Type} [Storage α] [Context α] [Op.Capabilities α]
    (word : α → Nat) (g : IR.Graph) (P : IR.Payload α) (s : Shape) (x : Array α) :
    Except String (Array Nat) := do
  match ← g.eval P [⟨.value s, Tensor.ofFlatFn fun i => x[i.val]!⟩] with
  | [⟨⟨.value, _⟩, y⟩] => pure ((Tensor.to y (Array α)).map word)
  | _ => throw "the graph has not one value output"

/-- The Python program of `program.cases`: the module of each case in binary64 and in binary32,
then a script that prints the output bit patterns of each run. It comes with the bit patterns that
`Graph.eval` computes for each run in `Float` or `Float32`, and whether the run is in binary64. -/
def run.checkCases.program : Except String (String × Array (Array Nat × Bool)) := do
  let mut modules := ""
  let mut runs : Array String := #[]
  let mut expected : Array (Array Nat × Bool) := #[]
  for (c, k) in program.cases.zipIdx do
    let g ← c.graph
    for (bits, dtype) in [(64, "torch.float64"), (32, "torch.float32")] do
      let name := s!"Case{k}F{bits}"
      modules := modules ++ (← emitted g c.payload64 c.native name dtype) ++ "\n\n"
      for x in c.inputs do
        let (words, want) ←
          if bits == 64 then
            (x.map (·.toBits.toNat), ·) <$>
              program.evalWords (·.toBits.toNat) g c.payload64 c.shape x
          else
            let y := x.map Float.toFloat32
            (y.map (·.toBits.toNat), ·) <$>
              program.evalWords (·.toBits.toNat) g c.payload32 c.shape y
        runs := runs.push s!"('{name}', {bits}, {c.shape}, {words.toList})"
        expected := expected.push (want, bits == 64)
  let script := String.intercalate "\n"
    [ "import json"
    , "import struct"
    , s!"RUNS = [{", ".intercalate runs.toList}]"
    , "FORMATS = {64: ('<Q', '<d', torch.float64), 32: ('<I', '<f', torch.float32)}"
    , "out = []"
    , "for name, bits, shape, words in RUNS:"
    , "    word, value, dtype = FORMATS[bits]"
    , "    x = torch.tensor([struct.unpack(value, struct.pack(word, w))[0] for w in words],"
    , "        dtype=dtype).reshape(shape)"
    , "    y = globals()[name]()(x).reshape(-1).tolist()"
    , "    out.append([struct.unpack(word, struct.pack(value, v))[0] for v in y])"
    , "print(json.dumps({'runs': out}))"
    ]
  pure (modules ++ script, expected)

/-- The Python file `checkCases` runs. -/
def run.checkCases.path : System.FilePath :=
  workDir / "cases.py"

/-- Run `checkCases.program` and compare the bit patterns of each run with `Graph.eval`'s, a NaN
matching any NaN. -/
def run.checkCases : IO Unit := do
  let (program, expected) ← IO.ofExcept checkCases.program
  IO.FS.createDirAll workDir
  IO.FS.writeFile checkCases.path program
  let json ← Subprocess.runJson (ctx := "irpytorch_parity")
    (cmd := "python3") (args := #[checkCases.path.toString])
  let runs ← IO.ofExcept (json.getObjValAs? (Array (Array Nat)) "runs")
  unless runs.size == expected.size do
    throw (IO.userError s!"irpytorch_parity: {runs.size} runs, {expected.size} expected")
  for j in [0:runs.size] do
    let (want, wide) := expected[j]!
    let nan (w : Nat) : Bool :=
      if wide then (Float.ofBits w.toUInt64).isNaN else (Float32.ofBits w.toUInt32).isNaN
    unless runs[j]!.size == want.size &&
        (runs[j]!.zip want).all fun (a, b) => a == b || (nan a && nan b) do
      throw (IO.userError s!"irpytorch_parity: run {j}: PyTorch {runs[j]!}, Lean {want}")

/-- Compare the emitted module with `run.reference` at `points` and its slopes at `-∞` and `+∞`
with `+0` and `1`, then run `run.checkCases`. -/
def run : IO Unit := do
  IO.println "irpytorch_parity: begin"
  -- PyTorch counts as installed at the release that `scripts/checks/frontends.py` names or a later
  -- one; the script prints that requirement and exits with status 0 exactly when it is met.
  let probe ← try
      some <$> IO.Process.output
        { cmd := "python3", args := #["-B", "scripts/checks/frontends.py", "torch"] }
    catch _ => pure none
  let printed := (probe.map (·.stdout.trimAscii.toString)).getD ""
  let requirement := if printed.isEmpty then "PyTorch" else printed
  unless ← Harness.checkInteropDependency requirement (probe.any (·.exitCode == 0)) do
    IO.println s!"irpytorch_parity: skipped ({requirement} not installed)"
    return ()
  let source ← IO.ofExcept <| activationsGraph >>= fun g => emitted g {} (native := true)
  let expected ← match run.reference with
    | .ok [⟨⟨.value, _⟩, y⟩] => pure (Tensor.to y (Array Float))
    | .ok _ => throw (IO.userError "irpytorch_parity: the graph has not one value output")
    | .error e => throw (IO.userError s!"irpytorch_parity: {e}")
  IO.FS.createDirAll workDir
  IO.FS.writeFile run.scriptPath (source ++ "\n\n" ++ run.script)
  let json ← Subprocess.runJson (ctx := "irpytorch_parity")
    (cmd := "python3") (args := #[run.scriptPath.toString])
  let values ← IO.ofExcept (json.getObjValAs? (Array Nat) "values")
  let slopes ← IO.ofExcept (json.getObjValAs? (Array Nat) "slopes")
  unless values.size = expected.size do
    throw (IO.userError s!"irpytorch_parity: {values.size} values, {expected.size} expected")
  for j in [0:values.size] do
    let a := Float.ofBits (values[j]!).toUInt64
    let b := expected[j]!
    let p := points[j % points.size]!
    let agree :=
      if p.isNaN then a.isNaN && b.isNaN
      else if p.isInf || p == 0 then a.toBits == b.toBits
      else a.isFinite && b.isFinite && decide (Float.abs (a - b) ≤ 1e-12 * max a.abs b.abs)
    unless agree do
      throw (IO.userError s!"irpytorch_parity: entry {j}: PyTorch {a} ({a.toBits}), \
        Lean {b} ({b.toBits})")
  unless slopes == #[(0 : Float), 1, 0, 1, 0, 1].map (·.toBits.toNat) do
    throw (IO.userError s!"irpytorch_parity: slopes {slopes} at -∞ and +∞, expected the words of \
      +0 and 1")
  run.checkCases
  IO.println "irpytorch_parity: ok"

end Interop.IRPyTorch
end TorchLeanTest
