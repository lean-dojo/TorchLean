/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Op.Cert

/-!
# Interval bound propagation on operator graphs

`runIBP G P seeds` computes one optional interval box per node of a graph of registered operators
(`IR.Graph`) at any scalar with endpoint operations (`BoundOps`, `NonlinearBoundOps`), node by
node in order (`tabulate`). An input node gets its seed box, and a constant node the point box of
its payload constant when that constant has numeric entries (`flatOf`: Boolean, index and integer
constants have no box). An operator node gets the rule of its operator on the boxes its references
name and the constants of its parameter references (`ibp?`). A node with a reference to an output
other than `0` has no box, and neither has a node whose rule finds no box or no constant it reads.
The Bernoulli mask's box ignores its input.

`ibp?` picks its rule by the operator's kind in the rule table (`intervalRule`).
`shared?` holds the rules of `cert?`, the certificate rule, at any scalar, one transfer
(`sharedTransfer`) for each operator of kind `shared`: detach, add, sub, mul, relu, silu, softplus,
safeLogSoftplus, linear, matmul, scaledMatmul, conv and cat. `directed?` holds the engine's rules
for the operators of kinds `backend` and `directed`, and an operator of kind `unsupported` has no
box. An operator that takes a reduction order is of kind `unsupported` in an order other than the
left fold. Tanh, sigmoid, sine, cosine and exp take the backend's enclosures, while `cert?` keeps
endpoint min-max and clipped midpoint rules for the first four, the operators of kind `backend`. A
backend may have no enclosure of an operator: native `Float` has none of exp, and native `Float32`
none of exp, tanh and sigmoid. Log on a positive box, sqrt and reciprocal take the backend's
enclosures too, and abs, negation and squaring use directed endpoint differences and products, with
zero below a box across zero. Maximum and minimum, reshape and the operators that copy, select or
take extrema of input entries (permute, slice, flip, broadcast, indexAt, max and min pooling, max
and min reductions, the operators of `EndpointOp`) apply the operator to each endpoint. Sum and
average pooling sum each window by directed additions, and an average divides that sum by the
backend's quotient enclosure with the window's count between directed sums of ones, on finite sums,
counts and quotients.

A sum over any axes, with or without `keepdim`, adds each fiber in row-major order by directed
additions (`reduceSumBounds`, `[0, 0]` on an empty fiber), and a mean divides that sum as average
pooling does, by the fiber's count, or by one for an empty fiber. Softmax along any axis, with or
without a mask, on a finite box gets the box `FlatBox.softmax` inside `[0, 1]`. Layer norm runs
`row?` on each row, and batch norm with running statistics of literal constants, on any axis, runs
`batchNormDenominator?` on each channel and `batchNormBounds` on each entry. Scaling, leaky ReLU,
ELU and clamping by scalars of literal constants use `scaleBounds`, `leakyReLUBounds`, `eluBounds`
and `clampBounds` on each entry, and GELU uses `zeroHullBounds`. Sinh and cosh (`sinhBounds`,
`coshBounds`) come from the backend's enclosures of exp and of the quotient by 2, log-softmax
(`logSoftmaxEntry`) from its enclosures of exp and log on each fiber, and cumulative sums
(`cumsumBounds`) from directed additions. Select takes the hull of the boxes of its two branches
(`FlatBox.combine .hull`), and padding pads the endpoints with the endpoints of the padding value
(`padBox?`). Gather and embedding take at each output coordinate the hull of the operand's box over
every entry an index could name (`gatherBox?`), without reading the index port.

The sign, floor, ceiling, rounding, truncation, fractional part, arctangent, arcsine, arccosine and
erf go through `elementwiseBox?`: the sign of each endpoint, the box widened by 1, or a
range of the map, which arcsine and arccosine get only on a finite box inside `[-1, 1]`.
`exp x - 1`, `2 ^ x`, `arsinh`, tangent, `log (1 + x)`, `log2`, `log10` and the
reciprocal square root come from the backend's enclosures of exp, log, sqrt, sine, cosine and the
quotient. Fmax and fmin take `Box.maximum` and `Box.minimum` of two boxes of one length
(`FlatBox.zip?`), while true and truncating division, atan2 and hypot go entry by entry through
`binaryBox?`, and `mulDiv` through `ternaryBox?` with the meet of the boxes of its two factor orders
(`mulDivBounds`). Its tangent `mulDivTangent` goes entry by entry through `pointwiseBox?` with the
outward sum of the boxes of its three terms (`mulDivTangentBounds`), the last the meet of the boxes
of three orders. When the dividend's box is finite and the divisor's box is finite and avoids zero
(`nonzeroDivisor?`), fmod gets the zero hull of the dividend's box and remainder gets `[-m, m]` for
a bound `m` of both operands' sizes. Copysign gets `[-m, m]` for a bound `m` of its first operand's
size, and contraction (`contractBox?`) adds outward products by directed sums. Mse loss gets the
mean of the squared difference of its two boxes of one length, and the random operators get the
range `[0, 1]`. Every other operator has no box.

The affine and monotone rules are the interval bound propagation of Gowal et al. (2018), Sec. 3,
typed in by hand operator by operator. A linear layer takes per weight the smaller and
the larger of its two endpoint products, rounded down and up, and sums them by directed additions
(`IBP.linear`). At `ℝ` that is the box of their Eq. (6), which gets it from the center and the
radius with two matrix products, where we spend four products per weight. ReLU and clamping are
nondecreasing and send endpoints to endpoints, as in their Eq. (7).

No theorem here relates the boxes at a rounded scalar to its native execution. At `ℝ`,
`TorchLean.Verify.CROWN.Op.ExecCert` relates them to the certificate. At every lawful scalar,
`Op.Directed.encloses_of_run` proves that each box of `runIBP` encloses its node's flat value in a
successful real run whose inputs lie in the seed boxes.

References:
- Gowal et al., "On the Effectiveness of Interval Bound Propagation for Training Verifiably Robust
  Models", arXiv:1810.12715: Sec. 3, Eq. (6) and (7).
-/

@[expose] public section

open FloatLib.Numerics (Interval)
open TorchLean.Shape.Coord (linearize unlinearize)
open TorchLean.Shape (size)

namespace TorchLean.CROWN.Op

open Graph
open Shape (Coord)

variable {α : Type} [Storage α] [Context α]

end TorchLean.CROWN.Op

namespace TorchLean.CROWN.BoundRun
open TorchLean.CROWN.Op
open TorchLean.Shape (Coord)
variable {α : Type} [Storage α] [Context α]

/-- The box of output `i` (by default `0`) of the graph: the box of the node its reference names,
at output `0`. -/
def outputBox (G : IR.Graph) (boxes : Array (Option (FlatBox α))) (i : Nat := 0) :
    Except String (FlatBox α) :=
  match G.outputs[i]? with
  | some r =>
      match box? boxes r with
      | some B => pure B
      | none => throw s!"output box missing at node {r.node} output {r.out}"
  | none => throw s!"graph output {i} is out of bounds for {G.outputs.size} outputs"

end TorchLean.CROWN.BoundRun

namespace TorchLean.CROWN.Op
open Graph
open Shape (Coord)
variable {α : Type} [Storage α] [Context α]

/-- Seed boxes by node id: the box `xs[k]` at an input node of graph input `k`. -/
def inputSeeds {β : Type} (G : IR.Graph) (xs : List β) (id : Nat) : Option β :=
  match G.nodes[id]? with
  | some (.input k _) => xs[k]?
  | _ => none

end TorchLean.CROWN.Op

namespace TorchLean.CROWN.BoundRun
open TorchLean.CROWN.Op
open TorchLean.Shape (Coord)
variable {α : Type} [Storage α] [Context α]

/-- Every graph input `k` of `G` has a box `inputs[k]` of its port (`isInputBox`), the seed that
`step?` takes. -/
def isValidInputList (G : IR.Graph) (inputs : List (FlatBox α)) : Bool :=
  G.nodes.all fun
    | .input k p => inputs[k]?.any (isInputBox p)
    | _ => true

end TorchLean.CROWN.BoundRun

namespace TorchLean.CROWN.Op
open Graph
open Shape (Coord)
variable {α : Type} [Storage α] [Context α]

/-- `some ()` when every endpoint of `B` passes `ofFiniteEndpoints?`, none otherwise. -/
def finiteBox? (B : FlatBox α) : Option Unit := do
  let _ ← Tensor.sequenceFinM fun i : Fin B.dim =>
    Interval.ofFiniteEndpoints? ⟨B.box.lo.getScalar i, B.box.hi.getScalar i⟩
  pure ()

/-- The box `[0, 1]` of `n` entries. -/
def unitBox (n : Nat) : FlatBox α :=
  ⟨n, Tensor.full [n] 0, Tensor.full [n] 1⟩

/-- The box of an operator from shape `s` to shape `t` with the bounds `bound lo hi o` of each
output coordinate `o`, where `lo` and `hi` are the endpoints of `B` read at `s`. It is none unless
`B` has `s.size` entries and every output coordinate has bounds. -/
def coordwiseBox? {s t : Shape}
    (bound : Tensor α s → Tensor α s → t.Coord → Option (Interval α)) (B : FlatBox α) :
    Option (FlatBox α) :=
  if h : B.dim = s.size then do
    let lo := Tensor.reshape B.box.lo s ((Shape.size_vector _).trans h)
    let hi := Tensor.reshape B.box.hi s ((Shape.size_vector _).trans h)
    let bounds ← Tensor.sequenceFinM fun j : Fin t.size =>
      bound lo hi (Coord.unlinearize j)
    pure ⟨t.size, Tensor.ofFn fun j => (bounds j).lo,
           Tensor.ofFn fun j => (bounds j).hi⟩
  else none

/-- The operators on one value port whose box is the operator on the two endpoints of the input's
box: those whose output entry at each coordinate is the input entry at a fixed coordinate (permute,
slice, flip, broadcast, indexAt), or the maximum or minimum of the input entries at a fixed set of
coordinates (max and min reductions and pooling, zero for a window of padding only). Each is a
monotone map of the input entries. Absolute value is not one: on `[-1, 2]` its values at the
endpoints are `1` and `2`, and its value at `0` is `0`. -/
inductive EndpointOp : {s t : Shape} → Op [.value s] [.value t] → Prop
  | permute {s : Shape} (perm : Equiv.Perm (Fin s.rank)) (out : Shape)
      (hout : out = s.permute perm) : EndpointOp (.permute perm out hout)
  | slice {s : Shape} (dims : List (Fin s.rank)) (starts stops steps : List Nat)
      (h : Shape.SliceValid s dims starts stops steps) :
      EndpointOp (.slice dims starts stops steps h)
  | flip {s : Shape} (dims : List (Fin s.rank)) : EndpointOp (.flip dims)
  | broadcast {s t : Shape} (dims : Fin s.rank → Fin t.rank) (h : Shape.BroadcastDims s t dims) :
      EndpointOp (.broadcast dims h)
  | indexAt {s : Shape} (dim : Fin s.rank) (index : Fin (s.extent dim)) :
      EndpointOp (.indexAt dim index)
  | reduce {s : Shape} {op : Tensor.ReduceOp} (hop : op = .max ∨ op = .min)
      (dims : List (Fin s.rank)) (keepdim : Bool)
      (h : op = .max ∨ op = .min → ∀ d ∈ dims, 0 < s.extent d) :
      EndpointOp (.reduce op dims keepdim h)
  | pool {s : Shape} {op : Tensor.PoolOp} (hop : op = .max ∨ op = .min)
      (window : Shape.Window s.rank) (ceilMode : Bool) :
      EndpointOp (.pool op window ceilMode)

/-- The operator of `hop` on the lower and on the upper endpoint of `B`, read at its input port. On
ordered values without NaN this encloses the operator's value (`endpointsBox?_encloses`). -/
def endpointsBox? [Op.Capabilities α] {s t : Shape} {op : Op [.value s] [.value t]}
    (_hop : EndpointOp op) (B : FlatBox α) : Option (FlatBox α) :=
  if h : B.dim = s.size then
    let read (x : Tensor α [B.dim]) : ErasedValue α :=
      ⟨.value s, Tensor.reshape x s ((Shape.size_vector _).trans h)⟩
    match op.invoke (.ok [read B.box.lo]), op.invoke (.ok [read B.box.hi]) with
    | .ok [l], .ok [u] => do
        let l ← flatOf l
        let u ← flatOf u
        if hn : u.shape = l.shape then
            some ⟨l.shape, l.tensor, hn ▸ u.tensor⟩ else none
    | _, _ => none
  else none

variable [BoundOps α] [NonlinearBoundOps α]

/-- The range of an entry with scale `g` and bias `b` of a layer-normalized row of width `width`:
`b ± |g| r` rounded outward, where `r` is the backend's bound `layerNormAbsBound width` on a
normalized entry (`|x̂| ≤ sqrt width`). At unit scale and zero bias, PyTorch's initial layer
norm, it is `[subDown 0 r, r]`, with `r` itself as the upper end. The host endpoint operations
(`BoundOps.host`) step outward on every call, so there the lower end is `nextDown (-r)` and the
general form would put the upper end at `nextUp (0 + nextUp (1 * r))`, two adjacent values past
`r`. A row of at most one entry gets `[b, b]`, since a single entry normalizes to zero, and a wider
row gets none from a backend without the bound. -/
def layerNormRange (width : Nat) (g b : α) : Option (Interval α) :=
  if width ≤ 1 then some (.point b)
  else (NonlinearBoundOps.layerNormAbsBound (α := α) width).map fun r =>
    if g == 1 && b == 0 then ⟨BoundOps.subDown 0 r, r⟩
    else
      let s := BoundOps.mulUp (Interval.absUpper g g) r
      ⟨BoundOps.subDown b s, BoundOps.addUp b s⟩

/-- The box of a layer norm over the last axis of `rows` rows of width `width`, with scale
`gamma`, bias `beta` and epsilon `epsilon`: each row through `row?`, each entry
intersected with its uniform range (`Op.layerNormRange`) where the backend has one. It is
none unless the input box has `rows * width` entries and every row has bounds. -/
def layerNormBox? (rows width : Nat) (gamma beta : Tensor α [width]) (epsilon : α)
    (input : FlatBox α) : Option (FlatBox α) :=
  let matrix : Shape := .dim rows (.dim width .scalar)
  if h : input.dim = matrix.size then do
    let lo := Tensor.unflattenVector (s := matrix) input.dim input.box.lo h
    let hi := Tensor.unflattenVector (s := matrix) input.dim input.box.hi h
    let bounds ← Tensor.sequenceFinM fun i : Fin rows =>
      LayerNorm.row? (lo.unstack i) (hi.unstack i) gamma beta epsilon
    let range (j : Fin width) :=
      Op.layerNormRange width (gamma.getScalar j) (beta.getScalar j)
    let outLo : Tensor α matrix := Tensor.stackLeading fun i => Tensor.ofFn fun j =>
      match range j with
      | some r => Context.maximum ((bounds i).1.getScalar j) r.lo
      | none => (bounds i).1.getScalar j
    let outHi : Tensor α matrix := Tensor.stackLeading fun i => Tensor.ofFn fun j =>
      match range j with
      | some r => Context.minimum ((bounds i).2.getScalar j) r.hi
      | none => (bounds i).2.getScalar j
    pure ⟨matrix.size,
           Tensor.reshape outLo [_] (Shape.size_vector _).symm,
           Tensor.reshape outHi [_] (Shape.size_vector _).symm⟩
  else none

/-- The window sum of a pooling at output coordinate `o` between two endpoints: the window's entries
of `lo`, and of `hi`, added to zero in window order rounding down, and rounding up, with zero for a
padding cell. -/
def poolSumBounds {s : Shape} {window : Shape.Window s.rank} {ceilMode : Bool}
    (lo hi : Tensor α s) (o : (s.pool window ceilMode).Coord) : Interval α :=
  let cells := List.finRange (Shape.size (s.poolWindow window))
  ⟨cells.foldl (fun acc i =>
      BoundOps.addDown acc (Tensor.poolInput lo o (Coord.unlinearize i))) 0,
    cells.foldl (fun acc i =>
      BoundOps.addUp acc (Tensor.poolInput hi o (Coord.unlinearize i))) 0⟩

/-- The fiber sum of a reduction over `dims` at output coordinate `o` between two endpoints: the
entries of `lo`, and of `hi`, at the coordinates `Shape.reduceSource` reads, added to zero in
row-major order rounding down, and rounding up. An empty fiber gives `[0, 0]`. -/
def reduceSumBounds {s : Shape} {dims : List (Fin s.rank)} {keepdim : Bool}
    (lo hi : Tensor α s) (o : (s.reduce dims keepdim).Coord) : Interval α :=
  let fiber := List.finRange (Shape.size (s.selectAxes dims))
  ⟨fiber.foldl (fun acc i =>
      BoundOps.addDown acc (lo (s.reduceSource dims keepdim o (Coord.unlinearize i)))) 0,
    fiber.foldl (fun acc i =>
      BoundOps.addUp acc (hi (s.reduceSource dims keepdim o (Coord.unlinearize i)))) 0⟩

/-- The bounds of `sqrt (var + epsilon)` for a channel of a batch norm with mean `mean`,
variance `var`, scale `gamma`, bias `beta` and epsilon `epsilon`: the backend's square root
enclosure between directed sums. They exist only when every parameter, the sums and the root bounds
pass `ofFiniteEndpoints?` and the lower root bound is positive. -/
def batchNormDenominator? (mean var gamma beta epsilon : α) : Option (Interval α) := do
  let _ ← Interval.ofFiniteEndpoints? (.point epsilon)
  let _ ← Interval.ofFiniteEndpoints? (.point mean)
  let _ ← Interval.ofFiniteEndpoints? (.point gamma)
  let _ ← Interval.ofFiniteEndpoints? (.point beta)
  let _ ← Interval.ofFiniteEndpoints? (.point var)
  let r ← Interval.ofFiniteEndpoints? ⟨BoundOps.addDown var epsilon, BoundOps.addUp var epsilon⟩
  let d ← NonlinearBoundOps.sqrtBounds r >>= Interval.ofFiniteEndpoints?
  if 0 < d.lo then pure d else none

/-- Bounds of `(x - mean) / r * gamma + beta` for `x` in `I` and `r` in `d`, by directed
differences and sums, the backend's quotient enclosure and the outward-rounded product. The
endpoints and every intermediate result must pass `ofFiniteEndpoints?`, or the result is none. -/
def batchNormBounds (mean gamma beta : α) (d I : Interval α) : Option (Interval α) := do
  let _ ← Interval.ofFiniteEndpoints? I
  let c ← Interval.ofFiniteEndpoints? ⟨BoundOps.subDown I.lo mean, BoundOps.subUp I.hi mean⟩
  let q ← NonlinearBoundOps.divBounds c d >>= Interval.ofFiniteEndpoints?
  let p ← Interval.ofFiniteEndpoints? (Interval.mul q (.point gamma))
  Interval.ofFiniteEndpoints? ⟨BoundOps.addDown p.lo beta, BoundOps.addUp p.hi beta⟩

variable [Op.Capabilities α]

/-- The box of a pooling with reduction `op` from the box `B` of its input. Max and min pooling
apply the operator to each endpoint, sum pooling sums each window by `Op.poolSumBounds`, and
average pooling divides that sum by the backend's quotient enclosure with the window's count
between `Interval.ofNat`. An average is none unless the sum, the count and the quotient pass
`ofFiniteEndpoints?`. -/
def poolBox? {s : Shape} (op : Tensor.PoolOp) (window : Shape.Window s.rank)
    (ceilMode : Bool) (B : FlatBox α) : Option (FlatBox α) :=
  match op with
  | .max => Op.endpointsBox? (.pool (s := s) (.inl rfl) window ceilMode) B
  | .min => Op.endpointsBox? (.pool (s := s) (.inr rfl) window ceilMode) B
  | .sum =>
      Op.coordwiseBox? (s := s) (t := s.pool window ceilMode)
        (fun lo hi o => some (Op.poolSumBounds lo hi o)) B
  | .avg countIncludePad =>
      Op.coordwiseBox? (s := s) (t := s.pool window ceilMode) (fun lo hi o => do
          let sum ← Interval.ofFiniteEndpoints? (Op.poolSumBounds lo hi o)
          let count ← Interval.ofFiniteEndpoints?
            (Interval.ofNat (Tensor.poolCount countIncludePad o))
          NonlinearBoundOps.divBounds sum count >>= Interval.ofFiniteEndpoints?) B

/-- The box of `x c` for `x` in `I`: the outward product of `I` and `[c, c]`. -/
def scaleBounds (c : α) (I : Interval α) : Option (Interval α) := some (Interval.mul I (.point c))

/-- The box of `min (max x a) b` for `x` in `I`, nondecreasing in `x` for any `a` and `b`: the map
at each endpoint. -/
def clampBounds (a b : α) (I : Interval α) : Option (Interval α) :=
  some (I.map fun x => Context.minimum (Context.maximum x a) b)

/-- The box of `x` above 0 and `a x` at most 0 for `x` in `I`, for either sign of `a`. It is `I`
when `0 < I.lo`, the hull of `a I.lo` rounded outward, 0 and `I.hi` when `I.lo ≤ 0 < I.hi`, and
the outward product of `I` and `[a, a]` otherwise. -/
def leakyReLUBounds (a : α) (I : Interval α) : Option (Interval α) :=
  if 0 < I.lo then some I
  else if 0 < I.hi then
    some ⟨Context.minimum (BoundOps.mulDown a I.lo) 0, Context.maximum (BoundOps.mulUp a I.lo) I.hi⟩
  else some (Interval.mul I (.point a))

/-- The box of `x * s` above 0 and `(exp (x * t) - 1) * (a * s)` at most 0 for `x` in `I`, for any
signs of `a`, `s` and `t`. It is the outward product of `I` and `[s, s]` when `0 < I.lo`. Otherwise
it is the outward product of the backend's bounds of `exp` on `[I.lo, min I.hi 0] * [t, t]` less
one, rounded outward, and `[a, a] * [s, s]`, joined with `[0, I.hi] * [s, s]` when `0 < I.hi`. -/
def eluBounds (a s t : α) (I : Interval α) : Option (Interval α) :=
  if 0 < I.lo then some (Interval.mul I (.point s))
  else do
    let u := Interval.mul ⟨I.lo, Context.minimum I.hi 0⟩ (.point t)
    let e ← NonlinearBoundOps.expBounds u
    let c := Interval.mul (.point a) (.point s)
    let n := Interval.mul ⟨BoundOps.subDown e.lo 1, BoundOps.subUp e.hi 1⟩ c
    if 0 < I.hi then
      let p := Interval.mul ⟨0, I.hi⟩ (.point s)
      some ⟨Context.minimum n.lo p.lo, Context.maximum n.hi p.hi⟩
    else some n

/-- The box of a map whose value lies between its argument and 0, for `x` in `I`: the hull of `I`
and 0. -/
def zeroHullBounds (I : Interval α) : Option (Interval α) :=
  some ⟨Context.minimum I.lo 0, Context.maximum I.hi 0⟩

/-- The box of `x / 2` for `x` in `I`: the backend's quotient enclosure by `[2, 2]`, its endpoints
`1 + 1` rounded down and up. -/
def halfBounds (I : Interval α) : Option (Interval α) :=
  NonlinearBoundOps.divBounds I ⟨BoundOps.addDown 1 1, BoundOps.addUp 1 1⟩

/-- The backend's bounds of `exp (-x)` for `x` in `I`: its bounds of `exp` on
`[0 - I.hi, 0 - I.lo]` rounded outward. -/
def expNegBounds (I : Interval α) : Option (Interval α) :=
  NonlinearBoundOps.expBounds ⟨BoundOps.subDown 0 I.hi, BoundOps.subUp 0 I.lo⟩

/-- The box of `sinh x = (exp x - exp (-x)) / 2` for `x` in `I`: the outward difference of the
backend's bounds of `exp x` and `exp (-x)`, halved. -/
def sinhBounds (I : Interval α) : Option (Interval α) := do
  let e ← NonlinearBoundOps.expBounds I
  let f ← Op.expNegBounds I
  Op.halfBounds ⟨BoundOps.subDown e.lo f.hi, BoundOps.subUp e.hi f.lo⟩

/-- Bounds of `2 cosh a = exp a + exp (-a)`: the outward sum of the backend's bounds at `a`. -/
def twoCoshAt (a : α) : Option (Interval α) := do
  let e ← NonlinearBoundOps.expBounds (.point a)
  let f ← Op.expNegBounds (.point a)
  some ⟨BoundOps.addDown e.lo f.lo, BoundOps.addUp e.hi f.hi⟩

/-- The box of `cosh x` for `x` in `I`, from the bounds of `2 cosh` (`twoCoshAt`) halved. As `cosh`
is nondecreasing in `|x|`, the box lies below the larger of its upper bounds at `I.lo` and `I.hi`,
and above its lower bound at `I.lo` when `0 < I.lo`, at `I.hi` when `I.hi < 0`, and 1 otherwise. -/
def coshBounds (I : Interval α) : Option (Interval α) := do
  let l ← Op.twoCoshAt I.lo
  let u ← Op.twoCoshAt I.hi
  Op.halfBounds
    ⟨if 0 < I.lo then l.lo else if I.hi < 0 then u.lo else BoundOps.addDown 1 1,
      Context.maximum l.hi u.hi⟩

/-- The bounds of entry `k` of the log-softmax of a vector in the intervals `x`, as
`-log (∑ j, if j = k then 1 else exp (x j - x k))`: the backend's bounds of `exp` on
`[(x j).lo - (x k).hi, (x j).hi - (x k).lo]` rounded outward, their directed sums, and the
backend's bounds of `log` between the sums, negated outward. With exact enclosures and arithmetic
these are the least and greatest values of the entry on the box. -/
def logSoftmaxBounds {n : Nat} (x : Fin n → Interval α) (k : Fin n) : Option (Interval α) := do
  let e ← Tensor.sequenceFinM fun j : Fin n =>
    if j = k then some (.point 1)
    else NonlinearBoundOps.expBounds
      ⟨BoundOps.subDown (x j).lo (x k).hi, BoundOps.subUp (x j).hi (x k).lo⟩
  let l ← NonlinearBoundOps.logBounds
    ⟨(List.finRange n).foldl (fun acc j => BoundOps.addDown acc (e j).lo) 0,
      (List.finRange n).foldl (fun acc j => BoundOps.addUp acc (e j).hi) 0⟩
  pure ⟨BoundOps.subDown 0 l.hi, BoundOps.subUp 0 l.lo⟩

/-- The bounds of the log-softmax along `dim` at coordinate `c` between the endpoint tensors `lo`
and `hi`: `Op.logSoftmaxBounds` on their fibers along `dim` through `c`, at the index of `c`
along `dim`. -/
def logSoftmaxEntry {s : Shape} (dim : Fin s.rank) (lo hi : Tensor α s) (c : s.Coord) :
    Option (Interval α) :=
  Op.logSoftmaxBounds (fun j => ⟨(lo.fiber dim c).getScalar j, (hi.fiber dim c).getScalar j⟩)
    (Coord.axisEquiv dim (shape := s) c).1

/-- The bounds of the cumulative sum along `dim` at coordinate `c` between the endpoint tensors
`lo` and `hi`: the entries of their fibers through `c` with index at most that of `c`, added to
zero in index order rounding down, and rounding up. -/
def cumsumBounds {s : Shape} (dim : Fin s.rank) (lo hi : Tensor α s) (c : s.Coord) :
    Option (Interval α) :=
  let src := fun i : Fin ((Shape.Coord.get c dim).val + 1) =>
    Shape.Coord.update c dim (Fin.castLE (Shape.Coord.get c dim).isLt i)
  some ⟨(List.finRange _).foldl (fun acc i => BoundOps.addDown acc (lo (src i))) 0,
    (List.finRange _).foldl (fun acc i => BoundOps.addUp acc (hi (src i))) 0⟩

/-- The box of `pad` from the box `Bx` of its input, read at `s`, and the box `Bv` of its padding
value: the padding of the lower endpoints with the lower endpoint of the value, and of the upper
endpoints with the upper one. It is none unless the boxes have the widths of their ports. -/
def padBox? {s : Shape} (low high interior : Fin s.rank → Nat) (Bx Bv : FlatBox α) :
    Option (FlatBox α) :=
  if hx : Bx.dim = s.size then
    if hv : Bv.dim = Shape.size [] then
      let pad := fun (x : Tensor α [Bx.dim]) (v : Tensor α [Bv.dim]) =>
        Tensor.pad (Tensor.reshape x s ((Shape.size_vector _).trans hx)) low high interior
          (Tensor.reshape v [] ((Shape.size_vector _).trans hv)).item
      some ⟨(s.pad low high interior).size,
             Tensor.ofFn fun j => pad Bx.box.lo Bv.box.lo (Coord.unlinearize j),
             Tensor.ofFn fun j => pad Bx.box.hi Bv.box.hi (Coord.unlinearize j)⟩
    else none
  else none

/-- The index tuple of the coordinate `a` along the axes `dims`. -/
def axisRead {s : Shape} (dims : List (Fin s.rank)) (a : s.Coord) :
    Einops.AxisTuple s.extent dims :=
  fun k => Shape.Coord.get a (dims.get k)

/-- The coordinate `h.source p ct cr` that `gather` reads for the index tuple `p` has the tuple `p`
along the indexed axes `dims`. -/
theorem axisRead_source {s t : Shape} {dims : List (Fin s.rank)}
    {batchDims : List (Fin s.rank × Fin t.rank)} (h : Shape.GatherValid s t dims batchDims)
    (p : Einops.AxisTuple s.extent dims) (ct : t.Coord)
    (cr : (s.eraseAxes (dims ++ batchDims.map Prod.fst)).Coord) :
    Op.axisRead dims (h.source p ct cr) = p := by
  have hnd : dims.Nodup := h.nodup.sublist (List.sublist_append_left _ _)
  funext k
  have hk : dims.idxOf (dims.get k) = k.val := hnd.idxOf_getElem k.val k.isLt
  apply Fin.ext
  simp only [Op.axisRead, Shape.GatherValid.source, Shape.Coord.get_ofFun,
    List.get_mem, dite_true, Fin.val_cast]
  have key : ∀ (i j : Fin dims.length), i = j → (p i).val = (p j).val := by
    rintro i j rfl; rfl
  exact key _ _ (Fin.ext hk)

/-- The bounds of `gather` at output coordinate `o` between the endpoint tensors `lo` and `hi`:
the least lower and greatest upper endpoint over the input coordinates that `gather` can read at
`o` for some index tuple. It is none when there is no such coordinate. -/
def gatherBound {s t : Shape} {dims : List (Fin s.rank)}
    {batchDims : List (Fin s.rank × Fin t.rank)} (h : Shape.GatherValid s t dims batchDims)
    (lo hi : Tensor α s) (o : (t ++ s.eraseAxes (dims ++ batchDims.map Prod.fst)).Coord) :
    Option (Interval α) :=
  let parts := Coord.appendEquiv t (s.eraseAxes (dims ++ batchDims.map Prod.fst)) o
  (List.finRange s.size).foldl (fun acc j =>
    let a : s.Coord := Coord.unlinearize j
    if Coord.linearize (h.source (Op.axisRead dims a) parts.1 parts.2) = j then
      match acc with
      | none => some ⟨lo a, hi a⟩
      | some I => some ⟨Context.minimum I.lo (lo a), Context.maximum I.hi (hi a)⟩
    else acc) none

/-- The box of `gather` from the box `B` of its operand, read at `s`: the `Op.gatherBound`
hull at each output coordinate, without reading the index port. It is none unless `B` has `s.size`
entries and every output coordinate has a bound. -/
def gatherBox? {s t : Shape} {dims : List (Fin s.rank)}
    {batchDims : List (Fin s.rank × Fin t.rank)} (h : Shape.GatherValid s t dims batchDims)
    (B : FlatBox α) : Option (FlatBox α) :=
  Op.coordwiseBox? (s := s) (t := t ++ s.eraseAxes (dims ++ batchDims.map Prod.fst))
    (Op.gatherBound h) B

/-- The box `[-m, n]`, its endpoints rounded outward, whatever the argument. -/
def rangeBounds (m n : Nat) (_I : Interval α) : Option (Interval α) :=
  some ⟨BoundOps.subDown 0 (Interval.ofNat m).hi, (Interval.ofNat n).hi⟩

/-- `rangeBounds m n` at a finite argument box inside `[-1, 1]`, and none otherwise: rounded
arcsine and arccosine are NaN outside `[-1, 1]`. -/
def unitRangeBounds (m n : Nat) (I : Interval α) : Option (Interval α) :=
  if (Interval.ofFiniteEndpoints? I).isSome && !(decide (I.lo < -1) || decide (1 < I.hi)) then
    rangeBounds m n I
  else none

/-- The box of a map whose value lies within 1 of its argument, for `x` in `I`:
`[I.lo - 1, I.hi + 1]` rounded outward. -/
def withinOneBounds (I : Interval α) : Option (Interval α) :=
  some ⟨BoundOps.subDown I.lo 1, BoundOps.addUp I.hi 1⟩

/-- The box of the sign of `x` for `x` in `I`, nondecreasing: the sign of each endpoint, with `-1`
rounded outward. -/
def signBounds (I : Interval α) : Option (Interval α) :=
  some ⟨if 0 < I.lo then 1 else if I.lo < 0 then BoundOps.subDown 0 1 else 0,
    if I.hi < 0 then BoundOps.subUp 0 1 else if 0 < I.hi then 1 else 0⟩

/-- The box of `exp x - 1` for `x` in `I`: the backend's bounds of `exp`, less one rounded
outward. -/
def expm1Bounds (I : Interval α) : Option (Interval α) := do
  let e ← NonlinearBoundOps.expBounds I
  some ⟨BoundOps.subDown e.lo 1, BoundOps.subUp e.hi 1⟩

/-- The box of `log (1 + x)` for `x` in `I`: the backend's bounds of `log` on
`[1 + I.lo, 1 + I.hi]` rounded outward. -/
def log1pBounds (I : Interval α) : Option (Interval α) :=
  NonlinearBoundOps.logBounds ⟨BoundOps.addDown 1 I.lo, BoundOps.addUp 1 I.hi⟩

/-- The box of `1 / sqrt x` for `x` in `I`: the backend's quotient enclosure of 1 by its bounds of
`sqrt`. -/
def rsqrtBounds (I : Interval α) : Option (Interval α) := do
  let r ← NonlinearBoundOps.sqrtBounds I
  NonlinearBoundOps.divBounds (.point 1) r

/-- The box of `tan x = sin x / cos x` for `x` in `I`: the backend's quotient enclosure of its
bounds of `sin` by its bounds of `cos`. -/
def tanBounds (I : Interval α) : Option (Interval α) := do
  let s ← NonlinearBoundOps.sinBounds I
  let c ← NonlinearBoundOps.cosBounds I
  NonlinearBoundOps.divBounds s c

/-- The box of `logb b x = log x / log b` for `x` in `I`: the backend's bounds of `log` at `x` and
on `Interval.ofNat b`, and its quotient enclosure. -/
def logbBounds (b : Nat) (I : Interval α) : Option (Interval α) := do
  let l ← NonlinearBoundOps.logBounds I
  let d ← NonlinearBoundOps.logBounds (Interval.ofNat b)
  NonlinearBoundOps.divBounds l d

/-- The box of `2 ^ x = exp (log 2 * x)` for `x` in `I`: the backend's bounds of `exp` on the
outward product of its bounds of `log 2` and `I`. -/
def exp2Bounds (I : Interval α) : Option (Interval α) := do
  let d ← NonlinearBoundOps.logBounds (Interval.ofNat 2)
  NonlinearBoundOps.expBounds (Interval.mul d I)

/-- Bounds of `arsinh a = log (a + sqrt (1 + a ^ 2))`: the backend's bounds of `sqrt` and `log`
between directed sums and products. -/
def asinhAt (a : α) : Option (Interval α) := do
  let r ← NonlinearBoundOps.sqrtBounds
    ⟨BoundOps.addDown 1 (BoundOps.mulDown a a), BoundOps.addUp 1 (BoundOps.mulUp a a)⟩
  NonlinearBoundOps.logBounds ⟨BoundOps.addDown a r.lo, BoundOps.addUp a r.hi⟩

/-- The box of `arsinh x` for `x` in `I`, increasing: the lower bound at `I.lo` and the upper bound
at `I.hi` of `Op.asinhAt`. -/
def asinhBounds (I : Interval α) : Option (Interval α) := do
  let l ← Op.asinhAt I.lo
  let u ← Op.asinhAt I.hi
  some ⟨l.lo, u.hi⟩

/-- The box `[-m, m]`: its lower end `0 - m` rounded down. -/
def symBounds (m : α) : Option (Interval α) :=
  some ⟨BoundOps.subDown 0 m, m⟩

/-- `enclose` at a finite dividend box and a finite divisor box that avoids zero, and none
otherwise: rounded fmod and remainder are NaN at a zero divisor or an infinite dividend. -/
def nonzeroDivisor? (enclose : Interval α → Interval α → Option (Interval α))
    (I J : Interval α) : Option (Interval α) :=
  if (Interval.ofFiniteEndpoints? I).isSome && (Interval.ofFiniteEndpoints? J).isSome &&
      Interval.isSeparatedFromZero J then enclose I J
  else none

/-- The box of a binary map from the boxes `B₁` and `B₂` of its operands: each pair of entries
through `enclose`. Boxes of different widths, or a pair without bounds, give none. -/
def binaryBox? (enclose : Interval α → Interval α → Option (Interval α)) (B₁ B₂ : FlatBox α) :
    Option (FlatBox α) :=
  if h : B₂.dim = B₁.dim then do
    let bounds ← Tensor.sequenceFinM fun i : Fin B₁.dim =>
      enclose ⟨B₁.box.lo.getScalar i, B₁.box.hi.getScalar i⟩
        ⟨B₂.box.lo.getScalar (Fin.cast h.symm i), B₂.box.hi.getScalar (Fin.cast h.symm i)⟩
    pure ⟨B₁.dim, Tensor.ofFn fun i => (bounds i).lo,
           Tensor.ofFn fun i => (bounds i).hi⟩
  else none

/-- The box of a ternary map from the boxes `B₁`, `B₂` and `B₃` of its operands: each triple of
entries through `enclose`. Boxes of different widths, or a triple without bounds, give none. -/
def ternaryBox? (enclose : Interval α → Interval α → Interval α → Option (Interval α))
    (B₁ B₂ B₃ : FlatBox α) : Option (FlatBox α) :=
  if h : B₂.dim = B₁.dim ∧ B₃.dim = B₁.dim then do
    let bounds ← Tensor.sequenceFinM fun i : Fin B₁.dim =>
      enclose ⟨B₁.box.lo.getScalar i, B₁.box.hi.getScalar i⟩
        ⟨B₂.box.lo.getScalar (Fin.cast h.1.symm i), B₂.box.hi.getScalar (Fin.cast h.1.symm i)⟩
        ⟨B₃.box.lo.getScalar (Fin.cast h.2.symm i), B₃.box.hi.getScalar (Fin.cast h.2.symm i)⟩
    pure ⟨B₁.dim, Tensor.ofFn fun i => (bounds i).lo,
           Tensor.ofFn fun i => (bounds i).hi⟩
  else none

/-- The box of a pointwise map of `n` operands from the boxes `B` of its operands, all of width
`d`: at each entry, the bounds `enclose` gives from the endpoints of the operands there. Boxes of
another width, or an entry without bounds, give none. -/
def pointwiseBox? {n : Nat} (enclose : (Fin n → Interval α) → Option (Interval α)) (d : Nat)
    (B : Fin n → FlatBox α) : Option (FlatBox α) :=
  if ∀ j, (B j).dim = d then do
    let bounds ← Tensor.sequenceFinM fun i : Fin d =>
      enclose fun j =>
        ⟨Tensor.getAtOrZero (B j).box.lo [i.val], Tensor.getAtOrZero (B j).box.hi [i.val]⟩
    pure ⟨d, Tensor.ofFn fun i => (bounds i).lo,
           Tensor.ofFn fun i => (bounds i).hi⟩
  else none

/-- Two bounds of one value: their meet where both are finite (`ofFiniteEndpoints?`), the finite one
where one is, and otherwise the first that exists. -/
def meetBounds (first second : Option (Interval α)) : Option (Interval α) :=
  match first.bind Interval.ofFiniteEndpoints?, second.bind Interval.ofFiniteEndpoints? with
  | some p, some q => some ⟨Context.maximum p.lo q.lo, Context.minimum p.hi q.hi⟩
  | some p, none => some p
  | none, some q => some q
  | none, none => first <|> second

/-- The box of `a b / c`, `Algebraic.mulDiv`: the meet (`meetBounds`) of the outward product of
`a`'s box and the backend's quotient bounds of `b / c`, and of the product of the quotient bounds of
`a / c` and `b`'s box. Where one factor order overflows and the other does not, as
`Algebraic.mulDiv` avoids, the box is the finite one. -/
def mulDivBounds (a b c : Interval α) : Option (Interval α) :=
  meetBounds ((NonlinearBoundOps.divBounds b c).map (Interval.mul a))
    ((NonlinearBoundOps.divBounds a c).map fun q => Interval.mul q b)

/-- The box of `Context.mulDivTangent a b c da db dc`, `da b / c + a db / c - dc a b / c²`: the
outward sum of the boxes of `da b / c` and `a db / c` (`mulDivBounds`) less the box of
`dc a b / c²`, the meet (`meetBounds`) of the boxes of `(dc a / c) b / c`, `(dc b / c) a / c` and
`(a b / c) dc / c`. -/
def mulDivTangentBounds (a b c da db dc : Interval α) : Option (Interval α) := do
  let square (x y z : Interval α) := (mulDivBounds x y c).bind fun q => mulDivBounds q z c
  let t₁ ← mulDivBounds da b c
  let t₂ ← mulDivBounds a db c
  let t₃ ← meetBounds (meetBounds (square dc a b) (square dc b a)) (square a b dc)
  some ⟨BoundOps.subDown (BoundOps.addDown t₁.lo t₂.lo) t₃.hi,
    BoundOps.subUp (BoundOps.addUp t₁.hi t₂.hi) t₃.lo⟩

/-- The box of `Context.mulDivTangent a b c da db dc` from the boxes of its six operands:
`Op.mulDivTangentBounds` at each entry (`Op.pointwiseBox?`). -/
def mulDivTangentBox? (Ba Bb Bc Bda Bdb Bdc : FlatBox α) : Option (FlatBox α) :=
  pointwiseBox? (fun b => mulDivTangentBounds (b 0) (b 1) (b 2) (b 3) (b 4) (b 5)) Ba.dim
    ![Ba, Bb, Bc, Bda, Bdb, Bdc]

/-- The box of `hypot a b = sqrt (a * a + b * b)`: the backend's bounds of `sqrt` between the
directed sums of the outward squares, each at least 0. -/
def hypotBounds (a b : Interval α) : Option (Interval α) :=
  let p := Interval.mul a a
  let q := Interval.mul b b
  NonlinearBoundOps.sqrtBounds
    ⟨BoundOps.addDown (Context.maximum 0 p.lo) (Context.maximum 0 q.lo), BoundOps.addUp p.hi q.hi⟩

/-- Bounds of entry `o` of the contraction of `x` and `y` between the endpoint tensors `xlo`,
`xhi` of `x` and `ylo`, `yhi` of `y`: the outward products of the entries it pairs, added to zero
in the order of `Tensor.contract`, rounding down and rounding up. -/
def contractBounds {s t : Shape} {dims batchDims : List (Fin s.rank × Fin t.rank)}
    (h : Shape.ContractValid s t dims batchDims) (xlo xhi : Tensor α s) (ylo yhi : Tensor α t)
    (o : (s.contract t dims batchDims).Coord) : Interval α :=
  (List.finRange (Shape.size ((dims.map Prod.fst).map s.extent))).foldl
    (fun acc i =>
      let a := s.contractLeft t dims batchDims o (Coord.unlinearize i)
      let b := h.contractRight o (Coord.unlinearize i)
      let p := Interval.mul ⟨xlo a, xhi a⟩ ⟨ylo b, yhi b⟩
      ⟨BoundOps.addDown acc.lo p.lo, BoundOps.addUp acc.hi p.hi⟩) ⟨0, 0⟩

/-- The box of a contraction from the boxes `Bx` and `By` of its operands, read at `s` and `t`:
`Op.contractBounds` at each output coordinate. Boxes of other widths give none. -/
def contractBox? {s t : Shape} {dims batchDims : List (Fin s.rank × Fin t.rank)}
    (h : Shape.ContractValid s t dims batchDims) (Bx By : FlatBox α) : Option (FlatBox α) :=
  if hy : By.dim = t.size then
    Op.coordwiseBox? (s := s) (t := s.contract t dims batchDims) (fun lo hi o =>
      some (Op.contractBounds h lo hi
        (Tensor.reshape By.box.lo t ((Shape.size_vector _).trans hy))
        (Tensor.reshape By.box.hi t ((Shape.size_vector _).trans hy)) o)) Bx
  else none

/-- The box of an elementwise or binary operator from the boxes of its references. Sign
(`Op.signBounds`), floor, ceiling, rounding and truncation (`Op.withinOneBounds`),
fractional part and erf (`[-1, 1]`), arctangent and arcsine (`[-2, 2]`), arccosine (`[0, 4]`),
`exp x - 1`, `2 ^ x`, `arsinh`, tangent, `log (1 + x)`, `log2`, `log10` and the reciprocal square
root take each entry of the reference's box through their bounds, arcsine and arccosine only on a
finite box inside `[-1, 1]` (`Op.unitRangeBounds`). Fmax and fmin take `Box.maximum` and
`Box.minimum` of two boxes of one length (`FlatBox.zip?`), true and truncating division, atan2,
hypot, fmod, remainder and copysign go through `Op.binaryBox?`, fmod and remainder only at a finite
dividend box and a finite divisor box that avoids zero (`Op.nonzeroDivisor?`), `mulDiv` through
`Op.ternaryBox?` with `Op.mulDivBounds`, its tangent `mulDivTangent` through `Op.mulDivTangentBox?`,
and contraction through `Op.contractBox?`. Every other operator gives none. -/
def elementwiseBox? (boxes : Array (Option (FlatBox α))) :
    {ins outs : List Port} → Op ins outs → List IR.Ref → Option (FlatBox α)
  | _, _, .sign, [r] => box? boxes r >>= FlatBox.mapEnclosure? Op.signBounds
  | _, _, .floor, [r] | _, _, .ceil, [r] | _, _, .round, [r] | _, _, .trunc, [r] =>
      box? boxes r >>= FlatBox.mapEnclosure? Op.withinOneBounds
  | _, _, .frac, [r] | _, _, .erf, [r] =>
      box? boxes r >>= FlatBox.mapEnclosure? (Op.rangeBounds 1 1)
  | _, _, .atan, [r] => box? boxes r >>= FlatBox.mapEnclosure? (Op.rangeBounds 2 2)
  | _, _, .asin, [r] => box? boxes r >>= FlatBox.mapEnclosure? (Op.unitRangeBounds 2 2)
  | _, _, .acos, [r] => box? boxes r >>= FlatBox.mapEnclosure? (Op.unitRangeBounds 0 4)
  | _, _, .expm1, [r] => box? boxes r >>= FlatBox.mapEnclosure? Op.expm1Bounds
  | _, _, .exp2, [r] => box? boxes r >>= FlatBox.mapEnclosure? Op.exp2Bounds
  | _, _, .asinh, [r] => box? boxes r >>= FlatBox.mapEnclosure? Op.asinhBounds
  | _, _, .tan, [r] => box? boxes r >>= FlatBox.mapEnclosure? Op.tanBounds
  | _, _, .log1p, [r] => box? boxes r >>= FlatBox.mapEnclosure? Op.log1pBounds
  | _, _, .log2, [r] => box? boxes r >>= FlatBox.mapEnclosure? (Op.logbBounds 2)
  | _, _, .log10, [r] => box? boxes r >>= FlatBox.mapEnclosure? (Op.logbBounds 10)
  | _, _, .rsqrt, [r] => box? boxes r >>= FlatBox.mapEnclosure? Op.rsqrtBounds
  | _, _, .fmax, [r₁, r₂] => do
      let B₁ ← box? boxes r₁
      let B₂ ← box? boxes r₂
      FlatBox.zip? Box.maximum B₁ B₂
  | _, _, .fmin, [r₁, r₂] => do
      let B₁ ← box? boxes r₁
      let B₂ ← box? boxes r₂
      FlatBox.zip? Box.minimum B₁ B₂
  | _, _, .div .none, [r₁, r₂] => do
      Op.binaryBox? NonlinearBoundOps.divBounds (← box? boxes r₁) (← box? boxes r₂)
  | _, _, .div .trunc, [r₁, r₂] => do
      FlatBox.mapEnclosure? Op.withinOneBounds
        (← Op.binaryBox? NonlinearBoundOps.divBounds (← box? boxes r₁) (← box? boxes r₂))
  | _, _, .atan2, [r₁, r₂] => do
      Op.binaryBox? (fun a _ => Op.rangeBounds 4 4 a) (← box? boxes r₁) (← box? boxes r₂)
  | _, _, .hypot, [r₁, r₂] => do
      Op.binaryBox? Op.hypotBounds (← box? boxes r₁) (← box? boxes r₂)
  | _, _, .mulDiv, [r₁, r₂, r₃] => do
      Op.ternaryBox? Op.mulDivBounds (← box? boxes r₁) (← box? boxes r₂) (← box? boxes r₃)
  | _, _, .mulDivTangent, [r₁, r₂, r₃, r₄, r₅, r₆] => do
      Op.mulDivTangentBox? (← box? boxes r₁) (← box? boxes r₂) (← box? boxes r₃)
        (← box? boxes r₄) (← box? boxes r₅) (← box? boxes r₆)
  | _, _, .contract _ _ h, [rx, ry] => do
      Op.contractBox? h (← box? boxes rx) (← box? boxes ry)
  | _, _, .fmod, [r₁, r₂] => do
      Op.binaryBox? (Op.nonzeroDivisor? fun a _ => Op.zeroHullBounds a)
        (← box? boxes r₁) (← box? boxes r₂)
  | _, _, .remainder, [r₁, r₂] => do
      Op.binaryBox? (Op.nonzeroDivisor? fun a b => Op.symBounds
          (Context.maximum (Interval.absUpper a.lo a.hi) (Interval.absUpper b.lo b.hi)))
        (← box? boxes r₁) (← box? boxes r₂)
  | _, _, .copysign, [r₁, r₂] => do
      Op.binaryBox? (fun a _ => Op.symBounds (Interval.absUpper a.lo a.hi))
        (← box? boxes r₁) (← box? boxes r₂)
  | _, _, _, _ => none

/-- The box of scaling, leaky ReLU, ELU and clamping, whose scalars are payload constants at frozen
scalar ports: each entry of the box of the value reference through `Op.scaleBounds`,
`Op.leakyReLUBounds`, `Op.eluBounds` and `Op.clampBounds`. GELU, sinh and cosh go entry by entry
through `Op.zeroHullBounds`, `Op.sinhBounds` and `Op.coshBounds`, log-softmax and cumulative sums
through `Op.logSoftmaxEntry` and `Op.cumsumBounds` at each coordinate, select and padding through
`FlatBox.combine .hull` and `Op.padBox?`, and gather and embedding through `Op.gatherBox?` on the
box of their value reference. Every other operator goes to `Op.elementwiseBox?`. -/
def scalarParamBox? (G : IR.Graph) (P : IR.Payload α)
    (boxes : Array (Option (FlatBox α))) :
    {ins outs : List Port} → Op ins outs → List IR.Ref → Option (FlatBox α)
  | _, _, .scale, [rx, rc] => do
      let c ← constAt? G P rc (.frozen [])
      box? boxes rx >>= FlatBox.mapEnclosure? (Op.scaleBounds (Tensor.item c))
  | _, _, .leakyReLU, [rx, ra] => do
      let a ← constAt? G P ra (.frozen [])
      box? boxes rx >>= FlatBox.mapEnclosure? (Op.leakyReLUBounds (Tensor.item a))
  | _, _, .elu, [rx, ra, rs, rt] => do
      let a ← constAt? G P ra (.frozen [])
      let s ← constAt? G P rs (.frozen [])
      let t ← constAt? G P rt (.frozen [])
      box? boxes rx >>= FlatBox.mapEnclosure?
        (Op.eluBounds (Tensor.item a) (Tensor.item s) (Tensor.item t))
  | _, _, .clamp .both .frozen _, [rx, ra, rb] => do
      let a ← constAt? G P ra (.frozen [])
      let b ← constAt? G P rb (.frozen [])
      box? boxes rx >>= FlatBox.mapEnclosure? (Op.clampBounds (Tensor.item a) (Tensor.item b))
  | _, _, .gelu _, [r] => box? boxes r >>= FlatBox.mapEnclosure? Op.zeroHullBounds
  | _, _, .sinh, [r] => box? boxes r >>= FlatBox.mapEnclosure? Op.sinhBounds
  | _, _, .cosh, [r] => box? boxes r >>= FlatBox.mapEnclosure? Op.coshBounds
  | _, _, .logSoftmax (s := s) dim, [r] =>
      box? boxes r >>= Op.coordwiseBox? (s := s) (t := s) (Op.logSoftmaxEntry dim)
  | _, _, .cumsum (s := s) dim, [r] =>
      box? boxes r >>= Op.coordwiseBox? (s := s) (t := s) (Op.cumsumBounds dim)
  | _, _, .select, [_, rx, ry] => do ((← box? boxes rx).combine .hull (← box? boxes ry)).toOption
  | _, _, .pad (s := s) low high interior, [rx, rv] => do
      Op.padBox? (s := s) low high interior (← box? boxes rx) (← box? boxes rv)
  | _, _, .gather _ _ h, [rx, _] => box? boxes rx >>= Op.gatherBox? h
  | _, _, .embedding (num := num) (dim := dim) (t := t), [rx, _] =>
      box? boxes rx >>= Op.gatherBox? (s := [num, dim]) (t := t)
        (dims := Shape.selectDims [num, dim] ⟨0, Nat.zero_lt_two⟩)
        (batchDims := Shape.noBatch [num, dim] t)
        ⟨List.nodup_singleton _, List.nodup_nil, fun _ h => nomatch h⟩
  | _, _, op, refs => Op.elementwiseBox? boxes op refs

/-- The box of operator `o` on references `refs` by the engine's rules for the operators outside
`shared?`: tanh, sigmoid, sine and cosine by the backend's enclosures, and the operators of kind
`directed` in `intervalRule`. It reads the boxes the references name and the constants of its
parameter references. -/
def directed? (G : IR.Graph) (P : IR.Payload α) (boxes : Array (Option (FlatBox α))) :
    IR.Operator → List IR.Ref → Option (FlatBox α)
  | ⟨_, _, .tanh⟩, [r] => box? boxes r >>= FlatBox.mapEnclosure? NonlinearBoundOps.tanhBounds
  | ⟨_, _, .sigmoid⟩, [r] => box? boxes r >>= FlatBox.mapEnclosure? NonlinearBoundOps.sigmoidBounds
  | ⟨_, _, .sin⟩, [r] => box? boxes r >>= FlatBox.mapEnclosure? NonlinearBoundOps.sinBounds
  | ⟨_, _, .cos⟩, [r] => box? boxes r >>= FlatBox.mapEnclosure? NonlinearBoundOps.cosBounds
  | ⟨_, _, .exp⟩, [r] => box? boxes r >>= FlatBox.mapEnclosure? NonlinearBoundOps.expBounds
  | ⟨_, _, .log⟩, [r] => do
      let B ← box? boxes r
      if (List.finRange B.dim).all fun i => decide (0 < B.box.lo.getScalar i) then
        FlatBox.mapEnclosure? NonlinearBoundOps.logBounds B
      else none
  | ⟨_, _, .sqrt _⟩, [r] => box? boxes r >>= CROWN.FlatBox.sqrt?
  | ⟨_, _, .reciprocal⟩, [r] => box? boxes r >>= CROWN.FlatBox.reciprocal?
  | ⟨_, _, .abs⟩, [r] => (box? boxes r).map FlatBox.abs
  | ⟨_, _, .neg⟩, [r] => (box? boxes r).map FlatBox.neg
  | ⟨_, _, .square⟩, [r] => (box? boxes r).map FlatBox.square
  | ⟨_, _, .maximum⟩, [r₁, r₂] => do
      let B₁ ← box? boxes r₁
      let B₂ ← box? boxes r₂
      FlatBox.zip? Box.maximum B₁ B₂
  | ⟨_, _, .minimum⟩, [r₁, r₂] => do
      let B₁ ← box? boxes r₁
      let B₂ ← box? boxes r₂
      FlatBox.zip? Box.minimum B₁ B₂
  | ⟨_, _, .clamp .below .tensor _⟩, [r₁, r₂] => do
      let B₁ ← box? boxes r₁
      let B₂ ← box? boxes r₂
      FlatBox.zip? Box.maximum B₁ B₂
  | ⟨_, _, .clamp .above .tensor _⟩, [r₁, r₂] => do
      let B₁ ← box? boxes r₁
      let B₂ ← box? boxes r₂
      FlatBox.zip? Box.minimum B₁ B₂
  | ⟨_, _, .clamp .both .tensor _⟩, [r₁, r₂, r₃] => do
      let B₁ ← box? boxes r₁
      let B₂ ← box? boxes r₂
      let B₃ ← box? boxes r₃
      FlatBox.zip? Box.maximum B₁ B₂ >>= (FlatBox.zip? Box.minimum · B₃)
  | ⟨_, _, .reshape _⟩, [r] => box? boxes r
  | ⟨_, _, .permute perm out hout⟩, [r] => box? boxes r >>= endpointsBox? (.permute perm out hout)
  | ⟨_, _, .slice dims starts stops steps h⟩, [r] =>
      box? boxes r >>= endpointsBox? (.slice dims starts stops steps h)
  | ⟨_, _, .flip dims⟩, [r] => box? boxes r >>= endpointsBox? (.flip dims)
  | ⟨_, _, .broadcast dims h⟩, [r] => box? boxes r >>= endpointsBox? (.broadcast dims h)
  | ⟨_, _, .indexAt dim index⟩, [r] => box? boxes r >>= endpointsBox? (.indexAt dim index)
  | ⟨_, _, .pool op window ceilMode⟩, [r] =>
      box? boxes r >>= poolBox? op window ceilMode
  | ⟨_, _, .reduce .max dims keepdim h⟩, [r] =>
      box? boxes r >>= endpointsBox? (.reduce (.inl rfl) dims keepdim h)
  | ⟨_, _, .reduce .min dims keepdim h⟩, [r] =>
      box? boxes r >>= endpointsBox? (.reduce (.inr rfl) dims keepdim h)
  | ⟨_, _, .reduce (s := s) .sum dims keepdim _⟩, [r] =>
      box? boxes r >>= coordwiseBox? (s := s) (t := s.reduce dims keepdim)
        fun lo hi o => some (reduceSumBounds lo hi o)
  | ⟨_, _, .mean (s := s) dims keepdim⟩, [r] =>
      box? boxes r >>= coordwiseBox? (s := s) (t := s.reduce dims keepdim) fun lo hi o => do
        let sum ← Interval.ofFiniteEndpoints? (reduceSumBounds lo hi o)
        let count ← Interval.ofFiniteEndpoints?
            (Interval.ofNat (Tensor.meanDenominator (s.selectAxes dims)))
        NonlinearBoundOps.divBounds sum count >>= Interval.ofFiniteEndpoints?
  | ⟨_, _, .softmax (s := s) dim⟩, [r] => do
      let B ← box? boxes r
      finiteBox? B
      if B.dim = s.size then some (FlatBox.softmax s dim none) else none
  | ⟨_, _, .maskedSoftmax (s := s) dim⟩, [r, rm] => do
      let B ← box? boxes r
      let allowed ← constAt? G P rm (.bool s)
      finiteBox? B
      if B.dim = s.size then some (FlatBox.softmax s dim (some allowed)) else none
  | ⟨_, _, .layerNorm (seqLen := rows) (embedDim := w) (normalized := normalized) _ hnormalized _⟩,
      [rx, rg, rb, re] => do
      let gamma ← constAt? G P rg (.value normalized)
      let beta ← constAt? G P rb (.value normalized)
      let epsilon ← constAt? G P re (.frozen [])
      let B ← box? boxes rx
      layerNormBox? rows w (Tensor.reshape gamma [w] (Shape.size_eq_vector hnormalized))
        (Tensor.reshape beta [w] (Shape.size_eq_vector hnormalized)) (Tensor.item epsilon) B
  | ⟨_, _, .batchNormRunning (s := s) dim⟩, [rx, rg, rb, rm, rv, re] => do
      let gamma ← constAt? G P rg (.value [s.extent dim])
      let beta ← constAt? G P rb (.value [s.extent dim])
      let mean ← constAt? G P rm (.frozen [s.extent dim])
      let var ← constAt? G P rv (.frozen [s.extent dim])
      let epsilon ← constAt? G P re (.frozen [])
      let B ← box? boxes rx
      let d ← Tensor.sequenceFinM fun k : Fin (s.extent dim) =>
        batchNormDenominator? (mean.getScalar k) (var.getScalar k) (gamma.getScalar k)
          (beta.getScalar k) (Tensor.item epsilon)
      coordwiseBox? (s := s) (t := s) (fun lo hi c =>
        let k := Shape.Coord.get c dim
        batchNormBounds (mean.getScalar k) (gamma.getScalar k) (beta.getScalar k) (d k)
          ⟨lo c, hi c⟩) B
  | ⟨_, _, .mseLoss reduction⟩, [r₁, r₂] => do
      let y ← box? boxes r₁
      let t ← box? boxes r₂
      let d ← FlatBox.zip? Box.sub y t
      match reduction with
      | .mean => CROWN.Box.mean? (FlatBox.square d)
      | .sum => some (Box.sum (FlatBox.square d))
  -- Uniform draws and Bernoulli masks lie in `[0, 1]`, whatever the seed.
  | ⟨_, _, .rand (s := s) _⟩, [] => some (unitBox s.size)
  | ⟨_, _, .bernoulli (s := s) _⟩, [_] => some (unitBox s.size)
  | ⟨_, _, op⟩, refs => scalarParamBox? G P boxes op refs

/-- The box of operator `o` on references `refs`, by the kind of `o` in `intervalRule`: `shared?` at
kind `shared`, `directed?` at kinds `backend` and `directed`, and none at kind `unsupported`. -/
def ibp? (G : IR.Graph) (P : IR.Payload α) (boxes : Array (Option (FlatBox α)))
    (o : IR.Operator) (refs : List IR.Ref) : Option (FlatBox α) :=
  match (intervalRule o).kind with
  | .shared => shared? G P boxes o refs
  | .backend | .directed => directed? G P boxes o refs
  | .unsupported => none

/-- `ibp?` at an operator of kind `shared` is `shared?`. -/
theorem ibp?_eq_shared? {G : IR.Graph} {P : IR.Payload α} {boxes : Array (Option (FlatBox α))}
    {o : IR.Operator} {refs : List IR.Ref} (h : (intervalRule o).kind = .shared) :
    ibp? G P boxes o refs = shared? G P boxes o refs := by
  simp only [ibp?, h]

/-- The boxes of every node of the graph, computed node by node in order. -/
@[noinline, nospecialize]
def runIBP (G : IR.Graph) (P : IR.Payload α) (seeds : Nat → Option (FlatBox α)) :
    Array (Option (FlatBox α)) :=
  tabulate (step? G P (ibp? G P) seeds) G.nodes.size

end TorchLean.CROWN.Op
