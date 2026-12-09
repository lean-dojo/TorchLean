/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.NumericalCertificate.Enclosure
public import TorchLean.NN.IR.Eval
public import TorchLean.NN.IR.Pretty

/-!
# Numerical certificate contracts

Canonical local range rules, the range transfer of each supported operator, read off its
constructor of `TorchLean.Op`, and graph range trace construction, over the values of any binary
format of FloatLib: the rows and contexts are indexed by the carrier (`ConfiguredCarrier`), and
each transfer is stated once for every format (`TransferEntry.transfer`). Most users should import
`TorchLean.Verify.NumericalCertificate`.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat (Binary)
open FloatLib.Numerics (Interval)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

namespace TorchLean
namespace NumericalCertificate

open Backend
open IR
open FloatLib.Floats.Formats.BinaryInterchange

variable {α : Type} {format : FloatFormat} {storage : Configured.StoragePlan format} {code : Type}
    [ConfiguredCarrier α format storage code] [ExecFloat.ModelCodec storage (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code storage)

/-! ## Canonical local transfer rules -/

/-- How a node enclosure was obtained from source assumptions or earlier nodes.

The rule is recorded to make certificate diagnostics useful. It is not accepted on faith:
`check` reconstructs the rule and endpoints from the graph.
-/
inductive RangeRule where
  /-- The source assumption of the certificate for an input, constant or random node. -/
  | source
  /-- The enclosure of node `parent`, unchanged. -/
  | preserve (parent : Nat)
  /-- The outward-rounded interval sum of the enclosures of nodes `left` and `right`. -/
  | add (left right : Nat)
  /-- The outward-rounded interval difference of the enclosures of `left` and `right`. -/
  | sub (left right : Nat)
  /-- The outward-rounded interval product of the enclosures of `left` and `right`. -/
  | mul (left right : Nat)
  /-- The interval reciprocal of the enclosure of `parent`, which excludes zero. -/
  | inv (parent : Nat)
  /-- The hull of the enclosures of the nodes `parents`. -/
  | hull (parents : Array Nat)
  /-- The hull of the enclosure of `parent` and zero. -/
  | hullZero (parent : Nat)
  /-- `sumLeftRange count` of the enclosure of `parent`: a left fold adding `count` entries. -/
  | sumLeft (parent count : Nat)
  /-- `meanLeftRange count` of the enclosure of `parent`: the left-fold mean of `count` entries. -/
  | meanLeft (parent count : Nat)
  /-- `sumLeftRange innerDim` of the interval product of the enclosures of `left` and `right`. -/
  | matmulLeft (left right innerDim : Nat)
  /-- `scaledContractionRange? innerDim` of the enclosures of `left`, `right` and `scale`. -/
  | scaledMatmul (left right scale innerDim : Nat)
  /-- The hull over `cells` of `sumLeftRange` of the enclosure of `parent`: the windows of a sum
  pool by their numbers of input cells, padding adding zero. -/
  | windowSums (parent : Nat) (cells : Array Nat)
  /-- The hull over `windows` of `sumLeftRange cells` of the enclosure of `parent` divided by
  `divisor` (`divNatRange`): the windows of an average pool by their numbers of input cells and
  their positive divisors. -/
  | windowMeans (parent : Nat) (windows : Array (Nat × Nat))
  /-- The squared error of `prediction` against `target` over `count` entries: `mseMeanRange` of
  their residual range at `.mean`, the left-fold sum of its squares at `.sum`, or the point zero
  when `count = 0`. -/
  | mseLeft (prediction target count : Nat) (reduction : Loss.Reduction)
  /-- The LayerNorm range of `parent` over its `normalizedSize` normalized entries, with the
  enclosures of `scale`, `bias` and `epsilon`, by the scaled and recentered steps of
  `Op.layerNorm` (`layerNormTransfer`). -/
  | layerNormLeft (parent scale bias epsilon normalizedSize : Nat)
  /-- The unit interval, which encloses the softmax of `parent` along the axis `axis`. -/
  | softmaxUnit (parent axis : Nat)
  /-- The interval ReLU of the enclosure of `parent`. -/
  | relu (parent : Nat)
  /-- The interval absolute value of the enclosure of `parent`. -/
  | abs (parent : Nat)
  /-- The interval square root of the enclosure of `parent`, whose endpoints are nonnegative. -/
  | sqrtNonnegative (parent : Nat)
  /-- The interval `[0, 1]`, which encloses the sigmoid of `parent`. -/
  | unitBound (parent : Nat)
  /-- The interval `[-1, 1]`, which encloses the tanh, sine or cosine of `parent`. -/
  | signedUnitBound (parent : Nat)
  deriving DecidableEq, Repr

/-- Proof-free data for one graph node's numerical range in the format of `α`. -/
structure NodeRange (α : Type) [ConfiguredCarrier α format storage code] where
  /-- The id of the node in the graph. -/
  nodeId : Nat
  /-- The shape of the node's output. -/
  outShape : Shape
  /-- The rule that computes `enclosure`. -/
  rule : RangeRule
  /-- The interval that `rule` computes for the node. -/
  enclosure : Interval Value

/-- A node range prints as the structure of its fields. -/
instance : Repr (NodeRange α) where
  reprPrec r _ := Std.Format.bracket "{ "
    (f!"nodeId := {repr r.nodeId}," ++ .line ++ f!"outShape := {repr r.outShape}," ++ .line ++
      f!"rule := {repr r.rule}," ++ .line ++ f!"enclosure := {repr r.enclosure}") " }"

/-- A node range whose executable interval has passed the finite/order check. -/
structure CheckedNodeRange (α : Type) [ConfiguredCarrier α format storage code]
    extends NodeRange α where
  /-- The endpoints of `enclosure` are finite and ordered. -/
  valid : Binary.Interval.Valid enclosure

/-- A checked node range prints as its `NodeRange`, without the proof `valid`. -/
instance : Repr (CheckedNodeRange α) where
  reprPrec r _ := repr r.toNodeRange

/-- Check a dynamic graph value against the declared shape and interval of one certificate row. -/
def isSomeTensorWithinRange (range : CheckedNodeRange α) (value : SomeTensor Value) : Bool :=
  if h : value.shape = range.outShape then
    isTensorWithinRange range.enclosure (h ▸ value.tensor)
  else
    false

/-- A real dynamic graph value has the shape declared by a certificate row and is enclosed by its
interval. The shape equality is an existential witness, and the tensor is cast along it. -/
def SomeTensorEnclosed (range : CheckedNodeRange α) (value : SomeTensor Real) : Prop :=
  ∃ h : value.shape = range.outShape,
    TensorEnclosed range.enclosure (h ▸ value.tensor)

/-- A real and an IEEE dynamic graph value both have the shape of a certificate row, and each
entry of the IEEE value is within the width of the row's interval of the real entry. -/
def SomeTensorErrorLe (range : CheckedNodeRange α) (exact : SomeTensor Real)
    (computed : SomeTensor Value) : Prop :=
  ∃ hexact : exact.shape = range.outShape,
    ∃ hcomputed : computed.shape = range.outShape,
      TensorErrorLe (intervalWidth range.enclosure)
        (hexact ▸ exact.tensor) (hcomputed ▸ computed.tensor)

/-- If a real value is enclosed by a certificate row and an IEEE value passes
`isSomeTensorWithinRange` at that row, the two satisfy `SomeTensorErrorLe` there. -/
theorem SomeTensorErrorLe.of_check {range : CheckedNodeRange α}
    {exact : SomeTensor Real} {computed : SomeTensor Value}
    (hexact : SomeTensorEnclosed range exact)
    (hcomputed : isSomeTensorWithinRange range computed = true) :
    SomeTensorErrorLe range exact computed := by
  rcases hexact with ⟨hexactShape, hexactRange⟩
  unfold isSomeTensorWithinRange at hcomputed
  split at hcomputed
  next hcomputedShape =>
    exact ⟨hexactShape, hcomputedShape,
      TensorErrorLe.of_check range.valid hexactRange hcomputed⟩
  next _ => simp at hcomputed

/-- Check every node value of a graph run (`nodeValues`) against the corresponding certificate
row. -/
def isWithinRanges (ranges : Array (CheckedNodeRange α))
    (values : Array (SomeTensor Value)) : Bool :=
  decide (ranges.size = values.size) &&
    (Array.zipWith isSomeTensorWithinRange ranges values).all id

/-- Pointwise relation between two equally sized runtime arrays. -/
def ArraysRelated {α β : Type} (relation : α → β → Prop)
    (xs : Array α) (ys : Array β) : Prop :=
  xs.size = ys.size ∧
    ∀ (i : Nat) (hxs : i < xs.size) (hys : i < ys.size), relation xs[i] ys[i]

/-- A successful replay check is exactly a size match plus a successful check at every node. -/
theorem isWithinRanges_eq_true_iff
    {ranges : Array (CheckedNodeRange α)} {values : Array (SomeTensor Value)} :
    isWithinRanges ranges values = true ↔
      ArraysRelated (fun range value => isSomeTensorWithinRange range value = true) ranges values :=
          by
  constructor
  · intro h
    simp only [isWithinRanges, Bool.and_eq_true, decide_eq_true_eq] at h
    rcases h with ⟨hsize, hall⟩
    refine ⟨hsize, ?_⟩
    intro i hrange hvalue
    have hzip : i < (Array.zipWith isSomeTensorWithinRange ranges values).size := by
      simpa [Array.size_zipWith] using And.intro hrange hvalue
    have hi := (Array.all_eq_true.mp hall) i hzip
    simpa [Array.getElem_zipWith] using hi
  · rintro ⟨hsize, hat⟩
    simp only [isWithinRanges, Bool.and_eq_true, decide_eq_true_eq]
    refine ⟨hsize, Array.all_eq_true.mpr ?_⟩
    intro i hzip
    have hi : i < ranges.size ∧ i < values.size := by
      simpa [Array.size_zipWith] using hzip
    simpa [Array.getElem_zipWith] using hat i hi.1 hi.2

/-- Pointwise error bounds over a whole graph: one real and one IEEE value per row, each pair
related by `SomeTensorErrorLe` at its row. -/
def ErrorTrace (ranges : Array (CheckedNodeRange α))
    (exact : Array (SomeTensor Real))
    (computed : Array (SomeTensor Value)) : Prop :=
  ranges.size = exact.size ∧ ranges.size = computed.size ∧
    ∀ (i : Nat) (hrange : i < ranges.size) (hexact : i < exact.size)
      (hcomputed : i < computed.size),
      SomeTensorErrorLe ranges[i] exact[i] computed[i]

/-- Compose real enclosure proofs and successful IEEE replay checks into an error trace. -/
theorem ErrorTrace.of_check
    {ranges : Array (CheckedNodeRange α)} {exact : Array (SomeTensor Real)}
    {computed : Array (SomeTensor Value)}
    (hexact : ArraysRelated SomeTensorEnclosed ranges exact)
    (hcomputed : isWithinRanges ranges computed = true) :
    ErrorTrace ranges exact computed := by
  rcases hexact with ⟨hexactSize, hexactAt⟩
  rcases isWithinRanges_eq_true_iff.mp hcomputed with
    ⟨hcomputedSize, hcomputedAt⟩
  refine ⟨hexactSize, hcomputedSize, ?_⟩
  intro i hrange hexactIndex hcomputedIndex
  exact SomeTensorErrorLe.of_check
    (hexactAt i hrange hexactIndex) (hcomputedAt i hrange hcomputedIndex)

/-- Compare a checked canonical row with untrusted raw certificate data. -/
def isSameNodeRange (checked : CheckedNodeRange α) (raw : NodeRange α) : Bool :=
  decide (checked.nodeId = raw.nodeId) &&
    decide (checked.outShape = raw.outShape) &&
    decide (checked.rule = raw.rule) &&
    isBitwiseEqualInterval checked.enclosure raw.enclosure

/-- Read the checked row of the node a reference names. Rows exist only for nodes with one output,
so a reference to another output is rejected. Graph checking makes successful lookups refer only
to earlier rows, and the errors guard calls made outside that check. -/
def parentNodeRange (ranges : Array (CheckedNodeRange α)) (r : Ref) :
    Except String (CheckedNodeRange α) := do
  unless r.out = 0 do
    throw s!"numerical certificate: output {r.out} of node {r.node} has no range row"
  match ranges[r.node]? with
  | some range => pure range
  | none => throw s!"numerical certificate: missing range for parent node {r.node}"

/-- Read the checked enclosure of a parent node. -/
def parentRange (ranges : Array (CheckedNodeRange α)) (r : Ref) :
    Except String (Interval Value) :=
  (·.enclosure) <$> parentNodeRange ranges r

/-- The endpoint `x` divided by the positive count `count`, rounded down when `down` and up
otherwise: the exact quotient `value(x) / count` of a finite nonzero `x` rounded once, and `x`
itself when it is zero, infinite or NaN, as `Algebraic.divNat` keeps those
(`ConfiguredBinary.divNat`). The count is not cast to the format, which would round `2 ^ 24 + 1`
to `2 ^ 24` in binary32. -/
def divNatDirected (down : Bool) (count : Nat) (x : Value) : Value :=
  match Binary.toRat? x with
  | some q => if q = 0 then x else Binary.ofRat (q / count) (mode := if down then .down else .up)
  | none => x

/-- The values of `range` divided by the natural `count` as `Algebraic.divNat` divides them, each
endpoint rounded outward (`divNatDirected`). The count `0` divides by one, as `Tensor.mean` does
for an empty fiber. -/
def divNatRange (count : Nat) (range : Interval Value) : Interval Value :=
  let divisor := if count = 0 then 1 else count
  ⟨divNatDirected true divisor range.lo, divNatDirected false divisor range.hi⟩

/-- Left-fold mean range over `count` entries: `sumLeftRange count range` divided by the natural
`count` (`divNatRange`). The range of an empty fiber is the point `+0`. -/
def meanLeftRange (count : Nat) (range : Interval Value) : Interval Value :=
  divNatRange count (sumLeftRange count range)

/-- The squares of the values of `residual`. The interval product treats the two factors as
independent although they are the same value, and the proved ReLU transfer restores the
nonnegativity of the square. -/
def squareRange (residual : Interval Value) : Interval Value :=
  Binary.Interval.relu (Binary.Interval.mul residual residual)

/-- The values `max x y` for `x` in `left` and `y` in `right`: the larger of the lower endpoints and
the larger of the upper ones, since the IEEE maximum is exact and increasing in each operand. -/
def maximumRange (left right : Interval Value) : Interval Value :=
  ⟨Binary.maximum left.lo right.lo, Binary.maximum left.hi right.hi⟩

/-- The values of `range` that lie in `[-1, 1]`: the lower endpoint raised to `-1` and the upper
one lowered to `1` where they lie outside. -/
def meetSignedUnit (range : Interval Value) : Interval Value :=
  ⟨Binary.maximum range.lo signedUnitInterval.lo, Binary.minimum range.hi signedUnitInterval.hi⟩

/-- The range of `Tensor.mseLoss` at `.mean` over `count > 0` entries whose residuals lie in
`residual`. The tensor divides the left-fold sum of the squares by `count` when that sum is finite
or a residual is not, and otherwise adds the terms `d * (d / count)`, whose squares need not fit.
The range is the hull of the ranges of the schedules that can run: the division alone when the
sum's range is finite, and otherwise the terms too, with the division on a sum below the largest
finite value when the residuals are finite, and none when they are finite and the sum overflows. -/
def mseMeanRange (count : Nat) (residual : Interval Value) : Interval Value :=
  let total := sumLeftRange count (squareRange residual)
  if Binary.isFinite total.hi then divNatRange count total else
    let terms := sumLeftRange count
      (Binary.Interval.relu (Binary.Interval.mul residual (divNatRange count residual)))
    if !(Binary.isFinite residual.lo && Binary.isFinite residual.hi) then
      Binary.Interval.hull (divNatRange count total) terms
    else if Binary.isFinite total.lo then
      Binary.Interval.hull (divNatRange count ⟨total.lo, Binary.maxFinite⟩) terms
    else terms

/-- One step of `kernelIndex`: record `kernel` at its node id, rejecting a node id outside the graph
and a node that already has a kernel. -/
def kernelIndex.step (index : Array (Option PlannedNodeKernel)) (kernel : PlannedNodeKernel) :
    Except String (Array (Option PlannedNodeKernel)) :=
  match index[kernel.nodeId]? with
  | some none => pure (index.set! kernel.nodeId (some kernel))
  | some (some _) =>
      throw s!"numerical certificate: the backend plan has two kernels for node {kernel.nodeId}"
  | none =>
      throw s!"numerical certificate: the backend plan has a kernel for missing node \
        {kernel.nodeId}"

/-- The kernel of each node of a graph of `nodeCount` nodes in the accepted plan, by node id, built
once: `none` for a node without one, such as `detach`, and an error for a kernel of a node the
graph lacks or a second kernel of a node. -/
def kernelIndex (plan : AcceptedGraphKernelPlan) (nodeCount : Nat) :
    Except String (Array (Option PlannedNodeKernel)) :=
  plan.graphPlan.kernels.foldlM kernelIndex.step (Array.replicate nodeCount none)

/-- Reductions are propagated only when the kernel of node `id` (`kernelIndex`) declares the
reduction policy `required` of the node's transfer, the fixed left fold of the canonical tensor
semantics, or the left fold or exact replay of a scaled contraction. Other schedules need the
order-independent reduction bound from `TorchLean.Verify.Floats.IEEE754.Reductions`, and they are
rejected here so that none is labeled deterministic. A node without a kernel is rejected too. -/
def policyGuard (kernels : Array (Option PlannedNodeKernel)) (id : Nat) (node : Node)
    (required : ReductionPolicy) : Except String Unit :=
  match kernels[id]? with
  | some (some kernel) =>
      if kernel.capsule.numericalPolicy.reduction = required then
        pure ()
      else
        throw (s!"numerical certificate: node {id} ({node.tag}) uses reduction policy " ++
          s!"{repr kernel.capsule.numericalPolicy.reduction}; this transfer requires " ++
          s!"{repr required}")
  | _ =>
      throw (s!"numerical certificate: node {id} ({node.tag}) has no backend " ++
        "numerical policy")

/-- Hull of a nonempty array of parent ranges. -/
def hullParents (ranges : Array (CheckedNodeRange α)) (parents : Array Ref) :
    Except String (Interval Value) := do
  let parent <- match parents[0]? with
    | some parent => pure parent
    | none => throw "numerical certificate: an interval hull requires at least one parent"
  let first <- parentRange ranges parent
  (parents.extract 1 parents.size).foldlM (fun acc r => do
    let next <- parentRange ranges r
    pure (Binary.Interval.hull acc next)) first

/-! ## Graph range transfers

Range propagation never looks at architectures. A model is a graph of registered operators
(`IR.Graph`), and each node is handled by the range transfer of its operator, which
`rangeTransfer?` reads off the constructor of `TorchLean.Op`. This keeps MLPs, convolutional
networks, transformers and other model families on one checker path. Adding a model needs no
certificate traversal of its own, and adding a primitive needs one local transfer. Certificate
generation and checking use the same transfers.
-/

/-- Read-only state supplied to one local range transfer. -/
structure RangeContext (α : Type) [ConfiguredCarrier α format storage code] where
  /-- The checked source assumptions of the certificate, indexed by node id (`checkSources`). -/
  sources : Array (Option (CheckedSourceRange α))
  /-- The kernel of each node in the accepted plan, indexed by node id (`kernelIndex`). -/
  kernels : Array (Option PlannedNodeKernel)
  /-- The checked ranges of the earlier nodes, indexed by node id. -/
  ranges : Array (CheckedNodeRange α)

/-- Result computed by one range transfer in the configured format of `format`, `storage` and
`code`. -/
abbrev RangeTransferResult (format : FloatFormat) (storage : Configured.StoragePlan format)
    (code : Type) :=
  Prod RangeRule (Interval (ExecFloat (Configured.Family format code storage)))

/-- Executable range transfer of one operation, applied to a node and its id. Proofs read its row
as `SomeTensorEnclosed`, and it has no proof field, so serializable certificates cannot inject
proof evidence. -/
abbrev RangeTransfer (α : Type) [ConfiguredCarrier α format storage code] :=
  RangeContext α → Nat → Node → Except String (RangeTransferResult format storage code)

/-- Standard diagnostic for a range transfer whose node does not have the inputs of its
operation. -/
def arityError (transferName : String) (id : Nat) (node : Node) (expected : String) : String :=
  let count := match node with
    | .op _ refs => refs.size
    | _ => 0
  s!"range transfer {transferName}: node {id} ({node.tag}) " ++
    s!"expected {expected}, got {count} input(s)"

/-- Shared transfer for one-input operations whose output keeps the input enclosure. -/
def preserveTransfer (transferName : String) (context : RangeContext α) (id : Nat) :
    Node → Except String (RangeTransferResult format storage code)
  | .op _ #[r] => do
      let enclosure <- parentRange context.ranges r
      pure (.preserve r.node, enclosure)
  | node => throw (arityError transferName id node "one input")

/-- Shared source-node transfer: the node's interval is its source assumption in the certificate. -/
def sourceTransfer : RangeTransfer α := fun context id _ =>
  match context.sources[id]? with
  | some (some assumption) => pure (.source, assumption.enclosure)
  | _ => throw s!"numerical certificate: missing source range for node {id}"

/-- Transfer of a pointwise binary interval operation. -/
def binaryTransfer (op : String) (rule : Nat -> Nat -> RangeRule)
    (transfer : Interval Value -> Interval Value -> Interval Value) :
    RangeTransfer α := fun context id node =>
  match node with
  | .op _ #[left, right] => do
      let a <- parentRange context.ranges left
      let b <- parentRange context.ranges right
      pure (rule left.node right.node, transfer a b)
  | _ => throw (arityError op id node "two inputs")

/-- Transfer of an operation whose output is enclosed by the hull of its inputs. -/
def hullTransfer (op : String) : RangeTransfer α := fun context id node =>
  match node with
  | .op _ refs => do
      let enclosure <- hullParents context.ranges refs
      pure (.hull (refs.map (·.node)), enclosure)
  | _ => throw (arityError op id node "inputs")

/-- The windows of a pool, each pair of its number of input cells and its divisor
(`Tensor.poolCount false` and `Tensor.poolCount countIncludePad`) once, in the order of the first
output entry with it. Computing them reads every window once, as one evaluation of the pool does. -/
def poolWindows (s : Shape) (window : Shape.Window s.rank) (ceilMode countIncludePad : Bool) :
    Array (Nat × Nat) :=
  (List.finRange (s.pool window ceilMode).size).foldl
    (fun windows i =>
      let o := Shape.Coord.unlinearize i
      let counts := (Tensor.poolCount false o, Tensor.poolCount countIncludePad o)
      if windows.contains counts then windows else windows.push counts)
    #[]

/-- The hull of `range window` over the windows `windows`, or the point `+0` when there are none,
as for a pool with an empty output. -/
def windowHull {β : Type} (windows : Array β) (range : β → Interval Value) :
    Interval Value :=
  match windows[0]? with
  | some first => windows.foldl (fun acc window => Binary.Interval.hull acc (range window))
      (range first)
  | none => zeroRange

/-- Pooling (`Op.pool`) by the windows of `Tensor.pool` (`poolWindows`). A maximum or minimum
selects an input entry, or gives zero for a window of padding only, so it keeps the input
enclosure, joined with zero when some window has no input cell. A sum adds its window from zero in
the left fold, padding adding zero, so a window of `cells` input cells lies in
`sumLeftRange cells`. An average divides that sum by the window's divisor, and a window whose
divisor is zero, which gives NaN, is rejected. -/
def poolTransfer : RangeTransfer α := fun context id node =>
  match node with
  | .op ⟨_, _, @Op.pool s op window ceilMode _⟩ #[r] => do
      let input <- parentRange context.ranges r
      let countIncludePad := match op with
        | .avg countIncludePad => countIncludePad
        | _ => false
      let windows := poolWindows s window ceilMode countIncludePad
      match op with
      | .max | .min =>
          if windows.any (·.1 == 0) then
            pure (.hullZero r.node, Binary.Interval.hull input zeroRange)
          else
            pure (.preserve r.node, input)
      | .sum =>
          let cells := windows.map (·.1)
          pure (.windowSums r.node cells, windowHull cells (sumLeftRange · input))
      | .avg _ => do
          if windows.any (·.2 == 0) then
            throw s!"numerical certificate: node {id} has an average pooling window with no cell \
              to divide by"
          pure (.windowMeans r.node windows,
            windowHull windows fun (cells, divisor) =>
              divNatRange divisor (sumLeftRange cells input))
  | _ => throw (arityError "pooling" id node "one input")

/-- Reciprocal transfer, which rejects an input range that contains zero. -/
def reciprocalTransfer : RangeTransfer α := fun context id node =>
  match node with
  | .op _ #[r] => do
      let enclosure <- parentRange context.ranges r
      if (Binary.Interval.containsZero enclosure) then
        throw s!"numerical certificate: node {id} reciprocal range contains zero"
      pure (.inv r.node, Binary.Interval.inv enclosure)
  | _ => throw (arityError "reciprocal" id node "one input")

/-- Sum (`Op.reduce .sum`) and mean (`Op.mean`) transfer in the left fold over any dimensions: each
output entry folds the entries of its fiber, whose count is the product of the extents of the listed
dimensions. The mean of an empty fiber is the point `+0` (`meanLeftRange`), as `Tensor.mean` gives;
an average pool over an empty window divides by zero instead, and `poolTransfer` rejects it. -/
def reductionTransfer (mean : Bool) : RangeTransfer α := fun context id node => do
  let (r, count) <- match node, mean with
    | .op ⟨_, _, @Op.reduce s .sum dims _ _ .leftFold⟩ #[r], false =>
        pure (r, (s.selectAxes dims).size)
    | .op ⟨_, _, @Op.mean s dims _ .leftFold⟩ #[r], true => pure (r, (s.selectAxes dims).size)
    | _, _ => throw s!"numerical certificate: node {id} is not a fixed-left reduction"
  let input <- parentRange context.ranges r
  if mean then
    pure (.meanLeft r.node count, meanLeftRange count input)
  else
    pure (.sumLeft r.node count, sumLeftRange count input)

/-- Matrix multiplication transfer in the left fold, using the selected fixed-left accumulation
schedule over the operator's inner extent. -/
def matmulTransfer : RangeTransfer α := fun context id node =>
  match node with
  | .op ⟨_, _, @Op.matmul _ _ _ _ n _ _ _ _ _ _ _ .leftFold⟩ #[left, right] => do
      let a <- parentRange context.ranges left
      let b <- parentRange context.ranges right
      let product := Binary.Interval.mul a b
      pure (.matmulLeft left.node right.node n, sumLeftRange n product)
  | _ => throw (arityError "matrix multiplication" id node "two inputs")

/-- Grouped contractions in the left fold, under the reference's checked fixed-left-or-exact policy
(`fixedOrExact .leftFold`, which `rangeTransfer?` requires). -/
def scaledMatmulTransfer : RangeTransfer α := fun context id node =>
  match node with
  | .op ⟨_, _, @Op.scaledMatmul _ _ _ _ n _ _ _ _ _ _ _ .leftFold⟩ #[left, right, scale] => do
      let a ← parentRange context.ranges left
      let b ← parentRange context.ranges right
      let c ← parentRange context.ranges scale
      let some enclosure := scaledContractionRange? n a b c
        | throw s!"numerical certificate: node {id}: no finite scaled contraction enclosure"
      pure (.scaledMatmul left.node right.node scale.node n, enclosure)
  | _ => throw (arityError "scaled matrix contraction" id node "three inputs")

/-- Squared-error transfer: at the mean the range of both schedules of `Tensor.mseLoss`
(`mseMeanRange`), at the sum the left-fold sum of the squares (`squareRange`), and the point `+0`
for an empty input. -/
def mseLossTransfer : RangeTransfer α := fun context id node =>
  match node with
  | .op ⟨_, _, @Op.mseLoss s reduction⟩ #[prediction, target] => do
      let y <- parentRange context.ranges prediction
      let t <- parentRange context.ranges target
      let residual := Binary.Interval.sub y t
      let count := s.size
      let enclosure :=
        if count = 0 then zeroRange
        else match reduction with
          | .mean => mseMeanRange count residual
          | .sum => sumLeftRange count (squareRange residual)
      pure (.mseLeft prediction.node target.node count reduction, enclosure)
  | _ => throw (arityError "squared error" id node "two inputs")

/-- LayerNorm transfer (`Op.layerNorm`) over its `normalizedSize` normalized entries, with weight,
bias and epsilon inputs, by the steps of `normalizedEntry` in the left fold. Each entry less the
mean of its fiber is divided by `scale`, the larger of the largest centered magnitude and
`sqrt |epsilon|`, then by the root of the variance of the scaled fiber, recentered, plus
`epsilon / scale / scale`, times the weight, plus the bias. In the format and over `ℝ`, each step's
value lies in the step's outward-rounded range, and a scaled entry lies in `[-1, 1]` as well, since
`scale` is at least the magnitude of every centered entry (`meetSignedUnit`). The transfer rejects
a node whose centered range is not finite, where the operator may take its fallback on the fiber
divided by a power of two (`Context.orFinite`), and one whose scale or denominator may be zero or
whose stabilized variance may be negative. A finite range, which the range trace requires
(`buildRangeTrace`), encloses the computation, which is then finite, so the operator does not take
the fallback. -/
def layerNormTransfer : RangeTransfer α := fun context id node =>
  match node with
  | .op ⟨_, _, @Op.layerNorm _ normalizedSize _ _ _ _ _ _⟩
      #[parent, weight, bias, epsilon] => do
      let input <- parentRange context.ranges parent
      let gamma <- parentRange context.ranges weight
      let beta <- parentRange context.ranges bias
      let eps <- parentRange context.ranges epsilon
      let centered := Binary.Interval.sub input (meanLeftRange normalizedSize input)
      unless Binary.isFinite centered.lo && Binary.isFinite centered.hi do
        throw s!"numerical certificate: node {id} layer_norm centered range is not finite"
      let scale := maximumRange (Binary.Interval.abs centered)
        (Binary.Interval.sqrt (Binary.Interval.abs eps))
      if Binary.Interval.containsZero scale then
        throw s!"numerical certificate: node {id} layer_norm scale may be zero"
      let scaled := meetSignedUnit (Binary.Interval.div centered scale)
      let deviation := Binary.Interval.sub scaled (meanLeftRange normalizedSize scaled)
      let variance := meanLeftRange normalizedSize (squareRange deviation)
      let stabilized := Binary.Interval.add variance
        (Binary.Interval.div (Binary.Interval.div eps scale) scale)
      unless isNonnegativeEndpoint stabilized.lo && isNonnegativeEndpoint stabilized.hi do
        throw s!"numerical certificate: node {id} layer_norm variance range became negative"
      let denominator := Binary.Interval.sqrt stabilized
      if Binary.Interval.containsZero denominator then
        throw s!"numerical certificate: node {id} layer_norm denominator may be zero"
      pure (.layerNormLeft parent.node weight.node bias.node epsilon.node normalizedSize,
        Binary.Interval.add (Binary.Interval.mul (Binary.Interval.div scaled denominator) gamma)
          beta)
  | _ => throw (arityError "layer normalization" id node "four inputs")

/-- Softmax transfer: exact-real outputs lie in the unit interval along every axis
(`softmax_tensorEnclosed`). Along an empty axis the output has no entry. -/
def softmaxTransfer : RangeTransfer α := fun context id node =>
  match node with
  | .op ⟨_, _, .softmax dim⟩ #[r] => do
      let _ <- parentNodeRange context.ranges r
      pure (.softmaxUnit r.node dim.val, unitInterval)
  | _ => throw (arityError "softmax" id node "one input")

/-- ReLU interval transfer. -/
def reluTransfer : RangeTransfer α := fun context id node =>
  match node with
  | .op _ #[r] => do
      let input <- parentRange context.ranges r
      pure (.relu r.node, (Binary.Interval.relu input))
  | _ => throw (arityError "ReLU" id node "one input")

/-- Real SiLU lies between its input and zero. IEEE replay still checks each rounded result. -/
def siluTransfer : RangeTransfer α := fun context id node =>
  match node with
  | .op _ #[r] => do
      let input ← parentRange context.ranges r
      pure (.hullZero r.node, Binary.Interval.hull input zeroRange)
  | _ => throw (arityError "SiLU" id node "one input")

/-- Absolute-value interval transfer. -/
def absTransfer : RangeTransfer α := fun context id node =>
  match node with
  | .op _ #[r] => do
      let input <- parentRange context.ranges r
      pure (.abs r.node, (Binary.Interval.abs input))
  | _ => throw (arityError "absolute value" id node "one input")

/-- Square-root transfer with a checked nonnegative domain. -/
def sqrtTransfer : RangeTransfer α := fun context id node =>
  match node with
  | .op _ #[r] => do
      let input <- parentRange context.ranges r
      if isNonnegativeEndpoint input.lo && isNonnegativeEndpoint input.hi then
        pure (.sqrtNonnegative r.node, (Binary.Interval.sqrt input))
      else
        throw s!"numerical certificate: node {id} square-root range contains negative values"
  | _ => throw (arityError "square root" id node "one input")

/-- Transfer of a bounded transcendental operation: its codomain enclosure. -/
def boundedUnaryTransfer (op : String) (rule : Nat -> RangeRule)
    (enclosure : Interval Value) : RangeTransfer α := fun _ id node =>
  match node with
  | .op _ #[r] => pure (rule r.node, enclosure)
  | _ => throw (arityError op id node "one input")

/-- The range transfer of a supported operator with what it requires of a node. -/
structure TransferEntry where
  /-- The transfer that computes the node's range, in every format. -/
  transfer : ∀ {α : Type} {format : FloatFormat} {storage : Configured.StoragePlan format}
    {code : Type} [ConfiguredCarrier α format storage code]
    [ExecFloat.ModelCodec storage (Model format) code], RangeTransfer α
  /-- The reduction policy the node's kernel must declare (`policyGuard`), for a transfer of a
  reduction in one order, or `none`. -/
  reduction : Option ReductionPolicy := none
  /-- Whether the node's range is a certificate assumption (`sourceTransfer`). -/
  source : Bool := false

/-- The range transfer of a node, read off its constructor of `TorchLean.Op` with its reduction
and order: the source transfer for a graph input, a constant and the random draws `rand` and
`bernoulli`, one transfer per supported operator, grouped by operation semantics and never by
architecture, and `none` for an operator without one. A sum or mean in an order other than the
left fold, a product reduction and other operators have none. Coverage, source ownership,
the policy guard and propagation all read this one registry. -/
def rangeTransfer? : Node → Option TransferEntry
  | .input .. | .const _ => some { transfer := sourceTransfer, source := true }
  | .op ⟨_, _, .rand _⟩ _ | .op ⟨_, _, .bernoulli _⟩ _ =>
      some { transfer := sourceTransfer, source := true }
  | .op ⟨_, _, .detach ..⟩ _ => some { transfer := preserveTransfer "detach" }
  | .op ⟨_, _, .permute ..⟩ _ => some { transfer := preserveTransfer "permute" }
  | .op ⟨_, _, .broadcast ..⟩ _ => some { transfer := preserveTransfer "broadcast" }
  | .op ⟨_, _, .reshape ..⟩ _ => some { transfer := preserveTransfer "reshape" }
  | .op ⟨_, _, .slice ..⟩ _ => some { transfer := preserveTransfer "slice" }
  | .op ⟨_, _, .pool .max ..⟩ _ | .op ⟨_, _, .pool .min ..⟩ _ => some { transfer := poolTransfer }
  | .op ⟨_, _, .pool .sum (order := .leftFold) ..⟩ _
  | .op ⟨_, _, .pool (.avg _) (order := .leftFold) ..⟩ _ =>
      some { transfer := poolTransfer, reduction := some (.fixed .leftFold) }
  | .op ⟨_, _, .add ..⟩ _ => some { transfer := binaryTransfer "add" .add Binary.Interval.add }
  | .op ⟨_, _, .sub ..⟩ _ => some { transfer := binaryTransfer "sub" .sub Binary.Interval.sub }
  | .op ⟨_, _, .mul ..⟩ _ => some { transfer := binaryTransfer "mul" .mul Binary.Interval.mul }
  | .op ⟨_, _, .reciprocal ..⟩ _ => some { transfer := reciprocalTransfer }
  | .op ⟨_, _, .maximum ..⟩ _ => some { transfer := hullTransfer "maximum" }
  | .op ⟨_, _, .minimum ..⟩ _ => some { transfer := hullTransfer "minimum" }
  | .op ⟨_, _, .cat ..⟩ _ => some { transfer := hullTransfer "cat" }
  | .op ⟨_, _, .reduce .sum (order := .leftFold) ..⟩ _ =>
      some { transfer := reductionTransfer false, reduction := some (.fixed .leftFold) }
  -- A maximum or minimum of a nonempty fiber is one of its entries, in every order.
  | .op ⟨_, _, .reduce .max ..⟩ _ | .op ⟨_, _, .reduce .min ..⟩ _ =>
      some { transfer := preserveTransfer "reduce" }
  | .op ⟨_, _, .mean (order := .leftFold) ..⟩ _ =>
      some { transfer := reductionTransfer true, reduction := some (.fixed .leftFold) }
  | .op ⟨_, _, .matmul (order := .leftFold) ..⟩ _ =>
      some { transfer := matmulTransfer, reduction := some (.fixed .leftFold) }
  | .op ⟨_, _, .scaledMatmul (order := .leftFold) ..⟩ _ =>
      some { transfer := scaledMatmulTransfer, reduction := some (.fixedOrExact .leftFold) }
  | .op ⟨_, _, .mseLoss ..⟩ _ =>
      some { transfer := mseLossTransfer, reduction := some (.fixed .leftFold) }
  | .op ⟨_, _, .layerNorm ..⟩ _ =>
      some { transfer := layerNormTransfer, reduction := some (.fixed .leftFold) }
  | .op ⟨_, _, .softmax ..⟩ _ => some { transfer := softmaxTransfer }
  | .op ⟨_, _, .relu ..⟩ _ => some { transfer := reluTransfer }
  | .op ⟨_, _, .silu ..⟩ _ => some { transfer := siluTransfer }
  | .op ⟨_, _, .abs ..⟩ _ => some { transfer := absTransfer }
  | .op ⟨_, _, .sqrt ..⟩ _ => some { transfer := sqrtTransfer }
  | .op ⟨_, _, .sigmoid ..⟩ _ =>
      some { transfer := boundedUnaryTransfer "sigmoid" .unitBound unitInterval }
  | .op ⟨_, _, .tanh ..⟩ _ =>
      some { transfer := boundedUnaryTransfer "tanh" .signedUnitBound signedUnitInterval }
  | .op ⟨_, _, .sin ..⟩ _ =>
      some { transfer := boundedUnaryTransfer "sin" .signedUnitBound signedUnitInterval }
  | .op ⟨_, _, .cos ..⟩ _ =>
      some { transfer := boundedUnaryTransfer "cos" .signedUnitBound signedUnitInterval }
  | .op _ _ => none

/-- One graph node that no range transfer covers: its operator has none, or its output is not one
tensor of scalars (`scalarOutputShape?`). -/
structure MissingTransfer where
  /-- The id of the node in the graph. -/
  nodeId : Nat
  /-- The tag of the node's operator. -/
  operation : String
  deriving Repr

/-- Architecture-independent coverage report of a graph of registered operators. -/
structure CoverageReport where
  /-- The number of nodes in the graph. -/
  nodeCount : Nat
  /-- The number of nodes that a range transfer covers. -/
  coveredCount : Nat
  /-- The nodes that no range transfer covers. -/
  missing : Array MissingTransfer
  deriving Repr

/-- The shape of the one output of `node` when that output is a tensor of scalars, the only output
a range row encloses, and `none` otherwise. -/
def scalarOutputShape? (node : Node) : Option Shape :=
  match node.outs with
  | [p] => if p.kind.isScalar then some p.shape else none
  | _ => none

/-- Inspect range-transfer coverage without attempting interval propagation or reading a value: a
node is covered when its operator has a range transfer (`rangeTransfer?`) and its output is one
tensor of scalars (`scalarOutputShape?`). -/
def coverage (graph : Graph) : CoverageReport :=
  let missing := graph.nodes.zipIdx.filterMap fun (node, id) =>
    if (rangeTransfer? node).isSome && (scalarOutputShape? node).isSome then none
    else some { nodeId := id, operation := node.tag }
  { nodeCount := graph.nodes.size
    coveredCount := graph.nodes.size - missing.size
    missing }

/-- Reject a graph before propagation when a range transfer does not cover a node (`coverage`). -/
def requireCoverage (graph : Graph) : Except String CoverageReport := do
  let report := coverage graph
  if report.missing.isEmpty then
    pure report
  else
    throw (s!"numerical certificate: no range transfer covers graph nodes " ++
      s!"{repr report.missing}")

/-- Compute the range of node `node` at id `id` with the range transfer of its operator, after
`policyGuard` for a transfer that requires a reduction policy (`TransferEntry.reduction`). -/
def deriveNodeRange (context : RangeContext α) (id : Nat) (node : Node) :
    Except String (RangeTransferResult format storage code) :=
  match rangeTransfer? node with
  | none => throw s!"numerical certificate: node {id} ({node.tag}) has no range transfer"
  | some entry =>
      match entry.reduction with
      | some required =>
          policyGuard context.kernels id node required >>= fun _ =>
            entry.transfer context id node
      | none => entry.transfer context id node

/-- Check the source assumptions of `graph` once and index them by node id: each interval is finite
and ordered, and each names a distinct node whose range is a certificate assumption
(`TransferEntry.source`).

Unused assumptions do not make interval propagation unsound, but they make artifacts ambiguous:
an exporter may have attached a valid range to the wrong node id without noticing. Requiring every
row to be consumed gives source arrays one canonical interpretation and catches that error before
range propagation begins.
-/
def checkSources (graph : Graph) (sources : Array (SourceRange α)) :
    Except String (Array (Option (CheckedSourceRange α))) := do
  let mut index : Array (Option (CheckedSourceRange α)) := Array.replicate graph.nodes.size none
  for source in sources do
    let some node := graph.nodes[source.nodeId]?
      | throw s!"numerical certificate: source range names missing node {source.nodeId}"
    unless (rangeTransfer? node).any (·.source) do
      throw (s!"numerical certificate: node {source.nodeId} ({node.tag}) does not " ++
        "consume a source range")
    if (index[source.nodeId]?).join.isSome then
      throw s!"numerical certificate: duplicate source range for node {source.nodeId}"
    if h : Binary.Interval.Valid source.enclosure then
      index := index.set! source.nodeId (some { source with valid := h })
    else
      throw (s!"numerical certificate: source range for node {source.nodeId} is not finite " ++
        "and ordered")
  pure index

/-- Construct and validate the canonical range trace: the graph's structural check, range-transfer
coverage and the kernel of each node (`kernelIndex`), then one row per node, at the shape of its
one tensor of scalars. -/
def buildRangeTrace (graph : Graph) (sources : Array (Option (CheckedSourceRange α)))
    (plan : AcceptedGraphKernelPlan) :
    Except String (Array (CheckedNodeRange α)) := do
  graph.check
  let _ <- requireCoverage graph
  let kernels <- kernelIndex plan graph.nodes.size
  let mut ranges : Array (CheckedNodeRange α) := #[]
  for (node, id) in graph.nodes.zipIdx do
    let some outShape := scalarOutputShape? node
      | throw s!"numerical certificate: node {id} ({node.tag}) has no single output of scalars"
    let (rule, enclosure) <- deriveNodeRange { sources, kernels, ranges } id node
    if h : Binary.Interval.Valid enclosure then
      ranges := ranges.push
        { nodeId := id
          outShape
          rule
          enclosure
          valid := h }
    else
      throw (s!"numerical certificate: node {id} ({node.tag}) produced a " ++
        "non-finite or unordered enclosure")
  pure ranges

/-- Erase validity proofs from a checked trace. -/
def eraseRangeTrace (ranges : Array (CheckedNodeRange α)) : Array (NodeRange α) :=
  ranges.map (fun range => range.toNodeRange)

/-- Compare a canonical checked trace with untrusted raw rows. -/
def isSameRangeTrace (checked : Array (CheckedNodeRange α)) (raw : Array (NodeRange α)) : Bool :=
  checked.size == raw.size &&
    (List.finRange checked.size).all (fun i =>
      match checked[i]?, raw[i]? with
      | some expected, some claimed => isSameNodeRange expected claimed
      | _, _ => false)

/-- A checked trace matches its erasure (`eraseRangeTrace`), so a certificate generated from a
trace passes the trace comparison of `check`. -/
theorem isSameRangeTrace_eraseRangeTrace (ranges : Array (CheckedNodeRange α)) :
    isSameRangeTrace ranges (eraseRangeTrace ranges) = true := by
  simp [isSameRangeTrace, eraseRangeTrace, isSameNodeRange, isBitwiseEqualInterval]

end NumericalCertificate
end TorchLean
