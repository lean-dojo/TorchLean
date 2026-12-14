/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.PyTorch.Export
public import TorchLean.NN.IR.Eval
public import TorchLean.NN.IR.Lowered

/-!
# PyTorch code generation

Operator graph to PyTorch code generation.

`emit imported` writes a standalone PyTorch `nn.Module` for the operator graph of a lowered graph
(`TorchLean.IR.LoweredGraph Float`, which `TorchLean.IR.lowerForward` returns). Its constants, read
from the payload, become parameters and buffers, and each node becomes a few lines of `forward`.
The argument `x{k}` of `forward` is graph input `k`, and its result is the graph's outputs in
order, a tuple unless there is exactly one. An output listed twice is returned twice.

The emitter is an extraction layer for round-trip examples, which run or train the module in
Python and may import its weights back into Lean. The graph's evaluation, `TorchLean.IR.Graph.eval`,
is the reference semantics. The emitted Python lies outside the proof boundary: the agreements with
`Graph.eval` described below are properties of the code generator as written, not theorems.

## Nodes and operands

Output `k` of node `i` is the Python local `v{i}`, or `v{i}_{k}` for `k > 0`. An operand at a frozen
or detached port is emitted as that local's `.detach()`, so autograd sends no gradient along that
edge, as the operator's pullback does. This holds also where the same output feeds a value port of
the node: running statistics or an epsilon computed from the input, or a distillation teacher that
is the student itself. An operator node is one row of `opLines`, keyed on its `TorchLean.Op`
constructor: either one call of a PyTorch function on its inputs in port order with its attributes
as keywords, or the operator's own formula (the stable sigmoid, SiLU and softplus, both GELU
formulas, `mulDiv` and its tangent, layouts, normalizations, masked softmax, selections).

SiLU and GELU take their formulas at the infinities too, as the operators do: `+∞` at `+∞` and a NaN
at `-∞`. Autograd's slope there is a NaN, as the operators' pullbacks give, except for the tanh
GELU, whose pullback (`Activation.geluTanhDeriv`) drops the second term where the squared reciprocal
cosh is zero and gives `1` at `+∞` and `+0` at `-∞`. Softplus at `beta = 0` takes its value from a
detached formula, so its slope there is the operator's `0`. At an infinite `beta` its slope is a
NaN, where the operator's is the sigmoid of `x * beta`. Autograd divides the cotangent `g` by `beta`
first, so the gradient is infinite where that quotient overflows: in binary64 at `x = 0`,
`beta = 1/2` and `g = 2^1023` it is `+∞` and the operator's pullback is `2^1022`, and at `x = 1`
and `g = 1` it is infinite at every `0 < |beta| ≤ 2^-1024`. Boolean outputs stay Boolean and index
outputs are `torch.long` tensors, as PyTorch returns them.

## Parameters and buffers

A constant that `forward` reads as a tensor, or that is an output, becomes an attribute. A constant
that reads slot `k` of the model's state (`LoweredGraph.state`) is `state_{k}`, set once however
often the slot is read, so that every read sees one tensor: an `nn.Parameter` when the slot is
trainable and a buffer otherwise. Every other constant `i` is the buffer `const_{i}`. So a graph
without state reads, such as one built or imported without a model, has no parameters and the
training script takes no step; nor does it where the loss has no path to a parameter. A
normalization's epsilon that is a constant is written as a literal, unless the constant has an
attribute: an epsilon that reads a slot is `state_{k}`, so loading the state changes it.

## Departures from the plain PyTorch calls

The extrema `maximum`, `minimum`, `amax` and `amin` keep PyTorch's value and gradient, and give a
zero result the sign that IEEE 754-2019 prescribes, since PyTorch returns either zero at a tie of
`-0` and `+0`. `fmax` and `fmin` select the operand chosen by `Context.isFmaxFirst` and
`Context.isFminFirst`, so the gradient goes to it as the pullbacks send it, where `torch.fmax` and
`torch.fmin` send it to the first operand at a tie of opposite zeros. `relu` adds `+0`, so it
returns `+0` at `-0` as `Activation.relu` does. `clamp` at `.interior` and `.closed` uses
`torch.where` to select the operand to which the operator's pullback at its `ties` sends the seed:
the clamp up to the sign of a zero, with a zero result of IEEE 754's sign. So at a finite seed its
gradient is the operator's, whereas PyTorch's own `torch.clamp` follows the rule of its version at
a tie (`Tensor.ClampTies`): 2.13 sends the seed to neither bound at `x < lo = hi`, and 2.14 splits
an ordinary tie with a tensor bound in halves. `clamp` at `.split` is that `torch.clamp` at tensor
bounds, a frozen bound a 0-d tensor, with a zero result of IEEE 754's sign: its gradient is the
operator's on PyTorch 2.14 and later only. At an infinite or NaN seed the pullback's `0 * g` sends
a NaN to the operands it does not select, where `torch.where` and `torch.clamp` send them `0`: at
`x = 1/2` between `lo = 0` and `hi = 1` with the seed `∞`, both bounds receive a NaN in Lean and
`0` in PyTorch.

A product over axes multiplies each fiber's entries in row-major order, one Python loop step per
entry, because `torch.prod` regroups them and a regrouped partial product can overflow where
`Graph.eval`'s left fold doesn't. A mean over an empty fiber is the sum `+0`, as `Tensor.mean`
divides an empty fiber's sum by one, while `torch.mean` returns a NaN there. The mean squared error
of empty inputs is the sum `+0` too, where `mse_loss` returns a NaN. `topk` is the first `k`
entries of the stable sort, as `torch.topk` doesn't keep the index order of ties. A flip lists each
of its axes once, since `Tensor.flip` reverses an axis listed twice only once and `torch.flip`
rejects a repeated axis. A random node reads the buffer `draws_{i}`, which holds the draws of the
exported key (`Random.uniform` at the node's shape, exact in binary64 and rounded once into the
module's dtype). A Bernoulli mask compares its keep probability with them as `Random.keepBit` does.
A broadcast iota reads the buffer `iota_{i}`, which holds its indices, so they follow the module to
its device without an input. A truncating division is the floor of the exact quotient `|a| / |b|`
with the sign of `a / b`, as the operator computes it, since `rounding_mode='trunc'` truncates the
rounded quotient: `10` at `(1, 0.1)`, where the operator returns `9`.

## Rows that use PyTorch's kernels

Only the rows for which `nativeRow?` returns `none` are written to compute `Graph.eval`'s value and
the operators' pullbacks. The other rows call PyTorch's kernels and use autograd's gradients,
`nativeRow?` returns the reason for each, and `emit` rejects their nodes unless `nativeKernels`
holds. Sums, means, matrix products, contractions, convolutions, pools, cumulative sums and
products, softmaxes, normalizations and the mean squared error are PyTorch's own, so their rounding
can differ from `Graph.eval`'s left folds. The functions of the C library, such as `exp`, `tanh`
and the special functions, are PyTorch's kernels, and autograd multiplies `g` by the rounded
`exp x` where `Op.exp`'s pullback rounds `exp x * g` once (`Context.expMul`). Autograd's gradient of
`torch.frexp` divides by the power of two of the exponent computed in binary32, which overflows or
underflows where `Op.frexp`'s pullback `ldexp 1 (-e)` does not. A reduction, mean, matrix product,
scaled matrix product, contraction, pool or cumulative sum, product, maximum or minimum in an order
other than the left fold (`Tensor.ReduceOrder`) is rejected at either setting, as PyTorch fixes no
order.

The gradients of these rows differ from the pullbacks at special values. At a NaN operand
`torch.maximum` and `torch.minimum` give the whole gradient to both operands, where the operators
give each half. At a NaN extremum `torch.amax` and `torch.amin` give every entry of the fiber a NaN
gradient, where the reductions split it among the NaN entries. At an infinite or NaN upstream
gradient they give a NaN gradient to the entries that don't equal the extremum, where the reductions
give them zero. Where `clamp` sends the input or a bound nothing, its pullback sends `0 * g`, a NaN
at an infinite or NaN seed `g`, and the emitted gradient is `0`. The gradient of a product over axes
is autograd's pass back through the loop. It multiplies the upstream gradient and the other entries
of the fiber in another grouping than the operator's pullback, so their rounding and overflow can
differ. A scaled product is the product, then the scale. When a product or partial sum of finite
inputs overflows or is subnormal, a product of nonzero factors rounds to zero or a nonzero term is
absorbed, `Graph.eval` rounds the exact coefficients once (`scaledProductsSlice`) and the emitted
product doesn't. The gradient of a pad's value is autograd's sum of the upstream gradient at the
padding entries, in its own order. The emitted gradient of `abs` is torch's `grad * x.sgn()`, which
at seed `1` is `+0` at `-0` and at a NaN, where the operator's pullback sends `-0` and a NaN. Below
zero and at a NaN the gradient of `torch.relu` is `+0` and `g`, where the operator sends `0 * g`,
which is `-0` at a negative `g` and a NaN at an infinite one. An adding scatter is `index_put` with
`accumulate=True`, which adds the updates in an unspecified order. Without the base it adds them to
zeros written at the targets first. The mean squared error adds in PyTorch's order but branches as
`Tensor.mseLoss` does: at the mean it is the sum of the squared differences (`mse_loss` with
`reduction='sum'`) divided by `meanDenominator`, or, when every difference `d` is finite and the sum
overflows, the sum of the terms `d * (d / n)` over the `n` entries. At the binary64 differences
`[2e154, 0, 0, 0]` that is `1e308`, where `mse_loss` returns `+∞`.

A replacing scatter writes only the last update that lands on each entry, in row-major order of
the index tensor, and only that update receives the gradient, as in `Op.scatter`. `index_put` with
`accumulate=False` would leave the written value of a repeated entry unspecified and send the
gradient to every update landing there.

## The multiply-divide operators

`mulDiv` and `mulDivTangent` are the `torch.autograd.Function`s of `mulDivPrelude`, which the
module defines when its graph has them. `mulDiv` is the product of the factors that
`Numeric.mulDivFactors` selects, in checked arithmetic, and where the quotient or the product loses
range it rounds the exact `a b / c` once to the dtype, as the operator does: with `M` the largest
finite value of binary64 it is `M` at `(M, 3, 3)`, where `M / 3 * 3` is `+∞`. `mulDivTangent` sums
its three terms in checked arithmetic and, where the sum loses range, rounds the exact tangent of
its six operands once to the dtype, as the operator does: with `A = 2^1023` it is `A` at
`(A, 1, 1, A, 1, 1)`, where the sum of the terms is `+∞`. Their gradients are the operators'
pullbacks, formed by the same functions, so a second backward is the operators' too: at
`a = b = c = 2^600` and the cotangent `2^600` the pullback of `mulDiv` to `b` is `2^600`, where
autograd's pass back through the product `a * (b / c)` returns `+∞`. Their JVPs are the operators'
JVPs, `mulDivTangent` and `Context.mulDivTangentJVP`, and the `torch.func` transforms apply to
them. The pullback of `mulDivTangent` to its divisor, `Context.mulDivTangentBackwardDivisor`, and
that JVP are not operators. Their gradients and tangents are autograd's pass through their checked
expressions, which are evaluated at ones where the value is the rounded exact one, so that they
are zero there: at `a = b = 2^-300`, `c = g = 1`, `da = db = 0` and `dc = 2^1023` the pullback to
the divisor is `2^424` and its gradient to `a` is `0`, where a pass through `(dc + dc) * (a * b)`
would multiply the zero cotangent of the replaced value by `dc + dc = +∞` and give a NaN.
`Op.mulDivJet`, the operator of that JVP in tangent graphs built with `(jets := true)`
(`mulDivJet 2`) and of the mixed derivatives of higher order, has no translation; the tangent
graphs that `Graph.tangent` builds by default have no `mulDivJet` node.

## Errors

Emission fails with an `Except String` message in the following cases. The graph fails
`Graph.check`, which every `LoweredGraph` is checked against here, since its fields are not checked
when it is built. A constant node's payload is missing or does not read at the node's port
(`Port.read`). `forward` reads an integer constant. The state reads list a node twice or a node
that is not a constant, read one slot as two tensors or with two trainabilities, or make a Boolean
or index constant trainable. With `includeTrainingSkeleton`, the training script would not run: the
graph does not have exactly one output at a floating-point port, or lacks an input at a
floating-point port for some argument of `forward`. Input nodes read one argument at ports that no
one tensor fits, where `Graph.eval` fails too. The class name is one the module uses for
something else, which the class would shadow: `_MulDiv`, which it defines, or `super`, which it
calls.

The emitter also rejects `custom`, a convolution, pooling or scatter outside the translated forms,
and every operator without a row, with a message that names the node and the codec tag. It rejects
forms that PyTorch rejects or evaluates differently: a convolution without input or output channels
or without a window position along a spatial axis, a three-axis average pooling with an input
extent below the kernel's, a layer normalization over no axes or over an empty axis, a batch
normalization with batch statistics without an axis besides the channel axis or with an empty one,
a contraction whose einsum labels run past the 52 letters, and a concatenation of no inputs. The
labels are the letters `a` to `z` and `A` to `Z` by index: axis `i` of the left operand gets letter
`i`, an axis of the right operand in a contracted or batch pair gets its partner's letter, and the
free axes of the right operand take the letters from `r` on in their order, where `r` is the left
operand's rank. So the emitter rejects a contraction only when `r` and the number of free right
axes add up to more than 52: two rank-30 operands contracted over their first 25 axes have 35
labels and are written.

PyTorch's ONNX exporter and `torch.export` capture a PyTorch program as a graph for execution in
other runtimes. The emitter goes the other way and prints a graph as readable Python.
-/

public section

namespace TorchLean
namespace PyTorch

open TorchLean.Tensor
open IR

/-- Flatten a tensor and render it as a Python list literal (used for
  `torch.tensor([...]).reshape(...)`). -/
def flatListLiteral {s : Shape} (t : Tensor Float s) : String :=
  tensorLiteral (Tensor.reshape (α := Float) t [_] (Shape.size_vector _).symm)

/-- Options controlling emission: the class name, the dtype, the training skeleton and whether
PyTorch's kernels are written. -/
structure EmitOptions where
  /-- Class name to use in the emitted Python source. -/
  className : String := "ExportedIRModel"
  /-- Python expression for the dtype of the emitted tensors, by default `torch.float64`, the
  binary64 format of the payload's `Float`. -/
  dtypeExpr : String := "torch.float64"
  /-- If true, append a training skeleton: an optimizer helper, a training step and a `__main__`
    block that runs one step on random inputs. -/
  includeTrainingSkeleton : Bool := true
  /-- If true, write the rows for which `nativeRow?` returns a reason with PyTorch's kernels and
    autograd's gradients, which can differ from `Graph.eval` and the operators' pullbacks. If
    false, a node of such a row is rejected. -/
  nativeKernels : Bool := false
  deriving Repr

/-- Emit a `torch.tensor([...]).reshape(...)` expression from a flat Python list literal and a
`Shape`. -/
def tensorExpr (flatList : String) (shape : Shape) (dtypeVar : String := "dtype") : String :=
  s!"torch.tensor({flatList}, dtype={dtypeVar}).reshape({shapeLiteral shape})"

/-- The Python local of output `r`: `v{node}`, or `v{node}_{out}` for a later output. -/
def localName (r : Ref) : String :=
  if r.out = 0 then s!"v{r.node}" else s!"v{r.node}_{r.out}"

/-- Python expressions as a tuple: `()` for none, as `(,)` is not Python. -/
private def tuple (xs : List String) : String :=
  if xs.isEmpty then "()" else s!"({", ".intercalate xs},)"

/-- The `__init__` expression of a constant, with its entries when it has a value, frozen or
detached port. An integer constant is rejected. -/
private def constExpr : ErasedValue Float → Except String (String × Option (Array Float))
  | ⟨⟨.value, s⟩, t⟩ => pure (tensorExpr (flatListLiteral t) s, some (Tensor.to t (Array Float)))
  | ⟨⟨.frozen, s⟩, t⟩ => pure (tensorExpr (flatListLiteral t) s, some (Tensor.to t (Array Float)))
  | ⟨⟨.detached, s⟩, t⟩ => pure (tensorExpr (flatListLiteral t) s, some (Tensor.to t (Array Float)))
  | ⟨⟨.bool, s⟩, t⟩ =>
      let entries := (Tensor.to t (Array Bool)).map boolLiteral
      pure (s!"torch.tensor([{", ".intercalate entries.toList}], dtype=torch.bool)" ++
        s!".reshape({shapeLiteral s})", none)
  | ⟨⟨.index bounds, s⟩, t⟩ =>
      let entries := (Tensor.to t (Array (Port.IndexTuple bounds))).flatMap fun i =>
        (Port.IndexTuple.components bounds i).toArray
      let listed := ", ".intercalate (entries.toList.map toString)
      pure (s!"torch.tensor([{listed}], dtype=torch.long)" ++
        s!".reshape({shapeLiteral (Port.irShape ⟨.index bounds, s⟩)})", none)
  | ⟨⟨.integer _ _, _⟩, _⟩ => throw "IR→PyTorch: an integer constant has no export"

/-- The Python literal of a scalar constant at a value or frozen port. -/
private def scalarLiteral? : ErasedValue Float → Option String
  | ⟨⟨.value, .scalar⟩, t⟩ => some (floatLiteral (item t))
  | ⟨⟨.frozen, .scalar⟩, t⟩ => some (floatLiteral (item t))
  | _ => none

/-- Whether an operator reads its input `k` as an epsilon, written as a literal when it is a
constant without an attribute: input `3` of a layer normalization or of a batch normalization with
batch statistics and input `5` of a running batch normalization. -/
private def literalInput : Operator → Nat → Bool
  | ⟨_, _, .layerNorm ..⟩, k => k == 3
  | ⟨_, _, .batchNorm _⟩, k => k == 3
  | ⟨_, _, .batchNormRunning _⟩, k => k == 5
  | _, _ => false

/-- The nodes whose first output an operator node reads other than as an epsilon, and the nodes of
`stateNodes`, the constants that read the model's state, whose first output one reads as an
epsilon: a loaded state changes such an epsilon, so it is no literal. -/
private def tensorReads (g : Graph) (stateNodes : Std.HashSet Nat) : Std.HashSet Nat :=
  g.nodes.foldl (fun acc n => match n with
    | .op o refs => (List.range refs.size).foldl (fun acc k => match refs[k]? with
        | some r =>
            if r.out = 0 && (!literalInput o k || stateNodes.contains r.node) then
              acc.insert r.node
            else acc
        | none => acc) acc
    | _ => acc) {}

/-- The `__init__` line of the buffer `draws_{i}`: the draws `Random.uniform key` at the shape
`s` that `Graph.eval` makes for a random node of key `key`, in binary64. -/
private def bindings.drawsLine (i : Nat) (s : Shape) (key : UInt64) : String :=
  indent 4 <| s!"self.register_buffer(\"draws_{i}\", " ++
    s!"{tensorExpr (flatListLiteral (Random.uniform (α := Float) key (s := s))) s})"

/-- The `__init__` line of the buffer `iota_{i}`: the indices along axis `d` at the shape `s`, the
output of the broadcast iota node `i`. A buffer moves with the module, so `forward` places the
indices on the module's device without reading an input. -/
private def bindings.iotaLine (i : Nat) (s : Shape) (d : Fin s.rank) : String :=
  let view := (List.finRange s.rank).map fun a => if a = d then toString (s.extent d) else "1"
  indent 4 <| s!"self.register_buffer(\"iota_{i}\", torch.arange({s.extent d})" ++
    s!".reshape(({", ".intercalate view},)).expand({shapeLiteral s}).contiguous())"

/-- The attribute that `forward` reads each bound constant from, and the `__init__` lines that set
them. A constant read at an input other than an epsilon, read as an epsilon where it reads a slot
of `state`, or an output, is bound: a read of slot `k` of `state` to `state_{k}`, set at the slot's
first bound read, an `nn.Parameter` when the slot is trainable and a buffer otherwise, and every
other constant `i` to the buffer `const_{i}`. The draws of each random node are the buffer
`draws_{i}` (`bindings.drawsLine`) and the indices of each broadcast iota the buffer `iota_{i}`
(`bindings.iotaLine`). Errors: a state read of no constant node or of a node read before, and a
slot whose reads differ in their tensor or trainability or that is trainable at a Boolean or index
port. -/
private def bindings (g : Graph) (P : Payload Float) (state : Array StateRead) :
    Except String (Std.HashMap Nat String × Array String) := do
  let reads := tensorReads g (state.foldl (fun acc read => acc.insert read.node) {})
  let mut slots : Std.HashMap Nat StateRead := {}
  for read in state do
    unless (g.nodes[read.node]?.any fun | .const _ => true | _ => false) &&
        !slots.contains read.node do
      throw s!"IR→PyTorch: the state reads list node {read.node} twice or as no constant"
    slots := slots.insert read.node read
  let mut bound : Std.HashMap Nat String := {}
  let mut written : Std.HashMap Nat (Bool × String) := {}
  let mut lines : Array String := #[]
  for i in [0:g.nodes.size] do
    match g.nodes[i]? with
    | some (.const _) =>
        if g.outputs.contains ⟨i, 0⟩ || reads.contains i then
          let some v := P.const? i | throw s!"IR→PyTorch: missing constant for node {i}"
          let (expr, entries?) ← constExpr v
          match slots[i]? with
          | none =>
              lines := lines.push (indent 4 s!"self.register_buffer(\"const_{i}\", {expr})")
              bound := bound.insert i s!"const_{i}"
          | some read =>
              let name := s!"state_{read.slot}"
              match written[read.slot]? with
              | some first =>
                  unless first == (read.trainable, expr) do
                    throw s!"IR→PyTorch: node {i} reads slot {read.slot} as another tensor or \
                      trainability than an earlier node"
              | none =>
                  if read.trainable && entries?.isNone then
                    throw s!"IR→PyTorch: node {i}: the trainable slot {read.slot} is no \
                      floating-point tensor"
                  lines := lines.push <| indent 4 <|
                    if read.trainable then s!"self.{name} = nn.Parameter({expr})"
                    else s!"self.register_buffer(\"{name}\", {expr})"
                  written := written.insert read.slot (read.trainable, expr)
              bound := bound.insert i name
    | some (.op ⟨_, _, .rand (s := s) key⟩ _) => lines := lines.push (bindings.drawsLine i s key)
    | some (.op ⟨_, _, .bernoulli (s := s) key⟩ _) =>
        lines := lines.push (bindings.drawsLine i s key)
    | some (.op ⟨_, _, .broadcastedIota s d⟩ _) => lines := lines.push (bindings.iotaLine i s d)
    | _ => pure ()
  pure (bound, lines)

/-- The index of axis `d` in a slice: `start:stop:step` for a sliced axis, `:` for another. -/
private def sliceEntry (dims : List Nat) (starts stops steps : List Nat) (d : Nat) : String :=
  match dims.idxOf? d with
  | some k => s!"{starts[k]?.getD 0}:{stops[k]?.getD 0}:{steps[k]?.getD 1}"
  | none => ":"

/-- The PyTorch function of pooling `op` over `r` trailing axes, if it has one. -/
private def poolFunction? : Tensor.PoolOp → Nat → Option (String × String)
  | .max, r => if 1 ≤ r ∧ r ≤ 3 then some (s!"max_pool{r}d", "") else none
  | .avg countPad, r =>
      if 1 ≤ r ∧ r ≤ 3 then some (s!"avg_pool{r}d", s!", count_include_pad={boolLiteral countPad}")
      else none
  | _, _ => none

/-- The PyTorch call of the derivative of orders `orders` of the special function `f` at the
arguments `xs`: `torch.special`'s function at orders all `0`, `torch.special.polygamma` for a
derivative of `digamma`, and otherwise why there is none (`lax.betainc` has no PyTorch function). -/
private def specialCall {n : Nat} (f : SpecialFn n) (orders : List Nat) (xs : List String) :
    Except String String :=
  match n, f, orders with
  | _, .betainc, _ => .error "betainc has no PyTorch translation"
  | _, .digamma, [k + 1] => .ok s!"torch.special.polygamma({k + 1}, {", ".intercalate xs})"
  | _, f, orders =>
      if orders.all (· == 0) then .ok s!"torch.special.{f.torchName}({", ".intercalate xs})"
      else .error s!"PyTorch has no function for the derivative of orders {orders} of \
        {f.torchName}"

/-- The matrix product of `a` and `b` as `Op.matmul` computes it, written with `torch.matmul`.
`torch.matmul` reads an operand as a vector only at rank one and broadcasts the batch prefixes to
their smallest common shape, where the operator reads an `lv` or `rv` operand with batch axes as a
batch of vectors and broadcasts to `batch`. When these differ, a vector operand becomes a one-row or
one-column matrix, the product is expanded to `batch` and the inserted axes are dropped. Otherwise
the result is the plain call. -/
private def matmulExpr (batchA batchB batch : Shape) (m p : Nat) (lv rv : Bool) (a b : String) :
    String :=
  -- Both prefixes broadcast to `batch`, so each extent is one or `batch`'s, and PyTorch's batch is
  -- the extent other than one at each axis after padding with leading ones.
  let r := max batchA.length batchB.length
  let pad (s : Shape) : Shape := List.replicate (r - s.length) 1 ++ s
  let common := List.zipWith (fun i j => if i = 1 then j else i) (pad batchA) (pad batchB)
  let wider := common != batch
  -- A left vector with batch axes against an unbatched right operand needs no view: there
  -- `torch.matmul` reads the left operand's leading axes as rows, and the result is the same.
  let leftBatched := lv && !batchA.isEmpty && !batchB.isEmpty
  let rightBatched := rv && !batchB.isEmpty
  if !wider && !leftBatched && !rightBatched then s!"torch.matmul({a}, {b})"
  else
    let a := if lv then s!"{a}.unsqueeze(-2)" else a
    let b := if rv then s!"{b}.unsqueeze(-1)" else b
    let product := s!"torch.matmul({a}, {b})"
    let product := if wider then s!"{product}.expand({shapeLiteral (batch ++ [m, p])})" else product
    if lv || rv then s!"{product}.reshape({shapeLiteral (Shape.matmulOut lv rv batch m p)})"
    else product

/-- Why the row of `o` may compute otherwise than `Graph.eval` and the operator's pullback, or
`none` for a row that computes both: a layout, a selection, a comparison, a random draw, a
correctly rounded `add`, `sub`, `mul` or `neg`, `fmax` and `fmin`, a sum, product, extremum
or mean over no axes, a replacing scatter, and `mulDiv` and `mulDivTangent`, whose
`torch.autograd.Function`s (`mulDivPrelude`) compute the operators and their pullbacks. The other
rows are PyTorch's kernels and autograd's gradients, and `emit` writes them only at
`nativeKernels := true`. -/
def nativeRow? : Operator → Option String
  | ⟨_, _, .reduce rop dims _ _⟩ =>
      if dims.isEmpty then none
      else some <| match rop with
        | .sum => "torch.sum adds in PyTorch's order, not the left fold"
        | .prod => "the gradient of the product is autograd's, grouped otherwise than the pullback"
        | .max | .min => "torch.amax and torch.amin give a NaN extremum and a nonfinite seed other \
            gradients than the reduction"
  | ⟨_, _, .mean dims _⟩ =>
      if dims.isEmpty then none else some "torch.mean adds in PyTorch's order, not the left fold"
  | ⟨_, _, .matmul ..⟩ | ⟨_, _, .linear⟩ | ⟨_, _, .contract ..⟩ =>
      some "PyTorch's matrix product adds in its own order, not the left fold"
  | ⟨_, _, .scaledMatmul ..⟩ =>
      some "PyTorch's matrix product adds in its own order and is not replayed where it leaves \
        the range or absorbs a product"
  | ⟨_, _, .mseLoss _⟩ => some "mse_loss adds in PyTorch's order and its gradient is autograd's"
  | ⟨_, _, .maximum⟩ | ⟨_, _, .minimum⟩ =>
      some "at a NaN operand torch gives both operands the whole gradient, where each gets half"
  | ⟨_, _, .abs⟩ => some "torch's gradient is +0 at -0 and at a NaN, where the pullback keeps them"
  | ⟨_, _, .relu⟩ =>
      some "torch's gradient is g at a NaN and +0 below zero, where the pullback sends 0 * g"
  | ⟨_, _, .exp⟩ | ⟨_, _, .expm1⟩ =>
      some "autograd multiplies the rounded exponential, where the pullback rounds exp x * g once"
  | ⟨_, _, .div .none⟩ =>
      some "autograd's gradient of the divisor is not the pullback's mulDivSquare"
  | ⟨_, _, .scatter (.reduce .sum _) ..⟩ =>
      some "index_put adds the updates in an unspecified order"
  | ⟨_, _, .frexp⟩ =>
      some "torch's gradient divides by the exponent's power of two in binary32, which overflows \
        or underflows where the pullback's ldexp does not"
  | ⟨_, _, .reshape _⟩ | ⟨_, _, .permute ..⟩ | ⟨_, _, .flip _⟩ | ⟨_, _, .cat ..⟩
  | ⟨_, _, .slice ..⟩ | ⟨_, _, .select⟩ | ⟨_, _, .broadcastedIota ..⟩ | ⟨_, _, .cast _⟩
  | ⟨_, _, .eq⟩ | ⟨_, _, .ne⟩ | ⟨_, _, .lt⟩ | ⟨_, _, .le⟩ | ⟨_, _, .gt⟩ | ⟨_, _, .ge⟩
  | ⟨_, _, .isNaN⟩ | ⟨_, _, .isInf⟩ | ⟨_, _, .isFinite⟩ | ⟨_, _, .logicalNot⟩
  | ⟨_, _, .logicalAnd⟩ | ⟨_, _, .logicalOr⟩ | ⟨_, _, .logicalXor⟩
  | ⟨_, _, .add⟩ | ⟨_, _, .sub⟩ | ⟨_, _, .mul⟩ | ⟨_, _, .neg⟩ | ⟨_, _, .detach⟩
  | ⟨_, _, .fmax⟩ | ⟨_, _, .fmin⟩ | ⟨_, _, .sort ..⟩ | ⟨_, _, .topk ..⟩
  | ⟨_, _, .topkMask ..⟩ | ⟨_, _, .rand ..⟩ | ⟨_, _, .bernoulli ..⟩
  | ⟨_, _, .scatter .replace ..⟩ | ⟨_, _, .mulDiv⟩ | ⟨_, _, .mulDivTangent⟩ => none
  | _ => some "its PyTorch kernel and autograd's gradient are not shown to be the operator's"

/-- The Python helpers of `mulDiv` and `mulDivTangent`, which `emit` writes before the class of a
graph that has them. `_MulDiv` and `_MulDivTangent` are `torch.autograd.Function`s: `forward` is
the operator, `_mul_div` (`Numeric.mulDiv`) or `_mul_div_tangent` (`Context.mulDivTangent`),
`backward` the operator's pullbacks in `Op.rule?` and `jvp` its JVP there, `mulDivTangent` for
`mulDiv` and `_mul_div_tangent_jvp` (`Context.mulDivTangentJVP`) for `mulDivTangent`. They are
formed by these functions again, so their gradients and tangents are the operators' too. The
pullback of `mulDivTangent` to its divisor is `_mul_div_tangent_backward_divisor`
(`Context.mulDivTangentBackwardDivisor`). The classes save their inputs in `setup_context` and
have a generated vmap rule, so `torch.func`'s `grad`, `vjp`, `jvp` and `vmap` and their
compositions apply to them.
`_mul_div_tangent` flags its three terms as `Context.mulDivTangent` does, where one is subnormal or
not finite or is zero while none of its factors is, so at `a = b = 2^-537`, `c = 1`,
`da = db = 2^-538` and `dc = 0` in float64 it replays the two terms that round `2^-1075` to zero
and gives `2^-1074`.
`_mul_div_square` is `Context.mulDivSquare`: `mulDiv` over `d` of the largest and the smallest of
`|a|`, `|b|` and `|c|`, then of that quotient and the middle one, which is `b` where `mb` holds,
`c` where `mc` holds and `a` elsewhere.

`_Checked` is a value with the range flags of `Numeric.NativeFormat`'s checked arithmetic
(`Numeric.Flagged`): a sum or difference that is subnormal or not finite, a product of nonzero
factors or a quotient of a nonzero dividend that is subnormal or zero, or a product or quotient
that is not finite. `_Exact` returns the entries that `Numeric.QuotientArithmetic.recover` replaces
and their values: on the flagged entries whose inputs are finite it evaluates the rational
expression `f` over `fractions.Fraction` and rounds the value once to the dtype (`_round`, to
nearest with ties to even, from the precision and exponent range of `torch.finfo`). It leaves out
the entries where a divisor is zero, and those where the ordinary value and the exact one are zero,
as the ordinary value has the sign. It copies only the flagged entries to the host. Its outputs
have no gradient, and its vmap rule calls it once on the whole batch. `_recover` is
`Numeric.QuotientArithmetic.recover`, the ordinary value with those entries replaced. `_rational`
is `Numeric.QuotientArithmetic.rational`: it finds the entries from the checked value of `f`
without gradient and evaluates `f` at ones on them, so that the gradient and the tangent of a
replaced entry are zero, not a zero cotangent times a partial derivative that overflows. The lines
use `math` and `fractions.Fraction`, which `emit` imports with them. -/
private def mulDivPrelude : Array String :=
  #[ "def _range_flags(z, nonzero):"
  , "  tiny = torch.finfo(z.dtype).tiny"
  , "  return torch.where((z > -tiny) & (z < tiny), nonzero, ~torch.isfinite(z))"
  , ""
  , "class _Checked:"
  , "  def __init__(self, value, flags):"
  , "    self.value = value"
  , "    self.flags = flags"
  , ""
  , "  def _join(self, other, z, flags):"
  , "    return _Checked(z, self.flags | other.flags | flags)"
  , ""
  , "  def __add__(self, other):"
  , "    z = self.value + other.value"
  , "    return self._join(other, z, _range_flags(z, z != 0))"
  , ""
  , "  def __sub__(self, other):"
  , "    z = self.value - other.value"
  , "    return self._join(other, z, _range_flags(z, z != 0))"
  , ""
  , "  def __mul__(self, other):"
  , "    z = self.value * other.value"
  , "    nonzero = (self.value != 0) & (other.value != 0)"
  , "    return self._join(other, z, _range_flags(z, nonzero))"
  , ""
  , "  def __truediv__(self, other):"
  , "    z = self.value / other.value"
  , "    return self._join(other, z, _range_flags(z, self.value != 0))"
  , ""
  , "def _checked(x):"
  , "  return _Checked(x, torch.zeros_like(x, dtype=torch.bool))"
  , ""
  , "def _round(q, dtype):"
  , "  f = torch.finfo(dtype)"
  , "  p = 2 - math.frexp(f.eps)[1]"
  , "  emin = math.frexp(f.tiny)[1] - 1"
  , "  emax = math.frexp(f.max)[1] - 1"
  , "  n, d = abs(q.numerator), q.denominator"
  , "  if n == 0:"
  , "    return 0.0"
  , "  e = n.bit_length() - d.bit_length()"
  , "  if n << max(-e, 0) < d << max(e, 0):"
  , "    e -= 1"
  , "  k = max(e, emin) - p + 1"
  , "  den = d << max(k, 0)"
  , "  m, r = divmod(n << max(-k, 0), den)"
  , "  if 2 * r > den or 2 * r == den and m % 2 == 1:"
  , "    m += 1"
  , "  v = math.inf if m.bit_length() - 1 + k > emax else math.ldexp(m, k)"
  , "  return -v if q < 0 else v"
  , ""
  , "class _Exact(torch.autograd.Function):"
  , "  @staticmethod"
  , "  def forward(f, flags, ordinary, *xs):"
  , "    mask = torch.zeros(ordinary.numel(), dtype=torch.bool)"
  , "    exact = torch.zeros(ordinary.numel(), dtype=torch.float64)"
  , "    flagged = torch.nonzero(flags.reshape(-1)).reshape(-1)"
  , "    columns = [x.reshape(-1)[flagged].tolist() for x in xs]"
  , "    kept = ordinary.reshape(-1)[flagged].tolist()"
  , "    index, values = [], []"
  , "    for k, i in enumerate(flagged.tolist()):"
  , "      inputs = [column[k] for column in columns]"
  , "      if not all(math.isfinite(v) for v in inputs):"
  , "        continue"
  , "      try:"
  , "        q = f([Fraction(v) for v in inputs])"
  , "      except ZeroDivisionError:"
  , "        continue"
  , "      if q != 0 or kept[k] != 0:"
  , "        index.append(i)"
  , "        values.append(_round(q, ordinary.dtype))"
  , "    if index:"
  , "      mask[index] = True"
  , "      exact[index] = torch.tensor(values, dtype=torch.float64)"
  , "    mask = mask.reshape(ordinary.shape).to(ordinary.device)"
  , "    exact = exact.to(ordinary.dtype).reshape(ordinary.shape).to(ordinary.device)"
  , "    return mask, exact"
  , ""
  , "  @staticmethod"
  , "  def setup_context(ctx, inputs, output):"
  , "    ctx.mark_non_differentiable(*output)"
  , ""
  , "  @staticmethod"
  , "  def vmap(info, in_dims, f, *tensors):"
  , "    batched = [x.expand(info.batch_size, *x.shape) if d is None else x.movedim(d, 0)"
  , "      for x, d in zip(tensors, in_dims[1:])]"
  , "    return _Exact.apply(f, *batched), (0, 0)"
  , ""
  , "def _recover(flags, xs, f, ordinary):"
  , "  mask, exact = _Exact.apply(f, flags, ordinary.detach(), *[x.detach() for x in xs])"
  , "  return torch.where(mask, exact, ordinary)"
  , ""
  , "def _rational(f, xs):"
  , "  checked = f([_checked(x.detach()) for x in xs])"
  , "  mask, exact = _Exact.apply(f, checked.flags, checked.value, *[x.detach() for x in xs])"
  , "  ones = [torch.where(mask, torch.ones_like(x), x) for x in xs]"
  , "  return torch.where(mask, exact, f(ones))"
  , ""
  , "def _tangents(ts, xs):"
  , "  return [torch.zeros_like(x) if t is None else t for t, x in zip(ts, xs)]"
  , ""
  , "def _mul_div(a, b, c):"
  , "  d = (torch.abs(c) > 1) == (torch.abs(a) > torch.abs(b))"
  , "  q = _checked(torch.where(d, a, b)) / _checked(c)"
  , "  p = _checked(torch.where(d, q.value, a)) * _checked(torch.where(d, b, q.value))"
  , "  return _recover(q.flags | p.flags, [a, b, c], lambda x: x[0] * x[1] / x[2], p.value)"
  , ""
  , "def _mul_div_square(a, b, c, d):"
  , "  ab = torch.abs(a) > torch.abs(b)"
  , "  mb = ab == (torch.abs(b) > torch.abs(c))"
  , "  mc = ~mb & (ab == (torch.abs(a) > torch.abs(c)))"
  , "  large = torch.where(mb | mc, a, b)"
  , "  small = torch.where(mc, b, c)"
  , "  middle = torch.where(mb, b, torch.where(mc, c, a))"
  , "  return _MulDiv.apply(_MulDiv.apply(large, small, d), middle, d)"
  , ""
  , "def _mul_div_tangent(a, b, c, da, db, dc):"
  , "  term = lambda t, nonzero: _Checked(t, _range_flags(t, (t != 0) | nonzero))"
  , "  t = term(_MulDiv.apply(da, b, c), (da != 0) & (b != 0)) + term("
  , "    _MulDiv.apply(a, db, c), (a != 0) & (db != 0))"
  , "  s = t - term(_mul_div_square(dc, a, b, c), (dc != 0) & (a != 0) & (b != 0))"
  , "  exact = lambda x: ((x[3] * x[1] + x[0] * x[4]) * x[2] - x[0] * x[1] * x[5]) / ("
  , "    x[2] * x[2])"
  , "  return _recover(s.flags, [a, b, c, da, db, dc], exact, s.value)"
  , ""
  , "def _mul_div_tangent_backward_divisor(g, a, b, c, da, db, dc):"
  , "  f = lambda x: x[0] * ((x[6] + x[6]) * (x[1] * x[2]) / x[3] - ("
  , "    x[4] * x[2] + x[1] * x[5])) / x[3] / x[3]"
  , "  return _rational(f, [g, a, b, c, da, db, dc])"
  , ""
  , "def _mul_div_tangent_jvp(*xs):"
  , "  def f(x):"
  , "    a, b, c, da, db, dc, ta, tb, tc, tda, tdb, tdc = x"
  , "    first = tda * b + a * tdb + (da * tb + ta * db)"
  , "    second = tdc * (a * b) + dc * (ta * b + a * tb) + (da * b + a * db) * tc"
  , "    return (first - (second - (dc + dc) * (a * b) * tc / c) / c) / c"
  , "  return _rational(f, list(xs))"
  , ""
  , "class _MulDiv(torch.autograd.Function):"
  , "  generate_vmap_rule = True"
  , ""
  , "  @staticmethod"
  , "  def forward(a, b, c):"
  , "    return _mul_div(a, b, c)"
  , ""
  , "  @staticmethod"
  , "  def setup_context(ctx, inputs, output):"
  , "    ctx.save_for_backward(*inputs)"
  , "    ctx.save_for_forward(*inputs)"
  , ""
  , "  @staticmethod"
  , "  def backward(ctx, g):"
  , "    a, b, c = ctx.saved_tensors"
  , "    return (_MulDiv.apply(g, b, c), _MulDiv.apply(g, a, c),"
  , "      -_mul_div_square(g, a, b, c))"
  , ""
  , "  @staticmethod"
  , "  def jvp(ctx, *ts):"
  , "    xs = ctx.saved_tensors"
  , "    return _MulDivTangent.apply(*xs, *_tangents(ts, xs))"
  , ""
  , "class _MulDivTangent(torch.autograd.Function):"
  , "  generate_vmap_rule = True"
  , ""
  , "  @staticmethod"
  , "  def forward(a, b, c, da, db, dc):"
  , "    return _mul_div_tangent(a, b, c, da, db, dc)"
  , ""
  , "  @staticmethod"
  , "  def setup_context(ctx, inputs, output):"
  , "    ctx.save_for_backward(*inputs)"
  , "    ctx.save_for_forward(*inputs)"
  , ""
  , "  @staticmethod"
  , "  def backward(ctx, g):"
  , "    a, b, c, da, db, dc = ctx.saved_tensors"
  , "    zero = torch.zeros_like(g)"
  , "    return (_MulDivTangent.apply(g, b, c, zero, db, dc),"
  , "      _MulDivTangent.apply(g, a, c, zero, da, dc),"
  , "      _mul_div_tangent_backward_divisor(g, a, b, c, da, db, dc),"
  , "      _MulDiv.apply(g, b, c), _MulDiv.apply(g, a, c), -_mul_div_square(g, a, b, c))"
  , ""
  , "  @staticmethod"
  , "  def jvp(ctx, *ts):"
  , "    xs = ctx.saved_tensors"
  , "    return _mul_div_tangent_jvp(*xs, *_tangents(ts, xs))" ]

/-- The `forward` lines of operator node `id`, whose inputs are the Python expressions `xs` in port
order, where `literal k` is input `k` written as a literal when it is a scalar constant without an
attribute and `dtype` is the Python dtype of values: one row per `TorchLean.Op` constructor, a call
of one PyTorch function or the operator's own formula. -/
private def opLines (id : Nat) (dtype : String) (literal : Nat → Option String)
    (xs : Array String) (o : Operator) : Except String (Array String) :=
  let out := s!"v{id}"
  let x (k : Nat) : String := xs.getD k ""
  let line (rhs : String) : Array String := #[indent 4 s!"{out} = {rhs}"]
  let call (f : String) (keywords : List String := []) : Array String :=
    line s!"{f}({", ".intercalate (xs.toList ++ keywords)})"
  let pair (rhs : String) : Array String := #[indent 4 s!"{out}, {out}_1 = {rhs}"]
  -- PyTorch's extrema return either zero at a tie of `-0` and `+0`, depending on the loop. Adding
  -- `+0` to the result, or to its negation where `negative` holds, gives a zero result the sign
  -- that IEEE 754 prescribes and keeps the value and the gradient of the call `f`.
  let extremum (f negative : String) : Array String :=
    #[indent 4 s!"_m{id} = {f}",
      indent 4 s!"{out} = torch.where({negative}, -((-_m{id}) + 0.0), _m{id} + 0.0)"]
  let refuse (what : String) : Except String (Array String) :=
    throw s!"IR→PyTorch: node {id}: {what}"
  match o with
  | ⟨_, _, .relu⟩ =>
      -- `torch.relu` returns `-0` at `-0`, where `Activation.relu` returns `+0`. Adding `+0` gives
      -- that zero and keeps every other value and the slope.
      pure (line s!"torch.relu({x 0}) + 0.0")
  | ⟨_, _, .tanh⟩ => pure (call "torch.tanh")
  | ⟨_, _, .exp⟩ => pure (call "torch.exp")
  | ⟨_, _, .abs⟩ => pure (call "torch.abs")
  | ⟨_, _, .sin⟩ => pure (call "torch.sin")
  | ⟨_, _, .cos⟩ => pure (call "torch.cos")
  | ⟨_, _, .neg⟩ => pure (call "torch.neg")
  | ⟨_, _, .log⟩ => pure (call "torch.log")
  | ⟨_, _, .square⟩ => pure (call "torch.square")
  | ⟨_, _, .reciprocal⟩ => pure (call "torch.reciprocal")
  | ⟨_, _, .detach⟩ => pure (call "torch.detach")
  | ⟨_, _, .rsqrt⟩ => pure (call "torch.rsqrt")
  | ⟨_, _, .exp2⟩ => pure (call "torch.exp2")
  | ⟨_, _, .expm1⟩ => pure (call "torch.expm1")
  | ⟨_, _, .log2⟩ => pure (call "torch.log2")
  | ⟨_, _, .log10⟩ => pure (call "torch.log10")
  | ⟨_, _, .log1p⟩ => pure (call "torch.log1p")
  | ⟨_, _, .tan⟩ => pure (call "torch.tan")
  | ⟨_, _, .sinh⟩ => pure (call "torch.sinh")
  | ⟨_, _, .cosh⟩ => pure (call "torch.cosh")
  | ⟨_, _, .asinh⟩ => pure (call "torch.asinh")
  | ⟨_, _, .acosh⟩ => pure (call "torch.acosh")
  | ⟨_, _, .atanh⟩ => pure (call "torch.atanh")
  | ⟨_, _, .special orders f⟩ =>
      (match specialCall f orders xs.toList with
        | .ok rhs => pure (line rhs)
        | .error what => refuse what)
  | ⟨_, _, .add⟩ => pure (call "torch.add")
  | ⟨_, _, .sub⟩ => pure (call "torch.sub")
  | ⟨_, _, .mul⟩ => pure (call "torch.mul")
  | ⟨_, _, .maximum⟩ =>
      pure (extremum s!"torch.maximum({x 0}, {x 1})"
        s!"torch.signbit({x 0}) & torch.signbit({x 1})")
  | ⟨_, _, .minimum⟩ =>
      pure (extremum s!"torch.minimum({x 0}, {x 1})"
        s!"torch.signbit({x 0}) | torch.signbit({x 1})")
  | ⟨_, _, .fmax⟩ =>
      -- The operand `Context.isFmaxFirst` names: `x` where `y` is a NaN, where `x > y`, and at a
      -- tie unless `x` is `-0` and `y` is `+0`. Selecting it gives `fmax`'s value and sends the
      -- seed to it, as `Tensor.fmaxBackward` does, where `torch.fmax` sends it to `x` at
      -- `(-0, +0)`.
      pure (line <| s!"torch.where(torch.isnan({x 1}) | ({x 0} > {x 1}) | (({x 0} == {x 1}) & " ++
        s!"(~torch.signbit({x 0}) | torch.signbit({x 1}))), {x 0}, {x 1})")
  | ⟨_, _, .fmin⟩ =>
      -- The operand `Context.isFminFirst` names, as for `fmax`: at a tie `x` unless `x` is `+0`
      -- and `y` is `-0`, where `torch.fmin` sends the seed to `x`.
      pure (line <| s!"torch.where(torch.isnan({x 1}) | ({x 0} < {x 1}) | (({x 0} == {x 1}) & " ++
        s!"(torch.signbit({x 0}) | ~torch.signbit({x 1}))), {x 0}, {x 1})")
  | ⟨_, _, .clamp bounds _ ties⟩ =>
      -- At `.interior` and `.closed`, `torch.where` selects the operand whose mask of the pullback
      -- at `ties` is one, so the seed goes to it, and the IEEE clamp of the detached operands, a
      -- NaN, where every mask is zero. At `.split` it is PyTorch's own `torch.clamp` at tensor
      -- bounds, whose gradient is the pullback's since PyTorch 2.14; a frozen bound is a 0-d
      -- tensor here too. PyTorch's `torch.clamp` differs at ties by version
      -- (`Tensor.ClampTies`). The result is the clamp up to the sign of a zero, and `negative`
      -- is the sign of a zero result of IEEE 754's maximum with the lower bound and minimum with
      -- the upper one.
      let (value, negative) := match bounds with
        | .below => (s!"torch.maximum({x 0}, {x 1})",
            s!"torch.signbit({x 0}) & torch.signbit({x 1})")
        | .above => (s!"torch.minimum({x 0}, {x 1})",
            s!"torch.signbit({x 0}) | torch.signbit({x 1})")
        | .both => (s!"torch.minimum(torch.maximum({x 0}, {x 1}), {x 2})",
            s!"(torch.signbit({x 0}) & torch.signbit({x 1})) | torch.signbit({x 2})")
      let select (masks : List (String × String)) := masks.foldr (fun (mask, operand) rest =>
        s!"torch.where({mask}, {operand}, {rest})") s!"{value}.detach()"
      let selected := match bounds, ties with
        | .below, .interior => select [(s!"{x 0} > {x 1}", x 0), (s!"{x 0} <= {x 1}", x 1)]
        | .below, .closed => select [(s!"{x 0} >= {x 1}", x 0), (s!"{x 0} < {x 1}", x 1)]
        | .below, .split => s!"torch.clamp({x 0}, min={x 1})"
        | .above, .interior => select [(s!"{x 0} < {x 1}", x 0), (s!"{x 0} >= {x 1}", x 1)]
        | .above, .closed => select [(s!"{x 0} <= {x 1}", x 0), (s!"{x 0} > {x 1}", x 1)]
        | .above, .split => s!"torch.clamp({x 0}, max={x 1})"
        | .both, .interior => select
            [(s!"({x 0} > {x 1}) & ({x 0} < {x 2})", x 0),
              (s!"({x 0} <= {x 1}) & ({x 1} < {x 2})", x 1),
              (s!"(({x 0} > {x 1}) & ({x 0} >= {x 2})) | (({x 0} <= {x 1}) & ({x 1} >= {x 2}))",
                x 2)]
        | .both, .closed => select
            [(s!"({x 0} >= {x 1}) & ({x 0} <= {x 2})", x 0),
              (s!"({x 0} < {x 1}) & ({x 1} <= {x 2})", x 1),
              (s!"(({x 0} >= {x 1}) & ({x 0} > {x 2})) | (({x 0} < {x 1}) & ({x 1} > {x 2}))",
                x 2)]
        | .both, .split => s!"torch.clamp({x 0}, {x 1}, {x 2})"
      pure (extremum selected negative)
  | ⟨_, _, .hypot⟩ => pure (call "torch.hypot")
  | ⟨_, _, .copysign⟩ => pure (call "torch.copysign")
  | ⟨_, _, .pow .scalar _⟩ => pure (call "torch.pow")
  | ⟨_, _, .div .none⟩ => pure (call "torch.div")
  | ⟨_, _, .div .trunc⟩ =>
      -- `rounding_mode='trunc'` truncates the rounded quotient, `10` at `(1, 0.1)`, where the
      -- operator floors the exact `|a| / |b|`, `9`, and copies the sign of `a / b`. An infinite
      -- quotient is kept, as torch's floor division gives a NaN at an infinite dividend.
      pure #[indent 4 s!"_q{id} = torch.div({x 0}, {x 1}, rounding_mode='trunc')",
        indent 4 <| s!"{out} = torch.where(torch.isinf(_q{id}), _q{id}, torch.copysign(" ++
          s!"torch.div(torch.abs({x 0}), torch.abs({x 1}), rounding_mode='floor'), _q{id}))"]
  | ⟨_, _, .div .floor⟩ => pure (call "torch.div" ["rounding_mode='floor'"])
  | ⟨_, _, .mulDiv⟩ => pure (call "_MulDiv.apply")
  | ⟨_, _, .mulDivTangent⟩ => pure (call "_MulDivTangent.apply")
  | ⟨_, _, .eq⟩ => pure (call "torch.eq")
  | ⟨_, _, .ne⟩ => pure (call "torch.ne")
  | ⟨_, _, .lt⟩ => pure (call "torch.lt")
  | ⟨_, _, .le⟩ => pure (call "torch.le")
  | ⟨_, _, .gt⟩ => pure (call "torch.gt")
  | ⟨_, _, .ge⟩ => pure (call "torch.ge")
  | ⟨_, _, .isNaN⟩ => pure (call "torch.isnan")
  | ⟨_, _, .isInf⟩ => pure (call "torch.isinf")
  | ⟨_, _, .isFinite⟩ => pure (call "torch.isfinite")
  | ⟨_, _, .logicalNot⟩ => pure (call "torch.logical_not")
  | ⟨_, _, .logicalAnd⟩ => pure (call "torch.logical_and")
  | ⟨_, _, .logicalOr⟩ => pure (call "torch.logical_or")
  | ⟨_, _, .logicalXor⟩ => pure (call "torch.logical_xor")
  | ⟨_, _, .select⟩ => pure (call "torch.where")
  | ⟨_, _, .gelu .tanh⟩ => pure (call "torch.nn.functional.gelu" ["approximate='tanh'"])
  | ⟨_, _, .gelu .none⟩ => pure (call "torch.nn.functional.gelu" ["approximate='none'"])
  | ⟨_, _, .cumsum d⟩ => pure (call "torch.cumsum" [s!"dim={d.val}"])
  | ⟨_, _, .cumprod d⟩ => pure (call "torch.cumprod" [s!"dim={d.val}"])
  | ⟨_, _, .softmax d⟩ => pure (call "torch.softmax" [s!"dim={d.val}"])
  | ⟨_, _, .logSoftmax d⟩ => pure (call "torch.log_softmax" [s!"dim={d.val}"])
  | ⟨_, _, .reshape (t := t) _⟩ => pure (call "torch.reshape" [s!"shape={shapeLiteral t}"])
  | ⟨_, _, .permute perm _ _⟩ =>
      pure (call "torch.permute" [s!"dims={shapeLiteral (List.ofFn fun i => (perm i).val)}"])
  | ⟨_, _, .flip ds⟩ =>
      -- `Tensor.flip` reverses an axis listed twice only once, and `torch.flip` rejects a repeated
      -- axis.
      pure (call "torch.flip" [s!"dims={shapeLiteral (ds.map (·.val)).eraseDups}"])
  | ⟨_, _, .cat d _⟩ =>
      if xs.isEmpty then refuse "a concatenation of no inputs has no PyTorch translation"
      else pure (line s!"torch.cat([{", ".intercalate xs.toList}], dim={d.val})")
  | ⟨_, _, .matmul (batchA := batchA) (batchB := batchB) (batch := batch) (m := m) (p := p)
      (order := .leftFold) lv rv ..⟩ =>
      pure (line (matmulExpr batchA batchB batch m p lv rv (x 0) (x 1)))
  | ⟨_, _, .mseLoss (s := s) reduction⟩ =>
      let total := s!"_t{id} = F.mse_loss({x 0}, {x 1}, reduction='sum')"
      match reduction with
      | .sum => pure (line s!"F.mse_loss({x 0}, {x 1}, reduction='sum')")
      | .mean =>
          -- `Tensor.mseLoss`: the sum divided by `meanDenominator`, one at an empty input, where
          -- `mse_loss` gives a NaN, or, where every difference is finite and the sum overflows,
          -- the sum of `d * (d / n)`. The branch that `_k` doesn't select reads zeros, so that
          -- autograd's slope through `torch.where` is no NaN there.
          let n := meanDenominator s
          pure #[indent 4 s!"_d{id} = {x 0} - {x 1}", indent 4 total,
            indent 4 <| s!"_k{id} = torch.isfinite(_t{id}) | " ++
              s!"~torch.isfinite(_d{id}).all()",
            indent 4 s!"_e{id} = torch.where(_k{id}, 0.0, _d{id})",
            indent 4 <| s!"{out} = torch.where(_k{id}, _t{id} / {n}, " ++
              s!"torch.sum(_e{id} * (_e{id} / {n})))"]
  | ⟨_, _, .linear⟩ => pure (line s!"F.linear({x 2}, {x 0}, {x 1})")
  | ⟨_, _, .sigmoid⟩ =>
      -- Select the exponent before exp: abs would give the emitted autograd program
      -- a zero slope at the origin.
      pure #[indent 4 s!"_x = {x 0}",
        indent 4 "_z = torch.exp(torch.where(_x > 0, -_x, _x))",
        indent 4 s!"{out} = torch.where(_x > 0, 1 / (1 + _z), _z / (1 + _z))"]
  | ⟨_, _, .silu⟩ =>
      -- A minimum with zero would split the gradient at a tie and change higher derivatives.
      pure #[indent 4 s!"_x = {x 0}",
        indent 4 "_r = torch.exp(torch.where(_x > 0, torch.zeros_like(_x), _x) * 0.5)",
        indent 4 "_d = 1 + _r * _r",
        indent 4 "_z = torch.exp(torch.where(_x > 0, -_x, _x))",
        indent 4 s!"{out} = torch.where(_x > 0, _x * (1 / (1 + _z)), ((_x * _r) * _r) / _d)"]
  | ⟨_, _, .softplus tail⟩ =>
      -- Select the exponent's argument before calling exp: PyTorch may evaluate both tensor
      -- branches, so a selection between two exponentials would overflow. The positive branch
      -- adds the input itself, so a product that overflows leaves a finite value. At `beta = 0`
      -- the value is the detached formula and the differentiated one runs at input `0` and scale
      -- `1`: at `x = 1` its `_tail / beta` is `0 / 0` in autograd, a NaN slope also where the
      -- linear branch is selected, and the operator's slope is `0`. Autograd divides the
      -- cotangent by `beta` before the sigmoid, so the gradient is infinite where that quotient
      -- overflows (binary64 `x = 0`, `beta = 1/2`, `g = 2^1023`; `x = g = 1` at every
      -- `0 < |beta| ≤ 2^-1024`), and at an infinite `beta` the slope is a NaN, where the
      -- operator's pullback is the sigmoid of `x * beta` times `g`.
      let smooth := "torch.where(_positive, _x + _tail / _s, _tail / _s)"
      let value :=
        s!"torch.where(_zero, (torch.log1p(torch.exp({x 0} * _b)) / _b).detach(), {smooth})"
      pure <| #[indent 4 s!"_b = {x 1}", indent 4 "_zero = _b == 0",
        indent 4 "_s = torch.where(_zero, torch.ones_like(_b), _b)",
        indent 4 s!"_x = torch.where(_zero, torch.zeros_like({x 0}), {x 0})",
        indent 4 "_y = _x * _s", indent 4 "_positive = _y > 0",
        indent 4 "_tail = torch.log1p(torch.exp(torch.where(_positive, -_y, _y)))"] ++
        match tail with
        | .smooth => #[indent 4 s!"{out} = {value}"]
        | .linear => #[indent 4 s!"{out} = torch.where({x 0} * _b > {x 2}, {x 0}, {value})"]
  | ⟨_, _, .safeLogSoftplus⟩ =>
      pure #[indent 4 s!"_positive = {x 0} > 0",
        indent 4 s!"_tail = torch.log1p(torch.exp(torch.where(_positive, -{x 0}, {x 0})))",
        indent 4 s!"_softplus = torch.where(_positive, {x 0} + _tail, _tail)",
        indent 4 s!"{out} = torch.log(_softplus + {x 1})"]
  | ⟨_, _, .sqrt .unclamped⟩ => pure (call "torch.sqrt")
  | ⟨_, _, .sqrt .clampNegative⟩ =>
      pure (line s!"torch.sqrt(torch.where({x 0} <= 0, torch.zeros_like({x 0}), {x 0}))")
  | ⟨_, _, .maskedSoftmax d⟩ =>
      pure #[indent 4 s!"masked{id} = {x 0}.masked_fill(~{x 1}, float('-inf'))",
        indent 4 s!"probs{id} = torch.softmax(masked{id}, dim={d.val})",
        indent 4 <| s!"{out} = torch.where({x 1}.any(dim={d.val}, keepdim=True), probs{id}, " ++
          s!"torch.zeros_like(probs{id}))"]
  | ⟨_, _, .layerNorm (lead := lead) (normalized := normalized) ..⟩ =>
      -- The first pass of the specification's formula (`Tensor.layerNorm`), without its fallback
      -- where a row's scale is not finite: each centred row, the entries at one index of the
      -- leading axes, is divided by its scale, the maximum of its largest magnitude and
      -- `sqrt |epsilon|`, before it is squared. The variance of the scaled row centres it
      -- again, and the root takes the sum as it stands.
      if normalized.isEmpty || normalized.any (· == 0) then
        refuse "a layer normalization over no axes or over an empty axis is not exported, as \
          PyTorch reads no axes as every axis and takes no extremum of an empty axis"
      else
        let d := lead.length
        let dims :=
          ", ".intercalate ((List.range normalized.length).map fun a => toString (d + a)) ++ ","
        let view := ", ".intercalate (List.replicate d "1" ++ normalized.map toString)
        let epsilon := (literal 3).getD (x 3)
        pure #[indent 4 s!"_c{id} = {x 0} - {x 0}.mean(dim=({dims}), keepdim=True)",
          indent 4 <| s!"_e{id} = torch.as_tensor({epsilon}, dtype=_c{id}.dtype, " ++
            s!"device=_c{id}.device)",
          indent 4 <| s!"_s{id} = torch.maximum(_c{id}.abs().amax(dim=({dims}), keepdim=True), " ++
            s!"_e{id}.abs().sqrt())",
          indent 4 s!"_u{id} = _c{id} / _s{id}",
          indent 4 s!"_w{id} = _u{id} - _u{id}.mean(dim=({dims}), keepdim=True)",
          indent 4 s!"_v{id} = (_w{id} * _w{id}).mean(dim=({dims}), keepdim=True)",
          indent 4 <| s!"{out} = _u{id} / torch.sqrt(_v{id} + _e{id} / _s{id} / _s{id}) * " ++
            s!"{x 1}.reshape(({view},)) + {x 2}.reshape(({view},))"]
  | ⟨_, _, .batchNorm (s := s) d⟩ =>
      -- The first pass of the specification's formula (`Tensor.batchNorm` with batch
      -- statistics), without its fallback where a channel's scale is not finite: each centred
      -- channel, the entries at one index of `d`, is divided by its scale, the maximum of its
      -- largest magnitude and `sqrt |epsilon|`, and by the root of the mean of its squared scaled
      -- entries plus the scaled epsilon, without centring them again.
      let others := (List.finRange s.rank).filter (· ≠ d)
      if others.isEmpty || others.any (s.extent · == 0) then
        refuse "a batch normalization with batch statistics without an axis besides the channel \
          axis or with an empty one is not exported, as PyTorch reads no axes as every axis and \
          takes no extremum of an empty axis"
      else
        let dims := ", ".intercalate (others.map fun a => toString a.val) ++ ","
        let view := ", ".intercalate <| (List.finRange s.rank).map fun a =>
          if a = d then toString (s.extent d) else "1"
        let epsilon := (literal 3).getD (x 3)
        pure #[indent 4 s!"_c{id} = {x 0} - {x 0}.mean(dim=({dims}), keepdim=True)",
          indent 4 <| s!"_e{id} = torch.as_tensor({epsilon}, dtype=_c{id}.dtype, " ++
            s!"device=_c{id}.device)",
          indent 4 <| s!"_s{id} = torch.maximum(_c{id}.abs().amax(dim=({dims}), keepdim=True), " ++
            s!"_e{id}.abs().sqrt())",
          indent 4 s!"_u{id} = _c{id} / _s{id}",
          indent 4 s!"_v{id} = (_u{id} * _u{id}).mean(dim=({dims}), keepdim=True)",
          indent 4 <| s!"{out} = _u{id} / torch.sqrt(_v{id} + _e{id} / _s{id} / _s{id}) * " ++
            s!"{x 1}.reshape(({view},)) + {x 2}.reshape(({view},))"]
  | ⟨_, _, .batchNormRunning (s := s) d⟩ =>
      -- `Tensor.batchNorm` with running statistics without the fallbacks of `BatchNorm.runningStd`
      -- and `BatchNorm.runningNormalized` where the sum or the quotient is not finite.
      pure #[indent 4 s!"_x = {x 0}",
        indent 4 s!"_view = [1] * {s.rank}",
        indent 4 s!"_view[{d.val}] = {s.extent d}",
        indent 4 s!"_mean = {x 3}.reshape(_view)",
        indent 4 s!"_var = {x 4}.reshape(_view)",
        indent 4 s!"_gamma = {x 1}.reshape(_view)",
        indent 4 s!"_beta = {x 2}.reshape(_view)",
        indent 4 s!"_eps = {(literal 5).getD (x 5)}",
        indent 4 "_std = torch.sqrt(_var + _eps)",
        indent 4 s!"{out} = (_x - _mean) / _std * _gamma + _beta"]
  | ⟨_, _, .conv (s := s) (k := k) (r := r) dims stride padLow padHigh dilation groups
      (lead := lead) ..⟩ =>
      let channelsFirst := (List.finRange (r + 2)).all fun p =>
        (dims.input p).val == p.val && (dims.kernel p).val == p.val
      -- PyTorch rejects a spatial axis without a window position, where the output extent is
      -- zero: a padded input shorter than the dilated kernel. The kernel, stride and dilation are
      -- positive (`Shape.ConvDims.Valid`).
      let windows := (List.finRange r).all fun i =>
        0 < Shape.windowCount (s.getD (i.val + 2) 0) (k.getD (i.val + 2) 0) (stride i)
          (dilation i) (padLow i) (padHigh i)
      if !channelsFirst || groups ≠ 1 || r = 0 || r > 3 || s.getD 1 0 = 0 then
        refuse s!"a convolution other than channels first with one group, input channels and \
          one to three spatial axes has no PyTorch translation"
      else if k.getD 0 0 = 0 || !windows then
        refuse "a convolution without output channels or without a window position along a \
          spatial axis has no PyTorch translation"
      else
        let inC := s.getD 1 0
        let outC := k.getD 0 0
        let pads := ((List.ofFn padLow).zip (List.ofFn padHigh)).reverse.flatMap
          fun (lo, hi) => [toString lo, toString hi]
        pure #[indent 4 s!"_x = {x 2}",
          indent 4 s!"_prefix = list(_x.shape[:{lead.length}])",
          indent 4 s!"_spatial = list(_x.shape[{lead.length + 1}:])",
          -- The batch extent is explicit, since `-1` is ambiguous for an input without entries.
          indent 4 s!"_x = _x.reshape((_x.shape[:{lead.length}].numel(), {inC}, *_spatial))",
          indent 4 s!"_x = F.pad(_x, ({", ".intercalate pads}))",
          indent 4 <| s!"_y = F.conv{r}d(_x, {x 0}, {x 1}, " ++
            s!"stride={shapeLiteral (List.ofFn stride)}, padding=0, " ++
            s!"dilation={shapeLiteral (List.ofFn dilation)}, groups=1)",
          indent 4 s!"{out} = _y.reshape((*_prefix, {outC}, *_y.shape[2:]))"]
  | ⟨_, _, .pool (s := s) pop window ceilMode⟩ =>
      let axes := window.pooledAxes
      let r := axes.length
      let kernel := axes.map window.kernel
      match poolFunction? pop r with
      | some (fn, extra) =>
          -- `avg_pool3d` rejects an input extent below the kernel's, even where the padded
          -- windows are valid.
          let small := r == 3 && (pop matches .avg _) &&
            axes.any fun a => s.extent a < window.kernel a
          let symmetric := (List.finRange s.rank).all fun a =>
            window.padLow a == window.padHigh a && window.dilation a == 1
          if symmetric && !ceilMode && !small then
            pure #[indent 4 s!"_x = {x 0}",
              indent 4 s!"_prefix = list(_x.shape[:-{r}])",
              indent 4 s!"_spatial = list(_x.shape[-{r}:])",
              indent 4 "_x = _x.reshape((-1, 1, *_spatial))",
              indent 4 <| s!"_y = F.{fn}(_x, kernel_size={shapeLiteral kernel}, " ++
                s!"stride={shapeLiteral (axes.map window.stride)}, " ++
                s!"padding={shapeLiteral (axes.map window.padLow)}{extra})",
              indent 4 s!"{out} = _y.reshape((*_prefix, *_y.shape[2:]))"]
          else refuse "a pooling other than with symmetric padding, unit dilation, floor mode \
            and, for a three-axis average, input extents at least the kernel's has no PyTorch \
            translation"
      | none => refuse "this pooling has no PyTorch function"
  | ⟨_, _, .reduce (s := s) rop dims keepdim _⟩ =>
      let listed := ", ".intercalate (dims.map fun d => toString d.val)
      let over := s!"dim=({listed},), keepdim={boolLiteral keepdim}"
      -- `torch.sum` over an empty tuple of dimensions would reduce every dimension.
      if dims.isEmpty then
        pure <| line <|
          match rop with
          | .sum => s!"torch.zeros_like({x 0}) + {x 0}"
          | .prod => s!"torch.ones_like({x 0}) * {x 0}"
          | .max | .min => x 0
      else
        match rop with
        | .sum => pure (line s!"torch.sum({x 0}, {over})")
        | .max =>
            pure (extremum s!"torch.amax({x 0}, {over})" s!"torch.signbit({x 0}).all({over})")
        | .min =>
            pure (extremum s!"torch.amin({x 0}, {over})" s!"torch.signbit({x 0}).any({over})")
        | .prod =>
            -- `torch.prod` regroups the factors, so a partial product can overflow or underflow
            -- where `Tensor.reduce`'s row-major left fold from `1` doesn't.
            let others := s.otherAxes dims
            let reduced := s.sortedAxes dims
            let lead := others.map s.extent
            let n := (reduced.map s.extent).foldl (· * ·) 1
            let order := shapeLiteral ((others ++ reduced).map (·.val))
            pure #[indent 4 <| s!"_f{id} = {x 0}.permute({order})" ++
                s!".reshape({shapeLiteral (lead ++ [n])})",
              indent 4 <| s!"_p{id} = torch.ones({shapeLiteral lead}, dtype={x 0}.dtype, " ++
                s!"device={x 0}.device)",
              indent 4 s!"for _j in range({n}):",
              indent 6 s!"_p{id} = _p{id} * _f{id}[..., _j]",
              indent 4 s!"{out} = _p{id}.reshape({shapeLiteral (s.reduce dims keepdim)})"]
  | ⟨_, _, .mean (s := s) dims keepdim⟩ =>
      let listed := ", ".intercalate (dims.map fun d => toString d.val)
      let over := s!"dim=({listed},), keepdim={boolLiteral keepdim}"
      -- `Tensor.mean` divides an empty fiber's sum `+0` by one, where `torch.mean` gives a NaN.
      pure <| line <|
        if dims.isEmpty then s!"torch.zeros_like({x 0}) + {x 0}"
        else if dims.any (s.extent · == 0) then s!"torch.sum({x 0}, {over})"
        else s!"torch.mean({x 0}, {over})"
  | ⟨_, _, .broadcast (s := s) (t := t) dims _⟩ =>
      let view := (List.range t.rank).map fun j =>
        match (List.finRange s.rank).find? fun i => (dims i).val = j with
        | some i => toString (s.extent i)
        | none => "1"
      pure (line s!"{x 0}.reshape({tuple view}).expand({shapeLiteral t})")
  | ⟨_, _, .slice (s := s) dims starts stops steps _⟩ =>
      let entries := (List.range s.rank).map
        (sliceEntry (dims.map (·.val)) starts stops steps)
      -- At rank 0 the index is `()`, as `x[,]` is not Python.
      let index := if entries.isEmpty then "()" else s!"{", ".intercalate entries},"
      pure (line s!"{x 0}[{index}]")
  | ⟨_, _, .pad (s := s) low high interior⟩ =>
      let windows := (List.finRange s.rank).map fun d =>
        let lo := low d
        let step := interior d + 1
        -- The stop `lo + n * step`, for the axis's extent `n`, ends the slice after its last
        -- entry and selects none at `n = 0`. Python clamps a stop past the end.
        s!"slice({lo}, {lo} + {x 0}.shape[{d.val}] * {step}, {step})"
      -- The fill is a copy of `value`, so that `value` receives the upstream gradient of the
      -- entries the input doesn't overwrite, as `Op.pad`'s pullback sends it.
      pure #[indent 4 s!"{out} = {x 1}.expand({shapeLiteral (s.pad low high interior)}).clone()",
        indent 4 s!"{out}[{tuple windows}] = {x 0}"]
  | ⟨_, _, .gather (s := s) (t := t) dims batchDims _⟩ =>
      let rank := s.rank
      let q := t.rank
      let used := dims.map (·.val) ++ batchDims.map (·.1.val)
      let rest := (List.range rank).filter (· ∉ used)
      let ones (count : Nat) := ", ".intercalate (List.replicate count "1")
      let entry (a : Nat) : String :=
        match (dims.map (·.val)).idxOf? a with
        | some k => s!"_idx{id}[..., {k}].reshape((*_idx{id}.shape[:-1], {ones rest.length}))"
        | none =>
            match batchDims.find? (·.1.val = a) with
            | some (_, b) =>
                let view := (List.range (q + rest.length)).map fun j =>
                  if j = b.val then toString (t.extent b) else "1"
                s!"torch.arange({t.extent b}, device={x 0}.device)" ++
                  s!".reshape(({", ".intercalate view},))"
            | none =>
                let m := rest.idxOf a
                let view := (List.range (q + rest.length)).map fun j =>
                  if j = q + m then toString (s.getD a 0) else "1"
                s!"torch.arange({s.getD a 0}, device={x 0}.device)" ++
                  s!".reshape(({", ".intercalate view},))"
      let index := if dims.length = 1 then s!"{x 1}.unsqueeze(-1)" else x 1
      let read := s!"{x 0}[{tuple ((List.range rank).map entry)}]"
      -- Without indexed axes only the batch entries carry index axes, so the read has extent 1 on
      -- the other index axes and is expanded to the result's shape.
      let result :=
        if dims.isEmpty then
          s!"{read}.expand({shapeLiteral (t ++ s.eraseAxes (dims ++ batchDims.map Prod.fst))})"
        else read
      pure #[indent 4 s!"_idx{id} = {index}", indent 4 s!"{out} = {result}"]
  | ⟨_, _, .scatter (s := s) (t := t) rule dims _⟩ =>
      let rank := s.rank
      let q := t.rank
      let rest := (List.range rank).filter (· ∉ dims.map (·.val))
      let ones (count : Nat) := ", ".intercalate (List.replicate count "1")
      let entry (a : Nat) : String :=
        match (dims.map (·.val)).idxOf? a with
        | some k => s!"_idx{id}[..., {k}].reshape((*_idx{id}.shape[:-1], {ones rest.length}))"
        | none =>
            let m := rest.idxOf a
            let view := (List.range (q + rest.length)).map fun j =>
              if j = q + m then toString (s.getD a 0) else "1"
            s!"torch.arange({s.getD a 0}, device={x 0}.device)" ++
              s!".reshape(({", ".intercalate view},))"
      let index := if dims.length = 1 then s!"{x 1}.unsqueeze(-1)" else x 1
      -- `_t{id}` is the row-major position in the base of the entry each update lands on, in
      -- row-major order of the updates.
      let terms := (List.range rank).map fun a =>
        s!"({entry a}) * {((s.drop (a + 1)).foldl (· * ·) 1)}"
      let flat :=
        if terms.isEmpty then s!"torch.zeros((), dtype=torch.long, device={x 0}.device)"
        else " + ".intercalate terms
      let target := #[indent 4 s!"_idx{id} = {index}",
        indent 4 s!"_t{id} = torch.broadcast_to({flat}, {x 2}.shape).reshape(-1)"]
      let put (base positions updates : String) (accumulate : Bool) : String :=
        indent 4 <| s!"{out} = {base}.index_put(({positions},), {updates}, " ++
          s!"accumulate={boolLiteral accumulate}).reshape({shapeLiteral s})"
      let flatBase := s!"{x 0}.reshape(-1)"
      -- A replacement writes only the last update landing on each entry, `_w{id}`, which
      -- `index_put` then writes once, and the others receive no gradient, as in `Op.scatter`.
      -- A sum without the base adds to zeros written at the targets first. A product, maximum
      -- or minimum has no index_put form.
      match rule with
      | .reduce .sum includeSelf =>
          let base := if includeSelf then flatBase else
            s!"{flatBase}.index_put((_t{id},), torch.zeros_like({x 2}).reshape(-1), " ++
              "accumulate=False)"
          pure (target.push (put base s!"_t{id}" s!"{x 2}.reshape(-1)" true))
      | .replace =>
          pure <| target ++ #[
            indent 4 s!"_p{id} = torch.arange(_t{id}.numel(), device={x 0}.device)",
            indent 4 <| s!"_w{id} = torch.full(({s.size},), -1, dtype=torch.long, " ++
              s!"device={x 0}.device).scatter_reduce(0, _t{id}, _p{id}, reduce='amax')" ++
              s!"[_t{id}] == _p{id}",
            put flatBase s!"_t{id}[_w{id}]" s!"{x 2}.reshape(-1)[_w{id}]" false]
      | _ => refuse "a scatter product, maximum or minimum is not exported"
  | ⟨_, _, .contract (s := s) (t := t) dims batchDims _⟩ =>
      -- One einsum letter per axis: batch pairs and contracted pairs share a letter. The left
      -- axes take the first letters and the free right axes the next ones in their order.
      let letters := "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ".toList
      let pairs := (batchDims ++ dims).map fun (i, j) => (i.val, j.val)
      let rightFree := (List.range t.rank).filter fun j => ¬ pairs.any (·.2 = j)
      let rightLetter (j : Nat) : Char :=
        match pairs.find? (·.2 = j) with
        | some (i, _) => letters.getD i 'a'
        | none => letters.getD (s.rank + rightFree.idxOf j) 'a'
      let leftLetters := String.ofList ((List.range s.rank).map (letters.getD · 'a'))
      let rightLetters := String.ofList ((List.range t.rank).map rightLetter)
      let batchLetters := batchDims.map fun (i, _) => letters.getD i.val 'a'
      let leftFree := (List.range s.rank).filter fun i => ¬ pairs.any (·.1 = i)
      let outLetters := String.ofList (batchLetters ++ leftFree.map (letters.getD · 'a') ++
        rightFree.map rightLetter)
      -- Past the last letter `getD` gives `'a'`, a label already in use.
      if letters.length < s.rank + rightFree.length then
        refuse "a contraction whose einsum labels run past the 52 letters is not exported"
      else
        pure (line s!"torch.einsum('{leftLetters},{rightLetters}->{outLetters}', {x 0}, {x 1})")
  | ⟨_, _, .broadcastedIota ..⟩ => pure (line s!"self.iota_{id}")
  | ⟨_, _, .cast _⟩ => pure (line s!"{x 0}.to({dtype})")
  | ⟨_, _, .topkMask d k⟩ =>
      -- `MoE.topkMask`: along `dim`, entry j ranks above entry i when it is larger, or when
      -- i is NaN and j is not (`MoE.above`); j beats i when it ranks above, or when neither
      -- ranks above the other and j < i. An entry is kept when fewer than k entries beat it.
      pure #[indent 4 s!"_x{id} = {x 0}.movedim({d.val}, -1)",
        indent 4 s!"_xi{id} = _x{id}.unsqueeze(-1)",
        indent 4 s!"_xj{id} = _x{id}.unsqueeze(-2)",
        indent 4 s!"_ix{id} = torch.arange(_x{id}.shape[-1], device={x 0}.device)",
        indent 4 (s!"_above{id} = (_xj{id} > _xi{id}) | " ++
          s!"(_xi{id}.isnan() & ~_xj{id}.isnan())"),
        indent 4 (s!"_below{id} = (_xi{id} > _xj{id}) | " ++
          s!"(_xj{id}.isnan() & ~_xi{id}.isnan())"),
        indent 4 (s!"_beats{id} = _above{id} | " ++
          s!"((_ix{id}.unsqueeze(0) < _ix{id}.unsqueeze(1)) & ~_below{id})"),
        indent 4 <| s!"{out} = (_beats{id}.sum(-1) < {k}).to({x 0}.dtype)" ++
          s!".movedim(-1, {d.val})"]
  | ⟨_, _, .sort d descending⟩ =>
      pure (pair s!"torch.sort({x 0}, dim={d.val}, descending={boolLiteral descending}, \
        stable=True)")
  | ⟨_, _, .topk k d _ largest⟩ =>
      -- `torch.topk` documents no tie order, and `Tensor.topk` is the first `k` entries of the
      -- stable sort.
      pure #[indent 4 <| s!"_v{id}, _i{id} = torch.sort({x 0}, dim={d.val}, " ++
          s!"descending={boolLiteral largest}, stable=True)",
        indent 4 <| s!"{out}, {out}_1 = _v{id}.narrow({d.val}, 0, {k}), " ++
          s!"_i{id}.narrow({d.val}, 0, {k})"]
  | ⟨_, _, .cummax d⟩ => pure (pair s!"torch.cummax({x 0}, dim={d.val})")
  | ⟨_, _, .cummin d⟩ => pure (pair s!"torch.cummin({x 0}, dim={d.val})")
  | ⟨_, _, .frexp⟩ => pure (pair s!"torch.frexp({x 0})")
  | ⟨_, _, .rand ..⟩ => pure (line s!"self.draws_{id}")
  | ⟨_, _, .bernoulli ..⟩ =>
      -- `Random.keepBit`: zero unless the probability is above zero, one from one up, and
      -- otherwise one where the probability is above the draw.
      pure (line <| s!"torch.where({x 0} > 0, torch.where({x 0} < 1, " ++
        s!"({x 0} > self.draws_{id}).to({dtype}), 1), 0)")
  | ⟨_, _, .scaledMatmul (batchA := batchA) (batchB := batchB) (batch := batch) (m := m) (p := p)
      (order := .leftFold) lv rv ..⟩ =>
      -- The product, then the scale, as in the reference `scaledProductsSlice`. The reference
      -- sums each dot product left to right (`torch.matmul` fixes no order) and, on finite
      -- inputs, replays the exact coefficients when an intermediate leaves the range or a nonzero
      -- product is absorbed by the running sum. This line does not replay.
      pure (line s!"{matmulExpr batchA batchB batch m p lv rv (x 0) (x 1)} * {x 2}")
  | ⟨_, _, .custom name ..⟩ => refuse s!"custom {name} has no Python body translation"
  | o' =>
      let wire := Op.encode o'
      if wire.fields.any (fun | .order order => order != .leftFold | _ => false) then
        refuse s!"{wire.tag} in an order other than the left fold has no PyTorch translation, \
          as PyTorch fixes no order"
      else refuse s!"{wire.tag} has no PyTorch translation"

/-- The literal of input `k` of a node reading `refs`, when it is a scalar constant that has no
attribute in `bound`. -/
private def scalarArg (g : Graph) (P : Payload Float) (bound : Std.HashMap Nat String)
    (refs : Array Ref) (k : Nat) : Option String :=
  match refs[k]? with
  | some r =>
      match g.nodes[r.node]?, r.out with
      | some (.const _), 0 =>
          if bound.contains r.node then none else (P.const? r.node).bind scalarLiteral?
      | _, _ => none
  | none => none

/-- The Python expressions of the inputs `refs` of operator `o` in port order: the local of each
output, detached at a frozen or detached port, so that autograd sends nothing along that edge, as
the operator's pullback does, also where the same output feeds a value port. -/
private def operands (o : Operator) (refs : Array Ref) : Array String :=
  refs.mapIdx fun k r =>
    match o.1[k]? with
    | some ⟨.frozen, _⟩ | some ⟨.detached, _⟩ => s!"{localName r}.detach()"
    | _ => localName r

/-- The number of arguments of `forward`: one past the largest index of a graph input. -/
private def arity (g : Graph) : Nat :=
  g.nodes.foldl (fun n node => match node with | .input k _ => max n (k + 1) | _ => n) 0

/-- The body of `forward` of a graph that passes `Graph.check`: graph input `k` is the argument
`x{k}`, a constant that `bindings` binds its attribute, each operator node its row of `opLines` on
its `operands`, then the return of the outputs in order, a tuple unless there is exactly one. A row
for which `nativeRow?` returns a reason is rejected unless `options.nativeKernels` holds. -/
private def forward (g : Graph) (P : Payload Float) (bound : Std.HashMap Nat String)
    (options : EmitOptions) : Except String (Array String) := do
  let mut lines : Array String := #[]
  for i in [0:g.nodes.size] do
    match g.nodes[i]? with
    | some (.input k _) => lines := lines.push (indent 4 s!"v{i} = x{k}")
    | some (.const _) =>
        if let some name := bound[i]? then lines := lines.push (indent 4 s!"v{i} = self.{name}")
    | some (.op o refs) =>
        let rows ← opLines i options.dtypeExpr (scalarArg g P bound refs) (operands o refs) o
        if let some why := nativeRow? o then
          unless options.nativeKernels do
            throw s!"IR→PyTorch: node {i}: {why}, so it is written only at nativeKernels := true"
        lines := lines ++ rows
    | none => pure ()
  let results := g.outputs.toList.map localName
  pure (lines.push (indent 4 s!"return {if let [r] := results then r else tuple results}"))

/-- Check that every constant node `i` has a payload `P.const? i` that reads at its port. -/
private def checkConstants (g : Graph) (P : Payload Float) : Except String Unit := do
  for i in [0:g.nodes.size] do
    if let some (.const p) := g.nodes[i]? then
      let some v := P.const? i | throw s!"IR→PyTorch: missing constant for node {i}"
      match p.read v with
      | .ok _ => pure ()
      | .error e => throw s!"IR→PyTorch: the constant of node {i}: {e}"

/--
Emit a standalone PyTorch `nn.Module` class for the operator graph of a lowered graph: imports, the
lines of `mulDivPrelude` when the graph has a `mulDiv` or `mulDivTangent` node, a class whose
`__init__` sets the constants, a `forward` method for the graph, and, when `includeTrainingSkeleton`
holds, a compact training script. The graph must pass `Graph.check`, each constant must read at its
node's port, and `state` must list distinct constant nodes, the reads of one slot one tensor of one
trainability, a trainable one at a floating-point port. The input nodes of one argument must read it
at ports one tensor reads at (`Port.read`), and the class must not have a name that the module uses
otherwise, such as one it imports, defines or calls. The training script needs one output and an
input at every argument, all at floating-point ports, and takes no step where the loss has no
gradient.
-/
def emit (imported : IR.LoweredGraph Float) (options : EmitOptions := {}) :
    Except String String := do
  let g := imported.graph
  g.check
  checkConstants g imported.payload
  let floating (p : Port) : Bool :=
    p.kind == .value || p.kind == .frozen || p.kind == .detached
  let inputPort (k : Nat) : Option Port :=
    g.nodes.findSome? fun | .input j p => if j = k then some p else none | _ => none
  -- `Graph.eval` reads an argument's tensor at each of its input nodes: at the same port, or at a
  -- frozen or detached port of the shape of a value.
  for node in g.nodes do
    if let .input k p := node then
      if let some q := inputPort k then
        unless q == p || (q.shape == p.shape && floating q && floating p) do
          throw s!"IR→PyTorch: argument {k} is read at {repr q} and at {repr p}, and no tensor \
            reads as both"
  let arguments := (List.range (arity g)).map fun k => s!"x{k}"

  let (bound, initParamLines) ← bindings g imported.payload imported.state
  let forwardBody ← forward g imported.payload bound options

  let quotients := g.nodes.any fun
    | .op ⟨_, _, .mulDiv⟩ _ | .op ⟨_, _, .mulDivTangent⟩ _ => true
    | _ => false

  let imports : Array String :=
    (if quotients then #["import math", "from fractions import Fraction"] else #[]) ++
    #[ "import torch"
    , "import torch.nn as nn"
    , "import torch.nn.functional as F"
    , ""
    ] ++ (if quotients then mulDivPrelude.push "" else #[])

  let classLine := s!"class {options.className}(nn.Module):"
  let modelLine := indent 2 s!"model = {options.className}().to(device)"
  let classHeader : Array String :=
    #[ classLine
    , indent 2 "def __init__(self):"
    , indent 4 "super().__init__()"
    , indent 4 s!"dtype = {options.dtypeExpr}"
    ]

  let classForwardHeader : Array String :=
    #[ ""
    , indent 2 s!"def forward({", ".intercalate ("self" :: arguments)}):"
    ]

  let classLines : Array String :=
    classHeader ++ initParamLines ++ classForwardHeader ++ forwardBody

  let helpers ← if !options.includeTrainingSkeleton then pure #[] else do
      let refusal := "IR→PyTorch: the training skeleton needs one output and an input at every \
        argument of forward, all at floating-point ports; emit at includeTrainingSkeleton := false"
      let #[output] := g.outputs | throw refusal
      let some outputPort := (g.nodes[output.node]?).bind (·.outs[output.out]?) | throw refusal
      unless floating outputPort do throw refusal
      let inputShapes ← (List.range (arity g)).mapM fun k => do
        let some p := inputPort k | throw refusal
        unless floating p do throw refusal
        pure p.shape
      -- A graph ending in an MSE loss trains on its output; any other graph is fitted to a
      -- target `y` by MSE.
      let outIsLoss : Bool :=
        match g.nodes[output.node]? with
        | some (.op ⟨_, _, .mseLoss _⟩ _) => true
        | _ => false
      let inputsLine := indent 2 <| "inputs = " ++ tuple (inputShapes.map fun s =>
        s!"torch.randn({shapeLiteral s}, dtype={options.dtypeExpr}, device=device)")
      let yTuple := shapeLiteral outputPort.shape
      -- A loss with no path to a parameter has no gradient, and `train_step` leaves the
      -- parameters unchanged.
      let (trainStepDef, mainLines) :=
        if outIsLoss then
          ( #[ ""
            , "def train_step(model: nn.Module, inputs: tuple, opt=None):"
            , indent 2 "model.train()"
            , indent 2 "if opt is not None:"
            , indent 4 "opt.zero_grad(set_to_none=True)"
            , indent 2 "loss = model(*inputs)"
            , indent 2 "if opt is not None and loss.requires_grad:"
            , indent 4 "loss.backward()"
            , indent 4 "opt.step()"
            , indent 2 "return float(loss.detach().cpu())"
            ]
          , #[ ""
            , "if __name__ == '__main__':"
            , indent 2 "torch.manual_seed(0)"
            , indent 2 "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')"
            , modelLine
            , indent 2 "opt = make_optimizer(model, kind='adam', lr=1e-3)"
            , inputsLine
            , indent 2 "loss = train_step(model, inputs, opt)"
            , indent 2 "print('loss', loss)"
            ] )
        else
          ( #[ ""
            , "def train_step(model: nn.Module, inputs: tuple, y: torch.Tensor, opt=None):"
            , indent 2 "model.train()"
            , indent 2 "if opt is not None:"
            , indent 4 "opt.zero_grad(set_to_none=True)"
            , indent 2 "out = model(*inputs)"
            , indent 2 "loss = F.mse_loss(out, y, reduction='mean')"
            , indent 2 "if opt is not None and loss.requires_grad:"
            , indent 4 "loss.backward()"
            , indent 4 "opt.step()"
            , indent 2 "return float(loss.detach().cpu())"
            ]
          , #[ ""
            , "if __name__ == '__main__':"
            , indent 2 "torch.manual_seed(0)"
            , indent 2 "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')"
            , modelLine
            , indent 2 "opt = make_optimizer(model, kind='adam', lr=1e-3)"
            , inputsLine
            , indent 2 s!"y = torch.randn({yTuple}, dtype={options.dtypeExpr}, device=device)"
            , indent 2 "loss = train_step(model, inputs, y, opt)"
            , indent 2 "print('loss', loss)"
            ] )

      pure <| #[ ""
      , "def make_optimizer(model: nn.Module, kind: str = 'adam', lr: float = 1e-3):"
      , indent 2 "params = [p for p in model.parameters() if p.requires_grad]"
      , indent 2 "if len(params) == 0:"
      , indent 4 "return None"
      , indent 2 "if kind == 'sgd':"
      , indent 4 "return torch.optim.SGD(params, lr=lr)"
      , indent 2 "if kind == 'adam':"
      , indent 4 "return torch.optim.Adam(params, lr=lr)"
      , indent 2 "raise ValueError(f'unknown optimizer kind: {kind}')"
      ] ++ trainStepDef ++ mainLines

  -- The class's name is bound to the class at module scope, so it must be no other name that a
  -- line of the module looks up or binds: named `_MulDiv`, it would be what `forward` calls
  -- `_MulDiv.apply` on, and named `super`, what `__init__` calls. A word after a `.` is an
  -- attribute, which the class does not shadow. Only the lines that contain the name are split
  -- into words, as a constant's line can hold millions of numbers.
  let names (line : String) : List String :=
    (line.split fun c => !(c.isAlphanum || c == '_' || c == '.')).toList.filterMap fun word =>
      (word.toString.splitOn ".").head?.filter fun name => name.toList.head?.any (!·.isDigit)
  if (imports ++ classLines ++ helpers).any fun line =>
      line != classLine && line != modelLine && (line.splitOn options.className).length > 1 &&
        (names line).contains options.className then
    throw s!"IR→PyTorch: the class name {options.className} is another name of the module"
  pure (joinLines (imports ++ classLines ++ helpers))

end PyTorch
end TorchLean
