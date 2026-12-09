/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Lowering
public import TorchLean.NN.PyTorch.Export.IR
public meta import TorchLean.NN.IR.Lowering
public meta import TorchLean.NN.PyTorch.Export.IR

/-!
# The modules `PyTorch.emit` writes and rejects, without Python

The `#guard`s check at elaboration time what `TorchLean.PyTorch.emit` produces for a graph. It
rejects a graph that reads an output no earlier node produces (through `Graph.check`) and a constant
whose payload shape differs from its node's port, and exports the same constant at its port's
shape. It labels
the einsum of a contraction densely, so two rank-30 operands contracted over their first 25 axes are
written with 35 letters, and it rejects a contraction only when its distinct axes outnumber the 52
letters. An operator whose PyTorch kernel or gradient differs from TorchLean's is written only at
`nativeKernels := true`: `abs`, whose gradient in torch is `+0` at `-0`, and the mean squared error
are rejected by default. It rejects a layer normalization over no axes or over an axis of extent 0,
as PyTorch reads `dim=()` as every axis and takes no extremum of an empty axis, input nodes that
read the same argument at shapes `[1]` and `[2]`, which no single tensor satisfies, and the class
names `_MulDiv`, which the module defines when it writes `mulDiv`, and `super`, which `__init__`
calls.

The module computes what the IR computes where PyTorch's kernels and autograd alone do not. `mulDiv`
is written by default as the `torch.autograd.Function` `_MulDiv`, whose backward is the operator's
pullbacks: at `a = b = c = 2^600` and the cotangent `2^600` the operator's pullback to `b` is
`2^600`, where autograd through the product `a * (b / c)` it selects there gives `∞`. `fmax` at
`(-0, +0)` and `fmin` at `(+0, -0)` select the second operand, as `Context.isFmaxFirst` and
`Context.isFminFirst` specify, and the pullbacks send the gradient to it, where `torch.fmax` and
`torch.fmin` send it to the first. A broadcast iota reads the buffer `iota_0`, which moves with the
module, so a graph without inputs places its indices on the module's device. The mean squared error
at the mean makes `Tensor.mseLoss`'s overflow decision: at the differences `[2e154, 0, 0, 0]`, whose
squares overflow, the IR gives about `1e308`, and the module sums `d * (d / 4)` there instead of
forming the squares. A replacing scatter of the updates `[1, 2]` both at index `0` of a one-entry
base gives `2` under the IR, and the module writes only the last update landing on each entry, so
PyTorch also gives `2` and sends the gradient only to that update. An input that feeds both the data
and the running mean of a batch normalization, and its reshape as the epsilon, is detached at the
frozen ports only. A flip that lists an axis twice is written with that axis once, as `Tensor.flip`
reverses it once and `torch.flip` rejects the repeat. The module returns every output in order, a
repeated one twice, and the training script is rejected for a graph without exactly one output; its
training step is taken only where the loss has a gradient.

A lowered program's parameter is the attribute `state_0`, set once though `x * w + w` reads it
twice: an `nn.Parameter` when its flag says trainable, otherwise a buffer, as is a constant that
reads no slot whatever its entries. Two reads of one slot as different tensors are rejected, and two
reads of it as the same tensor are exported. A batch normalization's epsilon that reads a slot is
the buffer `state_0`, so loading the state changes it, where a literal keeps its exported value.
-/

@[expose] public section

namespace TorchLeanTest
open TorchLean
namespace Interop.PyTorchEmit

/-- The module `PyTorch.emit` writes for the graph `g` on the payload `P`, with PyTorch's kernels
when `nativeKernels` holds and the training script when `includeTrainingSkeleton` holds, or its
rejection. -/
def emitted (g : IR.Graph) (P : IR.Payload Float := {}) (nativeKernels := false)
    (includeTrainingSkeleton := false) : Except String String :=
  PyTorch.emit ⟨g, P, #[], #[]⟩ (options := { includeTrainingSkeleton, nativeKernels })

/-- The rejection of `PyTorch.emit` for the graph `g` on the payload `P`, or `none` when it writes a
module. -/
def refusal (g : IR.Graph) (P : IR.Payload Float := {}) : Option String :=
  match emitted g P with
  | .ok _ => none
  | .error e => some e

/-- Whether `message` contains `part`. -/
def isMentioned (part : String) (message : Option String) : Bool :=
  message.any fun e => (e.splitOn part).length > 1

-- A `relu` of output 0 of node 99, which no earlier node has, fails `Graph.check` rather than
-- returning `torch.relu(v99)`.
#guard isMentioned "no earlier output 0 of node 99" <| refusal
  { nodes := #[.input 0 (.value [1]), .op ⟨_, _, Op.relu (s := [1])⟩ #[⟨99, 0⟩]],
    outputs := #[⟨1, 0⟩] }

/-- A graph that returns its constant node 1, declared at `[1]`. -/
def constantGraph : IR.Graph :=
  { nodes := #[.input 0 (.value [1]), .const (.value [1])], outputs := #[⟨1, 0⟩] }

-- The constant must read at its node's port: a `[2]` payload is rejected, a `[1]` one exported.
#guard isMentioned "the constant of node 1" <| refusal constantGraph
  { const? := fun i => if i = 1 then some ⟨.value [2], Tensor.ofFn fun _ => 1⟩ else none }
#guard (refusal constantGraph
  { const? := fun i => if i = 1 then some ⟨.value [1], Tensor.ofFn fun _ => 1⟩ else none }).isNone

/-- The contraction of an input of `rank` unit axes with itself over its first `pairs` axes, or an
empty graph when those pairs are not valid. -/
def contractGraph (rank pairs : Nat) : IR.Graph :=
  let s : Shape := List.replicate rank 1
  let dims := ((List.finRange s.rank).take pairs).map fun i => (i, i)
  if h : Shape.ContractValid s s dims [] then
    { nodes := #[.input 0 (.value s), .op ⟨_, _, Op.contract (s := s) (t := s) dims [] h⟩
        #[⟨0, 0⟩, ⟨0, 0⟩]],
      outputs := #[⟨1, 0⟩] }
  else
    { nodes := #[], outputs := #[] }

-- Two rank-30 operands contracted over their first 25 axes have 35 labels: the 5 free right axes
-- take the 31st to 35th letters. With 5 pairs there are 55 labels, past the 52 letters.
#guard isMentioned
  "torch.einsum('abcdefghijklmnopqrstuvwxyzABCD,abcdefghijklmnopqrstuvwxyEFGHI->zABCDEFGHI'" <|
    (emitted (contractGraph 30 25) (nativeKernels := true)).toOption
#guard isMentioned "run past the 52 letters" <| refusal (contractGraph 30 5)

/-- The absolute value of input 0, of shape `[1]`. -/
def absGraph : IR.Graph :=
  { nodes := #[.input 0 (.value [1]), .op ⟨_, _, Op.abs (s := [1])⟩ #[⟨0, 0⟩]],
    outputs := #[⟨1, 0⟩] }

#guard isMentioned "node 1: torch's gradient is +0 at -0 and at a NaN, where the pullback keeps \
  them, so it is written only at nativeKernels := true" <| refusal absGraph

/-- `mulDiv` of inputs 0, 1 and 2, of shape `[1]`. -/
def mulDivGraph : IR.Graph :=
  { nodes := #[.input 0 (.value [1]), .input 1 (.value [1]), .input 2 (.value [1]),
      .op ⟨_, _, Op.mulDiv (s := [1])⟩ #[⟨0, 0⟩, ⟨1, 0⟩, ⟨2, 0⟩]],
    outputs := #[⟨3, 0⟩] }

-- `mulDiv` is written by default through `_MulDiv` of the prelude, whose backward is the
-- operator's pullbacks rather than autograd through the selected product.
#guard ["class _MulDiv(torch.autograd.Function):", "v3 = _MulDiv.apply(v0, v1, v2)"].all
  fun line => isMentioned line (emitted mulDivGraph).toOption

/-- `op` of inputs 0 and 1, of shape `[1]`. -/
def extremumGraph (op : Op [.value [1], .value [1]] [.value [1]]) : IR.Graph :=
  { nodes := #[.input 0 (.value [1]), .input 1 (.value [1]), .op ⟨_, _, op⟩ #[⟨0, 0⟩, ⟨1, 0⟩]],
    outputs := #[⟨2, 0⟩] }

-- `fmax` at `(-0, +0)` and `fmin` at `(+0, -0)` are the second operand, so the pullbacks send the
-- seed there, where `torch.fmax` and `torch.fmin` send it to the first. The module selects the
-- operand that `isFmaxFirst` and `isFminFirst` name.
#guard !Context.isFmaxFirst (-0 : Float) 0 && !Context.isFminFirst (0 : Float) (-0)
#guard isMentioned ("v2 = torch.where(torch.isnan(v1) | (v0 > v1) | ((v0 == v1) & " ++
    "(~torch.signbit(v0) | torch.signbit(v1))), v0, v1)") (emitted (extremumGraph .fmax)).toOption
#guard isMentioned ("v2 = torch.where(torch.isnan(v1) | (v0 < v1) | ((v0 == v1) & " ++
    "(torch.signbit(v0) | ~torch.signbit(v1))), v0, v1)") (emitted (extremumGraph .fmin)).toOption

/-- The indices along the axis of shape `[2]`, in a graph without inputs. -/
def iotaGraph : IR.Graph :=
  { nodes := #[.op ⟨_, _, Op.broadcastedIota [2] ⟨0, by decide⟩⟩ #[]], outputs := #[⟨0, 0⟩] }

-- The indices are a buffer set in `__init__`, which moves with the module, so `forward` reads no
-- input to place them.
#guard ["self.register_buffer(\"iota_0\", torch.arange(2).reshape((2,)).expand((2,)).contiguous())",
    "def forward(self):", "v0 = self.iota_0"].all fun line =>
  isMentioned line (emitted iotaGraph).toOption

/-- The mean squared error of input 0, of shape `[4]`, against the constant node 1. -/
def mseGraph : IR.Graph :=
  { nodes := #[.input 0 (.value [4]), .const (.value [4]),
      .op ⟨_, _, Op.mseLoss (s := [4]) .mean⟩ #[⟨0, 0⟩, ⟨1, 0⟩]],
    outputs := #[⟨2, 0⟩] }

/-- The target zero of `mseGraph`. -/
def zeros : IR.Payload Float :=
  { const? := fun i => if i = 1 then some ⟨.value [4], Tensor.ofFn fun _ => 0⟩ else none }

-- The squares of `[2e154, 0, 0, 0]` overflow, and the sum of `d * (d / 4)` is about `1e308`.
#guard match IR.Graph.eval (α := Float) mseGraph zeros
    [⟨.value [4], Tensor.ofFn fun i => if i.val = 0 then 2e154 else 0⟩] with
  | .ok [⟨⟨.value, _⟩, y⟩] => (Tensor.toArray y).all fun v => 0.99e308 < v && v < 1.01e308
  | _ => false
#guard isMentioned "node 2: mse_loss adds in PyTorch's order" <| refusal mseGraph zeros
#guard [ "_k2 = torch.isfinite(_t2) | ~torch.isfinite(_d2).all()",
    "_e2 = torch.where(_k2, 0.0, _d2)",
    "v2 = torch.where(_k2, _t2 / 4, torch.sum(_e2 * (_e2 / 4)))"].all fun line =>
  isMentioned line (emitted mseGraph zeros (nativeKernels := true)).toOption

/-- The updates of node 2 written into input 0, of shape `[1]`, at the indices of node 1. -/
def collisionGraph : IR.Graph :=
  { nodes := #[.input 0 (.value [1]), .const (.index [1] [2]), .const (.value [2]),
      .op ⟨_, _, Op.scatter (s := [1]) (t := [2]) .replace [⟨0, by simp⟩] (by decide)⟩
        #[⟨0, 0⟩, ⟨1, 0⟩, ⟨2, 0⟩]],
    outputs := #[⟨3, 0⟩] }

/-- The indices `[0, 0]` and the updates `[1, 2]` of `collisionGraph`. -/
def collision : IR.Payload Float :=
  { const? := fun i =>
      if i = 1 then
        some ⟨.index [1] [2], (Tensor.ofFlatFn fun _ => 0 : Tensor (Port.IndexTuple [1]) [2])⟩
      else if i = 2 then some ⟨.value [2], Tensor.ofFn fun j => j.val.toFloat + 1⟩
      else none }

#guard match IR.Graph.eval (α := Float) collisionGraph collision
    [⟨.value [1], Tensor.ofFn fun _ => 0⟩] with
  | .ok [⟨⟨.value, _⟩, y⟩] => Tensor.toArray y == #[2]
  | _ => false
#guard [ "_t3 = torch.broadcast_to((_idx3[..., 0].reshape((*_idx3.shape[:-1], ))) * 1, " ++
      "v2.shape).reshape(-1)",
    "scatter_reduce(0, _t3, _p3, reduce='amax')[_t3] == _p3",
    "v3 = v0.reshape(-1).index_put((_t3[_w3],), v2.reshape(-1)[_w3], accumulate=False)" ++
      ".reshape((1,))"].all fun line =>
  isMentioned line (emitted collisionGraph collision).toOption

/-- The batch normalization of input 0, of shape `[1]`, by the constants of nodes 1 to 3 (scale,
shift, running variance), with input 0 itself as the running mean and its reshape to a scalar as
the epsilon. -/
def runningGraph : IR.Graph :=
  { nodes := #[.input 0 (.value [1]), .const (.value [1]), .const (.value [1]),
      .const (.frozen [1]), .op ⟨_, _, Op.reshape (s := [1]) (t := []) rfl⟩ #[⟨0, 0⟩],
      .op ⟨_, _, Op.batchNormRunning (s := [1]) ⟨0, by decide⟩⟩
        #[⟨0, 0⟩, ⟨1, 0⟩, ⟨2, 0⟩, ⟨0, 0⟩, ⟨3, 0⟩, ⟨4, 0⟩]],
    outputs := #[⟨5, 0⟩] }

/-- The scale 1, shift 0 and running variance 1 of `runningGraph`. -/
def unitStatistics : IR.Payload Float :=
  { const? := fun i =>
      if i = 1 then some ⟨.value [1], Tensor.ofFn fun _ => 1⟩
      else if i = 2 then some ⟨.value [1], Tensor.ofFn fun _ => 0⟩
      else if i = 3 then some ⟨.frozen [1], Tensor.ofFn fun _ => 1⟩
      else none }

-- The running mean and the epsilon read input 0 at frozen ports, so they are detached and the
-- data, the same input at a value port, is not: at input 3 the IR's gradient is `1 / sqrt(1 + 3)`,
-- where `(x - x) / sqrt(1 + x)` without the detaches would differentiate to 0.
#guard [ "_x = v0", "_mean = v0.detach().reshape(_view)", "_eps = v4.detach()"].all fun line =>
  isMentioned line (emitted runningGraph unitStatistics (nativeKernels := true)).toOption

/-- `runningGraph` with the epsilon the constant of node 4, a frozen scalar `1` that reads slot 0 of
the model's state. -/
def stateEpsilon : IR.LoweredGraph Float :=
  ⟨{ runningGraph with nodes := runningGraph.nodes.set! 4 (.const (.frozen [])) },
    { const? := fun i => if i = 4 then some ⟨.frozen [], Tensor.scalar 1⟩
        else unitStatistics.const? i },
    #[], #[⟨4, 0, false⟩]⟩

-- The epsilon reads the buffer `state_0`, detached at its frozen port, so loading the state
-- changes it, where the literal `1` would keep its value at export.
#guard match PyTorch.emit stateEpsilon
    (options := { nativeKernels := true, includeTrainingSkeleton := false }) with
  | .ok code => ["self.register_buffer(\"state_0\"", "v4 = self.state_0", "_eps = v4.detach()"].all
      fun line => isMentioned line (some code)
  | .error _ => false

/-- The values and the indices of the sort of input 0, of shape `[3]`, and input 0 twice. -/
def sortGraph : IR.Graph :=
  { nodes := #[.input 0 (.value [3]),
      .op ⟨_, _, Op.sort (s := [3]) ⟨0, by decide⟩ false⟩ #[⟨0, 0⟩]],
    outputs := #[⟨1, 0⟩, ⟨1, 1⟩, ⟨0, 0⟩, ⟨0, 0⟩] }

-- Every output is returned in order, a repeated one twice; the training script needs one
-- floating-point output.
#guard isMentioned "return (v1, v1_1, v0, v0,)" (emitted sortGraph).toOption
#guard isMentioned "the training skeleton needs one output" <|
  match emitted sortGraph (includeTrainingSkeleton := true) with
  | .ok _ => none
  | .error e => some e

/-- `x * w + w` on `[2]`, which reads its parameter `w` twice. -/
def twice : Program Float [[2], [2]] [2] :=
  fun {m} _ _ => fun w x => (do
    let y ← Ops.apply (m := m) (α := Float) (.mul (s := [2])) (x, w, ())
    Ops.apply (m := m) (α := Float) (.add (s := [2])) (y, w, ())
    : m (Ops.Ref (m := m) (α := Float) [2]))

/-- The module `PyTorch.emit` writes for `twice` at `w = [1, 2]`, lowered with the role `role` of
`w`, or its rejection. -/
def emittedTwice (role : StateRole) : Except String String := do
  let lowered ← IR.lowerForward twice (.cons (Tensor.ofFn fun i => i.val.toFloat + 1) .nil)
    (.cons role .nil)
  PyTorch.emit lowered (options := { includeTrainingSkeleton := false })

-- Both reads of `w`, nodes 1 and 3, are slot 0, whose one attribute both read.
#guard (IR.lowerForward twice (.cons (Tensor.ofFn fun _ => 0) .nil) (.cons .trainable .nil)
  ).toOption.map
  (·.state) == some #[⟨1, 0, true⟩, ⟨3, 0, true⟩]
#guard match emittedTwice .trainable with
  | .ok code => (code.splitOn "nn.Parameter").length == 2 &&
      ["self.state_0 = nn.Parameter(torch.tensor(", "v1 = self.state_0", "v3 = self.state_0"].all
        fun line => isMentioned line (some code)
  | .error _ => false
#guard match emittedTwice .frozen with
  | .ok code => !isMentioned "nn.Parameter" (some code) &&
      isMentioned "self.register_buffer(\"state_0\"" (some code)
  | .error _ => false

-- A constant that reads no slot is a buffer, though its entries differ.
#guard match emitted mseGraph
    { const? := fun i => if i = 1 then some ⟨.value [4], Tensor.ofFn fun j => j.val.toFloat⟩
        else none } (nativeKernels := true) with
  | .ok code => !isMentioned "nn.Parameter" (some code) &&
      isMentioned "self.register_buffer(\"const_1\"" (some code)
  | .error _ => false

/-- The sum of the constants of nodes 1 and 2, both of shape `[1]`, which both read slot 0, with
entries `1` and `b`. -/
def slotReads (b : Float) : Except String String :=
  PyTorch.emit
    ⟨{ nodes := #[.input 0 (.value [1]), .const (.value [1]), .const (.value [1]),
          .op ⟨_, _, Op.add (s := [1])⟩ #[⟨1, 0⟩, ⟨2, 0⟩]],
        outputs := #[⟨3, 0⟩] },
      { const? := fun i => if i = 1 then some ⟨.value [1], Tensor.ofFn fun _ => 1⟩
          else if i = 2 then some ⟨.value [1], Tensor.ofFn fun _ => b⟩ else none },
      #[], #[⟨1, 0, true⟩, ⟨2, 0, true⟩]⟩
    (options := { includeTrainingSkeleton := false })

#guard (slotReads 1).isOk
#guard isMentioned "node 2 reads slot 0 as another tensor" (match slotReads 2 with
  | .ok _ => none
  | .error e => some e)

/-- The flip of input 0, of shape `[2]`, along its one axis named twice. -/
def flipGraph : IR.Graph :=
  { nodes := #[.input 0 (.value [2]),
      .op ⟨_, _, Op.flip (s := [2]) [⟨0, by decide⟩, ⟨0, by decide⟩]⟩ #[⟨0, 0⟩]],
    outputs := #[⟨1, 0⟩] }

-- `Tensor.flip` reverses the axis once, and `torch.flip` rejects an axis listed twice, so the
-- module lists it once.
#guard isMentioned "v1 = torch.flip(v0, dims=(0,))" (emitted flipGraph).toOption

/-- The layer normalization of input 0, of shape `[2] ++ normalized`, over `normalized`, by the
scale, shift and epsilon of inputs 1 to 3. -/
def layerNormGraph (normalized : Shape) : IR.Graph :=
  { nodes := #[.input 0 (.value ([2] ++ normalized)), .input 1 (.value normalized),
      .input 2 (.value normalized), .input 3 (.frozen []),
      .op ⟨_, _, Op.layerNorm (lead := [2]) (normalized := normalized) rfl rfl rfl⟩
        #[⟨0, 0⟩, ⟨1, 0⟩, ⟨2, 0⟩, ⟨3, 0⟩]],
    outputs := #[⟨4, 0⟩] }

-- PyTorch reads `dim=()` as every axis and takes no `amax` over an empty axis, so a layer
-- normalization over no axes or over an axis of extent 0 is rejected.
#guard isMentioned "a layer normalization over no axes" <| refusal (layerNormGraph [])
#guard isMentioned "a layer normalization over no axes" <| refusal (layerNormGraph [0])

-- Input nodes that read argument 0 at `[1]` and at `[2]` are rejected, as `Graph.eval` reads no
-- tensor at both.
#guard isMentioned "argument 0 is read at" <| refusal
  { nodes := #[.input 0 (.value [1]), .input 0 (.value [2])], outputs := #[⟨0, 0⟩, ⟨1, 0⟩] }

-- A class named `_MulDiv` would shadow the prelude's `_MulDiv`, which `forward` calls, and one
-- named `super` the builtin that `__init__` calls, so both names are rejected.
#guard isMentioned "the class name _MulDiv is another name of the module" <|
  match PyTorch.emit ⟨mulDivGraph, {}, #[], #[]⟩
      (options := { includeTrainingSkeleton := false, className := "_MulDiv" }) with
  | .ok _ => none
  | .error e => some e
#guard isMentioned "the class name super is another name of the module" <|
  match PyTorch.emit ⟨{ nodes := #[.input 0 (.value [1])], outputs := #[⟨0, 0⟩] }, {}, #[], #[]⟩
      (options := { includeTrainingSkeleton := false, className := "super" }) with
  | .ok _ => none
  | .error e => some e

-- `train_step` steps only where the loss has a gradient: a loss with no path to a parameter has
-- none, and `loss.backward()` would raise.
#guard isMentioned "if opt is not None and loss.requires_grad:"
  (emitted absGraph (nativeKernels := true) (includeTrainingSkeleton := true)).toOption

end Interop.PyTorchEmit
end TorchLeanTest
