/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Backend.Capsule
public import TorchLean.Tensor.Op.Need

/-!
# Reference CPU Contracts

The contracts of the reference implementation, which runs a registered operator on the CPU tape
through the operator's rule in `Op.rule?`. Every contract has trust level `checked` and the
reduction order `Reference.reduction` of its rule. The scalar capability a rule reads (`Op.need`)
is checked when the tape runs it.

`Reference.contract` gives the contract of an operator, and `Reference.contract?` picks the
operators whose capsules the reference CPU table `Reference.implementation` offers.
-/

@[expose] public section

namespace TorchLean
namespace Backend
namespace Reference

/-- The checked CPU contract `reference.{tag}` with the reduction order `reduction`. Its value and
VJP claims rest on shared code (`sharedDefinition`): the CPU tape runs the forward map of the
operator's rule in `Op.rule?` and, when `vjp` is true, the rule's pullback. -/
def checkedContract (tag : String) (vjp : Bool) (reduction : ReductionPolicy) : KernelContract :=
  { name := s!"reference.{tag}"
    trustLevel := .checked
    vjpMode := if vjp then .torchLeanTape else .none
    layout := .canonical
    shapeNote :=
      { summary := "Shapes are checked in Lean before entering the portable runtime path."
        evidence := .runtimeGuard "portable runtime shape checks" }
    layoutNote :=
      { summary := "Portable paths use TorchLean's canonical tensor representation."
        evidence := .runtimeGuard "typed tensor layout" }
    valueNote :=
      { summary := "The CPU tape runs the forward map of the operator's rule."
        evidence := .sharedDefinition [``Op.rule?] }
    vjpNote :=
      if vjp then
        { summary := "The CPU tape runs the pullback of the operator's rule."
          evidence := .sharedDefinition [``Op.rule?] }
      else
        { summary := "The operator reads no value input, so it has no VJP."
          evidence := .notApplicable }
    numericalPolicy := { reduction } }

/-- The reduction order of `op`'s rule in `Op.rule?`. It is the operator's order for an operator
that takes one (`reduce`, `mean`, `contract`, `matmul`, `pool`, `cumsum`, `cumprod`, `cummax`,
`cummin`), whose forward map folds in it (the pullback is the left fold's). It is
implementation-defined for the attention operators. For `scaledMatmul`, `softmax`, `maskedSoftmax`
and `distillLoss`, whose rules replay a sum in exact arithmetic after range loss or an absorbed
nonzero term, it is that order or exact: the order of `scaledMatmul`, the left fold for the others.
It is not applicable when neither the forward map nor the pullback adds terms, and the left fold
from zero for every other operator. -/
def reduction {ins outs : List Port} : Op ins outs → ReductionPolicy
  | .attentionFromScores .. | .multiheadAttention .. | .scaledDotProductAttention .. =>
      .implementationDefined
  | .scaledMatmul (order := order) .. => .fixedOrExact order
  | .softmax .. | .maskedSoftmax .. | .distillLoss .. => .fixedOrExact .leftFold
  -- Pointwise maps, comparisons and conversions add no terms.
  | .relu | .sigmoid | .tanh | .exp | .abs | .sqrt .. | .sin | .cos | .neg .. | .add .. | .mul ..
  | .maximum .. | .log | .detach | .softplus .. | .silu | .square | .reciprocal | .sub .. | .div ..
  | .minimum .. | .safeLogSoftplus | .clamp .. | .scale | .elu | .leakyReLU | .sign | .floor
  | .ceil | .round | .trunc | .frac | .rsqrt | .exp2 | .expm1 | .log2 | .log10 | .log1p | .tan
  | .asinh | .acosh | .atanh | .atan | .asin | .acos | .erf | .atan2 | .fmod | .remainder ..
  | .copysign | .fmax | .fmin | .nanToNum | .select .. | .lerp | .addcmul | .addcdiv | .mulDiv
  | .mulDivTangent | .mulDivJet .. | .gelu .. | .sinh | .cosh | .safeInv | .smoothAbs | .safeDiv
  | .pow .. | .fullLike | .dropout | .hypot | .straightThrough
  | .eq .. | .ne .. | .lt .. | .le .. | .gt .. | .ge .. | .isNaN | .isInf | .isFinite | .logicalNot
  | .logicalAnd | .logicalOr | .logicalXor | .bitwiseAnd | .bitwiseOr | .bitwiseXor | .bitwiseNot
  | .bitwiseLeftShift | .shiftRight .. | .populationCount
  | .countLeadingZeros | .mulhi | .bitcast .. | .cbrt | .special .. | .nextafter | .frexp | .fma
  | .complexUnary .. | .complexPow | .argmax .. | .argmin .. | .cast .. | .encodeIndex ..
  | .decodeIndex .. | .binaryCrossEntropyWithLogits => .notApplicable
  -- Moves and selections of entries, random sources and masks add no terms.
  | .sort .. | .topk .. | .rand .. | .randn .. | .reshape .. | .permute .. | .flip ..
  | .broadcastedIota .. | .slice .. | .indexAt .. | .cat .. | .topkMask .. | .bernoulli ..
    => .notApplicable
  | .reduce (order := order) .. | .mean (order := order) .. | .contract (order := order) ..
  | .matmul (order := order) .. | .pool (order := order) .. | .cumsum (order := order) ..
  | .cumprod (order := order) .. | .cummax (order := order) .. | .cummin (order := order) ..
    => .fixed order
  | _ => .fixed .leftFold

/-- The reference contract of multi-head attention, which names the multi-head attention
definitions its rule runs. -/
def multiheadAttentionContract : KernelContract :=
  { name := "reference.multiheadAttention"
    trustLevel := .checked
    supportsForward := true
    vjpMode := .torchLeanTape
    layout := .canonical
    shapeNote :=
      { summary := "Q/K/V and mask shapes are checked by the typed tensor layer."
        evidence := .runtimeGuard "typed attention shapes" }
    layoutNote :=
      { summary :=
          "Reference multi-head attention uses TorchLean tensor semantics, not a foreign layout."
        evidence := .runtimeGuard "typed tensor layout" }
    valueNote :=
      { summary := "Composed reference attention uses hard-mask zero numerators and replays " ++
          "complete finite scaled contractions after range loss or an absorbed nonzero term."
        evidence := .sharedDefinition [``MultiheadAttention.forward] }
    vjpNote :=
      { summary := "The CPU tape runs the VJP of each sequence and adds the projection " ++
          "gradients of the sequences in row-major order of the leading axes."
        evidence := .sharedDefinition
          [``MultiheadAttention.batchBackward,
            ``MultiheadAttention.sum] }
    numericalPolicy := { reduction := .implementationDefined } }

/-- The reference contract of `op`: `multiheadAttention` for multi-head attention, and otherwise
`reference.<tag>` for the wire tag of `op` (`Op.encode`), with a VJP exactly when `op` reads a
value input (`isVJPRequired`). -/
def contract : {ins outs : List Port} → Op ins outs → KernelContract
  | _, _, .multiheadAttention .. => multiheadAttentionContract
  | ins, outs, op =>
    checkedContract (Op.encode ⟨ins, outs, op⟩).tag (isVJPRequired ins) (reduction op)

/-- The contract of `op` on the CPU tape, or `none` for `detach`, which the session records without
a capsule, and for an operator without a rule (`Op.isRuleAdmissible`). -/
def contract? {ins outs : List Port} (op : Op ins outs) : Option KernelContract :=
  if op.isRuleAdmissible ∧ ¬(op matches .detach) then some (contract op) else none

/-- `contract?` offers only `contract op`, and only for an operator with a rule. -/
theorem contract?_eq_some {ins outs : List Port} {op : Op ins outs} {c : KernelContract}
    (h : contract? op = some c) : op.isRuleAdmissible = true ∧ contract op = c :=
  (Option.ite_none_right_eq_some.mp h).imp And.left Option.some.inj

/-- The reference CPU implementation table: the capsule of `contract? op` for each operator `op`. -/
def implementation : Implementation :=
  Implementation.ofContracts "reference" .reference .cpu contract?

end Reference
end Backend
end TorchLean
