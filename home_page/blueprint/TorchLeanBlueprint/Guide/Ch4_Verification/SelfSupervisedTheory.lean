import VersoManual
import TorchLean.NN.SelfSupervised
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.Tensor.Constructors

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

-- The block masker lives in `TorchLean.SelfSupervised`. Opening it keeps the displayed `#check`
-- lines inside Verso's narrow code column.
open TorchLean.SelfSupervised

-- The `leanOutput` block of the `BlockMAE.hiddenIndices` signature asks for `whitespace := lax`,
-- which compares every run of whitespace as one space, so its wrapping in the source need not be
-- Lean's. The rendered page still shows the message exactly as Lean printed it.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: masked, JEPA and alignment objectives of self-supervised learning. -/

#doc (Manual) "Self-Supervised Objectives" =>
%%%
tag := "self-supervised-theory"
%%%

Self-supervised learning trains a representation without labels by asking the model to predict
one part of its input from another. Three families of objectives are common.

In masked reconstruction (MAE {Informal.citep mae2022}[]) we fix a set $`H` of hidden positions of
an input $`x\in\mathbb R^n` and write $`m_H(x)` for $`x` with the entries in $`H` set to zero. (MAE
itself removes the hidden patches from the encoder input; zero filling is the form TorchLean
implements.) An encoder-decoder $`g_\theta` is trained to minimize the reconstruction error on the
hidden entries only:

$$`\mathcal L_H(\theta;x)=\frac1{|H|}\sum_{i\in H}\bigl(g_\theta(m_H(x))_i-x_i\bigr)^2.`

In joint-embedding prediction (I-JEPA {Informal.citep ijepa2023}[]) a context encoder $`f_\theta`
and a predictor $`p_\phi` predict the representation that a separate target encoder $`\bar f_\xi`
assigns to the hidden region, and no gradient flows into the target branch. Alignment objectives,
as in VICReg or Barlow Twins, compare the representations of two augmentations $`x,x'` of one
input. An alignment term such as $`\mathbb E\,\lVert f(x)-f(x')\rVert^2` is minimized by every
constant map $`f`, so these methods add variance or decorrelation terms that exclude the collapsed
solution.

Each objective is only defined once the mask or the split into views is fixed. In the masked
objective, $`H` appears twice: once in the input $`m_H(x)` and once in the index set
of the sum. If the model input and the loss use different masks, the loss is still well defined
and still produces plausible values, but it no longer measures reconstruction of the hidden
entries.

TorchLean formalizes this masking step. The block masker computes $`m_H` for a block-structured
$`H` at any tensor rank, its theorems give the value of the masked tensor at every coordinate, and
the hidden set is materialized as an array of flattened indices that provably agrees with the
mask. `BlockMAE.reconstructionWeights` gives the uniform weights $`1/|H|` of $`\mathcal L_H`,
and the {src "TorchLeanExamples/Models/Generative/MAE.lean"}[masked-image example] uses them as
the weights of its summed squared reconstruction loss. The JEPA predictor and the alignment
objectives are not formalized, and there is no theorem that minimizing any of these objectives
yields a useful representation.

# Block Masks

The masker is defined in
{src "TorchLean/NN/SelfSupervised.lean"}[`TorchLean/NN/SelfSupervised.lean`]. A mask is described
by a rank-indexed policy tensor; it applies to any tensor whose scalar type has storage and a zero
value, and the hidden positions are returned as an `Array (Fin n)` of flattened indices.

A policy has one entry per axis. `none` means the axis does not participate in the block index,
and `some k` groups it into consecutive blocks of width $`k>0`, so an axis of extent $`n_a` has
$`\lceil n_a/k\rceil` blocks and coordinate $`c_a` lies in block $`\lfloor c_a/k\rfloor`. The block
coordinates of the participating axes are flattened in row-major order to a block index $`b(c)`,
and a coordinate $`c` is hidden when

$$`b(c)\equiv\mathrm{offset}\pmod{\mathrm{period}}.`

A zero period, a zero block width, or a policy with no participating axes hides nothing. A
length-four signal cut into blocks of two:

```lean
-- Group the four signal positions into contiguous blocks of
-- width two.
def blocks : TorchLean.Tensor (Option Nat) [1] :=
  TorchLean.Tensor.from #[some 2]

def signal : TorchLean.Tensor Float [4] :=
  TorchLean.Tensor.from #[1.0, 2.0, 3.0, 4.0]
```

With period two and offset zero, the first block (block index zero) is hidden and the second is
kept. Here the scalar-generic `apply` is instantiated at `Float`:

```lean (name := blockApply)
-- Offset zero hides the first block under the period-two
-- policy.
#eval TorchLean.Tensor.to
  (BlockMask.apply signal blocks 2 0) (Array Float)
```

```leanOutput blockApply
#[0.000000, 0.000000, 3.000000, 4.000000]
```

The theorem `BlockMask.apply_scalar_at` gives the value of the masked tensor at every coordinate:
zero where `isHidden` holds and the input entry elsewhere. Its corollaries `hidden_scalar_eq_zero`
and `visible_scalar_eq_input` state the two cases separately. The predicate `isHidden` evaluates
the congruence above at one coordinate. Position `1` is hidden:

```lean (name := hiddenOne)
-- Position one belongs to the hidden first block.
#eval BlockMask.isHidden (shape := [4]) blocks 2 0
  (TorchLean.Tensor.from #[1])
```

```leanOutput hiddenOne
true
```

and position `2` is not:

```lean (name := hiddenTwo)
-- Position two belongs to the visible second block.
#eval BlockMask.isHidden (shape := [4]) blocks 2 0
  (TorchLean.Tensor.from #[2])
```

```leanOutput hiddenTwo
false
```

Positions zero and one have block coordinate zero, and positions two and three have block
coordinate one, so the congruence class selects a pair of positions at a time. Two coordinate
systems are involved. `isHidden` takes a coordinate tensor with one entry per axis, while
`hiddenIndices` returns flattened row-major positions, which is what a loss over the flattened data
indexes. The signature of `hiddenIndices` records this:

```lean (name := hiddenIdxSig)
-- Materialized indices refer to the flattened data size,
-- not the number of axes.
#check @BlockMAE.hiddenIndices
```

```leanOutput hiddenIdxSig (whitespace := lax)
@BlockMAE.hiddenIndices : {dataShape : TorchLean.Shape} →
  TorchLean.Tensor (Option ℕ) [dataShape.rank] →
    ℕ →
      ℕ →
        (width : optParam ℕ dataShape.size) →
          autoParam (width ≤ dataShape.size) BlockMAE.hiddenIndices._auto_1 → Array (Fin width)
```

```lean (name := hiddenIdxEven)
-- Materialize the same hidden positions used by the tensor
-- mask.
#eval BlockMAE.hiddenIndices (dataShape := [4]) blocks 2 0
```

```leanOutput hiddenIdxEven
#[0, 1]
```

Offset one selects the complementary block:

```lean (name := hiddenIdxOdd)
-- Offset one selects the other block with the same width
-- and period.
#eval BlockMAE.hiddenIndices (dataShape := [4]) blocks 2 1
```

```leanOutput hiddenIdxOdd
#[2, 3]
```

Both results have type `Array (Fin 4)`, indexed by the flattened data size. `hiddenIndices`
filters `Array.finRange` with the predicate `BlockMAE.hiddenAt`, which evaluates the block-hidden
predicate at the unlinearized coordinate of each flattened position. The mask, the index array and
`reconstructionWeights` all read this one predicate. The optional `width`, the data size by
default, restricts the list to positions below it, as a row-major reconstruction prefix requires,
and the index type changes with it:

```lean (name := hiddenIdxPrefix)
-- A prefix of width three keeps the hidden positions below
-- three, as an `Array (Fin 3)`.
#eval BlockMAE.hiddenIndices (dataShape := [4]) blocks 2 1 3
```

```leanOutput hiddenIdxPrefix
#[2]
```

The types do not tie the two calls together: nothing prevents masking with one policy and scoring
with another. The theorems below relate `apply` and `hiddenIndices` when they are given the same
policy, period and offset.

# Formalized Properties

The block-mask theorems hold for every shape, policy, period, offset and scalar type with storage
and a zero value:

- the value of `BlockMask.apply` at every coordinate (`BlockMask.apply_scalar_at`): zero at a
  hidden in-bounds coordinate, the input entry at a visible one, and no entry out of bounds
- the hidden and visible in-bounds cases, as the corollaries `BlockMask.hidden_scalar_eq_zero` and
  `BlockMask.visible_scalar_eq_input`
- the link between `BlockMAE.hiddenIndices` and `BlockMask.apply`: a flattened position is listed
  exactly when the block-hidden predicate holds at its unlinearized coordinate, at every width
  (`BlockMAE.mem_hiddenIndices`), so with the same policy arguments `apply` reads zero at the
  listed positions and the input entry at the others (`BlockMAE.apply_scalar_at_unlinearize`).

For $`\mathcal L_H`, this means that with the same policy arguments the positions zeroed in the
model input $`m_H(x)` are exactly the positions listed by `hiddenIndices`. Since
`reconstructionWeights` reads `hiddenAt` too, by definition it is the cast of $`1/|H|` at those
positions and zero elsewhere. The results say nothing about:

- correctness of patch extraction or data augmentation
- equivalence to a full PyTorch MAE, JEPA, VICReg, or Barlow Twins training script
- stopped-gradient behavior of a target encoder as a statement about differentiation
- exclusion of collapsed minimizers, or quality and downstream usefulness of representations
- floating-point agreement for the runtime objective.

The statements are narrower than the MAE and I-JEPA papers: they fix which positions a mask hides,
not what a model learns from them.
