/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.FlatBox.Transfer
public import TorchLean.Tensor.Contract

/-!
# Affine bounds of flattened values

Affine lower and upper forms of a node's flattened value in a designated input (`AffineContext`,
`FlatAffineBounds`): the identity and constant forms, their composition through `W x + b`
(`AffineBounds.linear`, and `FlatAffineBounds.linear` on flat bounds), their evaluation on an
input box (`evalOutputAt`, `evalObjective`), and the α-CROWN and phase-aware ReLU
relaxations the forward affine pass uses. Nothing here depends on a graph representation.

Our forward pass is the forward mode of auto_LiRPA (Sec. 3.1, Algorithm 1), translated into Lean
by hand. A value carries a lower and an upper affine form in the input, and the input starts with
the identity form. `AffineBounds.linear` is the affine row of their Table 6, with `IBP.matPos`
and `IBP.matNeg` as the positive and negative parts of `W`. Over `ℝ`,
`Graph.enclosesAtInput_linear` proves that the resulting pair encloses `W v + b`. A layer over
leading axes applies it to each row of the flat value (`FlatAffineBounds.linearRows`), and
`Graph.enclosesAtInput_linearRows` proves that it encloses every row of the output.

References:
- auto_LiRPA: Xu et al., "Automatic Perturbation Analysis for Scalable Certified Robustness and
  Beyond", NeurIPS 2020, arXiv:2002.12920, Sec. 3.1 (Algorithm 1) and App. A.1 (Table 6).
- CROWN: Zhang et al., "Efficient Neural Network Robustness Certification with General Activation
  Functions", NeurIPS 2018, arXiv:1811.00866, Sec. 3.2.
- α-CROWN: Xu et al., "Fast and Complete: Enabling Complete Neural Network Verification with
  Rapid and Massively Parallel Incomplete Verifiers", ICLR 2021, arXiv:2011.13824, Sec. 2.3,
  Eq. (5), and Sec. 3.1, Eq. (9).
-/

public section

namespace TorchLean.CROWN.Graph

open TorchLean.Tensor

section
variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]

end
end TorchLean.CROWN.Graph

namespace TorchLean.CROWN
variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]

/--
Context for affine (CROWN/DeepPoly) propagation.

Affine bounds are computed with respect to a single designated *input* node, whose flattened
dimension is `inputDim`.
-/
structure AffineContext where
  /-- Node id treated as the input variable for affine bounds. -/
  inputId  : Nat
  /-- Flattened input dimension. -/
  inputDim : Nat

end TorchLean.CROWN

namespace TorchLean.Linear
open TorchLean.CROWN
variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]

/-- Identity affine map on a flattened vector of length `n`. -/
@[expose]
def identity (n : Nat) : Linear α n n :=
  { weight := Tensor.eye n, bias := Tensor.full [n] 0 }

end TorchLean.Linear

namespace TorchLean.CROWN.AffineBounds
open TorchLean.CROWN.Graph
variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]

/-- Exact lower and upper affine bounds of the identity on vectors of length `n`. -/
@[expose] def identity (n : Nat) : AffineBounds α n n :=
  ⟨Linear.identity n, Linear.identity n⟩

/-- Algebraic composition of affine bounds through `W*x + b` on exact scalar backends.

If the parent has affine bounds `ℓ(x) = Aₗ x + cₗ ≤ v ≤ u(x) = Aᵤ x + cᵤ` in the global input `x`,
the sign split `W = W⁺ + W⁻` (`W⁺ ≥ 0`, `W⁻ ≤ 0`) gives the componentwise enclosure
`W⁺ ℓ(x) + W⁻ u(x) + b ≤ W v + b ≤ W⁺ u(x) + W⁻ ℓ(x) + b`, the same rule IBP uses on boxes.
In binary32 each sum and product rounds to nearest, and the result need not enclose `W v + b`:
with the parent form `x + 1`, the weight `1` and the bias `2 ^ -24`, the offset `1 + 2 ^ -24` is
a tie that rounds to `1`, and the upper form `x + 1` is `0` at `x = -1`, below `W v + b = 2 ^ -24`.
The replay diagnostic `Certificate.CROWNNode.replayDiagnostic` replays this rule in binary32, and
the graph runner selects directed backward propagation for rounded backends.
-/
@[expose]
def linear {k n m : Nat} (W : Tensor α [m, n]) (b : Tensor α [m]) (B : AffineBounds α k n) :
    AffineBounds α k m :=
  let Wpos := IBP.matPos (α:=α) (s := [m, n]) W
  let Wneg := IBP.matNeg (α:=α) (s := [m, n]) W
  { lo :=
      { weight := Tensor.matmul (α:=α) Wpos B.lo.weight + Tensor.matmul (α:=α) Wneg B.hi.weight
        bias :=
          (Tensor.contract Wpos B.lo.bias _ _ [m] .matvec +
              Tensor.contract Wneg B.hi.bias _ _ [m] .matvec) +
            b }
    hi :=
      { weight := Tensor.matmul (α:=α) Wpos B.hi.weight + Tensor.matmul (α:=α) Wneg B.lo.weight
        bias :=
          (Tensor.contract Wpos B.hi.bias _ _ [m] .matvec +
              Tensor.contract Wneg B.lo.bias _ _ [m] .matvec) +
            b } }

end TorchLean.CROWN.AffineBounds

namespace TorchLean.CROWN.FlatAffineBounds
open TorchLean.CROWN.Graph
variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]

/-- Exact lower and upper affine bounds for the identity node. -/
@[expose] def identity (n : Nat) : FlatAffineBounds α :=
  ⟨n, n, AffineBounds.identity n⟩

/-- Constant affine bounds: a zero coefficient matrix with the given lower and upper offsets. -/
@[expose]
def const (inputDim outDim : Nat) (lo hi : Tensor α [outDim]) :
  FlatAffineBounds α :=
  let zA := Tensor.full (α:=α) (.dim outDim (.dim inputDim .scalar)) 0
  { inDim := inputDim
    outDim := outDim
    affine.lo := { weight := zA, bias := lo }
    affine.hi := { weight := zA, bias := hi } }

/-- `AffineBounds.linear W b` on the bounds `xB`, whose output length is `n` by `hout`. -/
@[expose]
def linear
  {n m : Nat}
  (W : Tensor α [m, n])
  (b : Tensor α [m])
  (xB : FlatAffineBounds α)
  (hout : xB.outDim = n) : FlatAffineBounds α :=
  ⟨xB.inDim, m, AffineBounds.linear W b
    ⟨Linear.castOutput hout xB.affine.lo, Linear.castOutput hout xB.affine.hi⟩⟩

/-- Outputs `r * n + j`, `j < n`, of the affine form `aff` of `rows * n` outputs: row `r` of `aff`
when its outputs are laid out as rows of `n`. -/
@[expose]
def rowForm {inDim rows n : Nat} (aff : Linear α inDim (rows * n)) (r : Fin rows) :
    Linear α inDim n :=
  let index (j : Fin n) : Fin (rows * n) :=
    ⟨r.val * n + j.val, by
      rw [Nat.mul_comm r.val]
      exact Nat.mul_add_lt_mul_of_lt_of_lt r.isLt j.isLt⟩
  { weight := Tensor.stackLeading fun j => Tensor.unstack aff.weight (index j)
    bias := Tensor.ofFn fun j => aff.bias.getScalar (index j) }

/-- Row `r` of the bounds `B` of `rows * n` outputs (`hout`) laid out as rows of `n`. -/
@[expose]
def row {rows n : Nat} (B : FlatAffineBounds α) (hout : B.outDim = rows * n) (r : Fin rows) :
    FlatAffineBounds α :=
  ⟨B.inDim, n, rowForm (Linear.castOutput hout B.affine.lo) r,
    rowForm (Linear.castOutput hout B.affine.hi) r⟩

/-- The affine form of `rows` rows of `m` outputs: output `r * m + i` is output `i` of `form r`. -/
@[expose]
def ofRowForms {inDim rows m : Nat} (form : Fin rows → Linear α inDim m) :
    Linear α inDim (rows * m) :=
  { weight := Tensor.stackLeading fun k => Tensor.unstack (form k.divNat).weight k.modNat
    bias := Tensor.ofFn fun k => (form k.divNat).bias.getScalar k.modNat }

/-- The lower and upper forms of row `r` of the bounds `xB` of `rows * n` outputs (`hout`), laid
out as rows of `n`, through `W x + b`. -/
@[expose]
def linearRow {rows n m : Nat} (W : Tensor α [m, n]) (b : Tensor α [m]) (xB : FlatAffineBounds α)
    (hout : xB.outDim = rows * n) (r : Fin rows) : AffineBounds α xB.inDim m :=
  (linear W b (row xB hout r) rfl).affine

/-- A linear layer `W x + b` applied to each of `rows` rows of `n` entries of the bounds `xB`, of
`rows * n` outputs by `hout`: the bounds of output row `r` are `linearRow` of row `r` of `xB`,
computed once per row. -/
@[expose]
def linearRows {n m : Nat} (rows : Nat) (W : Tensor α [m, n]) (b : Tensor α [m])
    (xB : FlatAffineBounds α) (hout : xB.outDim = rows * n) : FlatAffineBounds α :=
  let table := Array.ofFn fun r : Fin rows => linearRow W b xB hout r
  let forms (r : Fin rows) := table[r.val]'(by simp only [table, Array.size_ofFn]; exact r.isLt)
  { inDim := xB.inDim
    outDim := rows * m
    affine.lo := ofRowForms fun r => (forms r).lo
    affine.hi := ofRowForms fun r => (forms r).hi }

end TorchLean.CROWN.FlatAffineBounds

namespace TorchLean.CROWN.Graph
open TorchLean.Tensor

section
variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]
variable [NonlinearBoundOps α]

end
end TorchLean.CROWN.Graph

namespace TorchLean.CROWN.AffineBounds
variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]
variable [NonlinearBoundOps α]

/-- Evaluate the CROWN affine bounds of node `outputId` on an input box. Fails when that node has
no affine bound or when the input dimensions disagree. -/
@[expose] def evalOutputAt (bounds : Array (Option (FlatAffineBounds α))) (xB : FlatBox α)
    (outputId inputDim : Nat) : Except String (FlatBox α) := do
  let outAff ←
    match bounds[outputId]? with
    | some (some outAff) => pure outAff
    | some none => throw s!"CROWN produced no affine bound at output node {outputId}"
    | none => throw s!"output node {outputId} is out of bounds for {bounds.size} CROWN entries"
  if hIn : outAff.inDim = inputDim then
    if hXB : xB.dim = inputDim then
      pure ⟨outAff.outDim, outAff.evalOnFlatBox xB (by simpa [hXB] using hIn.symm)⟩
    else
      throw s!"input box dimension mismatch: got {xB.dim}, expected {inputDim}"
  else
    throw s!"CROWN input dimension mismatch: got {outAff.inDim}, expected {inputDim}"

end TorchLean.CROWN.AffineBounds

namespace TorchLean.CROWN.Graph
open TorchLean.Tensor

section
variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]

end
end TorchLean.CROWN.Graph

namespace TorchLean.CROWN.AffineBounds
variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]

/-- Evaluate the affine bounds of a scalar backward-CROWN objective on an input box. Fails unless
the bounds have one output and the input dimensions agree. -/
@[expose] def evalObjective (bounds : FlatAffineBounds α) (xB : FlatBox α)
    (inputDim : Nat) : Except String (FlatBox α) := do
  if hIn : bounds.inDim = inputDim then
    if hXB : xB.dim = inputDim then
      if hOut : bounds.outDim = 1 then
        pure ⟨1, (bounds.evalOnFlatBox xB (by simpa [hXB] using hIn.symm)).cast
          (congrArg (fun extent => [extent]) hOut)⟩
      else
        throw s!"backward CROWN objective dimension mismatch: got {bounds.outDim}, expected 1"
    else
      throw s!"input box dimension mismatch: got {xB.dim}, expected {inputDim}"
  else
    throw s!"backward CROWN input dimension mismatch: got {bounds.inDim}, expected {inputDim}"

end TorchLean.CROWN.AffineBounds

end

@[expose] public section

namespace TorchLean.CROWN.ReLU

open TorchLean.Tensor
open Graph

variable {α : Type} [Storage α] [Context α]

/-! ## α-ReLU lower relaxation -/

/-!
### α-CROWN lower relaxation for ReLU

For a pre-activation scalar $z\in[l,u]$, CROWN/DeepPoly uses:
- an *upper* linear envelope (the usual triangular relaxation), and
- a *lower* linear envelope.

In the unstable crossing case $l < 0 < u$, the lower relaxation can be parameterized by
$\alpha\in[0,1]$ to interpolate between the sound choices $y \ge 0$ and $y \ge z$.

`alphaRelaxLowerScalar` gives the lower line and `ReLU.relaxUpperScalar` the upper one.
`phaseRelaxLowerVector` and `phaseRelaxUpperVector` apply them, or the lines of a stable phase, at
each neuron of a layer.

Eq. (5) of α-CROWN (Sec. 2.3) gives both lines, copied from the paper. Its authors stay with the
backward mode (footnote 1), and our pass runs forward. The paper tunes α by projected gradient
descent (its Eq. (9)). Nothing here tunes it: the caller hands in α per node, `defaultAlphaVector`
fills in a node it leaves out, and `ReLU.alphaRelaxLowerScalar_sound` holds for any `a` in
`[0, 1]`. One case is ours. With `l = 0 < u` the test `l > 0` fails and the neuron gets `y = a·z`,
where Eq. (5) gives the identity. Both lie below ReLU on `[0, u]`. The default α there is `1`,
since `u > -l`, so the two agree unless the caller picks a smaller slope.
-/

/-- The α-CROWN lower relaxation of a scalar ReLU on `[l, u]` with slope parameter `a`.

A stable-active neuron gets the identity, a stable-inactive one gets zero, and an unstable one gets
the tunable line `y = a·x` through the origin. -/
def alphaRelaxLowerScalar (l u a : α) : ReLU.Relaxation α :=
  if u > 0 then
    if l > 0 then
      { slope := 1, bias := 0 }
    else
      -- crossing: choose y ≥ α·x (bias 0). Checker/proofs constrain 0 ≤ α ≤ 1.
      { slope := a, bias := 0 }
  else
    { slope := 0, bias := 0 }

end TorchLean.CROWN.ReLU

namespace TorchLean.CROWN.ReLU
open TorchLean.Tensor
open Graph
variable {α : Type} [Storage α] [Context α]

/--
Default α vector used when the certificate omits α values.

It gives an unstable neuron the lower relaxation slope `1` when `u > -l`, otherwise `0`. That is
CROWN's adaptive slope (Zhang et al., Sec. 3.2) in the strict form `α = I(u > |l|)` that auto_LiRPA
states (App. A.1): at `l = -1`, `u = 1` we pick `0` where CROWN picks `1`, and either line leaves a
gap of area `1/2` under ReLU. `ReLU.defaultAlphaVector_range` proves every entry lies in `[0, 1]`.
-/
def defaultAlphaVector {n : Nat} (lo hi : Tensor α [n]) : Tensor α [n] :=
  Tensor.stackLeading fun i =>
    let l := lo.getScalar i
    let u := hi.getScalar i
    Tensor.scalar <| if u > (-l) then 1 else 0

/-- The slopes of the lower relaxation at the ReLU node `id` with pre-activation box `preB`: the
default (`defaultAlphaVector`) when `alpha` has no vector for the node, and its vector when it has
one entry per coordinate of `preB`, each in `[0, 1]` by `Context.isAtMost`, which is false at a NaN.
A vector of another width or with an entry outside `[0, 1]` gives `none`. -/
def slopes? (alpha : Array (Option (FlatTensor α))) (id : Nat) (preB : FlatBox α) :
    Option (Tensor α [preB.dim]) :=
  match (alpha[id]?).join with
  | none => some (defaultAlphaVector preB.box.lo preB.box.hi)
  | some αv =>
      if hα : αv.shape = preB.dim then
        if (List.finRange αv.shape).all fun i =>
            Context.isAtMost 0 (αv.tensor.getScalar i) && Context.isAtMost (αv.tensor.getScalar i) 1
        then some (Tensor.castDim hα αv.tensor) else none
      else none

/-!
## ReLU phase encoding

A phase takes one of three values:
- `inactive`: the pre-activation satisfies $z \le 0$, so ReLU is exactly $0$.
- `active`: the pre-activation satisfies $0 \le z$, so ReLU is exactly $z$.
- `unstable`: there is no phase constraint, and the linear relaxations apply.

The phases of a ReLU node of width `n` are a `Tensor ReLU.Phase [n]` (`ReLU.phases?`), and a node
without phases has every neuron `unstable`. A certificate writes each phase as an integer in
$\{-1,0,1\}$, which `Phase.ofInt?` decodes when the certificate is read
(`Certificate.NodeReplay.parsePhases?`).
-/

/-- Which side of the origin a certificate claims a pre-activation stays on.

`unstable` leaves the sign open, and it is the only phase whose lower relaxation uses an α
parameter. -/
inductive Phase where
  /-- The pre-activation is claimed nonpositive, so the ReLU output is zero. -/
  | inactive
  /-- No claim: the pre-activation may cross zero. -/
  | unstable
  /-- The pre-activation is claimed nonnegative, so the ReLU acts as the identity. -/
  | active
  deriving DecidableEq, Repr

namespace Phase

/-- Decode a phase integer (`-1/0/1`) into a `ReLU.Phase`, returning `none` on invalid input. -/
def ofInt? (i : Int) : Option ReLU.Phase :=
  if i = (-1) then some .inactive
  else if i = 0 then some .unstable
  else if i = 1 then some .active
  else none

end Phase

/--
Executable check that a scalar pre-activation interval $[l,u]$ is consistent with a claimed phase:
the interval needs $l \le u$, and `inactive` needs $u \le 0$ and `active` $0 \le l$ besides. The
comparisons are `Context.isAtMost`, which is false at a NaN, so an interval with a NaN endpoint,
like a reversed one, is consistent with no phase, `unstable` included.

It is written over a generic `Context α`, so it runs on floats as well as on exact scalars. The
soundness theorems over `ℝ` are in `TorchLean.Verify.CROWN.FlatBox.Affine.Real`.
-/
def phaseConsistentScalar? (l u : α) (ph : ReLU.Phase) : Option Unit :=
  let claim := match ph with
    | .inactive => Context.isAtMost u 0
    | .active => Context.isAtMost 0 l
    | .unstable => true
  if Context.isAtMost l u && claim then some () else none

/-- The upper relaxation of ReLU on `[l, u]` under the phase `ph`: the line `0` when inactive, the
identity when active and `ReLU.relaxUpperScalar l u` when unstable. -/
def phaseRelaxUpperScalar (l u : α) (ph : ReLU.Phase) : ReLU.Relaxation α :=
  match ph with
  | .inactive => { slope := 0, bias := 0 }
  | .active   => { slope := 1, bias := 0 }
  | .unstable => CROWN.ReLU.relaxUpperScalar (α := α) l u

/-- Lower linear relaxation of a scalar ReLU under a phase: zero when inactive, the identity when
active, and `alphaRelaxLowerScalar` with slope `a` when unstable. -/
def phaseRelaxLowerScalar (l u a : α) (ph : ReLU.Phase) :
    ReLU.Relaxation α :=
  match ph with
  | .inactive => { slope := 0, bias := 0 }
  | .active   => { slope := 1, bias := 0 }
  | .unstable => alphaRelaxLowerScalar (α := α) l u a

/-- The lower relaxation of ReLU on the box `[lo, hi]` under the phases `ph`, at each neuron
`phaseRelaxLowerScalar` with the slope of `αv` there. -/
def phaseRelaxLowerVector {n : Nat} (lo hi αv : Tensor α [n]) (ph : Tensor ReLU.Phase [n]) :
    Tensor (ReLU.Relaxation α) [n] :=
  Tensor.stackLeading fun i =>
    Tensor.scalar <|
      phaseRelaxLowerScalar (lo.getScalar i) (hi.getScalar i) (αv.getScalar i) (ph.getScalar i)

/-- The upper relaxation of ReLU on the box `[lo, hi]` under the phases `ph`, at each neuron
`phaseRelaxUpperScalar`. -/
def phaseRelaxUpperVector {n : Nat} (lo hi : Tensor α [n]) (ph : Tensor ReLU.Phase [n]) :
    Tensor (ReLU.Relaxation α) [n] :=
  Tensor.stackLeading fun i =>
    Tensor.scalar <| phaseRelaxUpperScalar (lo.getScalar i) (hi.getScalar i) (ph.getScalar i)

/-- The phases of the ReLU node `id` with pre-activation box `preB`: every neuron `unstable` when
`phases` has no array for the node, and its array when that has one phase per coordinate of `preB`,
each consistent with the interval of its neuron (`phaseConsistentScalar?`). An array of another
width or with an inconsistent phase gives `none`. -/
def phases? (phases : Array (Option (Array ReLU.Phase))) (id : Nat) (preB : FlatBox α) :
    Option (Tensor ReLU.Phase [preB.dim]) :=
  match (phases[id]?).join with
  | none => some (Tensor.ofFn fun _ => .unstable)
  | some p =>
      if hp : p.size = preB.dim then
        if (List.finRange preB.dim).all fun i =>
            (phaseConsistentScalar? (preB.box.lo.getScalar i) (preB.box.hi.getScalar i)
              (p[i.val]'(by rw [hp]; exact i.isLt))).isSome
        then some (Tensor.ofFn fun i => p[i.val]'(by rw [hp]; exact i.isLt)) else none
      else none

end TorchLean.CROWN.ReLU

namespace TorchLean.CROWN.ReLU.Phase
variable {α : Type} [Storage α] [Context α]

/-- Infer the strongest phase justified directly by one pre-activation interval. -/
def ofBounds (lo hi : α) : ReLU.Phase :=
  if hi > 0 then
    if lo < 0 then .unstable else .active
  else
    .inactive

end TorchLean.CROWN.ReLU.Phase
