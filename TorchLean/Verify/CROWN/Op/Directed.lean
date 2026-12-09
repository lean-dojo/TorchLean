/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Op.DirectedNonlinear
public import TorchLean.Tensor.Op.Table.Elementwise
public import TorchLean.Tensor.Op.Table.Linear
public import TorchLean.Tensor.Op.Table.Loss
public import TorchLean.Tensor.Op.Table.Movement
public import TorchLean.Tensor.Op.Table.Normalization
public import TorchLean.Tensor.Op.Table.Random
public import TorchLean.Tensor.Op.Table.Reduce
import TorchLean.Tensor.Op.Pointwise.Real
import TorchLean.NN.Random.Range
import TorchLean.NN.Gradients.Activation
import TorchLean.Tensor.ShapeChange.Flatten

/-!
# Soundness of the rounded IBP pass on operator graphs

`Op.runIBP` computes an optional box per node of a graph of registered operators at any scalar with
endpoint operations. At a scalar whose endpoint operations are lawful (`LawfulBoundOps`,
`LawfulNonlinearBoundOps`), `ibp?` is a sound rule (`ibp?_encloses`, `RuleEncloses`): every box it
returns encloses the flat value of the node's first output, when the references' boxes enclose the
flat values they read and each constant the operator reads holds the real value of its rounded
constant (`ReadsRealConsts`). It boxes only operators of `Supported`, whose kind in the rule table
is not `unsupported` (`intervalRule`, `supported_of_ibp?`). Under any sound rule, every box of a
table of `step?` fixpoints encloses the flat value of its node in a successful real run whose
payload holds the reals of the rounded constants (`RealPayload`) and whose graph inputs the seed
boxes enclose (`step?_encloses` at one node, `encloses_of_step` on the table), and
`encloses_of_run` is this for the boxes of `Op.runIBP`.

Both laws hold at `ℝ` and at `Rounded format`, a binary format with an unbounded exponent
(`TorchLean.Verify.CROWN.BoundOps.Rounded`). The IBP node certificate checker
`Certificate.IBPNode.check` runs the pass at the executable `ExecFloat.Binary 8 23`, which holds
infinities and NaN and gets no global lawful instance, so its acceptance has no theorem over `ℝ`.
Native `Float` and `Float32` get no instance either.
-/

@[expose] public section

open FloatLib.Numerics (Interval MathFunctions)
open TorchLean.Shape (size size_append size_cons size_nil)

namespace TorchLean.CROWN.Op.Directed

open Tensor
open Graph
open CROWN.Directed MathFunctions

variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]

local notation "value" => LawfulBoundOps.toReal (α := α)

noncomputable section

/-- The rules of an operator of `EndpointOp` at `α` and at `ℝ`: the first computes the second on
the real values, and the second is monotone. -/
theorem EndpointOp.rules {s t : Shape} {op : Op [.value s] [.value t]} (hop : EndpointOp op) :
    ∃ (rule : Op.Rule α [.value s] [.value t]) (ruleR : Op.Rule ℝ [.value s] [.value t]),
      op.rule? (α := α) = some rule ∧ op.rule? (α := ℝ) = some ruleR ∧
      (∀ (x : Tensor α s) (c : t.Coord),
        value ((rule.forward (x, ())).1 c) = (ruleR.forward (Tensor.map value x, ())).1 c) ∧
      ∀ x y : Tensor ℝ s, (∀ c, x c ≤ y c) →
        ∀ c, (ruleR.forward (x, ())).1 c ≤ (ruleR.forward (y, ())).1 c := by
  cases hop with
  | permute perm out hout =>
    exact ⟨_, _, Op.rule?_permute perm _ hout, Op.rule?_permute perm _ hout,
      fun x c => by simp only [Tensor.permute_apply, Tensor.map_apply],
      fun x y hxy c => by simp only [Tensor.permute_apply]; exact hxy _⟩
  | slice dims starts stops steps hv =>
    exact ⟨_, _, Op.rule?_slice dims starts stops steps hv,
      Op.rule?_slice dims starts stops steps hv,
      fun x c => by simp only [Tensor.slice_apply, Tensor.map_apply],
      fun x y hxy c => by simp only [Tensor.slice_apply]; exact hxy _⟩
  | flip dims =>
    exact ⟨_, _, Op.rule?_flip dims, Op.rule?_flip dims,
      fun x c => by simp only [Tensor.flip_apply, Tensor.map_apply],
      fun x y hxy c => by simp only [Tensor.flip_apply]; exact hxy _⟩
  | broadcast dims hb =>
    exact ⟨_, _, Op.rule?_broadcast dims hb, Op.rule?_broadcast dims hb,
      fun x c => by simp only [Tensor.broadcast_apply, Tensor.map_apply],
      fun x y hxy c => by simp only [Tensor.broadcast_apply]; exact hxy _⟩
  | indexAt dim index =>
    exact ⟨_, _, Op.rule?_indexAt dim index, Op.rule?_indexAt dim index,
      fun x c => by simp only [Tensor.reshape_apply, Tensor.slice_apply, Tensor.map_apply],
      fun x y hxy c => by simp only [Tensor.reshape_apply, Tensor.slice_apply]; exact hxy _⟩
  | reduce hop dims keepdim h =>
    rcases hop with rfl | rfl
    · exact ⟨_, _, Op.rule?_reduce .max dims keepdim h, Op.rule?_reduce .max dims keepdim h,
        fun x c => by
          simp only [Tensor.reduce_max_apply, Tensor.map_apply, Context.maximum_real]
          exact (List.foldl_hom value fun _ _ => (LawfulBoundOps.toReal_maximum _ _).symm).symm,
        fun x y hxy c => by
          simp only [Tensor.reduce_max_apply, Context.maximum_real]
          exact List.foldl_rel (r := (· ≤ ·)) (hxy _) fun _ _ _ _ h => max_le_max h (hxy _)⟩
    · exact ⟨_, _, Op.rule?_reduce .min dims keepdim h, Op.rule?_reduce .min dims keepdim h,
        fun x c => by
          simp only [Tensor.reduce_min_apply, Tensor.map_apply, Context.minimum_real]
          exact (List.foldl_hom value fun _ _ => (LawfulBoundOps.toReal_minimum _ _).symm).symm,
        fun x y hxy c => by
          simp only [Tensor.reduce_min_apply, Context.minimum_real]
          exact List.foldl_rel (r := (· ≤ ·)) (hxy _) fun _ _ _ _ h => min_le_min h (hxy _)⟩
  | pool hop window ceilMode =>
    exact ⟨_, _, Op.rule?_pool _ window ceilMode, Op.rule?_pool _ window ceilMode,
      fun x c => toReal_pool hop x c, fun _ _ hxy c => pool_mono hop hxy c⟩

/-- An operator of `EndpointOp` at a node of a run whose reference's box encloses the value it
reads: the endpoint box `endpointsBox?` encloses the node's flat value. -/
theorem encloses_endpoints {s t : Shape} {op : Op [.value s] [.value t]} (hop : EndpointOp op)
    {boxes : Array (Option (FlatBox α))} {earlier : Array (List (ErasedValue ℝ))}
    {refs : Array IR.Ref} {B : FlatBox α} {outs : List (ErasedValue ℝ)}
    (hpe : ∀ r ∈ refs.toList, ∀ (Br : FlatBox α) (w : ErasedValue ℝ) (v : FlatTensor ℝ),
      box? boxes r = some Br → r.read earlier = .ok w → flatOf w = some v → Encloses Br v)
    {C : List IR.Ref → Option (FlatBox α)} (hc : C refs.toList = some B)
    (hC : ∀ r, C [r] = some B → (box? boxes r >>= endpointsBox? hop) = some B)
    (h : op.invoke (refs.toList.mapM (·.read earlier)) = .ok outs) :
    ∀ v, (outs[0]? >>= flatOf) = some v → Encloses B v := by
  obtain ⟨rule, ruleR, hs, hsR, hnat, hmono⟩ := EndpointOp.rules (α := α) hop
  exact encloses_one hsR (fun hx hB => endpointsBox?_encloses hs hnat hmono hx hB) hpe hc hC h

variable [NonlinearBoundOps α] [LawfulNonlinearBoundOps α]

/-- The operators whose kind in `intervalRule` is not `unsupported`: the operators whose rule in
`ibp?` is proved sound here (`CROWN.Op.ibp?_encloses`), which are all the operators `ibp?` boxes
(`supported_of_ibp?`).

The operators that copy, move or select entries are detach, reshape, permute, slice, flip,
broadcast, indexAt, cat, pad, select, gather and embedding. The arithmetic maps are add, sub, mul,
neg, square, abs, maximum, minimum, fmax, fmin, atan2, hypot, fmod, remainder, copysign, mulDiv, its
tangent mulDivTangent, div with rounding `none` or `trunc` and clamp at tensor bounds. The other
elementwise maps are relu, gelu, sign, floor, ceil, round, trunc, frac, sinh, cosh, asinh, tan,
atan, asin, acos, erf, expm1, exp2, log1p, log2, log10, rsqrt, softplus and safeLogSoftplus. The
maps scale, leakyReLU, elu and clamp to frozen bounds at both ends take scalar parameters, and exp,
log, sqrt, reciprocal, tanh, sigmoid, silu, sin and cos use the backend's enclosures. The layers
are linear, matmul, scaledMatmul, contract, conv, layerNorm and batchNormRunning. Along axes there
are cumsum, softmax, logSoftmax, maskedSoftmax, pool with any `PoolOp`, mean, and reduce by sum,
max or min, each over any axes with either `keepdim`. The others are mseLoss and the samples rand
and bernoulli. An operator with an element parameter (`Op.Element`, `Op.NumericElement`) qualifies
only at the element `.scalar`, and an operator that takes a reduction order only in the left fold.
-/
def Supported (o : IR.Operator) : Prop :=
  (intervalRule o).kind ≠ .unsupported

end
end TorchLean.CROWN.Op.Directed

namespace TorchLean.CROWN.Op
noncomputable section
open TorchLean.Tensor
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
variable [NonlinearBoundOps α] [LawfulNonlinearBoundOps α]

omit [LawfulBoundOps α] [LawfulNonlinearBoundOps α] in
/-- Where `directed?` has no rule, a box of `ibp?` is the box of `shared?`. -/
theorem shared?_of_ibp? [Op.Capabilities α] {G : IR.Graph}
    {P : IR.Payload α} {boxes : Array (Option (FlatBox α))} {o : IR.Operator}
    {refs : List IR.Ref} {B : FlatBox α} (h : ibp? G P boxes o refs = some B)
    (hd : directed? G P boxes o refs = none) : shared? G P boxes o refs = some B := by
  unfold ibp? at h
  split at h
  · exact h
  all_goals simp only [hd, reduceCtorEq] at h

omit [LawfulBoundOps α] [LawfulNonlinearBoundOps α] in
/-- Where `shared?` has no rule, a box of `ibp?` is the box of `directed?`. -/
theorem directed?_of_ibp? [Op.Capabilities α] {G : IR.Graph}
    {P : IR.Payload α} {boxes : Array (Option (FlatBox α))} {o : IR.Operator}
    {refs : List IR.Ref} {B : FlatBox α} (h : ibp? G P boxes o refs = some B)
    (hs : shared? G P boxes o refs = none) : directed? G P boxes o refs = some B := by
  unfold ibp? at h
  split at h
  · simp only [hs, reduceCtorEq] at h
  all_goals first | exact h | simp only [reduceCtorEq] at h

end
end TorchLean.CROWN.Op

namespace TorchLean.CROWN.Op.Directed
open Tensor
open Graph
open CROWN.Directed MathFunctions
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
noncomputable section
variable [NonlinearBoundOps α] [LawfulNonlinearBoundOps α]

omit [LawfulBoundOps α] [LawfulNonlinearBoundOps α] in
/-- Every operator to which `ibp?` gives a box is a `Supported` operator: `ibp?` gives no box at
kind `unsupported`. -/
theorem supported_of_ibp? [Op.Capabilities α] {G : IR.Graph}
    {P : IR.Payload α} {boxes : Array (Option (FlatBox α))} {o : IR.Operator}
    {refs : List IR.Ref} {B : FlatBox α} (h : ibp? G P boxes o refs = some B) :
    Supported o := fun hk => by
  simp only [ibp?, hk, reduceCtorEq] at h

omit [NonlinearBoundOps α] [LawfulNonlinearBoundOps α] in
/-- A rule for operator nodes is sound: at every operator node whose references' boxes enclose the
flat values they read and whose references to rounded constants read their real values
(`ReadsRealConsts`), every box the rule returns encloses the flat value of the node's first output.
-/
def RuleEncloses (G : IR.Graph) (P : IR.Payload α) (Pr : IR.Payload ℝ)
    (rule : Array (Option (FlatBox α)) → IR.Operator → List IR.Ref → Option (FlatBox α)) :
    Prop :=
  ∀ (boxes : Array (Option (FlatBox α))) (inputs : List (ErasedValue ℝ))
    (earlier : Array (List (ErasedValue ℝ))) (id : Nat) (o : IR.Operator)
    (refs : Array IR.Ref) (B : FlatBox α) (outs : List (ErasedValue ℝ)),
    ReadsRealConsts G P earlier refs.toList →
    (∀ r ∈ refs.toList, ∀ (Br : FlatBox α) (w : ErasedValue ℝ) (v : FlatTensor ℝ),
      box? boxes r = some Br → r.read earlier = .ok w → flatOf w = some v → Encloses Br v) →
    rule boxes o refs.toList = some B →
    (IR.Node.op o refs).eval Pr inputs earlier id = .ok outs →
    ∀ v, (outs[0]? >>= flatOf) = some v → Encloses B v

omit [Storage α] [Context α] [BoundOps α] [NonlinearBoundOps α] [LawfulBoundOps α]
  [LawfulNonlinearBoundOps α] in
/-- At `ℝ`, the integer toward zero lies within 1 of its argument. -/
private theorem truncRound_mem (x : ℝ) :
    x - 1 ≤ (FloatLib.Floats.Formats.Flocq.truncRound x : ℝ) ∧
      (FloatLib.Floats.Formats.Flocq.truncRound x : ℝ) ≤ x + 1 := by
  unfold FloatLib.Floats.Formats.Flocq.truncRound
  split_ifs with h
  · exact ⟨(by linarith : x - 1 ≤ x).trans (Int.le_ceil x), (Int.ceil_lt_add_one x).le⟩
  · exact ⟨(Int.sub_one_lt_floor x).le, (Int.floor_le x).trans (by linarith)⟩

omit [Storage α] [Context α] [BoundOps α] [NonlinearBoundOps α] [LawfulBoundOps α]
  [LawfulNonlinearBoundOps α] in
private theorem floor_mem (x : ℝ) : x - 1 ≤ Rounding.floor x ∧ Rounding.floor x ≤ x + 1 := by
  rw [Rounding.floor_real]
  exact ⟨(Int.sub_one_lt_floor x).le, (Int.floor_le x).trans (by linarith)⟩

omit [Storage α] [Context α] [BoundOps α] [NonlinearBoundOps α] [LawfulBoundOps α]
  [LawfulNonlinearBoundOps α] in
private theorem ceil_mem (x : ℝ) : x - 1 ≤ Rounding.ceil x ∧ Rounding.ceil x ≤ x + 1 := by
  rw [Rounding.ceil_real]
  exact ⟨(by linarith : x - 1 ≤ x).trans (Int.le_ceil x), (Int.ceil_lt_add_one x).le⟩

omit [Storage α] [Context α] [BoundOps α] [NonlinearBoundOps α] [LawfulBoundOps α]
  [LawfulNonlinearBoundOps α] in
private theorem round_mem (x : ℝ) : x - 1 ≤ Rounding.round x ∧ Rounding.round x ≤ x + 1 := by
  rw [Rounding.round_real]
  have h1 := FloatLib.Floats.Formats.Flocq.nearestEven_is_nearest_integer x ⌊x⌋
  have h2 : |(⌊x⌋ : ℝ) - x| ≤ 1 := by
    rw [abs_le]; constructor <;> linarith [Int.floor_le x, Int.sub_one_lt_floor x]
  have h3 := abs_le.mp (h1.trans h2)
  exact ⟨by linarith [h3.1], by linarith [h3.2]⟩

omit [Storage α] [Context α] [BoundOps α] [NonlinearBoundOps α] [LawfulBoundOps α]
  [LawfulNonlinearBoundOps α] in
private theorem trunc_mem (x : ℝ) : x - 1 ≤ Rounding.trunc x ∧ Rounding.trunc x ≤ x + 1 := by
  rw [Rounding.trunc_real]
  exact truncRound_mem x

omit [Storage α] [Context α] [BoundOps α] [NonlinearBoundOps α] [LawfulBoundOps α]
  [LawfulNonlinearBoundOps α] in
private theorem frac_mem (x : ℝ) :
    -((1 : ℕ) : ℝ) ≤ Context.frac x ∧ Context.frac x ≤ ((1 : ℕ) : ℝ) := by
  rw [Context.frac_real]
  have := truncRound_mem x
  push_cast; constructor <;> linarith [this.1, this.2]

omit [Storage α] [Context α] [BoundOps α] [NonlinearBoundOps α] [LawfulBoundOps α]
  [LawfulNonlinearBoundOps α] in
private theorem arctan_mem (x : ℝ) :
    -((2 : ℕ) : ℝ) ≤ Real.arctan x ∧ Real.arctan x ≤ ((2 : ℕ) : ℝ) := by
  have := Real.neg_pi_div_two_lt_arctan x; have := Real.arctan_lt_pi_div_two x
  have := Real.pi_le_four; push_cast; constructor <;> linarith

omit [Storage α] [Context α] [BoundOps α] [NonlinearBoundOps α] [LawfulBoundOps α]
  [LawfulNonlinearBoundOps α] in
private theorem arcsin_mem (x : ℝ) :
    -((2 : ℕ) : ℝ) ≤ Real.arcsin x ∧ Real.arcsin x ≤ ((2 : ℕ) : ℝ) := by
  have := Real.neg_pi_div_two_le_arcsin x; have := Real.arcsin_le_pi_div_two x
  have := Real.pi_le_four; push_cast; constructor <;> linarith

omit [Storage α] [Context α] [BoundOps α] [NonlinearBoundOps α] [LawfulBoundOps α]
  [LawfulNonlinearBoundOps α] in
private theorem arccos_mem (x : ℝ) :
    -((0 : ℕ) : ℝ) ≤ Real.arccos x ∧ Real.arccos x ≤ ((4 : ℕ) : ℝ) := by
  have := Real.arccos_nonneg x; have := Real.arccos_le_pi x
  have := Real.pi_le_four; push_cast; constructor <;> linarith

omit [Storage α] [Context α] [BoundOps α] [NonlinearBoundOps α] [LawfulBoundOps α]
  [LawfulNonlinearBoundOps α] in
private theorem erf_mem (x : ℝ) :
    -((1 : ℕ) : ℝ) ≤ erf x ∧ erf x ≤ ((1 : ℕ) : ℝ) := by
  have := neg_one_lt_erf x; have := erf_lt_one x
  push_cast; constructor <;> linarith

end
end TorchLean.CROWN.Op.Directed

namespace TorchLean.CROWN.Op
noncomputable section
open TorchLean.CROWN.Op.Directed
open TorchLean.Tensor
open TorchLean.CROWN.Graph
open TorchLean.CROWN.Directed
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
variable [NonlinearBoundOps α] [LawfulNonlinearBoundOps α]

/-- At a lawful scalar `ibp?` is a sound rule (`RuleEncloses`). At an operator node, let each
reference's box enclose the flat value the reference reads, and each reference to a rounded constant
read that constant's real value (`ReadsRealConsts`). If the node evaluates on the real values its
references read, every box `ibp?` returns encloses the flat value of the node's first output. -/
theorem ibp?_encloses {G : IR.Graph} {P : IR.Payload α}
    {Pr : IR.Payload ℝ} :
    RuleEncloses G P Pr (ibp? G P) := by
  intro boxes inputs earlier _ o refs B outs hconsts hpe hc h
  have hrule := supported_of_ibp? hc
  obtain ⟨ins, outs', op⟩ := o
  cases op <;> (try cases ‹Op.Element›) <;> (try cases ‹Op.NumericElement›) <;>
    (try cases ‹Tensor.ReduceOrder›) <;>
    simp only [Supported, intervalRule.eq_def, ne_eq, ite_eq_right_iff, reduceCtorEq,
      imp_false, not_not, not_true_eq_false, not_false_eq_true] at hrule
  case tanh s =>
    exact encloses_bounds Op.rule?_tanh (fun _ => rfl) (fun _ => rfl)
      LawfulNonlinearBoundOps.encloses.tanh hpe hc (fun _ => id) h
  case sigmoid s =>
    exact encloses_bounds Op.rule?_sigmoid (fun _ => rfl) (F := Real.sigmoid)
      (fun z => by rw [Context.sigmoid_eq_inv_exp, Real.sigmoid_def])
      LawfulNonlinearBoundOps.encloses.sigmoid hpe hc (fun _ => id) h
  case sin s =>
    exact encloses_bounds Op.rule?_sin (fun _ => rfl) (fun _ => rfl)
      LawfulNonlinearBoundOps.encloses.sin hpe hc (fun _ => id) h
  case cos s =>
    exact encloses_bounds Op.rule?_cos (fun _ => rfl) (fun _ => rfl)
      LawfulNonlinearBoundOps.encloses.cos hpe hc (fun _ => id) h
  case exp s =>
    exact encloses_bounds Op.rule?_exp (fun _ => rfl) (fun _ => rfl)
      LawfulNonlinearBoundOps.encloses.exp hpe hc (fun _ => id) h
  case sqrt s policy =>
    cases policy
    · exact encloses_bounds Op.rule?_sqrt (F := Real.sqrt) (fun _ => rfl) (fun _ => rfl)
        LawfulNonlinearBoundOps.encloses.sqrt hpe hc (fun _ => id) h
    · exact encloses_bounds Op.rule?_sqrt_clampNegative (fun _ => rfl) MathFunctions.sqrt_max_zero
        LawfulNonlinearBoundOps.encloses.sqrt hpe hc (fun _ => id) h
  case reciprocal s =>
    exact encloses_bounds Op.rule?_reciprocal (fun _ => rfl) (fun z => one_div z) unaryEnclosure_inv
      hpe hc (fun _ => id) h
  case silu s =>
    exact encloses_unary Op.rule?_silu (fun _ => rfl)
      (F := fun x => x * Real.sigmoid x)
      (fun z => by
        rw [Activation.silu_eq_mul_sigmoid, Context.sigmoid_eq_inv_exp, Real.sigmoid_def])
      (fun hx hb => CROWN.FlatBox.silu?_encloses hx hb)
      hpe hc (fun _ hb => by
        obtain ⟨_, _ | ⟨hx, _ | _⟩, hT⟩ := readBoxes_eq_some (shared?_of_ibp? hb rfl)
        rw [hx]
        exact hT) h
  case relu s =>
    exact encloses_unary Op.rule?_relu (fun _ => rfl)
      (fun z => Activation.relu_zero_branch_eq_max z)
      (T := fun B => some (FlatBox.relu B))
      (fun hx hb => by obtain rfl := Option.some.inj hb; exact CROWN.FlatBox.relu_encloses hx)
      hpe hc (fun _ hb => by
        obtain ⟨_, _ | ⟨hx, _ | _⟩, hT⟩ := readBoxes_eq_some (shared?_of_ibp? hb rfl)
        rw [hx]
        exact hT) h
  case neg s =>
    exact encloses_unary Op.rule?_neg (fun _ => rfl) (F := fun x => -x) (fun _ => rfl)
      (T := fun B => some (FlatBox.neg B))
      (fun hx hb => by obtain rfl := Option.some.inj hb; exact CROWN.FlatBox.neg_encloses hx)
      hpe hc (fun r hb => Option.map_eq_bind.symm.trans
        (show (box? boxes r).map FlatBox.neg = some B from hb)) h
  case square s =>
    exact encloses_unary Op.rule?_square (fun _ => rfl) (F := fun x => x ^ 2)
      (fun z => (pow_two z).symm) (T := fun B => some (FlatBox.square B))
      (fun hx hb => by obtain rfl := Option.some.inj hb; exact CROWN.FlatBox.square_encloses hx)
      hpe hc (fun r hb => Option.map_eq_bind.symm.trans
        (show (box? boxes r).map FlatBox.square = some B from hb)) h
  case scale s =>
    exact encloses_param Op.rule?_scale (f := fun a z => z * a)
      (T := fun c => FlatBox.mapEnclosure? (scaleBounds c)) (fun _ _ => rfl) (fun _ _ => rfl)
      (fun hx hb => CROWN.FlatBox.mapEnclosure?_encloses (scaleBounds_enclosure _) hx hb) hconsts
          hpe hc
      (fun _ _ => id) h
  case leakyReLU s =>
    exact encloses_param Op.rule?_leakyReLU
      (f := fun a z => Activation.leakyReLU z a)
      (F := fun a z => if 0 < z then z else a * z)
      (T := fun c => FlatBox.mapEnclosure? (leakyReLUBounds c)) (fun _ _ => rfl)
      (fun a z => by unfold Activation.leakyReLU; split_ifs <;> rfl)
      (fun hx hb => CROWN.FlatBox.mapEnclosure?_encloses (leakyReLUBounds_enclosure _) hx hb)
          hconsts hpe hc
      (fun _ _ => id) h
  case clamp s bounds bound ties =>
    cases bounds <;> cases bound <;> simp at hrule
    · exact encloses_binary Op.rule?_clamp_below_tensor (f := Context.maximum)
        (fun x y => Tensor.clampBelowSelect_of_none (α := ℝ) rfl x y ties)
        (F := fun a b => max a b) (fun a b => Context.maximum_real a b)
        (T := FlatBox.zip? Box.maximum)
        (fun hx hy hb => FlatBox.zip?_encloses Box.maximum_encloses hx hy hb)
        hpe hc (fun _ _ hb => bind_box_pair (directed?_of_ibp? hb rfl)) h
    · exact encloses_binary Op.rule?_clamp_above_tensor (f := Context.minimum)
        (fun x y => Tensor.clampAboveSelect_of_none (α := ℝ) rfl x y ties)
        (F := fun a b => min a b) (fun a b => Context.minimum_real a b)
        (T := FlatBox.zip? Box.minimum)
        (fun hx hy hb => FlatBox.zip?_encloses Box.minimum_encloses hx hy hb)
        hpe hc (fun _ _ hb => bind_box_pair (directed?_of_ibp? hb rfl)) h
    · obtain ⟨⟨x, a, b, ⟨⟩⟩, ⟨rx, _, wx, hr, hreadx, hx, ra, _, wa, rfl, hreada, ha, rb, _, wb,
        rfl, hreadb, hb, rfl⟩, rfl⟩ := invoke_ok Op.rule?_clamp h
      rw [hr] at hc hpe hconsts
      have hc' : (do
          let a ← constAt? G P ra (.frozen [])
          let b ← constAt? G P rb (.frozen [])
          box? boxes rx >>= FlatBox.mapEnclosure?
            (clampBounds (Tensor.item a) (Tensor.item b))) = some B := hc
      simp only [Option.bind_eq_bind] at hc'
      obtain ⟨a', ha', hc'⟩ := Option.bind_eq_some_iff.mp hc'
      obtain ⟨b', hb', hc'⟩ := Option.bind_eq_some_iff.mp hc'
      obtain ⟨Bx, hBx, hT⟩ := Option.bind_eq_some_iff.mp hc'
      obtain rfl := read_constAt?_carrier hconsts (by simp) ha' hreada ha
      obtain rfl := read_constAt?_carrier hconsts (by simp) hb' hreadb hb
      refine encloses_out ?_
      simp only [realCarrier, item_map, Tensor.clamp_full_real]
      exact encloses_map (fun _ => rfl) (encloses_read hpe (by simp) hBx hreadx hx)
        fun hg => CROWN.FlatBox.mapEnclosure?_encloses (clampBounds_enclosure _ _) hg hT
    · obtain ⟨⟨x, lo, hi, ⟨⟩⟩, ⟨r₁, _, w₁, hr, hread₁, hx₁, r₂, _, w₂, rfl, hread₂, hx₂, r₃, _, w₃,
        rfl, hread₃, hx₃, rfl⟩, rfl⟩ := invoke_ok Op.rule?_clamp_tensor h
      rw [hr] at hc hpe
      obtain ⟨B₁, B₂, B₃, hB₁, hB₂, hB₃, hB⟩ := bind_box_triple
        (T := fun B₁ B₂ B₃ => FlatBox.zip? Box.maximum B₁ B₂ >>= (FlatBox.zip? Box.minimum · B₃))
        (directed?_of_ibp? hc rfl)
      obtain ⟨M, hM, hB⟩ := Option.bind_eq_some_iff.mp hB
      refine encloses_out ?_
      simp only [Tensor.clampSelect_of_none (α := ℝ) rfl]
      exact encloses_zipWith3 (f := Context.clamp) (F := fun a b c => min (max a b) c)
        (fun a b c => Context.clamp_real a b c) (encloses_read hpe (by simp) hB₁ hread₁ hx₁)
        (encloses_read hpe (by simp) hB₂ hread₂ hx₂) (encloses_read hpe (by simp) hB₃ hread₃ hx₃)
        fun hg hh hk => FlatBox.zip?_encloses Box.minimum_encloses
          (FlatBox.zip?_encloses Box.maximum_encloses hg hh hM) hk hB
  case elu s =>
    obtain ⟨⟨x, a, sc, t, ⟨⟩⟩, ⟨rx, _, wx, hr, hreadx, hx, ra, _, wa, rfl, hreada, ha, rs, _, ws,
      rfl, hreads, hs, rt, _, wt, rfl, hreadt, ht, rfl⟩, rfl⟩ := invoke_ok Op.rule?_elu h
    rw [hr] at hc hpe hconsts
    have hc' : (do
        let a ← constAt? G P ra (.frozen [])
        let s ← constAt? G P rs (.frozen [])
        let t ← constAt? G P rt (.frozen [])
        box? boxes rx >>= FlatBox.mapEnclosure?
          (eluBounds (Tensor.item a) (Tensor.item s) (Tensor.item t))) = some B := hc
    simp only [Option.bind_eq_bind] at hc'
    obtain ⟨a', ha', hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨s', hs', hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨t', ht', hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨Bx, hBx, hT⟩ := Option.bind_eq_some_iff.mp hc'
    obtain rfl := read_constAt?_carrier hconsts (by simp) ha' hreada ha
    obtain rfl := read_constAt?_carrier hconsts (by simp) hs' hreads hs
    obtain rfl := read_constAt?_carrier hconsts (by simp) ht' hreadt ht
    refine encloses_out ?_
    simp only [realCarrier, item_map]
    exact encloses_map (fun z => by unfold Activation.elu; rw [Context.expm1_eq_exp_sub_one])
      (encloses_read hpe (by simp) hBx hreadx hx)
      fun hg => CROWN.FlatBox.mapEnclosure?_encloses (eluBounds_enclosure _ _ _) hg hT
  case gelu s approximate =>
    cases approximate
    · exact encloses_bounds (Op.rule?_gelu_none (α := ℝ) (s := s))
        (F := fun z => z * ((1 / 2 : ℚ) : ℝ) *
          (1 + Erf.erf (z * MathFunctions.sqrt ((1 / 2 : ℚ) : ℝ))))
        (fun _ => rfl)
        (fun _ => by
          simp only [GELUApproximation.Formula.value, Context.geluErf, Context.isInf_real,
            Bool.false_eq_true, ↓reduceIte]; rfl)
        (zeroHullBounds_enclosure gelu_mem_real) hpe hc (fun _ => id) h
    · exact encloses_bounds Op.rule?_gelu (fun _ => rfl) (fun _ => rfl)
        (zeroHullBounds_enclosure Activation.geluTanh_mem_real) hpe hc (fun _ => id) h
  case sinh s =>
    exact encloses_bounds Op.rule?_sinh (fun _ => rfl) (fun _ => rfl) sinhBounds_enclosure
      hpe hc (fun _ => id) h
  case cosh s =>
    exact encloses_bounds Op.rule?_cosh (fun _ => rfl) (fun _ => rfl) coshBounds_enclosure
      hpe hc (fun _ => id) h
  case logSoftmax s dim =>
    exact encloses_one (Op.rule?_logSoftmax dim)
      (T := coordwiseBox? (s := s) (t := s) (logSoftmaxEntry dim))
      (fun hx hB => coordwiseBox?_encloses hx
        (fun _ _ hlh c _ hb => logSoftmaxEntry_encloses dim hlh c hb) hB)
      hpe hc (fun _ => id) h
  case cumsum s dim =>
    exact encloses_one (Op.rule?_cumsum dim)
      (T := coordwiseBox? (s := s) (t := s) (cumsumBounds dim))
      (fun hx hB => coordwiseBox?_encloses hx
        (fun _ _ hlh c _ hb => cumsumBounds_encloses dim hlh c hb) hB)
      hpe hc (fun _ => id) h
  case select s =>
    obtain ⟨⟨c, x, y, ⟨⟩⟩, ⟨rc, _, wc, hr, -, -, rx, _, wx, rfl, hreadx, hx, ry, _, wy, rfl, hready,
      hy, rfl⟩, rfl⟩ := invoke_ok Op.rule?_select h
    rw [hr] at hc hpe
    obtain ⟨Bx, By, hBx, hBy, hB⟩ :=
      bind_box_pair (T := fun B₁ B₂ => (B₁.combine .hull B₂).toOption) hc
    exact encloses_out (hull_select_encloses c (encloses_read hpe (by simp) hBx hreadx hx)
      (encloses_read hpe (by simp) hBy hready hy) hB)
  case pad s low high interior =>
    exact encloses_two (Op.rule?_pad low high interior) (T := padBox? (s := s) low high interior)
      (fun hx hv hB => padBox?_encloses low high interior hx hv hB)
      hpe hc (fun _ _ hb => bind_box_pair hb) h
  case gather s t dims batchDims hg =>
    obtain ⟨⟨x, idx, ⟨⟩⟩, ⟨rx, _, wx, hr, hreadx, hx, ri, _, wi, rfl, -, -, rfl⟩, rfl⟩ :=
      invoke_ok (Op.rule?_gather dims batchDims hg) h
    rw [hr] at hc hpe
    have hc' : (box? boxes rx >>= gatherBox? hg) = some B := hc
    obtain ⟨Bx, hBx, hB⟩ := Option.bind_eq_some_iff.mp hc'
    exact encloses_out (gatherBox?_encloses hg _ _ _ (encloses_read hpe (by simp) hBx hreadx hx) hB)
  case embedding num dim t =>
    obtain ⟨⟨x, idx, ⟨⟩⟩, ⟨rx, _, wx, hr, hreadx, hx, ri, _, wi, rfl, -, -, rfl⟩, rfl⟩ :=
      invoke_ok Op.rule?_embedding h
    rw [hr] at hc hpe
    have hc' : (box? boxes rx >>= gatherBox? (s := [num, dim]) (t := t)
        (dims := Shape.selectDims [num, dim] ⟨0, Nat.zero_lt_two⟩)
        (batchDims := Shape.noBatch [num, dim] t)
        ⟨List.nodup_singleton _, List.nodup_nil, fun _ h => nomatch h⟩) = some B := hc
    obtain ⟨Bx, hBx, hB⟩ := Option.bind_eq_some_iff.mp hc'
    exact encloses_out
      (gatherBox?_encloses _ _ _ rfl (encloses_read hpe (by simp) hBx hreadx hx) hB)
  case sign s =>
    exact encloses_bounds Op.rule?_sign (fun _ => rfl) (fun _ => rfl) signBounds_enclosure
      hpe hc (fun _ => id) h
  case floor s =>
    exact encloses_bounds (Op.rule?_floor (α := ℝ) (s := s)) (fun _ => rfl) (fun _ => rfl)
      (withinOneBounds_enclosure floor_mem) hpe hc (fun _ => id) h
  case ceil s =>
    exact encloses_bounds (Op.rule?_ceil (α := ℝ) (s := s)) (fun _ => rfl) (fun _ => rfl)
      (withinOneBounds_enclosure ceil_mem) hpe hc (fun _ => id) h
  case round s =>
    exact encloses_bounds (Op.rule?_round (α := ℝ) (s := s)) (fun _ => rfl) (fun _ => rfl)
      (withinOneBounds_enclosure round_mem) hpe hc (fun _ => id) h
  case trunc s =>
    exact encloses_bounds (Op.rule?_trunc (α := ℝ) (s := s)) (fun _ => rfl) (fun _ => rfl)
      (withinOneBounds_enclosure trunc_mem) hpe hc (fun _ => id) h
  case frac s =>
    exact encloses_bounds (Op.rule?_frac (α := ℝ) (s := s)) (fun _ => rfl) (fun _ => rfl)
      (rangeBounds_enclosure frac_mem) hpe hc (fun _ => id) h
  case atan s =>
    exact encloses_bounds (Op.rule?_atan (α := ℝ) (s := s)) (fun _ => rfl) (F := Real.arctan)
      (fun _ => rfl) (rangeBounds_enclosure arctan_mem) hpe hc (fun _ => id) h
  case asin s =>
    exact encloses_bounds (Op.rule?_asin (α := ℝ) (s := s)) (fun _ => rfl) (F := Real.arcsin)
      (fun _ => rfl) (unitRangeBounds_enclosure arcsin_mem) hpe hc (fun _ => id) h
  case acos s =>
    exact encloses_bounds (Op.rule?_acos (α := ℝ) (s := s)) (fun _ => rfl) (F := Real.arccos)
      (fun _ => rfl) (unitRangeBounds_enclosure arccos_mem) hpe hc (fun _ => id) h
  case erf s =>
    exact encloses_bounds (Op.rule?_erf (α := ℝ) (s := s)) (fun _ => rfl)
        (F := TorchLean.erf)
      (fun _ => rfl) (rangeBounds_enclosure erf_mem) hpe hc (fun _ => id) h
  case expm1 s =>
    exact encloses_bounds Op.rule?_expm1 (fun _ => rfl) (F := fun z => Real.exp z - 1)
      Context.expm1_eq_exp_sub_one expm1Bounds_enclosure hpe hc (fun _ => id) h
  case exp2 s =>
    exact encloses_bounds Op.rule?_exp2 (fun _ => rfl) (F := fun z => (2 : ℝ) ^ z) (fun _ => rfl)
      exp2Bounds_enclosure hpe hc (fun _ => id) h
  case asinh s =>
    exact encloses_bounds Op.rule?_asinh (fun _ => rfl) (F := Real.arsinh) (fun _ => rfl)
      asinhBounds_enclosure hpe hc (fun _ => id) h
  case tan s =>
    exact encloses_bounds Op.rule?_tan (fun _ => rfl) (F := Real.tan) (fun _ => rfl)
      tanBounds_enclosure hpe hc (fun _ => id) h
  case log1p s =>
    exact encloses_bounds Op.rule?_log1p (fun _ => rfl) (F := fun z => Real.log (1 + z))
      Context.log1p_eq_log_one_add log1pBounds_enclosure hpe hc (fun _ => id) h
  case log2 s =>
    exact encloses_bounds Op.rule?_log2 (fun _ => rfl) (F := Real.logb ((2 : ℕ) : ℝ))
      (fun z => by rw [Context.log2_real, Nat.cast_ofNat]) (logbBounds_enclosure 2)
      hpe hc (fun _ => id) h
  case log10 s =>
    exact encloses_bounds Op.rule?_log10 (fun _ => rfl) (F := Real.logb ((10 : ℕ) : ℝ))
      (fun z => by rw [Context.log10_real, Nat.cast_ofNat]) (logbBounds_enclosure 10)
      hpe hc (fun _ => id) h
  case rsqrt s =>
    exact encloses_bounds Op.rule?_rsqrt (fun _ => rfl) (F := fun z => 1 / Real.sqrt z)
      (fun _ => rfl) rsqrtBounds_enclosure hpe hc (fun _ => id) h
  case fmax s =>
    exact encloses_binary Op.rule?_fmax (f := Context.fmax) (fun _ _ => rfl)
      (F := fun a b => max a b) (fun a b => Context.fmax_real a b)
      (T := FlatBox.zip? Box.maximum)
      (fun hx hy hb => FlatBox.zip?_encloses Box.maximum_encloses hx hy hb)
      hpe hc (fun _ _ hb => bind_box_pair hb) h
  case fmin s =>
    exact encloses_binary Op.rule?_fmin (f := Context.fmin) (fun _ _ => rfl)
      (F := fun a b => min a b) (fun a b => Context.fmin_real a b)
      (T := FlatBox.zip? Box.minimum)
      (fun hx hy hb => FlatBox.zip?_encloses Box.minimum_encloses hx hy hb)
      hpe hc (fun _ _ hb => bind_box_pair hb) h
  case div s rounding =>
    rcases hrule with rfl | rfl
    · exact encloses_binary (Op.rule?_div (α := ℝ) (s := s)) (fun _ _ => rfl)
        (fun _ _ => rfl) (T := binaryBox? NonlinearBoundOps.divBounds)
        (fun hx hy hb => binaryBox?_encloses LawfulNonlinearBoundOps.encloses.div hx hy hb)
        hpe hc (fun _ _ hb => bind_box_pair hb) h
    · refine encloses_two (Op.rule?_div_trunc (α := ℝ) (s := s))
        (T := fun B₁ B₂ => binaryBox? NonlinearBoundOps.divBounds B₁ B₂ >>=
          FlatBox.mapEnclosure? withinOneBounds)
        (fun {x₁ x₂ B₁ B₂ B} hx₁ hx₂ hB => ?_) hpe hc (fun _ _ hb => bind_box_pair hb) h
      obtain ⟨Q, hQ, hB⟩ := Option.bind_eq_some_iff.mp hB
      have hq : Encloses Q (Graph.flatOfSome ⟨s, Tensor.zipWith (· / ·) x₁ x₂⟩) :=
        encloses_zipWith (fun _ _ => rfl) hx₁ hx₂
          fun hg hh => binaryBox?_encloses LawfulNonlinearBoundOps.encloses.div hg hh hQ
      -- Over the reals the forward is the truncated quotient, which the box of the truncation
      -- encloses.
      refine (congrArg (fun t : Tensor ℝ s => Encloses B (Graph.flatOfSome ⟨s, t⟩))
        (Tensor.copysign_floorDivide_abs_real x₁ x₂)).mpr ?_
      exact encloses_map (f := Rounding.trunc) (fun _ => rfl) hq
        fun hg => CROWN.FlatBox.mapEnclosure?_encloses (withinOneBounds_enclosure trunc_mem) hg hB
  case atan2 s =>
    exact encloses_binary (Op.rule?_atan2 (α := ℝ) (s := s)) (fun _ _ => rfl)
      (fun _ _ => rfl)
      (T := binaryBox? (fun a _ => rangeBounds 4 4 a))
      (fun hx hy hb => binaryBox?_encloses atan2Range_enclosure hx hy hb)
      hpe hc (fun _ _ hb => bind_box_pair hb) h
  case hypot s =>
    exact encloses_binary Op.rule?_hypot (fun _ _ => rfl) (fun _ _ => rfl)
      (T := binaryBox? hypotBounds)
      (fun hx hy hb => binaryBox?_encloses hypotBounds_enclosure hx hy hb)
      hpe hc (fun _ _ hb => bind_box_pair hb) h
  case mulDiv s =>
    obtain ⟨⟨x₁, x₂, x₃, ⟨⟩⟩, ⟨r₁, _, w₁, hr, hread₁, hx₁, r₂, _, w₂, rfl, hread₂, hx₂, r₃, _, w₃,
      rfl, hread₃, hx₃, rfl⟩, rfl⟩ := invoke_ok Op.rule?_mulDiv h
    rw [hr] at hc hpe
    obtain ⟨B₁, B₂, B₃, hB₁, hB₂, hB₃, hB⟩ := bind_box_triple (T := ternaryBox? mulDivBounds) hc
    exact encloses_out (encloses_zipWith3 (fun _ _ _ => rfl)
      (encloses_read hpe (by simp) hB₁ hread₁ hx₁) (encloses_read hpe (by simp) hB₂ hread₂ hx₂)
      (encloses_read hpe (by simp) hB₃ hread₃ hx₃)
      fun hg hh hk => ternaryBox?_encloses mulDivBounds_enclosure hg hh hk hB)
  case mulDivTangent s =>
    obtain ⟨⟨x₁, x₂, x₃, x₄, x₅, x₆, ⟨⟩⟩, ⟨r₁, _, w₁, hr, hread₁, hx₁, r₂, _, w₂, rfl, hread₂, hx₂,
      r₃, _, w₃, rfl, hread₃, hx₃, r₄, _, w₄, rfl, hread₄, hx₄, r₅, _, w₅, rfl, hread₅, hx₅, r₆, _,
      w₆, rfl, hread₆, hx₆, rfl⟩, rfl⟩ := invoke_ok Op.rule?_mulDivTangent h
    rw [hr] at hc hpe
    have hc' : (do
        mulDivTangentBox? (← box? boxes r₁) (← box? boxes r₂) (← box? boxes r₃)
          (← box? boxes r₄) (← box? boxes r₅) (← box? boxes r₆)) = some B := hc
    obtain ⟨B₁, hB₁, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨B₂, hB₂, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨B₃, hB₃, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨B₄, hB₄, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨B₅, hB₅, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨B₆, hB₆, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    exact encloses_out (encloses_mulDivTangent (encloses_read hpe (by simp) hB₁ hread₁ hx₁)
      (encloses_read hpe (by simp) hB₂ hread₂ hx₂) (encloses_read hpe (by simp) hB₃ hread₃ hx₃)
      (encloses_read hpe (by simp) hB₄ hread₄ hx₄) (encloses_read hpe (by simp) hB₅ hread₅ hx₅)
      (encloses_read hpe (by simp) hB₆ hread₆ hx₆) hc')
  case contract s t dims batchDims hct =>
    exact encloses_two (Op.rule?_contract dims batchDims hct) (T := contractBox? hct)
      (fun hx hy hB => contractBox?_encloses hct hx hy hB)
      hpe hc (fun _ _ hb => bind_box_pair hb) h
  case fmod s =>
    exact encloses_binary (Op.rule?_fmod (α := ℝ) (s := s)) (fun _ _ => rfl)
      (fun _ _ => rfl)
      (T := binaryBox? (nonzeroDivisor? fun a _ => zeroHullBounds a))
      (fun hx hy hb =>
        binaryBox?_encloses (nonzeroDivisor?_enclosure fmodBounds_enclosure) hx hy hb)
      hpe hc (fun _ _ hb => bind_box_pair hb) h
  case remainder s =>
    exact encloses_binary (Op.rule?_remainder (α := ℝ) (s := s)) (fun _ _ => rfl)
      (fun _ _ => rfl)
      (T := binaryBox? (nonzeroDivisor? fun a b => symBounds
        (Context.maximum (Interval.absUpper a.lo a.hi) (Interval.absUpper b.lo b.hi))))
      (fun hx hy hb =>
        binaryBox?_encloses (nonzeroDivisor?_enclosure remainderBounds_enclosure) hx hy hb)
      hpe hc (fun _ _ hb => bind_box_pair hb) h
  case copysign s =>
    exact encloses_binary Op.rule?_copysign (fun _ _ => rfl) (fun _ _ => rfl)
      (T := binaryBox? (fun a _ => symBounds (Interval.absUpper a.lo a.hi)))
      (fun hx hy hb => binaryBox?_encloses copysignBounds_enclosure hx hy hb)
      hpe hc (fun _ _ hb => bind_box_pair hb) h
  case log s =>
    exact encloses_unary Op.rule?_log (fun _ => rfl) (fun _ => rfl)
      (T := fun B => if (List.finRange B.dim).all fun i => decide (0 < B.box.lo.getScalar i) then
        FlatBox.mapEnclosure? NonlinearBoundOps.logBounds B else none)
      (fun hx hb => by
        split at hb
        · exact CROWN.FlatBox.mapEnclosure?_encloses LawfulNonlinearBoundOps.encloses.log hx hb
        · cases hb)
      hpe hc (fun _ => id) h
  case add s =>
    exact encloses_binary Op.rule?_add (fun _ _ => rfl) (fun _ _ => rfl)
      (T := FlatBox.zip? Box.add)
      (fun hx hy hb => FlatBox.zip?_encloses Box.add_encloses hx hy hb)
      hpe hc (fun _ _ hb => by
        obtain ⟨_, _ | ⟨h₁, _ | ⟨h₂, _ | _⟩⟩, hT⟩ := readBoxes_eq_some (shared?_of_ibp? hb rfl)
        exact ⟨_, _, h₁, h₂, hT⟩) h
  case sub s =>
    exact encloses_binary Op.rule?_sub (fun _ _ => rfl) (fun _ _ => rfl)
      (T := FlatBox.zip? Box.sub)
      (fun hx hy hb => FlatBox.zip?_encloses Box.sub_encloses hx hy hb)
      hpe hc (fun _ _ hb => by
        obtain ⟨_, _ | ⟨h₁, _ | ⟨h₂, _ | _⟩⟩, hT⟩ := readBoxes_eq_some (shared?_of_ibp? hb rfl)
        exact ⟨_, _, h₁, h₂, hT⟩) h
  case mul s =>
    exact encloses_binary Op.rule?_mul (fun _ _ => rfl) (fun _ _ => rfl)
      (T := FlatBox.zip? Box.mul) (fun hx hy hb => FlatBox.zip?_encloses Box.mul_encloses hx hy hb)
      hpe hc (fun _ _ hb => by
        obtain ⟨_, _ | ⟨h₁, _ | ⟨h₂, _ | _⟩⟩, hT⟩ := readBoxes_eq_some (shared?_of_ibp? hb rfl)
        exact ⟨_, _, h₁, h₂, hT⟩) h
  case matmul bA bB b m n p lv rv hl hr hA hB =>
    obtain ⟨⟨x₁, x₂, ⟨⟩⟩, ⟨r₁, _, w₁, hrefs, hread₁, hx₁, r₂, _, w₂, rfl, hread₂, hx₂, rfl⟩, rfl⟩ :=
      invoke_ok (Op.rule?_matmul lv rv hl hr hA hB) h
    rw [hrefs] at hc hpe
    obtain ⟨_, _ | ⟨h₁, _ | ⟨h₂, _ | _⟩⟩, hc'⟩ := readBoxes_eq_some (shared?_of_ibp? hc rfl)
    obtain rfl := FlatBox.matmul?_eq_some hc'
    have e₁ := encloses_read hpe (by simp) h₁ hread₁ hx₁
    have e₂ := encloses_read hpe (by simp) h₂ hread₂ hx₂
    intro v hv
    have hv' : v = ⟨(matmulLayout lv rv bA bB b m n p).outShape.size,
        IR.MatmulDims.matmulFlat (matmulLayout lv rv bA bB b m n p)
          (flatOfSome ⟨_, x₁⟩).tensor (flatOfSome ⟨_, x₂⟩).tensor⟩ := by
      simp only [List.getElem?_cons_zero, Option.bind_eq_bind, Option.bind_some, flatOf_value,
        Option.some.injEq] at hv
      rw [← hv]
      exact flatOfSome_matmul hl hr hA hB x₁ x₂
    subst hv'
    have hm := FlatBox.matmul_encloses (matmulLayout lv rv bA bB b m n p) e₁ e₂
    rw [Directed.pointVector_getAtOrZero, Directed.pointVector_getAtOrZero] at hm
    exact hm
  case scaledMatmul bA bB b m n p lv rv hl hr hA hB =>
    obtain ⟨⟨x₁, x₂, x₃, ⟨⟩⟩, ⟨r₁, _, w₁, hrefs, hread₁, hx₁, r₂, _, w₂, rfl, hread₂, hx₂, r₃, _,
      w₃, rfl, hread₃, hx₃, rfl⟩, rfl⟩ := invoke_ok (Op.rule?_scaledMatmul lv rv hl hr hA hB) h
    rw [hrefs] at hc hpe
    obtain ⟨_, _ | ⟨h₁, _ | ⟨h₂, _ | ⟨h₃, _ | _⟩⟩⟩, hc'⟩ :=
      readBoxes_eq_some (shared?_of_ibp? hc rfl)
    obtain ⟨W, hW, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨scale, hs, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain rfl := FlatBox.matmul?_eq_some hW
    obtain rfl := Option.some.inj hc'
    have e₁ := encloses_read hpe (by simp) h₁ hread₁ hx₁
    have e₂ := encloses_read hpe (by simp) h₂ hread₂ hx₂
    have e₃ := hpe r₃ (by simp) _ w₃ (flatOfSome ⟨[], x₃⟩) h₃ hread₃
      ((flatOf_of_read (Or.inr (Or.inl rfl)) hx₃).trans rfl)
    intro v hv
    have hv' : v = ⟨(matmulLayout lv rv bA bB b m n p).outShape.size,
        Tensor.map (fun z => z * getAtOrZero (flatOfSome ⟨[], x₃⟩).tensor [0])
          (IR.MatmulDims.matmulFlat (matmulLayout lv rv bA bB b m n p)
            (flatOfSome ⟨_, x₁⟩).tensor (flatOfSome ⟨_, x₂⟩).tensor)⟩ := by
      simp only [List.getElem?_cons_zero, Option.bind_eq_bind, Option.bind_some, flatOf_value,
        Option.some.injEq] at hv
      rw [← hv]
      exact flat_scaledMatmul hl hr hA hB x₁ x₂ x₃
    subst hv'
    have hm := FlatBox.matmul_encloses (matmulLayout lv rv bA bB b m n p) e₁ e₂
    rw [Directed.pointVector_getAtOrZero, Directed.pointVector_getAtOrZero] at hm
    refine (FlatBox.scale_encloses hm (FlatBox.scalar?_encloses e₃ hs)).congr fun i => ?_
    simp only [Tensor.getAtOrZero_eq_getScalar, Tensor.getScalar_map]
  case cat s dim sizes =>
    obtain ⟨values, xs, rule, -, hin, hx, hs, -, rfl⟩ := Op.invoke_eq_ok h
    rw [Op.rule?_cat] at hs
    cases hs
    obtain ⟨bs, hbs, hB⟩ := readBoxes_eq_some (shared?_of_ibp? hc rfl)
    replace hbs : refs.toList.mapM (box? boxes) = some bs := List.mapM_eq_some_iff_forall₂.mpr hbs
    have hvals : ∀ r ∈ refs.toList, ∀ w, r.read earlier = .ok w →
        box? (runValues earlier) r = flatOf w := fun r hr w hread =>
      box?_runValues (out_eq_zero_of_mapM_box? hbs r hr) hread
    have hfs := mapM_box?_cat dim sizes (readsAs_of_ofErased hin hx) hvals
    refine encloses_out ?_
    refine encloses_cat hB (flat_cat dim sizes _ _ _) fun i Bp vp hBp hvp => ?_
    rw [List.getElem?_toArray] at hBp hvp
    obtain ⟨r, hr, hrB⟩ := mapM_getElem? hbs i Bp hBp
    obtain ⟨r', hr', hrv⟩ := mapM_getElem? hfs i vp hvp
    rw [hr] at hr'
    cases hr'
    have hmem := List.mem_of_getElem? hr
    obtain ⟨w, hw⟩ := read_of_mapM (f := (·.read earlier)) (fun r y hy => ⟨y, hy⟩) hin r hmem
    exact hpe r hmem Bp w vp hrB hw ((hvals r hmem w hw).symm.trans hrv)
  case conv s k r dims stride padLow padHigh dilation groups L x y hlead hx hy valid =>
    obtain ⟨⟨Kr, br, xt, ⟨⟩⟩, ⟨rK, _, wK, hr, hreadK, hxK, rb, _, wb, rfl, hreadb, hxb, rx, _, wx,
      rfl, hreadx, hxx, rfl⟩, rfl⟩ :=
      invoke_ok (Op.rule?_conv dims stride padLow padHigh dilation groups hlead hx hy valid) h
    rw [hr] at hc hpe hconsts
    obtain ⟨_, _ | ⟨hX, _ | _⟩, hc'⟩ := readBoxes_eq_some (shared?_of_ibp? hc rfl)
    obtain ⟨K, hK, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨b, hb, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain rfl := read_constAt? hconsts (by simp) hK hreadK hxK
    obtain rfl := read_constAt? hconsts (by simp) hb hreadb hxb
    refine encloses_out ?_
    -- Without the goal as expected type, `rule?_conv` fixes the rule before any unification.
    have hB := encloses_conv hc' xt (encloses_read hpe (by simp) hX hreadx hxx)
      (Op.rule?_conv dims stride padLow padHigh dilation groups hlead hx hy valid)
    exact hB
  case detach s =>
    obtain ⟨⟨x, ⟨⟩⟩, ⟨r, _, w, hr, hread, hx, rfl⟩, rfl⟩ := invoke_ok Op.rule?_detach h
    rw [hr] at hc hpe
    obtain ⟨_, _ | ⟨hB', _ | _⟩, hc⟩ := readBoxes_eq_some (shared?_of_ibp? hc rfl)
    have hc : box? boxes r = some B := hB'.trans hc
    intro v hv
    simp only [List.getElem?_cons_zero, Option.bind_eq_bind, Option.bind_some] at hv
    exact hpe r (by simp) B w v hc hread ((flatOf_of_read (Or.inr (Or.inr rfl)) hx).trans hv)
  case reshape s t hst =>
    obtain ⟨⟨x, ⟨⟩⟩, ⟨r, _, w, hr, hread, hx, rfl⟩, rfl⟩ := invoke_ok (Op.rule?_reshape hst) h
    rw [hr] at hc hpe
    have hB := encloses_read hpe (by simp) (show box? boxes r = some B from hc) hread hx
    refine encloses_out ⟨hB.1.trans hst, fun i => ?_⟩
    have hi := hB.2 (Fin.cast hst.symm i)
    simp only [Graph.flatOfSome, Tensor.reshape_vector_reshape, getAtOrZero_eqRec] at hi ⊢
    exact hi
  case permute s perm out hout =>
    exact encloses_endpoints (.permute perm out hout) hpe hc
      (fun _ hb => directed?_of_ibp? hb rfl) h
  case slice s dims starts stops steps hv =>
    exact encloses_endpoints (.slice dims starts stops steps hv) hpe hc
      (fun _ hb => directed?_of_ibp? hb rfl) h
  case flip s dims =>
    exact encloses_endpoints (.flip dims) hpe hc (fun _ hb => directed?_of_ibp? hb rfl) h
  case broadcast s t dims hb =>
    exact encloses_endpoints (.broadcast dims hb) hpe hc (fun _ hb => directed?_of_ibp? hb rfl) h
  case indexAt s dim index =>
    exact encloses_endpoints (.indexAt dim index) hpe hc (fun _ hb => directed?_of_ibp? hb rfl) h
  case linear L n m =>
    obtain ⟨⟨Wr, br, x, ⟨⟩⟩, ⟨rW, _, vW, hr, hreadW, hxW, rb, _, vb, rfl, hreadb, hxb, rx, _, vx,
      rfl, hreadx, hxx, rfl⟩, rfl⟩ := invoke_ok (Option.some_get Op.rule?_linear_isSome).symm h
    rw [hr] at hc hpe hconsts
    obtain ⟨_, _ | ⟨hX, _ | _⟩, hc'⟩ := readBoxes_eq_some (shared?_of_ibp? hc rfl)
    obtain ⟨W, hW, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨b, hb, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain rfl := read_constAt? hconsts (by simp) hW hreadW hxW
    obtain rfl := read_constAt? hconsts (by simp) hb hreadb hxb
    have hx := encloses_read hpe (by simp) hX hreadx hxx
    intro v hv
    rw [Op.rule?_linear_forward] at hv
    simp only [List.getElem?_cons_zero, Option.bind_eq_bind, Option.bind_some, flatOf_value,
      Option.some.injEq] at hv
    subst hv
    have hm : (L ++ [m]).size = L.size * m := by simp [Shape.size_append]
    have hn : (L ++ [n]).size = L.size * n := by simp [Shape.size_append]
    have henc := CROWN.FlatBox.linear?_encloses
      (p := { inDim := n, outDim := m, layer := { weight := W, bias := b } })
      (g := fun i => getAtOrZero (Graph.flatOfSome ⟨L ++ [m],
        Linear.batchForward L ⟨Tensor.map value W, Tensor.map value b⟩ x⟩).tensor [i])
      (rowEncloses_width hn hx) (fun r i => flat_linear W b x r i) hc'
    exact rowEncloses_width hm.symm henc
  case pool s op window ceilMode =>
    obtain ⟨⟨x, ⟨⟩⟩, ⟨r, _, w, hr, hread, hx, rfl⟩, rfl⟩ :=
      invoke_ok (Op.rule?_pool op window ceilMode) h
    rw [hr] at hc hpe
    refine encloses_out ?_
    dsimp only
    obtain rfl | hop | ⟨c, rfl⟩ : op = .sum ∨ (op = .max ∨ op = .min) ∨ ∃ c, op = .avg c := by
      cases op <;> simp
    · have hc' : (box? boxes r >>= coordwiseBox? (s := s)
          (t := s.pool window ceilMode)
          fun lo hi o => some (poolSumBounds lo hi o)) = some B := hc
      obtain ⟨Bx, hBx, hB⟩ := Option.bind_eq_some_iff.mp hc'
      refine coordwiseBox?_encloses (encloses_read hpe (by simp) hBx hread hx) ?_ hB
      intro lo hi hlh o b hb
      obtain rfl := Option.some.inj hb
      rw [Tensor.pool_sum_apply]
      exact poolSumBounds_encloses hlh o
    · obtain ⟨Bx, hBx, hB⟩ := Option.bind_eq_some_iff.mp hc
      exact poolBox?_encloses hop (encloses_read hpe (by simp) hBx hread hx) hB
    · have hc' : (box? boxes r >>= coordwiseBox? (s := s)
          (t := s.pool window ceilMode) fun lo hi o => do
            let sum ← Interval.ofFiniteEndpoints? (poolSumBounds lo hi o)
            let count ← Interval.ofFiniteEndpoints? (Interval.ofNat (Tensor.poolCount c o))
            NonlinearBoundOps.divBounds sum count >>= Interval.ofFiniteEndpoints?) =
          some B := hc
      obtain ⟨Bx, hBx, hB⟩ := Option.bind_eq_some_iff.mp hc'
      refine coordwiseBox?_encloses (encloses_read hpe (by simp) hBx hread hx) ?_ hB
      intro lo hi hlh o b hb
      obtain ⟨sum, hsum, hb₁⟩ := Option.bind_eq_some_iff.mp hb
      obtain ⟨count, hcount, hb₂⟩ := Option.bind_eq_some_iff.mp hb₁
      obtain ⟨q, hq, hb₃⟩ := Option.bind_eq_some_iff.mp hb₂
      clear hb hb₁ hb₂
      obtain rfl := Interval.ofFiniteEndpoints?_eq_of_eq_some hsum
      obtain rfl := Interval.ofFiniteEndpoints?_eq_of_eq_some hcount
      obtain rfl := Interval.ofFiniteEndpoints?_eq_of_eq_some hb₃
      rw [Tensor.pool_avg_apply, Context.divNat_real]
      have hs := poolSumBounds_encloses hlh o
      have hn := Interval.ofNat_encloses (α := α) (Tensor.poolCount c o)
      exact LawfulNonlinearBoundOps.encloses.div hq hs hn
  case batchNormRunning s dim =>
    obtain ⟨values, xs, rule, -, hin, hxs, hs, -, rfl⟩ := Op.invoke_eq_ok h
    rw [Op.rule?_batchNormRunning] at hs
    cases hs
    obtain ⟨x, g, bt, mn, vr, ep, ⟨⟩⟩ := xs
    obtain ⟨rx, _, vx, hr, hreadx, hxx, rg, _, vg, rfl, hreadg, hxg, rb, _, vb, rfl, hreadb, hxb,
      rm, _, vm, rfl, hreadm, hxm, rv, _, vv, rfl, hreadv, hxv, re, _, ve, rfl, hreade, hxe,
      rfl⟩ := readsAs_of_ofErased hin hxs
    rw [hr] at hc hpe hconsts
    have hc' : (do
        let gamma ← constAt? G P rg (.value [s.extent dim])
        let beta ← constAt? G P rb (.value [s.extent dim])
        let mean ← constAt? G P rm (.frozen [s.extent dim])
        let var ← constAt? G P rv (.frozen [s.extent dim])
        let epsilon ← constAt? G P re (.frozen [])
        let B ← box? boxes rx
        let d ← Tensor.sequenceFinM fun k : Fin (s.extent dim) =>
          batchNormDenominator? (mean.getScalar k) (var.getScalar k)
            (gamma.getScalar k) (beta.getScalar k) (Tensor.item epsilon)
        coordwiseBox? (s := s) (t := s) (fun lo hi c =>
          let k := Shape.Coord.get c dim
          batchNormBounds (mean.getScalar k) (gamma.getScalar k) (beta.getScalar k) (d k)
            ⟨lo c, hi c⟩) B) = some B := hc
    simp only [Option.bind_eq_bind] at hc'
    obtain ⟨gamma, hgamma, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨beta, hbeta, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨mean, hmean, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨var, hvar, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨epsilon, hepsilon, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨Bx, hBx, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨d, hd, hB⟩ := Option.bind_eq_some_iff.mp hc'
    obtain rfl := read_constAt?_carrier hconsts (by simp) hgamma hreadg hxg
    obtain rfl := read_constAt?_carrier hconsts (by simp) hbeta hreadb hxb
    obtain rfl := read_constAt?_carrier hconsts (by simp) hmean hreadm hxm
    obtain rfl := read_constAt?_carrier hconsts (by simp) hvar hreadv hxv
    obtain rfl := read_constAt?_carrier hconsts (by simp) hepsilon hreade hxe
    refine encloses_out ?_
    dsimp only
    refine coordwiseBox?_encloses (encloses_read hpe (by simp) hBx hreadx hxx) ?_ hB
    intro lo hi hlh c b hb
    rw [Tensor.batchNorm_running_apply, Context.orFinite_eq_self _ (Context.isFinite_real _),
      BatchNorm.runningStd_eq (Context.isFinite_real _)]
    simp only [realCarrier, getScalar_map, item_map, MathFunctions.sqrt_real]
    exact batchNormBounds_encloses (hlh c)
      (batchNormDenominator?_encloses (Tensor.sequenceFinM_get_of_eq_some hd _)) hb
  case layerNorm rows w _ normalized _ _ hnormalized _ =>
    obtain ⟨values, xs, rule, -, hin, hxs, hs, -, rfl⟩ := Op.invoke_eq_ok h
    rw [Op.rule?_layerNorm] at hs
    cases hs
    obtain ⟨x, g, bt, ep, ⟨⟩⟩ := xs
    obtain ⟨rx, _, vx, hr, hreadx, hxx, rg, _, vg, rfl, hreadg, hxg, rb, _, vb, rfl, hreadb, hxb,
      re, _, ve, rfl, hreade, hxe, rfl⟩ := readsAs_of_ofErased hin hxs
    rw [hr] at hc hpe hconsts
    have hc' : (do
        let gamma ← constAt? G P rg (.value normalized)
        let beta ← constAt? G P rb (.value normalized)
        let epsilon ← constAt? G P re (.frozen [])
        let B ← box? boxes rx
        layerNormBox? rows w (Tensor.reshape gamma [w] (Shape.size_eq_vector hnormalized))
          (Tensor.reshape beta [w] (Shape.size_eq_vector hnormalized)) (Tensor.item epsilon) B) =
          some B := hc
    simp only [Option.bind_eq_bind] at hc'
    obtain ⟨gamma, hgamma, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨beta, hbeta, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨epsilon, hepsilon, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨Bx, hBx, hB⟩ := Option.bind_eq_some_iff.mp hc'
    obtain rfl := read_constAt?_carrier hconsts (by simp) hgamma hreadg hxg
    obtain rfl := read_constAt?_carrier hconsts (by simp) hbeta hreadb hxb
    obtain rfl := read_constAt?_carrier hconsts (by simp) hepsilon hreade hxe
    have hx := encloses_read hpe (by simp) hBx hreadx hxx
    refine encloses_out ?_
    dsimp only
    rw [encloses_flat_reshape]
    simp only [realCarrier, item_map, ← Tensor.map_reshape]
    exact layerNormBox?_encloses ((encloses_flat_reshape _).mpr hx) hB
  case reduce s op dims keepdim hop =>
    rcases hrule with rfl | rfl | rfl
    rotate_left
    · exact encloses_endpoints (.reduce (.inl rfl) dims keepdim hop) hpe hc
        (fun _ hb => directed?_of_ibp? hb rfl) h
    · exact encloses_endpoints (.reduce (.inr rfl) dims keepdim hop) hpe hc
        (fun _ hb => directed?_of_ibp? hb rfl) h
    obtain ⟨⟨x, ⟨⟩⟩, ⟨r, _, w, hr, hread, hx, rfl⟩, rfl⟩ :=
      invoke_ok (Op.rule?_reduce .sum dims keepdim hop) h
    rw [hr] at hc hpe
    refine encloses_out ?_
    dsimp only
    have hc' : (box? boxes r >>= coordwiseBox? (s := s) (t := s.reduce dims keepdim)
        fun lo hi o => some (reduceSumBounds lo hi o)) = some B := hc
    obtain ⟨Bx, hBx, hB⟩ := Option.bind_eq_some_iff.mp hc'
    refine coordwiseBox?_encloses (encloses_read hpe (by simp) hBx hread hx) ?_ hB
    intro lo hi hlh o b hb
    obtain rfl := Option.some.inj hb
    rw [Tensor.reduce_sum_apply]
    exact reduceSumBounds_encloses hlh o
  case mean s dims keepdim =>
    obtain ⟨⟨x, ⟨⟩⟩, ⟨r, _, w, hr, hread, hx, rfl⟩, rfl⟩ :=
      invoke_ok (Op.rule?_mean dims keepdim) h
    rw [hr] at hc hpe
    refine encloses_out ?_
    dsimp only
    have hc' : (box? boxes r >>= coordwiseBox? (s := s) (t := s.reduce dims keepdim)
        fun lo hi o => do
          let sum ← Interval.ofFiniteEndpoints? (reduceSumBounds lo hi o)
          let count ← Interval.ofFiniteEndpoints?
            (Interval.ofNat (Tensor.meanDenominator (s.selectAxes dims)))
          NonlinearBoundOps.divBounds sum count >>= Interval.ofFiniteEndpoints?) = some B := hc
    obtain ⟨Bx, hBx, hB⟩ := Option.bind_eq_some_iff.mp hc'
    refine coordwiseBox?_encloses (encloses_read hpe (by simp) hBx hread hx) ?_ hB
    intro lo hi hlh o b hb
    obtain ⟨sum, hsum, hb₁⟩ := Option.bind_eq_some_iff.mp hb
    obtain ⟨count, hcount, hb₂⟩ := Option.bind_eq_some_iff.mp hb₁
    obtain ⟨q, hq, hb₃⟩ := Option.bind_eq_some_iff.mp hb₂
    clear hb hb₁ hb₂
    obtain rfl := Interval.ofFiniteEndpoints?_eq_of_eq_some hsum
    obtain rfl := Interval.ofFiniteEndpoints?_eq_of_eq_some hcount
    obtain rfl := Interval.ofFiniteEndpoints?_eq_of_eq_some hb₃
    dsimp only [Tensor.mean]
    rw [Tensor.map_apply, Tensor.reduce_sum_apply, Context.divNat_real]
    have hs := reduceSumBounds_encloses hlh o
    have hn := Interval.ofNat_encloses (α := α) (Tensor.meanDenominator (s.selectAxes dims))
    exact LawfulNonlinearBoundOps.encloses.div hq hs hn

  case abs s =>
    exact encloses_unary Op.rule?_abs (fun _ => rfl) (F := fun x => |x|) (fun _ => rfl)
      (T := fun B => some (FlatBox.abs B))
      (fun hx hb => by obtain rfl := Option.some.inj hb; exact CROWN.FlatBox.abs_encloses hx)
      hpe hc (fun r hb => Option.map_eq_bind.symm.trans
        (show (box? boxes r).map FlatBox.abs = some B from hb)) h
  case maximum s =>
    exact encloses_binary Op.rule?_maximum (f := Context.maximum) (fun _ _ => rfl)
      (F := fun a b => max a b) (fun a b => Context.maximum_real a b)
      (T := FlatBox.zip? Box.maximum)
      (fun hx hy hb => FlatBox.zip?_encloses Box.maximum_encloses hx hy hb)
      hpe hc (fun _ _ hb => bind_box_pair (directed?_of_ibp? hb rfl)) h
  case minimum s =>
    exact encloses_binary Op.rule?_minimum (f := Context.minimum) (fun _ _ => rfl)
      (F := fun a b => min a b) (fun a b => Context.minimum_real a b)
      (T := FlatBox.zip? Box.minimum)
      (fun hx hy hb => FlatBox.zip?_encloses Box.minimum_encloses hx hy hb)
      hpe hc (fun _ _ hb => bind_box_pair (directed?_of_ibp? hb rfl)) h
  case softplus s tail =>
    cases tail
    · obtain ⟨⟨x, beta, ⟨⟩⟩, ⟨r₁, _, w₁, hr, hread₁, hx, r₂, _, w₂, rfl, hread₂, hb, rfl⟩, rfl⟩ :=
        invoke_ok Op.rule?_softplus h
      rw [hr] at hc hpe
      obtain ⟨_, _ | ⟨h₁, _ | ⟨h₂, _ | _⟩⟩, hc'⟩ := readBoxes_eq_some (shared?_of_ibp? hc rfl)
      have hBb := hpe r₂ (by simp) _ w₂ (Graph.flatOfSome ⟨[], beta⟩) h₂ hread₂
        ((flatOf_of_read (Or.inr (Or.inl rfl)) hb).trans rfl)
      have h0 : getAtOrZero (Graph.flatOfSome ⟨[], beta⟩).tensor [0] = beta.item :=
        Tensor.getAtOrZero_reshape_linearize beta PUnit.unit
      refine encloses_out ?_
      refine encloses_map (F := fun z => Activation.softplusWith z
          (getAtOrZero (Graph.flatOfSome ⟨[], beta⟩).tensor [0])) (fun z => ?_)
        (encloses_read hpe (by simp) h₁ hread₁ hx)
        fun hg => CROWN.FlatBox.softplusWith?_encloses hg hBb hc'
      rw [h0]
    · obtain ⟨⟨x, beta, t, ⟨⟩⟩, ⟨r₁, _, w₁, hr, hread₁, hx, r₂, _, w₂, rfl, hread₂, hb, _, _, _,
        rfl, -, -, rfl⟩, rfl⟩ := invoke_ok Op.rule?_softplus_linear h
      rw [hr] at hc hpe
      obtain ⟨_, _ | ⟨h₁, _ | ⟨h₂, _ | ⟨-, _ | _⟩⟩⟩, hc'⟩ :=
        readBoxes_eq_some (shared?_of_ibp? hc rfl)
      obtain ⟨S, hS, hc'⟩ := Option.bind_eq_some_iff.mp hc'
      have hBb := hpe r₂ (by simp) _ w₂ (Graph.flatOfSome ⟨[], beta⟩) h₂ hread₂
        ((flatOf_of_read (Or.inr (Or.inl rfl)) hb).trans rfl)
      have h0 : getAtOrZero (Graph.flatOfSome ⟨[], beta⟩).tensor [0] = beta.item :=
        Tensor.getAtOrZero_reshape_linearize beta PUnit.unit
      refine encloses_out ?_
      refine encloses_map (F := fun z => Activation.softplusThreshold z
          (getAtOrZero (Graph.flatOfSome ⟨[], beta⟩).tensor [0]) t.item) (fun z => ?_)
        (encloses_read hpe (by simp) h₁ hread₁ hx)
        fun hg => CROWN.FlatBox.softplusThreshold_encloses t.item hg hBb hS hc'
      rw [h0]
  case safeLogSoftplus s =>
    obtain ⟨⟨x, e, ⟨⟩⟩, ⟨r₁, _, w₁, hr, hread₁, hx, r₂, _, w₂, rfl, hread₂, he, rfl⟩, rfl⟩ :=
      invoke_ok Op.rule?_safeLogSoftplus h
    rw [hr] at hc hpe
    obtain ⟨_, _ | ⟨h₁, _ | ⟨h₂, _ | _⟩⟩, hc'⟩ := readBoxes_eq_some (shared?_of_ibp? hc rfl)
    have hBe := hpe r₂ (by simp) _ w₂ (Graph.flatOfSome ⟨[], e⟩) h₂ hread₂
      ((flatOf_of_read (Or.inr (Or.inl rfl)) he).trans rfl)
    have h0 : getAtOrZero (Graph.flatOfSome ⟨[], e⟩).tensor [0] = e.item :=
      Tensor.getAtOrZero_reshape_linearize e PUnit.unit
    refine encloses_out ?_
    refine encloses_map (F := fun z => Real.log (Real.log (1 + Real.exp z) +
        getAtOrZero (Graph.flatOfSome ⟨[], e⟩).tensor [0])) (fun z => ?_)
      (encloses_read hpe (by simp) h₁ hread₁ hx)
      fun hg => CROWN.FlatBox.safeLogSoftplus?_encloses hg hBe hc'
    rw [h0, ← Activation.softplus_eq_log_one_add_exp]
    rfl
  case mseLoss s reduction =>
    cases reduction
    · exact encloses_two (Op.rule?_mseLoss .mean)
        (T := fun y t => (FlatBox.zip? Box.sub y t).bind fun d =>
            CROWN.Box.mean? (FlatBox.square d))
        (fun {y t _ _ _} hy ht hB => by
          obtain ⟨d, hd, hB⟩ := Option.bind_eq_some_iff.mp hB
          exact CROWN.Box.mean?_encloses
            (CROWN.FlatBox.square_encloses (FlatBox.zip?_encloses Box.sub_encloses hy ht hd))
            (flat_mseLoss y t) hB)
        hpe hc (fun _ _ hb => bind_box_pair hb) h
    · exact encloses_two (Op.rule?_mseLoss .sum)
        (T := fun y t => (FlatBox.zip? Box.sub y t).bind fun d =>
            some (Box.sum (FlatBox.square d)))
        (fun {y t _ _ _} hy ht hB => by
          obtain ⟨d, hd, hB⟩ := Option.bind_eq_some_iff.mp hB
          obtain rfl := Option.some.inj hB
          have hsq := CROWN.FlatBox.square_encloses
            (FlatBox.zip?_encloses Box.sub_encloses hy ht hd)
          refine CROWN.Box.sum_encloses (rowEncloses_width hsq.1.symm hsq) ?_
          rw [flat_mseLoss_sum]
          exact (Fin.sum_congr' (fun i : Fin s.size =>
            (getAtOrZero (Graph.flatOfSome ⟨s, y⟩).tensor [i.val] -
              getAtOrZero (Graph.flatOfSome ⟨s, t⟩).tensor [i.val]) ^ 2) hsq.1).symm)
        hpe hc (fun _ _ hb => bind_box_pair hb) h
  case softmax s dim =>
    obtain ⟨⟨x, ⟨⟩⟩, ⟨r, _, w, hr, hread, hx, rfl⟩, rfl⟩ := invoke_ok (Op.rule?_softmax dim) h
    rw [hr] at hc hpe
    have hc' : (do
        let B ← box? boxes r
        finiteBox? B
        if B.dim = s.size then some (FlatBox.softmax s dim none) else none) = some B := hc
    simp only [Option.bind_eq_bind] at hc'
    obtain ⟨Bx, -, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨_, -, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    split at hc'
    · obtain rfl := Option.some.inj hc'
      exact encloses_out (softmax_encloses dim none x)
    · cases hc'
  case maskedSoftmax s dim =>
    obtain ⟨⟨x, m, ⟨⟩⟩, ⟨r, _, _, hr, -, -, rm, _, wm, rfl, hreadm, hm, rfl⟩, rfl⟩ :=
      invoke_ok (Op.rule?_maskedSoftmax dim) h
    rw [hr] at hc hconsts
    have hc' : (do
        let B ← box? boxes r
        let allowed ← constAt? G P rm (.bool s)
        finiteBox? B
        if B.dim = s.size then some (FlatBox.softmax s dim (some allowed)) else none) =
          some B := hc
    simp only [Option.bind_eq_bind] at hc'
    obtain ⟨Bx, -, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨allowed, hallowed, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    obtain ⟨_, -, hc'⟩ := Option.bind_eq_some_iff.mp hc'
    split at hc'
    · obtain rfl : m = allowed := read_constAt?_carrier hconsts (by simp) hallowed hreadm hm
      obtain rfl := Option.some.inj hc'
      exact encloses_out (softmax_encloses dim (some m) x)
    · cases hc'
  case rand s key =>
    obtain ⟨values, xs, rule, -, hin, hxs, hs, -, rfl⟩ := Op.invoke_eq_ok h
    rw [Op.rule?_rand] at hs
    cases hs
    have hr : refs.toList = [] := readsAs_of_ofErased hin hxs
    rw [hr] at hc
    have hc' : some (unitBox (α := α) s.size) = some B := hc
    obtain rfl := Option.some.inj hc'
    refine encloses_out (encloses_of_coord rfl fun c => ?_)
    have hsupport := Random.uniform_mem_Ico key c
    simp only [unitBox, getAtOrZero_eq_getScalar, getScalar_full,
      LawfulBoundOps.toReal_zero (α := α), LawfulBoundOps.toReal_one (α := α)]
    exact ⟨hsupport.1, hsupport.2.le⟩
  case bernoulli s key =>
    obtain ⟨⟨p, ⟨⟩⟩, ⟨r, _, -, hr, -, -, rfl⟩, rfl⟩ := invoke_ok (Op.rule?_bernoulli key) h
    rw [hr] at hc
    have hc' : some (unitBox (α := α) s.size) = some B := hc
    obtain rfl := Option.some.inj hc'
    refine encloses_out (encloses_of_coord rfl fun c => ?_)
    have hsupport := Random.bernoulli_mem_Icc key p.item c
    simp only [unitBox, getAtOrZero_eq_getScalar, getScalar_full,
      LawfulBoundOps.toReal_zero (α := α), LawfulBoundOps.toReal_one (α := α)]
    exact Set.mem_Icc.mp hsupport

end
end TorchLean.CROWN.Op

namespace TorchLean.CROWN.Op.Directed
open Tensor
open Graph
open CROWN.Directed MathFunctions
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
noncomputable section
variable [NonlinearBoundOps α] [LawfulNonlinearBoundOps α]

omit [NonlinearBoundOps α] [LawfulNonlinearBoundOps α] in
/-- The flat tensor of a real value is the flat tensor of the rounded value read through
`toReal`. -/
theorem flatOf_realValue (v : ErasedValue α) :
    flatOf (realValue v) = (flatOf v).map fun t => ⟨t.shape, Tensor.map value t.tensor⟩ := by
  have hr : ∀ {t : Shape} (z : Tensor α t),
      Tensor.reshape (Tensor.map value z) [t.size] (Shape.size_vector _).symm =
        Tensor.map value (Tensor.reshape z [t.size] (Shape.size_vector _).symm) := by
    intro t z
    exact (Tensor.map_reshape _ _ _).symm
  obtain ⟨⟨d, s⟩, x⟩ := v
  cases d <;> (try cases ‹Port.Role›) <;> simp [realValue, realCarrier, flatOf, hr]

omit [NonlinearBoundOps α] [LawfulNonlinearBoundOps α] in
/-- In a successful real run on a payload holding the reals of the rounded constants, every
reference of a node to a rounded constant reads that constant's real value. -/
theorem readsRealConsts_of_run {G : IR.Graph} {P : IR.Payload α} {Pr : IR.Payload ℝ}
    (hP : RealPayload Pr P) {inputs : List (ErasedValue ℝ)}
    {values : Array (List (ErasedValue ℝ))} (hrun : G.run Pr inputs = .ok values)
    {pre : Array (List (ErasedValue ℝ))} {j : Nat}
    (hagree : ∀ k, k < j → pre[k]? = values[k]?) (hsize : pre.size = j) (refs : List IR.Ref) :
    ReadsRealConsts G P pre refs := by
  intro r _ w hw h0 v hv
  have hnode : ∃ q, G.nodes[r.node]? = some (.const q) := by
    unfold constValue? at hv
    split at hv
    · exact ⟨_, by assumption⟩
    · cases hv
  obtain ⟨q, hq⟩ := hnode
  obtain ⟨_, outs, -, -, heval, hout⟩ := IR.Graph.run_step hrun hq
  obtain ⟨w', hw', rfl⟩ := constValue?_of_eval hq heval
  have hpre := (hagree r.node (hsize ▸ IR.Ref.read_lt hw)).trans hout
  rw [constValue?_real hP, hv, Option.map_some] at hw'
  obtain rfl := (Option.some.inj hw').symm
  unfold IR.Ref.read at hw
  rw [hpre, h0] at hw
  exact (Except.ok.inj hw).symm

omit [NonlinearBoundOps α] [LawfulNonlinearBoundOps α] in
/-- On any table of boxes, the box `step?` gives a node under a sound rule (`RuleEncloses`) encloses
the node's flat value in a successful real run on a payload holding the reals of the rounded
constants, when every seed box encloses the graph input its input node reads and the table's box at
each reference of the node to an earlier node encloses the flat value there. -/
theorem step?_encloses (G : IR.Graph) (P : IR.Payload α) (Pr : IR.Payload ℝ)
    {rule : Array (Option (FlatBox α)) → IR.Operator → List IR.Ref → Option (FlatBox α)}
    (hrule : RuleEncloses G P Pr rule) (seeds : Nat → Option (FlatBox α))
    (inputs : List (ErasedValue ℝ)) (values : Array (List (ErasedValue ℝ)))
    (hP : RealPayload Pr P)
    (hin : ∀ id k p, G.nodes[id]? = some (.input k p) → ∀ B, seeds id = some B →
      ∀ x y v, inputs[k]? = some x → p.read x = .ok y → flatOf ⟨p, y⟩ = some v → Encloses B v)
    (hrun : G.run Pr inputs = .ok values) (tbl : Array (Option (FlatBox α))) (id : Nat)
    (hparents : ∀ o refs, G.nodes[id]? = some (.op o refs) → ∀ r ∈ refs.toList, r.node < id →
      ∀ (B : FlatBox α) (v : FlatTensor ℝ),
          box? tbl r = some B → box? (runValues values) r = some v →
        Encloses B v)
    (B : FlatBox α) (v : FlatTensor ℝ) (hstep : step? G P rule seeds tbl id = some B)
    (hv : runValue? values id = some v) : Encloses B v := by
  obtain ⟨n, hn⟩ : ∃ n, G.nodes[id]? = some n := by
    cases hn : G.nodes[id]? with
    | none => simp [step?, hn] at hstep
    | some n => exact ⟨n, rfl⟩
  obtain ⟨pre, outs, hsize, hagree, heval, hout⟩ := IR.Graph.run_step hrun hn
  rw [runValue?_eq hout] at hv
  unfold step? at hstep
  replace hstep := (Option.filter_eq_some_iff.mp hstep).1
  rw [hn] at hstep
  cases n with
  | input k p =>
      obtain ⟨x, y, hx, hy, rfl⟩ := input_eval heval
      exact hin id k p hn B (Option.filter_eq_some_iff.mp hstep).1 x y v hx hy hv
  | const p =>
      obtain ⟨w, hw, rfl⟩ := constValue?_of_eval hn heval
      rw [constValue?_real hP] at hw
      obtain ⟨u, hu, rfl⟩ := Option.map_eq_some_iff.mp hw
      simp only [List.getElem?_cons_zero, Option.bind_eq_bind, Option.bind_some,
        flatOf_realValue] at hv
      simp only [hu, Option.bind_eq_bind, Option.bind_some] at hstep
      obtain ⟨t, ht, rfl⟩ := Option.map_eq_some_iff.mp hv
      rw [ht, Option.map_some] at hstep
      obtain rfl := Option.some.inj hstep
      refine ⟨rfl, fun i => ?_⟩
      simp only [getAtOrZero_eq_getScalar, getScalar_map]
      exact ⟨le_rfl, le_rfl⟩
  | op o refs =>
      simp only at hstep
      split at hstep
      · rename_i hall
        have h0 : ∀ r ∈ refs.toList, r.out = 0 := by
          intro r hr
          have hr' : r ∈ refs := by simpa using hr
          obtain ⟨i, hi, rfl⟩ := Array.getElem_of_mem hr'
          simpa using Array.all_eq_true.mp hall i hi
        refine hrule tbl inputs pre id o refs B outs
          (readsRealConsts_of_run hP hrun hagree hsize refs.toList)
              (fun r hr Br w u hBr hread hu => ?_)
          hstep heval v hv
        have hlt : r.node < id := hsize ▸ IR.Ref.read_lt hread
        exact hparents o refs hn r hr hlt Br u hBr
          ((box?_runValues (h0 r hr) (IR.Ref.read_of_agree hagree hsize hread)).trans hu)
      · cases hstep

omit [NonlinearBoundOps α] [LawfulNonlinearBoundOps α] in
/-- Under a sound rule (`RuleEncloses`), every box of a table whose entry at each node is the
`step?` of the rule on a table agreeing with it below the node encloses the flat value of its node
in a successful real run on a payload holding the reals of the rounded constants, when every seed
box encloses the graph input its input node reads. -/
theorem encloses_of_step (G : IR.Graph) (P : IR.Payload α) (Pr : IR.Payload ℝ)
    {rule : Array (Option (FlatBox α)) → IR.Operator → List IR.Ref → Option (FlatBox α)}
    (hrule : RuleEncloses G P Pr rule) (seeds : Nat → Option (FlatBox α))
    (inputs : List (ErasedValue ℝ)) (values : Array (List (ErasedValue ℝ)))
    (hP : RealPayload Pr P)
    (hin : ∀ id k p, G.nodes[id]? = some (.input k p) → ∀ B, seeds id = some B →
      ∀ x y v, inputs[k]? = some x → p.read x = .ok y → flatOf ⟨p, y⟩ = some v → Encloses B v)
    (hrun : G.run Pr inputs = .ok values) (tbl : Array (Option (FlatBox α)))
    (htbl : ∀ id, id < G.nodes.size → ∃ T : Array (Option (FlatBox α)),
      (∀ j, j < id → T[j]? = tbl[j]?) ∧ tbl[id]! = step? G P rule seeds T id) :
    ∀ id, id < G.nodes.size → ∀ (B : FlatBox α) (v : FlatTensor ℝ),
      tbl[id]! = some B → runValue? values id = some v → Encloses B v := by
  intro id
  induction id using Nat.strong_induction_on with
  | _ k ih =>
    intro hk B v hB hv
    obtain ⟨T, hT, hstep⟩ := htbl k hk
    refine step?_encloses G P Pr hrule seeds inputs values hP hin hrun T k
      (fun o refs hn r hr hlt Br u hBr hu => ?_) B v (hstep.symm.trans hB) hv
    have hbox : box? T r = box? tbl r := by unfold box?; rw [hT r.node hlt]
    rw [hbox] at hBr
    exact ih r.node hlt (lt_trans hlt hk) Br u (getElem!_of_box? hBr)
      ((join_runValues values r.node).symm.trans (join_of_box? hu))

/-- Every box of the rounded forward pass at a lawful scalar encloses the flat value of its node in
a successful real run on a payload holding the reals of the rounded constants. The only other
premise is that the seed boxes enclose the graph inputs their input nodes read, with none on the
operators, the parents' shapes or the node order. -/
theorem encloses_of_run (G : IR.Graph) (P : IR.Payload α) (Pr : IR.Payload ℝ)
    (seeds : Nat → Option (FlatBox α)) (inputs : List (ErasedValue ℝ))
    (values : Array (List (ErasedValue ℝ))) (hP : RealPayload Pr P)
    (hin : ∀ id k p, G.nodes[id]? = some (.input k p) → ∀ B, seeds id = some B →
      ∀ x y v, inputs[k]? = some x → p.read x = .ok y → flatOf ⟨p, y⟩ = some v → Encloses B v)
    (hrun : G.run Pr inputs = .ok values) :
    ∀ id, id < G.nodes.size → ∀ (B : FlatBox α) (v : FlatTensor ℝ),
      (runIBP G P seeds)[id]! = some B → runValue? values id = some v → Encloses B v :=
  encloses_of_step G P Pr ibp?_encloses seeds inputs values hP hin hrun (runIBP G P seeds)
    fun _ hid => by unfold runIBP; exact ⟨_, tabulate_getElem! hid⟩

end

end TorchLean.CROWN.Op.Directed
