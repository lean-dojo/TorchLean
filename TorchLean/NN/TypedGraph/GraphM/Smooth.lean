/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.TypedGraph.GraphM.FDeriv
public import TorchLean.NN.Op.Attention
public import TorchLean.NN.Op.LayerNorm
public import TorchLean.NN.Op.Layout
public import TorchLean.NN.Op.Loss
public import TorchLean.NN.Op.Matmul
public import TorchLean.NN.Op.Pointwise.Everywhere
public import TorchLean.NN.Op.Pointwise.Domain
public import TorchLean.NN.Op.Pointwise.Binary
public import TorchLean.NN.Op.Pointwise.ForwardMode
public import TorchLean.NN.Op.Reduce
public import TorchLean.NN.Op.Select
public import TorchLean.NN.Op.Softmax

/-!
# Smooth operators

Each theorem here states that one operator is smooth over `ℝ` (`Op.Smooth`): at every capability
record its rule has no alias rule, and at every input its value map has a derivative whose adjoint
is its pullback. Each proof is the operator's `derivative` certificate read through
`Op.Rule.HasPullbackAt.of_cert_nested`, for value inputs followed by inputs of other kinds, such as
a frozen scale or an index tensor, with the certificate on the nested L2 product of the value
inputs (`Tensor.NestedL2`), or through `of_cert_parts` for inputs that are a family over a list,
such as those of `cat`, on the L2 product of their components (`CtxVec.partsCLM`). A builder that
records only these operators on value inputs keeps smoothness
(`TypedGraph.GraphM.KeepsSmooth.apply_smooth`), and its reverse pass is the adjoint of the
derivative of its output.

`matmul`, `scaledMatmul` and `mean` are smooth in every order that covers the reduced fiber, and
`attentionFromScores` and the fused `multiheadAttention` at every mask. `layerNorm` is smooth where
its epsilon is positive, so its node takes an epsilon datum positive in every environment
(`TypedGraph.GraphM.KeepsSmooth.apply_layerNorm`). The exact `gelu` is not smooth over every
capability record, since its rule evaluates the record's `erf`, and `sqrt` and `reciprocal` are not
differentiable everywhere; their nodes take the certificate at the values they read
(`TypedGraph.GraphM.KeepsSmooth.apply`).
-/

@[expose] public section

namespace TorchLean

noncomputable section

/-- The tensors of a flattened context of the value inputs `l.map (Port.value ∘ g)`, read into the
L2 product of their family by position. -/
def CtxVec.partsCLM {ι : Type} (g : ι → Shape) : (l : List ι) →
    CtxVec (Port.valueShapes (l.map fun i => Port.value (g i))) →L[ℝ]
      PiLp 2 (fun j : Fin l.length => Tensor ℝ (g (l.get j)))
  | [] => 0
  | i :: l =>
      (PiLp.continuousLinearEquiv 2 ℝ _).symm.toContinuousLinearMap ∘L
        ContinuousLinearMap.pi (Fin.cases
          (motive := fun j => Vec (Shape.size (g i) +
              Tape.contextSize (Port.valueShapes (l.map fun i => Port.value (g i)))) →L[ℝ]
            Tensor ℝ (g ((i :: l).get j)))
          ((Tensor.toVecₗᵢ (g i)).symm.toContinuousLinearEquiv.toContinuousLinearMap ∘L
            ContinuousLinearMap.fst ℝ _ _ ∘L
              (EuclideanSpace.finAddEquivProd (𝕜 := ℝ)).toContinuousLinearMap)
          fun k => PiLp.proj 2 (fun j : Fin l.length => Tensor ℝ (g (l.get j))) k ∘L
            partsCLM g l ∘L ContinuousLinearMap.snd ℝ _ _ ∘L
              (EuclideanSpace.finAddEquivProd (𝕜 := ℝ)).toContinuousLinearMap)

theorem CtxVec.partsCLM_cons_zero {ι : Type} (g : ι → Shape) (i : ι) (l : List ι)
    (v : CtxVec (Port.valueShapes ((i :: l).map fun i => Port.value (g i)))) :
    CtxVec.partsCLM g (i :: l) v ⟨0, Nat.zero_lt_succ _⟩ =
      Tensor.ofVec (EuclideanSpace.finAddEquivProd (𝕜 := ℝ) v).1 :=
  rfl

theorem CtxVec.partsCLM_cons_succ {ι : Type} (g : ι → Shape) (i : ι) (l : List ι)
    (v : CtxVec (Port.valueShapes ((i :: l).map fun i => Port.value (g i)))) (k : Fin l.length) :
    CtxVec.partsCLM g (i :: l) v k.succ =
      CtxVec.partsCLM g l (EuclideanSpace.finAddEquivProd (𝕜 := ℝ) v).2 k :=
  rfl

/-- A flattened context of a shape followed by more splits into the head tensor and the rest. -/
theorem TensorPack.ofVec_cons {s : Shape} {ss : List Shape} (v : CtxVec (s :: ss)) :
    TensorPack.ofVec (Γ := s :: ss) v =
      .cons (Tensor.ofVec (EuclideanSpace.finAddEquivProd (𝕜 := ℝ) v).1)
        (TensorPack.ofVec (Γ := ss) (EuclideanSpace.finAddEquivProd (𝕜 := ℝ) v).2) := by
  have h : v = TensorPack.toVec (Γ := s :: ss)
      (.cons (Tensor.ofVec (EuclideanSpace.finAddEquivProd (𝕜 := ℝ) v).1)
        (TensorPack.ofVec (Γ := ss) (EuclideanSpace.finAddEquivProd (𝕜 := ℝ) v).2)) := by
    show v = (EuclideanSpace.finAddEquivProd (𝕜 := ℝ)).symm
      (Tensor.toVec (Tensor.ofVec _), TensorPack.toVec (TensorPack.ofVec _))
    rw [Tensor.toVec_ofVec, TensorPack.toVec_ofVec]
    exact ((EuclideanSpace.finAddEquivProd (𝕜 := ℝ)).symm_apply_apply v).symm
  conv_lhs => rw [h]
  exact TensorPack.ofVec_toVec _

/-- `CtxVec.partsCLM` reads the flattened pack of a tuple of value inputs as its components `e x`,
for any pack that puts the tensor of a value port in front of the pack of the rest (`hpack`). -/
private theorem CtxVec.partsCLM_toVec_pack {ι : Type} (g : ι → Shape) {β : Port → Type}
    (pack : (ps : List Port) → List.TProd β ps → TensorPack ℝ (Port.valueShapes ps))
    (e : ∀ {s}, β (Port.value s) → Tensor ℝ s)
    (hpack : ∀ (i : ι) (l : List ι) x xs, pack ((i :: l).map fun i => Port.value (g i)) (x, xs) =
      .cons (e x) (pack (l.map fun i => Port.value (g i)) xs)) :
    (l : List ι) → (xs : List.TProd β (l.map fun i => Port.value (g i))) →
    CtxVec.partsCLM g l (TensorPack.toVec (pack _ xs)) =
      WithLp.toLp 2 fun j => e (List.TProd.parts (fun i => Port.value (g i)) l xs j)
  | [], _ => PiLp.ext fun j => j.elim0
  | i :: l, (x, xs) => PiLp.ext fun j => by
      rw [hpack]
      refine Fin.cases ?_ (fun k => ?_) j
      · show Tensor.ofVec (EuclideanSpace.finAddEquivProd (𝕜 := ℝ)
          ((EuclideanSpace.finAddEquivProd (𝕜 := ℝ)).symm (Tensor.toVec (e x), _))).1 = e x
        rw [ContinuousLinearEquiv.apply_symm_apply, Tensor.ofVec_toVec]
      · show CtxVec.partsCLM g l (EuclideanSpace.finAddEquivProd (𝕜 := ℝ)
          ((EuclideanSpace.finAddEquivProd (𝕜 := ℝ)).symm
            (Tensor.toVec (e x), TensorPack.toVec (pack _ xs)))).2 k = _
        rw [ContinuousLinearEquiv.apply_symm_apply, CtxVec.partsCLM_toVec_pack g pack e hpack l xs]
        rfl

/-- `CtxVec.partsCLM` reads the flattened values of a tuple of value inputs as its components. -/
theorem CtxVec.partsCLM_toVec_valuePack {ι : Type} (g : ι → Shape) (l : List ι)
    (xs : Port.Values ℝ (l.map fun i => Port.value (g i))) :
    CtxVec.partsCLM g l (TensorPack.toVec (Port.Values.valuePack _ xs)) =
      WithLp.toLp 2 (List.TProd.parts (fun i => Port.value (g i)) l xs) :=
  CtxVec.partsCLM_toVec_pack g Port.Values.valuePack (fun x => x) (fun _ _ _ _ => rfl) l xs

/-- `CtxVec.partsCLM` reads the flattened tangents of a tuple of value inputs as its components. -/
theorem CtxVec.partsCLM_toVec_toPack {ι : Type} (g : ι → Shape) (l : List ι)
    (dxs : Port.Tangents ℝ (l.map fun i => Port.value (g i))) :
    CtxVec.partsCLM g l (TensorPack.toVec (Port.Tangents.toPack _ dxs)) =
      WithLp.toLp 2 (List.TProd.parts (fun i => Port.value (g i)) l dxs) :=
  CtxVec.partsCLM_toVec_pack g Port.Tangents.toPack (fun x => x) (fun _ _ _ _ => rfl) l dxs

/-- The values of a tuple of value inputs replaced by a flattened context are the tuple of the
components that `CtxVec.partsCLM` reads from it. -/
theorem Port.Values.withValues_map_value {ι : Type} (g : ι → Shape) : (l : List ι) →
    (xs : Port.Values ℝ (l.map fun i => Port.value (g i))) →
    (v : CtxVec (Port.valueShapes (l.map fun i => Port.value (g i)))) →
    Port.Values.withValues _ xs (TensorPack.ofVec v) =
      List.TProd.ofParts (fun i => Port.value (g i)) l (CtxVec.partsCLM g l v).ofLp
  | [], (), _ => rfl
  | i :: l, (_, xs), v => by
      have h := TensorPack.ofVec_cons (s := g i)
        (ss := Port.valueShapes (l.map fun i => Port.value (g i))) v
      refine Prod.ext (congrArg (fun P => P.head) h) ?_
      exact (congrArg (fun P => Port.Values.withValues _ xs P.tail) h).trans
        (withValues_map_value g l xs _)

/-- The pairing of two tangents of a tuple of value inputs is the L2 inner product of their
components. -/
theorem Port.Tangents.dot_map_value {ι : Type} (g : ι → Shape) : (l : List ι) →
    (a b : Port.Tangents ℝ (l.map fun i => Port.value (g i))) →
    inner ℝ (WithLp.toLp 2 (List.TProd.parts (fun i => Port.value (g i)) l a) :
        PiLp 2 (fun j : Fin l.length => Tensor ℝ (g (l.get j))))
      (WithLp.toLp 2 (List.TProd.parts (fun i => Port.value (g i)) l b)) =
      Port.Tangents.dot _ a b
  | [], (), () => by
      have : IsEmpty (Fin ([] : List ι).length) := Fin.isEmpty'
      rw [PiLp.inner_apply, Finset.univ_eq_empty, Finset.sum_empty]
      rfl
  | i :: l, (a, as), (b, bs) => by
      rw [PiLp.inner_apply]
      refine (Fin.sum_univ_succ (n := l.length) _).trans ?_
      refine congrArg₂ (· + ·) (Tensor.dot_eq_inner (s := g i) a b).symm ?_
      refine Eq.trans ?_ (dot_map_value g l as bs)
      rw [PiLp.inner_apply]
      rfl

/-- `Op.Rule.HasPullbackAt.of_cert` for a rule whose inputs are the value ports of a family over
a list, with the certificate stated on the L2 product of the components (`List.TProd.parts`). -/
theorem Op.Rule.HasPullbackAt.of_cert_parts {ι : Type} (g : ι → Shape) (l : List ι)
    {rest : List Port} {s : Shape}
    {rule : Op.Rule ℝ (l.map fun i => Port.value (g i)) (.value s :: rest)}
    {units : Port.Tangents ℝ rest} {xs : Port.Values ℝ (l.map fun i => Port.value (g i))}
    (cert : ∀ δ, DifferentiableAt ℝ
        (fun p : PiLp 2 (fun j : Fin l.length => Tensor ℝ (g (l.get j))) =>
          (rule.forward (List.TProd.ofParts (fun i => Port.value (g i)) l p.ofLp)).1)
        (WithLp.toLp 2 (List.TProd.parts (fun i => Port.value (g i)) l xs)) ∧
      WithLp.toLp 2 (List.TProd.parts (fun i => Port.value (g i)) l
          (rule.backward xs (δ, units))) =
        (fderiv ℝ (fun p : PiLp 2 (fun j : Fin l.length => Tensor ℝ (g (l.get j))) =>
          (rule.forward (List.TProd.ofParts (fun i => Port.value (g i)) l p.ofLp)).1)
          (WithLp.toLp 2 (List.TProd.parts (fun i => Port.value (g i)) l xs))).adjoint δ) :
    rule.HasPullbackAt units xs :=
  of_cert (CtxVec.partsCLM g l) (CtxVec.partsCLM_toVec_valuePack g l xs) cert
    (fun v => by rw [Op.Rule.valueMap, Port.Values.withValues_map_value])
    (fun dxs δ => by rw [CtxVec.partsCLM_toVec_toPack, Port.Tangents.dot_map_value])

namespace Op

/-! ### Pointwise operators -/

/-- `add` is smooth. -/
theorem smooth_add {s : Shape} : (Op.add (s := s)).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, y, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [_] fun δ =>
    (add_prod_backward_eq_adjoint x y δ).imp_left HasFDerivAt.differentiableAt

/-- `sub` is smooth. -/
theorem smooth_sub {s : Shape} : (Op.sub (s := s)).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, y, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [_] fun δ =>
    (sub_prod_backward_eq_adjoint x y δ).imp_left HasFDerivAt.differentiableAt

/-- `neg` is smooth. -/
theorem smooth_neg {s : Shape} : (Op.neg (s := s)).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [] fun δ =>
    (neg_backward_eq_adjoint x δ).imp_left HasFDerivAt.differentiableAt

/-- `mul` is smooth. -/
theorem smooth_mul {s : Shape} : (Op.mul (s := s)).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, y, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [_] fun δ =>
    (mul_prod_backward_eq_adjoint x y δ).imp_left HasFDerivAt.differentiableAt

/-- `scale` is smooth in its value input, with the frozen coefficient fixed. -/
theorem smooth_scale {s : Shape} : (Op.scale (s := s)).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, c, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [] fun δ =>
    (scale_backward_eq_adjoint x δ c).imp_left HasFDerivAt.differentiableAt

/-- `tanh` is smooth. -/
theorem smooth_tanh {s : Shape} : (Op.tanh (s := s)).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [] fun δ =>
    (tanh_backward_eq_adjoint x δ).imp_left HasFDerivAt.differentiableAt

/-- The tanh approximation of `gelu` is smooth. -/
theorem smooth_gelu_tanh {s : Shape} : (Op.gelu (s := s) .tanh).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [] fun δ =>
    (gelu_tanh_backward_eq_adjoint x δ).imp_left HasFDerivAt.differentiableAt

/-- `sigmoid` is smooth. -/
theorem smooth_sigmoid {s : Shape} : (Op.sigmoid (s := s)).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [] fun δ =>
    (sigmoid_backward_eq_adjoint x δ).imp_left HasFDerivAt.differentiableAt

/-- `silu` is smooth. -/
theorem smooth_silu {s : Shape} : (Op.silu (s := s)).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [] fun δ =>
    (silu_backward_eq_adjoint x δ).imp_left HasFDerivAt.differentiableAt

/-- `softmax` along every axis is smooth. -/
theorem smooth_softmax {s : Shape} (dim : Fin s.rank) : (Op.softmax dim).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [] fun δ =>
    (softmax_backward_eq_adjoint dim x δ).imp_left HasFDerivAt.differentiableAt

/-! ### Layout operators -/

/-- `reshape` is smooth. -/
theorem smooth_reshape {s t : Shape} (h : s.size = t.size) : (Op.reshape h).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [] fun δ => reshape_backward_eq_adjoint h x δ

/-- `permute` is smooth. -/
theorem smooth_permute {s : Shape} (perm : Equiv.Perm (Fin s.rank)) (out : Shape)
    (hout : out = s.permute perm) : (Op.permute perm out hout).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [] fun δ => permute_backward_eq_adjoint perm out hout x δ

/-- `broadcast` is smooth. -/
theorem smooth_broadcast {s t : Shape} (dims : Fin s.rank → Fin t.rank)
    (h : Shape.BroadcastDims s t dims) : (Op.broadcast dims h).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [] fun δ => broadcast_backward_eq_adjoint dims h x δ

/-- `flip` is smooth. -/
theorem smooth_flip {s : Shape} (dims : List (Fin s.rank)) : (Op.flip dims).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [] fun δ => flip_backward_eq_adjoint dims x δ

/-- `cat` is smooth. -/
theorem smooth_cat {s : Shape} (dim : Fin s.rank) (sizes : List Nat) :
    (Op.cat dim sizes).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  cases units
  exact Rule.HasPullbackAt.of_cert_parts (fun n => s.set dim n) sizes
    (cat_backward_eq_adjoint dim sizes xs)

/-- `gather` is smooth in its value input. -/
theorem smooth_gather {s t : Shape} (dims : List (Fin s.rank))
    (batchDims : List (Fin s.rank × Fin t.rank)) (h : Shape.GatherValid s t dims batchDims) :
    (Op.gather dims batchDims h).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, index, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [] (gather_backward_eq_adjoint dims batchDims h x index)

/-- `embedding` is smooth in its table. -/
theorem smooth_embedding {num dim : Nat} {t : Shape} :
    (Op.embedding (num := num) (dim := dim) (t := t)).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨w, indices, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [] (embedding_backward_eq_adjoint w indices)

/-- `indexAt` is smooth. -/
theorem smooth_indexAt {s : Shape} (dim : Fin s.rank) (index : Fin (s.extent dim)) :
    (Op.indexAt dim index).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [] (indexAt_backward_eq_adjoint dim index x)

/-- `slice` is smooth. -/
theorem smooth_slice {s : Shape} (dims : List (Fin s.rank)) (starts stops steps : List Nat)
    (h : Shape.SliceValid s dims starts stops steps) :
    (Op.slice dims starts stops steps h).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [] (slice_backward_eq_adjoint dims starts stops steps h x)

/-! ### Contractions, reductions and losses -/

/-- `matmul` is smooth in both operands jointly, in every order that covers the inner
dimension. -/
theorem smooth_matmul {batchA batchB batch : Shape} {m n p : Nat} (lv rv : Bool)
    (hl : lv = true → m = 1) (hr : rv = true → p = 1)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (order : Tensor.ReduceOrder)
    (hcov : order.Covers n) :
    (Op.matmul (n := n) lv rv hl hr broadcastA broadcastB order).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨a, b, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [_] fun δ =>
    matmul_prod_backward_eq_adjoint lv rv hl hr broadcastA broadcastB order hcov a b δ

/-- `linear` is smooth in the weights, the bias and the input jointly, at every leading shape. -/
theorem smooth_linear {lead : Shape} {inDim outDim : Nat} :
    (Op.linear (lead := lead) (inDim := inDim) (outDim := outDim)).Smooth := by
  intro caps rule hrule
  cases lead <;> cases hrule <;> refine ⟨rfl, fun units xs => ?_⟩ <;>
    obtain ⟨W, b, x, ⟨⟩⟩ := xs <;> cases units <;>
    exact Rule.HasPullbackAt.of_cert_nested [_, _] fun δ => linear_prod_backward_eq_adjoint W b x δ

/-- `mean` is smooth, in every order that covers the reduced fiber. -/
theorem smooth_mean {s : Shape} (dims : List (Fin s.rank)) (keepdim : Bool)
    (order : Tensor.ReduceOrder) (hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    (Op.mean dims keepdim order).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨x, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [] fun δ =>
    mean_backward_eq_adjoint dims keepdim order hcov x δ

/-- `mseLoss` is smooth in the prediction and the target jointly, at both reductions. -/
theorem smooth_mseLoss {s : Shape} (reduction : Loss.Reduction) :
    (Op.mseLoss (s := s) reduction).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨a, b, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [_] fun δ => mseLoss_backward_eq_adjoint reduction a b δ


/-- `scaledMatmul` is smooth in both operands jointly with the frozen scale fixed, in every order
that covers the inner dimension. -/
theorem smooth_scaledMatmul {batchA batchB batch : Shape} {m n p : Nat} (lv rv : Bool)
    (hl : lv = true → m = 1) (hr : rv = true → p = 1)
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (order : Tensor.ReduceOrder)
    (hcov : order.Covers n) :
    (Op.scaledMatmul (n := n) lv rv hl hr broadcastA broadcastB order).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨a, b, c, ⟨⟩⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [_] fun δ =>
    scaledMatmul_prod_backward_eq_adjoint lv rv hl hr broadcastA broadcastB order hcov a b c δ

/-- `attentionFromScores` is smooth in the scores, the value and, when it has one, the multiplier
jointly, with or without its mask input, at every mask, by its certificate at either weighting
(`attentionFromScores_prod_backward_eq_adjoint`,
`attentionFromScores_unweighted_backward_eq_adjoint`). -/
theorem smooth_attentionFromScores {batch : Shape} {rows keys width : Nat} (masking : Op.Masking)
    (weighting : Op.Weighting := .weighted) :
    (Op.attentionFromScores (batch := batch) (rows := rows) (keys := keys)
        (width := width) masking weighting).Smooth := by
  intro caps rule hrule
  cases weighting with
  | weighted =>
    cases hrule
    refine ⟨rfl, fun units xs => ?_⟩
    obtain ⟨s, v, m, ms⟩ := xs
    cases units
    exact Rule.HasPullbackAt.of_cert_nested [_, _] (fun δ =>
      attentionFromScores_prod_backward_eq_adjoint masking ms s v m δ) (by cases masking <;> rfl)
  | unweighted =>
    cases hrule
    refine ⟨rfl, fun units xs => ?_⟩
    obtain ⟨s, v, ms⟩ := xs
    cases units
    exact Rule.HasPullbackAt.of_cert_nested [_] (fun δ =>
      attentionFromScores_unweighted_backward_eq_adjoint masking ms s v δ)
      (by cases masking <;> rfl)

/-- `scaledDotProductAttention` in the two-pass schedule is smooth in the query, the key and the
value jointly, with or without its mask input, at every mask and frozen scale: its stored backward
is the pullback of `Attention.hasPullbackAt_scaledDotProductAttention`. -/
theorem smooth_scaledDotProductAttention {batch : Shape} {rows keys depth width : Nat}
    (masking : Op.Masking) :
    (Op.scaledDotProductAttention (batch := batch) (rows := rows) (keys := keys) (depth := depth)
        (width := width) masking .twoPass).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨q, k, v, scale, ms⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [_, _] (fun δ =>
    (Attention.hasPullbackAt_scaledDotProductAttention scale.item (Op.maskOf masking ms) q k
      v).derivCert rfl) (by cases masking <;> rfl)

/-! ### Fused operators -/

/-- `multiheadAttention` is smooth in its four projections and its input jointly, with or without
its mask input, at every mask and leading shape. -/
theorem smooth_multiheadAttention {batch : Shape} {n numHeads dModel headDim : Nat} (h1 : n ≠ 0)
    (masking : Op.Masking) :
    (Op.multiheadAttention (batch := batch) (numHeads := numHeads) (dModel := dModel)
      (headDim := headDim) h1 masking).Smooth := by
  intro caps rule hrule
  cases hrule
  refine ⟨rfl, fun units xs => ?_⟩
  obtain ⟨wq, wk, wv, wo, x, ms⟩ := xs
  cases units
  exact Rule.HasPullbackAt.of_cert_nested [_, _, _, _] (fun δ =>
    multiheadAttention_backward_eq_adjoint h1 masking ms wq wk wv wo x δ) (by cases masking <;> rfl)

end Op

namespace TypedGraph.GraphM

variable {Δ : Type} {Γ : List Shape}

/-- A value argument that resolves leaves the rest of the arguments resolved. -/
theorem resolve_value_ok {ss : SnocList Shape} {shapes : ContextShapes Γ ss} {s : Shape}
    {ps : List Port} {x : Var s}
    {as : Args ℝ Δ ps} {i : Idx (Γ ++ ss) s} {ys : ResolvedArgs ℝ Δ (Γ ++ ss) ps}
    (h : resolve shapes (⟨.value, s⟩ :: ps) (x, as) = .ok (i, ys)) :
    resolve shapes ps as = .ok ys := by
  rw [resolve_cons] at h
  cases hx : Var.toIdx shapes x <;> cases hr : resolve shapes ps as <;>
    simp only [Port.Slot.mapM, hx, hr, bind, Except.bind, pure, Except.pure,
      reduceCtorEq] at h
  cases h
  rfl

/-- A frozen data argument resolves to itself. -/
theorem resolve_frozen_data_ok {ss : SnocList Shape} {shapes : ContextShapes Γ ss} {t : Shape}
    {ps : List Port}
    {f : Δ → Tensor ℝ t} {as : Args ℝ Δ ps}
    {e : Port.FrozenArg (Idx (Γ ++ ss)) (fun s => Δ → Tensor ℝ s) t}
    {ys : ResolvedArgs ℝ Δ (Γ ++ ss) ps}
    (h : resolve shapes (⟨.frozen, t⟩ :: ps) (.data f, as) = .ok (e, ys)) :
    e = .data f ∧ resolve shapes ps as = .ok ys := by
  rw [resolve_cons] at h
  cases hr : resolve shapes ps as <;>
    simp only [Port.Slot.mapM, hr, bind, Except.bind, pure, Except.pure,
      reduceCtorEq] at h
  cases h
  exact ⟨rfl, rfl⟩

/-- Recording `layerNorm` of three variables, with an epsilon datum positive in every environment,
keeps smoothness, at every leading and normalized shape: when the normalized axes have no entries,
every tensor of the node is empty. -/
theorem KeepsSmooth.apply_layerNorm {seqLen embedDim : Nat} {lead normalized x : Shape}
    (hlead : seqLen = lead.size) (hnormalized : embedDim = normalized.size)
    (hx : x = lead ++ normalized) [Op.Supported ℝ (Op.layerNorm hlead hnormalized hx)]
    (input : Var x) (gamma beta : Var normalized) (epsilon : Δ → Tensor ℝ [])
    (hε : ∀ d, 0 < (epsilon d).item) :
    KeepsSmooth (GraphM.apply (Γ := Γ) (Op.layerNorm hlead hnormalized hx)
      (input, gamma, beta, .data epsilon, ())) := by
  refine KeepsSmooth.apply _ _ (by trivial) fun rule hrule => ?_
  cases hrule
  refine ⟨rfl, fun units ss xs hres ctx d => ?_⟩
  obtain ⟨i, j, k, e, ⟨⟩⟩ := xs
  obtain ⟨rfl, -⟩ := resolve_frozen_data_ok (resolve_value_ok (resolve_value_ok
    (resolve_value_ok hres)))
  cases units
  refine Op.Rule.HasPullbackAt.of_cert_nested [_, _] fun δ => ?_
  rcases Nat.eq_zero_or_pos embedDim with hEmbed | hEmbed
  · have hempty : ∀ {s : Shape}, s.size = 0 → ∀ a b : Tensor ℝ s, a = b :=
      fun hs _ _ => Tensor.ext fun c => (Shape.Coord.elim_of_size_eq_zero hs c).elim
    have hn : normalized.size = 0 := hnormalized.symm.trans hEmbed
    have hxs : x.size = 0 := by subst hx; simp [hn]
    refine ⟨?_, WithLp.ofLp_injective 2 (Prod.ext (hempty hxs _ _)
      (WithLp.ofLp_injective 2 (Prod.ext (hempty hn _ _) (hempty hn _ _))))⟩
    convert differentiableAt_const (𝕜 := ℝ) (0 : Tensor ℝ x) using 1
    exact funext fun _ => hempty hxs _ _
  · exact Op.layerNorm_prod_backward_eq_adjoint hEmbed hlead hnormalized hx _ _ _ _ (hε d) δ

end TypedGraph.GraphM

end

end TorchLean
