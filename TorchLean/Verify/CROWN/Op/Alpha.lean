/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.FlatBox.Affine.Real
public import TorchLean.Verify.CROWN.Op.Directed
public import TorchLean.Verify.CROWN.Op.ExecCROWN
public import TorchLean.Tensor.Reduce.Fibers

/-!
# Soundness of the forward α-CROWN pass on operator graphs

At `ℝ`, every affine bound the forward pass gives a node encloses, at the input point `x`, the flat
value of that node in a successful real run, when the interval table encloses the run's flat values
and an input node at `ctx.inputId` has flat value `x`. `alphaRule?_encloses` is the rule of one
operator node: detach, a linear layer with constant weight and bias at each leading row, ReLU under
its slopes and phases (`reluBounds?_encloses`), a left-fold sum over any axes, with or without
`keepdim`, as the linear map of its fiber matrix `sumMatrix`, reshape, and the constant forms of the
node's own box for every other operator but `.matmul` and `.custom`, which have no bounds.
`transfer_of_run` is the step at one node, `encloses_of_run` covers every table whose entries the
step replays, and `runAlphaCROWN_encloses` the engine's own table. The phases enter the step only at
a ReLU node (`alphaStep?_phases`). `alphaStep?_relu_inv` says what a successful ReLU step computes.
`flat_relu_of_eval` and `flat_linear_of_eval` give the flat values of a ReLU node and of a linear
layer node.

The range `[0, 1]` is the one α-CROWN puts on its slopes (Xu et al. 2021, arXiv:2011.13824, Eq. (5)
and (9)). The step checks it: `ReLU.slopes?` rejects a supplied vector with an entry outside
`[0, 1]` or a width other than that of the node's box (`ReLU.slopes?_range`), so no theorem here
takes a premise on the slopes. The defaults lie in the range (`defaultAlphaVector_range`). The
certificate reader `parseAlphaVec?` (`TorchLean.Verify.Certificate.NodeReplay`) rejects a slope
outside it, and `TorchLeanTest.Verification.CertificatePreconditions` checks that the reader accepts
`[0.0, 0.75]` and rejects `[2.0, 0.5]` and `[1e999, 0.5]`.
-/

@[expose] public section

open TorchLean.Shape (size_append size_cons size_nil)

namespace TorchLean.CROWN.FlatTensor
noncomputable section
open TorchLean.Tensor

/-- Flat values of one width with the same entries are equal. -/
theorem ext {α : Type} [Storage α] [Context α] {v v' : FlatTensor α} (hn : v.shape = v'.shape)
    (he : ∀ i, i < v.shape → getAtOrZero v.tensor [i] = getAtOrZero v'.tensor [i]) : v = v' := by
  obtain ⟨n, t⟩ := v
  obtain ⟨n', t'⟩ := v'
  obtain rfl : n = n' := hn
  congr
  ext i
  rw [← getAtOrZero_eq_getScalar, ← getAtOrZero_eq_getScalar]
  exact he i i.isLt

end
end TorchLean.CROWN.FlatTensor

namespace TorchLean.CROWN.Op
open Tensor
open Graph
open Linear
open ReLU
noncomputable section

/-- The ReLU rule of the forward pass: when the reference's bounds enclose its flat value at `x`
and its box encloses that value, the bounds `reluBounds?` returns enclose the value's ReLU at `x`,
under the node's phases or, when it has none, with every neuron unstable. -/
theorem reluBounds?_encloses {alpha : Array (Option (FlatTensor ℝ))}
    {phases : Array (Option (Array ReLU.Phase))} {id : Nat} {ctx : AffineContext}
    {x : Tensor ℝ [ctx.inputDim]} {xin : FlatAffineBounds ℝ} {preB : FlatBox ℝ}
    {b : FlatAffineBounds ℝ} {vp : FlatTensor ℝ}
    (hpar : EnclosesAtInput ctx x xin vp) (hpb : Directed.Encloses preB vp)
    (h : reluBounds? alpha phases id xin preB = some b) :
    EnclosesAtInput ctx x b ⟨vp.shape, Tensor.relu (α := ℝ) vp.tensor⟩ := by
  unfold reluBounds? at h
  split at h
  · rename_i hout
    simp only [Option.bind_eq_bind] at h
    obtain ⟨αt, hαt, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨ph, hph, h⟩ := Option.bind_eq_some_iff.mp h
    obtain rfl := Option.some.inj h
    exact enclosesAtInput_relu_phase ctx x xin _ preB hout αt ph (slopes?_range hαt)
      (phases?_consistent hph) hpar hpb
  · cases h

/-- The phases enter the forward step only at a ReLU node: phase tables that agree at node `id`
when it is a ReLU node give the same step there. -/
theorem alphaStep?_phases {G : IR.Graph} {P : IR.Payload ℝ}
    {ibp : Array (Option (FlatBox ℝ))} {alpha : Array (Option (FlatTensor ℝ))}
    {phases phases' : Array (Option (Array ReLU.Phase))}
    {cert : Array (Option (FlatAffineBounds ℝ))}
    {ctx : AffineContext} {id : Nat}
    (h : ∀ (s : Shape) (refs : Array IR.Ref),
      G.nodes[id]? = some (.op ⟨_, _, Op.relu (s := s)⟩ refs) →
        (phases[id]?).join = (phases'[id]?).join) :
    alphaStep? G P ibp alpha phases cert ctx id = alphaStep? G P ibp alpha phases' cert ctx id := by
  unfold alphaStep?
  split
  · rfl
  · rfl
  · next o refs hn =>
    split
    · obtain ⟨ins, outs, op⟩ := o
      cases op <;> (try cases ‹Op.Element›) <;> (try cases ‹Op.NumericElement›)
      case relu s =>
        have hr : reluBounds? alpha phases id = reluBounds? alpha phases' id := by
          funext xin preB
          unfold reluBounds? ReLU.phases?
          rw [h s refs hn]
        unfold alphaRule?
        rw [hr]
      case reduce s rop dims keepdim hop order =>
        cases rop <;> cases keepdim <;> cases order <;>
          rcases refs.toList with _ | ⟨_, _ | ⟨_, _ | ⟨_, _ | ⟨_, _⟩⟩⟩⟩ <;> rfl
      all_goals
        rcases refs.toList with _ | ⟨_, _ | ⟨_, _ | ⟨_, _ | ⟨_, _⟩⟩⟩⟩ <;> rfl
    · rfl
  · rfl

/-- What a successful forward step computes at a ReLU node whose only reference is `r`: `r` names
output `0`, `cert` holds bounds `xin` at the node of `r`, `ibp` gives `r` the box `preB`, and
`reluBounds?` returns the step's bounds from `xin` and `preB`. -/
theorem alphaStep?_relu_inv {G : IR.Graph} {P : IR.Payload ℝ}
    {ibp : Array (Option (FlatBox ℝ))} {alpha : Array (Option (FlatTensor ℝ))}
    {phases : Array (Option (Array ReLU.Phase))} {cert : Array (Option (FlatAffineBounds ℝ))}
    {ctx : AffineContext} {id : Nat} {s : Shape} {refs : Array IR.Ref} {r : IR.Ref}
    {b : FlatAffineBounds ℝ}
    (hn : G.nodes[id]? = some (.op ⟨_, _, Op.relu (s := s)⟩ refs))
    (hr : refs.toList = [r]) (h : alphaStep? G P ibp alpha phases cert ctx id = some b) :
    r.out = 0 ∧ ∃ xin preB, (cert[r.node]?).join = some xin ∧ box? ibp r = some preB ∧
      reluBounds? alpha phases id xin preB = some b := by
  unfold alphaStep? at h
  rw [hn] at h
  simp only at h
  split at h
  · rename_i hall
    rw [hr] at h
    simp only [alphaRule?, Option.bind_eq_bind] at h
    obtain ⟨xin, hxin, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨preB, hpre, h⟩ := Option.bind_eq_some_iff.mp h
    have hr0 : r.out = 0 := by
      have hm : r ∈ refs := by simp [← Array.mem_toList_iff, hr]
      obtain ⟨i, hi, rfl⟩ := Array.getElem_of_mem hm
      simpa using Array.all_eq_true.mp hall i hi
    exact ⟨hr0, xin, preB, hxin, hpre, h⟩
  · cases h

/-- The flat value of a ReLU node: the ReLU of the flat value its one reference reads. -/
theorem Alpha.flat_relu_of_eval {P : IR.Payload ℝ} {inputs : List (ErasedValue ℝ)}
    {earlier : Array (List (ErasedValue ℝ))} {id : Nat} {s : Shape}
    {refs : Array IR.Ref} {outs : List (ErasedValue ℝ)}
    (h : (IR.Node.op ⟨_, _, Op.relu (s := s)⟩ refs).eval P inputs earlier id =
      .ok outs) :
    ∃ r w vp, refs.toList = [r] ∧ r.read earlier = .ok w ∧ flatOf w = some vp ∧
      (outs[0]? >>= flatOf) = some ⟨vp.shape, Tensor.relu (α := ℝ) vp.tensor⟩ := by
  obtain ⟨⟨xt, ⟨⟩⟩, ⟨r, _, w, hr, hread, hxt, rfl⟩, rfl⟩ := invoke_ok Op.rule?_relu h
  refine ⟨r, w, _, hr, hread, (flatOf_of_read (Or.inl rfl) hxt).trans (flatOf_value xt), ?_⟩
  simp [flatOf, flatOfSome, Tensor.relu, reshape_vector_map]

/-- The flat value of a linear layer node whose weight and bias references name the constants `W`
and `b` and read them (`Directed.ReadsRealConsts`): its input reference reads the flat value of a
tensor `xt`, and its first output has the flat value of `Linear.batchForward L ⟨W, b⟩ xt`. -/
theorem Alpha.flat_linear_of_eval {G : IR.Graph} {P : IR.Payload ℝ}
    {inputs : List (ErasedValue ℝ)} {earlier : Array (List (ErasedValue ℝ))}
    {id : Nat} {L : Shape} {n m : Nat} {refs : Array IR.Ref} {rW rb rx : IR.Ref}
    {W : Tensor ℝ [m, n]} {b : Tensor ℝ [m]} {outs : List (ErasedValue ℝ)}
    (hconsts : Directed.ReadsRealConsts G P earlier [rW, rb]) (hr : refs.toList = [rW, rb, rx])
    (hW : constAt? G P rW (.value [m, n]) = some W) (hb : constAt? G P rb (.value [m]) = some b)
    (h : (IR.Node.op ⟨_, _, Op.linear (lead := L) (inDim := n) (outDim := m)⟩
      refs).eval P inputs earlier id = .ok outs) :
    ∃ w xt, rx.read earlier = .ok w ∧ flatOf w = some (flatOfSome ⟨L ++ [n], xt⟩) ∧
      (outs[0]? >>= flatOf) =
        some (flatOfSome ⟨L ++ [m], Linear.batchForward L ⟨W, b⟩ xt⟩) := by
  obtain ⟨⟨Wr, br, xt, ⟨⟩⟩, ⟨rW', _, vW, hr', hreadW, hxW, rb', _, vb, rfl, hreadb, hxb, rx', _, vx,
    rfl, hreadx, hxx, rfl⟩, rfl⟩ := invoke_ok (Option.some_get Op.rule?_linear_isSome).symm h
  rw [hr, List.cons.injEq, List.cons.injEq, List.cons.injEq] at hr'
  obtain ⟨rfl, rfl, rfl, -⟩ := hr'
  have hWr : Wr = W := (Directed.read_constAt? hconsts (by simp) hW hreadW hxW).trans
    (Tensor.map_id W)
  have hbr : br = b := (Directed.read_constAt? hconsts (by simp) hb hreadb hxb).trans
    (Tensor.map_id b)
  subst hWr hbr
  refine ⟨vx, xt, hreadx, (flatOf_of_read (Or.inl rfl) hxx).trans (flatOf_value xt), ?_⟩
  rw [Op.rule?_linear_forward]
  simp only [List.getElem?_cons_zero, Option.bind_eq_bind, Option.bind_some, flatOf_value]

/-- The rule of `alphaRule?` at one operator node: when the node's operator evaluates on the values
its references read, the weight and bias references of a linear layer read their constants
(`Directed.ReadsRealConsts`), the bounds of each reference enclose the flat value it reads at `x`,
its box encloses that value, and the node's own box encloses the node's flat value, every affine
bound the rule returns encloses the flat value of the node's first output at `x`. -/
theorem alphaRule?_encloses {G : IR.Graph} {P : IR.Payload ℝ}
    {ibp : Array (Option (FlatBox ℝ))} {alpha : Array (Option (FlatTensor ℝ))}
    {phases : Array (Option (Array ReLU.Phase))} {cert : Array (Option (FlatAffineBounds ℝ))}
    {ctx : AffineContext} {x : Tensor ℝ [ctx.inputDim]}
    {inputs : List (ErasedValue ℝ)} {earlier : Array (List (ErasedValue ℝ))}
    {id : Nat} {o : IR.Operator} {refs : Array IR.Ref} {b : FlatAffineBounds ℝ}
    {outs : List (ErasedValue ℝ)}
    (hconsts : ∀ (L : Shape) (n m : Nat) (rW rb rx : IR.Ref),
      o = ⟨_, _, Op.linear (lead := L) (inDim := n) (outDim := m)⟩ →
      refs.toList = [rW, rb, rx] → Directed.ReadsRealConsts G P earlier [rW, rb])
    (hcert : ∀ r ∈ refs.toList, ∀ (br : FlatAffineBounds ℝ) (w : ErasedValue ℝ)
        (v : FlatTensor ℝ),
      (cert[r.node]?).join = some br → r.read earlier = .ok w → flatOf w = some v →
        EnclosesAtInput ctx x br v)
    (hbox : ∀ r ∈ refs.toList, ∀ (B : FlatBox ℝ) (w : ErasedValue ℝ) (v : FlatTensor ℝ),
      box? ibp r = some B → r.read earlier = .ok w → flatOf w = some v → Directed.Encloses B v)
    (hself : ∀ (B : FlatBox ℝ) (v : FlatTensor ℝ), (ibp[id]?).join = some B →
      (outs[0]? >>= flatOf) = some v → Directed.Encloses B v)
    (hc : alphaRule? G P ibp alpha phases cert ctx id o refs.toList = some b)
    (h : (IR.Node.op o refs).eval P inputs earlier id = .ok outs) :
    ∀ v, (outs[0]? >>= flatOf) = some v → EnclosesAtInput ctx x b v := by
  intro v hv
  -- An operator without an affine rule gets the constant bounds of its own box.
  have hfallback : boxBounds? ibp ctx id = some b → EnclosesAtInput ctx x b v := by
    intro hB
    unfold boxBounds? at hB
    obtain ⟨B, hB', rfl⟩ := Option.map_eq_some_iff.mp hB
    exact enclosesAtInput_const (hself B v hB' hv)
  obtain ⟨ins, outs', op⟩ := o
  cases op <;> (try cases ‹Op.Element›) <;> (try cases ‹Op.NumericElement›)
  all_goals try (simp only [alphaRule?] at hc; exact hfallback hc)
  case matmul => simp [alphaRule?] at hc
  case custom => simp [alphaRule?] at hc
  -- `detach` and `reshape` pass the parent's bounds on, `relu` relaxes them with slope `alpha`.
  case detach s =>
    obtain ⟨⟨xt, ⟨⟩⟩, ⟨r, _, w, hr, hread, hxt, rfl⟩, rfl⟩ := invoke_ok Op.rule?_detach h
    have hrm : r ∈ refs.toList := by rw [hr]; simp
    rw [hr] at hc
    simp only [alphaRule?] at hc
    simp only [List.getElem?_cons_zero, Option.bind_eq_bind, Option.bind_some] at hv
    exact hcert r hrm b w v hc hread ((flatOf_of_read (Or.inr (Or.inr rfl)) hxt).trans hv)
  case reshape s t hst =>
    obtain ⟨⟨xt, ⟨⟩⟩, ⟨r, _, w, hr, hread, hxt, rfl⟩, rfl⟩ := invoke_ok (Op.rule?_reshape hst) h
    have hrm : r ∈ refs.toList := by rw [hr]; simp
    rw [hr] at hc
    simp only [alphaRule?, Option.bind_eq_bind] at hc
    obtain ⟨xin, hxin, hc⟩ := Option.bind_eq_some_iff.mp hc
    have hpar := hcert r hrm xin w _ hxin hread
      ((flatOf_of_read (Or.inl rfl) hxt).trans (flatOf_value xt))
    split at hc
    · rename_i hout
      obtain rfl := Option.some.inj hc
      simp only [List.getElem?_cons_zero, Option.bind_eq_bind, Option.bind_some, flatOf_value,
        Option.some.injEq] at hv
      subst hv
      have hvout : (flatOfSome ⟨s, xt⟩).shape = t.size := hst
      have henc := enclosesAtInput_castOut ctx x xin _ hout hvout hpar
      convert henc using 1
      refine FlatTensor.ext ?_ fun i hi => ?_
      · rfl
      · rw [Tensor.getAtOrZero_castDim hvout]
        simp only [Graph.flatOfSome, Tensor.reshape_vector_reshape]
        exact Directed.getAtOrZero_eqRec _ _ _
    · cases hc
  case relu s =>
    obtain ⟨r, w, vp, hr, hread, hflat, hvr⟩ := Alpha.flat_relu_of_eval h
    have hrm : r ∈ refs.toList := by rw [hr]; simp
    rw [hvr] at hv
    obtain rfl := Option.some.inj hv
    rw [hr] at hc
    simp only [alphaRule?, Option.bind_eq_bind] at hc
    obtain ⟨xin, hxin, hc⟩ := Option.bind_eq_some_iff.mp hc
    obtain ⟨preB, hpre, hc⟩ := Option.bind_eq_some_iff.mp hc
    exact reluBounds?_encloses (hcert r hrm xin w _ hxin hread hflat)
      (hbox r hrm preB w _ hpre hread hflat) hc
  case linear L n m =>
    obtain ⟨⟨_, _, _, ⟨⟩⟩, ⟨rW, _, _, hr, -, -, rb, _, _, rfl, -, -, rx, _, _, rfl, -, -, rfl⟩, -⟩
      :=
      invoke_ok (Option.some_get Op.rule?_linear_isSome).symm h
    rw [hr] at hc
    simp only [alphaRule?, Option.bind_eq_bind] at hc
    obtain ⟨W, hW, hc⟩ := Option.bind_eq_some_iff.mp hc
    obtain ⟨bv, hb, hc⟩ := Option.bind_eq_some_iff.mp hc
    obtain ⟨xin, hxin, hc⟩ := Option.bind_eq_some_iff.mp hc
    obtain ⟨vx, xt, hreadx, hflat, hvout⟩ :=
      Alpha.flat_linear_of_eval (hconsts L n m rW rb rx rfl hr) hr hW hb h
    have hpar := hcert rx (by simp [hr]) xin vx _ hxin hreadx hflat
    rw [hvout] at hv
    obtain rfl := Option.some.inj hv
    split at hc
    · rename_i hout
      obtain rfl := Option.some.inj hc
      have hW : Tensor.map LawfulBoundOps.toReal W = W := Tensor.map_id W
      have hb : Tensor.map LawfulBoundOps.toReal bv = bv := Tensor.map_id bv
      have hval (a : ℝ) : LawfulBoundOps.toReal a = a := rfl
      exact enclosesAtInput_linearRows W bv hpar hout
        (by simp [flatOfSome, Shape.size_append]) fun r i => by
          have h := Op.Directed.flat_linear (α := ℝ) W bv xt r i
          rw [hW, hb] at h
          simpa only [hval] using h
    · cases hc
  case reduce s rop dims keepdim hop order =>
    cases order
    case pairwise | blocked | ofTree | split | stride | halving | reverse =>
      generalize refs.toList = l at hc
      cases rop <;> rcases l with _ | ⟨_, _ | ⟨_, _⟩⟩ <;>
        simp only [alphaRule?] at hc <;> exact hfallback hc
    obtain ⟨⟨xt, ⟨⟩⟩, ⟨r, _, w, hr, hread, hxt, rfl⟩, rfl⟩ :=
      invoke_ok (Op.rule?_reduce rop dims keepdim hop) h
    have hrm : r ∈ refs.toList := by rw [hr]; simp
    rw [hr] at hc
    cases rop <;> simp only [alphaRule?] at hc
    all_goals try exact hfallback hc
    -- A sum over `dims` is the linear map of its 0/1 fiber matrix with zero bias.
    simp only [Option.bind_eq_bind] at hc
    obtain ⟨xin, hxin, hc⟩ := Option.bind_eq_some_iff.mp hc
    split at hc
    · rename_i hn
      obtain rfl := Option.some.inj hc
      have hflat : flatOf w = some (flatOfSome ⟨s, xt⟩) :=
        (flatOf_of_read (Or.inl rfl) hxt).trans (flatOf_value xt)
      have hpar := hcert r hrm xin w _ hxin hread hflat
      have henc := enclosesAtInput_linear (sumMatrix (α := ℝ) dims keepdim)
        (Tensor.full (α := ℝ) (.dim _ .scalar) 0) hn rfl hpar
      simp only [List.getElem?_cons_zero, Option.bind_eq_bind, Option.bind_some, flatOf_value,
        Option.some.injEq] at hv
      subst hv
      convert henc using 1
      refine FlatTensor.ext rfl fun i hi => ?_
      obtain ⟨o, rfl⟩ : ∃ o : (s.reduce dims keepdim).Coord, (Shape.Coord.linearize o).val = i :=
        ⟨Shape.Coord.unlinearize ⟨i, hi⟩, by simp⟩
      dsimp only [flatOfSome]
      rw [Tensor.getAtOrZero_reshape_linearize, forward_zero_bias, getAtOrZero_eq_getScalar,
        Tensor.getScalar_contract_matvec_eq_sum, Tensor.reduce_sum_apply_eq_sum_ite,
        ← (Shape.Coord.equivFin s).sum_comp]
      refine Finset.sum_congr rfl fun c _ => ?_
      simp only [sumMatrix, get2_stackLeading, getScalar_castDim, Fin.cast_eq_self,
        Tensor.getScalar_reshape_equivFin, Equiv.symm_apply_apply, Shape.Coord.linearize,
        Shape.Coord.unlinearize, Equiv.apply_eq_iff_eq, ite_mul, one_mul, zero_mul]
    · exact hfallback hc

/-- A reference to output `0` that reads `w` in a run's outputs names the flat value of `w`. -/
theorem Alpha.runValue?_of_read {values : Array (List (ErasedValue ℝ))} {r : IR.Ref}
    {w : ErasedValue ℝ} (h0 : r.out = 0) (h : r.read values = .ok w) :
    runValue? values r.node = flatOf w := by
  rw [← box?_runValues h0 h]
  simp only [box?, h0, ↓reduceIte, runValues, runValue?, Array.getElem?_map]
  cases values[r.node]? <;> rfl

/-- The affine bounds at the designated input are the identity: they enclose at `x` the input's
flat value when it is `x`. -/
theorem Alpha.enclosesAtInput_identity {ctx : AffineContext} {x : Tensor ℝ [ctx.inputDim]}
    {v : FlatTensor ℝ} (h : v.shape = ctx.inputDim) (hv : Tensor.castDim (α := ℝ) h v.tensor = x) :
    EnclosesAtInput ctx x (FlatAffineBounds.identity (α := ℝ) ctx.inputDim) v := by
  subst hv
  obtain ⟨n, w⟩ := v
  change n = ctx.inputDim at h
  subst h
  -- Along `rfl` both casts are the identity, so the box is the point box of `w`.
  refine ⟨rfl, ?_⟩
  exact (congrArg (fun B => Directed.RowEncloses B ctx.inputDim fun i => getAtOrZero w [i])
    (CROWN.FlatAffineBounds.evalAt_identity w)).mpr ⟨rfl, fun _ => ⟨le_rfl, le_rfl⟩⟩

/-- The step of `encloses_of_run` at one node of a successful real run: when the interval table
encloses the run's flat values, an input node at `ctx.inputId` has flat value `x`, and the bounds
`cert` gives the references of an operator node enclose their flat values at `x`, every bound
`alphaStep?` returns encloses the node's flat value at `x`. -/
theorem Alpha.transfer_of_run (G : IR.Graph) (P : IR.Payload ℝ)
    (ibp : Array (Option (FlatBox ℝ))) (alpha : Array (Option (FlatTensor ℝ)))
    (phases : Array (Option (Array ReLU.Phase))) (cert : Array (Option (FlatAffineBounds ℝ)))
    (ctx : AffineContext) (x : Tensor ℝ [ctx.inputDim])
    (inputs : List (ErasedValue ℝ)) (values : Array (List (ErasedValue ℝ)))
    (hibp : ∀ id (B : FlatBox ℝ) (v : FlatTensor ℝ), (ibp[id]?).join = some B →
      runValue? values id = some v → Directed.Encloses B v)
    (hx : ∀ k p v, G.nodes[ctx.inputId]? = some (.input k p) →
    runValue? values ctx.inputId = some v →
      ∃ h : v.shape = ctx.inputDim, Tensor.castDim (α := ℝ) h v.tensor = x)
    (hrun : G.run P inputs = .ok values) :
    ∀ id, id < G.nodes.size →
      (∀ o refs, G.nodes[id]? = some (.op o refs) → ∀ r ∈ refs.toList, r.node < id →
        ∀ (br : FlatAffineBounds ℝ) (v : FlatTensor ℝ), (cert[r.node]?).join = some br →
          runValue? values r.node = some v → EnclosesAtInput ctx x br v) →
      ∀ (b : FlatAffineBounds ℝ) (v : FlatTensor ℝ),
        alphaStep? G P ibp alpha phases cert ctx id = some b →
        runValue? values id = some v → EnclosesAtInput ctx x b v := by
  intro id hid hparents b v hb hv
  obtain ⟨n, hn⟩ : ∃ n, G.nodes[id]? = some n := ⟨_, Array.getElem?_eq_getElem hid⟩
  obtain ⟨pre, outs, hsize, hagree, heval, hout⟩ := IR.Graph.run_step hrun hn
  have hv' : (outs[0]? >>= flatOf) = some v := by simpa [runValue?, hout] using hv
  unfold alphaStep? at hb
  rw [hn] at hb
  cases n with
  | input k p =>
      simp only at hb
      split at hb
      · rename_i hin
        obtain rfl := Option.some.inj hb
        subst hin
        obtain ⟨h, hxv⟩ := hx k p v hn hv
        exact enclosesAtInput_identity h hxv
      · cases hb
  | const p =>
      obtain ⟨w, hw, rfl⟩ := constValue?_of_eval hn heval
      simp only [hw, Option.bind_eq_bind, Option.bind_some] at hb
      simp only [List.getElem?_cons_zero, Option.bind_eq_bind, Option.bind_some] at hv'
      rw [hv', Option.map_some] at hb
      obtain rfl := Option.some.inj hb
      exact enclosesAtInput_const (B0 := ⟨v.shape, v.tensor, v.tensor⟩)
        ⟨rfl, fun i => ⟨le_rfl, le_rfl⟩⟩
  | op o refs =>
      simp only at hb
      split at hb
      · rename_i hall
        have h0 : ∀ r ∈ refs.toList, r.out = 0 := by
          intro r hr
          have hr' : r ∈ refs := by simpa using hr
          obtain ⟨i, hi, rfl⟩ := Array.getElem_of_mem hr'
          simpa using Array.all_eq_true.mp hall i hi
        have hread : ∀ r ∈ refs.toList, ∀ w,
            r.read pre = .ok w → runValue? values r.node = flatOf w :=
          fun r hr w hw => runValue?_of_read (h0 r hr) (IR.Ref.read_of_agree hagree hsize hw)
        refine alphaRule?_encloses
          (fun _ _ _ rW rb _ _ _ =>
            Directed.readsRealConsts_of_run (Directed.realPayload_self P) hrun
                hagree hsize [rW, rb])
          (fun r hr br w vr hbr hw hvr => ?_) (fun r hr B w vr hB hw hvr => ?_)
          (fun B vr hB hvr => hibp id B vr hB (by simpa [runValue?, hout] using hvr)) hb heval
          v hv'
        · exact hparents o refs hn r hr (hsize ▸ IR.Ref.read_lt hw) br vr hbr
            ((hread r hr w hw).trans hvr)
        · have hB' : (ibp[r.node]?).join = some B := by simpa [box?, h0 r hr] using hB
          exact hibp r.node B vr hB' ((hread r hr w hw).trans hvr)
      · cases hb

/-- Every bound of a table whose present entries `alphaStep?` replays encloses at `x` the flat
value of its node in a successful real run, when the interval table encloses the run's flat
values and an input node at `ctx.inputId` has flat value `x`. -/
theorem Alpha.encloses_of_run (G : IR.Graph) (P : IR.Payload ℝ)
    (ibp : Array (Option (FlatBox ℝ))) (alpha : Array (Option (FlatTensor ℝ)))
    (phases : Array (Option (Array ReLU.Phase))) (cert : Array (Option (FlatAffineBounds ℝ)))
    (ctx : AffineContext) (x : Tensor ℝ [ctx.inputDim])
    (inputs : List (ErasedValue ℝ)) (values : Array (List (ErasedValue ℝ)))
    (hcert : ∀ id (b : FlatAffineBounds ℝ), id < G.nodes.size → cert[id]! = some b →
      alphaStep? G P ibp alpha phases cert ctx id = some b)
    (hibp : ∀ id (B : FlatBox ℝ) (v : FlatTensor ℝ), (ibp[id]?).join = some B →
      runValue? values id = some v → Directed.Encloses B v)
    (hx : ∀ k p v, G.nodes[ctx.inputId]? = some (.input k p) →
    runValue? values ctx.inputId = some v →
      ∃ h : v.shape = ctx.inputDim, Tensor.castDim (α := ℝ) h v.tensor = x)
    (hrun : G.run P inputs = .ok values) :
    ∀ id, id < G.nodes.size → ∀ (b : FlatAffineBounds ℝ) (v : FlatTensor ℝ),
      cert[id]! = some b → runValue? values id = some v → EnclosesAtInput ctx x b v := by
  intro id
  induction id using Nat.strong_induction_on with
  | _ k ih =>
    intro hk b v hb hv
    refine transfer_of_run G P ibp alpha phases cert ctx x inputs values hibp hx hrun k hk
      (fun o refs hn r hr hlt br vr hbr hvr => ?_) b v (hcert k b hk hb) hv
    exact ih r.node hlt (lt_trans hlt hk) br vr (getElem!_of_join_eq_some hbr) hvr

/-- Every bound of the forward pass `runAlphaCROWN` encloses at `x` the flat value of its node in
a successful real run, when the interval table encloses the run's flat values and an input node at
`ctx.inputId` has flat value `x`. -/
theorem runAlphaCROWN_encloses (G : IR.Graph) (P : IR.Payload ℝ) (ctx : AffineContext)
    (ibp : Array (Option (FlatBox ℝ))) (x : Tensor ℝ [ctx.inputDim])
    (inputs : List (ErasedValue ℝ)) (values : Array (List (ErasedValue ℝ)))
    (hibp : ∀ id (B : FlatBox ℝ) (v : FlatTensor ℝ), (ibp[id]?).join = some B →
      runValue? values id = some v → Directed.Encloses B v)
    (hx : ∀ k p v, G.nodes[ctx.inputId]? = some (.input k p) →
    runValue? values ctx.inputId = some v →
      ∃ h : v.shape = ctx.inputDim, Tensor.castDim (α := ℝ) h v.tensor = x)
    (hrun : G.run P inputs = .ok values) :
    ∀ id (b : FlatAffineBounds ℝ) (v : FlatTensor ℝ),
      (runAlphaCROWN (context := inferInstance) G P ctx ibp)[id]! = some b →
      runValue? values id = some v → EnclosesAtInput ctx x b v := by
  let step := fun cert id => alphaStep? G P ibp (Array.replicate G.nodes.size none)
    (inferredPhases G ibp) cert ctx id
  change ∀ id (b : FlatAffineBounds ℝ) (v : FlatTensor ℝ),
    (tabulate step G.nodes.size)[id]! = some b →
    runValue? values id = some v → EnclosesAtInput ctx x b v
  intro id
  induction id using Nat.strong_induction_on with
  | _ k ih =>
    intro b v hb hv
    by_cases hk : k < G.nodes.size
    · have hself := tabulate_getElem?_self (step := step) hk
      rw [getElem!_def, hself] at hb
      refine Alpha.transfer_of_run G P ibp _ _ (tabulate step k) ctx x inputs values hibp
        hx hrun
        k hk (fun o refs hn r hr hlt br vr hbr hvr => ?_) b v hb hv
      have hlt' := tabulate_getElem?_of_lt (step := step) (j := r.node) hlt (le_of_lt hk)
      have hentry : (tabulate step G.nodes.size)[r.node]! = some br := by
        rw [getElem!_def, hlt', ← getElem!_def]
        exact getElem!_of_join_eq_some hbr
      exact ih r.node hlt br vr hentry hvr
    · rw [getElem!_neg _ k (by rw [size_tabulate]; omega)] at hb
      cases hb

end

end TorchLean.CROWN.Op
