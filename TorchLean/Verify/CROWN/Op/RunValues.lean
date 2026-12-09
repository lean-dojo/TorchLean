/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Op
public import TorchLean.Verify.CROWN.FlatBox.Flatten
public import TorchLean.Verify.CROWN.FlatBox.Concat
import TorchLean.Tensor.ShapeChange.Flatten

/-!
# Runs of operator graphs

The facts about a successful run of an operator graph (`TorchLean.IR.Node.eval`,
`TorchLean.IR.Graph.run`) that the enclosure proofs read. The readers hold at any scalar:
`runValues` is the table of flat values of output `0` of each node, `box?_runValues` reads it
through a reference and `join_runValues` reads it at a node (`runValue?`). `invoke_ok` decomposes
a successful invocation of an operator with one output, at any list of input ports: the references
decode at those ports to some rule inputs `xs` (`ReadsAs`, from `readsAs_of_ofErased`), and the
output is the rule's forward value on `xs`. At a known list of ports, `obtain` destructures
`ReadsAs` one port at a time.
`constValue?_of_eval` and `input_eval` give the outputs of a constant node and of an input node.
`flatOfSome_matmul` (through `IR.MatmulDims.matmulFlat_read`), `flat_scaledMatmul` and `flat_cat`
give the flat values of the matrix product, the scaled product and the concatenation, and at `ℝ` the
scaled product is the product times the scale (`scaledMatmul_eq_scale`).
-/

@[expose] public section

open TorchLean.Shape (rank_eq_length size)

namespace TorchLean.CROWN.Op

open Tensor
open Graph

noncomputable section

/-- The flat values of output `0` of each node of a run. -/
def runValues {α : Type} [Storage α]
    (values : Array (List (ErasedValue α))) : Array (Option (FlatTensor α)) :=
  values.map fun outs => outs[0]? >>= flatOf

/-- A reference to output `0` that reads `v` names the flat value of `v`. -/
theorem box?_runValues {α : Type} [Storage α]
    {earlier : Array (List (ErasedValue α))} {r : IR.Ref}
    {v : ErasedValue α} (h0 : r.out = 0) (h : r.read earlier = .ok v) :
    box? (runValues earlier) r = flatOf v := by
  unfold IR.Ref.read at h
  unfold box? runValues
  rw [h0] at h
  simp only [h0, ↓reduceIte, Array.getElem?_map]
  cases he : earlier[r.node]? with
  | none => simp [he, throw, throwThe, MonadExceptOf.throw] at h
  | some outs =>
    cases ho : outs[0]? with
    | none => simp [he, ho, throw, throwThe, MonadExceptOf.throw] at h
    | some w =>
      simp only [he, ho, Option.bind_eq_bind, Option.bind_some, pure, Except.pure,
        Except.ok.injEq] at h
      subst h
      simp [ho]

/-- The node a reference names holds, in the table, the value the reference names. -/
theorem join_of_box? {β : Type} {vals : Array (Option β)} {r : IR.Ref} {t : β}
    (h : box? vals r = some t) : (vals[r.node]?).join = some t := by
  unfold box? at h
  split at h
  · exact h
  · cases h

/-- The table of a run holds at each node the flat value of its output `0`. -/
theorem join_runValues {α : Type} [Storage α]
    (values : Array (List (ErasedValue α))) (id : Nat) :
    ((runValues values)[id]?).join = runValue? values id := by
  simp only [runValues, runValue?, Array.getElem?_map]
  cases values[id]? <;> rfl

/-- The flat value of node `id` of a run is the flat value of the first output of its entry. -/
theorem runValue?_eq {α : Type} [Storage α]
    {values : Array (List (ErasedValue α))} {id : Nat}
    {outs : List (ErasedValue α)} (h : values[id]? = some outs) :
    runValue? values id = outs[0]? >>= flatOf := by
  simp [runValue?, h]

/-- A value read at a port of the scalar flattens as the tensor it reads. -/
theorem flatOf_of_read {α : Type} [Storage α]
    {p : Port} {v : ErasedValue α} {x : p.Carrier α}
    (hp : p.kind = .value ∨ p.kind = .frozen ∨ p.kind = .detached) (h : p.read v = .ok x) :
    flatOf v = flatOf ⟨p, x⟩ := by
  obtain ⟨d, s⟩ := p
  obtain ⟨⟨e, t⟩, y⟩ := v
  simp only at hp
  rcases hp with rfl | rfl | rfl <;> cases e <;> (try cases ‹Port.Role›) <;>
    simp only [Port.read, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h <;>
    first
    | (split at h
       · rename_i hst
         cases hst
         cases h
         rfl
       · cases h)
    | (cases h)

/-- The references `refs`, read in `earlier`, decode at the ports `ps` to the values `xs`: there is
one reference per port, and each reads a value that its port decodes to the matching entry of
`xs`. At a known list of ports it unfolds to one existential per port (the reference, its value
and the port's decoding), which `obtain` destructures. -/
def ReadsAs {α : Type} [Storage α] (earlier : Array (List (ErasedValue α))) :
    List IR.Ref → (ps : List Port) → Port.Values α ps → Prop
  | refs, [], _ => refs = []
  | refs, p :: ps, (x, xs) => ∃ r rest v, refs = r :: rest ∧ r.read earlier = .ok v ∧
      p.read v = .ok x ∧ ReadsAs earlier rest ps xs

/-- If the references read to `values` and `Port.Values.ofErased ps` decodes `values` to `xs`, the
references satisfy `ReadsAs` at `ps` with `xs`. -/
theorem readsAs_of_ofErased {α : Type} [Storage α] {earlier : Array (List (ErasedValue α))} :
    ∀ {ps : List Port} {refs : List IR.Ref} {values : List (ErasedValue α)}
      {xs : Port.Values α ps}, refs.mapM (·.read earlier) = .ok values →
      Port.Values.ofErased ps values = .ok xs → ReadsAs earlier refs ps xs
  | ps, [], values, xs, hin, hx => by
    simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at hin
    subst hin
    cases ps with
    | nil => rfl
    | cons p ps => simp [Port.Values.ofErased, throw, throwThe, MonadExceptOf.throw] at hx
  | ps, r :: rest, values, xs, hin, hx => by
    simp only [List.mapM_cons, bind, Except.bind] at hin
    cases hr : r.read earlier with
    | error e => simp [hr] at hin
    | ok v =>
      cases hm : rest.mapM (·.read earlier) with
      | error e => simp [hr, hm] at hin
      | ok vs =>
        simp only [hr, hm, pure, Except.pure, Except.ok.injEq] at hin
        subst hin
        cases ps with
        | nil => simp [Port.Values.ofErased, throw, throwThe, MonadExceptOf.throw] at hx
        | cons p ps =>
          simp only [Port.Values.ofErased, bind, Except.bind] at hx
          cases hp : p.read v with
          | error e => simp [hp] at hx
          | ok y =>
            simp only [hp] at hx
            cases hrest : Port.Values.ofErased ps vs with
            | error e => simp [hrest] at hx
            | ok ys =>
              simp only [hrest, pure, Except.pure] at hx
              cases hx
              exact ⟨r, rest, v, rfl, hr, hp, readsAs_of_ofErased hm hrest⟩

/-- A successful invocation of an operator with one output port reads its references at its input
ports as some `xs` (`ReadsAs`), and outputs the rule's forward value on `xs`. -/
theorem invoke_ok {α : Type} [Storage α] [Context α] [Op.Capabilities α]
    {ps : List Port} {q : Port} {op : Op ps [q]}
    {rule : Op.Rule α ps [q]} (hs : op.rule? (α := α) = some rule)
    {refs : Array IR.Ref} {earlier : Array (List (ErasedValue α))}
    {outs : List (ErasedValue α)}
    (h : op.invoke (refs.toList.mapM (·.read earlier)) = .ok outs) :
    ∃ xs, ReadsAs earlier refs.toList ps xs ∧ outs = [⟨q, (rule.forward xs).1⟩] := by
  obtain ⟨values, xs, rule', -, hin, hx, hs', -, rfl⟩ := Op.invoke_eq_ok h
  rw [hs] at hs'
  cases hs'
  exact ⟨xs, readsAs_of_ofErased hin hx, rfl⟩

/-- The flat value of a value at a value port. -/
theorem flatOf_value {s : Shape} (x : Tensor ℝ s) :
    flatOf (⟨.value s, x⟩ : ErasedValue ℝ) = some (flatOfSome ⟨s, x⟩) := rfl

end
end TorchLean.CROWN.Op

namespace TorchLean.Tensor
noncomputable section
open TorchLean.Tensor

/-- A dimension cast keeps every zero-extended read. -/
theorem getAtOrZero_castDim {n n' : Nat} (h : n = n') (t : Tensor ℝ [n]) (i : Nat) :
    getAtOrZero (Tensor.castDim (α := ℝ) h t) [i] = getAtOrZero t [i] := by
  cases h
  rw [Tensor.castDim_self]

end
end TorchLean.Tensor

namespace TorchLean.CROWN.Op
open Tensor
open Graph
noncomputable section

/-- The flat value of the registered matrix product of two operands is the flat contraction over
the operator's layout (`matmulLayout`) of their flat values. -/
theorem flatOfSome_matmul {batchA batchB batch : Shape} {m n p : Nat} {lv rv : Bool}
    (hl : lv = true → m = 1) (hr : rv = true → p = 1)
    (hA : Shape.CanBroadcastTo batchA batch) (hB : Shape.CanBroadcastTo batchB batch)
    (x : Tensor ℝ (Shape.matmulLeft lv batchA m n))
    (y : Tensor ℝ (Shape.matmulRight rv batchB n p)) :
    flatOfSome ⟨Shape.matmulOut lv rv batch m p,
      Tensor.reshape (Tensor.batchMatmul hA hB
          (Tensor.reshape x _ (Shape.size_matmulLeft hl _ _))
          (Tensor.reshape y _ (Shape.size_matmulRight hr _ _)))
        _ (Shape.size_matmulOut hl hr _).symm⟩ =
      ⟨(matmulLayout lv rv batchA batchB batch m n p).outShape.size,
        IR.MatmulDims.matmulFlat (matmulLayout lv rv batchA batchB batch m n p)
          (flatOfSome ⟨_, x⟩).tensor (flatOfSome ⟨_, y⟩).tensor⟩ := by
  have hout : (matmulLayout lv rv batchA batchB batch m n p).outShape =
      Shape.matmulOut lv rv batch m p := by
    cases lv <;> cases rv <;> rfl
  have hsz : (matmulLayout lv rv batchA batchB batch m n p).outShape.size =
      (batch ++ [m, p]).size := by
    rw [hout]
    exact Shape.size_matmulOut hl hr batch
  have hread := IR.MatmulDims.matmulFlat_read (matmulLayout lv rv batchA batchB batch m n p) hA hB
    (Tensor.reshape x _ (Shape.size_matmulLeft hl _ _))
    (Tensor.reshape y _ (Shape.size_matmulRight hr _ _)) hsz
  have hcongr := IR.MatmulDims.matmulFlat_congr (matmulLayout lv rv batchA batchB batch m n p)
    (a₁ := (flatOfSome ⟨_, x⟩).tensor) (b₁ := (flatOfSome ⟨_, y⟩).tensor)
    (fun i => (Tensor.getAtOrZero_reshape_reshape x (Shape.size_matmulLeft hl batchA n) i).symm)
    (fun i => (Tensor.getAtOrZero_reshape_reshape y (Shape.size_matmulRight hr batchB n) i).symm)
  symm
  refine SomeTensorOf.mk_eq_mk (congrArg Shape.size hout) ?_
  have key := Tensor.reshape_eq_reshape_of_flat_read (Shape.size_matmulOut hl hr batch).symm
    (Tensor.castDim (α := ℝ) (congrArg Shape.size hout)
      (IR.MatmulDims.matmulFlat (matmulLayout lv rv batchA batchB batch m n p)
        (flatOfSome ⟨_, x⟩).tensor (flatOfSome ⟨_, y⟩).tensor))
    (Tensor.batchMatmul hA hB (Tensor.reshape x _ (Shape.size_matmulLeft hl _ _))
      (Tensor.reshape y _ (Shape.size_matmulRight hr _ _))) fun c => by
      rw [Tensor.getAtOrZero_castDim, hcongr]
      exact hread c
  have hflat := congrArg (fun t => Tensor.reshape t [_] (Shape.size_vector _).symm) key
  simp only [Tensor.reshape_reshape_self] at hflat
  exact hflat

/-- At `ℝ` the scaled matrix product is the matrix product times the scale: the reals have no
quotient replay (`QuotientArithmetic.supported` is false). -/
theorem scaledMatmul_eq_scale {batchA batchB batch : Shape} {m n p : Nat}
    (hA : Shape.CanBroadcastTo batchA batch) (hB : Shape.CanBroadcastTo batchB batch)
    (A : Tensor ℝ (batchA ++ [m, n])) (B : Tensor ℝ (batchB ++ [n, p])) (s : ℝ) :
    Attention.scaledMatmul hA hB A B s =
      Tensor.scale (Tensor.batchMatmul hA hB A B) s := by
  have hcommon : ∀ {L : Shape} (X : Tensor ℝ (L ++ [m, n])) (Y : Tensor ℝ (L ++ [n, p])),
      Tensor.matmulCommonBatch X Y =
        Tensor.zipEach L [m, p] Tensor.matmul X Y := by
    intro L X Y
    induction L with
    | scalar => rfl
    | dim d rest ih =>
        rw [Tensor.zipEach_dim]
        show Tensor.stackLeading _ = Tensor.stackLeading _
        congr 1
        funext j
        exact ih _ _
  apply Tensor.ext
  intro c
  rw [Attention.scaledMatmul, Attention.scaledProducts_apply]
  simp only [Tensor.scale, Tensor.batchMatmul, hcommon]
  rw [show ∀ {t : Shape} (f : ℝ → ℝ) (x : Tensor ℝ t) (i : Shape.Coord t),
      Tensor.get (Tensor.map f x) i = f (x i) from fun f x i =>
        Tensor.map_apply f x i]
  rw [Tensor.zipEach_apply]
  simp only [Attention.scaledProductsSlice_one
    Numeric.QuotientArithmetic.supported_real, Bool.false_eq_true, ↓reduceIte]
  exact Tensor.map_apply _ _ _

/-- The flat value of the registered scaled matrix product of two operands and a scale is the flat
contraction over the operator's layout times the scale. -/
theorem flat_scaledMatmul {batchA batchB batch : Shape} {m n p : Nat} {lv rv : Bool}
    (hl : lv = true → m = 1) (hr : rv = true → p = 1)
    (hA : Shape.CanBroadcastTo batchA batch) (hB : Shape.CanBroadcastTo batchB batch)
    (x : Tensor ℝ (Shape.matmulLeft lv batchA m n))
    (y : Tensor ℝ (Shape.matmulRight rv batchB n p)) (s : Tensor ℝ []) :
    flatOfSome ⟨Shape.matmulOut lv rv batch m p,
      Tensor.reshape (Attention.scaledMatmul hA hB
          (Tensor.reshape x _ (Shape.size_matmulLeft hl _ _))
          (Tensor.reshape y _ (Shape.size_matmulRight hr _ _)) s.item)
        _ (Shape.size_matmulOut hl hr _).symm⟩ =
      ⟨(matmulLayout lv rv batchA batchB batch m n p).outShape.size,
        Tensor.map (fun z => z * getAtOrZero (flatOfSome ⟨[], s⟩).tensor [0])
          (IR.MatmulDims.matmulFlat (matmulLayout lv rv batchA batchB batch m n p)
            (flatOfSome ⟨_, x⟩).tensor (flatOfSome ⟨_, y⟩).tensor)⟩ := by
  have hs : getAtOrZero (flatOfSome ⟨[], s⟩).tensor [0] = s.item :=
    (getAtOrZero_eq_getScalar (flatOfSome ⟨[], s⟩).tensor ⟨0, Nat.one_pos⟩).trans
      (getScalar_reshape_linearize s PUnit.unit)
  rw [scaledMatmul_eq_scale, hs]
  have hm := flatOfSome_matmul hl hr hA hB x y
  have hmap : ∀ {a b : FlatTensor ℝ}, a = b →
      (⟨a.shape, Tensor.map (fun z => z * s.item) a.tensor⟩ : FlatTensor ℝ) =
      ⟨b.shape, Tensor.map (fun z => z * s.item) b.tensor⟩ := fun h => by subst h; rfl
  refine Eq.trans ?_ (hmap hm)
  have hreshape : ∀ {t u : Shape} (f : ℝ → ℝ) (z : Tensor ℝ t) (h : t.size = u.size),
      Tensor.reshape (Tensor.map f z) u h = Tensor.map f (Tensor.reshape z u h) := by
    intro t u f z h
    exact (Tensor.map_reshape _ _ _).symm
  simp only [flatOfSome, Tensor.scale]
  rw [hreshape, hreshape]

/-- Over references whose reads hold their flat values in `vals`, the references of a concatenation
read at its ports name the flat values of its inputs. -/
theorem mapM_box?_cat {s : Shape} (dim : Fin s.rank) {earlier : Array (List (ErasedValue ℝ))}
    {vals : Array (Option (FlatTensor ℝ))} :
    ∀ (sizes : List Nat) {refs : List IR.Ref}
      {xs : Port.Values ℝ (sizes.map fun n => .value (s.set dim n))},
      ReadsAs earlier refs _ xs →
      (∀ r ∈ refs, ∀ v, r.read earlier = .ok v → box? vals r = flatOf v) →
      refs.mapM (box? vals) =
        some (List.ofFn fun i =>
          flatOfSome ⟨_, List.TProd.parts _ sizes xs i⟩)
  | [], refs, xs, hreads, hvals => by
      obtain rfl : refs = [] := hreads
      rfl
  | n :: rest, refs, xs, hreads, hvals => by
      obtain ⟨x, xs'⟩ := xs
      obtain ⟨r, rs, v, rfl, hr, hv, hrs⟩ := hreads
      have ih := mapM_box?_cat dim rest hrs fun r' hr' =>
        hvals r' (List.mem_cons_of_mem _ hr')
      rw [List.mapM_cons, hvals r (by simp) _ hr, flatOf_of_read (Or.inl rfl) hv,
        flatOf_value, ih, List.ofFn_succ]
      rfl

/-- The flat value of a concatenation is the checked flat concatenation over its layout
(`catLayout`) of the flat values of its inputs. -/
theorem flat_cat {s : Shape} (dim : Fin s.rank) (sizes : List Nat)
    (xs : (i : Fin sizes.length) → Tensor ℝ (s.set dim (sizes.get i))) (out : Shape)
    (hout : out = s.set dim (∑ i, sizes.get i)) :
    CatLayout.catValues? (α := ℝ) (catLayout s dim sizes)
        (List.ofFn fun i => flatOfSome ⟨_, xs i⟩).toArray =
      some (flatOfSome ⟨out, Tensor.cat dim sizes.get xs out hout⟩) := by
  have hdim : dim.val < s.length := by rw [← Shape.rank_eq_length]; exact dim.isLt
  have h' : ∀ i : Fin sizes.length,
      s.set dim (sizes.get i) = (catLayout s dim sizes).parentShape i :=
    fun i => List.set_eq_take_cons_drop _ hdim
  rw [Tensor.cat_eq_concatAxis dim sizes.get xs out hout (s.take dim) (s.drop (dim + 1)) sizes rfl
    (fun _ => rfl) (List.set_eq_take_cons_drop · hdim)
    (by simp [List.length_take, Nat.min_eq_left hdim.le]), List.toArray_ofFn]
  have hfam : (fun i => flatOfSome ⟨_, xs i⟩) = fun i =>
      (⟨((catLayout s dim sizes).parentShape i).size,
         Tensor.reshape (Tensor.castShape (xs i) (h' i)) [_]
             (Shape.size_vector _).symm⟩ :
        FlatTensor ℝ) := by
    funext i
    exact congrArg flatOfSome (SomeTensor.ofTensor_castShape (xs i) (h' i)).symm
  rw [hfam]
  exact (CatLayout.catValues?_flatten (catLayout s dim sizes) fun i =>
    Tensor.castShape (xs i) (h' i)).trans rfl

end
end TorchLean.CROWN.Op

namespace TorchLean.IR.Ref
noncomputable section
open TorchLean.Tensor

/-- A reference reads the same value from any table that agrees below its node. -/
theorem read_of_agree {α : Type} [Storage α] {pre values : Array (List (ErasedValue α))} {j : Nat}
    (hagree : ∀ k, k < j → pre[k]? = values[k]?) (hsize : pre.size = j) {r : IR.Ref}
    {v : ErasedValue α} (h : r.read pre = .ok v) : r.read values = .ok v := by
  have hlt := IR.Ref.read_lt h
  unfold IR.Ref.read at h ⊢
  rwa [← hagree r.node (hsize ▸ hlt)]

end
end TorchLean.IR.Ref

namespace TorchLean.CROWN.Op
open Tensor
open Graph
noncomputable section

/-- A constant node's outputs are the value `constValue?` gives. -/
theorem constValue?_of_eval {α : Type} [Storage α] [Context α] [Op.Capabilities α]
    {G : IR.Graph} {P : IR.Payload α} {inputs : List (ErasedValue α)}
    {earlier : Array (List (ErasedValue α))} {c : Nat} {p : Port}
    {outs : List (ErasedValue α)} (hn : G.nodes[c]? = some (.const p))
    (h : (IR.Node.const p).eval P inputs earlier c = .ok outs) :
    ∃ v, constValue? G P c = some v ∧ outs = [v] := by
  simp only [IR.Node.eval] at h
  cases hP : P.const? c with
  | none => simp [hP, throw, throwThe, MonadExceptOf.throw] at h
  | some w =>
    simp only [hP, bind, Except.bind] at h
    cases hr : p.read w with
    | error e => simp [hr] at h
    | ok x =>
      simp only [hr, pure, Except.pure, Except.ok.injEq] at h
      refine ⟨⟨p, x⟩, ?_, h.symm⟩
      simp [constValue?, hn, hP, hr, Except.toOption]

/-- Each element of a list whose `mapM` succeeds has a successful image under any function that
fails whenever the element's read fails. -/
theorem read_of_mapM {α : Type} [Storage α] {β : Type} {earlier : Array (List (ErasedValue α))}
    {f : IR.Ref → Except String β}
    (hf : ∀ r y, f r = .ok y → ∃ v, r.read earlier = .ok v) :
    ∀ {l : List IR.Ref} {vs : List β}, l.mapM f = .ok vs →
      ∀ r ∈ l, ∃ v, r.read earlier = .ok v
  | [], _, _, r, hr => by simp at hr
  | x :: xs, vs, h, r, hr => by
      simp only [List.mapM_cons, bind, Except.bind] at h
      cases hx : f x with
      | error e => simp [hx] at h
      | ok y =>
        cases hxs : xs.mapM f with
        | error e => simp [hx, hxs] at h
        | ok ys =>
          rcases List.mem_cons.mp hr with rfl | hr
          · exact hf _ y hx
          · exact read_of_mapM hf hxs r hr

/-- An input node's outputs are its graph input read at its port. -/
theorem input_eval {α : Type} [Storage α] [Context α] [Op.Capabilities α]
    {P : IR.Payload α} {inputs : List (ErasedValue α)}
    {earlier : Array (List (ErasedValue α))} {id k : Nat} {p : Port}
    {outs : List (ErasedValue α)}
    (h : (IR.Node.input k p).eval P inputs earlier id = .ok outs) :
    ∃ x y, inputs[k]? = some x ∧ p.read x = .ok y ∧ outs = [⟨p, y⟩] := by
  simp only [IR.Node.eval] at h
  cases hx : inputs[k]? with
  | none => simp [hx, throw, throwThe, MonadExceptOf.throw] at h
  | some x =>
    simp only [hx, bind, Except.bind] at h
    cases hr : p.read x with
    | error e => simp [hr] at h
    | ok y =>
      simp only [hr, pure, Except.pure, Except.ok.injEq] at h
      exact ⟨x, y, rfl, hr, h.symm⟩

/-- An entry of a successful `mapM` over references is the image of the reference at its
position. -/
theorem mapM_getElem? {β : Type} {f : IR.Ref → Option β} :
    ∀ {refs : List IR.Ref} {xs : List β}, refs.mapM f = some xs →
      ∀ (i : Nat) (y : β), xs[i]? = some y → ∃ r, refs[i]? = some r ∧ f r = some y
  | [], xs, h, i, y, hy => by
      simp only [List.mapM_nil, pure, Option.some.injEq] at h
      subst h
      simp at hy
  | r :: rs, xs, h, i, y, hy => by
      simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, pure,
        Option.some.injEq] at h
      obtain ⟨y₀, hy₀, ys, hys, rfl⟩ := h
      cases i with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at hy
        exact ⟨r, rfl, hy ▸ hy₀⟩
      | succ i =>
        simp only [List.getElem?_cons_succ] at hy
        obtain ⟨r', hr', hfr'⟩ := mapM_getElem? hys i y hy
        exact ⟨r', by simpa using hr', hfr'⟩

/-- A present entry of a table of optional entries is the table's entry at its index. -/
theorem getElem!_of_join_eq_some {β : Type} {a : Array (Option β)} {i : Nat} {x : β}
    (h : (a[i]?).join = some x) : a[i]! = some x := by
  cases ha : a[i]? with
  | none => simp [ha] at h
  | some y =>
    simp only [ha, Option.join_some] at h
    subst h
    rw [getElem!_pos a i (Array.getElem?_eq_some_iff.mp ha).1, (Array.getElem?_eq_some_iff.mp ha).2]

/-- A present entry `box?` returns is the array's entry at the reference's node. -/
theorem getElem!_of_box? {β : Type} {a : Array (Option β)} {r : IR.Ref} {x : β}
    (h : box? a r = some x) : a[r.node]! = some x :=
  getElem!_of_join_eq_some (join_of_box? h)

end

end TorchLean.CROWN.Op
