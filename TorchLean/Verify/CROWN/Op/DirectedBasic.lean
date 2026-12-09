/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Op.Exec
public import TorchLean.Verify.CROWN.Op.RunValues
public import TorchLean.Verify.CROWN.Op.Conv
public import TorchLean.Verify.CROWN.FlatBox.Directed
public import TorchLean.Tensor.Reduce.Sum
import TorchLean.Verify.CROWN.BoundOps.Interval
public import TorchLean.Verify.CROWN.LayerNorm.Enclosure
public import TorchLean.Verify.CROWN.FlatBox.Transfer
import TorchLean.NN.Attention.CausalMask
import TorchLean.NN.Softmax.HardMask
import TorchLean.NN.Softmax.Axis
import TorchLean.Verify.CROWN.FlatBox.Softplus
import TorchLean.NN.Softmax

/-!
# Enclosures of the rounded IBP boxes at lawful endpoint operations

A box encloses a real flat value when it has the value's width and its endpoints, read as reals,
bound every coordinate (`Encloses`). A value of the scalar is read as a real through `realValue`,
which maps the tensors of value, frozen and detached ports through `toReal` and keeps index,
Boolean and integer tensors, and `RealPayload` and `ReadsRealConsts` say that a real payload holds
the real values of the rounded constants.

The lemmas here are stated at a scalar with lawful endpoint operations (`LawfulBoundOps`), and the
few that also need the nonlinear ones take them as instance arguments. At a node of an operator from
one or two value ports to a value port, a transfer that encloses the rule's real forward on every
enclosed input encloses the node's flat value (`encloses_one`, `encloses_two`). The boxes of
pointwise and binary maps enclose the real images (`encloses_unary`, `encloses_binary`,
`binaryBox?_encloses`), and so do the coordinatewise boxes of scalar enclosures (`encloses_bounds`)
and the boxes of `pointwiseBox?` at any number of operands (`pointwiseBox?_encloses`). The endpoint
box of a monotone rule that commutes with `toReal` encloses its real output
(`endpointsBox?_encloses`). The directed fiber sum of a reduction over any axes encloses the real
fiber sum (`reduceSumBounds_encloses`), as the window sum of a pooling does
(`poolSumBounds_encloses`). The softmax box along any axis, with or without a mask, within `[0, 1]`,
encloses the real probabilities (`Op.Directed.softmax_encloses`). The directed contraction of a
matrix product encloses the real contraction (`contractBox?_encloses`), a concatenation places the
box of each input at that input's coordinates (`encloses_cat`), and a convolution's box encloses the
real convolution of the real kernel and bias (`encloses_conv`).
-/

@[expose] public section

open FloatLib.Numerics (Interval MathFunctions)
open TorchLean.Shape.Coord (equivFin equivFin_apply linearize)
open TorchLean.Shape (size_append)
open TorchLean.Shape.Coord (linearize_unlinearize unlinearize)
open TorchLean.Shape.Coord (unlinearize_linearize)
open TorchLean.Shape (rank_eq_length)
open TorchLean.Shape (Coord)

namespace TorchLean.CROWN.Directed

open Tensor
open scoped BigOperators

noncomputable section

open Tensor (unflattenVector)

variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]

local notation "value" => LawfulBoundOps.toReal (α := α)

/-- A shaped endpoint pair encloses a real tensor at every coordinate. -/
def TensorEncloses {s : Shape} (lo hi : Tensor α s) (x : Tensor ℝ s) : Prop :=
  ∀ c : s.Coord, value (lo c) ≤ x c ∧ x c ≤ value (hi c)

/-- Reconstruct a real tensor from its row-major graph coordinates. -/
def realTensor (s : Shape) (f : Nat → ℝ) : Tensor ℝ s :=
  Tensor.reshape (Tensor.ofFn fun i => f i.val) s (Shape.size_vector _)

/-- `realTensor` reads the flat graph value at the row-major position of each coordinate. -/
@[simp] theorem realTensor_apply (s : Shape) (f : Nat → ℝ) (c : s.Coord) :
    realTensor s f c = f (Coord.linearize c).val := by
  unfold realTensor
  rw [← Tensor.getScalar_reshape_linearize, Tensor.reshape_reshape_self, getScalar_ofFn]

/-- Reshaping both endpoints and the tensor keeps an enclosure. -/
theorem TensorEncloses.reshape {s t : Shape} {lo hi : Tensor α s} {x : Tensor ℝ s}
    (h : TensorEncloses lo hi x)
    (hsize : Shape.size s = Shape.size t) :
    TensorEncloses (lo.reshape t hsize) (hi.reshape t hsize) (x.reshape t hsize) := by
  intro c
  simpa only [Tensor.reshape_apply_reshapeEquiv] using
    h (Coord.reshapeEquiv hsize c)

/-- Reshaping flat endpoints and a flat tensor to the shape `s` keeps an enclosure. -/
theorem TensorEncloses.unflatten {s : Shape} {lo hi : Tensor α [s.size]}
    {x : Tensor ℝ [s.size]} (h : TensorEncloses lo hi x) :
    TensorEncloses (Tensor.reshape lo s (Shape.size_vector _)) (Tensor.reshape hi s
        (Shape.size_vector _))
      (Tensor.reshape x s (Shape.size_vector _)) :=
  h.reshape (Shape.size_toList_flatten s).symm

/-- A vector enclosure is an enclosure of every entry. -/
theorem tensorEncloses_vector_iff {n : Nat} {lo hi : Tensor α [n]} {x : Tensor ℝ [n]} :
    TensorEncloses lo hi x ↔
      ∀ i, value (lo.getScalar i) ≤ x.getScalar i ∧
        x.getScalar i ≤ value (hi.getScalar i) := by
  simp only [TensorEncloses, getScalar_eq_apply, Prod.forall]
  constructor
  · exact fun h i => h i PUnit.unit
  · intro h i c
    cases c
    exact h i

/-- Flattened endpoint bounds recover enclosure of the shaped real input. -/
theorem tensorEncloses_unflattenVector {s : Shape} {B : FlatBox α} {f : Nat → ℝ}
    (hd : B.dim = s.size) (hB : RowEncloses B s.size f) :
    TensorEncloses (unflattenVector B.dim B.box.lo hd) (unflattenVector B.dim B.box.hi hd)
      (realTensor s f) := by
  obtain ⟨d, lo, hi⟩ := B
  dsimp only at hd
  subst d
  simp only [unflattenVector, castShape_self, realTensor]
  apply TensorEncloses.unflatten
  rw [tensorEncloses_vector_iff]
  simpa only [getScalar_ofFn] using rowEncloses_iff.mp hB

open Graph

end
end TorchLean.CROWN.Directed

namespace TorchLean.CROWN.Interval
noncomputable section
open TorchLean.Tensor
open scoped BigOperators
open TorchLean.Tensor (unflattenVector)
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- `Interval.ofNat n` encloses `n`. -/
theorem ofNat_encloses (n : Nat) :
    LawfulBoundOps.Contains (Interval.ofNat (α := α) n) n := by
  induction n with
  | zero => simp [LawfulBoundOps.Contains, Interval.ofNat, LawfulBoundOps.toReal_zero (α := α)]
  | succ n ih =>
    simp only [LawfulBoundOps.Contains, Interval.ofNat, List.range_succ, List.foldl_append,
      List.foldl_cons, List.foldl_nil] at ih ⊢
    push_cast
    have hd := LawfulBoundOps.addDown_le (List.foldl (fun b _ => (⟨BoundOps.addDown b.lo 1,
      BoundOps.addUp b.hi 1⟩ : Interval α)) ⟨0, 0⟩ (List.range n)).lo 1
    have hu := LawfulBoundOps.le_addUp (List.foldl (fun b _ => (⟨BoundOps.addDown b.lo 1,
      BoundOps.addUp b.hi 1⟩ : Interval α)) ⟨0, 0⟩ (List.range n)).hi 1
    rw [LawfulBoundOps.toReal_one (α := α)] at hd hu
    exact ⟨by linarith [ih.1], by linarith [ih.2]⟩

end
end TorchLean.CROWN.Interval

namespace TorchLean

open Softmax TorchLean.Tensor
open Vec
open scoped BigOperators

noncomputable section

open CROWN (LawfulBoundOps)

/-- A singleton innermost row has probability one, independently of its logit. -/
theorem Softmax.innermost_eq_one {s : Shape} (x : Tensor ℝ s)
    (hwidth : Shape.rowWidth s = 1) (c : s.Coord) :
    (innermost x) c = 1 := by
  rw [innermost_apply_row]
  have h (n : Nat) (hn : n = 1) (v : Vec n) (i : Fin n) : Vec.softmax v i = 1 := by
    subst n
    exact Vec.softmax_fin_one v i
  exact h _ hwidth _ _

/-- The actual real softmax along any valid axis has probability-valued coordinates. -/
theorem CROWN.Directed.softmax_mem_Icc {s : Shape} (axis : Nat) [Shape.AxisInBounds axis s]
    (x : Tensor ℝ s) (c : s.Coord) :
    (Tensor.softmax x ⟨axis, Shape.AxisInBounds.proof⟩) c ∈ Set.Icc (0 : ℝ) 1 := by
  rw [Tensor.softmax_apply]
  exact vec_mem_unitInterval _ _ _

/-- The only allowed entry of a softmax row has probability one, with or without a mask. -/
theorem Softmax.vec_eq_one_of_unique {n : Nat} (x : Tensor ℝ [n]) (mask : Option (Tensor Bool [n]))
    (i : Fin n) (hi : allowed mask i = true) (hunique : ∀ j, allowed mask j = true → j = i) :
    (vec x mask).getScalar i = 1 := by
  have hsum : ∑ j, (if allowed mask j then Real.exp (x.getScalar j) else 0) =
      if allowed mask i then Real.exp (x.getScalar i) else 0 :=
    Finset.sum_eq_single i (fun j _ hji => ite_eq_right fun hj => hji (hunique j hj))
      (fun h => absurd (Finset.mem_univ i) h)
  rw [getScalar_vec, hsum, ite_eq_left hi]
  exact div_self (Real.exp_ne_zero _)

end

end TorchLean

namespace TorchLean.CROWN.Op.Directed

open Tensor
open Graph
open CROWN.Directed
open Linear

variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]

local notation "value" => LawfulBoundOps.toReal (α := α)

noncomputable section

/-- A box encloses a real flat tensor: it has the tensor's width, and its endpoints, read as reals,
bound every coordinate. -/
def Encloses (B : FlatBox α) (v : FlatTensor ℝ) : Prop :=
  RowEncloses B v.shape fun i => getAtOrZero v.tensor [i]

/-- The real carrier of a rounded carrier at a port: a tensor of the scalar read through
`toReal`, an index, Boolean or integer tensor unchanged. -/
def realCarrier : (p : Port) → p.Carrier α → p.Carrier ℝ
  | ⟨.value, _⟩, x => Tensor.map value x
  | ⟨.frozen, _⟩, x => Tensor.map value x
  | ⟨.detached, _⟩, x => Tensor.map value x
  | ⟨.index _, _⟩, x => x
  | ⟨.bool, _⟩, x => x
  | ⟨.integer _ _, _⟩, x => x

/-- The real value of a rounded value: its port, with the real carrier. -/
def realValue (v : ErasedValue α) : ErasedValue ℝ := ⟨v.1, realCarrier v.1 v.2⟩

/-- Reading a real value at a port reads the rounded value and takes the real carrier. -/
theorem read_realValue (p : Port) (v : ErasedValue α) :
    p.read (realValue v) = (p.read v).map (realCarrier p) := by
  obtain ⟨⟨e, t⟩, x⟩ := v
  obtain ⟨d, s⟩ := p
  rcases d with r₁ | _ | _ | _ <;> rcases e with r₂ | _ | _ | _ <;> (try cases r₁) <;>
    (try cases r₂) <;>
    simp only [realValue, Port.read, realCarrier] <;>
    first
    | (by_cases h : t = s
       · subst h; simp [pure, Except.pure, Except.map, realCarrier]
       · simp [h, throw, throwThe, MonadExceptOf.throw, Except.map])
    | (simp [throw, throwThe, MonadExceptOf.throw, Except.map]; done)
    | (rename_i b₁ b₂
       by_cases h : b₂ = b₁ ∧ t = s
       · obtain ⟨rfl, rfl⟩ := h; simp [pure, Except.pure, Except.map, realCarrier]
       · have h' : ¬ (⟨.index b₂, t⟩ : Port) = ⟨.index b₁, s⟩ := fun e => h (by cases e; simp)
         simp [h', throw, throwThe, MonadExceptOf.throw, Except.map])
    | (rename_i s₁ w₁ s₂ w₂
       by_cases h : (s₂ = s₁ ∧ w₂ = w₁) ∧ t = s
       · obtain ⟨⟨rfl, rfl⟩, rfl⟩ := h; simp [pure, Except.pure, Except.map, realCarrier]
       · simp [h, throw, throwThe, MonadExceptOf.throw, Except.map])

/-- The real payload holds the real value of each constant of the rounded payload. -/
def RealPayload (Pr : IR.Payload ℝ) (P : IR.Payload α) : Prop :=
  ∀ k, Pr.const? k = (P.const? k).map realValue

/-- At `ℝ` the real value of a value is the value itself. -/
theorem realValue_real (v : ErasedValue ℝ) : realValue v = v := by
  obtain ⟨⟨d, s⟩, x⟩ := v
  cases d <;> (try cases ‹Port.Role›) <;>
    first | rfl | exact congrArg (Sigma.mk _) (Tensor.map_id x)

/-- At `ℝ` every payload holds the real values of its own constants. -/
theorem realPayload_self (P : IR.Payload ℝ) : RealPayload P P := fun k => by
  cases P.const? k with
  | none => rfl
  | some v => exact congrArg some (realValue_real v).symm

/-- A pointwise map at a value port: if a box encloses the flat entries of `x` and a transfer
encloses `F` coordinatewise, its box encloses the flat entries of `map f x`, for `f = F`. -/
theorem encloses_map {s : Shape} {x : Tensor ℝ s} {f F : ℝ → ℝ} (hf : ∀ z, f z = F z)
    {Bx B : FlatBox α} (hx : Encloses Bx (Graph.flatOfSome ⟨s, x⟩))
    (htransfer : ∀ {g : Nat → ℝ}, RowEncloses Bx s.size g →
      RowEncloses B s.size fun i => F (g i)) :
    Encloses B (Graph.flatOfSome ⟨s, Tensor.map f x⟩) := by
  refine (htransfer hx).congr fun i => ?_
  simp only [Graph.flatOfSome, Tensor.reshape_vector_map,
    getAtOrZero_eq_getScalar, getScalar_map, hf]

/-- A pointwise binary operation at value ports: if two boxes enclose the flat entries of `x` and
`y` and a transfer encloses `F` coordinatewise, its box encloses the flat entries of
`zipWith f x y`, for `f = F`. -/
theorem encloses_zipWith {s : Shape} {x y : Tensor ℝ s} {f F : ℝ → ℝ → ℝ}
    (hf : ∀ a b, f a b = F a b) {Bx By B : FlatBox α}
    (hx : Encloses Bx (Graph.flatOfSome ⟨s, x⟩))
    (hy : Encloses By (Graph.flatOfSome ⟨s, y⟩))
    (htransfer : ∀ {g h : Nat → ℝ}, RowEncloses Bx s.size g → RowEncloses By s.size h →
      RowEncloses B s.size fun i => F (g i) (h i)) :
    Encloses B (Graph.flatOfSome ⟨s, Tensor.zipWith f x y⟩) := by
  refine (htransfer hx hy).congr fun i => ?_
  simp only [Graph.flatOfSome, Tensor.reshape_vector_zipWith,
    getAtOrZero_eq_getScalar, getScalar_zipWith, hf]

/-- A pointwise ternary operation at value ports: if three boxes enclose the flat entries of `x`,
`y` and `z` and a transfer encloses `F` coordinatewise, its box encloses the flat entries of
`zipWith3 f x y z`, for `f = F`. -/
theorem encloses_zipWith3 {s : Shape} {x y z : Tensor ℝ s} {f F : ℝ → ℝ → ℝ → ℝ}
    (hf : ∀ a b c, f a b c = F a b c) {Bx By Bz B : FlatBox α}
    (hx : Encloses Bx (Graph.flatOfSome ⟨s, x⟩))
    (hy : Encloses By (Graph.flatOfSome ⟨s, y⟩))
    (hz : Encloses Bz (Graph.flatOfSome ⟨s, z⟩))
    (htransfer : ∀ {g h k : Nat → ℝ}, RowEncloses Bx s.size g → RowEncloses By s.size h →
      RowEncloses Bz s.size k → RowEncloses B s.size fun i => F (g i) (h i) (k i)) :
    Encloses B (Graph.flatOfSome ⟨s, Tensor.zipWith3 f x y z⟩) := by
  refine (htransfer hx hy hz).congr fun i => ?_
  simp only [Graph.flatOfSome, Tensor.reshape_vector_zipWith3, getAtOrZero_eq_getScalar,
    Tensor.getScalar_eq_apply, Tensor.zipWith3_apply, hf]

/-- A constant node holds, in the real payload, the real value of its rounded constant. -/
theorem constValue?_real {G : IR.Graph} {P : IR.Payload α} {Pr : IR.Payload ℝ}
    (hP : RealPayload Pr P) (c : Nat) :
    constValue? G Pr c = (constValue? G P c).map realValue := by
  unfold constValue?
  cases hn : G.nodes[c]? with
  | none => rfl
  | some n =>
    cases n with
    | input k p => rfl
    | op o refs => rfl
    | const p =>
      simp only [hP c]
      cases hc : P.const? c with
      | none => rfl
      | some v =>
        simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, read_realValue]
        cases hr : p.read v with
        | error e => rfl
        | ok x => rfl

/-- Each reference among `refs` to output `0` of a constant node of the rounded payload that reads
a value in the real table `earlier` reads the real value of that constant. -/
def ReadsRealConsts (G : IR.Graph) (P : IR.Payload α)
    (earlier : Array (List (ErasedValue ℝ))) (refs : List IR.Ref) : Prop :=
  ∀ r ∈ refs, ∀ w, r.read earlier = .ok w → r.out = 0 → ∀ v, constValue? G P r.node = some v →
    w = realValue v

/-- A reference that names a rounded constant at a port reads, at that port, the constant's real
carrier. -/
theorem read_constAt?_carrier {G : IR.Graph} {P : IR.Payload α}
    {earlier : Array (List (ErasedValue ℝ))} {refs : List IR.Ref}
    (hc : ReadsRealConsts G P earlier refs) {r : IR.Ref} (hr : r ∈ refs) {p : Port}
    {x : p.Carrier α} (h : constAt? G P r p = some x) {w : ErasedValue ℝ}
    (hw : r.read earlier = .ok w) {y : p.Carrier ℝ} (hy : p.read w = .ok y) :
    y = realCarrier p x := by
  unfold constAt? at h
  by_cases h0 : r.out = 0
  · simp only [h0, ↓reduceIte] at h
    cases hcv : constValue? G P r.node with
    | none => simp [hcv] at h
    | some v =>
      simp only [hcv, Option.bind_eq_bind, Option.bind_some] at h
      obtain rfl := hc r hr w hw h0 v hcv
      rw [read_realValue] at hy
      cases hrv : p.read v with
      | error e => simp [hrv, Except.map] at hy
      | ok z =>
        simp only [hrv, Except.toOption, Option.some.injEq] at h
        subst h
        simp only [hrv, Except.map, Except.ok.injEq] at hy
        exact hy.symm
  · simp [h0] at h

/-- `read_constAt?_carrier` at a value port: the constant's real tensor. -/
theorem read_constAt? {G : IR.Graph} {P : IR.Payload α}
    {earlier : Array (List (ErasedValue ℝ))} {refs : List IR.Ref}
    (hc : ReadsRealConsts G P earlier refs) {r : IR.Ref} (hr : r ∈ refs) {s : Shape}
    {x : Tensor α s} (h : constAt? G P r (.value s) = some x) {w : ErasedValue ℝ}
    (hw : r.read earlier = .ok w) {y : Tensor ℝ s} (hy : (Port.value s).read w = .ok y) :
    y = Tensor.map value x :=
  read_constAt?_carrier hc hr h hw hy

/-- A box enclosing the flat tensor of `y` encloses the flat value of the outputs `[y]` at a value
port. -/
theorem encloses_out {t : Shape} {y : Tensor ℝ t} {B : FlatBox α}
    (h : Encloses B (Graph.flatOfSome ⟨t, y⟩)) :
    ∀ v, (([⟨.value t, y⟩] : List (ErasedValue ℝ))[0]? >>= flatOf) = some v → Encloses B v := by
  intro v hv
  obtain rfl := Option.some.inj hv
  exact h

/-- When each reference among `refs` has a box enclosing the value it reads, the box of a reference
among them encloses the flat tensor it reads at a value port. -/
theorem encloses_read {boxes : Array (Option (FlatBox α))} {earlier : Array (List (ErasedValue ℝ))}
    {refs : List IR.Ref}
    (hpe : ∀ r ∈ refs, ∀ (Br : FlatBox α) (w : ErasedValue ℝ) (v : FlatTensor ℝ),
      box? boxes r = some Br → r.read earlier = .ok w → flatOf w = some v → Encloses Br v)
    {r : IR.Ref} (hr : r ∈ refs) {Br : FlatBox α} (hB : box? boxes r = some Br)
    {w : ErasedValue ℝ} (hread : r.read earlier = .ok w) {s : Shape} {x : Tensor ℝ s}
    (hx : (Port.value s).read w = .ok x) : Encloses Br (Graph.flatOfSome ⟨s, x⟩) :=
  hpe r hr Br w _ hB hread ((flatOf_of_read (Or.inl rfl) hx).trans (flatOf_value x))

/-- An operator from one value port to one value port, with a transfer `T` taking each box that
encloses the flat entries of an input `x` to a box enclosing those of the rule's forward value on
`x`: at a node of a run whose reference's box encloses the value it reads, the transfer's box
encloses the node's flat value. The box `B` is given by a function `C` of the node's references
(`ibp?` or `cert?` at the operator) whose box on one reference is the transfer's. -/
theorem encloses_one {s t : Shape} {op : Op [.value s] [.value t]}
    {rule : Op.Rule ℝ [.value s] [.value t]} (hs : op.rule? (α := ℝ) = some rule)
    {T : FlatBox α → Option (FlatBox α)}
    (hT : ∀ {x : Tensor ℝ s} {Bx B : FlatBox α}, Encloses Bx (Graph.flatOfSome ⟨s, x⟩) →
      T Bx = some B → Encloses B (Graph.flatOfSome ⟨t, (rule.forward (x, ())).1⟩))
    {boxes : Array (Option (FlatBox α))} {earlier : Array (List (ErasedValue ℝ))}
    {refs : Array IR.Ref} {B : FlatBox α} {outs : List (ErasedValue ℝ)}
    (hpe : ∀ r ∈ refs.toList, ∀ (Br : FlatBox α) (w : ErasedValue ℝ) (v : FlatTensor ℝ),
      box? boxes r = some Br → r.read earlier = .ok w → flatOf w = some v → Encloses Br v)
    {C : List IR.Ref → Option (FlatBox α)} (hc : C refs.toList = some B)
    (hC : ∀ r, C [r] = some B → (box? boxes r >>= T) = some B)
    (h : op.invoke (refs.toList.mapM (·.read earlier)) = .ok outs) :
    ∀ v, (outs[0]? >>= flatOf) = some v → Encloses B v := by
  obtain ⟨⟨x, ⟨⟩⟩, ⟨r, _, w, hr, hread, hx, rfl⟩, rfl⟩ := invoke_ok hs h
  rw [hr] at hc hpe
  obtain ⟨Br, hBr, hT'⟩ := Option.bind_eq_some_iff.mp (hC r hc)
  exact encloses_out (hT (encloses_read hpe (by simp) hBr hread hx) hT')

/-- An operator from two value ports to one value port, with a transfer `T` taking boxes that
enclose the flat entries of inputs `x₁` and `x₂` to a box enclosing those of the rule's forward
value on them: at a node of a run whose references' boxes enclose the values they read, the
transfer's box encloses the node's flat value. As in `encloses_one`, `B` is given by a function `C`
of the node's references whose box on two references is the transfer's. -/
theorem encloses_two {s₁ s₂ t : Shape} {op : Op [.value s₁, .value s₂] [.value t]}
    {rule : Op.Rule ℝ [.value s₁, .value s₂] [.value t]} (hs : op.rule? (α := ℝ) = some rule)
    {T : FlatBox α → FlatBox α → Option (FlatBox α)}
    (hT : ∀ {x₁ : Tensor ℝ s₁} {x₂ : Tensor ℝ s₂} {B₁ B₂ B : FlatBox α},
      Encloses B₁ (Graph.flatOfSome ⟨s₁, x₁⟩) → Encloses B₂ (Graph.flatOfSome ⟨s₂, x₂⟩) →
      T B₁ B₂ = some B → Encloses B (Graph.flatOfSome ⟨t, (rule.forward (x₁, x₂, ())).1⟩))
    {boxes : Array (Option (FlatBox α))} {earlier : Array (List (ErasedValue ℝ))}
    {refs : Array IR.Ref} {B : FlatBox α} {outs : List (ErasedValue ℝ)}
    (hpe : ∀ r ∈ refs.toList, ∀ (Br : FlatBox α) (w : ErasedValue ℝ) (v : FlatTensor ℝ),
      box? boxes r = some Br → r.read earlier = .ok w → flatOf w = some v → Encloses Br v)
    {C : List IR.Ref → Option (FlatBox α)} (hc : C refs.toList = some B)
    (hC : ∀ r₁ r₂, C [r₁, r₂] = some B → ∃ B₁ B₂, box? boxes r₁ = some B₁ ∧
      box? boxes r₂ = some B₂ ∧ T B₁ B₂ = some B)
    (h : op.invoke (refs.toList.mapM (·.read earlier)) = .ok outs) :
    ∀ v, (outs[0]? >>= flatOf) = some v → Encloses B v := by
  obtain ⟨⟨x₁, x₂, ⟨⟩⟩, ⟨r₁, _, w₁, hr, hread₁, hx₁, r₂, _, w₂, rfl, hread₂, hx₂, rfl⟩, rfl⟩ :=
    invoke_ok hs h
  rw [hr] at hc hpe
  obtain ⟨B₁, B₂, hB₁, hB₂, hT'⟩ := hC r₁ r₂ hc
  exact encloses_out (hT (encloses_read hpe (by simp) hB₁ hread₁ hx₁)
    (encloses_read hpe (by simp) hB₂ hread₂ hx₂) hT')

/-- `encloses_one` for a unary operator whose real forward is the pointwise map `f`, with a
transfer `T` enclosing `F = f` coordinatewise. -/
theorem encloses_unary {s : Shape} {op : Op [.value s] [.value s]}
    {rule : Op.Rule ℝ [.value s] [.value s]} (hs : op.rule? (α := ℝ) = some rule)
    {f F : ℝ → ℝ} (hforward : ∀ x, (rule.forward (x, ())).1 = Tensor.map f x)
    (hf : ∀ z, f z = F z) {T : FlatBox α → Option (FlatBox α)}
    (hT : ∀ {Bx B : FlatBox α} {g : Nat → ℝ}, RowEncloses Bx s.size g → T Bx = some B →
      RowEncloses B s.size fun i => F (g i))
    {boxes : Array (Option (FlatBox α))} {earlier : Array (List (ErasedValue ℝ))}
    {refs : Array IR.Ref} {B : FlatBox α} {outs : List (ErasedValue ℝ)}
    (hpe : ∀ r ∈ refs.toList, ∀ (Br : FlatBox α) (w : ErasedValue ℝ) (v : FlatTensor ℝ),
      box? boxes r = some Br → r.read earlier = .ok w → flatOf w = some v → Encloses Br v)
    {C : List IR.Ref → Option (FlatBox α)} (hc : C refs.toList = some B)
    (hC : ∀ r, C [r] = some B → (box? boxes r >>= T) = some B)
    (h : op.invoke (refs.toList.mapM (·.read earlier)) = .ok outs) :
    ∀ v, (outs[0]? >>= flatOf) = some v → Encloses B v :=
  encloses_one hs (fun hx hB => by rw [hforward]; exact encloses_map hf hx fun hg => hT hg hB)
    hpe hc hC h

/-- `encloses_unary` with the transfer `mapEnclosure? enclose` of a scalar enclosure
`enclose` of `F`. -/
theorem encloses_bounds {s : Shape} {op : Op [.value s] [.value s]}
    {rule : Op.Rule ℝ [.value s] [.value s]} (hs : op.rule? (α := ℝ) = some rule)
    {f F : ℝ → ℝ} (hforward : ∀ x, (rule.forward (x, ())).1 = Tensor.map f x)
    (hf : ∀ z, f z = F z) {enclose : Interval α → Option (Interval α)}
    (hE : UnaryEnclosure LawfulBoundOps.Contains F enclose)
    {boxes : Array (Option (FlatBox α))} {earlier : Array (List (ErasedValue ℝ))}
    {refs : Array IR.Ref} {B : FlatBox α} {outs : List (ErasedValue ℝ)}
    (hpe : ∀ r ∈ refs.toList, ∀ (Br : FlatBox α) (w : ErasedValue ℝ) (v : FlatTensor ℝ),
      box? boxes r = some Br → r.read earlier = .ok w → flatOf w = some v → Encloses Br v)
    {C : List IR.Ref → Option (FlatBox α)} (hc : C refs.toList = some B)
    (hC : ∀ r, C [r] = some B → (box? boxes r >>= FlatBox.mapEnclosure? enclose) = some B)
    (h : op.invoke (refs.toList.mapM (·.read earlier)) = .ok outs) :
    ∀ v, (outs[0]? >>= flatOf) = some v → Encloses B v :=
  encloses_unary hs hforward hf
      (fun hx hb => CROWN.FlatBox.mapEnclosure?_encloses hE hx hb) hpe hc hC h

/-- `encloses_two` for a binary operator whose real forward is the pointwise `zipWith f`, with a
transfer `T` enclosing `F = f` coordinatewise. -/
theorem encloses_binary {s : Shape} {op : Op [.value s, .value s] [.value s]}
    {rule : Op.Rule ℝ [.value s, .value s] [.value s]}
    (hs : op.rule? (α := ℝ) = some rule) {f F : ℝ → ℝ → ℝ}
    (hforward : ∀ x y, (rule.forward (x, y, ())).1 = Tensor.zipWith f x y)
    (hf : ∀ a b, f a b = F a b) {T : FlatBox α → FlatBox α → Option (FlatBox α)}
    (hT : ∀ {Bx By B : FlatBox α} {g h : Nat → ℝ}, RowEncloses Bx s.size g →
      RowEncloses By s.size h → T Bx By = some B → RowEncloses B s.size fun i => F (g i) (h i))
    {boxes : Array (Option (FlatBox α))} {earlier : Array (List (ErasedValue ℝ))}
    {refs : Array IR.Ref} {B : FlatBox α} {outs : List (ErasedValue ℝ)}
    (hpe : ∀ r ∈ refs.toList, ∀ (Br : FlatBox α) (w : ErasedValue ℝ) (v : FlatTensor ℝ),
      box? boxes r = some Br → r.read earlier = .ok w → flatOf w = some v → Encloses Br v)
    {C : List IR.Ref → Option (FlatBox α)} (hc : C refs.toList = some B)
    (hC : ∀ r₁ r₂, C [r₁, r₂] = some B → ∃ B₁ B₂, box? boxes r₁ = some B₁ ∧
      box? boxes r₂ = some B₂ ∧ T B₁ B₂ = some B)
    (h : op.invoke (refs.toList.mapM (·.read earlier)) = .ok outs) :
    ∀ v, (outs[0]? >>= flatOf) = some v → Encloses B v :=
  encloses_two hs (fun hx hy hB => by
    rw [hforward]; exact encloses_zipWith hf hx hy fun hg hh => hT hg hh hB) hpe hc hC h

/-- Enclosure at a width is enclosure at an equal width. -/
theorem rowEncloses_width {B : FlatBox α} {n n' : Nat} {f : Nat → ℝ} (h : n = n')
    (H : RowEncloses B n f) : RowEncloses B n' f := h ▸ H

/-- Reading a dimension cast back as a flat vector reads the same entries. -/
theorem getAtOrZero_eqRec {n n' : Nat} (h : n = n') (v : Tensor ℝ [n]) (i : Nat) :
    getAtOrZero (h ▸ v : Tensor ℝ [n']) [i] = getAtOrZero v [i] := by
  subst h
  rfl

/-- Flat entry `n * t.size + q` of a map over the leading axes is flat entry `q` of the map at
sample `n`, the `n`-th row of the input viewed with one leading axis. -/
theorem getAtOrZero_mapLeading {lead s t : Shape} (f : Tensor ℝ s → Tensor ℝ t)
    (x : Tensor ℝ (lead ++ s)) (h : (lead ++ s).size = Shape.size (lead.size :: s))
    (n : Fin lead.size) (q : Fin t.size) :
    getAtOrZero (Tensor.reshape (Tensor.mapLeading lead f x) [_] (Shape.size_vector _).symm)
        [n.val * t.size + q.val] =
      getAtOrZero (Tensor.reshape (f (Tensor.unstack (Tensor.reshape x (lead.size :: s) h) n))
        [_] (Shape.size_vector _).symm) [q.val] := by
  have h₂ : Shape.size (lead.size :: t) = (lead ++ t).size := by
    simp only [Shape.size_cons, Shape.size_append]
  rw [Tensor.mapLeading_eq_reshape lead f x h h₂, reshape_vector_reshape,
    getAtOrZero_eqRec]
  have hi : n.val * t.size + q.val < (Shape.dim lead.size t).size := by
    simp only [Shape.size_cons]
    nlinarith [n.isLt, q.isLt]
  rw [Tensor.getAtOrZero_eq_getScalar _ ⟨_, hi⟩, Tensor.getAtOrZero_eq_getScalar _ q]
  exact Tensor.getScalar_reshape_stackLeading (fun i => f (Tensor.unstack (Tensor.reshape x _
      h) i)) n q hi

/-- The entry of row `n` at a coordinate `c` of a tensor viewed with one leading axis is its flat
entry `n * t.size + c`. -/
theorem getAtOrZero_unstack_reshape {s t : Shape} {m : Nat} (x : Tensor ℝ s)
    (h : s.size = Shape.size (m :: t)) (n : Fin m) (c : t.Coord) :
    getAtOrZero (Tensor.unstack (Tensor.reshape x (m :: t) h) n) (Shape.Coord.toList t c) =
      getAtOrZero (Tensor.reshape x [_] (Shape.size_vector _).symm)
        [n.val * t.size + (Coord.linearize c).val] := by
  rw [Tensor.getAtOrZero_coord_toList _ c rfl]
  simp only [Tensor.unstack_apply]
  rw [← Tensor.getAtOrZero_reshape_linearize (Tensor.reshape x (m :: t) h) (n, c),
    reshape_vector_reshape, getAtOrZero_eqRec]
  congr 2
  have hl := Coord.linearize_cons_val (n := m) (s := t) n c
  rw [hl, Nat.add_comm, Nat.mul_comm]

omit [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α] in
/-- The flat value of a mean squared error has one entry: the mean of the squared differences of
the flat entries of its operands (an empty sum over an empty shape, divided by zero, is zero). -/
theorem flat_mseLoss {s : Shape} (y t : Tensor ℝ s) :
    getAtOrZero (Graph.flatOfSome ⟨[], Tensor.scalar (Tensor.mseLoss y t)⟩).tensor
        [0] =
      (∑ i : Fin s.size, (getAtOrZero (Graph.flatOfSome ⟨s, y⟩).tensor [i.val] -
        getAtOrZero (Graph.flatOfSome ⟨s, t⟩).tensor [i.val]) ^ 2) / s.size := by
  rw [show getAtOrZero (Graph.flatOfSome
      ⟨[], Tensor.scalar (Tensor.mseLoss y t)⟩).tensor [0] =
      (Tensor.scalar (Tensor.mseLoss y t)).item from
    Tensor.getAtOrZero_reshape_linearize _ PUnit.unit, item_scalar,
    Tensor.mseLoss_of_isFinite y t (Context.isFinite_real _),
    Tensor.sum_eq_coord_sum, ← (Coord.equivFin s).sum_comp]
  have hsum : ∑ c : s.Coord, ((y - t) * (y - t)) c =
      ∑ c : s.Coord, (getAtOrZero (Graph.flatOfSome ⟨s, y⟩).tensor
        [((Coord.equivFin s) c).val] -
        getAtOrZero (Graph.flatOfSome ⟨s, t⟩).tensor
          [((Coord.equivFin s) c).val]) ^ 2 := by
    refine Finset.sum_congr rfl fun c _ => ?_
    simp only [Graph.flatOfSome, Coord.equivFin_apply,
      Tensor.getAtOrZero_reshape_linearize, Tensor.mul_apply, Tensor.sub_apply, pow_two]
  rw [hsum]
  by_cases hs : s.size = 0
  · have : IsEmpty s.Coord := ⟨fun c => (Fin.cast hs (Coord.equivFin s c)).elim0⟩
    rw [Tensor.meanDenominator_of_size_eq_zero hs]
    simp
  · rw [Tensor.meanDenominator_of_size_pos (Nat.pos_of_ne_zero hs), Context.divNat_real]

omit [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α] in
/-- The flat value of a summed squared error has one entry: the sum of the squared differences of
the flat entries of its operands. -/
theorem flat_mseLoss_sum {s : Shape} (y t : Tensor ℝ s) :
    getAtOrZero (Graph.flatOfSome ⟨[], Tensor.scalar (Tensor.mseLoss y t .sum)⟩).tensor
        [0] =
      ∑ i : Fin s.size, (getAtOrZero (Graph.flatOfSome ⟨s, y⟩).tensor [i.val] -
        getAtOrZero (Graph.flatOfSome ⟨s, t⟩).tensor [i.val]) ^ 2 := by
  rw [show getAtOrZero (Graph.flatOfSome
      ⟨[], Tensor.scalar (Tensor.mseLoss y t .sum)⟩).tensor [0] =
      (Tensor.scalar (Tensor.mseLoss y t .sum)).item from
    Tensor.getAtOrZero_reshape_linearize _ PUnit.unit, item_scalar,
    Tensor.mseLoss_sum, Tensor.sum_eq_coord_sum, ← (Coord.equivFin s).sum_comp]
  refine Finset.sum_congr rfl fun c _ => ?_
  simp only [Graph.flatOfSome, Coord.equivFin_apply,
    Tensor.getAtOrZero_reshape_linearize, Tensor.mul_apply, Tensor.sub_apply, pow_two]

omit [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α] in
/-- Entry `i` of the flat value of `Tensor.mulDivTangent a b c da db dc` is
`Context.mulDivTangent` of entry `i` of the flat values of its operands. -/
theorem flat_mulDivTangent {s : Shape} (a b c da db dc : Tensor ℝ s) (i : Fin s.size) :
    getAtOrZero (Graph.flatOfSome ⟨s, Tensor.mulDivTangent a b c da db dc⟩).tensor [i.val] =
      Context.mulDivTangent (getAtOrZero (Graph.flatOfSome ⟨s, a⟩).tensor [i.val])
        (getAtOrZero (Graph.flatOfSome ⟨s, b⟩).tensor [i.val])
        (getAtOrZero (Graph.flatOfSome ⟨s, c⟩).tensor [i.val])
        (getAtOrZero (Graph.flatOfSome ⟨s, da⟩).tensor [i.val])
        (getAtOrZero (Graph.flatOfSome ⟨s, db⟩).tensor [i.val])
        (getAtOrZero (Graph.flatOfSome ⟨s, dc⟩).tensor [i.val]) := by
  simp only [Graph.flatOfSome, getAtOrZero_eq_getScalar, Tensor.getScalar_reshape_equivFin,
    Tensor.mulDivTangent_apply]

/-- The endpoints of a box that encloses the flat entries of `x`, read at the shape of `x`,
enclose `x` at every coordinate. -/
theorem encloses_reshape {s : Shape} {Bx : FlatBox α} {x : Tensor ℝ s}
    (hx : Encloses Bx (Graph.flatOfSome ⟨s, x⟩)) (h : Bx.dim = s.size) (c : s.Coord) :
    value (Tensor.reshape Bx.box.lo s ((Shape.size_vector _).trans h) c) ≤ x c ∧
      x c ≤ value (Tensor.reshape Bx.box.hi s ((Shape.size_vector _).trans h) c) := by
  obtain ⟨d, lo, hi⟩ := Bx
  simp only at h
  subst h
  have key : ∀ v : Tensor α [s.size], getAtOrZero v [(Coord.linearize c).val] =
      Tensor.reshape v s ((Shape.size_vector _).trans rfl) c := by
    intro v
    conv_lhs => rw [← reshape_reshape_self v ((Shape.size_vector _).trans rfl)
      (Shape.size_vector _).symm]
    exact Tensor.getAtOrZero_reshape_linearize _ c
  have hxc := Tensor.getAtOrZero_reshape_linearize x c
  have hc : value (getAtOrZero lo [(Coord.linearize c).val]) ≤
      getAtOrZero (Tensor.reshape x [s.size] (Shape.size_vector _).symm)
        [(Coord.linearize c).val] ∧
      getAtOrZero (Tensor.reshape x [s.size] (Shape.size_vector _).symm)
        [(Coord.linearize c).val] ≤ value (getAtOrZero hi [(Coord.linearize c).val]) :=
    hx.2 (Coord.linearize c)
  rw [hxc, key, key] at hc
  exact hc

end
end TorchLean.CROWN.Op.Directed

namespace TorchLean.CROWN.FlatBox
noncomputable section
open TorchLean.Tensor
open TorchLean.CROWN.Graph
open TorchLean.CROWN.Directed
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- Squaring uses directed endpoint products, with zero as a lower bound across zero. -/
theorem square_encloses {x : FlatBox α}
    {n : Nat} {f : Nat → ℝ} (hx : RowEncloses x n f) :
    RowEncloses (FlatBox.square x) n (fun i => (f i) ^ 2) := by
  obtain ⟨d, lo, hi⟩ := x
  have hd := hx.1
  change d = n at hd
  subst hd
  rw [rowEncloses_iff] at hx
  simp only [FlatBox.square]
  rw [rowEncloses_iff]
  intro i
  simpa only [getScalar_ofFn, Interval.square, pow_two] using
      Interval.square_encloses (hx i).1 (hx i).2

end
end TorchLean.CROWN.FlatBox

namespace TorchLean.CROWN.Op.Directed
open Tensor
open Graph
open CROWN.Directed
open Linear
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
noncomputable section

/-- `scaleBounds c` encloses `x c`. -/
theorem scaleBounds_enclosure (c : α) :
    UnaryEnclosure LawfulBoundOps.Contains (fun x => x * value c) (scaleBounds c) := by
  rintro ⟨lo, hi⟩ J x h hx
  cases Option.some.inj h
  exact Interval.mul_encloses hx ⟨le_rfl, le_rfl⟩

/-- `clampBounds a b` encloses `min (max x a) b`, for any `a` and `b`. -/
theorem clampBounds_enclosure (a b : α) :
    UnaryEnclosure LawfulBoundOps.Contains (fun x => min (max x (value a)) (value b))
      (clampBounds a b) := by
  rintro ⟨lo, hi⟩ J x h ⟨hlo, hhi⟩
  cases Option.some.inj h
  simp only [LawfulBoundOps.Contains, Interval.map, LawfulBoundOps.toReal_minimum,
    LawfulBoundOps.toReal_maximum]
  exact ⟨min_le_min (max_le_max hlo le_rfl) le_rfl, min_le_min (max_le_max hhi le_rfl) le_rfl⟩

/-- `leakyReLUBounds a` encloses `x` above 0 and `a x` at most 0, for any sign of `a`. -/
theorem leakyReLUBounds_enclosure (a : α) :
    UnaryEnclosure LawfulBoundOps.Contains (fun x => if 0 < x then x else value a * x)
      (leakyReLUBounds a) := by
  rintro ⟨lo, hi⟩ J x h ⟨hlo, hhi⟩
  have hpos : ∀ e : α, 0 < e ↔ 0 < value e := fun e => by
    rw [LawfulBoundOps.lt_iff, LawfulBoundOps.toReal_zero]
  unfold leakyReLUBounds at h
  split_ifs at h with h₀ h₁
  · cases Option.some.inj h
    have hx : 0 < x := ((hpos lo).mp h₀).trans_le hlo
    simp only [hx, ↓reduceIte]
    exact ⟨hlo, hhi⟩
  · cases Option.some.inj h
    simp only [LawfulBoundOps.Contains, LawfulBoundOps.toReal_minimum,
      LawfulBoundOps.toReal_maximum, LawfulBoundOps.toReal_zero]
    have hlo0 : value lo ≤ 0 := not_lt.mp fun h' => h₀ ((hpos lo).mpr h')
    have hhi0 : 0 < value hi := (hpos hi).mp h₁
    have hd := LawfulBoundOps.mulDown_le a lo
    have hu := LawfulBoundOps.le_mulUp a lo
    split_ifs with hx
    · exact ⟨(min_le_right _ _).trans hx.le, hhi.trans (le_max_right _ _)⟩
    · have hx0 : x ≤ 0 := not_lt.mp hx
      rcases le_total 0 (value a) with ha | ha
      · have h₂ : value a * value lo ≤ value a * x := mul_le_mul_of_nonneg_left hlo ha
        have h₃ : value a * x ≤ 0 := mul_nonpos_of_nonneg_of_nonpos ha hx0
        exact ⟨(min_le_left _ _).trans (hd.trans h₂),
          h₃.trans (hhi0.le.trans (le_max_right _ _))⟩
      · have h₂ : value a * x ≤ value a * value lo := mul_le_mul_of_nonpos_left hlo ha
        have h₃ : 0 ≤ value a * x := mul_nonneg_of_nonpos_of_nonpos ha hx0
        exact ⟨(min_le_right _ _).trans h₃, h₂.trans (hu.trans (le_max_left _ _))⟩
  · cases Option.some.inj h
    have hx : ¬ 0 < x := fun hx => h₁ ((hpos hi).mpr (hx.trans_le hhi))
    simp only [hx, ↓reduceIte, mul_comm (value a) x]
    exact Interval.mul_encloses (al := lo) (au := hi) ⟨hlo, hhi⟩ ⟨le_rfl, le_rfl⟩

/-- `zeroHullBounds` encloses every map whose value lies between its argument and 0. -/
theorem zeroHullBounds_enclosure {f : ℝ → ℝ} (hf : ∀ x, min x 0 ≤ f x ∧ f x ≤ max x 0) :
    UnaryEnclosure LawfulBoundOps.Contains f (zeroHullBounds (α := α)) := by
  rintro ⟨lo, hi⟩ J x h ⟨hlo, hhi⟩
  cases Option.some.inj h
  simp only [LawfulBoundOps.Contains, LawfulBoundOps.toReal_minimum, LawfulBoundOps.toReal_maximum,
    LawfulBoundOps.toReal_zero]
  exact ⟨(min_le_min hlo le_rfl).trans (hf x).1, (hf x).2.trans (max_le_max hhi le_rfl)⟩

/-- A real `x g` with a gate `g` in `[0, 1]` lies between `x` and 0. -/
theorem mul_gate_mem {x g : ℝ} (h₀ : 0 ≤ g) (h₁ : g ≤ 1) :
    min x 0 ≤ x * g ∧ x * g ≤ max x 0 := by
  rcases le_total 0 x with hx | hx
  · exact ⟨(min_le_right _ _).trans (mul_nonneg hx h₀),
      (mul_le_of_le_one_right hx h₁).trans (le_max_left _ _)⟩
  · exact ⟨(min_le_left _ _).trans (le_mul_of_le_one_right hx h₁),
      (mul_nonpos_of_nonpos_of_nonneg hx h₀).trans (le_max_right _ _)⟩

end
end TorchLean.CROWN.Op.Directed

namespace TorchLean.Activation
noncomputable section
open TorchLean.CROWN TorchLean.CROWN.Op.Directed
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- At `ℝ`, the tanh GELU `x (1 + tanh u) / 2` lies between `x` and 0. -/
theorem geluTanh_mem_real (x : ℝ) :
    min x 0 ≤ Activation.geluTanh x ∧ Activation.geluTanh x ≤ max x 0 := by
  have h := mul_gate_mem (x := x)
    (g := (1 + Real.tanh (Activation.geluBeta * (x + Activation.geluKappa * (x * x * x))))
      / 2)
    (by linarith [Real.neg_one_lt_tanh (Activation.geluBeta *
      (x + Activation.geluKappa * (x * x * x)))])
    (by linarith [Real.tanh_lt_one (Activation.geluBeta *
      (x + Activation.geluKappa * (x * x * x)))])
  have he : Activation.geluTanh x = x * ((1 + Real.tanh (Activation.geluBeta *
      (x + Activation.geluKappa * (x * x * x)))) / 2) := by
    simp only [Activation.geluTanh, Context.isInf_real, Bool.false_eq_true, ↓reduceIte,
      MathFunctions.tanh, Context.tanh]
    push_cast
    ring
  rw [he]
  exact h

end
end TorchLean.Activation

namespace TorchLean.CROWN.Op.Directed
open Tensor
open Graph
open CROWN.Directed
open Linear
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
noncomputable section

/-- At `ℝ`, the exact GELU `x (1 + erf (x √½)) / 2` lies between `x` and 0. -/
theorem gelu_mem_real (x : ℝ) :
    min x 0 ≤ x * ((1 / 2 : ℚ) : ℝ) * (1 + Erf.erf (x * MathFunctions.sqrt ((1 / 2 : ℚ) : ℝ))) ∧
      x * ((1 / 2 : ℚ) : ℝ) * (1 + Erf.erf (x * MathFunctions.sqrt ((1 / 2 : ℚ) : ℝ))) ≤
        max x 0 := by
  have h := mul_gate_mem (x := x)
    (g := (1 + erf (x * MathFunctions.sqrt ((1 / 2 : ℚ) : ℝ))) / 2)
    (by linarith [neg_one_lt_erf (x * MathFunctions.sqrt ((1 / 2 : ℚ) : ℝ))])
    (by linarith [erf_lt_one (x * MathFunctions.sqrt ((1 / 2 : ℚ) : ℝ))])
  have he : x * ((1 / 2 : ℚ) : ℝ) * (1 + Erf.erf (x * MathFunctions.sqrt ((1 / 2 : ℚ) : ℝ))) =
      x * ((1 + erf (x * MathFunctions.sqrt ((1 / 2 : ℚ) : ℝ))) / 2) := by
    show x * ((1 / 2 : ℚ) : ℝ) * (1 + erf _) = _
    push_cast
    ring
  rw [he]
  exact h

/-- If a box encloses the flat entries of `x`, and bounds that enclose `x` at every coordinate give
bounds enclosing `y` at each output coordinate, `coordwiseBox?` encloses the flat entries of `y`. -/
theorem coordwiseBox?_encloses {s t : Shape}
    {bound : Tensor α s → Tensor α s → t.Coord → Option (Interval α)} {Bx B : FlatBox α}
    {x : Tensor ℝ s} {y : Tensor ℝ t} (hx : Encloses Bx (Graph.flatOfSome ⟨s, x⟩))
    (hy : ∀ lo hi, (∀ c, value (lo c) ≤ x c ∧ x c ≤ value (hi c)) →
      ∀ o b, bound lo hi o = some b → LawfulBoundOps.Contains b (y o))
    (h : coordwiseBox? bound Bx = some B) :
    Encloses B (Graph.flatOfSome ⟨t, y⟩) := by
  unfold coordwiseBox? at h
  split at h
  · rename_i hd
    obtain ⟨bounds, hb, h⟩ := Option.bind_eq_some_iff.mp h
    obtain rfl := Option.some.inj h
    refine ⟨rfl, fun (i : Fin t.size) => ?_⟩
    have hi := hy _ _ (encloses_reshape hx hd) _ _
      (Tensor.sequenceFinM_get_of_eq_some hb i)
    have hyi : getAtOrZero (Tensor.reshape y [t.size] (Shape.size_vector _).symm) [i.val] =
        y (Coord.unlinearize i) := by
      conv_lhs => rw [← Coord.linearize_unlinearize i]
      exact Tensor.getAtOrZero_reshape_linearize y _
    show value (getAtOrZero (Tensor.ofFn fun j => (bounds j).lo) [i.val]) ≤
        getAtOrZero (Tensor.reshape y [t.size] (Shape.size_vector _).symm) [i.val] ∧
      getAtOrZero (Tensor.reshape y [t.size] (Shape.size_vector _).symm) [i.val] ≤
        value (getAtOrZero (Tensor.ofFn fun j => (bounds j).hi) [i.val])
    rw [hyi, getAtOrZero_eq_getScalar, getAtOrZero_eq_getScalar, getScalar_ofFn, getScalar_ofFn]
    exact hi
  · cases h

/-- `poolSumBounds` encloses the window sum of a pooling of `x` when its endpoints
enclose `x` at every coordinate. -/
theorem poolSumBounds_encloses {s : Shape} {window : Shape.Window s.rank}
    {ceilMode : Bool} {lo hi : Tensor α s}
    {x : Tensor ℝ s} (hx : ∀ c, value (lo c) ≤ x c ∧ x c ≤ value (hi c))
    (o : (s.pool window ceilMode).Coord) :
    LawfulBoundOps.Contains (poolSumBounds lo hi o)
      ((List.finRange (Shape.size (s.poolWindow window))).foldl
        (fun acc i => acc + Tensor.poolInput x o (Coord.unlinearize i)) 0) := by
  have hs := sum_encloses
    (fun i => Tensor.poolInput lo o (Coord.unlinearize i))
    (fun i => Tensor.poolInput hi o (Coord.unlinearize i))
    (fun i => Tensor.poolInput x o (Coord.unlinearize i))
    fun i => by
      unfold Tensor.poolInput
      rcases Tensor.poolSource o (Coord.unlinearize i) with _ | c
      · simp [LawfulBoundOps.toReal_zero (α := α)]
      · exact hx c
  rw [Fin.sum_univ_def, List.sum_eq_foldl, List.foldl_map] at hs
  exact hs

/-- `reduceSumBounds` encloses the fiber sum of a reduction of `x` over `dims` when its endpoints
enclose `x` at every coordinate. -/
theorem reduceSumBounds_encloses {s : Shape} {dims : List (Fin s.rank)} {keepdim : Bool}
    {lo hi : Tensor α s} {x : Tensor ℝ s} (hx : ∀ c, value (lo c) ≤ x c ∧ x c ≤ value (hi c))
    (o : (s.reduce dims keepdim).Coord) :
    LawfulBoundOps.Contains (reduceSumBounds lo hi o)
      ((List.finRange (Shape.size (s.selectAxes dims))).foldl
        (fun acc i => acc + x (s.reduceSource dims keepdim o (Coord.unlinearize i))) 0) := by
  have hs := sum_encloses
    (fun i => lo (s.reduceSource dims keepdim o (Coord.unlinearize i)))
    (fun i => hi (s.reduceSource dims keepdim o (Coord.unlinearize i)))
    (fun i => x (s.reduceSource dims keepdim o (Coord.unlinearize i))) fun i => hx _
  rw [Fin.sum_univ_def, List.sum_eq_foldl, List.foldl_map] at hs
  exact hs

/-- A box of the width of `y` whose endpoints, read at the linear index of every coordinate `c`,
bound `y c` encloses the flat entries of `y`. -/
theorem encloses_of_coord {t : Shape} {B : FlatBox α} {y : Tensor ℝ t} (hd : B.dim = t.size)
    (hy : ∀ c : t.Coord, value (getAtOrZero B.box.lo [(Coord.linearize c).val]) ≤ y c ∧
      y c ≤ value (getAtOrZero B.box.hi [(Coord.linearize c).val])) :
    Encloses B (Graph.flatOfSome ⟨t, y⟩) := by
  refine ⟨hd, fun ⟨n, hn⟩ => ?_⟩
  have hn' : n < t.size := hn
  have h := hy (Coord.unlinearize ⟨n, hn'⟩)
  have e := Tensor.getAtOrZero_reshape_linearize y (Coord.unlinearize ⟨n, hn'⟩)
  rw [Coord.linearize_unlinearize] at h e
  simp only [Graph.flatOfSome]
  dsimp only at h e ⊢
  rw [e]
  exact h

/-- The endpoint box of an operator on one value port encloses the operator's real value `F x`
when the box `Bx` encloses `x`, for a rule at `α` that computes the monotone real map `F` of the
real values (`hnat`, `hmono`): the rule on the lower and on the upper endpoint bounds `F x`
coordinatewise. -/
theorem endpointsBox?_encloses {s t : Shape} {op : Op [.value s] [.value t]} {hop : EndpointOp op}
    {rule : Op.Rule α [.value s] [.value t]} {F : Tensor ℝ s → Tensor ℝ t}
    (hs : op.rule? (α := α) = some rule)
    (hnat : ∀ (x : Tensor α s) (c : t.Coord),
      value ((rule.forward (x, ())).1 c) = F (Tensor.map value x) c)
    (hmono : ∀ x y : Tensor ℝ s, (∀ c, x c ≤ y c) → ∀ c, F x c ≤ F y c)
    {Bx B : FlatBox α} {x : Tensor ℝ s}
    (hx : Encloses Bx (Graph.flatOfSome ⟨s, x⟩))
    (hB : endpointsBox? hop Bx = some B) :
    Encloses B (Graph.flatOfSome ⟨t, F x⟩) := by
  unfold endpointsBox? at hB
  split at hB
  · rename_i hd
    dsimp only at hB
    split at hB
    · rename_i l u hl hu
      obtain ⟨_, xl, rl, -, hinl, hxl, hsl, -, hlo⟩ := Op.invoke_eq_ok hl
      obtain ⟨_, xu, ru, -, hinu, hxu, hsu, -, hhi⟩ := Op.invoke_eq_ok hu
      rw [hs] at hsl hsu
      obtain rfl := Option.some.inj hsl
      obtain rfl := Option.some.inj hsu
      cases hinl
      cases hinu
      simp only [Port.Values.ofErased, Port.read, bind, Except.bind, pure, Except.pure, dite_true]
        at hxl hxu
      cases hxl
      cases hxu
      change [l] = [⟨_, (rule.forward _).1⟩] at hlo
      change [u] = [⟨_, (rule.forward _).1⟩] at hhi
      simp only [List.cons.injEq, and_true] at hlo hhi
      subst hlo hhi
      simp only [flatOf, Option.bind_eq_bind, Option.bind_some, dite_true,
        Option.some.injEq] at hB
      subst hB
      refine encloses_of_coord rfl fun c => ?_
      dsimp only
      rw [Tensor.getAtOrZero_reshape_linearize, Tensor.getAtOrZero_reshape_linearize, hnat, hnat]
      have hmap : ∀ (z : Tensor α [Bx.dim]) (c' : s.Coord),
          Tensor.map value (Tensor.reshape z s ((Shape.size_vector _).trans hd)) c' =
            value (Tensor.reshape z s ((Shape.size_vector _).trans hd) c') := fun _ _ => by
        simp only [Tensor.map_apply]
      exact ⟨hmono _ _ (fun c' => (hmap _ c').trans_le (encloses_reshape hx hd c').1) c,
        hmono _ _ (fun c' => (encloses_reshape hx hd c').2.trans (hmap _ c').symm.le) c⟩
    · cases hB
  · cases hB

/-- The maximum's choice between `a` and a candidate `b` denotes the real maximum for every tie
test `tie`: under the order law, two mutually non-greater values denote the same real number. -/
theorem toReal_selectedMax {tie : Bool} (a b : α) :
    value (if b > a || (!(a > b) && tie) then b else a) =
      max (value a) (value b) := by
  by_cases hab : b > a
  · simp only [hab, decide_true, Bool.true_or, ↓reduceIte]
    exact (max_eq_right (le_of_lt ((LawfulBoundOps.lt_iff a b).mp hab))).symm
  · by_cases hba : a > b
    · simp only [hab, hba, decide_false, decide_true, Bool.not_true, Bool.false_and,
        Bool.false_or]
      exact (max_eq_left (le_of_lt ((LawfulBoundOps.lt_iff b a).mp hba))).symm
    · have hle : value a ≤ value b := not_lt.mp fun h => hba ((LawfulBoundOps.lt_iff b a).mpr h)
      have hge : value b ≤ value a := not_lt.mp fun h => hab ((LawfulBoundOps.lt_iff a b).mpr h)
      have heq := le_antisymm hle hge
      split <;> simp [heq]

/-- The minimum's choice between `a` and a candidate `b` denotes the real minimum for every tie
test `tie`: under the order law, two mutually non-greater values denote the same real number. -/
theorem toReal_selectedMin {tie : Bool} (a b : α) :
    value (if a > b || (!(b > a) && tie) then b else a) =
      min (value a) (value b) := by
  by_cases hab : a > b
  · simp only [hab, decide_true, Bool.true_or, ↓reduceIte]
    exact (min_eq_right (le_of_lt ((LawfulBoundOps.lt_iff b a).mp hab))).symm
  · by_cases hba : b > a
    · simp only [hab, hba, decide_false, decide_true, Bool.not_true, Bool.false_and,
        Bool.false_or]
      exact (min_eq_left (le_of_lt ((LawfulBoundOps.lt_iff a b).mp hba))).symm
    · have hle : value a ≤ value b := not_lt.mp fun h => hab ((LawfulBoundOps.lt_iff b a).mpr h)
      have hge : value b ≤ value a := not_lt.mp fun h => hba ((LawfulBoundOps.lt_iff a b).mpr h)
      have heq := le_antisymm hle hge
      split <;> simp [heq]

end
end TorchLean.CROWN.Op.Directed

namespace TorchLean.CROWN.Op.Directed
open Tensor
open Graph
open CROWN.Directed
open Linear
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
noncomputable section

/-- A maximum or minimum pool commutes with `value` on every tensor: at ties and NaN-like entries
the entry it selects at `α` and the one it selects among the real values may differ, but they
denote the same real number. -/
theorem toReal_pool {s : Shape} {op : PoolOp} (hop : op = .max ∨ op = .min)
    {window : Shape.Window s.rank} {ceilMode : Bool} (x : Tensor α s)
    (o : (s.pool window ceilMode).Coord) :
    value ((pool op x window ceilMode) o) = (pool op (Tensor.map value x) window ceilMode) o := by
  refine pool_rel (R := fun a r => value a = r) hop LawfulBoundOps.toReal_zero
    (fun c => (Tensor.map_apply _ _ c).symm) ?_ o
  rintro (_ | _) a b _ _ rfl rfl
  · exact (toReal_selectedMin b a).trans (toReal_selectedMin (α := ℝ) _ _).symm
  · exact (Op.Directed.toReal_selectedMax b a).trans
      (Op.Directed.toReal_selectedMax (α := ℝ) _ _).symm

end
end TorchLean.CROWN.Op.Directed

namespace TorchLean.Tensor
noncomputable section
open TorchLean.CROWN TorchLean.CROWN.Op.Directed
open TorchLean.Tensor
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- A real maximum or minimum pool is monotone. -/
theorem pool_mono {s : Shape} {op : PoolOp} (hop : op = .max ∨ op = .min)
    {window : Shape.Window s.rank} {ceilMode : Bool} {x y : Tensor ℝ s} (hxy : ∀ c, x c ≤ y c)
    (o : (s.pool window ceilMode).Coord) :
    (pool op x window ceilMode) o ≤ (pool op y window ceilMode) o := by
  refine pool_rel hop le_rfl hxy ?_ o
  rintro (_ | _) a b c d hac hbd
  · exact ((toReal_selectedMin (α := ℝ) b a).trans_le (min_le_min hbd hac)).trans_eq
      (toReal_selectedMin (α := ℝ) d c).symm
  · exact ((Op.Directed.toReal_selectedMax (α := ℝ) b a).trans_le (max_le_max hbd hac)).trans_eq
      (Op.Directed.toReal_selectedMax (α := ℝ) d c).symm

end
end TorchLean.Tensor

namespace TorchLean.CROWN.Op.Directed
open Tensor
open Graph
open CROWN.Directed
open Linear
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
noncomputable section

/-- The box `poolBox?` of a maximum or minimum pool, the pool of each endpoint, encloses
the real pool of every tensor that the input box encloses. -/
theorem poolBox?_encloses [NonlinearBoundOps α] {s : Shape} {op : PoolOp}
    (hop : op = .max ∨ op = .min) {window : Shape.Window s.rank}
    {ceilMode : Bool} {Bx B : FlatBox α}
    {x : Tensor ℝ s} (hx : Encloses Bx (Graph.flatOfSome ⟨s, x⟩))
    (hB : poolBox? op window ceilMode Bx = some B) :
    Encloses B (Graph.flatOfSome
      ⟨_, Tensor.pool op x window ceilMode⟩) := by
  have h (hop' : EndpointOp (Op.pool op window ceilMode))
      (hB : endpointsBox? hop' Bx = some B) :=
    endpointsBox?_encloses (Op.rule?_pool op window ceilMode)
      (F := (Tensor.pool op · window ceilMode))
      (toReal_pool hop) (fun _ _ hxy => pool_mono hop hxy) hx hB
  rcases hop with rfl | rfl
  · exact h (.pool (.inl rfl) window ceilMode) hB
  · exact h (.pool (.inr rfl) window ceilMode) hB

end
end TorchLean.CROWN.Op.Directed

namespace TorchLean.CROWN.Directed
noncomputable section
open TorchLean.Tensor
open TorchLean.CROWN.Directed
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- Directed negation encloses absolute value without assuming that ordinary abs is exact. -/
theorem abs_encloses
    {lo hi : α} {x : ℝ} (hlo : value lo ≤ x) (hhi : x ≤ value hi) :
    value (if lo < 0 then if 0 < hi then 0 else BoundOps.subDown 0 hi else lo) ≤ |x| ∧
      |x| ≤ value (Context.maximum (BoundOps.subUp 0 lo) hi) := by
  constructor
  · split_ifs
    · simpa only [(LawfulBoundOps.toReal_zero (α := α))] using abs_nonneg x
    · calc
        value (BoundOps.subDown 0 hi) ≤ -value hi := by
          simpa only [(LawfulBoundOps.toReal_zero (α := α)), zero_sub] using
            LawfulBoundOps.subDown_le (0 : α) hi
        _ ≤ -x := neg_le_neg hhi
        _ ≤ |x| := neg_le_abs x
    · exact hlo.trans (le_abs_self x)
  · rw [LawfulBoundOps.toReal_maximum]
    apply abs_le.mpr
    constructor
    · calc
        -max (value (BoundOps.subUp 0 lo)) (value hi) ≤
            -value (BoundOps.subUp 0 lo) := neg_le_neg (le_max_left _ _)
        _ ≤ value lo := by
          have h := LawfulBoundOps.le_subUp (0 : α) lo
          rw [(LawfulBoundOps.toReal_zero (α := α)), zero_sub] at h
          linarith
        _ ≤ x := hlo
    · exact hhi.trans (le_max_right _ _)

end
end TorchLean.CROWN.Directed

namespace TorchLean.CROWN.FlatBox
noncomputable section
open TorchLean.Tensor
open TorchLean.CROWN.Directed
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- The directed absolute-value box encloses the absolute value of every coordinate. -/
theorem abs_encloses
    {x : FlatBox α} {n : Nat} {f : Nat → ℝ} (hx : RowEncloses x n f) :
    RowEncloses (FlatBox.abs x) n (fun i => |f i|) := by
  obtain ⟨d, lo, hi⟩ := x
  have hd := hx.1
  change d = n at hd
  subst hd
  rw [rowEncloses_iff] at hx
  simp only [FlatBox.abs, Interval.absUpper]
  rw [rowEncloses_iff]
  intro i
  simpa only [getScalar_ofFn] using Directed.abs_encloses (hx i).1 (hx i).2

end
end TorchLean.CROWN.FlatBox

namespace TorchLean.CROWN.Directed
noncomputable section
open TorchLean.Tensor
open TorchLean.CROWN.Directed
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- The coarse softplus interval encloses `log (1 + exp x)` using only directed addition. -/
theorem softplusBounds_enclosure :
    UnaryEnclosure LawfulBoundOps.Contains (fun x => Real.log (1 + Real.exp x))
      (NonlinearBoundOps.softplusBounds (α := α)) := by
  rintro ⟨lo, hi⟩ J x hout ⟨hxlo, hxhi⟩
  cases Option.some.inj hout
  have hsoft := Activation.softplus_envelope_real x
  rw [Activation.softplus_eq_log_one_add_exp] at hsoft
  constructor
  · simpa only [LawfulBoundOps.toReal_maximum, (LawfulBoundOps.toReal_zero (α := α))] using
      (max_le_max hxlo le_rfl).trans hsoft.1
  · calc
      Real.log (1 + Real.exp x) ≤ max x 0 + 1 := hsoft.2
      _ ≤ max (value hi) 0 + 1 := add_le_add (max_le_max hxhi le_rfl) le_rfl
      _ = value (Context.maximum hi 0) + value (1 : α) := by
        rw [LawfulBoundOps.toReal_maximum, LawfulBoundOps.toReal_zero (α := α),
          (LawfulBoundOps.toReal_one (α := α))]
      _ ≤ value (BoundOps.addUp (Context.maximum hi 0) 1) :=
        LawfulBoundOps.le_addUp _ _

end
end TorchLean.CROWN.Directed

namespace TorchLean.CROWN.Op.Directed
open Tensor
open Graph
open CROWN.Directed
open Linear
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
noncomputable section

/-- An operator with a frozen scalar parameter whose real forward is the pointwise map `f c` at the
parameter `c`, with a transfer `T c` enclosing `F (value c) = f (value c)` coordinatewise for each
rounded parameter `c`: at a node of a run whose references' boxes enclose the values they read, and
whose parameter reference names a constant, the transfer's box encloses the node's flat value. -/
theorem encloses_param {s : Shape} {op : Op [.value s, .frozen []] [.value s]}
    {rule : Op.Rule ℝ [.value s, .frozen []] [.value s]}
    (hs : op.rule? (α := ℝ) = some rule) {f F : ℝ → ℝ → ℝ}
    (hforward : ∀ x c, (rule.forward (x, c, ())).1 = Tensor.map (f (Tensor.item c)) x)
    (hf : ∀ a z, f a z = F a z) {T : α → FlatBox α → Option (FlatBox α)}
    (hT : ∀ {c : α} {Bx B : FlatBox α} {g : Nat → ℝ}, RowEncloses Bx s.size g →
      T c Bx = some B → RowEncloses B s.size fun i => F (value c) (g i))
    {G : IR.Graph} {P : IR.Payload α}
    {boxes : Array (Option (FlatBox α))} {earlier : Array (List (ErasedValue ℝ))}
    {refs : Array IR.Ref} {B : FlatBox α} {outs : List (ErasedValue ℝ)}
    (hconsts : ReadsRealConsts G P earlier refs.toList)
    (hpe : ∀ r ∈ refs.toList, ∀ (Br : FlatBox α) (w : ErasedValue ℝ) (v : FlatTensor ℝ),
      box? boxes r = some Br → r.read earlier = .ok w → flatOf w = some v → Encloses Br v)
    {C : List IR.Ref → Option (FlatBox α)} (hc : C refs.toList = some B)
    (hC : ∀ rx rc, C [rx, rc] = some B → (do
        let c ← constAt? G P rc (.frozen [])
        box? boxes rx >>= T (Tensor.item c)) = some B)
    (h : op.invoke (refs.toList.mapM (·.read earlier)) = .ok outs) :
    ∀ v, (outs[0]? >>= flatOf) = some v → Encloses B v := by
  obtain ⟨⟨x, c, ⟨⟩⟩, ⟨rx, _, wx, hr, hreadx, hx, rc, _, wc, rfl, hreadc, hcx, rfl⟩, rfl⟩ :=
    invoke_ok hs h
  rw [hr] at hc hpe hconsts
  have hc' := hC rx rc hc
  simp only [Option.bind_eq_bind] at hc'
  obtain ⟨c', hc'', hc'⟩ := Option.bind_eq_some_iff.mp hc'
  obtain ⟨Bx, hBx, hT'⟩ := Option.bind_eq_some_iff.mp hc'
  obtain rfl := read_constAt?_carrier hconsts (by simp) hc'' hreadc hcx
  refine encloses_out ?_
  simp only [hforward, realCarrier, item_map]
  exact encloses_map (hf _) (encloses_read hpe (by simp) hBx hreadx hx) fun hg => hT hg hT'

end
end TorchLean.CROWN.Op.Directed

namespace TorchLean.Tensor
noncomputable section
open TorchLean.CROWN
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- At `ℝ`, the clamp to the scalar bounds `a` and `b` with either tie rule is the pointwise
`min (max · a) b`. -/
theorem clamp_full_real {s : Shape} (x : Tensor ℝ s) (a b : ℝ) (ties : Tensor.ClampTies) :
    Tensor.clampSelect x (Tensor.full s a) (Tensor.full s b) ties =
      Tensor.map (fun z => min (max z a) b) x := by
  rw [Tensor.clampSelect_of_none (α := ℝ) rfl]
  exact Tensor.ext fun i => by
    simp only [Tensor.clamp_apply, Tensor.full_apply, Context.clamp_real, Tensor.map_apply]

end
end TorchLean.Tensor

namespace TorchLean.CROWN.Op.Directed
open Tensor
open Graph
open CROWN.Directed
open Linear
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
noncomputable section

/-- Every reference of a list whose boxes all exist names output `0`. -/
theorem out_eq_zero_of_mapM_box? {β : Type} {a : Array (Option β)} :
    ∀ {refs : List IR.Ref} {xs : List β}, refs.mapM (box? a) = some xs → ∀ r ∈ refs, r.out = 0
  | [], _, _, r, hr => by simp at hr
  | r :: rs, xs, h, r', hr' => by
      simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
        Option.some.injEq] at h
      obtain ⟨x, hx, ys, hys, rfl⟩ := h
      rcases List.mem_cons.mp hr' with rfl | hr'
      · unfold box? at hx
        split at hx
        · assumption
        · cases hx
      · exact out_eq_zero_of_mapM_box? hys r' hr'

/-- A checked concatenation of boxes encloses the checked concatenation of real flat values over
the same layout when the box at each position encloses the value at that position. -/
theorem encloses_cat {layout : CROWN.CatLayout} {boxes : Array (FlatBox α)}
    {values : Array (FlatTensor ℝ)} {B : FlatBox α} {v : FlatTensor ℝ}
    (hB : Box.cat? layout boxes = some B)
    (hv : CatLayout.catValues? layout values = some v)
    (hparents : ∀ (i : Nat) (Bp : FlatBox α) (vp : FlatTensor ℝ), boxes[i]? = some Bp →
      values[i]? = some vp → Encloses Bp vp) :
    Encloses B v := by
  unfold CatLayout.catValues? at hv
  split at hv
  · obtain ⟨inputs, hinputs, hv⟩ := Option.bind_eq_some_iff.mp hv
    obtain ⟨hshape, hv⟩ := Option.dite_none_right_eq_some.mp hv
    obtain rfl := Option.some.inj hv
    unfold Encloses
    refine (CROWN.Box.cat?_encloses (f := fun p j => getAtOrZero (inputs p).tensor [j]) hB
      fun p Bp hBp => rowEncloses_width (hshape p)
        (hparents p.val Bp (inputs p) hBp
          (Tensor.sequenceFinM_get_of_eq_some hinputs p))).congr fun i => ?_
    simp only [realCat, CROWN.CatLayout.cat,
        Tensor.getAtOrZero_eq_getScalar, getScalar_ofFn]
    rw [← Tensor.getAtOrZero_eq_getScalar, getAtOrZero_eqRec]
  · contradiction

/-- The interval box of `Op.conv` in PyTorch's layout encloses its forward value at the real values
of the rounded kernel and bias, on an input whose flattening the input box encloses. -/
theorem encloses_channelsFirstConv {s k : Shape} {r : Nat} {dims : Shape.ConvDims s k r}
    {stride padLow padHigh dilation : Fin r → Nat} {groups : Nat} {lead x y : Shape}
    {hlead : s.extent (dims.input ⟨0, by omega⟩) = lead.size}
    {hx : x = s.expandAxis (dims.input ⟨0, by omega⟩) lead}
    {hy : y = (s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1).expandAxis
      (dims.output stride padLow padHigh (fun _ => 1) dilation 1 ⟨0, by omega⟩) lead}
    {valid : dims.Valid stride (fun _ => 1) dilation groups 1}
    {K : Tensor α k} {b : Tensor α [k.extent (dims.kernel ⟨0, by omega⟩)]} {X B : FlatBox α}
    (hB : channelsFirstConvBox? dims stride padLow padHigh dilation groups K b X = some B)
    (xt : Tensor ℝ x) (hX : Encloses X (flatOfSome ⟨x, xt⟩)) {rule : Op.Rule ℝ _ _}
    (hs : (Op.conv dims stride padLow padHigh dilation groups hlead hx hy valid).rule? (α := ℝ) =
      some rule) :
    Encloses B
      (flatOfSome ⟨y, (rule.forward (Tensor.map value K, Tensor.map value b, xt, ())).1⟩) := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, hlen, valid', _, _, h, hB, hv⟩ :=
    conv?_of_channelsFirstConvBox? value hB xt hs
  rw [hv]
  have hX' : Encloses X (flatOfSome ⟨_, Tensor.reshape xt _ h⟩) := by
    rw [flatOfSome_reshape]
    exact hX
  exact FlatBox.conv?_encloses hlen valid' hB (Tensor.reshape xt _ h) hX'

/-- The box `permuteBox?` gives encloses the permuted tensor when its box encloses the tensor. -/
theorem permuteBox?_encloses {s out : Shape} {σ : Equiv.Perm (Fin s.rank)}
    {hout : out = s.permute σ} {Bx B : FlatBox α} {x : Tensor ℝ s}
    (hx : Encloses Bx (flatOfSome ⟨s, x⟩)) (hB : permuteBox? σ out hout Bx = some B) :
    Encloses B (flatOfSome ⟨out, Tensor.permute x σ out hout⟩) := by
  unfold permuteBox? at hB
  split at hB
  · rename_i hd
    cases hB
    refine encloses_of_coord rfl fun c => ?_
    dsimp only
    simp only [Tensor.getAtOrZero_reshape_linearize, Tensor.permute_apply]
    exact encloses_reshape hx hd _
  · cases hB

/-- The interval box of `Op.conv` in any layout encloses its forward value at the real values of
the rounded kernel and bias, on an input whose flattening the input box encloses: the permuted
input box encloses the permuted input (`permuteBox?_encloses`), the box in PyTorch's layout
encloses the permuted forward value (`encloses_channelsFirstConv`,
`Tensor.convBias_atPositions`), and permuting it back gives the forward value. -/
theorem encloses_conv {s k : Shape} {r : Nat} {dims : Shape.ConvDims s k r}
    {stride padLow padHigh dilation : Fin r → Nat} {groups : Nat} {lead x y : Shape}
    {hlead : s.extent (dims.input ⟨0, by omega⟩) = lead.size}
    {hx : x = s.expandAxis (dims.input ⟨0, by omega⟩) lead}
    {hy : y = (s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1).expandAxis
      (dims.output stride padLow padHigh (fun _ => 1) dilation 1 ⟨0, by omega⟩) lead}
    {valid : dims.Valid stride (fun _ => 1) dilation groups 1}
    {K : Tensor α k} {b : Tensor α [k.extent (dims.kernel ⟨0, by omega⟩)]} {X B : FlatBox α}
    (hB : convBox? dims stride padLow padHigh dilation groups K b X = some B)
    (xt : Tensor ℝ x) (hX : Encloses X (flatOfSome ⟨x, xt⟩)) {rule : Op.Rule ℝ _ _}
    (hs : (Op.conv dims stride padLow padHigh dilation groups hlead hx hy valid).rule? (α := ℝ) =
      some rule) :
    Encloses B
      (flatOfSome ⟨y, (rule.forward (Tensor.map value K, Tensor.map value b, xt, ())).1⟩) := by
  rw [Op.rule?_conv] at hs
  cases hs
  simp only [convBox?, Option.bind_eq_bind, Option.bind_eq_some_iff] at hB
  obtain ⟨X', hX', Y, hY, hB⟩ := hB
  let xs := Tensor.reshape xt s (Shape.size_eq_of_expandAxis hlead hx)
  have hXs : Encloses X (flatOfSome ⟨s, xs⟩) := by
    rw [flatOfSome_reshape]
    exact hX
  have hlead' : (s.atPositions dims.input).extent (dims.atPositions.input ⟨0, by omega⟩) =
      lead.size := hlead
  let xt' := Tensor.reshape (Tensor.permute xs (Shape.positionPerm dims.input) _
    (s.atPositions_eq_permute _)) _ (Shape.size_eq_of_expandAxis hlead' rfl).symm
  have hX'' : Encloses X' (flatOfSome ⟨_, xt'⟩) := by
    rw [flatOfSome_reshape]
    exact permuteBox?_encloses hXs hX'
  have hY' := encloses_channelsFirstConv hY xt' hX''
    (Op.rule?_conv dims.atPositions stride padLow padHigh dilation groups hlead' rfl rfl
      valid.atPositions)
  have hK : Tensor.map value (Tensor.permute K (Shape.positionPerm dims.kernel) _
      (k.atPositions_eq_permute _)) = Tensor.permute (Tensor.map value K)
        (Shape.positionPerm dims.kernel) _ (k.atPositions_eq_permute _) :=
    Tensor.ext fun c => by simp only [Tensor.map_apply, Tensor.permute_apply]
  dsimp only at hY' ⊢
  rw [flatOfSome_reshape, hK] at hY'
  rw [flatOfSome_reshape]
  have hc := Tensor.convBias_atPositions dims xs (Tensor.map value K) (Tensor.map value b) stride
    padLow padHigh (fun _ => 1) dilation groups 1 valid
  erw [hc] at hY'
  have hB' := permuteBox?_encloses hY' hB
  rwa [Tensor.permute_unpermute] at hB'

/-- `cumsumBounds dim lo hi c` encloses entry `c` of the cumulative sum of `x` along
`dim` when `lo` and `hi` enclose `x` at every coordinate. -/
theorem cumsumBounds_encloses {s : Shape} (dim : Fin s.rank) {lo hi : Tensor α s}
    {x : Tensor ℝ s} (hx : ∀ c, value (lo c) ≤ x c ∧ x c ≤ value (hi c)) (c : s.Coord)
    {b : Interval α} (h : cumsumBounds dim lo hi c = some b) :
    LawfulBoundOps.Contains b ((Tensor.cumsum x dim) c) := by
  obtain rfl := Option.some.inj h
  have hs := sum_encloses
    (fun i : Fin ((Shape.Coord.get c dim).val + 1) =>
      lo (Shape.Coord.update c dim (Fin.castLE (Shape.Coord.get c dim).isLt i)))
    (fun i => hi (Shape.Coord.update c dim (Fin.castLE (Shape.Coord.get c dim).isLt i)))
    (fun i => x (Shape.Coord.update c dim (Fin.castLE (Shape.Coord.get c dim).isLt i)))
    fun i => hx _
  rw [Fin.sum_univ_def, List.sum_eq_foldl, List.foldl_map] at hs
  have hfold : ∀ g : Fin ((Shape.Coord.get c dim).val + 1) → ℝ,
      (List.finRange _).foldl (fun acc i => acc + g i) 0 =
        Tensor.foldl (· + ·) 0 (Tensor.ofFn g) := by
    intro g
    rw [Tensor.ofFn, Tensor.ofCoordFn_eq_map_coordinates, Tensor.foldl_map,
      ← Fin.foldl_eq_foldl_finRange, fin_foldl_eq_coordinates]
  rw [Tensor.cumsum_apply, ← hfold]
  exact hs

/-- The hull of the boxes of the two branches (`FlatBox.combine .hull`) encloses `select c x y` for
every condition `c` when they enclose the flat entries of `x` and of `y`. -/
theorem hull_select_encloses {s : Shape} (c : Tensor Bool s) {x y : Tensor ℝ s}
    {Bx By B : FlatBox α} (hx : Encloses Bx (Graph.flatOfSome ⟨s, x⟩))
    (hy : Encloses By (Graph.flatOfSome ⟨s, y⟩)) (h : (Bx.combine .hull By).toOption = some B) :
    Encloses B (Graph.flatOfSome ⟨s, Tensor.select c x y⟩) := by
  have hread : ∀ (z : Tensor ℝ s) (i : Nat) (hi : i < s.size),
      getAtOrZero (Graph.flatOfSome ⟨s, z⟩).tensor [i] = z (Coord.unlinearize ⟨i, hi⟩) := by
    intro z i hi
    show getAtOrZero (Tensor.reshape z [s.size] (Shape.size_vector _).symm) [i] = _
    rw [getAtOrZero_eq_getScalar _ ⟨i, hi⟩]
    conv_lhs => rw [← Coord.linearize_unlinearize ⟨i, hi⟩]
    exact Tensor.getScalar_reshape_linearize z _
  cases hC : Bx.combine .hull By with
  | error e => simp [hC, Except.toOption] at h
  | ok C =>
    simp only [hC, Except.toOption, Option.some.injEq] at h
    subst h
    refine FlatBox.hull_encloses hx hy (fun i hi => ?_) hC
    rw [hread _ i hi, hread _ i hi, hread _ i hi, Tensor.select_apply]
    split_ifs
    exacts [Or.inl rfl, Or.inr rfl]

/-- `padBox?` encloses the padding of `x` with `v` when its two boxes enclose the flat
entries of `x` and of `v`. -/
theorem padBox?_encloses {s : Shape} (low high interior : Fin s.rank → Nat) {x : Tensor ℝ s}
    {v : Tensor ℝ []} {Bx Bv B : FlatBox α} (hx : Encloses Bx (Graph.flatOfSome ⟨s, x⟩))
    (hv : Encloses Bv (Graph.flatOfSome ⟨[], v⟩))
    (h : padBox? low high interior Bx Bv = some B) :
    Encloses B (Graph.flatOfSome
      ⟨s.pad low high interior, Tensor.pad x low high interior v.item⟩) := by
  unfold padBox? at h
  split at h
  · rename_i hdx
    split at h
    · rename_i hdv
      obtain rfl := Option.some.inj h
      refine ⟨rfl, fun (i : Fin (s.pad low high interior).size) => ?_⟩
      have hyi : getAtOrZero (Tensor.reshape (Tensor.pad x low high interior v.item)
          [(s.pad low high interior).size] (Shape.size_vector _).symm) [i.val] =
          Tensor.pad x low high interior v.item (Coord.unlinearize i) := by
        rw [getAtOrZero_eq_getScalar]
        conv_lhs => rw [← Coord.linearize_unlinearize i]
        exact Tensor.getScalar_reshape_linearize _ _
      show value (getAtOrZero (Tensor.ofFn fun j => _) [i.val]) ≤
          getAtOrZero (Tensor.reshape (Tensor.pad x low high interior v.item)
            [(s.pad low high interior).size] (Shape.size_vector _).symm) [i.val] ∧
        getAtOrZero (Tensor.reshape (Tensor.pad x low high interior v.item)
            [(s.pad low high interior).size] (Shape.size_vector _).symm) [i.val] ≤
          value (getAtOrZero (Tensor.ofFn fun j => _) [i.val])
      rw [hyi, getAtOrZero_eq_getScalar, getAtOrZero_eq_getScalar, getScalar_ofFn, getScalar_ofFn]
      simp only [Tensor.pad_apply]
      split_ifs
      · exact encloses_reshape hx hdx _
      · exact encloses_reshape hv hdv PUnit.unit
    · cases h
  · cases h

/-- `gatherBound` encloses every entry of `x` that `gather` can read at `o`, when `lo`
and `hi` enclose `x`. -/
theorem gatherBound_encloses {s t : Shape} {dims : List (Fin s.rank)}
    {batchDims : List (Fin s.rank × Fin t.rank)} (h : Shape.GatherValid s t dims batchDims)
    {x : Tensor ℝ s} {lo hi : Tensor α s} (hx : ∀ c, value (lo c) ≤ x c ∧ x c ≤ value (hi c))
    (p : Einops.AxisTuple s.extent dims)
    (o : (t ++ s.eraseAxes (dims ++ batchDims.map Prod.fst)).Coord) {b : Interval α}
    (hb : gatherBound h lo hi o = some b) :
    let parts := Coord.appendEquiv t
      (s.eraseAxes (dims ++ batchDims.map Prod.fst)) o
    LawfulBoundOps.Contains b (x (h.source p parts.1 parts.2)) := by
  intro parts
  set a₀ := h.source p parts.1 parts.2 with ha₀
  set v := x a₀
  let Q : Option (Interval α) → Prop := fun acc =>
    ∃ l u, acc = some ⟨l, u⟩ ∧ value l ≤ v ∧ v ≤ value u
  let f : Option (Interval α) → Fin s.size → Option (Interval α) := fun acc j =>
    let a : s.Coord := Coord.unlinearize j
    if Coord.linearize (h.source (axisRead dims a) parts.1 parts.2) = j then
      match acc with
      | none => some ⟨lo a, hi a⟩
      | some I => some ⟨Context.minimum I.lo (lo a), Context.maximum I.hi (hi a)⟩
    else acc
  have hstep : ∀ acc j, Q acc → Q (f acc j) := by
    rintro acc j ⟨l, u, rfl, hl, hu⟩
    simp only [f]
    split_ifs
    · refine ⟨_, _, rfl, ?_, ?_⟩
      · rw [LawfulBoundOps.toReal_minimum]; exact (min_le_left _ _).trans hl
      · rw [LawfulBoundOps.toReal_maximum]; exact hu.trans (le_max_left _ _)
    · exact ⟨l, u, rfl, hl, hu⟩
  have hhit : ∀ acc, Q (f acc (Coord.linearize a₀)) := by
    intro acc
    have hread : axisRead dims a₀ = p := axisRead_source h p _ _
    have hxa := hx a₀
    simp only [f, Coord.unlinearize_linearize, hread, ← ha₀, ↓reduceIte]
    cases acc with
    | none => exact ⟨_, _, rfl, hxa.1, hxa.2⟩
    | some lu =>
      obtain ⟨l, u⟩ := lu
      refine ⟨_, _, rfl, ?_, ?_⟩
      · rw [LawfulBoundOps.toReal_minimum]; exact (min_le_right _ _).trans hxa.1
      · rw [LawfulBoundOps.toReal_maximum]; exact hxa.2.trans (le_max_right _ _)
  have hmono : ∀ (L : List (Fin s.size)) acc, Q acc → Q (L.foldl f acc) := by
    intro L
    induction L with
    | nil => intro acc hq; exact hq
    | cons j L ih => intro acc hq; exact ih _ (hstep acc j hq)
  have hfold : ∀ (L : List (Fin s.size)) acc, Coord.linearize a₀ ∈ L → Q (L.foldl f acc) := by
    intro L
    induction L with
    | nil => intro acc hm; simp at hm
    | cons j L ih =>
      intro acc hm
      rcases List.mem_cons.mp hm with hj | hm
      · subst hj; exact hmono L _ (hhit acc)
      · exact ih _ hm
  obtain ⟨l, u, he, hl, hu⟩ := hfold (List.finRange s.size) none (List.mem_finRange _)
  have hb' : (List.finRange s.size).foldl f none = some b := hb
  rw [hb'] at he
  obtain rfl := Option.some.inj he
  exact ⟨hl, hu⟩

/-- `gatherBox?` encloses `gather x` at every index tensor when its box encloses `x`. -/
theorem gatherBox?_encloses {s t : Shape} {dims : List (Fin s.rank)}
    {batchDims : List (Fin s.rank × Fin t.rank)} (h : Shape.GatherValid s t dims batchDims)
    {x : Tensor ℝ s} (indices : Tensor (Einops.AxisTuple s.extent dims) t) (out : Shape)
    (hout : out = t ++ s.eraseAxes (dims ++ batchDims.map Prod.fst)) {Bx B : FlatBox α}
    (hx : Encloses Bx (Graph.flatOfSome ⟨s, x⟩)) (hB : gatherBox? h Bx = some B) :
    Encloses B
      (Graph.flatOfSome ⟨out, Tensor.gather x dims batchDims indices out h hout⟩) := by
  subst hout
  refine coordwiseBox?_encloses hx (fun lo hi hlh o b hb => ?_) hB
  rw [Tensor.gather_apply, Shape.Coord.reindexEq_self]
  exact gatherBound_encloses h hlh _ o hb

/-- `rangeBounds m n` encloses every map with values in `[-m, n]`. -/
theorem rangeBounds_enclosure {m n : Nat} {f : ℝ → ℝ} (hf : ∀ x, -(m : ℝ) ≤ f x ∧ f x ≤ n) :
    UnaryEnclosure LawfulBoundOps.Contains f (rangeBounds (α := α) m n) := by
  intro I J x h _
  cases Option.some.inj h
  have hd := LawfulBoundOps.subDown_le (0 : α) (Interval.ofNat (α := α) m).hi
  rw [LawfulBoundOps.toReal_zero] at hd
  have hm := (Interval.ofNat_encloses (α := α) m).2
  exact ⟨by linarith [(hf x).1], (hf x).2.trans (Interval.ofNat_encloses (α := α) n).2⟩

/-- `unitRangeBounds m n` encloses every map with values in `[-m, n]`. -/
theorem unitRangeBounds_enclosure {m n : Nat} {f : ℝ → ℝ}
    (hf : ∀ x, -(m : ℝ) ≤ f x ∧ f x ≤ n) :
    UnaryEnclosure LawfulBoundOps.Contains f (unitRangeBounds (α := α) m n) := by
  intro I J x h
  unfold unitRangeBounds at h
  split at h
  · exact rangeBounds_enclosure hf h
  · contradiction

/-- `withinOneBounds` encloses every map whose value lies within 1 of its argument. -/
theorem withinOneBounds_enclosure {f : ℝ → ℝ} (hf : ∀ x, x - 1 ≤ f x ∧ f x ≤ x + 1) :
    UnaryEnclosure LawfulBoundOps.Contains f (withinOneBounds (α := α)) := by
  rintro ⟨lo, hi⟩ J x h ⟨hlo, hhi⟩
  cases Option.some.inj h
  have hd := LawfulBoundOps.subDown_le lo (1 : α)
  have hu := LawfulBoundOps.le_addUp hi (1 : α)
  rw [LawfulBoundOps.toReal_one] at hd hu
  exact ⟨by linarith [(hf x).1], by linarith [(hf x).2]⟩

/-- `signBounds` encloses the sign. -/
theorem signBounds_enclosure :
    UnaryEnclosure LawfulBoundOps.Contains (Context.sign (α := ℝ)) (signBounds (α := α)) := by
  rintro ⟨lo, hi⟩ J x h ⟨hlo, hhi⟩
  rw [Context.sign_real]
  cases Option.some.inj h
  dsimp only [LawfulBoundOps.Contains] at hlo hhi ⊢
  have hsd := LawfulBoundOps.subDown_le (0 : α) 1
  have hsu := LawfulBoundOps.le_subUp (0 : α) 1
  rw [LawfulBoundOps.toReal_zero, LawfulBoundOps.toReal_one] at hsd hsu
  have hrange : -1 ≤ Real.sign x ∧ Real.sign x ≤ 1 := by
    rcases Real.sign_apply_eq x with h | h | h <;> rw [h] <;> norm_num
  constructor
  · split_ifs with h₁ h₂
    · rw [LawfulBoundOps.lt_iff, LawfulBoundOps.toReal_zero] at h₁
      rw [Real.sign_of_pos (by linarith), LawfulBoundOps.toReal_one]
    · linarith [hrange.1]
    · rw [LawfulBoundOps.lt_iff, LawfulBoundOps.toReal_zero] at h₁ h₂
      rw [LawfulBoundOps.toReal_zero]
      have hx : 0 ≤ x := by linarith [not_lt.mp h₂]
      rcases hx.lt_or_eq with hx | hx
      · rw [Real.sign_of_pos hx]; norm_num
      · rw [← hx, Real.sign_zero]
  · split_ifs with h₁ h₂
    · rw [LawfulBoundOps.lt_iff, LawfulBoundOps.toReal_zero] at h₁
      rw [Real.sign_of_neg (by linarith)]; linarith
    · rw [LawfulBoundOps.toReal_one]; exact hrange.2
    · rw [LawfulBoundOps.lt_iff, LawfulBoundOps.toReal_zero] at h₁ h₂
      rw [LawfulBoundOps.toReal_zero]
      have hx : x ≤ 0 := by linarith [not_lt.mp h₂]
      rcases hx.lt_or_eq with hx | hx
      · rw [Real.sign_of_neg hx]; norm_num
      · rw [hx, Real.sign_zero]

/-- A lawful ternary enclosure, applied entry by entry, encloses the pointwise image. -/
theorem ternaryBox?_encloses {F : ℝ → ℝ → ℝ → ℝ}
    {enclose : Interval α → Interval α → Interval α → Option (Interval α)}
    (hF : TernaryEnclosure LawfulBoundOps.Contains F enclose) {B₁ B₂ B₃ B : FlatBox α} {n : Nat}
    {f g k : Nat → ℝ}
    (hx : RowEncloses B₁ n f) (hy : RowEncloses B₂ n g) (hz : RowEncloses B₃ n k)
    (hb : ternaryBox? enclose B₁ B₂ B₃ = some B) :
    RowEncloses B n fun i => F (f i) (g i) (k i) := by
  obtain ⟨d₁, l₁, u₁⟩ := B₁
  obtain ⟨d₂, l₂, u₂⟩ := B₂
  obtain ⟨d₃, l₃, u₃⟩ := B₃
  have h₁ := hx.1
  have h₂ := hy.1
  have h₃ := hz.1
  change d₁ = n at h₁
  change d₂ = n at h₂
  change d₃ = n at h₃
  subst h₁
  subst h₂
  subst h₃
  rw [rowEncloses_iff] at hx hy hz
  unfold ternaryBox? at hb
  simp only [and_self, dite_true] at hb
  cases hs : Tensor.sequenceFinM fun i : Fin d₃ =>
      enclose ⟨l₁.getScalar i, u₁.getScalar i⟩
        ⟨l₂.getScalar (Fin.cast rfl i), u₂.getScalar (Fin.cast rfl i)⟩
        ⟨l₃.getScalar (Fin.cast rfl i), u₃.getScalar (Fin.cast rfl i)⟩ with
  | none => simp only [hs, Option.bind_eq_bind, Option.bind_none, reduceCtorEq] at hb
  | some bounds =>
      simp only [hs, Option.bind_eq_bind, Option.bind_some, Option.pure_def,
        Option.some.injEq] at hb
      subst hb
      rw [rowEncloses_iff]
      intro i
      have hi := Tensor.sequenceFinM_get_of_eq_some hs i
      simp only [Fin.cast_eq_self] at hi
      simpa only [getScalar_ofFn] using hF hi (hx i) (hy i) (hz i)

/-- A pointwise enclosure of `F`, applied entry by entry, encloses the pointwise image: where each
box `B j` encloses `f j` and `enclose` takes bounds of the operands to bounds of `F` at them, the
box of `pointwiseBox?` encloses `F` of the operands at each entry. -/
theorem pointwiseBox?_encloses {n : Nat} {F : (Fin n → ℝ) → ℝ}
    {enclose : (Fin n → Interval α) → Option (Interval α)}
    (hF : ∀ {b : Fin n → Interval α} {x : Fin n → ℝ} {out : Interval α}, enclose b = some out →
      (∀ j, LawfulBoundOps.Contains (b j) (x j)) → LawfulBoundOps.Contains out (F x))
    {d : Nat} {B : Fin n → FlatBox α} {f : Fin n → Nat → ℝ} {out : FlatBox α}
    (hB : ∀ j, RowEncloses (B j) d (f j)) (h : pointwiseBox? enclose d B = some out) :
    RowEncloses out d fun i => F fun j => f j i := by
  unfold pointwiseBox? at h
  have hd : ∀ j, (B j).dim = d := fun j => (hB j).1
  simp only [hd, implies_true, ↓reduceIte] at h
  obtain ⟨bounds, hs, h⟩ := Option.bind_eq_some_iff.mp h
  obtain rfl := Option.some.inj h
  rw [rowEncloses_iff]
  intro i
  simpa only [getScalar_ofFn] using
    hF (x := fun j => f j i.val) (Tensor.sequenceFinM_get_of_eq_some hs i) fun j => (hB j).2 i

/-- Where every box `first` or `second` gives encloses `r`, so does their `meetBounds`. -/
theorem meetBounds_encloses {first second : Option (Interval α)} {r : ℝ}
    (h₁ : ∀ p, first = some p → LawfulBoundOps.Contains p r)
    (h₂ : ∀ p, second = some p → LawfulBoundOps.Contains p r) {out : Interval α}
    (h : meetBounds first second = some out) : LawfulBoundOps.Contains out r := by
  have hf : ∀ {o : Option (Interval α)} {p : Interval α},
      o.bind Interval.ofFiniteEndpoints? = some p → o = some p :=
    fun {o p} hp => by
      obtain ⟨q, hq, hqp⟩ := Option.bind_eq_some_iff.mp hp
      rw [hq, Interval.ofFiniteEndpoints?_eq_of_eq_some hqp]
  unfold meetBounds at h
  cases hp : first.bind Interval.ofFiniteEndpoints? with
  | some p =>
      cases hq : second.bind Interval.ofFiniteEndpoints? with
      | some q =>
          simp only [hp, hq, Option.some.injEq] at h
          subst h
          have e₁ := h₁ p (hf hp)
          have e₂ := h₂ q (hf hq)
          simp only [LawfulBoundOps.Contains, LawfulBoundOps.toReal_maximum,
            LawfulBoundOps.toReal_minimum]
          exact ⟨max_le e₁.1 e₂.1, le_min e₁.2 e₂.2⟩
      | none =>
          simp only [hp, hq, Option.some.injEq] at h
          subst h
          exact h₁ p (hf hp)
  | none =>
      cases hq : second.bind Interval.ofFiniteEndpoints? with
      | some q =>
          simp only [hp, hq, Option.some.injEq] at h
          subst h
          exact h₂ q (hf hq)
      | none =>
          simp only [hp, hq] at h
          cases hfirst : first with
          | some p =>
              simp only [hfirst, Option.orElse_eq_orElse, Option.orElse_some,
                Option.some.injEq] at h
              subst h
              exact h₁ p hfirst
          | none =>
              simp only [hfirst, Option.orElse_eq_orElse, Option.orElse_none] at h
              exact h₂ out h

/-- A lawful binary enclosure, applied entry by entry, encloses the pointwise image. -/
theorem binaryBox?_encloses {F : ℝ → ℝ → ℝ}
    {enclose : Interval α → Interval α → Option (Interval α)}
    (hF : BinaryEnclosure LawfulBoundOps.Contains F enclose) {B₁ B₂ B : FlatBox α} {n : Nat}
    {f g : Nat → ℝ}
    (hx : RowEncloses B₁ n f) (hy : RowEncloses B₂ n g)
    (hb : binaryBox? enclose B₁ B₂ = some B) :
    RowEncloses B n fun i => F (f i) (g i) := by
  obtain ⟨d₁, l₁, u₁⟩ := B₁
  obtain ⟨d₂, l₂, u₂⟩ := B₂
  have h₁ := hx.1
  have h₂ := hy.1
  change d₁ = n at h₁
  change d₂ = n at h₂
  subst h₁
  subst h₂
  rw [rowEncloses_iff] at hx hy
  unfold binaryBox? at hb
  simp only [dite_true] at hb
  cases hs : Tensor.sequenceFinM fun i : Fin d₂ =>
      enclose ⟨l₁.getScalar i, u₁.getScalar i⟩
        ⟨l₂.getScalar (Fin.cast rfl i), u₂.getScalar (Fin.cast rfl i)⟩ with
  | none => simp only [hs, Option.bind_eq_bind, Option.bind_none, reduceCtorEq] at hb
  | some bounds =>
      simp only [hs, Option.bind_eq_bind, Option.bind_some, Option.pure_def,
        Option.some.injEq] at hb
      subst hb
      rw [rowEncloses_iff]
      intro i
      have hi := Tensor.sequenceFinM_get_of_eq_some hs i
      simp only [Fin.cast_eq_self] at hi
      simpa only [getScalar_ofFn] using hF hi (hx i) (hy i)

/-- The range `[-4, 4]` encloses the polar angle at `ℝ`. -/
theorem atan2Range_enclosure :
    BinaryEnclosure LawfulBoundOps.Contains (InverseTrig.atan2 (α := ℝ))
      (fun a _ => rangeBounds (α := α) 4 4 a) := by
  intro a b J x y h hx _
  refine rangeBounds_enclosure (α := α) (m := 4) (n := 4) (f := fun z => InverseTrig.atan2 z y)
    (fun z => ?_) h hx
  change -((4 : ℕ) : ℝ) ≤ Complex.arg ⟨y, z⟩ ∧ Complex.arg ⟨y, z⟩ ≤ ((4 : ℕ) : ℝ)
  have := Complex.neg_pi_lt_arg ⟨y, z⟩; have := Complex.arg_le_pi ⟨y, z⟩
  have := Real.pi_le_four; push_cast; constructor <;> linarith

/-- `contractBounds` encloses entry `o` of the contraction of `x` and `y` when the
endpoint tensors enclose them. -/
theorem contractBounds_encloses {s t : Shape} {dims batchDims : List (Fin s.rank × Fin t.rank)}
    (h : Shape.ContractValid s t dims batchDims) {x : Tensor ℝ s} {y : Tensor ℝ t}
    {xlo xhi : Tensor α s} {ylo yhi : Tensor α t}
    (hx : ∀ c, value (xlo c) ≤ x c ∧ x c ≤ value (xhi c))
    (hy : ∀ c, value (ylo c) ≤ y c ∧ y c ≤ value (yhi c))
    (o : (s.contract t dims batchDims).Coord) :
    LawfulBoundOps.Contains (contractBounds h xlo xhi ylo yhi o)
      ((Tensor.contract x y dims batchDims _ h rfl) o) := by
  rw [Tensor.contract_apply, Shape.Coord.reindexEq_self]
  unfold contractBounds
  generalize List.finRange (Shape.size ((dims.map Prod.fst).map s.extent)) = L
  have key : ∀ (L : List (Fin (Shape.size ((dims.map Prod.fst).map s.extent))))
      (r : ℝ) (acc : Interval α), value acc.lo ≤ r → r ≤ value acc.hi →
      value (L.foldl (fun acc i =>
        let a := s.contractLeft t dims batchDims o (Coord.unlinearize i)
        let b := h.contractRight o (Coord.unlinearize i)
        let p := Interval.mul ⟨xlo a, xhi a⟩ ⟨ylo b, yhi b⟩
        (⟨BoundOps.addDown acc.lo p.lo, BoundOps.addUp acc.hi p.hi⟩ : Interval α)) acc).lo ≤
        L.foldl (fun acc i =>
          acc + x (s.contractLeft t dims batchDims o (Coord.unlinearize i)) *
            y (h.contractRight o (Coord.unlinearize i))) r ∧
      L.foldl (fun acc i =>
          acc + x (s.contractLeft t dims batchDims o (Coord.unlinearize i)) *
            y (h.contractRight o (Coord.unlinearize i))) r ≤
        value (L.foldl (fun acc i =>
          let a := s.contractLeft t dims batchDims o (Coord.unlinearize i)
          let b := h.contractRight o (Coord.unlinearize i)
          let p := Interval.mul ⟨xlo a, xhi a⟩ ⟨ylo b, yhi b⟩
          (⟨BoundOps.addDown acc.lo p.lo, BoundOps.addUp acc.hi p.hi⟩ : Interval α)) acc).hi := by
    intro L
    induction L with
    | nil => intro r acc h₁ h₂; exact ⟨h₁, h₂⟩
    | cons i L ih =>
      intro r acc h₁ h₂
      have hp := Interval.mul_encloses
        (al := xlo (s.contractLeft t dims batchDims o (Coord.unlinearize i)))
        (au := xhi (s.contractLeft t dims batchDims o (Coord.unlinearize i)))
        (bl := ylo (h.contractRight o (Coord.unlinearize i)))
        (bu := yhi (h.contractRight o (Coord.unlinearize i)))
        (hx (s.contractLeft t dims batchDims o (Coord.unlinearize i)))
        (hy (h.contractRight o (Coord.unlinearize i)))
      apply ih <;> dsimp only
      · exact (LawfulBoundOps.addDown_le _ _).trans (by linarith [hp.1])
      · exact (by linarith [hp.2] : _ ≤ _).trans (LawfulBoundOps.le_addUp _ _)
  exact key L 0 ⟨0, 0⟩ (by simp [LawfulBoundOps.toReal_zero])
    (by simp [LawfulBoundOps.toReal_zero])

/-- `contractBox?` encloses the contraction of `x` and `y` when its boxes enclose them. -/
theorem contractBox?_encloses {s t : Shape} {dims batchDims : List (Fin s.rank × Fin t.rank)}
    (h : Shape.ContractValid s t dims batchDims) {x : Tensor ℝ s} {y : Tensor ℝ t}
    {Bx By B : FlatBox α} (hx : Encloses Bx (Graph.flatOfSome ⟨s, x⟩))
    (hy : Encloses By (Graph.flatOfSome ⟨t, y⟩))
    (hB : contractBox? h Bx By = some B) :
    Encloses B (Graph.flatOfSome
      ⟨s.contract t dims batchDims, Tensor.contract x y dims batchDims _ h rfl⟩) := by
  unfold contractBox? at hB
  split at hB
  · rename_i hdy
    refine coordwiseBox?_encloses hx (fun lo hi hlh o b hb => ?_) hB
    obtain rfl := Option.some.inj hb
    exact contractBounds_encloses h hlh (encloses_reshape hy hdy) o
  · cases hB

omit [Context α] [BoundOps α] [LawfulBoundOps α] in
/-- A box computed from the boxes of two references comes from boxes that both references have. -/
theorem bind_box_pair {boxes : Array (Option (FlatBox α))} {r₁ r₂ : IR.Ref}
    {T : FlatBox α → FlatBox α → Option (FlatBox α)} {B : FlatBox α}
    (h : (do T (← box? boxes r₁) (← box? boxes r₂)) = some B) :
    ∃ B₁ B₂, box? boxes r₁ = some B₁ ∧ box? boxes r₂ = some B₂ ∧ T B₁ B₂ = some B := by
  obtain ⟨B₁, h₁, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨B₂, h₂, h⟩ := Option.bind_eq_some_iff.mp h
  exact ⟨B₁, B₂, h₁, h₂, h⟩

omit [Context α] [BoundOps α] [LawfulBoundOps α] in
/-- A box computed from the boxes of three references comes from boxes that all three references
have. -/
theorem bind_box_triple {boxes : Array (Option (FlatBox α))} {r₁ r₂ r₃ : IR.Ref}
    {T : FlatBox α → FlatBox α → FlatBox α → Option (FlatBox α)} {B : FlatBox α}
    (h : (do T (← box? boxes r₁) (← box? boxes r₂) (← box? boxes r₃)) = some B) :
    ∃ B₁ B₂ B₃, box? boxes r₁ = some B₁ ∧ box? boxes r₂ = some B₂ ∧ box? boxes r₃ = some B₃ ∧
      T B₁ B₂ B₃ = some B := by
  obtain ⟨B₁, h₁, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨B₂, h₂, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨B₃, h₃, h⟩ := Option.bind_eq_some_iff.mp h
  exact ⟨B₁, B₂, B₃, h₁, h₂, h₃, h⟩

end
end TorchLean.CROWN.Op.Directed

namespace TorchLean.CROWN.Interval
noncomputable section
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- `Interval.absUpper lo hi` bounds `|x|` for every `x` in `[lo, hi]`. -/
theorem abs_le_absUpper {lo hi : α} {x : ℝ} (hlo : value lo ≤ x) (hhi : x ≤ value hi) :
    |x| ≤ value (Interval.absUpper lo hi) := by
  have h := LawfulBoundOps.le_subUp (0 : α) lo
  rw [LawfulBoundOps.toReal_zero] at h
  simp only [Interval.absUpper, LawfulBoundOps.toReal_maximum]
  rw [abs_le]
  constructor
  · linarith [le_max_left (value (BoundOps.subUp (0 : α) lo)) (value hi)]
  · linarith [le_max_right (value (BoundOps.subUp (0 : α) lo)) (value hi)]

end
end TorchLean.CROWN.Interval

namespace TorchLean.CROWN.Op.Directed
open Tensor
open Graph
open CROWN.Directed
open Linear
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
noncomputable section

/-- The box `symBounds m` contains every `z` with `|z| ≤ m`. -/
theorem symBounds_mem {m : α} {out : Interval α} {z : ℝ}
    (h : symBounds m = some out) (hz : |z| ≤ value m) : LawfulBoundOps.Contains out z := by
  cases Option.some.inj h
  have h := LawfulBoundOps.subDown_le (0 : α) m
  rw [LawfulBoundOps.toReal_zero] at h
  rw [abs_le] at hz
  exact ⟨by linarith, hz.2⟩

/-- At `ℝ`, `x - trunc x` lies between `x` and 0. -/
private theorem sub_truncRound_mem (q : ℝ) :
    min q 0 ≤ q - (FloatLib.Floats.Formats.Flocq.truncRound q : ℝ) ∧
      q - (FloatLib.Floats.Formats.Flocq.truncRound q : ℝ) ≤ max q 0 := by
  unfold FloatLib.Floats.Formats.Flocq.truncRound
  split_ifs with h
  · have h₁ := Int.le_ceil q
    have h₂ : ((⌈q⌉ : ℤ) : ℝ) ≤ 0 := by exact_mod_cast Int.ceil_le.mpr (by exact_mod_cast h.le)
    rw [min_eq_left h.le, max_eq_right h.le]
    constructor <;> linarith
  · push Not at h
    have h₁ := Int.floor_le q
    have h₂ : (0 : ℝ) ≤ (⌊q⌋ : ℝ) := by exact_mod_cast Int.floor_nonneg.mpr h
    rw [min_eq_right h, max_eq_left h]
    constructor <;> linarith

/-- At `ℝ`, `fmod x y` lies between `x` and 0: it has the sign of `x` and at most its size, and
`fmod x 0 = x`. -/
private theorem fmod_mem (x y : ℝ) : min x 0 ≤ Rounding.fmod x y ∧ Rounding.fmod x y ≤ max x 0 := by
  rw [Rounding.fmod_real]
  rcases eq_or_ne y 0 with rfl | hy
  · simp
  have ht := sub_truncRound_mem (x / y)
  have hx : x = y * (x / y) := by field_simp
  have hr : x - y * (FloatLib.Floats.Formats.Flocq.truncRound (x / y) : ℝ) =
      y * (x / y - (FloatLib.Floats.Formats.Flocq.truncRound (x / y) : ℝ)) := by
    rw [mul_sub, ← hx]
  rw [hr]
  set q := x / y
  set d := q - (FloatLib.Floats.Formats.Flocq.truncRound q : ℝ)
  rcases lt_or_gt_of_ne hy with hy | hy <;> rcases le_or_gt 0 q with hq | hq
  · rw [min_eq_right hq, max_eq_left hq] at ht
    have : y * q ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hy.le hq
    rw [hx, min_eq_left this, max_eq_right this]
    exact ⟨mul_le_mul_of_nonpos_left ht.2 hy.le, mul_nonpos_of_nonpos_of_nonneg hy.le ht.1⟩
  · rw [min_eq_left hq.le, max_eq_right hq.le] at ht
    have : 0 ≤ y * q := mul_nonneg_of_nonpos_of_nonpos hy.le hq.le
    rw [hx, min_eq_right this, max_eq_left this]
    exact ⟨mul_nonneg_of_nonpos_of_nonpos hy.le ht.2, mul_le_mul_of_nonpos_left ht.1 hy.le⟩
  · rw [min_eq_right hq, max_eq_left hq] at ht
    have : 0 ≤ y * q := mul_nonneg hy.le hq
    rw [hx, min_eq_right this, max_eq_left this]
    exact ⟨mul_nonneg hy.le ht.1, mul_le_mul_of_nonneg_left ht.2 hy.le⟩
  · rw [min_eq_left hq.le, max_eq_right hq.le] at ht
    have : y * q ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hy.le hq.le
    rw [hx, min_eq_left this, max_eq_right this]
    exact ⟨mul_le_mul_of_nonneg_left ht.1 hy.le, mul_nonpos_of_nonneg_of_nonpos hy.le ht.2⟩

/-- At `ℝ`, `|remainder x y| ≤ max |x| |y|`: the remainder is `fmod x y`, moved by `y` when their
signs differ. -/
private theorem abs_remainder_le (x y : ℝ) : |Context.remainder x y| ≤ max |x| |y| := by
  have hr := fmod_mem x y
  have hrx : |Rounding.fmod x y| ≤ |x| := by
    rcases le_total 0 x with hx | hx
    · rw [min_eq_right hx, max_eq_left hx] at hr
      rw [abs_of_nonneg hr.1, abs_of_nonneg hx]; exact hr.2
    · rw [min_eq_left hx, max_eq_right hx] at hr
      rw [abs_of_nonpos hr.2, abs_of_nonpos hx]; linarith [hr.1]
  unfold Context.remainder remainderSchedule
  dsimp only
  set r := Rounding.fmod x y
  by_cases h₀ : r = 0
  · rw [h₀]; simp only [beq_self_eq_true, ↓reduceIte]; split_ifs <;> simp
  have hb : (r == 0) = false := by simpa using h₀
  rw [hb]; simp only [Bool.false_eq_true, ↓reduceIte]
  split_ifs with h₁
  · simp only [bne_iff_ne, ne_eq, decide_eq_decide] at h₁
    rcases lt_or_ge r 0 with hr0 | hr0
    · have hy : 0 ≤ y := not_lt.mp fun hy => h₁ ⟨fun _ => hy, fun _ => hr0⟩
      rw [abs_of_nonneg hy, abs_le]
      exact ⟨by linarith [neg_abs_le r, le_max_left |x| y], by linarith [le_max_right |x| y]⟩
    · have hy : y < 0 := by
        by_contra hy
        exact h₁ ⟨fun h => absurd h (not_lt.mpr hr0), fun h => absurd h hy⟩
      rw [abs_of_neg hy, abs_le]
      exact ⟨by linarith [le_max_right |x| (-y)], by linarith [le_abs_self r, le_max_left |x| (-y)]⟩
  · exact hrx.trans (le_max_left _ _)

/-- At `ℝ`, `copysign x y` has the size of `x`. -/
private theorem abs_copysign (x y : ℝ) : |Algebraic.copysign x y| = |x| := by
  change |(if 0 > y then -Algebraic.abs x else Algebraic.abs x)| = |x|
  split_ifs <;> simp [abs_neg]

/-- The zero hull of the box of `a` encloses `fmod a b` at `ℝ`. -/
theorem fmodBounds_enclosure :
    BinaryEnclosure LawfulBoundOps.Contains (Rounding.fmod (α := ℝ))
      (fun a _ => zeroHullBounds (α := α) a) := by
  intro a b J x y h hx _
  exact zeroHullBounds_enclosure (α := α) (f := fun z => Rounding.fmod z y) (fun z => fmod_mem z y)
    h hx

/-- `[-m, m]`, with `m` bounding both `|a|` and `|b|`, encloses `remainder a b` at `ℝ`. -/
theorem remainderBounds_enclosure :
    BinaryEnclosure LawfulBoundOps.Contains (Context.remainder (α := ℝ)) fun a b =>
      symBounds (α := α)
        (Context.maximum (Interval.absUpper a.lo a.hi) (Interval.absUpper b.lo b.hi)) := by
  intro a b J x y h hx hy
  refine symBounds_mem h ((abs_remainder_le x y).trans ?_)
  rw [LawfulBoundOps.toReal_maximum]
  exact max_le_max (Interval.abs_le_absUpper hx.1 hx.2) (Interval.abs_le_absUpper hy.1 hy.2)

/-- `nonzeroDivisor? enclose` encloses what `enclose` encloses. -/
theorem nonzeroDivisor?_enclosure {f : ℝ → ℝ → ℝ}
    {enclose : Interval α → Interval α → Option (Interval α)}
    (h : BinaryEnclosure LawfulBoundOps.Contains f enclose) :
    BinaryEnclosure LawfulBoundOps.Contains f (nonzeroDivisor? enclose) := by
  intro a b J x y hb
  unfold nonzeroDivisor? at hb
  split at hb
  · exact h hb
  · contradiction

/-- `[-m, m]`, with `m` bounding `|a|`, encloses `copysign a b` at `ℝ`. -/
theorem copysignBounds_enclosure :
    BinaryEnclosure LawfulBoundOps.Contains (Algebraic.copysign (α := ℝ))
      (fun a _ => symBounds (α := α) (Interval.absUpper a.lo a.hi)) := by
  intro a b J x y h hx _
  exact symBounds_mem h ((abs_copysign x y).le.trans (Interval.abs_le_absUpper hx.1 hx.2))

/-- The flat value of a linear layer over the leading axes `L`: its entry `r * m + i` is row `i`
of the real affine map at the flat input row `r`, the entries `r * n + j`. -/
theorem flat_linear {L : Shape} {n m : Nat} (W : Tensor α [m, n])
    (b : Tensor α [m]) (x : Tensor ℝ (L ++ [n])) (r : Fin L.size) (i : Fin m) :
    getAtOrZero (Graph.flatOfSome
        ⟨L ++ [m], Linear.batchForward L ⟨Tensor.map value W, Tensor.map value b⟩ x⟩).tensor
          [r.val * m + i.val] =
      (∑ j : Fin n, value (Tensor.get2 W i j) *
        getAtOrZero (Graph.flatOfSome ⟨L ++ [n], x⟩).tensor [r.val * n + j.val]) +
        value (b.getScalar i) := by
  have h : (L ++ [n]).size = Shape.size (L.size :: [n]) := by
    simp only [Shape.size_cons, Shape.size_append]
  have hm : Shape.size [m] = m := by simp
  have hn : Shape.size [n] = n := by simp
  simp only [Graph.flatOfSome, Linear.batchForward]
  rw [show r.val * m + i.val = r.val * Shape.size [m] + (Fin.cast hm.symm i).val by
      rw [Fin.val_cast, hm],
    getAtOrZero_mapLeading _ x h r, getAtOrZero_eq_getScalar _ (Fin.cast hm.symm i),
    getScalar_reshape_vector _ _ hm, Fin.cast_cast, Fin.cast_eq_self, Linear.forward,
    congrFun (Tensor.getScalar_add _ _) _, Tensor.getScalar_contract_matvec_eq_sum]
  simp only [getScalar_map]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [get2_map, ← getAtOrZero_eq_getScalar]
  have hj := getAtOrZero_unstack_reshape x h r (j, PUnit.unit)
  rw [Shape.Coord.val_linearize_vector, hn] at hj
  exact congrArg _ hj

/-- A box encloses the flat value of a reshape of `y` exactly when it encloses the flat value of
`y`. -/
theorem encloses_flat_reshape {s t : Shape} {B : FlatBox α} {y : Tensor ℝ s}
    (h : s.size = t.size) :
    Encloses B (Graph.flatOfSome ⟨t, Tensor.reshape y t h⟩) ↔
      Encloses B (Graph.flatOfSome ⟨s, y⟩) := by
  simp only [Encloses, Graph.flatOfSome, Tensor.reshape_vector_reshape, getAtOrZero_eqRec]
  exact ⟨rowEncloses_width h.symm, rowEncloses_width h⟩

open Shape.Coord in
/-- The softmax box encloses the real softmax along `dim` of every tensor, with or without a mask:
the blocked entries are zero, the one allowed entry of a fiber is one, and every entry lies in
`[0, 1]`. -/
theorem softmax_encloses {s : Shape} (dim : Fin s.rank)
    (mask : Option (Tensor Bool s)) (x : Tensor ℝ s) :
    Encloses (FlatBox.softmax (α := α) s dim mask)
      (Graph.flatOfSome ⟨s, Tensor.softmax x dim mask⟩) := by
  refine encloses_of_coord rfl fun c => ?_
  simp only [FlatBox.softmax, Tensor.getAtOrZero_reshape_linearize, Tensor.get_ofCoordFn,
    FlatBox.allowedCounts]
  cases mask with
  | none =>
    simp only [Option.getD_none, Tensor.full_apply, List.countP_true, List.length_finRange,
      Bool.true_and, beq_iff_eq, ↓reduceIte, LawfulBoundOps.toReal_one]
    have hI := CROWN.Directed.softmax_mem_Icc dim.val x c
    split
    · rename_i h1
      have h : (Tensor.softmax x dim) c = 1 := by
        rw [Tensor.softmax_apply, Tensor.getScalar_eq_apply]
        exact Softmax.innermost_eq_one (s := [_]) _ h1 _
      simp only [h, LawfulBoundOps.toReal_one, le_refl, and_self]
    · simpa only [LawfulBoundOps.toReal_zero, Set.mem_Icc] using hI
  | some m =>
    simp only [Option.getD_some]
    rw [Tensor.softmax_apply]
    simp only [Option.map_some]
    set i := (axisEquiv dim (shape := s) c).1
    have ha (j : Fin (s.axisSize dim)) : (m.fiber dim c).getScalar j =
        m ((axisEquiv dim (shape := s)).symm (j, (axisEquiv dim (shape := s) c).2)) := by
      rw [Tensor.getScalar_eq_apply, Tensor.fiber_apply]
    have hc : m c = (m.fiber dim c).getScalar i := by
      rw [ha, Prod.mk.eta, Equiv.symm_apply_apply]
    simp only [hc, ← ha]
    have hI := Softmax.vec_mem_unitInterval (x.fiber dim c) i (some (m.fiber dim c))
    cases hm : (m.fiber dim c).getScalar i with
    | false =>
      simp [Softmax.vec_blocked_eq_zero _ _ i hm, LawfulBoundOps.toReal_zero]
    | true =>
      simp only [Bool.true_and, beq_iff_eq, ↓reduceIte, LawfulBoundOps.toReal_one]
      split
      · rename_i h1
        have hunique (j : Fin (s.axisSize dim)) (hj : (m.fiber dim c).getScalar j = true) :
            j = i := by
          rw [List.countP_eq_length_filter, List.length_eq_one_iff] at h1
          obtain ⟨k, hk⟩ := h1
          have mem (l : Fin (s.axisSize dim)) (hl : (m.fiber dim c).getScalar l = true) :
              l = k := by
            have : l ∈ (List.finRange _).filter fun j => (m.fiber dim c).getScalar j := by
              simp [hl]
            rw [hk] at this
            simpa using this
          rw [mem j hj, mem i hm]
        simp [Softmax.vec_eq_one_of_unique _ (some (m.fiber dim c)) i hm hunique,
          LawfulBoundOps.toReal_one]
      · simpa only [LawfulBoundOps.toReal_zero, Set.mem_Icc] using hI

end

end TorchLean.CROWN.Op.Directed
