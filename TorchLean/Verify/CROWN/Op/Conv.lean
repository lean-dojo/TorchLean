/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Op
public import TorchLean.Tensor.Op.Table.Conv
public import TorchLean.Verify.CROWN.FlatBox.Flatten

/-!
# The convolution rule on operator graphs

`conv?_of_channelsFirstConvBox?` reads a box of `channelsFirstConvBox?` as the box `FlatBox.conv?`
gives at the operator's geometry and batch extent, where the flat forward value of `Op.conv` in
PyTorch's layout is the flattened `Conv.forward`. A convolution in any other layout reaches this
one through the permutations of `convBox?`.
-/

@[expose] public section

open TorchLean.Shape (size size_append size_cons)

namespace TorchLean.CROWN.Op

open Conv
open Graph

noncomputable section

/-- Dimension numbers in PyTorch's layout are `ConvDims.channelsFirst`. -/
theorem channelsFirst_eq {N C O I : Nat} {sp ks : List Nat} (h : ks.length = sp.length)
    {dims : Shape.ConvDims (N :: C :: sp) (O :: I :: ks) sp.length} (hcf : ChannelsFirst dims) :
    dims = Shape.ConvDims.channelsFirst h := by
  obtain ⟨di, dk⟩ := dims
  simp only [Shape.ConvDims.channelsFirst, Shape.ConvDims.mk.injEq]
  constructor
  · ext p
    exact (hcf p).1.trans rfl
  · ext p
    exact (hcf p).2.trans rfl

end
end TorchLean.CROWN.Op

namespace TorchLean.Tensor
noncomputable section

/-- A vector rebuilt from the entries of another along an equality of lengths has its entries. -/
theorem toList_ofFn_getScalar {r d : Nat} (e : r = d) (t : Tensor Nat [d]) :
    (Tensor.ofFn fun j : Fin r => t.getScalar (Fin.cast e j)).toArray.toList =
    t.toArray.toList := by
  subst e
  simp

end
end TorchLean.Tensor

namespace TorchLean.CROWN.Op
open Conv
open Graph
noncomputable section

/-- Flat values of tensors with as many entries and the same row-major data are equal. -/
theorem flatOfSome_eq_of_data {s t : Shape} {x : Tensor ℝ s} {y : Tensor ℝ t}
    (h : s.size = t.size) (hd : Tensor.to x (Array ℝ) = Tensor.to y (Array ℝ)) :
    flatOfSome ⟨s, x⟩ = flatOfSome ⟨t, y⟩ := by
  unfold flatOfSome
  refine SomeTensorOf.mk_eq_mk h (Tensor.toArray_injective ?_)
  have hc := Tensor.toArray_castShape (Tensor.reshape x [_] (Shape.size_vector _).symm)
    (congrArg (fun n : Nat => [n]) h)
  simp only [Tensor.to_array_eq_toArray] at hd
  rw [hc]
  exact hd

/-- Reshaping keeps the flat value. -/
theorem flatOfSome_reshape {s t : Shape} (x : Tensor ℝ s) (h : s.size = t.size) :
    flatOfSome ⟨t, Tensor.reshape x t h⟩ = flatOfSome ⟨s, x⟩ :=
  flatOfSome_eq_of_data h.symm (Tensor.to_array_reshape x h)

/-- A shape cast keeps the flat value. -/
theorem flatOfSome_castShape {s t : Shape} (x : Tensor ℝ s) (h : s = t) :
    flatOfSome ⟨t, Tensor.castShape x h⟩ = flatOfSome ⟨s, x⟩ := by
  subst h
  rfl

/-- A box of `channelsFirstConvBox?` is the box `FlatBox.conv?` gives at the operator's geometry,
which is valid (`Conv.Valid`), and batch extent. For any map `f` to the reals, the flat forward
value of `Op.conv` on the images of the kernel and bias is the flattened `Conv.forward` on them. -/
theorem conv?_of_channelsFirstConvBox? {β : Type} [Storage β] [Context β] [CROWN.BoundOps β]
    (f : β → ℝ) {s k : Shape} {r : Nat} {dims : Shape.ConvDims s k r}
    {stride padLow padHigh dilation : Fin r → Nat} {groups : Nat} {lead x y : Shape}
    {hlead : s.extent (dims.input ⟨0, by omega⟩) = lead.size}
    {hx : x = s.expandAxis (dims.input ⟨0, by omega⟩) lead}
    {hy : y = (s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1).expandAxis
      (dims.output stride padLow padHigh (fun _ => 1) dilation 1 ⟨0, by omega⟩) lead}
    {valid : dims.Valid stride (fun _ => 1) dilation groups 1}
    {K : Tensor β k} {b : Tensor β [k.extent (dims.kernel ⟨0, by omega⟩)]} {X B : FlatBox β}
    (hB : channelsFirstConvBox? dims stride padLow padHigh dilation groups K b X = some B)
    (xt : Tensor ℝ x) {rule : Op.Rule ℝ _ _}
    (hs : (Op.conv dims stride padLow padHigh dilation groups hlead hx hy valid).rule? (α := ℝ) =
      some rule) :
    ∃ (N d inC outC : Nat) (kernel stride' padLow' padHigh' dilation' inSpatial : Tensor Nat [d])
      (hlen : kernel.toArray.toList.length = inSpatial.toArray.toList.length)
      (valid' : Conv.Valid N inC outC groups kernel stride' dilation' inSpatial)
      (K' : Tensor β (outC :: inC / groups :: kernel.toArray.toList)) (b' : Tensor β [outC])
      (h : x.size = Shape.size (N :: inC :: inSpatial.toArray.toList)),
      FlatBox.conv? kernel stride' padLow' padHigh' dilation' inSpatial groups N K' b' X =
          some B ∧
        flatOfSome ⟨y, (rule.forward (Tensor.map f K, Tensor.map f b, xt, ())).1⟩ =
          flatOfSome ⟨_, Conv.forward padLow' padHigh' hlen groups valid' (Tensor.map f K')
            (Tensor.map f b') (Tensor.reshape xt _ h)⟩ := by
  rw [Op.rule?_conv] at hs
  cases hs
  unfold channelsFirstConvBox? at hB
  split at hB
  · rename_i N C sp O I ks dims K b
    obtain ⟨⟨hcf, hI, hks, hsp⟩, hB⟩ := Option.dite_none_right_eq_some.mp hB
    subst hI
    have hlist : ∀ {n : Nat} (l : List Nat) (h : [l.length] = [n]),
        (Tensor.castShape (Tensor.ofList l) h).toArray.toList = l := fun _ _ => by simp
    obtain ⟨d, T, hT⟩ : ∃ d, ∃ T : Tensor Nat [d], T.toArray.toList = sp :=
      ⟨_, Tensor.ofList sp, by simp⟩
    subst hT hsp
    obtain ⟨KT, hKT⟩ : ∃ KT : Tensor Nat [d], KT.toArray.toList = ks :=
      ⟨Tensor.castShape (Tensor.ofList ks) (by simpa using hks), hlist _ _⟩
    subst hKT
    have hlen : KT.toArray.toList.length = T.toArray.toList.length := by simp
    obtain rfl := channelsFirst_eq hlen hcf
    have hd : T.toArray.toList.length = d := by simp
    obtain ⟨sT, rfl⟩ : ∃ sT : Tensor Nat [d], stride = fun j => sT.getScalar (Fin.cast hd j) :=
      ⟨Tensor.ofFn fun j => stride (Fin.cast hd.symm j), by funext j; simp⟩
    obtain ⟨lT, rfl⟩ : ∃ lT : Tensor Nat [d], padLow = fun j => lT.getScalar (Fin.cast hd j) :=
      ⟨Tensor.ofFn fun j => padLow (Fin.cast hd.symm j), by funext j; simp⟩
    obtain ⟨hT, rfl⟩ : ∃ hT : Tensor Nat [d], padHigh = fun j => hT.getScalar (Fin.cast hd j) :=
      ⟨Tensor.ofFn fun j => padHigh (Fin.cast hd.symm j), by funext j; simp⟩
    obtain ⟨dT, rfl⟩ : ∃ dT : Tensor Nat [d], dilation = fun j => dT.getScalar (Fin.cast hd j) :=
      ⟨Tensor.ofFn fun j => dilation (Fin.cast hd.symm j), by funext j; simp⟩
    rw [CROWN.FlatBox.conv?_congr hd (hlist _ _) (Tensor.toList_ofFn_getScalar hd sT)
      (Tensor.toList_ofFn_getScalar hd lT) (Tensor.toList_ofFn_getScalar hd hT)
        (Tensor.toList_ofFn_getScalar hd dT)
      (hlist _ _), Tensor.castShape_trans] at hB
    refine ⟨N, d, C, O, KT, sT, lT, hT, dT, T, hlen, valid, _, _,
      Shape.size_eq_of_expandAxis hlead hx, hB, ?_⟩
    refine Eq.trans (flatOfSome_reshape _ (Shape.size_conv_expandAxis hlead hy)) (Eq.trans ?_
      (flatOfSome_castShape _ (Shape.conv_channelsFirst_dilated T KT sT dT lT hT)).symm)
    rfl
  · cases hB

end

end TorchLean.CROWN.Op
