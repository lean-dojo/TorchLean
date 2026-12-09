/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Conv.Index
public import TorchLean.Tensor.Layers.Conv.Window
public import TorchLean.Tensor.LinearAlgebra.BlockDiag
public import TorchLean.Tensor.ShapeChange.Flatten
public import TorchLean.Tensor.Context.Real

/-!
# Real convolution and its affine representation

The convolution of `Op.conv` in PyTorch's layout, with kernel `(outC, inC / groups, kernel...)`
and bias `(outC)` over a batch axis of `N`, is an affine map of the flattened input.
`Conv.linearMatrix` materializes it as a matrix with a row per output entry and a column per input
entry, and `Conv.flatBiasBroadcast` spreads the bias over the flattened output. The matrix uses the
same grouped channel and dilated spatial relation as `Conv.forwardWith_apply`: the coefficient of
an output position and an input position is `Conv.weightCoefficient`, the weight of the kernel
coordinate that reaches the input position, or the sum of the weights of all of them when some
dilation is zero (`Conv.weightCoefficient_eq_sum`).

The main theorem, `Conv.contract_linearMatrix_add_flatBiasBroadcast_eq_reshape_forwardWith`, says
that the matrix applied to the flattened input, plus the broadcast bias, is the flattened
`Conv.forwardWith` with left-fold entries, over real tensors, at any geometry. By the
affine law of `Tensor.mapLeading` in `TorchLean.Tensor.LinearAlgebra.BlockDiag`, the convolution
of every slice over any leading shape has the block-diagonal matrix with the convolution matrix in
every block and the broadcast bias tiled over the leading shape:
`Conv.contract_blockDiag_linearMatrix_add_tile_flatBiasBroadcast_eq_reshape_mapLeading_forwardWith`.
The equalities in this module concern real arithmetic and assert nothing about agreement between
floating-point reduction orders.
-/

@[expose] public section

namespace TorchLean.Conv

open TorchLean.Tensor
open TorchLean.Shape (Coord)
open scoped BigOperators

/-- The coefficient of a convolution between one spatial output position and one input position.

With positive dilation at most one kernel coordinate reaches the input position, and its weight is
read as is, so the coefficient keeps the weight's value even off a floating-point grid. When some
dilation is zero, several kernel coordinates can reach the same input position, and the coefficient
is the sum of their weights.
-/
def weightCoefficient {α : Type} [Zero α] [Add α]
    (kernel outIdx inputIdx stride dilation padding : List Nat) (weight : List Nat → α) : α :=
  if dilation.all (fun d => decide (0 < d)) then
    let shape : Shape := kernel
    match (List.finRange shape.size).find? (fun k =>
        decide (dilatedInputIndex? outIdx
          (Shape.Coord.toList shape (Coord.unlinearize k)) stride dilation padding =
            some inputIdx)) with
    | none => 0
    | some k => weight (Shape.Coord.toList shape (Coord.unlinearize k))
  else
    foldlIndices kernel 0 (fun acc kernelIdx =>
      if dilatedInputIndex? outIdx kernelIdx stride dilation padding = some inputIdx then
        acc + weight kernelIdx
      else acc)

/-- The matrix of grouped convolution in PyTorch's layout on flattened tensors, for a kernel
`(outC, inC / groups, kernel...)` over a batch axis of `N`, with a row per output entry
`(n, oc, o)` and a column per input entry `(n', ic, i)`. It is block diagonal over the batch axis
and zero outside the input channels of the group of `oc`. Inside, it is the coefficient
`weightCoefficient` of `o` and `i` with the kernel entries of `oc` at the channel `ic` counted from
the first channel of the group. -/
def linearMatrix {α : Type} [Storage α] [Zero α] [Add α] {N d inC outC : Nat}
    {kernel stride dilation inSpatial : Tensor Nat [d]}
    (paddingBefore paddingAfter : Tensor Nat [d]) (groups : Nat)
    (K : Tensor α (outC :: inC / groups :: kernel.toArray.toList)) :
    Tensor α [Shape.size (N :: outC :: (outSpatialDilated inSpatial kernel stride dilation
      paddingBefore paddingAfter).toArray.toList),
      Shape.size (N :: inC :: inSpatial.toArray.toList)] :=
  Tensor.ofCoordFn fun entry =>
    let out : Coord (N :: outC :: (outSpatialDilated inSpatial kernel stride dilation paddingBefore
      paddingAfter).toArray.toList) := Coord.unlinearize entry.1
    let input : Coord (N :: inC :: inSpatial.toArray.toList) := Coord.unlinearize entry.2.1
    let start := out.2.1.val / (outC / groups) * (inC / groups)
    if out.1 = input.1 ∧ start ≤ input.2.1.val ∧ input.2.1.val < start + inC / groups then
      weightCoefficient kernel.toArray.toList (Shape.Coord.toList _ out.2.2)
        (Shape.Coord.toList _ input.2.2) stride.toArray.toList dilation.toArray.toList
        paddingBefore.toArray.toList
        fun kernelIdx => getAtOrZero K (out.2.1.val :: (input.2.1.val - start) :: kernelIdx)
    else 0

/-- The bias of a convolution broadcast over the flattened output `(N, outC, spatial...)`: the entry
of `(n, oc, o)` is the bias of `oc`. -/
def flatBiasBroadcast {α : Type} [Storage α] {N outC : Nat} {spatial : Shape}
    (bias : Tensor α [outC]) : Tensor α [Shape.size (N :: outC :: spatial)] :=
  Tensor.ofCoordFn fun entry =>
    let out : Coord (N :: outC :: spatial) := Coord.unlinearize entry.1
    bias (out.2.1, PUnit.unit)

section

private theorem sum_channel_indicator (count start channel : Nat) (value : ℝ) :
    (∑ channelIndex : Fin count, if start + channelIndex.val = channel then value else 0) =
      if start ≤ channel ∧ channel < start + count then value else 0 := by
  by_cases hRange : start ≤ channel ∧ channel < start + count
  · rw [ite_eq_left hRange]
    let channelIndex : Fin count := ⟨channel - start, by omega⟩
    rw [Finset.sum_eq_single channelIndex]
    · have hIndex : start + channelIndex.val = channel := by dsimp [channelIndex]; omega
      simp [hIndex]
    · intro other _ hne
      have hIndex : start + other.val ≠ channel := by
        intro h
        apply hne
        apply Fin.ext
        dsimp [channelIndex]
        omega
      simp [hIndex]
    · simp
  · rw [ite_eq_right hRange]
    apply Finset.sum_eq_zero
    intro channelIndex _
    have hIndex : start + channelIndex.val ≠ channel := by
      intro h
      exact hRange ⟨by omega, by have := channelIndex.isLt; omega⟩
    simp [hIndex]

private theorem channel_lookup_sum {inC : Nat} (s : Shape)
    (input : Tensor ℝ (inC :: s)) (count start : Nat)
    (indices : List Nat) (weight : Nat → ℝ) :
    (∑ channelIndex : Fin count,
      getAtOrZero input ((start + channelIndex.val) :: indices) *
        weight (start + channelIndex.val)) =
      ∑ c : Shape.Coord (inC :: s), input c *
        (if start ≤ c.1.val ∧ c.1.val < start + count then
          if indices = Shape.Coord.toList s c.2 then weight c.1.val else 0
        else 0) := by
  simp_rw [getAtOrZero_eq_sum_indicator (inC :: s) input, Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  rintro ⟨head, tail⟩ _
  calc
    _ = ∑ channelIndex : Fin count, input (head, tail) *
        (if start + channelIndex.val = head.val then
          if indices = Shape.Coord.toList s tail then weight head.val else 0
        else 0) := by
      apply Finset.sum_congr rfl
      intro channelIndex _
      by_cases hChannel : start + channelIndex.val = head.val
      · simp [Shape.Coord.toList, hChannel]
      · simp [Shape.Coord.toList, hChannel]
    _ = input (head, tail) *
        (∑ channelIndex : Fin count, if start + channelIndex.val = head.val then
          (if indices = Shape.Coord.toList s tail then weight head.val else 0)
        else 0) := (Finset.mul_sum _ _ _).symm
    _ = _ := by rw [sum_channel_indicator]

private theorem foldlIndices_filter {α : Type} [AddCommMonoid α] (s : Shape) (init : α)
    (p : List Nat → Prop) [DecidablePred p] (weight : List Nat → α) :
    foldlIndices s init
        (fun acc indices => if p indices then acc + weight indices else acc) =
      init + ∑ k : s.Coord, if p (Shape.Coord.toList s k) then
        weight (Shape.Coord.toList s k) else 0 := by
  simpa only [add_ite, add_zero] using
    foldlIndices_add s init (fun indices => if p indices then weight indices else 0)

end

/-- In an additive commutative monoid, the weight read under positive dilation and the sum under
zero dilation are both the sum of the weights of the kernel coordinates that reach the input
position. -/
theorem weightCoefficient_eq_sum {α : Type} [AddCommMonoid α]
    (kernel outIdx inputIdx stride dilation padding : List Nat) (weight : List Nat → α) :
    weightCoefficient kernel outIdx inputIdx stride dilation padding weight =
      ∑ k : Shape.Coord kernel,
        if dilatedInputIndex? outIdx (Shape.Coord.toList _ k) stride dilation padding =
            some inputIdx then
          weight (Shape.Coord.toList _ k)
        else 0 := by
  unfold weightCoefficient
  split
  · rename_i hdil
    have hpos : ∀ d ∈ dilation, 0 < d := by simpa using List.all_eq_true.mp hdil
    dsimp only
    cases hfind : (List.finRange (Shape.size kernel)).find? (fun k =>
        decide (dilatedInputIndex? outIdx
          (Shape.Coord.toList _ (Coord.unlinearize k)) stride dilation padding =
            some inputIdx)) with
    | none =>
        simp only
        symm
        apply Finset.sum_eq_zero
        intro k _
        have hn := List.find?_eq_none.mp hfind (Coord.linearize k) (List.mem_finRange _)
        have hne : dilatedInputIndex? outIdx (Shape.Coord.toList _ k) stride dilation padding ≠
            some inputIdx := by simpa using hn
        simp [hne]
    | some found =>
        simp only
        have hfound : dilatedInputIndex? outIdx
            (Shape.Coord.toList _ (Coord.unlinearize found)) stride dilation padding =
              some inputIdx := by
          simpa using List.find?_some hfind
        symm
        rw [Finset.sum_eq_single (Coord.unlinearize found)]
        · simp [hfound]
        · intro k _ hk
          have hne : dilatedInputIndex? outIdx (Shape.Coord.toList _ k) stride dilation padding ≠
              some inputIdx := by
            intro h
            apply hk
            have := congrArg (Shape.Coord.ofList? kernel)
              (dilatedInputIndex?_kernel_inj hpos h hfound)
            simpa only [Shape.Coord.ofList?_toList, Option.some.injEq] using this
          simp [hne]
        · simp
  · simpa using foldlIndices_filter kernel 0
      (fun k => dilatedInputIndex? outIdx k stride dilation padding = some inputIdx) weight

/-- For positive dilation, selecting a stored coefficient commutes with any scalar map that
preserves zero. -/
theorem weightCoefficient_map {α β : Type} [Zero α] [Add α] [Zero β] [Add β] (f : α → β)
    (hf : f 0 = 0) (kernel outIdx inputIdx stride dilation padding : List Nat)
    (weight : List Nat → α) (hdil : ∀ d ∈ dilation, 0 < d) :
    weightCoefficient kernel outIdx inputIdx stride dilation padding (fun k => f (weight k)) =
      f (weightCoefficient kernel outIdx inputIdx stride dilation padding weight) := by
  have hpos : dilation.all (fun d => decide (0 < d)) = true := by
    simpa using hdil
  simp only [weightCoefficient, hpos, ↓reduceIte]
  split <;> simp [hf]

/-- The convolution matrix applied to the flattened input, plus the broadcast bias, is the
flattened convolution `Conv.forwardWith` with left-fold entries, over real tensors. The
statement covers grouped channels, dilation, asymmetric zero padding and a batch axis of any
extent, and at a valid geometry it is `Conv.forward` (`Conv.forward_eq_forwardWith`). It is an
equality of the total mathematical definitions, with no hypothesis on the configuration, which
graph execution validates separately. It makes no floating-point reduction-order claim. -/
theorem contract_linearMatrix_add_flatBiasBroadcast_eq_reshape_forwardWith {N d inC outC : Nat}
    {kernel stride dilation inSpatial : Tensor Nat [d]}
    (paddingBefore paddingAfter : Tensor Nat [d])
    (h : kernel.toArray.toList.length = inSpatial.toArray.toList.length) (groups : Nat)
    (K : Tensor ℝ (outC :: inC / groups :: kernel.toArray.toList)) (bias : Tensor ℝ [outC])
    (x : Tensor ℝ (N :: inC :: inSpatial.toArray.toList)) :
    Tensor.contract
        (linearMatrix (N := N) (stride := stride) (dilation := dilation) paddingBefore
          paddingAfter groups K)
        (Tensor.reshape x [_] (Shape.size_vector _).symm) _ _
        [Shape.size (N :: outC :: (outSpatialDilated inSpatial kernel stride dilation
          paddingBefore paddingAfter).toArray.toList)] .matvec +
      flatBiasBroadcast bias =
    Tensor.reshape
      (Conv.forwardWith (stride := stride) (dilation := dilation) paddingBefore paddingAfter h
        groups ConvSchedule.leftFold.entry K bias x) [_] (Shape.size_vector _).symm := by
  apply Tensor.ext_vector
  intro row
  obtain ⟨⟨n, oc, o⟩, rfl⟩ : ∃ c, Coord.linearize c = row :=
    ⟨Coord.unlinearize row, Coord.linearize_unlinearize row⟩
  simp only [getScalar_add, Tensor.getScalar_reshape_linearize]
  rw [Conv.forwardWith_apply]
  erw [getScalar_contract_matvec_reshape_eq_sum]
  congr 1
  · simp_rw [foldlIndices_add]
    rw [TorchLean.List.finRange_foldl_add_eq_add_sum, zero_add, Finset.sum_comm,
      Fintype.sum_prod_type]
    simp only [linearMatrix, get2_eq_apply, get_ofCoordFn, Coord.unlinearize_linearize]
    rw [Finset.sum_eq_single n]
    rotate_left
    · intro b _ hb
      apply Finset.sum_eq_zero
      intro c _
      rw [ite_eq_right (fun hc => hb hc.1.symm), zero_mul]
    · simp
    simp only [eq_self, true_and, weightCoefficient_eq_sum, Finset.ite_sum_zero, Finset.sum_mul]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro k _
    cases hD : dilatedInputIndex? (Shape.Coord.toList _ o) (Shape.Coord.toList _ k)
        stride.toArray.toList dilation.toArray.toList paddingBefore.toArray.toList with
    | none => simp
    | some indices =>
        have hsum := channel_lookup_sum inSpatial.toArray.toList (x.unstack n) (inC / groups)
          (oc.val / (outC / groups) * (inC / groups)) indices fun channel =>
            getAtOrZero K (oc.val :: (channel - oc.val / (outC / groups) * (inC / groups)) ::
              Shape.Coord.toList _ k)
        simp only [Nat.add_sub_cancel_left] at hsum
        simp only
        rw [hsum]
        apply Finset.sum_congr rfl
        intro c _
        rw [Tensor.unstack_apply, mul_comm]
        simp only [Option.some.injEq]
  · simp only [flatBiasBroadcast, getScalar_eq_apply, get_ofCoordFn, Coord.unlinearize_linearize]
    rw [getAtOrZero_cons_val, getAtOrZero_scalar_nil]
    exact (Tensor.unstack_apply bias oc PUnit.unit).symm

/-- Over any leading shape, the block-diagonal matrix with the convolution matrix in every block,
applied to the flattened input, plus the broadcast bias tiled over the leading shape, is the
flattened convolution of every slice over the leading shape, `Conv.forwardWith` with the entry of
the left fold under `Tensor.mapLeading`, over real tensors. Without leading axes the
block-diagonal matrix and the tiled bias are the convolution matrix and the broadcast bias
(`Tensor.blockDiag_scalar`, `Tensor.tile_scalar`), and the statement is
`contract_linearMatrix_add_flatBiasBroadcast_eq_reshape_forwardWith`, from which it follows by
`Tensor.contract_blockDiag_add_tile_eq_reshape_mapLeading`. It makes no floating-point
reduction-order claim. -/
theorem contract_blockDiag_linearMatrix_add_tile_flatBiasBroadcast_eq_reshape_mapLeading_forwardWith
    {N d inC outC : Nat} {kernel stride dilation inSpatial : Tensor Nat [d]}
    (paddingBefore paddingAfter : Tensor Nat [d])
    (h : kernel.toArray.toList.length = inSpatial.toArray.toList.length) (groups : Nat)
    (K : Tensor ℝ (outC :: inC / groups :: kernel.toArray.toList)) (bias : Tensor ℝ [outC])
    (leading : Shape) (x : Tensor ℝ (leading ++ (N :: inC :: inSpatial.toArray.toList))) :
    Tensor.contract
        (Tensor.blockDiag leading fun _ =>
          linearMatrix (N := N) (stride := stride) (dilation := dilation) paddingBefore
            paddingAfter groups K)
        (Tensor.reshape x [_] (Shape.size_vector _).symm) _ _
        [Shape.size (leading ++ (N :: outC :: (outSpatialDilated inSpatial kernel stride dilation
          paddingBefore paddingAfter).toArray.toList))] .matvec +
      Tensor.tile leading (flatBiasBroadcast (N := N) bias) =
    Tensor.reshape
      (Tensor.mapLeading leading
        (Conv.forwardWith (stride := stride) (dilation := dilation) paddingBefore paddingAfter h
          groups ConvSchedule.leftFold.entry K bias) x) [_] (Shape.size_vector _).symm :=
  Tensor.contract_blockDiag_add_tile_eq_reshape_mapLeading leading _ _ _
    (contract_linearMatrix_add_flatBiasBroadcast_eq_reshape_forwardWith paddingBefore paddingAfter
      h groups K bias) x

end TorchLean.Conv
