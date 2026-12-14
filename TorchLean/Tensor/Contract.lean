/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.LinearAlgebra.Identity
public import TorchLean.Tensor.Reduce.Backward
public import TorchLean.Tensor.Sequence

/-!
# Contraction over paired axes

`contract x y dims batchDims out h` multiplies `x` and `y` entrywise along the paired axes `dims`
and sums the products, at any rank. Each output entry is one left fold from zero over the
coordinates of the contracted axes, in row-major order with the first pair outermost, and each
step adds `x _ * y _`. The batch pairs `batchDims` index both operands at once. The output shape
`out` is an argument, with the proof `out = Shape.contract s t dims batchDims` that `tensor_shape`
gives by default, so a caller with literal shapes gets a tensor of the shape it spells. The last
argument is a reduction order (`ReduceOrder`), the left fold by default; another order adds the
products of each entry with that order's tree, as do `matmul`, `matmulCommonBatch` and
`batchMatmul`, which take it too.

* `Shape.ContractValid` states that the pairs name each axis of an operand at most once and that
  paired axes have equal extents. Its proofs `.matvec`, `.vecmat` and `.matmul` select the matrix
  products, which contract the axis pairs `Shape.matvecDims`, `Shape.vecmatDims` and
  `Shape.matmulDims` with the batch list `Shape.noBatch`. The axis lists are definitions, so `simp`
  leaves them intact and the read lemmas keep matching.
* `Shape.contract` is the computed output shape: the batch axes, then the other axes of `x`, then
  those of `y`.
* `Shape.contractLeft` and `Shape.ContractValid.contractRight` are the coordinates read in `x`
  and `y`.
* `contract_apply` reads an output entry of the left fold as its loop. `contract_matvec_apply`,
  `contract_vecmat_apply` and `contract_matmul_apply` read the matrix products as their loops over
  the shared axis.
* `matmul` is the matrix product of `torch.matmul` at every layout `Shape.MatmulLayout`: two
  matrices, a matrix and a vector, two vectors, and batches of matrices whose prefixes are equal
  or broadcast. `Shape.matmulLeft`, `Shape.matmulRight` and `Shape.matmulOut` are the operand and
  result shapes of a layout, whose vector operands are one-row or one-column matrices. The
  products of a layout are `matmulCommonBatch`, one batch axis at a time, and `batchMatmul`,
  which broadcasts both prefixes first. `unstack_batchMatmul` reads one slice of a batched product
  whose right operand has no batch prefix as the product of the left operand's slice with it.
* `contractBackwardLeft` and `contractBackwardRight` are the pullbacks of `contract` to each
  operand: an entry is one left fold from zero over the other operand's other axes in row-major
  order, at the output coordinates `Shape.contractOutputLeft` and
  `Shape.ContractValid.contractOutputRight`. `Shape.Coord.restrict` reads the indices of a
  coordinate along a list of axes.

We wrote `contract` by hand from the index form of a contraction, the sum that `torch.tensordot`
(PyTorch 2.8 docs) computes, with the other axes of `x` before those of `y`. The batch axes come
first, as in the batched `torch.matmul`. Each product is rounded before its add. On our machine
(MKL, AVX-512) torch 2.8.0's CPU `matmul` rounds once per multiply-add: for 200 random pairs of
binary32 vectors of length 2 its dot equals a fused left fold every time, and ours in 150 of them.
At `[[-0]] @ [[1]]` both give `+0`, since our fold starts from `+0`.
-/

@[expose] public section

open TorchLean.Shape (rank rank_eq_length size size_append)

namespace TorchLean.Shape

/-- Valid axis pairs for `contract x y dims batchDims`: the contracted and batch axes of each
operand are distinct, and paired axes have equal extents. -/
structure ContractValid (s t : Shape) (dims batchDims : List (Fin s.rank × Fin t.rank)) :
    Prop where
  /-- The batch and contracted axes of the left operand are distinct. -/
  nodup_left : ((batchDims ++ dims).map Prod.fst).Nodup
  /-- The batch and contracted axes of the right operand are distinct. -/
  nodup_right : ((batchDims ++ dims).map Prod.snd).Nodup
  /-- Paired axes have equal extents. -/
  extent_eq : ∀ p ∈ batchDims ++ dims, s.extent p.1 = t.extent p.2

/-- The output shape of `contract`: the batch axes, then the other axes of `s`, then the other
axes of `t`, each in their order. -/
def contract (s t : Shape) (dims batchDims : List (Fin s.rank × Fin t.rank)) : Shape :=
  (batchDims.map Prod.fst).map s.extent ++ s.eraseAxes ((batchDims ++ dims).map Prod.fst) ++
    t.eraseAxes ((batchDims ++ dims).map Prod.snd)

/-- The index along an axis of `t` paired with a listed axis of `s` is below its extent. -/
theorem Coord.index_idxOf_snd_lt {s t : Shape} {l : List (Fin s.rank × Fin t.rank)}
    (r : Coord ((l.map Prod.fst).map s.extent)) (he : ∀ p ∈ l, s.extent p.1 = t.extent p.2)
    {b : Fin t.rank} (hb : b ∈ l.map Prod.snd) :
    Coord.index r ((l.map Prod.snd).idxOf b) < t.extent b := by
  have hk : (l.map Prod.snd).idxOf b < (l.map Prod.snd).length :=
    List.idxOf_lt_length_iff.mpr hb
  have hkl : (l.map Prod.snd).idxOf b < l.length := by simpa using hk
  have hr : (l.map Prod.snd).idxOf b < Shape.rank ((l.map Prod.fst).map s.extent) := by
    simpa [Shape.rank_eq_length] using hk
  have hlt := Coord.index_lt r hr
  have hb' : (l[(l.map Prod.snd).idxOf b]'hkl).2 = b := by
    have := List.getElem_idxOf hk
    rw [List.getElem_map] at this
    exact this
  have he' : extent ((l.map Prod.fst).map s.extent) ⟨_, hr⟩ = t.extent b := by
    have h₁ := he _ (List.getElem_mem hkl)
    rw [hb'] at h₁
    simp only [extent, List.getElem_map] at h₁ ⊢
    exact h₁
  exact lt_of_lt_of_eq hlt he'

/-- The coordinate of `s` read by `contract` at the output coordinate `o` and the contracted
coordinate `r`: the indices of `r` along the contracted axes, of the batch part of `o` along the
batch axes, and of the part of `o` for `s` along the other axes. -/
def contractLeft (s t : Shape) (dims batchDims : List (Fin s.rank × Fin t.rank))
    (o : (s.contract t dims batchDims).Coord) (r : Coord ((dims.map Prod.fst).map s.extent)) :
    s.Coord :=
  let parts := Coord.appendEquiv
    ((batchDims.map Prod.fst).map s.extent ++ s.eraseAxes ((batchDims ++ dims).map Prod.fst))
    (t.eraseAxes ((batchDims ++ dims).map Prod.snd)) o
  let lead := Coord.appendEquiv ((batchDims.map Prod.fst).map s.extent)
    (s.eraseAxes ((batchDims ++ dims).map Prod.fst)) parts.1
  Coord.ofFun fun a =>
    if ha : a ∈ dims.map Prod.fst then
      ⟨Coord.index r ((dims.map Prod.fst).idxOf a), Coord.index_idxOf_lt r ha⟩
    else if hb : a ∈ batchDims.map Prod.fst then
      ⟨Coord.index lead.1 ((batchDims.map Prod.fst).idxOf a), Coord.index_idxOf_lt lead.1 hb⟩
    else
      ⟨Coord.index lead.2 ((s.otherAxes ((batchDims ++ dims).map Prod.fst)).idxOf a),
        Coord.index_idxOf_lt (l := s.otherAxes ((batchDims ++ dims).map Prod.fst)) lead.2
          (mem_otherAxes.mpr (by
            simp only [List.map_append, List.mem_append, not_or]
            exact ⟨hb, ha⟩))⟩

/-- The coordinate of `t` read by `contract` at the output coordinate `o` and the contracted
coordinate `r`: the indices of `r` along the paired axes, of the batch part of `o` along the batch
axes, and of the part of `o` for `t` along the other axes. -/
def ContractValid.contractRight {s t : Shape} {dims batchDims : List (Fin s.rank × Fin t.rank)}
    (h : ContractValid s t dims batchDims) (o : (s.contract t dims batchDims).Coord)
    (r : Coord ((dims.map Prod.fst).map s.extent)) : t.Coord :=
  let parts := Coord.appendEquiv
    ((batchDims.map Prod.fst).map s.extent ++ s.eraseAxes ((batchDims ++ dims).map Prod.fst))
    (t.eraseAxes ((batchDims ++ dims).map Prod.snd)) o
  let lead := Coord.appendEquiv ((batchDims.map Prod.fst).map s.extent)
    (s.eraseAxes ((batchDims ++ dims).map Prod.fst)) parts.1
  Coord.ofFun fun b =>
    if hb : b ∈ dims.map Prod.snd then
      ⟨Coord.index r ((dims.map Prod.snd).idxOf b),
        Coord.index_idxOf_snd_lt r (fun p hp => h.extent_eq p (List.mem_append_right _ hp)) hb⟩
    else if hc : b ∈ batchDims.map Prod.snd then
      ⟨Coord.index lead.1 ((batchDims.map Prod.snd).idxOf b),
        Coord.index_idxOf_snd_lt lead.1 (fun p hp => h.extent_eq p (List.mem_append_left _ hp))
          hc⟩
    else
      ⟨Coord.index parts.2 ((t.otherAxes ((batchDims ++ dims).map Prod.snd)).idxOf b),
        Coord.index_idxOf_lt (l := t.otherAxes ((batchDims ++ dims).map Prod.snd)) parts.2
          (mem_otherAxes.mpr (by
            simp only [List.map_append, List.mem_append, not_or]
            exact ⟨hc, hb⟩))⟩

/-- The indices of `c` along the axes `l`, in the order of `l`. -/
def Coord.restrict {s : Shape} (c : s.Coord) (l : List (Fin s.rank)) : Coord (l.map s.extent) :=
  Coord.ofFun fun k =>
    ⟨(Coord.get c (l.get (k.cast (by simp [Shape.rank_eq_length])))).val, by
      have := (Coord.get c (l.get (k.cast (by simp [Shape.rank_eq_length])))).isLt
      simpa [extent] using this⟩

/-- The `k`-th index of `c.restrict l` is the index of `c` along `l[k]`. -/
@[simp] theorem Coord.index_restrict {s : Shape} (c : s.Coord) (l : List (Fin s.rank)) (k : Nat)
    (hk : k < l.length) : (c.restrict l).index k = (Coord.get c l[k]).val := by
  simp [Coord.restrict, Coord.index_ofFun, Shape.rank_eq_length, hk]

/-- The batch axes of `t` have the extents of the batch axes of `s` they are paired with. -/
theorem ContractValid.batch_extents {s t : Shape} {dims batchDims : List (Fin s.rank × Fin t.rank)}
    (h : ContractValid s t dims batchDims) :
    (batchDims.map Prod.snd).map t.extent = (batchDims.map Prod.fst).map s.extent := by
  simp only [List.map_map]
  exact List.map_congr_left fun p hp => (h.extent_eq p (List.mem_append_left _ hp)).symm

/-- The contracted axes of `t` have the extents of the axes of `s` they are paired with. -/
theorem ContractValid.dims_extents {s t : Shape} {dims batchDims : List (Fin s.rank × Fin t.rank)}
    (h : ContractValid s t dims batchDims) :
    (dims.map Prod.snd).map t.extent = (dims.map Prod.fst).map s.extent := by
  simp only [List.map_map]
  exact List.map_congr_left fun p hp => (h.extent_eq p (List.mem_append_right _ hp)).symm

/-- The coordinate of `contract x y dims batchDims` that reads `x` at `c`, at the coordinate `j` of
the other axes of `y`: the batch and other indices of `c`, then `j`. -/
def contractOutputLeft (s t : Shape) (dims batchDims : List (Fin s.rank × Fin t.rank))
    (c : s.Coord) (j : Coord (t.eraseAxes ((batchDims ++ dims).map Prod.snd))) :
    (s.contract t dims batchDims).Coord :=
  (Coord.appendEquiv
      ((batchDims.map Prod.fst).map s.extent ++ s.eraseAxes ((batchDims ++ dims).map Prod.fst))
      (t.eraseAxes ((batchDims ++ dims).map Prod.snd))).symm
    ((Coord.appendEquiv ((batchDims.map Prod.fst).map s.extent)
      (s.eraseAxes ((batchDims ++ dims).map Prod.fst))).symm
      (Coord.restrict c (batchDims.map Prod.fst),
        Coord.restrict c (s.otherAxes ((batchDims ++ dims).map Prod.fst))), j)

/-- The coordinate of `contract x y dims batchDims` that reads `y` at `r`, at the coordinate `i` of
the other axes of `x`: the batch indices of `r`, then `i`, then the other indices of `r`. -/
def ContractValid.contractOutputRight {s t : Shape}
    {dims batchDims : List (Fin s.rank × Fin t.rank)} (h : ContractValid s t dims batchDims)
    (r : t.Coord) (i : Coord (s.eraseAxes ((batchDims ++ dims).map Prod.fst))) :
    (s.contract t dims batchDims).Coord :=
  (Coord.appendEquiv
      ((batchDims.map Prod.fst).map s.extent ++ s.eraseAxes ((batchDims ++ dims).map Prod.fst))
      (t.eraseAxes ((batchDims ++ dims).map Prod.snd))).symm
    ((Coord.appendEquiv ((batchDims.map Prod.fst).map s.extent)
      (s.eraseAxes ((batchDims ++ dims).map Prod.fst))).symm
      (Coord.reindexEq h.batch_extents (Coord.restrict r (batchDims.map Prod.snd)), i),
      Coord.restrict r (t.otherAxes ((batchDims ++ dims).map Prod.snd)))

/-- The empty list of batch axis pairs of a contraction of `s` with `t`. The matrix products use it
in place of a literal `[]`, whose axis types `simp` would rewrite. -/
def noBatch (s t : Shape) : List (Fin s.rank × Fin t.rank) := []

/-- The contracted axis pair of a matrix-vector product: the columns of the matrix with the
vector. -/
def matvecDims (m n : Nat) : List (Fin (Shape.rank [m, n]) × Fin (Shape.rank [n])) :=
  [(⟨1, by simp [Shape.rank_eq_length]⟩, ⟨0, by simp [Shape.rank_eq_length]⟩)]

/-- A matrix-vector product contracts the columns of the matrix with the vector. -/
theorem ContractValid.matvec {m n :
    Nat} : ContractValid [m, n] [n] (matvecDims m n) (noBatch [m, n] [n]) where
  nodup_left := List.nodup_singleton _
  nodup_right := List.nodup_singleton _
  extent_eq := by
    intro q hq
    simp only [noBatch, matvecDims, List.nil_append, List.mem_singleton] at hq
    subst hq
    rfl

/-- The contracted axis pair of a vector-matrix product: the vector with the rows of the matrix. -/
def vecmatDims (m n : Nat) : List (Fin (Shape.rank [m]) × Fin (Shape.rank [m, n])) :=
  [(⟨0, by simp [Shape.rank_eq_length]⟩, ⟨0, by simp [Shape.rank_eq_length]⟩)]

/-- A vector-matrix product contracts the vector with the rows of the matrix. -/
theorem ContractValid.vecmat {m n :
    Nat} : ContractValid [m] [m, n] (vecmatDims m n) (noBatch [m] [m, n]) where
  nodup_left := List.nodup_singleton _
  nodup_right := List.nodup_singleton _
  extent_eq := by
    intro q hq
    simp only [noBatch, vecmatDims, List.nil_append, List.mem_singleton] at hq
    subst hq
    rfl

/-- The contracted axis pair of a matrix product: the columns of the left matrix with the rows of
the right. -/
def matmulDims (m n p : Nat) : List (Fin (Shape.rank [m, n]) × Fin (Shape.rank [n, p])) :=
  [(⟨1, by simp [Shape.rank_eq_length]⟩, ⟨0, by simp [Shape.rank_eq_length]⟩)]

/-- Matrix multiplication contracts the columns of the left matrix with the rows of the right. -/
theorem ContractValid.matmul {m n p :
    Nat} : ContractValid [m, n] [n, p] (matmulDims m n p) (noBatch [m, n] [n, p]) where
  nodup_left := List.nodup_singleton _
  nodup_right := List.nodup_singleton _
  extent_eq := by
    intro q hq
    simp only [noBatch, matmulDims, List.nil_append, List.mem_singleton] at hq
    subst hq
    rfl

/-- The left operand of a matrix product: `batch ++ [m, n]`, or `batch ++ [n]` for a vector. -/
def matmulLeft (lv : Bool) (batch : Shape) (m n : Nat) : Shape :=
  batch ++ (bif lv then [n] else [m, n])

/-- The right operand of a matrix product: `batch ++ [n, p]`, or `batch ++ [n]` for a vector. -/
def matmulRight (rv : Bool) (batch : Shape) (n p : Nat) : Shape :=
  batch ++ (bif rv then [n] else [n, p])

/-- The result of a matrix product: `batch ++ [m, p]` without the axis of a vector operand. -/
def matmulOut (lv rv : Bool) (batch : Shape) (m p : Nat) : Shape :=
  batch ++ ((bif lv then [] else [m]) ++ (bif rv then [] else [p]))

/-- A left vector has the entries of a one-row matrix. -/
theorem size_matmulLeft {lv : Bool} {m : Nat} (hl : lv = true → m = 1) (batch : Shape)
    (n : Nat) : (matmulLeft lv batch m n).size = (batch ++ [m, n]).size := by
  cases lv with
  | false => rfl
  | true =>
      rw [hl rfl, matmulLeft, Shape.size_append, Shape.size_append]
      simp

/-- A right vector has the entries of a one-column matrix. -/
theorem size_matmulRight {rv : Bool} {p : Nat} (hr : rv = true → p = 1) (batch : Shape)
    (n : Nat) : (matmulRight rv batch n p).size = (batch ++ [n, p]).size := by
  cases rv with
  | false => rfl
  | true =>
      rw [hr rfl, matmulRight, Shape.size_append, Shape.size_append]
      simp

/-- Leaving out the axis of a vector operand keeps the number of entries. -/
theorem size_matmulOut {lv rv : Bool} {m p : Nat} (hl : lv = true → m = 1)
    (hr : rv = true → p = 1) (batch : Shape) :
    (matmulOut lv rv batch m p).size = (batch ++ [m, p]).size := by
  rw [matmulOut, Shape.size_append, Shape.size_append]
  cases lv <;> cases rv <;> simp_all

/-- How the batch prefixes of the operands of a matrix product meet that of the result. -/
inductive MatmulBatch : Shape → Shape → Shape → Type
  /-- Both operands and the result have the prefix `batch`. -/
  | common (batch : Shape) : MatmulBatch batch batch batch
  /-- The left operand and the result have the prefix `batch` and the right operand is one
  matrix, which multiplies each matrix of the left. -/
  | left (batch : Shape) : MatmulBatch batch [] batch
  /-- The right operand and the result have the prefix `batch` and the left operand is one
  matrix, which multiplies each matrix of the right. -/
  | right (batch : Shape) : MatmulBatch [] batch batch
  /-- The prefixes of the operands broadcast to the prefix `batch` of the result. -/
  | broadcast {batchA batchB batch : Shape} (broadcastA : CanBroadcastTo batchA batch)
      (broadcastB : CanBroadcastTo batchB batch) : MatmulBatch batchA batchB batch

/-- The layout of a matrix product of an operand of shape `left` with one of shape `right`, as in
`torch.matmul`. Each operand is a batch of matrices or a vector, `matmulLeft lv batchA m n` and
`matmulRight rv batchB n p`: a vector on the left is a row, `m = 1`, and one on the right a column,
`p = 1`. The result `out` is `matmulOut lv rv batch m p`, without the axis of a vector, and
`batching` says how the prefixes meet.

The instances are the products of two matrices, of a matrix and a vector, of two vectors, of two
batches `batch ++ [m, n]` and `batch ++ [n, p]` with one prefix, and of a batch with a matrix or a
vector. `MatmulLayout.broadcast` is the layout of two prefixes that broadcast to a third. -/
class MatmulLayout (left right : Shape) (out : outParam Shape) where
  /-- Whether the left operand is a vector. -/
  lv : Bool
  /-- Whether the right operand is a vector. -/
  rv : Bool
  /-- The batch prefix of the left operand. -/
  batchA : Shape
  /-- The batch prefix of the right operand. -/
  batchB : Shape
  /-- The batch prefix of the result. -/
  batch : Shape
  /-- The rows of the left matrices. -/
  m : Nat
  /-- The extent of the contracted axis. -/
  n : Nat
  /-- The columns of the right matrices. -/
  p : Nat
  /-- A vector on the left is one row. -/
  m_eq_one : lv = true → m = 1
  /-- A vector on the right is one column. -/
  p_eq_one : rv = true → p = 1
  /-- How the prefixes of the operands meet that of the result. -/
  batching : MatmulBatch batchA batchB batch
  eq_matmulLeft : left = matmulLeft lv batchA m n
  eq_matmulRight : right = matmulRight rv batchB n p
  eq_matmulOut : out = matmulOut lv rv batch m p

namespace MatmulLayout

/-- An `m × n` matrix times an `n × p` matrix. -/
instance matrix {m n p : Nat} : MatmulLayout [m, n] [n, p] [m, p] :=
  ⟨false, false, [], [], [], m, n, p, nofun, nofun, .common [], rfl, rfl, rfl⟩

/-- An `m × n` matrix times a vector of length `n`. -/
instance matrixVector {m n : Nat} : MatmulLayout [m, n] [n] [m] :=
  ⟨false, true, [], [], [], m, n, 1, nofun, fun _ => rfl, .common [], rfl, rfl, rfl⟩

/-- A vector of length `n` times an `n × p` matrix. -/
instance vectorMatrix {n p : Nat} : MatmulLayout [n] [n, p] [p] :=
  ⟨true, false, [], [], [], 1, n, p, fun _ => rfl, nofun, .common [], rfl, rfl, rfl⟩

/-- Two vectors of length `n`: their product is a scalar. -/
instance vectorVector {n : Nat} : MatmulLayout [n] [n] [] :=
  ⟨true, true, [], [], [], 1, n, 1, fun _ => rfl, fun _ => rfl, .common [], rfl, rfl, rfl⟩

/-- Two batches of matrices with the prefix `batch`. -/
instance (priority := low) commonBatch {batch : Shape} {m n p : Nat} :
    MatmulLayout (batch ++ [m, n]) (batch ++ [n, p]) (batch ++ [m, p]) :=
  ⟨false, false, batch, batch, batch, m, n, p, nofun, nofun, .common batch, rfl, rfl, rfl⟩

/-- A batch of matrices times one matrix, broadcast over the batch. -/
instance (priority := low) batchMatrix {batch : Shape} {m n p : Nat} :
    MatmulLayout (batch ++ [m, n]) [n, p] (batch ++ [m, p]) :=
  ⟨false, false, batch, [], batch, m, n, p, nofun, nofun, .left batch, rfl, rfl, rfl⟩

/-- One matrix, broadcast over a batch, times a batch of matrices. -/
instance (priority := low) matrixBatch {batch : Shape} {m n p : Nat} :
    MatmulLayout [m, n] (batch ++ [n, p]) (batch ++ [m, p]) :=
  ⟨false, false, [], batch, batch, m, n, p, nofun, nofun, .right batch, rfl, rfl, rfl⟩

/-- A batch of matrices times one vector, broadcast over the batch. -/
instance (priority := low) batchVector {batch : Shape} {m n : Nat} :
    MatmulLayout (batch ++ [m, n]) [n] (batch ++ [m]) :=
  ⟨false, true, batch, [], batch, m, n, 1, nofun, fun _ => rfl, .left batch, rfl, rfl, rfl⟩

/-- One vector, broadcast over a batch, times a batch of matrices. -/
instance (priority := low) vectorBatch {batch : Shape} {n p : Nat} :
    MatmulLayout [n] (batch ++ [n, p]) (batch ++ [p]) :=
  ⟨true, false, [], batch, batch, 1, n, p, fun _ => rfl, nofun, .right batch, rfl, rfl, rfl⟩

/-- The layout of operands `matmulLeft lv batchA m n` and `matmulRight rv batchB n p` whose
prefixes broadcast to `batch`, the layout of `Op.matmul lv rv hl hr broadcastA broadcastB`. -/
@[instance_reducible] def broadcast {batchA batchB batch : Shape} {m n p : Nat} (lv rv : Bool)
    (hl : lv = true → m = 1) (hr : rv = true → p = 1) (broadcastA : CanBroadcastTo batchA batch)
    (broadcastB : CanBroadcastTo batchB batch) :
    MatmulLayout (matmulLeft lv batchA m n) (matmulRight rv batchB n p)
      (matmulOut lv rv batch m p) :=
  ⟨lv, rv, batchA, batchB, batch, m, n, p, hl, hr, .broadcast broadcastA broadcastB, rfl, rfl, rfl⟩

end MatmulLayout

end TorchLean.Shape

namespace TorchLean.Tensor

variable {α : Type} [Storage α] {s t : Shape}

/-- Contract `x` and `y` along the paired axes `dims`, with the batch pairs `batchDims`, into the
shape `out`, in the order `order`. Each output entry adds the products `x _ * y _` from zero over
the coordinates of the contracted axes, numbered in row-major order with the first pair outermost:
in the left fold, the default, one loop in that order, and in another order `order.fold`. -/
def contract [Add α] [Mul α] [Zero α] (x : Tensor α s) (y : Tensor α t)
    (dims batchDims : List (Fin s.rank × Fin t.rank)) (out : Shape)
    (h : Shape.ContractValid s t dims batchDims)
    (hout : out = s.contract t dims batchDims := by tensor_shape)
    (order : ReduceOrder := .leftFold) : Tensor α out :=
  match order with
  | .leftFold => Tensor.ofCoordFn fun o =>
    (List.finRange (Shape.size ((dims.map Prod.fst).map s.extent))).foldl
      (fun acc i =>
        acc + x (s.contractLeft t dims batchDims (Shape.Coord.reindexEq hout o)
            (Shape.Coord.unlinearize i)) *
          y (h.contractRight (Shape.Coord.reindexEq hout o) (Shape.Coord.unlinearize i)))
      0
  | order => Tensor.ofCoordFn fun o =>
    order.fold _ (· + ·) 0 fun i =>
      x (s.contractLeft t dims batchDims (Shape.Coord.reindexEq hout o)
          (Shape.Coord.unlinearize i)) *
        y (h.contractRight (Shape.Coord.reindexEq hout o) (Shape.Coord.unlinearize i))

/-- In the left fold, an entry of a contraction adds the products of the entries it pairs to zero in
row-major order of the contracted axes. -/
@[simp] theorem contract_apply [Add α] [Mul α] [Zero α] (x : Tensor α s) (y : Tensor α t)
    (dims batchDims : List (Fin s.rank × Fin t.rank)) (out : Shape)
    (h : Shape.ContractValid s t dims batchDims) (hout : out = s.contract t dims batchDims)
    (o : out.Coord) :
    (contract x y dims batchDims out h hout) o =
      (List.finRange (Shape.size ((dims.map Prod.fst).map s.extent))).foldl
        (fun acc i =>
          acc + x (s.contractLeft t dims batchDims (Shape.Coord.reindexEq hout o)
              (Shape.Coord.unlinearize i)) *
            y (h.contractRight (Shape.Coord.reindexEq hout o) (Shape.Coord.unlinearize i)))
        0 :=
  Tensor.get_ofCoordFn _ o

/-- The pullback of `contract x y dims batchDims` to `x` at `g`. The entry at `c` adds `g o * y r`
to zero over the coordinates `j` of the other axes of `y` in row-major order, where `o` is the
output coordinate `contractOutputLeft c j` and `r` is the coordinate of `y` that `contract` reads
at `o` with the contracted indices of `c`: the batch indices of `c`, the contracted indices of `c`
at the paired axes and `j` at the other axes. -/
def contractBackwardLeft [Add α] [Mul α] [Zero α] (dims batchDims : List (Fin s.rank × Fin t.rank))
    (h : Shape.ContractValid s t dims batchDims) (g : Tensor α (s.contract t dims batchDims))
    (y : Tensor α t) : Tensor α s :=
  Tensor.ofCoordFn fun c =>
    (List.finRange (Shape.size (t.eraseAxes ((batchDims ++ dims).map Prod.snd)))).foldl
      (fun acc j =>
        acc + g (Shape.contractOutputLeft s t dims batchDims c (Shape.Coord.unlinearize j)) *
          y (h.contractRight (Shape.contractOutputLeft s t dims batchDims c
            (Shape.Coord.unlinearize j)) (Shape.Coord.restrict c (dims.map Prod.fst))))
      0

/-- An entry of the pullback of `contract` to `x` is its fold over the other axes of `y`. -/
@[simp] theorem contractBackwardLeft_apply [Add α] [Mul α] [Zero α]
    (dims batchDims : List (Fin s.rank × Fin t.rank)) (h : Shape.ContractValid s t dims batchDims)
    (g : Tensor α (s.contract t dims batchDims)) (y : Tensor α t) (c : s.Coord) :
    contractBackwardLeft dims batchDims h g y c =
      (List.finRange (Shape.size (t.eraseAxes ((batchDims ++ dims).map Prod.snd)))).foldl
        (fun acc j =>
          acc + g (Shape.contractOutputLeft s t dims batchDims c (Shape.Coord.unlinearize j)) *
            y (h.contractRight (Shape.contractOutputLeft s t dims batchDims c
              (Shape.Coord.unlinearize j)) (Shape.Coord.restrict c (dims.map Prod.fst))))
        0 :=
  Tensor.get_ofCoordFn _ c

/-- The pullback of `contract x y dims batchDims` to `y` at `g`. The entry at `r` adds `x l * g o`
to zero over the coordinates `i` of the other axes of `x` in row-major order, where `o` is the
output coordinate `contractOutputRight r i` and `l` is the coordinate of `x` that `contract` reads
at `o` with the contracted indices of `r`: the batch indices of `r`, its contracted indices at the
paired axes and `i` at the other axes. -/
def contractBackwardRight [Add α] [Mul α] [Zero α] (dims batchDims : List (Fin s.rank × Fin t.rank))
    (h : Shape.ContractValid s t dims batchDims) (x : Tensor α s)
    (g : Tensor α (s.contract t dims batchDims)) : Tensor α t :=
  Tensor.ofCoordFn fun r =>
    (List.finRange (Shape.size (s.eraseAxes ((batchDims ++ dims).map Prod.fst)))).foldl
      (fun acc i =>
        acc + x (s.contractLeft t dims batchDims (h.contractOutputRight r
            (Shape.Coord.unlinearize i))
            (Shape.Coord.reindexEq h.dims_extents (Shape.Coord.restrict r (dims.map Prod.snd)))) *
          g (h.contractOutputRight r (Shape.Coord.unlinearize i)))
      0

/-- An entry of the pullback of `contract` to `y` is its fold over the other axes of `x`. -/
@[simp] theorem contractBackwardRight_apply [Add α] [Mul α] [Zero α]
    (dims batchDims : List (Fin s.rank × Fin t.rank)) (h : Shape.ContractValid s t dims batchDims)
    (x : Tensor α s) (g : Tensor α (s.contract t dims batchDims)) (r : t.Coord) :
    contractBackwardRight dims batchDims h x g r =
      (List.finRange (Shape.size (s.eraseAxes ((batchDims ++ dims).map Prod.fst)))).foldl
        (fun acc i =>
          acc + x (s.contractLeft t dims batchDims (h.contractOutputRight r
              (Shape.Coord.unlinearize i))
              (Shape.Coord.reindexEq h.dims_extents
                (Shape.Coord.restrict r (dims.map Prod.snd)))) *
            g (h.contractOutputRight r (Shape.Coord.unlinearize i)))
        0 :=
  Tensor.get_ofCoordFn _ r

/-! ## Matrix products -/

/-- An entry of a matrix-vector contraction adds `A i k * v k` to zero in increasing `k`. -/
theorem contract_matvec_apply [Add α] [Mul α] [Zero α] {m n : Nat} (A : Tensor α [m, n])
    (v : Tensor α [n]) (c : Shape.Coord [m]) :
    (contract A v _ _ [m] .matvec) c =
      (List.finRange n).foldl (fun sum k => sum + get2 A c.1 k * v.getScalar k) 0 := by
  rw [contract_apply]
  simp only [get2_eq_apply, getScalar_eq_apply]
  generalize hc' : Shape.Coord.reindexEq _ c = c'
  have hc : ∀ k, Shape.Coord.index c' k = Shape.Coord.index c k := fun k => by
    rw [← hc']
    exact Shape.Coord.index_reindexEq _ c k
  refine ((foldl_finRange_size_singleton n _ 0).trans
    (foldl_finRange_congr rfl
      (fun a (r : Shape.Coord [n]) => a + A (c.1, r.1, PUnit.unit) * v (r.1, PUnit.unit))
      (fun a r => a + A (Shape.contractLeft [m, n] [n] _ _ c' r) *
        v ((Shape.ContractValid.matvec (m := m) (n := n)).contractRight c' r)) ?_ 0)).symm
  intro a r r' hrr
  have hA : ((c.1, r.1, PUnit.unit) : Shape.Coord [m, n]) =
      Shape.contractLeft [m, n] [n] _ _ c' r' := by
    refine Shape.Coord.ext_index (s := [m, n]) ?_
    intro k hk
    match k, hk with
    | 0, _ => exact (hc 0).symm
    | 1, _ => exact hrr 0
    | k + 2, hk =>
      exact absurd hk (by
        simp only [Shape.rank_eq_length, List.length_cons, List.length_nil]
        omega)
  have hv : ((r.1, PUnit.unit) : Shape.Coord [n]) =
      (Shape.ContractValid.matvec (m := m) (n := n)).contractRight c' r' := by
    refine Shape.Coord.ext_index (s := [n]) ?_
    intro k hk
    match k, hk with
    | 0, _ => exact hrr 0
    | k + 1, hk =>
      exact absurd hk (by
        simp only [Shape.rank_eq_length, List.length_cons, List.length_nil]
        omega)
  show a + A _ * v _ = a + A _ * v _
  rw [hA, hv]

/-- An entry of a vector-matrix contraction adds `v k * A k j` to zero in increasing `k`. -/
theorem contract_vecmat_apply [Add α] [Mul α] [Zero α] {m n : Nat} (v : Tensor α [m])
    (A : Tensor α [m, n]) (c : Shape.Coord [n]) :
    (contract v A _ _ [n] .vecmat) c =
      (List.finRange m).foldl (fun sum i => sum + v.getScalar i * get2 A i c.1) 0 := by
  rw [contract_apply]
  simp only [get2_eq_apply, getScalar_eq_apply]
  generalize hc' : Shape.Coord.reindexEq _ c = c'
  have hc : ∀ k, Shape.Coord.index c' k = Shape.Coord.index c k := fun k => by
    rw [← hc']
    exact Shape.Coord.index_reindexEq _ c k
  refine ((foldl_finRange_size_singleton m _ 0).trans
    (foldl_finRange_congr rfl
      (fun a (r : Shape.Coord [m]) => a + v (r.1, PUnit.unit) * A (r.1, c.1, PUnit.unit))
      (fun a r => a + v (Shape.contractLeft [m] [m, n] _ _ c' r) *
        A ((Shape.ContractValid.vecmat (m := m) (n := n)).contractRight c' r)) ?_ 0)).symm
  intro a r r' hrr
  have hv : ((r.1, PUnit.unit) : Shape.Coord [m]) =
      Shape.contractLeft [m] [m, n] _ _ c' r' := by
    refine Shape.Coord.ext_index (s := [m]) ?_
    intro k hk
    match k, hk with
    | 0, _ => exact hrr 0
    | k + 1, hk =>
      exact absurd hk (by
        simp only [Shape.rank_eq_length, List.length_cons, List.length_nil]
        omega)
  have hA : ((r.1, c.1, PUnit.unit) : Shape.Coord [m, n]) =
      (Shape.ContractValid.vecmat (m := m) (n := n)).contractRight c' r' := by
    refine Shape.Coord.ext_index (s := [m, n]) ?_
    intro k hk
    match k, hk with
    | 0, _ => exact hrr 0
    | 1, _ => exact (hc 0).symm
    | k + 2, hk =>
      exact absurd hk (by
        simp only [Shape.rank_eq_length, List.length_cons, List.length_nil]
        omega)
  show a + v _ * A _ = a + v _ * A _
  rw [hv, hA]

/-- An entry of a matrix product adds `A i k * B k j` to zero in increasing `k`. -/
theorem contract_matmul_apply [Add α] [Mul α] [Zero α] {m n p : Nat} (A : Tensor α [m, n])
    (B : Tensor α [n, p]) (c : Shape.Coord [m, p]) :
    (contract A B _ _ [m, p] .matmul) c =
      (List.finRange n).foldl (fun sum k => sum + get2 A c.1 k * get2 B k c.2.1) 0 := by
  rw [contract_apply]
  simp only [get2_eq_apply]
  generalize hc' : Shape.Coord.reindexEq _ c = c'
  have hc : ∀ k, Shape.Coord.index c' k = Shape.Coord.index c k := fun k => by
    rw [← hc']
    exact Shape.Coord.index_reindexEq _ c k
  refine ((foldl_finRange_size_singleton n _ 0).trans
    (foldl_finRange_congr rfl
      (fun a (r : Shape.Coord [n]) => a + A (c.1, r.1, PUnit.unit) * B (r.1, c.2.1, PUnit.unit))
      (fun a r => a + A (Shape.contractLeft [m, n] [n, p] _ _ c' r) *
        B ((Shape.ContractValid.matmul (m := m) (n := n) (p := p)).contractRight c' r)) ?_ 0)).symm
  intro a r r' hrr
  have hA : ((c.1, r.1, PUnit.unit) : Shape.Coord [m, n]) =
      Shape.contractLeft [m, n] [n, p] _ _ c' r' := by
    refine Shape.Coord.ext_index (s := [m, n]) ?_
    intro k hk
    match k, hk with
    | 0, _ => exact (hc 0).symm
    | 1, _ => exact hrr 0
    | k + 2, hk =>
      exact absurd hk (by
        simp only [Shape.rank_eq_length, List.length_cons, List.length_nil]
        omega)
  have hB : ((r.1, c.2.1, PUnit.unit) : Shape.Coord [n, p]) =
      (Shape.ContractValid.matmul (m := m) (n := n) (p := p)).contractRight c' r' := by
    refine Shape.Coord.ext_index (s := [n, p]) ?_
    intro k hk
    match k, hk with
    | 0, _ => exact hrr 0
    | 1, _ => exact (hc 1).symm
    | k + 2, hk =>
      exact absurd hk (by
        simp only [Shape.rank_eq_length, List.length_cons, List.length_nil]
        omega)
  show a + A _ * B _ = a + A _ * B _
  rw [hA, hB]

/-- The `getScalar` form of `contract_matvec_apply`: entry `i` adds `A i k * v k` to zero in
increasing `k`. -/
theorem getScalar_contract_matvec [Add α] [Mul α] [Zero α] {m n : Nat}
    (A : Tensor α [m, n]) (v : Tensor α [n]) (i : Fin m) :
    (contract A v _ _ [m] .matvec).getScalar i =
      (List.finRange n).foldl (fun sum k => sum + get2 A i k * v.getScalar k) 0 := by
  rw [getScalar_eq_apply, contract_matvec_apply]

/-- The `getScalar` form of `contract_vecmat_apply`: entry `j` adds `v k * A k j` to zero in
increasing `k`. -/
theorem getScalar_contract_vecmat [Add α] [Mul α] [Zero α] {m n : Nat}
    (v : Tensor α [m]) (A : Tensor α [m, n]) (j : Fin n) :
    (contract v A _ _ [n] .vecmat).getScalar j =
      (List.finRange m).foldl (fun sum i => sum + v.getScalar i * get2 A i j) 0 := by
  rw [getScalar_eq_apply, contract_vecmat_apply]

/-- A matrix-vector contraction is the vector of its loops over the shared axis. -/
theorem contract_matvec_eq_ofFn [Add α] [Mul α] [Zero α] {m n : Nat} (A : Tensor α [m, n])
    (v : Tensor α [n]) :
    contract A v _ _ [m] .matvec =
      Tensor.ofCoordFn fun c : Shape.Coord [m] =>
        (List.finRange n).foldl (fun sum k => sum + get2 A c.1 k * v.getScalar k) 0 :=
  Tensor.ext fun c => by rw [contract_matvec_apply, Tensor.get_ofCoordFn]

/-- A vector-matrix contraction is the vector of its loops over the shared axis. -/
theorem contract_vecmat_eq_ofFn [Add α] [Mul α] [Zero α] {m n : Nat} (v : Tensor α [m])
    (A : Tensor α [m, n]) :
    contract v A _ _ [n] .vecmat =
      Tensor.ofCoordFn fun c : Shape.Coord [n] =>
        (List.finRange m).foldl (fun sum i => sum + v.getScalar i * get2 A i c.1) 0 :=
  Tensor.ext fun c => by rw [contract_vecmat_apply, Tensor.get_ofCoordFn]

/-- A matrix product is the matrix of its loops over the shared axis. -/
theorem contract_matmul_eq_ofFn [Add α] [Mul α] [Zero α] {m n p : Nat} (A : Tensor α [m, n])
    (B : Tensor α [n, p]) :
    contract A B _ _ [m, p] .matmul =
      Tensor.ofCoordFn fun c : Shape.Coord [m, p] =>
        (List.finRange n).foldl (fun sum k => sum + get2 A c.1 k * get2 B k c.2.1) 0 :=
  Tensor.ext fun c => by rw [contract_matmul_apply, Tensor.get_ofCoordFn]

/-! ## Compiled matrix products -/

section

open Shape (Coord)

/-- The entries of `contract`, one fold each: the fallback of `contractFast`. -/
def contractFold {s t : Shape} [Add α] [Mul α] [Zero α] (x : Tensor α s) (y : Tensor α t)
    (dims batchDims : List (Fin s.rank × Fin t.rank)) (out : Shape)
    (h : Shape.ContractValid s t dims batchDims)
    (hout : out = s.contract t dims batchDims) : Tensor α out :=
  Tensor.ofCoordFn fun o =>
    (List.finRange (Shape.size ((dims.map Prod.fst).map s.extent))).foldl
      (fun acc i =>
        acc + x (s.contractLeft t dims batchDims (Shape.Coord.reindexEq hout o)
            (Coord.unlinearize i)) *
          y (h.contractRight (Shape.Coord.reindexEq hout o) (Coord.unlinearize i)))
      0

/-- The matrix-vector product as its loop over the shared axis (`Fin.foldl`, which allocates no
list of indices per entry). -/
def matvecLoop [Add α] [Mul α] [Zero α] {m n : Nat} (A : Tensor α [m, n]) (v : Tensor α [n]) :
    Tensor α [m] :=
  Tensor.ofCoordFn fun c =>
    Fin.foldl n (fun sum k => sum + get2 A c.1 k * v.getScalar k) 0

/-- `matvecLoop` is the left fold over the shared axis. -/
theorem matvecLoop_eq [Add α] [Mul α] [Zero α] {m n : Nat} (A : Tensor α [m, n])
    (v : Tensor α [n]) :
    matvecLoop A v = Tensor.ofCoordFn fun c : Shape.Coord [m] =>
      (List.finRange n).foldl (fun sum k => sum + get2 A c.1 k * v.getScalar k) 0 := by
  simp only [matvecLoop, Fin.foldl_eq_finRange_foldl]

/-- The vector-matrix product as its loop over the shared axis (`Fin.foldl`). `A` is not
transposed: the product is computed once per vector, often once per row of a batch against the
same `A`, where a transpose per call would cost as much as the product. -/
def vecmatLoop [Add α] [Mul α] [Zero α] {m n : Nat} (v : Tensor α [m]) (A : Tensor α [m, n]) :
    Tensor α [n] :=
  Tensor.ofCoordFn fun c =>
    Fin.foldl m (fun sum i => sum + v.getScalar i * get2 A i c.1) 0

/-- `vecmatLoop` is the left fold over the shared axis. -/
theorem vecmatLoop_eq [Add α] [Mul α] [Zero α] {m n : Nat} (v : Tensor α [m])
    (A : Tensor α [m, n]) :
    vecmatLoop v A = Tensor.ofCoordFn fun c : Shape.Coord [n] =>
      (List.finRange m).foldl (fun sum i => sum + v.getScalar i * get2 A i c.1) 0 := by
  simp only [vecmatLoop, Fin.foldl_eq_finRange_foldl]

/-- The matrix product as its loop over the shared axis. `B` is transposed once, so each entry
reads a contiguous row of `A` and of the transpose, and `Fin.foldl` allocates no list of indices
per entry. -/
def matmulLoop [Add α] [Mul α] [Zero α] {m n p : Nat} (A : Tensor α [m, n]) (B : Tensor α [n, p]) :
    Tensor α [m, p] :=
  let Bt : Tensor α [p, n] := Tensor.ofCoordFn fun c => get2 B c.2.1 c.1
  Tensor.ofCoordFn fun c =>
    Fin.foldl n (fun sum k => sum + get2 A c.1 k * get2 Bt c.2.1 k) 0

/-- `matmulLoop` is the left fold over the shared axis. -/
theorem matmulLoop_eq [Add α] [Mul α] [Zero α] {m n p : Nat} (A : Tensor α [m, n])
    (B : Tensor α [n, p]) :
    matmulLoop A B = Tensor.ofCoordFn fun c : Shape.Coord [m, p] =>
      (List.finRange n).foldl (fun sum k => sum + get2 A c.1 k * get2 B k c.2.1) 0 := by
  simp only [matmulLoop, Fin.foldl_eq_finRange_foldl, get2_eq_apply, Tensor.get_ofCoordFn]

/-- `contract` in the left fold with the matrix-vector, vector-matrix and matrix products computed
by their loops over the shared axis, and every other contraction by `contractFold`. Each arm also
proves that it is `contract`, so `contract_eq_contractFast` needs no case split on that match. In
another order it is `contract` itself. -/
def contractFast {s t : Shape} [Add α] [Mul α] [Zero α] (x : Tensor α s) (y : Tensor α t)
    (dims batchDims : List (Fin s.rank × Fin t.rank)) (out : Shape)
    (h : Shape.ContractValid s t dims batchDims)
    (hout : out = s.contract t dims batchDims) (order : ReduceOrder := .leftFold) :
    Tensor α out :=
  match order with
  | .leftFold =>
    (match s, t, x, y, dims, batchDims, h, hout with
    | [_, n], [n'], x, y, [(⟨1, _⟩, ⟨0, _⟩)], [], h, hout =>
        ⟨castShape (matvecLoop x (castShape y (congrArg (fun k => [k])
          (h.extent_eq _ (List.mem_singleton_self _)).symm))) hout.symm, by
          obtain ⟨⟩ : n = n' := h.extent_eq _ (List.mem_singleton_self _)
          subst hout
          exact (matvecLoop_eq _ _).trans (contract_matvec_eq_ofFn x y).symm⟩
    | [m], [m', _], x, y, [(⟨0, _⟩, ⟨0, _⟩)], [], h, hout =>
        ⟨castShape (vecmatLoop (castShape x (congrArg (fun k => [k])
          (h.extent_eq _ (List.mem_singleton_self _)))) y) hout.symm, by
          obtain ⟨⟩ : m = m' := h.extent_eq _ (List.mem_singleton_self _)
          subst hout
          exact (vecmatLoop_eq _ _).trans (contract_vecmat_eq_ofFn x y).symm⟩
    | [_, n], [n', p], x, y, [(⟨1, _⟩, ⟨0, _⟩)], [], h, hout =>
        ⟨castShape (matmulLoop x (castShape y (congrArg (fun k => [k, p])
          (h.extent_eq _ (List.mem_singleton_self _)).symm))) hout.symm, by
          obtain ⟨⟩ : n = n' := h.extent_eq _ (List.mem_singleton_self _)
          subst hout
          exact (matmulLoop_eq _ _).trans (contract_matmul_eq_ofFn x y).symm⟩
    | _, _, x, y, dims, batchDims, h, hout => ⟨contractFold x y dims batchDims out h hout, rfl⟩ :
      {r : Tensor α out // r = contract x y dims batchDims out h hout}).1
  | order => contract x y dims batchDims out h hout order

end

/-- Compiled code computes `contract` with `contractFast`, which runs the matrix products in the
left fold as their loops over the shared axis. -/
@[csimp] theorem contract_eq_contractFast : @contract = @contractFast := by
  funext α _ s t _ _ _ x y dims batchDims out h hout order
  cases order
  · exact Eq.symm (Subtype.property (p := (· = contract x y dims batchDims out h hout)) _)
  all_goals rfl

end TorchLean.Tensor

namespace TorchLean.Shape
variable {α : Type} [Storage α] {s t : Shape}

/-- Concatenated shapes add their ranks. -/
theorem rank_concat (left right : Shape) :
    (left ++ right).rank = left.rank + right.rank := by
  simp only [Shape.rank_eq_length, List.length_append]

end TorchLean.Shape

namespace TorchLean.Shape.CanBroadcastTo
open TorchLean.Tensor
variable {α : Type} [Storage α] {s t : Shape}

/-- If `source` broadcasts to `target`, then `source ++ suffix` broadcasts to
`target ++ suffix`. -/
theorem concat_right {source target : Shape} (suffix : Shape)
    (broadcast : Shape.CanBroadcastTo source target) :
    Shape.CanBroadcastTo (source ++ suffix) (target ++ suffix) := by
  induction target generalizing source with
  | scalar =>
      cases source with
      | scalar => exact Shape.CanBroadcastTo.refl suffix
      | dim _ _ => exact absurd broadcast Shape.not_canBroadcastTo_dim_scalar
  | dim n target ih =>
      cases source with
      | scalar => exact (ih (Shape.canBroadcastTo_scalar_dim.mp broadcast)).expand_dims
      | dim m source =>
          by_cases hRank : source.rank = target.rank
          · obtain ⟨hHead, hTail⟩ := (Shape.canBroadcastTo_dim_dim_of_rank_eq hRank).mp broadcast
            exact (Shape.canBroadcastTo_dim_dim_of_rank_eq
              (by simp only [List.append_eq, Shape.rank_concat, hRank])).mpr ⟨hHead, ih hTail⟩
          · exact (ih ((Shape.canBroadcastTo_dim_dim_of_rank_ne hRank).mp broadcast)).expand_dims

end TorchLean.Shape.CanBroadcastTo

namespace TorchLean.Shape
variable {α : Type} [Storage α] {s t : Shape}

/-- A batch prefix followed by a matrix has the size of the flattened batch matrix. -/
theorem size_concat_matrix (batch : Shape) (m n : Nat) :
    (batch ++ [m, n]).size = Shape.size [batch.size, m, n] := by
  simp [Shape.size_append]

end TorchLean.Shape

namespace TorchLean.Tensor
variable {α : Type} [Storage α] {s t : Shape}

/-- Multiply the matrices of `A` and `B` at each coordinate of their shared batch prefix, one outer
batch axis at a time, each product in the order `order`. -/
def matmulCommonBatch {α : Type} [TorchLean.Storage α]
    [Add α] [Mul α] [Zero α]
    {batch : Shape} {m n p : Nat}
    (A : Tensor α (batch ++ [m, n])) (B : Tensor α (batch ++ [n, p]))
    (order : ReduceOrder := .leftFold) :
    Tensor α (batch ++ [m, p]) :=
  match batch with
  | .scalar => contract (A : Tensor α [m, n]) (B : Tensor α [n, p]) _ _ [m, p] .matmul
      (order := order)
  | .dim _ _ =>
      Tensor.stackLeading fun index =>
        matmulCommonBatch
          (Tensor.unstack A index) (Tensor.unstack B index) order

/-- Batched matmul over an outer axis is the batched matmul of each pair of slices, in every
order. -/
@[simp] theorem matmulCommonBatch_stackLeading {α : Type}
    [TorchLean.Storage α]
    [Add α] [Mul α] [Zero α]
    {count m n p : Nat} {rest : Shape}
    (left : Fin count → Tensor α (rest ++ [m, n]))
    (right : Fin count → Tensor α (rest ++ [n, p])) (order : ReduceOrder := .leftFold) :
    matmulCommonBatch (batch := .dim count rest) (.stackLeading left) (.stackLeading right) order =
      .stackLeading (fun index => matmulCommonBatch (left index) (right index) order) := by
  simp [matmulCommonBatch]

section
open TorchLean.Shape

/-- An entry of a batched matrix product, at batch coordinate `b` and matrix coordinate `(i, j)`,
adds `left b i k * right b k j` to zero in increasing `k`. -/
theorem matmulCommonBatch_apply {α : Type} [Storage α] [Add α]
    [Mul α] [Zero α]
    {batch : Shape} {m n p : Nat}
    (left : Tensor α (batch ++ [m, n]))
    (right : Tensor α (batch ++ [n, p]))
    (coordinate : (batch ++ [m, p]).Coord) :
    (matmulCommonBatch left right) coordinate =
      let split := Coord.appendEquiv batch [m, p]
        coordinate
      (List.finRange n).foldl
        (fun total k => total +
          left ((Coord.appendEquiv batch [m, n]).symm
              (split.1, split.2.1, k, PUnit.unit)) *
          right ((Coord.appendEquiv batch [n, p]).symm
              (split.1, k, split.2.2.1, PUnit.unit))) 0 := by
  -- A cast along `count :: source = count :: target` keeps the outer index and casts the tail.
  have cast_cons {source target : Shape} {count : Nat}
      (equal : source = target) (index : Coord (count :: source)) :
      cast (congrArg Coord (congrArg (List.cons count) equal)) index =
        (index.1, cast (congrArg Coord equal) index.2) := by
    cases equal
    rfl
  induction batch with
  | scalar =>
      change (contract (left : Tensor α [m, n]) (right : Tensor α [n, p]) _ _ [m, p] .matmul)
        coordinate = _
      rw [contract_matmul_apply]
      simp only [get2_eq_apply]
      rfl
  | dim count batch ih =>
      change (Tensor.stackLeading fun outer =>
        matmulCommonBatch (Tensor.unstack left outer)
          (Tensor.unstack right outer)) coordinate = _
      rw [Tensor.stackLeading_apply, ih]
      simp only [Tensor.unstack_apply]
      rfl

end

/-- Batched matrix product with broadcast batch prefixes.

`A` has shape `batchA ++ [m, n]` and `B` has shape `batchB ++ [n, p]`. Both are broadcast to the
batch prefix `batch` by the proofs `broadcastA` and `broadcastB`. The result has shape
`batch ++ [m, p]` and holds the product of their matrices at each batch coordinate, its sums in
the order `order`. -/
def batchMatmul {α : Type} [TorchLean.Storage α]
    [Add α] [Mul α] [Zero α]
    {batchA batchB batch : Shape} {m n p : Nat}
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch)
    (A : Tensor α (batchA ++ [m, n])) (B : Tensor α (batchB ++ [n, p]))
    (order : ReduceOrder := .leftFold) :
    Tensor α (batch ++ [m, p]) :=
  have hA := Shape.CanBroadcastTo.concat_right [m, n] broadcastA
  let commonA := Tensor.broadcast A _ hA.dims hA.broadcastDims
  have hB := Shape.CanBroadcastTo.concat_right [n, p] broadcastB
  let commonB := Tensor.broadcast B _ hB.dims hB.broadcastDims
  matmulCommonBatch commonA commonB order

/-- The pullback of `batchMatmul` at `dC`. With `A'` and `B'` the operands broadcast to the
prefix `batch`, it returns the batched products `dC * B'ᵀ` and `A'ᵀ * dC`, each summed over the
broadcast axes back to the shape of its operand. -/
def batchMatmulBackward {α : Type} [TorchLean.Storage α]
    [Add α] [Mul α] [Zero α]
    {batchA batchB batch : Shape} {m n p : Nat}
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch)
    (A : Tensor α (batchA ++ [m, n])) (B : Tensor α (batchB ++ [n, p]))
    (dC : Tensor α (batch ++ [m, p])) :
    Tensor α (batchA ++ [m, n]) × Tensor α (batchB ++ [n, p]) :=
  have hA := Shape.CanBroadcastTo.concat_right [m, n] broadcastA
  let commonA := Tensor.broadcast A _ hA.dims hA.broadcastDims
  have hB := Shape.CanBroadcastTo.concat_right [n, p] broadcastB
  let commonB := Tensor.broadcast B _ hB.dims hB.broadcastDims
  let commonBT : Tensor α (batch ++ [p, n]) :=
    permute commonB (Shape.adjacentSwap (batch ++ [n, p]) batch.rank) (batch ++ [p, n])
  let commonAT : Tensor α (batch ++ [n, m]) :=
    permute commonA (Shape.adjacentSwap (batch ++ [m, n]) batch.rank) (batch ++ [n, m])
  let dCommonA := matmulCommonBatch dC commonBT
  let dCommonB := matmulCommonBatch commonAT dC
  let dA := broadcastBackward hA.dims hA.broadcastDims dCommonA
  let dB := broadcastBackward hB.dims hB.broadcastDims dCommonB
  (dA, dB)

/-! ## Matrix multiplication -/

/-- The products of the matrices of `A` and `B` over prefixes that meet by `batching`, in the
order `order`: `matmulCommonBatch` at one prefix, the one matrix of an operand without a prefix
against each matrix of the other, and `batchMatmul` at broadcast prefixes. -/
def matmul.go [Add α] [Mul α] [Zero α] {batchA batchB batch : Shape} {m n p : Nat} :
    Shape.MatmulBatch batchA batchB batch → Tensor α (batchA ++ [m, n]) →
      Tensor α (batchB ++ [n, p]) → ReduceOrder → Tensor α (batch ++ [m, p])
  | .common _, A, B, order => matmulCommonBatch A B order
  | .left batch, A, B, order =>
      mapLeading batch (fun a => contract a (B : Tensor α [n, p]) _ _ [m, p] .matmul
        (order := order)) A
  | .right batch, A, B, order =>
      mapLeading batch (fun b => contract (A : Tensor α [m, n]) b _ _ [m, p] .matmul
        (order := order)) B
  | .broadcast broadcastA broadcastB, A, B, order => batchMatmul broadcastA broadcastB A B order

/--
The matrix product `torch.matmul A B` at the layout `layout` of the shapes of `A` and `B`
(`Shape.MatmulLayout`): an `m × n` matrix times an `n × p` matrix is the contraction of the columns
of `A` with the rows of `B`, a vector is a one-row matrix on the left and a one-column matrix on
the right whose axis the result leaves out, and batches of matrices multiply at each coordinate of
their prefix. The instances give the layout of matrices, vectors and batches with one prefix or
with a matrix or a vector; `Shape.MatmulLayout.broadcast` gives that of two prefixes that
broadcast to a third.

Example:
```lean
-- `[2, 3] * [3, 2]` contracts the shared `3`, and mismatched inner sizes fail to typecheck.
def left : Tensor Float [2, 3] := [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]

def right : Tensor Float [3, 2] := [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]

def product : Tensor Float [2, 2] := Tensor.matmul left right

-- A matrix times a vector is a vector, and two vectors give a scalar.
def column : Tensor Float [2] := Tensor.matmul left ([1.0, 1.0, 1.0] : Tensor Float [3])
```

Each entry adds its products from zero in the order `order`, the left fold by default. The
operands and the result are reshaped to and from the matrices of the layout without a copy.
-/
def matmul [Add α] [Mul α] [Zero α] {s t u : Shape} [layout : Shape.MatmulLayout s t u]
    (A : Tensor α s) (B : Tensor α t) (order : ReduceOrder := .leftFold) : Tensor α u :=
  reshape
    (matmul.go layout.batching
      (reshape A _ ((congrArg Shape.size layout.eq_matmulLeft).trans
        (Shape.size_matmulLeft layout.m_eq_one _ _)))
      (reshape B _ ((congrArg Shape.size layout.eq_matmulRight).trans
        (Shape.size_matmulRight layout.p_eq_one _ _)))
      order)
    u ((Shape.size_matmulOut layout.m_eq_one layout.p_eq_one _).symm.trans
      (congrArg Shape.size layout.eq_matmulOut).symm)

/-- Two matrices multiply by the contraction of the columns of `A` with the rows of `B`, in every
order. -/
theorem matmul_eq_contract [Add α] [Mul α] [Zero α] {m n p : Nat} (A : Tensor α [m, n])
    (B : Tensor α [n, p]) (order : ReduceOrder) :
    matmul A B order = contract A B _ _ [m, p] .matmul (order := order) :=
  rfl

/-- With no batch axes left, batched matmul is the product of two matrices, in every order. -/
@[simp] theorem matmulCommonBatch_scalar {α : Type}
    [TorchLean.Storage α]
    [Add α] [Mul α] [Zero α] {m n p : Nat}
    (left : Tensor α [m, n]) (right : Tensor α [n, p]) (order : ReduceOrder := .leftFold) :
    matmulCommonBatch (batch := .scalar) left right order = matmul left right order := by
  rfl

/-- An entry of the product of two matrices adds `A i k * B k j` to zero in increasing `k`. -/
theorem matmul_apply [Add α] [Mul α] [Zero α] {m n p : Nat} (A : Tensor α [m, n])
    (B : Tensor α [n, p]) (c : Shape.Coord [m, p]) :
    (matmul A B) c =
      (List.finRange n).foldl (fun sum k => sum + get2 A c.1 k * get2 B k c.2.1) 0 :=
  contract_matmul_apply A B c

/-- The `Tensor.get2` form of `matmul_apply`: entry `(i, j)` of `matmul A B` adds `A i k * B k j` to
zero in increasing `k`. -/
theorem get2_matmul [Add α] [Mul α] [Zero α] {m n p : Nat} (A : Tensor α [m, n])
    (B : Tensor α [n, p]) (i : Fin m) (j : Fin p) :
    get2 (matmul A B) i j =
      (List.finRange n).foldl (fun sum k => sum + get2 A i k * get2 B k j) 0 := by
  rw [get2_eq_apply, matmul_apply]

/-- The product of two matrices is the matrix of its loops over the shared axis. -/
theorem matmul_eq_ofFn [Add α] [Mul α] [Zero α] {m n p : Nat} (A : Tensor α [m, n])
    (B : Tensor α [n, p]) :
    matmul A B =
      Tensor.ofCoordFn fun c : Shape.Coord [m, p] =>
        (List.finRange n).foldl (fun sum k => sum + get2 A c.1 k * get2 B k c.2.1) 0 :=
  contract_matmul_eq_ofFn A B

/-- A matrix times a vector is the product with the vector as a column, read as a vector, in every
order. -/
theorem matmul_matrixVector [Add α] [Mul α] [Zero α] {m n : Nat} (A : Tensor α [m, n])
    (v : Tensor α [n]) (order : ReduceOrder) :
    matmul A v order =
      reshape (matmul A (reshape v [n, 1] (by simp)) order) [m] (by simp) :=
  rfl

/-- A vector times a matrix is the product with the vector as a row, read as a vector, in every
order. -/
theorem matmul_vectorMatrix [Add α] [Mul α] [Zero α] {n p : Nat} (v : Tensor α [n])
    (A : Tensor α [n, p]) (order : ReduceOrder) :
    matmul v A order =
      reshape (matmul (reshape v [1, n] (by simp)) A order) [p] (by simp) :=
  rfl

/-- Two vectors multiply as a row times a column, read as a scalar, in every order. -/
theorem matmul_vectorVector [Add α] [Mul α] [Zero α] {n : Nat} (v w : Tensor α [n])
    (order : ReduceOrder) :
    matmul v w order =
      reshape (matmul (reshape v [1, n] (by simp)) (reshape w [n, 1] (by simp)) order) []
        (by simp) :=
  rfl

/-- An entry of a matrix times a vector adds `A i k * v k` to zero in increasing `k`. -/
theorem matmul_matrixVector_apply [Add α] [Mul α] [Zero α] {m n : Nat} (A : Tensor α [m, n])
    (v : Tensor α [n]) (c : Shape.Coord [m]) :
    (matmul A v) c =
      (List.finRange n).foldl (fun sum k => sum + get2 A c.1 k * v.getScalar k) 0 := by
  obtain ⟨i, ⟨⟩⟩ := c
  rw [matmul_matrixVector, reshape_apply_of_val (s := [m, 1]) (t := [m]) _ _
    (i, PUnit.unit) (i, 0, PUnit.unit) rfl, matmul_apply]
  simp only [get2_eq_apply, getScalar_eq_apply]
  congr 1

/-- An entry of a vector times a matrix adds `v k * A k j` to zero in increasing `k`. -/
theorem matmul_vectorMatrix_apply [Add α] [Mul α] [Zero α] {n p : Nat} (v : Tensor α [n])
    (A : Tensor α [n, p]) (c : Shape.Coord [p]) :
    (matmul v A) c =
      (List.finRange n).foldl (fun sum k => sum + v.getScalar k * get2 A k c.1) 0 := by
  obtain ⟨j, ⟨⟩⟩ := c
  rw [matmul_vectorMatrix, reshape_apply_of_val (s := [1, p]) (t := [p]) _ _
    (j, PUnit.unit) (0, j, PUnit.unit) rfl, matmul_apply]
  simp only [get2_eq_apply, getScalar_eq_apply]
  congr 1

/-- The product of two vectors adds `v k * w k` to zero in increasing `k`. -/
theorem matmul_vectorVector_apply [Add α] [Mul α] [Zero α] {n : Nat} (v w : Tensor α [n])
    (c : Shape.Coord []) :
    (matmul v w) c =
      (List.finRange n).foldl (fun sum k => sum + v.getScalar k * w.getScalar k) 0 := by
  cases c
  rw [matmul_vectorVector, reshape_apply_of_val (s := [1, 1]) (t := []) _ _
    PUnit.unit (0, 0, PUnit.unit) rfl, matmul_apply]
  simp only [get2_eq_apply, getScalar_eq_apply]
  congr 1

/-- A matrix times a vector is their matrix-vector contraction. -/
theorem matmul_matrixVector_eq_contract [Add α] [Mul α] [Zero α] {m n : Nat}
    (A : Tensor α [m, n]) (v : Tensor α [n]) :
    matmul A v = contract A v _ _ [m] .matvec :=
  Tensor.ext fun c => by rw [matmul_matrixVector_apply, contract_matvec_apply]

/-- A vector times a matrix is their vector-matrix contraction. -/
theorem matmul_vectorMatrix_eq_contract [Add α] [Mul α] [Zero α] {n p : Nat}
    (v : Tensor α [n]) (A : Tensor α [n, p]) :
    matmul v A = contract v A _ _ [p] .vecmat :=
  Tensor.ext fun c => by rw [matmul_vectorMatrix_apply, contract_vecmat_apply]

/-- At one batch prefix, `matmul` multiplies the matrices at each coordinate of the prefix, in every
order. -/
theorem matmul_commonBatch [Add α] [Mul α] [Zero α] {batch : Shape} {m n p : Nat}
    (A : Tensor α (batch ++ [m, n])) (B : Tensor α (batch ++ [n, p]))
    (order : ReduceOrder) :
    matmul A B order = matmulCommonBatch A B order :=
  rfl

/-- A batch of matrices times one matrix multiplies each matrix of the batch by it, in every
order. -/
theorem matmul_batchMatrix [Add α] [Mul α] [Zero α] {batch : Shape} {m n p : Nat}
    (A : Tensor α (batch ++ [m, n])) (B : Tensor α [n, p]) (order : ReduceOrder) :
    matmul A B order = mapLeading batch (fun a => matmul a B order) A :=
  rfl

/-- One matrix times a batch of matrices multiplies it by each matrix of the batch, in every
order. -/
theorem matmul_matrixBatch [Add α] [Mul α] [Zero α] {batch : Shape} {m n p : Nat}
    (A : Tensor α [m, n]) (B : Tensor α (batch ++ [n, p])) (order : ReduceOrder) :
    matmul A B order = mapLeading batch (fun b => matmul A b order) B :=
  rfl

/-- At the layout `Shape.MatmulLayout.broadcast` of matrices, `matmul` broadcasts both prefixes and
multiplies, in every order. -/
theorem matmul_broadcast [Add α] [Mul α] [Zero α] {batchA batchB batch : Shape} {m n p : Nat}
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (A : Tensor α (batchA ++ [m, n]))
    (B : Tensor α (batchB ++ [n, p])) (order : ReduceOrder) :
    matmul (layout := .broadcast false false nofun nofun broadcastA broadcastB) A B order =
      batchMatmul broadcastA broadcastB A B order :=
  rfl

/-- Slice `i` of a batched product whose right operand has no batch prefix is the product of slice
`i` of the left operand with the right operand, in every order. -/
theorem unstack_batchMatmul [Add α] [Mul α] [Zero α] {b m n p : Nat}
    (hA : Shape.CanBroadcastTo [b] [b]) (hB : Shape.CanBroadcastTo [] [b])
    (A : Tensor α [b, m, n]) (B : Tensor α [n, p]) (order : ReduceOrder) (i : Fin b) :
    unstack (batchMatmul (batchA := [b]) (batchB := []) (batch := [b]) hA hB A B order) i =
      matmul (unstack A i) B order := by
  have hB' : unstack (broadcast B ([b] ++ [n, p])
      (Shape.CanBroadcastTo.concat_right [n, p] hB).dims
      (Shape.CanBroadcastTo.concat_right [n, p] hB).broadcastDims) i = B := by
    refine Tensor.ext fun c => ?_
    rw [unstack_apply]
    erw [broadcast_apply_of_extent_eq]
    · congr 1
    · intro d
      fin_cases d <;> rfl
  simp only [batchMatmul, broadcast_self, matmulCommonBatch, unstack_stackLeading, hB',
    matmul_eq_contract]

end TorchLean.Tensor
