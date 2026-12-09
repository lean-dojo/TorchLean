/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Emit.Thread
public import FloatLib.Numerics.Reduction.Blocked

/-!
# The reproducible matrix product as a kernel expression

`FloatLib.Numerics.BlockedDot.kernelEntry` is one entry of TorchLean's reproducible
matrix product: the inner dimension in blocks of 32, each block's partial sum a chain of fused
multiply-adds from zero, and the partials added left to right, from the first one or from a start
value. `entry` writes that calculation as a kernel expression for one output entry and `eval_entry`
proves that it evaluates to `kernelEntry` when its reads succeed.
Its addition order is `TorchLean.Tensor.ReduceOrder.blocked 32`: with a multiply-add that is not
fused the two are one function (`TorchLean.Tensor.ReduceOrder.fold_blocked_eq_kernelEntry`).

`source` renders it with direct reads (`Kernel.CUDA.Thread.source` of its one-store program
`Kernel.Thread.Program.ofExpr`): no read compares its address with its operand's length. `fits` is
the certificate this needs: with operands at least as long as their extents (`Operand.extent`, one
more than the largest address read), every read succeeds. The kernel checks those extents once,
before its body, and `source_denotes` proves that the emitted text writes `kernelEntry` at every
output entry. The native checks of the batched product make the shape
representable and pass that guard (`Problem.representable_batched`,
`Problem.isWithinExtents_batched`).

Entry `q` of a `[batch, m, k] × [batch, k, p]` product is row `q / p % m` and column `q % p` of
matrix `q / (m p)`. An operand is read through an affine address map (`Operand`), so transposed,
offset and batched views of stored buffers need no copy. The dimensions are literals of the
expression, so each shape has its own source.
-/

@[expose] public section

namespace TorchLean.Kernel.Matmul

open TorchLean.Kernel

open FloatLib.Numerics.BlockedDot

/-- Where an operand is stored: the entry of matrix `b` at outer coordinate `r` (the row of the
left operand, the column of the right one) and inner coordinate `t` is at
`offset + b * batch + r * outer + t * inner`. -/
structure Operand where
  /-- The address of entry `(0, 0, 0)`. -/
  offset : Nat
  /-- The address step from one matrix to the next. -/
  batch : Nat
  /-- The address step along the outer coordinate. -/
  outer : Nat
  /-- The address step along the inner coordinate. -/
  inner : Nat
  deriving Repr, DecidableEq

/-- The address of entry `(b, r, t)`. -/
def Operand.address (o : Operand) (b r t : Nat) : Nat :=
  o.offset + b * o.batch + r * o.outer + t * o.inner

/-- Where the terms of entry `(b, r, ·)` start: the address of term `0`. -/
def Operand.start (o : Operand) (b r : Nat) : Nat := o.offset + b * o.batch + r * o.outer

/-- A product of `batch` pairs of `m × k` and `k × p` matrices, read through `left` and
`right`. -/
structure Problem where
  /-- The number of products. -/
  batch : Nat
  /-- The rows of the left operand and of the output. -/
  m : Nat
  /-- The inner dimension: the terms of each output entry. -/
  k : Nat
  /-- The columns of the right operand and of the output. -/
  p : Nat
  /-- Where the left operand is stored. -/
  left : Operand
  /-- Where the right operand is stored. -/
  right : Operand
  deriving Repr, DecidableEq

/-- The `m × k` view of a left operand stored as `[m, stored]`, or as `[stored, m]` when
`transposed`, that starts at column `offset`. -/
def Operand.left (transposed : Bool) (m stored offset : Nat) : Operand :=
  if transposed then ⟨offset * m, 0, 1, m⟩ else ⟨offset, 0, stored, 1⟩

/-- The `k × p` view of a right operand stored as `[stored, p]`, or as `[p, stored]` when
`transposed`, that starts at row `offset`. -/
def Operand.right (transposed : Bool) (p stored offset : Nat) : Operand :=
  if transposed then ⟨offset, 0, stored, 1⟩ else ⟨offset * p, 0, 1, p⟩

/-- Where a left view reads: term `t` of row `i`. -/
theorem Operand.address_left (transposed : Bool) (m stored offset i t : Nat) :
    (Operand.left transposed m stored offset).address 0 i t =
      if transposed then (offset + t) * m + i else i * stored + (offset + t) := by
  cases transposed <;> simp only [Operand.left, Operand.address, Bool.false_eq_true, ↓reduceIte,
    Nat.zero_mul, Nat.add_zero, Nat.mul_one] <;> ring

/-- Where a right view reads: term `t` of column `j`. -/
theorem Operand.address_right (transposed : Bool) (p stored offset t j : Nat) :
    (Operand.right transposed p stored offset).address 0 j t =
      if transposed then j * stored + (offset + t) else (offset + t) * p + j := by
  cases transposed <;> simp only [Operand.right, Operand.address, Bool.false_eq_true, ↓reduceIte,
    Nat.zero_mul, Nat.add_zero, Nat.mul_one] <;> ring

/-- Every term of a left view lies inside its stored operand when the view's columns fit. -/
theorem Operand.address_left_lt {transposed : Bool} {m stored offset k i t : Nat} (hi : i < m)
    (ht : t < k) (hk : offset + k ≤ stored) :
    (Operand.left transposed m stored offset).address 0 i t < m * stored := by
  rw [Operand.address_left]
  have hs : offset + t + 1 ≤ stored := by omega
  cases transposed
  · simp only [Bool.false_eq_true, ↓reduceIte]
    calc i * stored + (offset + t) < i * stored + stored := by omega
      _ = (i + 1) * stored := by ring
      _ ≤ m * stored := Nat.mul_le_mul_right stored hi
  · simp only [↓reduceIte]
    calc (offset + t) * m + i < (offset + t) * m + m := by omega
      _ = (offset + t + 1) * m := by ring
      _ ≤ stored * m := Nat.mul_le_mul_right m hs
      _ = m * stored := Nat.mul_comm stored m

/-- Every term of a right view lies inside its stored operand when the view's rows fit. -/
theorem Operand.address_right_lt {transposed : Bool} {p stored offset k j t : Nat} (hj : j < p)
    (ht : t < k) (hk : offset + k ≤ stored) :
    (Operand.right transposed p stored offset).address 0 j t < stored * p := by
  rw [Operand.address_right]
  have hs : offset + t + 1 ≤ stored := by omega
  cases transposed
  · simp only [Bool.false_eq_true, ↓reduceIte]
    calc (offset + t) * p + j < (offset + t) * p + p := by omega
      _ = (offset + t + 1) * p := by ring
      _ ≤ stored * p := Nat.mul_le_mul_right p hs
  · simp only [↓reduceIte]
    calc j * stored + (offset + t) < j * stored + stored := by omega
      _ = (j + 1) * stored := by ring
      _ ≤ p * stored := Nat.mul_le_mul_right stored hj
      _ = stored * p := Nat.mul_comm p stored

/-- `batch` products of `m × n` and `n × p` matrices, the left ones stored as `[batch, m, n]`, or
`[batch, n, m]` when `transposeA`, and the right ones as `[batch, n, p]`, or `[batch, p, n]` when
`transposeB`. -/
def Problem.batched (batch m n p : Nat) (transposeA transposeB : Bool) : Problem :=
  { batch, m, k := n, p, left := { Operand.left transposeA m n 0 with batch := m * n }
    right := { Operand.right transposeB p n 0 with batch := n * p } }

/-- Every term of a batched left operand lies inside its `batch * m * n` stored entries. -/
theorem Problem.address_batched_left_lt {batch m n p b i t : Nat} {tA tB : Bool} (hb : b < batch)
    (hi : i < m) (ht : t < n) :
    (Problem.batched batch m n p tA tB).left.address b i t < batch * m * n := by
  have h := Operand.address_left_lt (transposed := tA) (stored := n) (offset := 0) hi ht
    (by omega)
  have heq : (Problem.batched batch m n p tA tB).left.address b i t =
      b * (m * n) + (Operand.left tA m n 0).address 0 i t := by
    cases tA <;> simp [Problem.batched, Operand.address, Operand.left] <;> ring
  rw [heq, Nat.mul_assoc]
  calc b * (m * n) + (Operand.left tA m n 0).address 0 i t < b * (m * n) + m * n := by omega
    _ = (b + 1) * (m * n) := by ring
    _ ≤ batch * (m * n) := Nat.mul_le_mul_right _ hb

/-- Every term of a batched right operand lies inside its `batch * n * p` stored entries. -/
theorem Problem.address_batched_right_lt {batch m n p b j t : Nat} {tA tB : Bool} (hb : b < batch)
    (hj : j < p) (ht : t < n) :
    (Problem.batched batch m n p tA tB).right.address b j t < batch * n * p := by
  have h := Operand.address_right_lt (transposed := tB) (stored := n) (offset := 0) hj ht
    (by omega)
  have heq : (Problem.batched batch m n p tA tB).right.address b j t =
      b * (n * p) + (Operand.right tB p n 0).address 0 j t := by
    cases tB <;> simp [Problem.batched, Operand.address, Operand.right] <;> ring
  rw [heq, Nat.mul_assoc]
  calc b * (n * p) + (Operand.right tB p n 0).address 0 j t < b * (n * p) + n * p := by omega
    _ = (b + 1) * (n * p) := by ring
    _ ≤ batch * (n * p) := Nat.mul_le_mul_right _ hb

/-- The matrix of output entry `q`. -/
def Problem.matrix (s : Problem) (q : Nat) : Nat := q / (s.m * s.p)

/-- The row of output entry `q`. -/
def Problem.row (s : Problem) (q : Nat) : Nat := q / s.p % s.m

/-- The column of output entry `q`. -/
def Problem.col (s : Problem) (q : Nat) : Nat := q % s.p

/-- The output index of entry `(r, c)` of matrix `b`. -/
def Problem.index (s : Problem) (b r c : Nat) : Nat := b * (s.m * s.p) + r * s.p + c

/-- A tile of output entries: `rows` rows and `cols` columns. -/
structure Tile where
  /-- Output rows per tile. -/
  rows : Nat
  /-- Output columns per tile. -/
  cols : Nat
  deriving Repr, DecidableEq

/-- Entries of a tile. -/
abbrev Tile.slots (g : Tile) : Nat := g.rows * g.cols

/-- The row of slot `σ` within its tile. -/
abbrev Tile.row (g : Tile) (σ : Fin g.slots) : Fin g.rows :=
  ⟨σ.val / g.cols, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact σ.isLt)⟩

/-- The column of slot `σ` within its tile. -/
abbrev Tile.col (g : Tile) (σ : Fin g.slots) : Fin g.cols :=
  ⟨σ.val % g.cols, Nat.mod_lt _ (Nat.pos_of_ne_zero fun h => by
    have := σ.isLt; simp [Tile.slots, h] at this)⟩

section Tiles

variable (s : Problem) (g : Tile)

/-- `g`-tiles down the rows of an output matrix. -/
def tileRows : Nat := (s.m + g.rows - 1) / g.rows

/-- `g`-tiles across the columns of an output matrix. -/
def across : Nat := (s.p + g.cols - 1) / g.cols

/-- The `g`-tiles of all output matrices, numbered matrix by matrix and, in a matrix, row by row. -/
def tiles : Nat := s.batch * (tileRows s g * across s g)

/-- The output matrix of tile `w`. -/
def tileMatrix (w : Nat) : Nat := w / (tileRows s g * across s g)

/-- The tile row of tile `w`. -/
def tileRow (w : Nat) : Nat := w / across s g % tileRows s g

/-- The tile column of tile `w`. -/
def tileCol (w : Nat) : Nat := w % across s g

end Tiles

/-- A row, or the last row for one past it, so that its reads stay inside the operand. -/
def clamp (n x : Nat) : Nat := if x < n then x else n - 1

variable {α : Type}


/-- An index literal. -/
abbrev lit {Γ : List Ty} (n : Nat) : Expr α Γ .index := .index n.toUInt64

/-- Index addition. -/
abbrev plus {Γ : List Ty} (x y : Expr α Γ .index) : Expr α Γ .index := .indexBinary .add x y

/-- Index multiplication. -/
abbrev times {Γ : List Ty} (x y : Expr α Γ .index) : Expr α Γ .index := .indexBinary .mul x y



namespace Index

variable {Γ : List Ty}

/-- `clamp`. -/
def clamp (n : Nat) (x : Expr α Γ .index) : Expr α Γ .index :=
  .cond (.indexCompare .lt x (lit n)) x (lit (n - 1))

/-- `Operand.start` of a matrix and an outer coordinate. -/
def start (o : Operand) (matrix outer : Expr α Γ .index) : Expr α Γ .index :=
  plus (plus (lit o.offset) (times matrix (lit o.batch))) (times outer (lit o.outer))

/-- `Shape.index` of a matrix, a row and a column. -/
def index (s : Problem) (matrix row col : Expr α Γ .index) : Expr α Γ .index :=
  plus (plus (times matrix (lit (s.m * s.p))) (times row (lit s.p))) col

/-- Whether a row and a column are inside an output matrix. -/
def inside (s : Problem) (row col : Expr α Γ .index) : Expr α Γ .predicate :=
  .cond (.indexCompare .lt row (lit s.m)) (.indexCompare .lt col (lit s.p)) (.predicate false)

/-- `tileMatrix` of the tile index `x`. -/
def tileMatrix (s : Problem) (g : Tile) (x : Expr α Γ .index) : Expr α Γ .index :=
  .indexBinary .div x (lit (tileRows s g * across s g))

/-- `tileRow` of the tile index `x`. -/
def tileRow (s : Problem) (g : Tile) (x : Expr α Γ .index) : Expr α Γ .index :=
  .indexBinary .mod (.indexBinary .div x (lit (across s g))) (lit (tileRows s g))

/-- `tileCol` of the tile index `x`. -/
def tileCol (s : Problem) (g : Tile) (x : Expr α Γ .index) : Expr α Γ .index :=
  .indexBinary .mod x (lit (across s g))

end Index

/-- The partial sum over the terms `[base, base + count)`: fused multiply-adds from `zero`,
reading the left operand from address `row` on and the right one from `col` on. -/
def dot {Γ : List Ty} (zero : α) (s : Problem) (row col : Var Γ .index) (base : Expr α Γ .index)
    (count : Nat) : Expr α Γ .scalar :=
  let t : Expr α (.scalar :: .index :: Γ) .index :=
    plus (base.rename fun v => .succ (.succ v)) (.var (.succ .zero))
  .fold (lit count) (.scalar zero)
    (.fma (.load 0 (plus (.var (.succ (.succ row))) (times t (lit s.left.inner))))
      (.load 1 (plus (.var (.succ (.succ col))) (times t (lit s.right.inner))))
      (.var .zero))

/-- The block partials added left to right, from input 2 at the output index when `start` is
set and from the first block's partial otherwise. The variables are the address where the column
of the right operand starts, the address where the row of the left one starts, and the output
index. -/
def blocks (zero : α) (s : Problem) (start : Bool) : Expr α [.index, .index, .index] .scalar :=
  let first := if start then 0 else 1
  let initial : Expr α [.index, .index, .index] .scalar :=
    if start then .load 2 (.var (.succ (.succ .zero)))
    else dot zero s (.succ .zero) .zero (lit 0) (min 32 s.k)
  let run : Expr α [.index, .index, .index] .scalar :=
    .fold (lit (s.k / 32 - first)) initial
      (.binary .add (.var .zero) (dot zero s (.succ (.succ (.succ .zero))) (.succ (.succ .zero))
        (times (plus (.var (.succ .zero)) (lit first)) (lit 32)) 32))
  if 0 < s.k % 32 ∧ first ≤ s.k / 32 then
    .binary .add run (dot zero s (.succ .zero) .zero (lit (s.k / 32 * 32)) (s.k % 32))
  else run

/-- Output entry `q` of the reproducible product (`kernelEntry` with blocks of 32), continuing
from input 2 when `start` is set. Inputs 0 and 1 are the left and right operands. -/
def entry (zero : α) (s : Problem) (start : Bool) : Expr α [.index] .scalar :=
  let q : Expr α [.index] .index := .var .zero
  let matrix : Expr α [.index] .index := .indexBinary .div q (lit (s.m * s.p))
  .letIn (Index.start s.left matrix (.indexBinary .mod (.indexBinary .div q (lit s.p)) (lit s.m)))
    (.letIn (Index.start s.right (matrix.rename Var.succ)
        (.indexBinary .mod (.var (.succ .zero)) (lit s.p)))
      (blocks zero s start))

/-- The entry `kernelEntry` gives output index `q` of the product, read from `load`, continuing
from input 2 when `start` is set. -/
def entryAt (arithmetic : Arithmetic α) (zero : α) (s : Problem) (start : Bool)
    (load : Nat → UInt64 → α) (q : Nat) : α :=
  kernelEntry arithmetic.fma (arithmetic.binary .add) zero
    (fun t => load 0 (s.left.address (s.matrix q) (s.row q) t).toUInt64)
    (fun t => load 1 (s.right.address (s.matrix q) (s.col q) t).toUInt64)
    32 s.k (if start then some (load 2 q.toUInt64) else none)

end TorchLean.Kernel.Matmul

namespace TorchLean.Kernel.CUDA.Format

/-- Positive zero of a native format. -/
def zero : (format : TorchLean.Kernel.CUDA.Format) → format.Value
  | .binary32 => 0
  | .binary64 => 0

end TorchLean.Kernel.CUDA.Format

namespace TorchLean.Kernel.Matmul
open TorchLean.Kernel
open FloatLib.Numerics.BlockedDot
variable {α : Type}

/-! ## How far the reads reach -/

/-- One more than the largest address an operand is read at by `batch` matrices with `outer` rows
(or columns) and `k` terms, and zero when it is not read. -/
def Operand.extent (o : Operand) (batch outer k : Nat) : Nat :=
  if batch = 0 ∨ outer = 0 ∨ k = 0 then 0 else o.address (batch - 1) (outer - 1) (k - 1) + 1

/-- Every read lies below the extent: addresses grow with each coordinate. -/
theorem Operand.address_lt_extent (o : Operand) {batch outer k b r t : Nat} (hb : b < batch)
    (hr : r < outer) (ht : t < k) : o.address b r t < o.extent batch outer k := by
  unfold extent
  simp only [show ¬(batch = 0 ∨ outer = 0 ∨ k = 0) by omega, ↓reduceIte]
  unfold address
  have h₁ := Nat.mul_le_mul_right o.batch (show b ≤ batch - 1 by omega)
  have h₂ := Nat.mul_le_mul_right o.outer (show r ≤ outer - 1 by omega)
  have h₃ := Nat.mul_le_mul_right o.inner (show t ≤ k - 1 by omega)
  omega

/-- An extent is at most any bound on the addresses read. -/
theorem Operand.extent_le (o : Operand) {batch outer k bound : Nat}
    (h : ∀ b r t, b < batch → r < outer → t < k → o.address b r t < bound) :
    o.extent batch outer k ≤ bound := by
  unfold extent
  split
  · omega
  · exact h _ _ _ (by omega) (by omega) (by omega)

/-- The number of output entries. -/
def Problem.count (s : Problem) : Nat := s.batch * s.m * s.p

/-- The left operand's extent. -/
def Problem.leftExtent (s : Problem) : Nat := s.left.extent s.batch s.m s.k

/-- The right operand's extent. -/
def Problem.rightExtent (s : Problem) : Nat := s.right.extent s.batch s.p s.k

/-- The scalars each input must hold: the operands' extents, and the output count for a start
value. -/
def Problem.need (s : Problem) (start : Bool) : Array UInt64 :=
  #[s.leftExtent.toUInt64, s.rightExtent.toUInt64] ++ if start then #[s.count.toUInt64] else #[]

/-- The output count, inner extent and both operands' extents fit the unsigned index arithmetic. -/
def Problem.Representable (s : Problem) : Prop :=
  s.count < 2 ^ 64 ∧ s.k < 2 ^ 64 ∧ s.leftExtent < 2 ^ 64 ∧ s.rightExtent < 2 ^ 64

/-- Whether a shape is representable is decidable, so `source` can pick direct reads at run time. -/
instance (s : Problem) : Decidable s.Representable :=
  inferInstanceAs (Decidable (_ ∧ _))

/-- A batched product reads inside the `batch * m * n` stored entries of its left operands. -/
theorem Problem.leftExtent_batched_le (batch m n p : Nat) (tA tB : Bool) :
    (Problem.batched batch m n p tA tB).leftExtent ≤ batch * m * n :=
  Operand.extent_le _ fun _ _ _ hb hi ht => Problem.address_batched_left_lt hb hi ht

/-- A batched product reads inside the `batch * n * p` stored entries of its right operands. -/
theorem Problem.rightExtent_batched_le (batch m n p : Nat) (tA tB : Bool) :
    (Problem.batched batch m n p tA tB).rightExtent ≤ batch * n * p :=
  Operand.extent_le _ fun _ _ _ hb hj ht => Problem.address_batched_right_lt hb hj ht

/-! ## Output entries and tiles -/

section Geometry

variable {s : Problem} {g : Tile}

/-- A clamped row of a nonempty range `[0, n)` lies inside it. -/
theorem clamp_lt {n x : Nat} (hn : 0 < n) : clamp n x < n := by
  unfold clamp
  split <;> omega

/-- Clamping leaves a row inside the range unchanged. -/
theorem clamp_of_lt {n x : Nat} (h : x < n) : clamp n x = x := by
  simp [clamp, h]

/-- Entry `(r, c)` of matrix `b` is an output entry. -/
theorem Problem.index_lt {b r c : Nat} (hb : b < s.batch) (hr : r < s.m) (hc : c < s.p) :
    s.index b r c < s.count := by
  unfold Problem.count Problem.index
  calc b * (s.m * s.p) + r * s.p + c < b * (s.m * s.p) + r * s.p + s.p := by omega
    _ = b * (s.m * s.p) + (r + 1) * s.p := by ring
    _ ≤ b * (s.m * s.p) + s.m * s.p := by
        have := Nat.mul_le_mul_right s.p (show r + 1 ≤ s.m from hr); omega
    _ = (b + 1) * (s.m * s.p) := by ring
    _ ≤ s.batch * (s.m * s.p) := Nat.mul_le_mul_right _ hb
    _ = s.batch * s.m * s.p := by ring

/-- An output index decodes to its matrix, row and column. -/
theorem Problem.matrix_row_col_index {b r c : Nat} (hr : r < s.m) (hc : c < s.p) :
    s.matrix (s.index b r c) = b ∧ s.row (s.index b r c) = r ∧ s.col (s.index b r c) = c := by
  have hp : 0 < s.p := by omega
  have hm : 0 < s.m := by omega
  have hq : s.index b r c = c + s.p * (b * s.m + r) := by unfold Problem.index; ring
  refine ⟨?_, ?_, ?_⟩
  · unfold Problem.matrix Problem.index
    rw [show b * (s.m * s.p) + r * s.p + c = (c + r * s.p) + b * (s.m * s.p) by ring,
      Nat.add_mul_div_right _ _ (Nat.mul_pos hm hp), Nat.div_eq_of_lt, Nat.zero_add]
    calc c + r * s.p < s.p + r * s.p := by omega
      _ = (r + 1) * s.p := by ring
      _ ≤ s.m * s.p := Nat.mul_le_mul_right _ hr
  · unfold Problem.row
    rw [hq, Nat.add_mul_div_left _ _ hp, Nat.div_eq_of_lt hc, Nat.zero_add,
      Nat.mul_comm b, Nat.add_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr]
  · unfold Problem.col
    rw [hq, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hc]

/-- An output entry is the index of its matrix, row and column. -/
theorem Problem.index_eq (q : Nat) : s.index (s.matrix q) (s.row q) (s.col q) = q := by
  unfold Problem.index Problem.matrix Problem.row Problem.col
  have h₁ := Nat.div_add_mod' q (s.m * s.p)
  have h₂ : q % (s.p * s.m) = q % s.p + s.p * (q / s.p % s.m) := Nat.mod_mul
  rw [Nat.mul_comm s.p s.m] at h₂
  rw [Nat.mul_comm (q / s.p % s.m)]
  omega

/-- The matrix, row and column of an output entry are in range. -/
theorem Problem.coordinates_lt {q : Nat} (hq : q < s.count) :
    0 < s.m ∧ 0 < s.p ∧ s.matrix q < s.batch ∧ s.row q < s.m ∧ s.col q < s.p := by
  have hmp : 0 < s.m * s.p := by
    unfold Problem.count at hq
    rcases Nat.eq_zero_or_pos (s.m * s.p) with h0 | h0
    · rw [Nat.mul_assoc, h0, Nat.mul_zero] at hq; omega
    · exact h0
  have hm : 0 < s.m := Nat.pos_of_mul_pos_right hmp
  have hp : 0 < s.p := Nat.pos_of_mul_pos_left hmp
  refine ⟨hm, hp, ?_, Nat.mod_lt _ hm, Nat.mod_lt _ hp⟩
  unfold Problem.matrix
  rw [Nat.div_lt_iff_lt_mul hmp]
  unfold Problem.count at hq
  rwa [Nat.mul_assoc] at hq

/-- The tile row `x / g.rows` of an output row `x < s.m` is below the number of tile rows `down s
g`, for tiles with at least one row. -/
theorem lt_tileRows {x : Nat} (hg : 0 < g.rows) (hx : x < s.m) : x / g.rows < tileRows s g := by
  unfold tileRows
  rw [show s.m + g.rows - 1 = s.m - 1 + 1 * g.rows by omega, Nat.add_mul_div_right _ _ hg]
  have := Nat.div_le_div_right (c := g.rows) (show x ≤ s.m - 1 by omega)
  omega

/-- The tile column `x / g.cols` of an output column `x < s.p` is below the number of tile columns
`across s g`, for tiles with at least one column. -/
theorem lt_across {x : Nat} (hg : 0 < g.cols) (hx : x < s.p) : x / g.cols < across s g := by
  unfold across
  rw [show s.p + g.cols - 1 = s.p - 1 + 1 * g.cols by omega, Nat.add_mul_div_right _ _ hg]
  have := Nat.div_le_div_right (c := g.cols) (show x ≤ s.p - 1 by omega)
  omega

/-- The tile rows reach fewer than `g.rows` rows past the last row of a matrix: `down s g * g.rows <
s.m + g.rows`, for tiles with at least one row. -/
theorem tileRows_mul_lt (hg : 0 < g.rows) : tileRows s g * g.rows < s.m + g.rows := by
  unfold tileRows
  have := Nat.div_mul_le_self (s.m + g.rows - 1) g.rows
  omega

/-- The tile columns reach fewer than `g.cols` columns past the last column of a matrix: `across s g
* g.cols < s.p + g.cols`, for tiles with at least one column. -/
theorem across_mul_lt (hg : 0 < g.cols) : across s g * g.cols < s.p + g.cols := by
  unfold across
  have := Nat.div_mul_le_self (s.p + g.cols - 1) g.cols
  omega

/-- A tile below the tile count has its matrix, tile row and tile column in range. -/
theorem tile_lt {w : Nat} (hw : w < tiles s g) :
    0 < tileRows s g ∧ 0 < across s g ∧ tileMatrix s g w < s.batch ∧ tileRow s g w < tileRows s g ∧
      tileCol s g w < across s g := by
  unfold tiles at hw
  have hda : 0 < tileRows s g * across s g := Nat.pos_of_ne_zero fun h => by simp [h] at hw
  have hd : 0 < tileRows s g := Nat.pos_of_mul_pos_right hda
  have ha : 0 < across s g := Nat.pos_of_mul_pos_left hda
  refine ⟨hd, ha, ?_, Nat.mod_lt _ hd, Nat.mod_lt _ ha⟩
  unfold tileMatrix
  rw [Nat.div_lt_iff_lt_mul hda]
  exact hw

/-- Output matrices with a tile have rows and columns. -/
theorem pos_of_tiles (hr : 0 < g.rows) (hc : 0 < g.cols) {w : Nat} (hw : w < tiles s g) :
    0 < s.m ∧ 0 < s.p := by
  obtain ⟨hd, ha, -, -, -⟩ := tile_lt hw
  constructor
  · unfold tileRows at hd
    rcases Nat.eq_zero_or_pos s.m with h0 | h0
    · rw [h0, Nat.zero_add, Nat.div_eq_of_lt (by omega)] at hd; omega
    · exact h0
  · unfold across at ha
    rcases Nat.eq_zero_or_pos s.p with h0 | h0
    · rw [h0, Nat.zero_add, Nat.div_eq_of_lt (by omega)] at ha; omega
    · exact h0

/-- A tile is its matrix, tile row and tile column. -/
theorem tile_eq (w : Nat) :
    w = tileMatrix s g w * (tileRows s g * across s g) + tileRow s g w * across s g +
      tileCol s g w := by
  unfold tileMatrix tileRow tileCol
  have h₁ := Nat.div_add_mod' w (tileRows s g * across s g)
  have h₂ : w % (across s g * tileRows s g) =
      w % across s g + across s g * (w / across s g % tileRows s g) :=
    Nat.mod_mul
  rw [Nat.mul_comm (across s g) (tileRows s g)] at h₂
  rw [Nat.mul_comm (w / across s g % tileRows s g)]
  omega

/-- The tile of matrix `b`, tile row `tr` and tile column `tc`: its coordinates, and below the
tile count when `b` is a matrix of the product. -/
theorem tile_of {b tr tc : Nat} (htr : tr < tileRows s g) (htc : tc < across s g) :
    tileMatrix s g (b * (tileRows s g * across s g) + tr * across s g + tc) = b ∧
      tileRow s g (b * (tileRows s g * across s g) + tr * across s g + tc) = tr ∧
      tileCol s g (b * (tileRows s g * across s g) + tr * across s g + tc) = tc ∧
      (b < s.batch → b * (tileRows s g * across s g) + tr * across s g + tc < tiles s g) := by
  have hA : 0 < across s g := by omega
  have hda : tr * across s g + tc < tileRows s g * across s g := by
    have := Nat.mul_le_mul_right (across s g) (show tr + 1 ≤ tileRows s g from htr)
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  refine ⟨?_, ?_, ?_, fun hb => ?_⟩
  · unfold tileMatrix
    rw [Nat.add_assoc, Nat.mul_comm b, Nat.mul_add_div (Nat.mul_pos (by omega) hA),
      Nat.div_eq_of_lt hda, Nat.add_zero]
  · unfold tileRow
    rw [show b * (tileRows s g * across s g) + tr * across s g + tc =
      across s g * (b * tileRows s g + tr) + tc by ring, Nat.mul_add_div hA,
      Nat.div_eq_of_lt htc, Nat.add_zero,
      show b * tileRows s g + tr = tr + b * tileRows s g by ring,
      Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt htr]
  · unfold tileCol
    rw [show b * (tileRows s g * across s g) + tr * across s g + tc =
      tc + (b * tileRows s g + tr) * across s g by ring, Nat.add_mul_mod_self_right,
      Nat.mod_eq_of_lt htc]
  · unfold tiles
    calc b * (tileRows s g * across s g) + tr * across s g + tc
        < b * (tileRows s g * across s g) + tileRows s g * across s g := by omega
      _ = (b + 1) * (tileRows s g * across s g) := by ring
      _ ≤ s.batch * (tileRows s g * across s g) := Nat.mul_le_mul_right _ hb

end Geometry

/-! ## The expression computes `kernelEntry` -/

section Proofs

variable (arithmetic : Arithmetic α) (read : Reader α)

/-- With `x` evaluating to `X`, and `X` and `n` below `2 ^ 64`, the index expression `Index.clamp n
x` evaluates to `clamp n X`, for every arithmetic and reader. -/
theorem eval_clamp {Γ : List Ty} (env : Env α Γ) (n : Nat) (x : Expr α Γ .index) (X : Nat)
    (hx : x.eval arithmetic read env = .ok X.toUInt64) (hX : X < 2 ^ 64) (hn : n < 2 ^ 64) :
    (Index.clamp n x).eval arithmetic read env = .ok (clamp n X).toUInt64 := by
  simp only [Index.clamp, Expr.eval, hx, bind, Except.bind, pure, Except.pure,
      Compare.isTrueForIndices]
  by_cases hlt : X < n
  · have : X.toUInt64 < n.toUInt64 := (Nat.toUInt64_lt_iff hX hn).mpr hlt
    simp [this, clamp, hlt]
  · have : ¬ X.toUInt64 < n.toUInt64 := fun h => hlt ((Nat.toUInt64_lt_iff hX hn).mp h)
    simp [this, clamp, hlt]

/-- With `matrix` and `outer` evaluating to `M` and `R`, the index expression `Index.start o matrix
outer` evaluates to `o.start M R`, both computed in unsigned 64-bit arithmetic, for every
arithmetic and reader. -/
theorem eval_start {Γ : List Ty} (env : Env α Γ) (o : Operand) (matrix outer : Expr α Γ .index)
    (M R : Nat) (hM : matrix.eval arithmetic read env = .ok M.toUInt64)
    (hR : outer.eval arithmetic read env = .ok R.toUInt64) :
    (Index.start o matrix outer).eval arithmetic read env = .ok (o.start M R).toUInt64 := by
  simp only [Index.start, Expr.eval, hM, hR, bind, Except.bind, pure, Except.pure, IndexOp.eval]
  simp only [Operand.start, Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul]

/-- With `matrix`, `row` and `col` evaluating to `B`, `R` and `C`, the index expression `Index.index
s matrix row col` evaluates to `s.index B R C`, both computed in unsigned 64-bit arithmetic, for
every arithmetic and reader. -/
theorem eval_index {Γ : List Ty} (env : Env α Γ) (s : Problem) (matrix row col : Expr α Γ .index)
    (B R C : Nat) (hB : matrix.eval arithmetic read env = .ok B.toUInt64)
    (hR : row.eval arithmetic read env = .ok R.toUInt64)
    (hC : col.eval arithmetic read env = .ok C.toUInt64) :
    (Index.index s matrix row col).eval arithmetic read env = .ok (s.index B R C).toUInt64 := by
  simp only [Index.index, Expr.eval, hB, hR, hC, bind, Except.bind, pure, Except.pure,
    IndexOp.eval]
  simp only [Problem.index, Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul]

/-- With `row` and `col` evaluating to `R` and `C`, and `R`, `C`, `s.m` and `s.p` below `2 ^ 64`,
the predicate `Index.inside s row col` evaluates to whether `R < s.m` and `C < s.p`, for every
arithmetic and reader. -/
theorem eval_inside {Γ : List Ty} (env : Env α Γ) (s : Problem) (row col : Expr α Γ .index)
    (R C : Nat) (hR : row.eval arithmetic read env = .ok R.toUInt64)
    (hC : col.eval arithmetic read env = .ok C.toUInt64) (hRb : R < 2 ^ 64) (hCb : C < 2 ^ 64)
    (hm : s.m < 2 ^ 64) (hp : s.p < 2 ^ 64) :
    (Index.inside s row col).eval arithmetic read env = .ok (decide (R < s.m ∧ C < s.p)) := by
  simp only [Index.inside, Expr.eval, hR, hC, bind, Except.bind, pure, Except.pure,
    Compare.isTrueForIndices, Nat.toUInt64_lt_iff hRb hm, Nat.toUInt64_lt_iff hCb hp]
  by_cases hrm : R < s.m <;> simp [hrm]

/-- With `x` evaluating to the tile `w`, and `w` and the tiles per matrix below `2 ^ 64`, the index
expression `Index.tileMatrix s g x` evaluates to `tileMatrix s g w`, for every arithmetic and
reader. -/
theorem eval_tileMatrix {Γ : List Ty} (env : Env α Γ) (s : Problem) (g : Tile)
    (x : Expr α Γ .index) (w : Nat) (hx : x.eval arithmetic read env = .ok w.toUInt64)
    (hw : w < 2 ^ 64) (hda : tileRows s g * across s g < 2 ^ 64) :
    (Index.tileMatrix s g x).eval arithmetic read env = .ok (tileMatrix s g w).toUInt64 := by
  simp only [Index.tileMatrix, Expr.eval, hx, bind, Except.bind, pure, Except.pure, IndexOp.eval]
  rw [Nat.toUInt64_div hw hda]
  rfl

/-- With `x` evaluating to the tile `w`, and `w`, `down s g` and `across s g` below `2 ^ 64`, the
index expression `Index.tileRow s g x` evaluates to `tileRow s g w`, for every arithmetic and
reader. -/
theorem eval_tileRow {Γ : List Ty} (env : Env α Γ) (s : Problem) (g : Tile)
    (x : Expr α Γ .index) (w : Nat) (hx : x.eval arithmetic read env = .ok w.toUInt64)
    (hw : w < 2 ^ 64) (hd : tileRows s g < 2 ^ 64) (ha : across s g < 2 ^ 64) :
    (Index.tileRow s g x).eval arithmetic read env = .ok (tileRow s g w).toUInt64 := by
  simp only [Index.tileRow, Expr.eval, hx, bind, Except.bind, pure, Except.pure, IndexOp.eval]
  rw [Nat.toUInt64_div hw ha, Nat.toUInt64_mod (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hw) hd]
  rfl

/-- With `x` evaluating to the tile `w`, and `w` and `across s g` below `2 ^ 64`, the index
expression `Index.tileCol s g x` evaluates to `tileCol s g w`, for every arithmetic and reader. -/
theorem eval_tileCol {Γ : List Ty} (env : Env α Γ) (s : Problem) (g : Tile)
    (x : Expr α Γ .index) (w : Nat) (hx : x.eval arithmetic read env = .ok w.toUInt64)
    (hw : w < 2 ^ 64) (ha : across s g < 2 ^ 64) :
    (Index.tileCol s g x).eval arithmetic read env = .ok (tileCol s g w).toUInt64 := by
  simp only [Index.tileCol, Expr.eval, hx, bind, Except.bind, pure, Except.pure, IndexOp.eval]
  rw [Nat.toUInt64_mod hw ha]
  rfl

end Proofs
end TorchLean.Kernel.Matmul

namespace TorchLean.Kernel
open TorchLean.Kernel

/-- A fold whose steps succeed is a left fold over its indices. -/
theorem iterate_ok {β : Type} (step : UInt64 → β → Except Error β) (f : β → Nat → β) :
    ∀ (n s : Nat) (acc : β),
      (∀ i, s ≤ i → i < s + n → ∀ acc, step i.toUInt64 acc = .ok (f acc i)) →
      iterate step n s.toUInt64 acc = .ok ((List.range' s n).foldl f acc)
  | 0, _, _, _ => rfl
  | n + 1, s, acc, h => by
      have hs : s.toUInt64 + 1 = (s + 1).toUInt64 := by
        simp only [Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_one]
      simp only [iterate, h s (Nat.le_refl s) (by omega), bind, Except.bind, hs,
        List.range'_succ, List.foldl_cons]
      exact iterate_ok step f n (s + 1) (f acc s) fun i h₁ h₂ => h i (by omega) (by omega)

end TorchLean.Kernel

namespace TorchLean.Kernel.Matmul
open TorchLean.Kernel
open FloatLib.Numerics.BlockedDot
variable {α : Type}
section Proofs
variable (arithmetic : Arithmetic α) (read : Reader α)

/-- A partial sum reads its terms in increasing order and chains their fused multiply-adds. -/
theorem eval_dot {Γ : List Ty} (zero : α) (s : Problem) (row col : Var Γ .index)
    (base : Expr α Γ .index) (count : Nat) (env : Env α Γ) (lo r c : Nat) (a b : Nat → α)
    (hbase : base.eval arithmetic read env = .ok lo.toUInt64)
    (hrow : env.get row = r.toUInt64) (hcol : env.get col = c.toUInt64) (hcount : count < 2 ^ 64)
    (ha : ∀ t, lo ≤ t → t < lo + count → read 0 (r + t * s.left.inner).toUInt64 = .ok (a t))
    (hb : ∀ t, lo ≤ t → t < lo + count → read 1 (c + t * s.right.inner).toUInt64 = .ok (b t)) :
    (dot zero s row col base count).eval arithmetic read env =
      .ok (blockDot arithmetic.fma zero a b lo (lo + count)) := by
  have hstep : ∀ i, 0 ≤ i → i < 0 + count → ∀ acc,
      (Expr.eval arithmetic read
        (Env.push (t := .scalar) acc (Env.push (t := .index) i.toUInt64 env))
        (.fma (.load 0 (plus (.var (.succ (.succ row)))
            (times (plus (base.rename fun v => .succ (.succ v)) (.var (.succ .zero)))
              (lit s.left.inner))))
          (.load 1 (plus (.var (.succ (.succ col)))
            (times (plus (base.rename fun v => .succ (.succ v)) (.var (.succ .zero)))
              (lit s.right.inner))))
          (.var .zero))) =
        .ok (arithmetic.fma (a (lo + i)) (b (lo + i)) acc) := by
    intro i _ hi acc
    have hbase' : (base.rename fun v => .succ (.succ v)).eval arithmetic read
        (Env.push (t := .scalar) acc (Env.push (t := .index) i.toUInt64 env)) =
          .ok lo.toUInt64 := by
      rw [Expr.eval_rename]
      exact hbase
    have hA : read 0 (r.toUInt64 + (lo.toUInt64 + i.toUInt64) * s.left.inner.toUInt64) =
        .ok (a (lo + i)) := by
      have := ha (lo + i) (by omega) (by omega)
      simpa only [Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul] using this
    have hB : read 1 (c.toUInt64 + (lo.toUInt64 + i.toUInt64) * s.right.inner.toUInt64) =
        .ok (b (lo + i)) := by
      have := hb (lo + i) (by omega) (by omega)
      simpa only [Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul] using this
    simp only [Expr.eval, hbase', Env.get_push_succ, Env.get_push_zero, hrow, hcol, bind,
      Except.bind, pure, Except.pure, IndexOp.eval, hA, hB]
  simp only [dot, Expr.eval, bind, Except.bind, Nat.toNat_toUInt64_of_lt hcount]
  rw [show (0 : UInt64) = (0 : Nat).toUInt64 from rfl,
    iterate_ok _ (fun acc i => arithmetic.fma (a (lo + i)) (b (lo + i)) acc) count 0 zero hstep]
  unfold blockDot
  rw [Nat.add_sub_cancel_left, show List.range' lo count = (List.range' 0 count).map (lo + ·) by
    simpa using (List.map_add_range' (a := lo) 0 count 1).symm, List.foldl_map]

/-- The blocks after an output's row and column addresses are bound: `kernelEntry`, when every
read of the operands and of the start value succeeds. -/
theorem eval_blocks (zero : α) (s : Problem) (start : Option α)
    (env : Env α [.index, .index, .index]) (r c : Nat) (A B : Nat → α)
    (hrow : env.get (.succ .zero) = r.toUInt64) (hcol : env.get .zero = c.toUInt64)
    (hk : s.k < 2 ^ 64)
    (ha : ∀ t < s.k, read 0 (r + t * s.left.inner).toUInt64 = .ok (A t))
    (hb : ∀ t < s.k, read 1 (c + t * s.right.inner).toUInt64 = .ok (B t))
    (hstart : ∀ x, start = some x → read 2 (env.get (.succ (.succ .zero))) = .ok x) :
    (blocks zero s start.isSome).eval arithmetic read env =
      .ok (kernelEntry arithmetic.fma (arithmetic.binary .add) zero A B 32 s.k start) := by
  let first := if start.isSome then 0 else 1
  let g := fun acc u => arithmetic.binary .add acc
    (blockDot arithmetic.fma zero A B (u * 32) (u * 32 + 32))
  -- Every partial sum the expression evaluates is a `blockDot` of its terms.
  have hdot : ∀ {Γ : List Ty} (env' : Env α Γ) (row col : Var Γ .index)
      (base : Expr α Γ .index) (lo count : Nat),
      env'.get row = r.toUInt64 → env'.get col = c.toUInt64 →
      base.eval arithmetic read env' = .ok lo.toUInt64 → count < 2 ^ 64 → lo + count ≤ s.k →
      (dot zero s row col base count).eval arithmetic read env' =
        .ok (blockDot arithmetic.fma zero A B lo (lo + count)) := by
    intro Γ env' row col base lo count hr hc hbase hcount hle
    exact eval_dot arithmetic read zero s row col base count env' lo r c A B hbase hr hc hcount
      (fun t _ h => ha t (by omega)) (fun t _ h => hb t (by omega))
  have hfirst : first ≤ 1 := by dsimp only [first]; split <;> omega
  -- The loop adds the full blocks from `first` on.
  have hrun : ∀ initial : Expr α [.index, .index, .index] .scalar, ∀ x,
      initial.eval arithmetic read env = .ok x →
      (Expr.fold (lit (s.k / 32 - first)) initial
        (.binary .add (.var .zero) (dot zero s (.succ (.succ (.succ .zero))) (.succ (.succ .zero))
          (times (plus (.var (.succ .zero)) (lit first)) (lit 32)) 32))).eval arithmetic read env =
        .ok ((List.range' first (s.k / 32 - first)).foldl g x) := by
    intro initial x hx
    simp only [Expr.eval, hx, bind, Except.bind,
        Nat.toNat_toUInt64_of_lt (n := s.k / 32 - first) (by omega)]
    rw [show (0 : UInt64) = (0 : Nat).toUInt64 from rfl,
      iterate_ok _ (fun acc i => g acc (first + i)) _ 0 x, show List.range' first
        (s.k / 32 - first) = (List.range' 0 (s.k / 32 - first)).map (first + ·) by
      simpa using (List.map_add_range' (a := first) 0 (s.k / 32 - first) 1).symm, List.foldl_map]
    intro i _ hi acc
    have hbase : (times (plus (.var (.succ .zero)) (lit first)) (lit 32) :
        Expr α (.scalar :: .index :: [.index, .index, .index]) .index).eval arithmetic read
          (Env.push (t := .scalar) acc (Env.push (t := .index) i.toUInt64 env)) =
        .ok ((first + i) * 32).toUInt64 := by
      simp only [Expr.eval, Env.get_push_succ, Env.get_push_zero, bind, Except.bind, pure,
        Except.pure, IndexOp.eval, Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul]
      rw [UInt64.add_comm]
    have h := hdot (Env.push (t := .scalar) acc (Env.push (t := .index) i.toUInt64 env))
      (.succ (.succ (.succ .zero))) (.succ (.succ .zero)) _ ((first + i) * 32) 32 hrow hcol hbase
      (by omega) (by
        have := Nat.div_mul_le_self s.k 32
        have : first + i + 1 ≤ s.k / 32 := by omega
        have := Nat.mul_le_mul_right 32 this
        omega)
    simp only [Env.get_push_zero, h, pure, Except.pure, g]
  have htail : (dot zero s (.succ .zero) .zero (lit (s.k / 32 * 32)) (s.k % 32) :
      Expr α [.index, .index, .index] .scalar).eval arithmetic read env =
        .ok (blockDot arithmetic.fma zero A B (s.k / 32 * 32) (s.k / 32 * 32 + s.k % 32)) :=
    hdot env (.succ .zero) .zero _ _ _ hrow hcol rfl (by omega) (by omega)
  have hinitial : ((if start.isSome then .load 2 (.var (.succ (.succ .zero)))
      else dot zero s (.succ .zero) .zero (lit 0) (min 32 s.k) :
        Expr α [.index, .index, .index] .scalar)).eval arithmetic read env =
      .ok (start.getD (blockDot arithmetic.fma zero A B 0 (0 + min 32 s.k))) := by
    cases start with
    | some x => simp only [Option.isSome_some, ↓reduceIte, Expr.eval, bind, Except.bind,
        hstart x rfl, Option.getD_some]
    | none =>
        simp only [Option.isSome_none, Bool.false_eq_true, ↓reduceIte, Option.getD_none]
        exact hdot env (.succ .zero) .zero (lit 0) 0 (min 32 s.k) hrow hcol rfl (by omega)
          (by omega)
  rw [Nat.zero_add] at hinitial
  rw [kernelEntry_eq_blocks _ _ _ _ _ (by decide : 0 < 32)]
  unfold blocks
  dsimp only
  by_cases ht : 0 < s.k % 32 ∧ (if start.isSome = true then 0 else 1) ≤ s.k / 32
  · simp only [ht, and_self, ↓reduceIte]
    change (do
      let x ← Expr.eval arithmetic read env (Expr.fold (lit (s.k / 32 - first)) _ _)
      let y ← Expr.eval arithmetic read env
        (dot zero s (.succ .zero) .zero (lit (s.k / 32 * 32)) (s.k % 32))
      return arithmetic.binary .add x y) = _
    rw [hrun _ _ hinitial, htail]
    rfl
  · simp only [ht, ↓reduceIte]
    exact hrun _ _ hinitial

/-- **The generated expression is the kernel.** Output entry `q` of `entry` evaluates to
`kernelEntry` on the row of the left operand and the column of the right one that it reads, when
every read succeeds and the output and inner extents fit the unsigned index arithmetic. The reads
are at the addresses of `Operand.address` taken modulo `2 ^ 64`; for offset and batched views those
addresses lie inside the stored operands (`Operand.address_left_lt`, `Operand.address_right_lt`,
`Problem.address_batched_left_lt`, `Problem.address_batched_right_lt`), which the native code sizes.
-/
theorem eval_entry (zero : α) (s : Problem) (start : Option α) (q : Nat)
    (hq : q < s.batch * s.m * s.p) (hsize : s.batch * s.m * s.p < 2 ^ 64) (hk : s.k < 2 ^ 64)
    (A B : Nat → α)
    (ha : ∀ t < s.k, read 0 (s.left.address (s.matrix q) (s.row q) t).toUInt64 = .ok (A t))
    (hb : ∀ t < s.k, read 1 (s.right.address (s.matrix q) (s.col q) t).toUInt64 = .ok (B t))
    (hstart : ∀ x, start = some x → read 2 q.toUInt64 = .ok x) :
    (entry zero s start.isSome).eval arithmetic read (Env.output q.toUInt64) =
      .ok (kernelEntry arithmetic.fma (arithmetic.binary .add) zero A B 32 s.k start) := by
  have hb0 : s.batch ≠ 0 := by rintro h; simp [h] at hq
  have hm0 : s.m ≠ 0 := by rintro h; simp [h] at hq
  have hp0 : s.p ≠ 0 := by rintro h; simp [h] at hq
  have hmp : s.m * s.p < 2 ^ 64 := Nat.lt_of_le_of_lt (by
    rw [Nat.mul_assoc]; exact Nat.le_mul_of_pos_left _ (Nat.pos_of_ne_zero hb0)) hsize
  have hp : s.p < 2 ^ 64 :=
    Nat.lt_of_le_of_lt (Nat.le_mul_of_pos_left _ (Nat.pos_of_ne_zero hm0)) hmp
  have hm : s.m < 2 ^ 64 :=
    Nat.lt_of_le_of_lt (Nat.le_mul_of_pos_right _ (Nat.pos_of_ne_zero hp0)) hmp
  have hq' : q < 2 ^ 64 := by omega
  let r := s.left.start (s.matrix q) (s.row q)
  let c := s.right.start (s.matrix q) (s.col q)
  have hmatrix : ∀ {Γ : List Ty} (env : Env α Γ) (v : Var Γ .index), env.get v = q.toUInt64 →
      (Expr.indexBinary .div (.var v) (lit (s.m * s.p)) : Expr α Γ .index).eval arithmetic read
        env = .ok (s.matrix q).toUInt64 := by
    intro Γ env v hv
    simp only [Expr.eval, hv, bind, Except.bind, pure, Except.pure, IndexOp.eval]
    rw [Nat.toUInt64_div hq' hmp]
    rfl
  have hr := eval_start arithmetic read (Env.output q.toUInt64) s.left _
    (.indexBinary .mod (.indexBinary .div (.var .zero) (lit s.p)) (lit s.m)) _ (s.row q)
    (hmatrix _ .zero rfl) (by
      simp only [Expr.eval, Env.get_output, bind, Except.bind, pure, Except.pure, IndexOp.eval]
      rw [Nat.toUInt64_div hq' hp,
          Nat.toUInt64_mod (Nat.lt_of_le_of_lt (Nat.div_le_self q s.p) hq') hm]
      rfl)
  have hc : ∀ env : Env α [.index, .index], env.get (.succ .zero) = q.toUInt64 →
      (Index.start s.right ((Expr.indexBinary .div (.var .zero) (lit (s.m * s.p)) :
        Expr α [.index] .index).rename Var.succ)
        (.indexBinary .mod (.var (.succ .zero)) (lit s.p)) :
        Expr α [.index, .index] .index).eval arithmetic read env = .ok c.toUInt64 := by
    intro env henv
    refine eval_start arithmetic read env s.right _ _ _ (s.col q) (hmatrix env _ henv) ?_
    simp only [Expr.eval, bind, Except.bind, pure, Except.pure, IndexOp.eval, henv]
    rw [Nat.toUInt64_mod hq' hp]
    rfl
  have hlet : ∀ {Γ : List Ty} {u v : Ty} (env : Env α Γ) (value : Expr α Γ u)
      (body : Expr α (u :: Γ) v) (x : u.Value α), value.eval arithmetic read env = .ok x →
      (Expr.letIn value body).eval arithmetic read env =
        body.eval arithmetic read (env.push x) := by
    intro Γ u v env value body x hx
    simp only [Expr.eval, hx, bind, Except.bind]
  unfold entry
  rw [hlet _ _ _ _ hr, hlet _ _ _ _ (hc _ rfl)]
  exact eval_blocks arithmetic read zero s start _ r c A B rfl rfl hk ha hb hstart

/-- With inputs at least `need` long, read through a checked reader, output entry `index` of the
product evaluates to `kernelEntry` of the row and column it reads: the reads lie below the operands'
extents and, for the start value, below the output count. -/
theorem eval_entry_need (zero : α) (s : Problem) (start : Bool) (h : s.Representable)
    (size : Nat → UInt64) (load : Nat → UInt64 → α)
    (hReads : read.Checked (s.need start) size load)
    (index : UInt64) (hIndex : index < s.count.toUInt64) :
    (entry zero s start).eval arithmetic read (Env.output index) =
      .ok (kernelEntry arithmetic.fma (arithmetic.binary .add) zero
        (fun t => load 0 (s.left.address (s.matrix index.toNat) (s.row index.toNat) t).toUInt64)
        (fun t => load 1 (s.right.address (s.matrix index.toNat) (s.col index.toNat) t).toUInt64)
        32 s.k (if start then some (load 2 index) else none)) := by
  obtain ⟨hCount, hk, hLeft, hRight⟩ := h
  let q := index.toNat
  have hq : q < s.count := by
    have := UInt64.lt_iff_toNat_lt.mp hIndex
    rwa [Nat.toNat_toUInt64_of_lt hCount] at this
  have hIndexEq : index = q.toUInt64 := by simp [q, Nat.toUInt64_eq]
  obtain ⟨-, -, hb, hr, hc⟩ := Problem.coordinates_lt hq
  have ha : ∀ t < s.k, read 0 (s.left.address (s.matrix q) (s.row q) t).toUInt64 =
      .ok (load 0 (s.left.address (s.matrix q) (s.row q) t).toUInt64) := fun t ht =>
    hReads.read_lt (by cases start <;> rfl) (Operand.address_lt_extent s.left hb hr ht) hLeft
  have hb' : ∀ t < s.k, read 1 (s.right.address (s.matrix q) (s.col q) t).toUInt64 =
      .ok (load 1 (s.right.address (s.matrix q) (s.col q) t).toUInt64) := fun t ht =>
    hReads.read_lt (by cases start <;> rfl) (Operand.address_lt_extent s.right hb hc ht) hRight
  let initial : Option α := if start then some (load 2 index) else none
  have hstart : ∀ x, initial = some x → read 2 q.toUInt64 = .ok x := by
    intro x hx
    cases start with
    | false => simp [initial] at hx
    | true =>
        simp only [initial, ↓reduceIte, Option.some.injEq] at hx
        subst x
        rw [hIndexEq]
        exact hReads.read_lt (n := s.count) rfl hq hCount
  have hInitial : initial.isSome = start := by cases start <;> rfl
  have h := eval_entry arithmetic read zero s initial q hq hCount hk _ _ ha hb' hstart
  rw [hInitial, ← hIndexEq] at h
  exact h

/-- **Direct reads are safe for the product.** With inputs at least `need` long, every output
entry's checked reads succeed, for every arithmetic and all input values. -/
theorem fits (format : TorchLean.Kernel.CUDA.Format) (s : Problem) (start : Bool)
    (h : s.Representable) :
    TorchLean.Kernel.Expr.Fits (entry (Kernel.CUDA.Format.zero format) s start)
    s.count.toUInt64 (s.need start) :=
  fun arithmetic read size load hReads index hIndex =>
    ⟨_, eval_entry_need arithmetic read (Kernel.CUDA.Format.zero format) s start h size load
        hReads index hIndex⟩

end Proofs

/-- The CUDA source of `entry` in a native format, with two inputs, or three with `start`. Its
reads are direct (`Kernel.CUDA.Thread.source` of `Kernel.Thread.Program.ofExpr`, certified by
`fits`, one thread per output entry by `Kernel.Thread.Program.owns_ofExpr`) whenever the shape is
representable, and checked otherwise. -/
def source (format : TorchLean.Kernel.CUDA.Format) (s : Problem) (start : Bool) :
    Except String TorchLean.Kernel.CUDA.Source :=
  if h : s.Representable then
    TorchLean.Kernel.CUDA.Thread.source format
        (.ofExpr (entry (Kernel.CUDA.Format.zero format) s start)) s.count.toUInt64 (s.need start)
      (TorchLean.Kernel.CUDA.Thread.fits_ofExpr (fits format s start h)) s.count
      (Kernel.Thread.Program.owns_ofExpr _ h.1 _)
  else
    TorchLean.Kernel.CUDA.emit format
        (fun x => (TorchLean.Kernel.CUDA.Literal.ofValue format x).bits)
      (if start then 3 else 2) (entry (Kernel.CUDA.Format.zero format) s start)

/-- **The emitted text computes the reproducible product.** For a representable shape, a thread
of `source`'s kernel whose index is below the logical output count, when that count is at most the
shape's and the inputs hold at least `need` scalars, writes `kernelEntry` of its output entry: the
row of the left operand and the column of the right one at the addresses of `Operand.address`,
continuing from the start value at its own index. Under other launches threads return before
reading. Arithmetic and buffer contents are the explicit contracts of
`Kernel.CUDA.Thread.Denotes`; the runtime compiler and the device are not modeled. -/
theorem source_denotes (format : TorchLean.Kernel.CUDA.Format)
    (arithmetic : Arithmetic format.Value)
    (read : Reader format.Value) (size : Nat → UInt64) (load : Nat → UInt64 → format.Value)
    (s : Problem) (start : Bool) (h : s.Representable)
    (hRead : ∀ operand, operand < (s.need start).size → ∀ index,
      read operand index = if index ≥ size operand then
        .error (.bounds operand index (size operand).toNat) else .ok (load operand index))
    {generated : TorchLean.Kernel.CUDA.Source} (hSource : source format s start = .ok generated) :
    TorchLean.Kernel.CUDA.Thread.Denotes format arithmetic (s.need start).size
    size load generated.text
      (fun block blockSize thread count _ =>
        let index := block.toUInt64 * blockSize.toUInt64 + thread.toUInt64
        if index ≥ count then some (.ok none)
        else if TorchLean.Kernel.CUDA.isWithinExtents s.count.toUInt64
            (s.need start) size count then
          some
              (.ok
              (some
              (kernelEntry arithmetic.fma (arithmetic.binary .add) (Kernel.CUDA.Format.zero format)
            (fun t => load 0
              (s.left.address (s.matrix index.toNat) (s.row index.toNat) t).toUInt64)
            (fun t => load 1
              (s.right.address (s.matrix index.toNat) (s.col index.toNat) t).toUInt64)
            32 s.k (if start then some (load 2 index) else none))))
        else some (.ok none)) := by
  unfold source at hSource
  simp only [h, ↓reduceDIte] at hSource
  have hD := TorchLean.Kernel.CUDA.Thread.denotes_ofExpr format arithmetic read
      size load _ _ _ (fits format s start h) hRead hSource
  rw [TorchLean.Kernel.CUDA.guarded_fits_congr (bound := s.count.toUInt64) hRead
      fun index hIndex hReads =>
    congrArg (Except.map some)
      (eval_entry_need arithmetic read (Kernel.CUDA.Format.zero format) s start h size load
          hReads index hIndex)]
    at hD
  exact hD

/-- The checks of the batched product's native code pass the kernel's guard: the operands hold
`batch * m * n` and `batch * n * p` scalars and the launch has one thread per output entry. -/
theorem Problem.isWithinExtents_batched {batch m n p : Nat} {tA tB : Bool} (size : Nat → UInt64)
    (h0 : (size 0).toNat = batch * m * n) (h1 : (size 1).toNat = batch * n * p) :
    TorchLean.Kernel.CUDA.isWithinExtents (Problem.batched batch m n p tA tB).count.toUInt64
      ((Problem.batched batch m n p tA tB).need false) size (batch * m * p).toUInt64 = true := by
  have hl := Problem.leftExtent_batched_le batch m n p tA tB
  have hr := Problem.rightExtent_batched_le batch m n p tA tB
  have hle : ∀ (n : Nat) (x : UInt64), n ≤ x.toNat → n.toUInt64 ≤ x := fun n x h => by
    rw [UInt64.le_iff_toNat_le, Nat.toNat_toUInt64_of_lt (by have := UInt64.toNat_lt x; omega)]
    exact h
  rw [TorchLean.Kernel.CUDA.isWithinExtents_iff]
  refine ⟨UInt64.le_refl _, fun operand n hn => ?_⟩
  simp only [Problem.need, Bool.false_eq_true, ↓reduceIte] at hn
  match operand, hn with
  | 0, hn => cases hn; exact hle _ _ (h0 ▸ hl)
  | 1, hn => cases hn; exact hle _ _ (h1 ▸ hr)

/-- The checks of the batched product's native code give a representable shape: its operands hold
`batch * m * n` and `batch * n * p` scalars, and its output count is checked. -/
theorem Problem.representable_batched {batch m n p : Nat} {tA tB : Bool} (size : Nat → UInt64)
    (h0 : (size 0).toNat = batch * m * n) (h1 : (size 1).toNat = batch * n * p)
    (hCount : batch * m * p < 2 ^ 64) (hn : n < 2 ^ 64) :
    (Problem.batched batch m n p tA tB).Representable := by
  have hl := Problem.leftExtent_batched_le batch m n p tA tB
  have hr := Problem.rightExtent_batched_le batch m n p tA tB
  have h0' := UInt64.toNat_lt (size 0)
  have h1' := UInt64.toNat_lt (size 1)
  exact ⟨hCount, hn, by omega, by omega⟩

end TorchLean.Kernel.Matmul
