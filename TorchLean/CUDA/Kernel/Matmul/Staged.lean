/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Matmul.Tiled
public import TorchLean.CUDA.Kernel.Block
public import TorchLean.CUDA.Kernel.Emit.Block
import Mathlib.Tactic.Ring

/-!
# The reproducible matrix product with staged tiles

The tiled product (`Matmul.Tiled`) shares a thread's reads between the entries of its tile, but
each thread still reads its own rows and columns from global memory, and neighbouring threads read
different cache lines when an operand's terms are contiguous. Here a block of 256 threads (`lanes`)
computes a `64 × 64` tile of one output matrix (`Block.Program`). In each round the threads copy
the next 32 terms of the tile's 64 rows of the left operand and 64 columns of the right one into
shared arrays, each thread 8 values of each, in an order that follows the operand's contiguous
index (`place`), so that with row-major operands neighbouring threads read neighbouring addresses
away from the clamped edges; after a barrier, each thread computes the partial sums of its `4 × 4`
entries over those terms from the shared arrays, and adds them to its running sums. Every entry is
computed by exactly the operations of `kernelEntry`, in their order (`runBlock_eq`).

Thread `ℓ` of block `b` takes matrix `b / (D A)`, tile row `b / A % D` and tile column `b % A`,
where `D` and `A` count the tiles down and across; its entry `(i, j)` is row `ℓ / 16 + 16 i` and
column `ℓ % 16 + 16 j` of the tile. Rows and columns past the matrix, and terms past `k`, are read
clamped, so that every read stays inside the operand: terms past `k` are staged and not summed,
and the entries of rows and columns past the matrix are computed and not stored.

A shared array holds 64 rows of 33 slots, a row per row of the left operand (or column of the
right one) and a slot per term, the last slot unused, so that threads that read or write the same
term of neighbouring rows use different banks.
-/

@[expose] public section

namespace TorchLean.List

/-- Mapping `f` of the value over `List.finRange n` is mapping `f` over `List.range n`. -/
theorem finRange_map {β : Type} (n : Nat) (f : Nat → β) :
    (List.finRange n).map (fun w => f w.val) = (List.range n).map f := by
  refine List.ext_getElem (by simp) fun i h₁ h₂ => ?_
  simp

/-- Lists of `k` values per index, one after the other, are the values at `x / k` and `x % k`. -/
theorem flatten_range {β : Type} (k : Nat) (f : Nat → Nat → β) :
    (n : Nat) → ((List.range n).map fun ℓ => (List.range k).map (f ℓ)).flatten =
      (List.range (n * k)).map fun x => f (x / k) (x % k)
  | 0 => by simp
  | n + 1 => by
    rw [List.range_succ, List.map_append, List.flatten_append, List.flatten_range k f n,
      Nat.succ_mul, List.range_add, List.map_append, List.map_map]
    congr 1
    simp only [List.map_cons, List.map_nil, List.flatten_cons, List.flatten_nil, List.append_nil]
    refine List.map_congr_left fun y hy => ?_
    have hy := List.mem_range.mp hy
    simp only [Function.comp_apply]
    rw [show (n * k + y) / k = n by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hy, Nat.zero_add],
      show (n * k + y) % k = y by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hy]]

end TorchLean.List

namespace TorchLean.Kernel.Matmul.Staged

open TorchLean.Kernel

open Thread Block FloatLib.Numerics.BlockedDot

variable {α : Type}

/-- Rows (and columns) of an output tile. -/
def tileSize : Nat := 64

/-- Terms staged per round, the width of a block of the reproducible product. -/
def width : Nat := 32

/-- Slots of a shared row: a slot per term and one unused. -/
def stride : Nat := 33

/-- Slots of a shared array. -/
def extent : Nat := tileSize * stride

/-- Lanes of a block, `16 × 16`: lane `ℓ` computes the `4 × 4` entries of rows `ℓ / 16 + 16 i`
and columns `ℓ % 16 + 16 j` of its block's tile. -/
def lanes : Nat := 256

/-- A block has at least one lane. -/
theorem lanes_pos : 0 < lanes := by decide

/-- Values each thread stages per operand and round: `64 * 32 / 256`. -/
def perLane : Nat := 8

/-- The tile of output entries a block computes. -/
def blockTile : Tile := ⟨tileSize, tileSize⟩

section Program

variable (s : Problem)

/-- Threads: 256 per block, a block per tile (`tiles s blockTile`). -/
def workers : Nat := tiles s blockTile * lanes

/-- Rounds: one per block of 32 terms. -/
def rounds : Nat := blockCount width s.k

/-- Row `i` of lane `ℓ`'s entries in block `b`. -/
def row (b ℓ i : Nat) : Nat := tileRow s blockTile b * tileSize + ℓ / 16 + 16 * i

/-- Column `j` of lane `ℓ`'s entries in block `b`. -/
def col (b ℓ j : Nat) : Nat := tileCol s blockTile b * tileSize + ℓ % 16 + 16 * j

/-- Whether entry `σ` of lane `ℓ` of block `b` is an output entry. -/
def valid (b ℓ : Nat) (σ : Fin (4 * 4)) : Prop :=
  row s b ℓ (σ.val / 4) < s.m ∧ col s b ℓ (σ.val % 4) < s.p

/-- Whether an entry of a lane is an output entry is decidable. -/
instance (b ℓ : Nat) (σ : Fin (4 * 4)) : Decidable (valid s b ℓ σ) :=
  inferInstanceAs (Decidable (_ ∧ _))

/-- The output index of entry `σ` of lane `ℓ` of block `b`. -/
def outputIndex (b ℓ : Nat) (σ : Fin (4 * 4)) : Nat :=
  s.index (tileMatrix s blockTile b) (row s b ℓ (σ.val / 4)) (col s b ℓ (σ.val % 4))

/-- Which row (of the tile's 64) and term (of the round's 32) value `e` of the staging order is.
When the operand's terms are contiguous (`inner = 1`) neighbouring values are neighbouring terms
of one row; otherwise neighbouring rows of one term. -/
def place (o : Operand) (e : Nat) : Nat × Nat :=
  if o.inner = 1 then (e / width, e % width) else (e % tileSize, e / tileSize)

end Program

namespace Index

variable (s : Problem) {Γ : List Ty} (thread : Var Γ .index)

/-- The block of the thread. -/
def block : Expr α Γ .index := .indexBinary .div (.var thread) (lit lanes)

/-- The lane of the thread. -/
def lane : Expr α Γ .index := .indexBinary .mod (.var thread) (lit lanes)

/-- `row`. -/
def row (i : Nat) : Expr α Γ .index :=
  plus (plus (times (Matmul.Index.tileRow s blockTile (block thread)) (lit tileSize))
    (.indexBinary .div (lane thread) (lit 16))) (lit (16 * i))

/-- `col`. -/
def col (j : Nat) : Expr α Γ .index :=
  plus (plus (times (Matmul.Index.tileCol s blockTile (block thread)) (lit tileSize))
    (.indexBinary .mod (lane thread) (lit 16))) (lit (16 * j))

/-- `output`. -/
def output (i j : Nat) : Expr α Γ .index :=
  Matmul.Index.index s (Matmul.Index.tileMatrix s blockTile (block thread)) (row s thread i)
    (col s thread j)

/-- The output index of entry `(i, j)`, its row and column clamped: where its start value is. -/
def startAt (i j : Nat) : Expr α Γ .index :=
  Matmul.Index.index s (Matmul.Index.tileMatrix s blockTile (block thread))
    (Matmul.Index.clamp s.m (row s thread i)) (Matmul.Index.clamp s.p (col s thread j))

/-- `valid`. -/
def valid (i j : Nat) : Expr α Γ .predicate :=
  Matmul.Index.inside s (row s thread i) (col s thread j)

/-- Value `w` of a lane's staging order: `lane + 256 w`. -/
def position (w : Nat) : Expr α Γ .index := plus (lane thread) (lit (lanes * w))

/-- The row (of 64) and term (of 32) of value `w` of a lane's staging order (`place`). -/
def place (o : Operand) (w : Nat) : Expr α Γ .index × Expr α Γ .index :=
  if o.inner = 1 then
    (.indexBinary .div (position thread w) (lit width), .indexBinary .mod
        (position thread w) (lit width))
  else
    (.indexBinary .mod (position thread w) (lit tileSize), .indexBinary .div
        (position thread w) (lit tileSize))

/-- The shared slot of value `w`: its row times `stride`, plus its term. -/
def slot (o : Operand) (w : Nat) : Expr α Γ .index :=
  plus (times (place thread o w).1 (lit stride)) (place thread o w).2

/-- Where value `w` of a lane's left staging order is read in round `round`: its clamped row and
clamped term. -/
def leftAt (round : Var Γ .index) (w : Nat) : Expr α Γ .index :=
  plus (Matmul.Index.start s.left (Matmul.Index.tileMatrix s blockTile (block thread))
      (Matmul.Index.clamp s.m (plus (times (Matmul.Index.tileRow s blockTile (block thread))
        (lit tileSize)) (place thread s.left w).1)))
    (times (Matmul.Index.clamp s.k (plus (times (.var round) (lit width))
      (place thread s.left w).2)) (lit s.left.inner))

/-- Where value `w` of a lane's right staging order is read in round `round`. -/
def rightAt (round : Var Γ .index) (w : Nat) : Expr α Γ .index :=
  plus (Matmul.Index.start s.right (Matmul.Index.tileMatrix s blockTile (block thread))
      (Matmul.Index.clamp s.p (plus (times (Matmul.Index.tileCol s blockTile (block thread))
        (lit tileSize)) (place thread s.right w).1)))
    (times (Matmul.Index.clamp s.k (plus (times (.var round) (lit width))
      (place thread s.right w).2)) (lit s.right.inner))

/-- Where row `i` of a lane's entries starts in the left shared array. -/
def rowSlot (i : Nat) : Expr α Γ .index :=
  times (plus (.indexBinary .div (lane thread) (lit 16)) (lit (16 * i))) (lit stride)

/-- Where column `j` of a lane's entries starts in the right shared array. -/
def colSlot (j : Nat) : Expr α Γ .index :=
  times (plus (.indexBinary .mod (lane thread) (lit 16)) (lit (16 * j))) (lit stride)

end Index

/-- The `4 × 4` entries of a lane. -/
abbrev laneTile : Tile := ⟨4, 4⟩

section Program

variable (s : Problem)

/-- What a lane stages in a round: 8 values of the left operand into shared array 0, then 8 of
the right one into shared array 1. -/
def stage : Block.Stage α where
  writes := 2 * perLane
  body := Body.bindAll (2 * perLane) (fun w =>
      if w.val < perLane then .load 0 (Index.leftAt s (.succ .zero) .zero w.val)
      else .load 1 (Index.rightAt s (.succ .zero) .zero (w.val - perLane)))
    (.result fun w => Var.slot _ w)
  array w := if w.val < perLane then 0 else 1
  mask _ := .predicate true
  address w := if w.val < perLane then Index.slot (.succ .zero) s.left w.val
    else Index.slot (.succ .zero) s.right (w.val - perLane)

/-- The scope of a round's step: the lane's sums, the round, the thread index. -/
abbrev stepScope : List Ty := tuple .scalar laneTile.slots ++ [.index, .index]

/-- One term of the partial sums of a lane: read the 4 rows' and 4 columns' values at term `t`,
the loop counter, from the shared arrays (operands `inputs` and `inputs + 1`), then one fused
multiply-add per entry. -/
def dotStep (inputs : Nat) {Γ : List Ty} (rowAt : Fin laneTile.rows → Var Γ .index)
    (colAt : Fin laneTile.cols → Var Γ .index) :
    Body α (tuple .scalar laneTile.slots ++ .index :: Γ) laneTile.slots :=
  let up : Renaming Γ (tuple .scalar laneTile.slots ++ .index :: Γ) :=
    fun v => Var.skip _ (.succ v)
  let term : Expr α (tuple .scalar laneTile.slots ++ .index :: Γ) .index := .var (Var.skip _ .zero)
  Tiled.outer laneTile (fun i => .load inputs (plus (.var (up (rowAt i))) term))
    (fun j => .load (inputs + 1) (plus (.var (up (colAt j))) term))

/-- The terms of round `round`: 32, or `k mod 32` in the last round of a short last block. -/
def count {Γ : List Ty} (round : Var Γ .index) : Expr α Γ .index :=
  .cond (.indexCompare .lt (.var round) (lit (s.k / width))) (lit width) (lit (s.k % width))

/-- A lane's new sums: the round's partial sums added to its sums, except that without a start
value the first round's partials are its sums. The partials are the newest tuple, the sums the one
below the zero, the column and row slots. -/
def update (start : Bool) :
    Body α (tuple .scalar laneTile.slots ++ (.scalar :: (tuple .index laneTile.cols ++
      (tuple .index laneTile.rows ++ stepScope)))) laneTile.slots :=
  let sumAt (σ : Fin laneTile.slots) : Var (tuple .scalar laneTile.slots ++
      (.scalar :: (tuple .index laneTile.cols ++ (tuple .index laneTile.rows ++ stepScope))))
      .scalar :=
    Var.skip _ (.succ (Var.skip _ (Var.skip _ (Var.slot _ σ))))
  let round : Var (tuple .scalar laneTile.slots ++ (.scalar :: (tuple .index laneTile.cols ++
      (tuple .index laneTile.rows ++ stepScope)))) .index :=
    Var.skip _ (.succ (Var.skip _ (Var.skip _ (Var.skip _ .zero))))
  Body.bindAll laneTile.slots (fun σ =>
      let added : Expr α _ .scalar := .binary .add (.var (sumAt σ)) (.var (Var.slot _ σ))
      if start then added
      else .cond (.indexCompare .eq (.var round) (lit 0)) (.var (Var.slot _ σ)) added)
    (.result fun σ => Var.slot _ σ)

/-- A round's step: the lane's row and column slots, zero, the partial sums of the round's terms
from the shared arrays, then the new sums (`update`). -/
def step (zero : α) (inputs : Nat) (start : Bool) : Body α stepScope laneTile.slots :=
  let thread : Var stepScope .index := Var.skip _ (.succ .zero)
  Body.bindAll laneTile.rows (fun i => Index.rowSlot thread i)
    (Body.bindAll laneTile.cols (fun j => (Index.colSlot thread j).rename (Var.skip laneTile.rows))
      (.bind (.scalar zero)
        (.loop (count s (.succ (Var.skip _ (Var.skip _ (Var.skip _ .zero)))))
          (fun _ => .zero)
          (dotStep inputs (fun i => .succ (Var.skip laneTile.cols (Var.slot _ i)))
            (fun j => .succ (Var.slot _ j)))
          (update start))))

/-- A lane's sums before the first round: its start values, or zero. -/
def init (zero : α) (start : Bool) : Body α [.index] laneTile.slots :=
  if start then
    Body.bindAll laneTile.slots
      (fun σ => .load 2 (Index.startAt s .zero (laneTile.row σ) (laneTile.col σ)))
      (.result fun σ => Var.slot _ σ)
  else .bind (.scalar zero) (.result fun _ => .zero)

/-- The staged program of the product of shape `s`, continuing from input 2 when `start` is set. -/
def program (zero : α) (start : Bool) : Block.Program α where
  lanes := lanes
  inputs := (s.need start).size
  shared := [extent, extent]
  rounds := rounds s
  state := laneTile.slots
  init := init s zero start
  stage := stage s
  step := step s zero (s.need start).size start
  slots := laneTile.slots
  stateOf σ := σ
  mask σ := Index.valid s .zero (laneTile.row σ) (laneTile.col σ)
  address σ := Index.output s .zero (laneTile.row σ) (laneTile.col σ)

/-- The staged program's blocks have `lanes` lanes. -/
theorem program_lanes (zero : α) (start : Bool) : (program s zero start).lanes = lanes := rfl

end Program

/-- The tiling fits the unsigned index arithmetic: the product is representable, and the thread
count, the tile counts, the output matrix size and every row, column and term a thread computes,
clamped or not, are below `2 ^ 64`. -/
def Representable (s : Problem) : Prop :=
  s.Representable ∧ workers s < 2 ^ 64 ∧ tileRows s blockTile * across s blockTile < 2 ^ 64 ∧
    s.m * s.p < 2 ^ 64 ∧ s.m + tileSize < 2 ^ 64 ∧ s.p + tileSize < 2 ^ 64 ∧ s.k + width < 2 ^ 64

/-- Whether a staged tiling is representable is decidable, so `source` can check it. -/
instance (s : Problem) : Decidable (Representable s) := inferInstanceAs (Decidable (_ ∧ _))

/-! ## Coordinates -/

section Coordinates

variable {s : Problem}

/-- The tile rows of the `64 × 64` block tiles reach fewer than 64 rows past the last row of a
matrix. -/
theorem down_mul_lt :
    tileRows s blockTile * tileSize < s.m + tileSize := Matmul.tileRows_mul_lt (by decide)

/-- The tile columns of the `64 × 64` block tiles reach fewer than 64 columns past the last column
of a matrix. -/
theorem across_mul_lt :
    across s blockTile * tileSize < s.p + tileSize := Matmul.across_mul_lt (by decide)

/-- Row `i < 4` of the entries of lane `ℓ` of a block below the block count is below `s.m + 64`. -/
theorem row_lt {b ℓ i : Nat} (hb : b < tiles s blockTile) (hℓ : ℓ < lanes) (hi : i < 4) :
    row s b ℓ i < s.m + tileSize := by
  obtain ⟨-, -, -, htr, -⟩ := tile_lt hb
  have := Nat.mul_le_mul_right tileSize
      (show tileRow s blockTile b + 1 ≤ tileRows s blockTile by omega)
  have := down_mul_lt (s := s)
  have : ℓ / 16 < 16 := by unfold lanes at hℓ; omega
  unfold row
  unfold tileSize at *
  omega

/-- Column `j < 4` of the entries of any lane of a block below the block count is below `s.p + 64`.
-/
theorem col_lt {b ℓ j : Nat} (hb : b < tiles s blockTile) (hj : j < 4) :
    col s b ℓ j < s.p + tileSize := by
  obtain ⟨-, -, -, -, htc⟩ := tile_lt hb
  have := Nat.mul_le_mul_right tileSize
      (show tileCol s blockTile b + 1 ≤ across s blockTile by omega)
  have := across_mul_lt (s := s)
  have : ℓ % 16 < 16 := Nat.mod_lt _ (by decide)
  unfold col
  unfold tileSize at *
  omega

/-- A thread of block `b` below the block count is below the thread count. -/
theorem thread_lt {b ℓ : Nat} (hb : b < tiles s blockTile) (hℓ : ℓ < lanes) :
    b * lanes + ℓ < workers s := by
  unfold workers
  have := Nat.mul_le_mul_right lanes (show b + 1 ≤ tiles s blockTile by omega)
  rw [Nat.add_mul, Nat.one_mul] at this
  omega

/-- The block of thread `b * lanes + ℓ`, for a lane `ℓ < lanes`, is `b`. -/
theorem thread_div {b ℓ : Nat} (hℓ : ℓ < lanes) : (b * lanes + ℓ) / lanes = b := by
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ lanes_pos, Nat.div_eq_of_lt hℓ, Nat.zero_add]

/-- The lane of thread `b * lanes + ℓ`, for a lane `ℓ < lanes`, is `ℓ`. -/
theorem thread_mod {b ℓ : Nat} (hℓ : ℓ < lanes) : (b * lanes + ℓ) % lanes = ℓ := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hℓ]

/-- A round below the round count starts at a term below `k`. -/
theorem round_lt {ρ : Nat} (hρ : ρ < rounds s) : ρ * width < s.k :=
  mul_lt_of_lt_blockCount (by decide) hρ

/-- The terms of round `ρ`. -/
def terms (s : Problem) (ρ : Nat) : Nat := if ρ < s.k / width then width else s.k % width

/-- The terms of a round below the round count end at `min ((ρ + 1) 32) k`. -/
theorem terms_eq {ρ : Nat} (hρ : ρ < rounds s) :
    ρ * width + terms s ρ = min ((ρ + 1) * width) s.k := by
  have h : ρ ≤ s.k / width := by
    have hcount := blockCount_eq_div_add (show 0 < width by decide) s.k
    unfold rounds at hρ
    rw [hcount] at hρ
    split at hρ <;> omega
  exact (min_succ_mul_eq (by decide) h).symm

end Coordinates

/-! ## The index arithmetic is exact -/

section Eval

variable {s : Problem} (arithmetic : Arithmetic α) (read : Reader α) {Γ : List Ty}
  (thread : Var Γ .index) (env : Env α Γ)

/-- Thread `ℓ` of block `b` below the block count, in the scope of an index computation. -/
structure ThreadAt (s : Problem) (b ℓ : Nat) : Prop where
  /-- The block is below the block count. -/
  block : b < tiles s blockTile
  /-- The lane is below the lanes of a block. -/
  lane : ℓ < lanes
  /-- The thread variable holds thread `b * lanes + ℓ`. -/
  thread : env.get thread = (b * lanes + ℓ).toUInt64

/-- For a representable tiling and a thread variable holding thread `ℓ` of block `b` (`At`),
`Index.block` evaluates to `b`, for every arithmetic and reader. -/
theorem eval_block (h : Representable s) {b ℓ : Nat} (hA : ThreadAt thread env s b ℓ) :
    (Index.block thread : Expr α Γ .index).eval arithmetic read env = .ok b.toUInt64 := by
  have hw := thread_lt hA.block hA.lane
  simp only [Index.block, Expr.eval, hA.thread, bind, Except.bind, pure, Except.pure, IndexOp.eval]
  rw [Nat.toUInt64_div (by have := h.2.1; omega) (by decide), thread_div hA.lane]

/-- For a representable tiling and a thread variable holding thread `ℓ` of block `b` (`At`),
`Index.lane` evaluates to `ℓ`. -/
theorem eval_lane (h : Representable s) {b ℓ : Nat} (hA : ThreadAt thread env s b ℓ) :
    (Index.lane thread : Expr α Γ .index).eval arithmetic read env = .ok ℓ.toUInt64 := by
  have hw := thread_lt hA.block hA.lane
  simp only [Index.lane, Expr.eval, hA.thread, bind, Except.bind, pure, Except.pure, IndexOp.eval]
  rw [Nat.toUInt64_mod (by have := h.2.1; omega) (by decide), thread_mod hA.lane]

/-- The block bounds a representable tiling gives. -/
theorem block_bounds (h : Representable s) {b : Nat} (hb : b < tiles s blockTile) :
    b < 2 ^ 64 ∧ tileRows s blockTile < 2 ^ 64 ∧ across s blockTile < 2 ^ 64 := by
  obtain ⟨hd, ha, -, -, -⟩ := tile_lt hb
  have hd' : tileRows s blockTile ≤ tileRows s blockTile * across s blockTile :=
    Nat.le_mul_of_pos_right _ ha
  have ha' : across s blockTile ≤ tileRows s blockTile * across s blockTile :=
    Nat.le_mul_of_pos_left _ hd
  have := h.2.1
  have := h.2.2.1
  have : b ≤ workers s := by
    unfold workers; exact Nat.le_trans (Nat.le_of_lt hb) (Nat.le_mul_of_pos_right _ lanes_pos)
  omega

/-- For a representable tiling and thread `ℓ` of block `b` (`At`), the output matrix of the block's
tile evaluates to `tileMatrix s blockTile b`. -/
theorem eval_matrix (h : Representable s) {b ℓ : Nat} (hA : ThreadAt thread env s b ℓ) :
    (Matmul.Index.tileMatrix s blockTile (Index.block thread) : Expr α Γ .index).eval arithmetic
      read env = .ok (tileMatrix s blockTile b).toUInt64 :=
  eval_tileMatrix arithmetic read env s blockTile _ b (eval_block arithmetic read thread env h hA)
    (block_bounds h hA.block).1 h.2.2.1

/-- For a representable tiling and thread `ℓ` of block `b` (`At`), the tile row of the block
evaluates to `tileRow s blockTile b`. -/
theorem eval_tileRow (h : Representable s) {b ℓ : Nat} (hA : ThreadAt thread env s b ℓ) :
    (Matmul.Index.tileRow s blockTile (Index.block thread) : Expr α Γ .index).eval arithmetic
      read env = .ok (tileRow s blockTile b).toUInt64 :=
  Matmul.eval_tileRow arithmetic read env s blockTile _ b
    (eval_block arithmetic read thread env h hA) (block_bounds h hA.block).1
    (block_bounds h hA.block).2.1 (block_bounds h hA.block).2.2

/-- For a representable tiling and thread `ℓ` of block `b` (`At`), the tile column of the block
evaluates to `tileCol s blockTile b`. -/
theorem eval_tileCol (h : Representable s) {b ℓ : Nat} (hA : ThreadAt thread env s b ℓ) :
    (Matmul.Index.tileCol s blockTile (Index.block thread) : Expr α Γ .index).eval arithmetic
      read env = .ok (tileCol s blockTile b).toUInt64 :=
  Matmul.eval_tileCol arithmetic read env s blockTile _ b
    (eval_block arithmetic read thread env h hA) (block_bounds h hA.block).1
    (block_bounds h hA.block).2.2

/-- For a representable tiling and thread `ℓ` of block `b` (`At`), `Index.row s thread i` evaluates
to row `row s b ℓ i`, for every `i`, in unsigned 64-bit arithmetic. -/
theorem eval_row (h : Representable s) {b ℓ : Nat} (hA : ThreadAt thread env s b ℓ) (i : Nat) :
    (Index.row s thread i : Expr α Γ .index).eval arithmetic read env =
      .ok (row s b ℓ i).toUInt64 := by
  have hℓ : ℓ < 2 ^ 64 := by have := hA.lane; unfold lanes at this; omega
  simp only [Index.row, Expr.eval, eval_tileRow arithmetic read thread env h hA,
    eval_lane arithmetic read thread env h hA, bind, Except.bind, pure, Except.pure, IndexOp.eval]
  rw [Nat.toUInt64_div hℓ (by decide)]
  simp only [row, Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul]

/-- For a representable tiling and thread `ℓ` of block `b` (`At`), `Index.col s thread j` evaluates
to column `col s b ℓ j`, for every `j`, in unsigned 64-bit arithmetic. -/
theorem eval_col (h : Representable s) {b ℓ : Nat} (hA : ThreadAt thread env s b ℓ) (j : Nat) :
    (Index.col s thread j : Expr α Γ .index).eval arithmetic read env =
      .ok (col s b ℓ j).toUInt64 := by
  have hℓ : ℓ < 2 ^ 64 := by have := hA.lane; unfold lanes at this; omega
  simp only [Index.col, Expr.eval, eval_tileCol arithmetic read thread env h hA,
    eval_lane arithmetic read thread env h hA, bind, Except.bind, pure, Except.pure, IndexOp.eval]
  rw [Nat.toUInt64_mod hℓ (by decide)]
  simp only [col, Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul]

/-- For a representable tiling and thread `ℓ` of block `b` (`At`), `Index.output s thread i j`
evaluates to the output index of row `row s b ℓ i` and column `col s b ℓ j` of the block's
matrix, in unsigned 64-bit arithmetic. -/
theorem eval_outputIndex (h : Representable s) {b ℓ : Nat}
    (hA : ThreadAt thread env s b ℓ) (i j : Nat) :
    (Index.output s thread i j : Expr α Γ .index).eval arithmetic read env =
      .ok (s.index (tileMatrix s blockTile b) (row s b ℓ i) (col s b ℓ j)).toUInt64 :=
  eval_index arithmetic read env s _ _ _ _ _ _ (eval_matrix arithmetic read thread env h hA)
    (eval_row arithmetic read thread env h hA i) (eval_col arithmetic read thread env h hA j)

/-- The output index of entry `(i, j)`, its row and column clamped. -/
def startAt (s : Problem) (b ℓ i j : Nat) : Nat :=
  s.index (tileMatrix s blockTile b) (clamp s.m (row s b ℓ i)) (clamp s.p (col s b ℓ j))

/-- For a representable tiling, thread `ℓ` of block `b` (`At`) and an entry `(i, j)` of its `4 × 4`,
`Index.startAt` evaluates to `startAt s b ℓ i j`, the output index of the clamped row and
column, where the start value of the entry is read. -/
theorem eval_startAt (h : Representable s) {b ℓ : Nat} (hA : ThreadAt thread env s b ℓ) {i j : Nat}
    (hi : i < 4) (hj : j < 4) :
    (Index.startAt s thread i j : Expr α Γ .index).eval arithmetic read env =
      .ok (startAt s b ℓ i j).toUInt64 := by
  have hm := h.2.2.2.2.1
  have hp := h.2.2.2.2.2.1
  exact eval_index arithmetic read env s _ _ _ _ _ _ (eval_matrix arithmetic read thread env h hA)
    (eval_clamp arithmetic read env s.m _ _ (eval_row arithmetic read thread env h hA i)
      (by have := row_lt hA.block hA.lane hi; omega) (by omega))
    (eval_clamp arithmetic read env s.p _ _ (eval_col arithmetic read thread env h hA j)
      (by have := col_lt (s := s) (ℓ := ℓ) hA.block hj; omega) (by omega))

/-- For a representable tiling, thread `ℓ` of block `b` (`At`) and an entry `(i, j)` of its `4 × 4`,
`Index.valid` evaluates to whether the entry's row and column are inside the output matrix. -/
theorem eval_valid (h : Representable s) {b ℓ : Nat} (hA : ThreadAt thread env s b ℓ) {i j : Nat}
    (hi : i < 4) (hj : j < 4) :
    (Index.valid s thread i j : Expr α Γ .predicate).eval arithmetic read env =
      .ok (decide (row s b ℓ i < s.m ∧ col s b ℓ j < s.p)) := by
  have hr := row_lt hA.block hA.lane hi
  have hc := col_lt (s := s) (ℓ := ℓ) hA.block hj
  have hm := h.2.2.2.2.1
  have hp := h.2.2.2.2.2.1
  exact eval_inside arithmetic read env s _ _ _ _ (eval_row arithmetic read thread env h hA i)
    (eval_col arithmetic read thread env h hA j) (by omega) (by omega) (by omega) (by omega)

/-- The row and term of value `w` of lane `ℓ`'s staging order for operand `o`. -/
abbrev placeAt (o : Operand) (ℓ w : Nat) : Nat × Nat := place o (ℓ + lanes * w)

/-- For a representable tiling, thread `ℓ` of block `b` (`At`) and a value `w < perLane` of its
staging order, the two index expressions of `Index.place` evaluate to the row and the term of
`placeAt o ℓ w`. -/
theorem eval_place (h : Representable s) {b ℓ : Nat} (hA : ThreadAt thread env s b ℓ) (o : Operand)
    {w : Nat} (hw : w < perLane) :
    (Index.place thread o w : Expr α Γ .index × Expr α Γ .index).1.eval arithmetic read env =
        .ok (placeAt o ℓ w).1.toUInt64 ∧
      (Index.place thread o w : Expr α Γ .index × Expr α Γ .index).2.eval arithmetic read env =
        .ok (placeAt o ℓ w).2.toUInt64 := by
  have he : ℓ + lanes * w < 2 ^ 64 := by
    have := hA.lane; unfold lanes perLane at *; omega
  have hv : (Index.position thread w : Expr α Γ .index).eval arithmetic read env =
      .ok (ℓ + lanes * w).toUInt64 := by
    simp only [Index.position, Expr.eval,
        eval_lane arithmetic read thread env h hA, bind, Except.bind,
      pure, Except.pure, IndexOp.eval]
    simp only [Nat.toUInt64_eq, UInt64.ofNat_add]
  unfold Index.place placeAt place
  split
  · simp only [Expr.eval, hv, bind, Except.bind, pure, Except.pure, IndexOp.eval]
    exact ⟨by rw [Nat.toUInt64_div he (by decide)], by rw [Nat.toUInt64_mod he (by decide)]⟩
  · simp only [Expr.eval, hv, bind, Except.bind, pure, Except.pure, IndexOp.eval]
    exact ⟨by rw [Nat.toUInt64_mod he (by decide)], by rw [Nat.toUInt64_div he (by decide)]⟩

/-- The shared slot of row `r` and term `t`. -/
def slotOf (rt : Nat × Nat) : Nat := rt.1 * stride + rt.2

/-- For a representable tiling, thread `ℓ` of block `b` (`At`) and a value `w < perLane` of its
staging order, `Index.slot` evaluates to the shared slot `slotOf (placeAt o ℓ w)` of that
value. -/
theorem eval_slot (h : Representable s) {b ℓ : Nat} (hA : ThreadAt thread env s b ℓ) (o : Operand)
    {w : Nat} (hw : w < perLane) :
    (Index.slot thread o w : Expr α Γ .index).eval arithmetic read env =
      .ok (slotOf (placeAt o ℓ w)).toUInt64 := by
  obtain ⟨h₁, h₂⟩ := eval_place arithmetic read thread env h hA o hw
  simp only [Index.slot, Expr.eval, h₁, h₂, bind, Except.bind, pure, Except.pure, IndexOp.eval]
  simp only [slotOf, Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul]

/-- The staging order's rows and terms are inside the tile. -/
theorem placeAt_lt (o : Operand) {ℓ w : Nat} (hℓ : ℓ < lanes) (hw : w < perLane) :
    (placeAt o ℓ w).1 < tileSize ∧ (placeAt o ℓ w).2 < width := by
  unfold placeAt place
  unfold lanes perLane tileSize width at *
  split <;> constructor <;> omega

/-- Where value `w` of lane `ℓ`'s left staging order is read in round `ρ`. -/
def leftAt (s : Problem) (b ℓ w ρ : Nat) : Nat :=
  s.left.address (tileMatrix s blockTile b)
    (clamp s.m (tileRow s blockTile b * tileSize + (placeAt s.left ℓ w).1))
    (clamp s.k (ρ * width + (placeAt s.left ℓ w).2))

/-- Where value `w` of lane `ℓ`'s right staging order is read in round `ρ`. -/
def rightAt (s : Problem) (b ℓ w ρ : Nat) : Nat :=
  s.right.address (tileMatrix s blockTile b)
    (clamp s.p (tileCol s blockTile b * tileSize + (placeAt s.right ℓ w).1))
    (clamp s.k (ρ * width + (placeAt s.right ℓ w).2))

/-- For a representable tiling, thread `ℓ` of block `b` (`At`), a round variable holding a round `ρ`
below the round count and a value `w < perLane`, `Index.leftAt` evaluates to the address `leftAt
s b ℓ w ρ` the value is read from in the left operand. -/
theorem eval_leftAt (h : Representable s) {b ℓ : Nat} (hA : ThreadAt thread env s b ℓ)
    (round : Var Γ .index) {ρ : Nat} (hρ : env.get round = ρ.toUInt64) (hρk : ρ < rounds s)
    {w : Nat} (hw : w < perLane) :
    (Index.leftAt s thread round w : Expr α Γ .index).eval arithmetic read env =
      .ok (leftAt s b ℓ w ρ).toUInt64 := by
  obtain ⟨h₁, h₂⟩ := eval_place arithmetic read thread env h hA s.left hw
  obtain ⟨hr, ht⟩ := placeAt_lt s.left hA.lane hw
  obtain ⟨-, -, -, htr, -⟩ := tile_lt hA.block
  have hm := h.2.2.2.2.1
  have hk := h.2.2.2.2.2.2
  have hrow : tileRow s blockTile b * tileSize + (placeAt s.left ℓ w).1 < s.m + tileSize := by
    have := Nat.mul_le_mul_right tileSize
        (show tileRow s blockTile b + 1 ≤ tileRows s blockTile by omega)
    have := down_mul_lt (s := s)
    rw [Nat.add_mul, Nat.one_mul] at *
    omega
  have hterm : ρ * width + (placeAt s.left ℓ w).2 < s.k + width := by
    have := round_lt hρk; omega
  have hcr := eval_clamp arithmetic read env s.m
    (plus (times (Matmul.Index.tileRow s blockTile (Index.block thread)) (lit tileSize))
      (Index.place thread s.left w).1)
    (tileRow s blockTile b * tileSize + (placeAt s.left ℓ w).1)
    (by simp only [Expr.eval, eval_tileRow arithmetic read thread env h hA, h₁, bind, Except.bind,
          pure, Except.pure, IndexOp.eval]
        simp only [Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul])
    (by omega) (by omega)
  have hct := eval_clamp arithmetic read env s.k
    (plus (times (.var round) (lit width)) (Index.place thread s.left w).2)
    (ρ * width + (placeAt s.left ℓ w).2)
    (by simp only [Expr.eval, hρ, h₂, bind, Except.bind, pure, Except.pure, IndexOp.eval]
        simp only [Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul])
    (by omega) (by omega)
  simp only [Index.leftAt, Matmul.Index.start, Expr.eval, hcr, hct,
    eval_matrix arithmetic read thread env h hA, bind, Except.bind, pure, Except.pure, IndexOp.eval]
  simp only [leftAt, Operand.address, Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul]

/-- For a representable tiling, thread `ℓ` of block `b` (`At`), a round variable holding a round `ρ`
below the round count and a value `w < perLane`, `Index.rightAt` evaluates to the address
`rightAt s b ℓ w ρ` the value is read from in the right operand. -/
theorem eval_rightAt (h : Representable s) {b ℓ : Nat} (hA : ThreadAt thread env s b ℓ)
    (round : Var Γ .index) {ρ : Nat} (hρ : env.get round = ρ.toUInt64) (hρk : ρ < rounds s)
    {w : Nat} (hw : w < perLane) :
    (Index.rightAt s thread round w : Expr α Γ .index).eval arithmetic read env =
      .ok (rightAt s b ℓ w ρ).toUInt64 := by
  obtain ⟨h₁, h₂⟩ := eval_place arithmetic read thread env h hA s.right hw
  obtain ⟨hr, ht⟩ := placeAt_lt s.right hA.lane hw
  obtain ⟨-, -, -, -, htc⟩ := tile_lt hA.block
  have hp := h.2.2.2.2.2.1
  have hk := h.2.2.2.2.2.2
  have hcol : tileCol s blockTile b * tileSize + (placeAt s.right ℓ w).1 < s.p + tileSize := by
    have := Nat.mul_le_mul_right tileSize
        (show tileCol s blockTile b + 1 ≤ across s blockTile by omega)
    have := across_mul_lt (s := s)
    rw [Nat.add_mul, Nat.one_mul] at *
    omega
  have hterm : ρ * width + (placeAt s.right ℓ w).2 < s.k + width := by
    have := round_lt hρk; omega
  have hcr := eval_clamp arithmetic read env s.p
    (plus (times (Matmul.Index.tileCol s blockTile (Index.block thread)) (lit tileSize))
      (Index.place thread s.right w).1)
    (tileCol s blockTile b * tileSize + (placeAt s.right ℓ w).1)
    (by simp only [Expr.eval, eval_tileCol arithmetic read thread env h hA, h₁, bind, Except.bind,
          pure, Except.pure, IndexOp.eval]
        simp only [Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul])
    (by omega) (by omega)
  have hct := eval_clamp arithmetic read env s.k
    (plus (times (.var round) (lit width)) (Index.place thread s.right w).2)
    (ρ * width + (placeAt s.right ℓ w).2)
    (by simp only [Expr.eval, hρ, h₂, bind, Except.bind, pure, Except.pure, IndexOp.eval]
        simp only [Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul])
    (by omega) (by omega)
  simp only [Index.rightAt, Matmul.Index.start, Expr.eval, hcr, hct,
    eval_matrix arithmetic read thread env h hA, bind, Except.bind, pure, Except.pure, IndexOp.eval]
  simp only [rightAt, Operand.address, Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul]

/-- Where row `i` of lane `ℓ`'s entries starts in the left shared array. -/
def rowSlot (ℓ i : Nat) : Nat := (ℓ / 16 + 16 * i) * stride

/-- Where column `j` of lane `ℓ`'s entries starts in the right shared array. -/
def colSlot (ℓ j : Nat) : Nat := (ℓ % 16 + 16 * j) * stride

/-- For a representable tiling and thread `ℓ` of block `b` (`At`), `Index.rowSlot thread i`
evaluates to `rowSlot ℓ i`, where row `i` of the lane's entries starts in the left shared array. -/
theorem eval_rowSlot (h : Representable s) {b ℓ : Nat} (hA : ThreadAt thread env s b ℓ) (i : Nat) :
    (Index.rowSlot thread i : Expr α Γ .index).eval arithmetic read env =
      .ok (rowSlot ℓ i).toUInt64 := by
  have hℓ : ℓ < 2 ^ 64 := by have := hA.lane; unfold lanes at this; omega
  simp only [Index.rowSlot, Expr.eval, eval_lane arithmetic read thread env h hA, bind,
    Except.bind, pure, Except.pure, IndexOp.eval]
  rw [Nat.toUInt64_div hℓ (by decide)]
  simp only [rowSlot, Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul]

/-- For a representable tiling and thread `ℓ` of block `b` (`At`), `Index.colSlot thread j`
evaluates to `colSlot ℓ j`, where column `j` of the lane's entries starts in the right shared
array. -/
theorem eval_colSlot (h : Representable s) {b ℓ : Nat} (hA : ThreadAt thread env s b ℓ) (j : Nat) :
    (Index.colSlot thread j : Expr α Γ .index).eval arithmetic read env =
      .ok (colSlot ℓ j).toUInt64 := by
  have hℓ : ℓ < 2 ^ 64 := by have := hA.lane; unfold lanes at this; omega
  simp only [Index.colSlot, Expr.eval, eval_lane arithmetic read thread env h hA, bind,
    Except.bind, pure, Except.pure, IndexOp.eval]
  rw [Nat.toUInt64_mod hℓ (by decide)]
  simp only [colSlot, Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul]

/-- For a representable tiling and a round variable holding a round `ρ` below the round count,
`count s round` evaluates to `terms s ρ`, the number of terms of the round. -/
theorem eval_count (h : Representable s) (round : Var Γ .index) {ρ : Nat}
    (hρ : env.get round = ρ.toUInt64) (hρk : ρ < rounds s) :
    (count s round : Expr α Γ .index).eval arithmetic read env = .ok (terms s ρ).toUInt64 := by
  have hk := h.2.2.2.2.2.2
  have := round_lt hρk
  have hρ' : ρ < 2 ^ 64 := by unfold width at *; omega
  have hkw : s.k / width < 2 ^ 64 := by
    have := Nat.div_le_self s.k width; omega
  simp only [count, Expr.eval, hρ, bind, Except.bind, pure, Except.pure, Compare.isTrueForIndices,
    Nat.toUInt64_lt_iff hρ' hkw]
  unfold terms
  by_cases hlt : ρ < s.k / width <;> simp [hlt]

end Eval

/-! ## What a lane stages -/

section Stage

variable {s : Problem} (arithmetic : Arithmetic α) (read : Reader α)

/-- Write `w` of lane `ℓ` of block `b` in round `ρ`: a left value into array 0 for `w < 8`, a
right one into array 1 after, each at its slot. -/
def writeAt (s : Problem) (load : Nat → UInt64 → α) (b ℓ ρ w : Nat) : Write α :=
  if w < perLane then
    (0, (slotOf (placeAt s.left ℓ w)).toUInt64, load 0 (leftAt s b ℓ w ρ).toUInt64)
  else (1, (slotOf (placeAt s.right ℓ (w - perLane))).toUInt64,
    load 1 (rightAt s b ℓ (w - perLane) ρ).toUInt64)

/-- The writes of lane `ℓ` of block `b` in round `ρ`. -/
def writesOf (s : Problem) (load : Nat → UInt64 → α) (b ℓ ρ : Nat) : List (Write α) :=
  (List.range (2 * perLane)).map (writeAt s load b ℓ ρ)

/-- For a block below the block count and a round below the round count, every staged read of the
left operand is inside its extent: the row and the term are clamped. -/
theorem leftAt_lt {b ℓ w ρ : Nat} (hb : b < tiles s blockTile) (hρ : ρ < rounds s) :
    leftAt s b ℓ w ρ < s.leftExtent := by
  obtain ⟨-, -, hmat, -, -⟩ := tile_lt hb
  have hm : 0 < s.m := (pos_of_tiles (by decide) (by decide) hb).1
  have hk : 0 < s.k := by have := round_lt hρ; omega
  exact Operand.address_lt_extent s.left hmat (clamp_lt hm) (clamp_lt hk)

/-- For a block below the block count and a round below the round count, every staged read of the
right operand is inside its extent: the column and the term are clamped. -/
theorem rightAt_lt {b ℓ w ρ : Nat} (hb : b < tiles s blockTile) (hρ : ρ < rounds s) :
    rightAt s b ℓ w ρ < s.rightExtent := by
  obtain ⟨-, -, hmat, -, -⟩ := tile_lt hb
  have hp : 0 < s.p := (pos_of_tiles (by decide) (by decide) hb).2
  have hk : 0 < s.k := by have := round_lt hρ; omega
  exact Operand.address_lt_extent s.right hmat (clamp_lt hp) (clamp_lt hk)

/-- **What a lane stages.** Lane `ℓ` of block `b` writes, in round `ρ`, its left values into array
0 and its right ones into array 1, each read at its clamped row and term (`writesOf`). -/
theorem run_stage {start : Bool} (h : Representable s) {size : Nat → UInt64}
    {load : Nat → UInt64 → α} (hReads : read.Checked (s.need start) size load) {b ℓ ρ : Nat}
    (hb : b < tiles s blockTile) (hℓ : ℓ < lanes) (hρ : ρ < rounds s) :
    (stage s).run arithmetic read ρ.toUInt64 (thread lanes b ℓ) = .ok (writesOf s load b ℓ ρ) := by
  have hρ' : ρ < 2 ^ 64 := by have := round_lt hρ; have := h.2.2.2.2.2.2; unfold width at *; omega
  let env : Env α [.index, .index] := Env.stage ρ.toUInt64 (thread lanes b ℓ)
  have hA : ThreadAt (.succ .zero) env s b ℓ := ⟨hb, hℓ, rfl⟩
  have hround : env.get .zero = ρ.toUInt64 := rfl
  have hL := h.1.2.2.1
  have hR := h.1.2.2.2
  have hvalue : ∀ w : Fin (2 * perLane),
      (if w.val < perLane then (Expr.load 0 (Index.leftAt s (.succ .zero) .zero w.val) :
        Expr α [.index, .index] .scalar)
      else .load 1 (Index.rightAt s (.succ .zero) .zero (w.val - perLane))).eval arithmetic read
        env = .ok (writeAt s load b ℓ ρ w.val).2.2 := by
    intro w
    unfold writeAt
    split
    · rename_i hw
      simp only [Expr.eval, eval_leftAt arithmetic read _ env h hA .zero hround hρ hw, bind,
        Except.bind]
      exact hReads.read_lt (n := s.leftExtent) (by cases start <;> rfl)
        (leftAt_lt hb hρ) hL
    · rename_i hw
      simp only [Expr.eval, eval_rightAt arithmetic read _ env h hA .zero hround hρ
        (show w.val - perLane < perLane by have := w.isLt; omega), bind, Except.bind]
      exact hReads.read_lt (n := s.rightExtent) (by cases start <;> rfl)
        (rightAt_lt hb hρ) hR
  unfold Stage.run
  simp only [stage]
  rw [Body.eval_bindAll arithmetic read env _ _ _ _ hvalue]
  simp only [Body.eval, Env.get_slots_slot, bind, Except.bind]
  rw [evalMasked_ok arithmetic read _ _ _ _ (fun _ => true)
    (fun w => (writeAt s load b ℓ ρ w.val).2.1) (fun _ _ => rfl) (fun w _ => ?_)]
  · simp only [pure, Except.pure, Except.ok.injEq, masked, List.filterMap_map]
    rw [List.filterMap_congr (g := fun w => some (writeAt s load b ℓ ρ w.val)) rfl fun w _ => ?_,
      List.filterMap_eq_map']
    · unfold writesOf
      rw [← List.finRange_map]
    · simp only [Function.comp_apply, ↓reduceIte]
      unfold writeAt
      split <;> rfl
  · unfold writeAt
    rw [show Env.stage ρ.toUInt64 (thread lanes b ℓ) = env from rfl]
    by_cases hw : w.val < perLane
    · simp only [hw, ↓reduceIte, eval_slot arithmetic read _ env h hA s.left hw]
    · simp only [hw, ↓reduceIte, eval_slot arithmetic read _ env h hA s.right (show
        w.val - perLane < perLane by have := w.isLt; omega)]

end Stage

/-! ## The staging lemma -/

section Staging

variable {s : Problem}

/-- The array and slot of write `w` of lane `ℓ`. -/
def keyAt (s : Problem) (ℓ w : Nat) : Nat × UInt64 :=
  if w < perLane then (0, (slotOf (placeAt s.left ℓ w)).toUInt64)
  else (1, (slotOf (placeAt s.right ℓ (w - perLane))).toUInt64)

/-- The array and slot of write `w` of lane `ℓ` do not depend on the block, the round or the values
read: they are `keyAt s ℓ w`. -/
theorem key_writeAt (load : Nat → UInt64 → α) (b ℓ ρ w : Nat) :
    ((writeAt s load b ℓ ρ w).1, (writeAt s load b ℓ ρ w).2.1) = keyAt s ℓ w := by
  unfold writeAt keyAt
  split <;> rfl

/-- The shared slot of every value a lane `ℓ < lanes` stages, `w < perLane`, is inside the shared
array. -/
theorem slotOf_lt {o : Operand} {ℓ w : Nat} (hℓ : ℓ < lanes) (hw : w < perLane) :
    slotOf (placeAt o ℓ w) < extent := by
  obtain ⟨h₁, h₂⟩ := placeAt_lt o hℓ hw
  unfold slotOf extent stride at *
  unfold tileSize width at *
  omega

/-- Distinct values of a staging order go to distinct slots. -/
theorem slotOf_inj (o : Operand) {ℓ w ℓ' w' : Nat} (hℓ : ℓ < lanes) (hw : w < perLane)
    (hℓ' : ℓ' < lanes) (hw' : w' < perLane)
    (h : slotOf (placeAt o ℓ w) = slotOf (placeAt o ℓ' w')) : ℓ = ℓ' ∧ w = w' := by
  obtain ⟨hr, ht⟩ := placeAt_lt o hℓ hw
  obtain ⟨hr', ht'⟩ := placeAt_lt o hℓ' hw'
  have hrt : placeAt o ℓ w = placeAt o ℓ' w' := by
    unfold slotOf at h
    unfold stride width tileSize at *
    ext <;> omega
  unfold placeAt place at hrt
  unfold lanes perLane at *
  unfold width tileSize at hrt
  split at hrt <;> simp only [Prod.mk.injEq] at hrt <;> omega

/-- Every row and term of the tile is a value of the staging order. -/
theorem placeAt_surj (o : Operand) {r t : Nat} (hr : r < tileSize) (ht : t < width) :
    ∃ ℓ < lanes, ∃ w < perLane, placeAt o ℓ w = (r, t) := by
  unfold placeAt place
  unfold lanes perLane tileSize width at *
  by_cases hi : o.inner = 1
  · refine ⟨(r * 32 + t) % 256, by omega, (r * 32 + t) / 256, by omega, ?_⟩
    simp only [hi, ↓reduceIte, Prod.mk.injEq]
    omega
  · refine ⟨(t * 64 + r) % 256, by omega, (t * 64 + r) / 256, by omega, ?_⟩
    simp only [hi, ↓reduceIte, Prod.mk.injEq]
    omega

/-- The writes of a block's lanes in a round, in lane order. -/
def blockWrites (s : Problem) (load : Nat → UInt64 → α) (b ρ : Nat) : List (Write α) :=
  ((List.range lanes).map fun ℓ => writesOf s load b ℓ ρ).flatten

/-- The writes of a block's lanes in a round, in lane order, are the writes `writeAt` of the `lanes
* 16` positions `x`, lane `x / 16` and write `x % 16`. -/
theorem blockWrites_eq (load : Nat → UInt64 → α) (b ρ : Nat) :
    blockWrites s load b ρ = (List.range (lanes * (2 * perLane))).map fun x =>
      writeAt s load b (x / (2 * perLane)) ρ (x % (2 * perLane)) :=
  List.flatten_range _ _ _

/-- **No two writes of a round meet**: the lanes of a block stage into distinct slots, inside the
shared arrays. -/
theorem disjointWrites_blockWrites (load : Nat → UInt64 → α) (b ρ : Nat) :
    DisjointWrites [extent, extent] (blockWrites s load b ρ) := by
  rw [blockWrites_eq]
  have h16 : 2 * perLane = 16 := rfl
  have h8 : perLane = 8 := rfl
  have h256 : lanes = 256 := rfl
  refine ⟨?_, fun w hw => ?_⟩
  · rw [List.map_map]
    refine List.nodup_range.map_on fun x hx y hy hxy => ?_
    have hx := List.mem_range.mp hx
    have hy := List.mem_range.mp hy
    simp only [Function.comp_apply, key_writeAt] at hxy
    unfold keyAt at hxy
    rw [h16, h256] at hx hy
    rw [h16] at hxy
    have hℓx : x / 16 < lanes := by rw [h256]; omega
    have hℓy : y / 16 < lanes := by rw [h256]; omega
    split at hxy <;> split at hxy <;> simp only [Prod.mk.injEq] at hxy
    · rename_i h₁ h₂
      have := slotOf_inj s.left hℓx h₁ hℓy h₂ (Nat.toUInt64_inj
        (Nat.lt_trans (slotOf_lt hℓx h₁) (by decide)) (Nat.lt_trans (slotOf_lt hℓy h₂) (by decide))
        hxy.2)
      omega
    · omega
    · omega
    · rename_i h₁ h₂
      rw [h8] at h₁ h₂
      have := slotOf_inj s.right hℓx (show x % 16 - perLane < perLane by rw [h8]; omega) hℓy
        (show y % 16 - perLane < perLane by rw [h8]; omega) (Nat.toUInt64_inj
        (Nat.lt_trans (slotOf_lt hℓx (by rw [h8]; omega)) (by decide))
        (Nat.lt_trans (slotOf_lt hℓy (by rw [h8]; omega)) (by decide)) hxy.2)
      rw [h8] at this
      omega
  · obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hw
    have hx := List.mem_range.mp hx
    rw [h16, h256] at hx
    have hℓx : x / (2 * perLane) < lanes := by rw [h16, h256]; omega
    unfold writeAt
    split
    · rename_i h₁
      exact ⟨extent, rfl, (by
        rw [Nat.toNat_toUInt64_of_lt (Nat.lt_trans (slotOf_lt hℓx h₁) (by decide))]
        exact slotOf_lt hℓx h₁)⟩
    · rename_i h₁
      have h₂ : x % (2 * perLane) - perLane < perLane := by
        rw [h16, h8]; rw [h8] at h₁; omega
      exact ⟨extent, rfl, (by
        rw [Nat.toNat_toUInt64_of_lt (Nat.lt_trans (slotOf_lt hℓx h₂) (by decide))]
        exact slotOf_lt hℓx h₂)⟩

/-- Write `w` of lane `ℓ` is in its block's writes. -/
theorem writeAt_mem (load : Nat → UInt64 → α) {b ℓ ρ w : Nat} (hℓ : ℓ < lanes)
    (hw : w < 2 * perLane) : writeAt s load b ℓ ρ w ∈ blockWrites s load b ρ := by
  rw [blockWrites_eq]
  have h16 : 2 * perLane = 16 := rfl
  have h256 : lanes = 256 := rfl
  rw [h16] at hw ⊢
  rw [h256] at hℓ ⊢
  refine List.mem_map.mpr ⟨ℓ * 16 + w, List.mem_range.mpr (by omega), ?_⟩
  rw [show (ℓ * 16 + w) / 16 = ℓ by omega, show (ℓ * 16 + w) % 16 = w by omega]

/-- **The staging lemma.** After the writes of round `ρ` of block `b`, whatever the storage held
before, the slot of row `r` and term `t` of shared array 0 holds the left operand at the tile's
row `r` and the round's term `t`, each clamped, and array 1 the right operand at the tile's column
`r` and term `t`. -/
theorem apply_blockWrites (load : Nat → UInt64 → α) (b ρ : Nat) (shared : Shared α) {r t : Nat}
    (hr : r < tileSize) (ht : t < width) :
    apply shared (blockWrites s load b ρ) 0 (slotOf (r, t)).toUInt64 =
        load 0 (s.left.address (tileMatrix s blockTile b)
          (clamp s.m (tileRow s blockTile b * tileSize + r)) (clamp s.k (ρ * width + t))).toUInt64 ∧
      apply shared (blockWrites s load b ρ) 1 (slotOf (r, t)).toUInt64 =
        load 1 (s.right.address (tileMatrix s blockTile b)
          (clamp s.p (tileCol s blockTile b * tileSize + r))
              (clamp s.k (ρ * width + t))).toUInt64 := by
  have hd := (disjointWrites_blockWrites (s := s) load b ρ).1
  constructor
  · obtain ⟨ℓ, hℓ, w, hw, hst⟩ := placeAt_surj s.left hr ht
    have hmem := writeAt_mem load (s := s) (b := b) (ρ := ρ) hℓ (show w < 2 * perLane by
      unfold perLane at *; omega)
    have := apply_get hd shared hmem
    unfold writeAt at this
    rw [ite_eq_left hw] at this
    simp only at this
    rw [hst] at this
    rw [this]
    unfold leftAt
    rw [hst]
  · obtain ⟨ℓ, hℓ, w, hw, hst⟩ := placeAt_surj s.right hr ht
    have hmem := writeAt_mem load (s := s) (b := b) (ρ := ρ) (w := w + perLane) hℓ (by
      unfold perLane at *; omega)
    have := apply_get hd shared hmem
    unfold writeAt at this
    rw [ite_eq_right (show ¬ w + perLane < perLane by omega), Nat.add_sub_cancel] at this
    simp only at this
    rw [hst] at this
    rw [this]
    unfold rightAt
    rw [hst]

end Staging

/-! ## A lane's step -/

section Step

variable {s : Problem} (arithmetic : Arithmetic α) (read : Reader α)

/-- One term of a lane's partial sums at counter `t`: the 4 rows' and 4 columns' values at
`lo + t`, then one fused multiply-add per entry. -/
theorem eval_dotStep (inputs : Nat) {Γ : List Ty} (rowAt : Fin laneTile.rows → Var Γ .index)
    (colAt : Fin laneTile.cols → Var Γ .index) (env : Env α Γ) (lo t : Nat)
    (R : Fin laneTile.rows → Nat) (C : Fin laneTile.cols → Nat) (A : Fin laneTile.rows → Nat → α)
    (B : Fin laneTile.cols → Nat → α)
    (hrow : ∀ i, env.get (rowAt i) = (R i).toUInt64)
    (hcol : ∀ j, env.get (colAt j) = (C j).toUInt64)
    (ha : ∀ i, read inputs (R i + t).toUInt64 = .ok (A i (lo + t)))
    (hb : ∀ j, read (inputs + 1) (C j + t).toUInt64 = .ok (B j (lo + t)))
    (state : Fin laneTile.slots → α) :
    (dotStep inputs rowAt colAt).eval arithmetic read
        (Env.slots laneTile.slots state (env.push (t := .index) t.toUInt64)) =
      .ok fun σ =>
        arithmetic.fma (A (laneTile.row σ) (lo + t)) (B (laneTile.col σ) (lo + t)) (state σ) := by
  unfold dotStep
  dsimp only
  refine Tiled.eval_outer laneTile arithmetic read _ _ _ state (fun r => A r (lo + t))
    (fun c => B c (lo + t)) (fun r => ?_) (fun c => ?_)
  · simp only [Expr.eval, Env.get_slots_skip, Env.get_push_zero, Env.get_push_succ, hrow, bind,
      Except.bind, IndexOp.eval, pure, Except.pure]
    have := ha r
    simpa only [Nat.toUInt64_eq, UInt64.ofNat_add] using this
  · simp only [Expr.eval, Env.get_slots_skip, Env.get_push_zero, Env.get_push_succ, hcol,
      bind, Except.bind, IndexOp.eval, pure, Except.pure]
    have := hb c
    simpa only [Nat.toUInt64_eq, UInt64.ofNat_add] using this

/-- A lane's new sums from its sums and partials (`update`). -/
def updated (arithmetic : Arithmetic α) (start : Bool) (ρ : Nat) (sum part : α) : α :=
  if start then arithmetic.binary .add sum part
  else if ρ = 0 then part else arithmetic.binary .add sum part

/-- In the scope of `update`, with the round variable holding `ρ < 2 ^ 64`, the state variables
holding `sums` and the round's partial sums `partials` newest, `update start` gives each entry
`updated arithmetic start ρ (sums σ) (partials σ)`: the partial added to the sum, except that
without a start value the first round's partial is the sum. -/
theorem eval_update (start : Bool) (env : Env α stepScope) (ρ : Nat) (hρ : ρ < 2 ^ 64)
    (hround : env.get (Var.skip laneTile.slots .zero) = ρ.toUInt64) (z : α)
    (C R : Fin 4 → UInt64) (partials : Fin laneTile.slots → α) (sums : Fin laneTile.slots → α)
    (hsums : ∀ σ, env.get (Var.slot _ σ) = sums σ) :
    (update start : Body α _ laneTile.slots).eval arithmetic read
        (Env.slots (t := .scalar) laneTile.slots partials
          ((Env.slots (t := .index) laneTile.cols C
            (Env.slots (t := .index) laneTile.rows R env)).push (t := .scalar) z)) =
      .ok fun σ => updated arithmetic start ρ (sums σ) (partials σ) := by
  unfold update
  dsimp only
  rw [Body.eval_bindAll (s := .scalar) arithmetic read _ laneTile.slots _
    (fun σ => updated arithmetic start ρ (sums σ) (partials σ))]
  · simp only [Body.eval, Env.get_slots_slot]
  · intro σ
    unfold updated
    cases start with
    | true =>
      simp only [↓reduceIte, Expr.eval, Env.get_slots_slot, Env.get_slots_skip,
        Env.get_push_succ, hsums, bind, Except.bind, pure, Except.pure]
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, Expr.eval, Env.get_slots_slot,
        Env.get_slots_skip, Env.get_push_succ, hround, hsums, bind, Except.bind, pure,
        Except.pure, Compare.isTrueForIndices]
      by_cases h0 : ρ = 0
      · subst h0; simp
      · have : ¬ UInt64.ofNat ρ = 0 := fun e => h0 (Nat.toUInt64_inj hρ (by decide) (by
          rw [Nat.toUInt64_eq, e]; rfl))
        simp [h0, this]

/-- **A lane's step.** With the reads of the shared arrays giving the operands at the round's
terms, a round's step gives each entry its sum `updated` with its partial sum over the round's
terms. -/
theorem eval_step (h : Representable s) (zero : α) (inputs : Nat) (start : Bool) {b ℓ ρ : Nat}
    (hb : b < tiles s blockTile) (hℓ : ℓ < lanes) (hρ : ρ < rounds s)
    (state : Fin laneTile.slots → α)
    (A : Fin laneTile.rows → Nat → α) (B : Fin laneTile.cols → Nat → α)
    (ha : ∀ (i : Fin laneTile.rows) t, t < terms s ρ →
      read inputs (rowSlot ℓ i.val + t).toUInt64 = .ok (A i (ρ * width + t)))
    (hb' : ∀ (j : Fin laneTile.cols) t, t < terms s ρ →
      read (inputs + 1) (colSlot ℓ j.val + t).toUInt64 = .ok (B j (ρ * width + t))) :
    (step s zero inputs start).eval arithmetic read
        (Env.slots (t := .scalar) laneTile.slots state (Env.stage ρ.toUInt64 (thread lanes b ℓ))) =
      .ok fun σ => updated arithmetic start ρ (state σ) (blockDot arithmetic.fma zero
        (A (laneTile.row σ)) (B (laneTile.col σ)) (ρ * width) (ρ * width + terms s ρ)) := by
  have hρ' : ρ < 2 ^ 64 := by
    have := round_lt hρ; have := h.2.2.2.2.2.2; unfold width at *; omega
  let env : Env α stepScope := Env.slots (t := .scalar) laneTile.slots state (Env.stage ρ.toUInt64
    (thread lanes b ℓ))
  have hA : ThreadAt (Var.skip laneTile.slots (.succ .zero)) env s b ℓ := ⟨hb, hℓ, by
    simp only [env, Env.get_slots_skip]; rfl⟩
  have hround : env.get (Var.skip laneTile.slots .zero) = ρ.toUInt64 := by
    simp only [env, Env.get_slots_skip]; rfl
  have hterms : terms s ρ < 2 ^ 64 := by unfold terms width; split <;> omega
  unfold step
  dsimp only
  rw [Body.eval_bindAll arithmetic read env laneTile.rows _ (fun i => (rowSlot ℓ i).toUInt64) _
    (fun i => eval_rowSlot arithmetic read _ env h hA i)]
  rw [Body.eval_bindAll arithmetic read _ laneTile.cols _ (fun j => (colSlot ℓ j).toUInt64) _
    (fun j => by
      rw [Expr.eval_rename, Env.pull_slots_skip]
      exact eval_colSlot arithmetic read _ env h hA j)]
  simp only [Body.eval, Expr.eval, bind, Except.bind]
  have hcount := eval_count arithmetic read (Env.push (t := .scalar) zero
      (Env.slots (t := .index) laneTile.cols (fun j => (colSlot ℓ j).toUInt64)
        (Env.slots (t := .index) laneTile.rows (fun i => (rowSlot ℓ i).toUInt64) env)))
    (s := s) h (.succ (Var.skip _ (Var.skip _ (Var.skip _ .zero)))) (ρ := ρ)
    (by simp only [Env.get_push_succ, Env.get_slots_skip]; exact hround) hρ
  rw [hcount]
  simp only [Nat.toNat_toUInt64_of_lt hterms, Env.get_push_zero]
  rw [show (0 : UInt64) = (0 : Nat).toUInt64 from rfl,
    iterate_ok _ (fun state t => fun σ => arithmetic.fma (A (laneTile.row σ) (ρ * width + t))
      (B (laneTile.col σ) (ρ * width + t)) (state σ)) (terms s ρ) 0 _
      (fun t _ ht st => eval_dotStep arithmetic read inputs _ _ _ (ρ * width) t
        (fun i => rowSlot ℓ i.val) (fun j => colSlot ℓ j.val) A B
        (fun i => by simp only [Env.get_push_succ, Env.get_slots_skip, Env.get_slots_slot])
        (fun j => by simp only [Env.get_push_succ, Env.get_slots_slot])
        (fun i => ha i t (by omega)) (fun j => hb' j t (by omega)) st)]
  dsimp only
  rw [eval_update arithmetic read start env ρ hρ' hround zero _ _ _ state
    (fun σ => by simp only [env, Env.get_slots_slot])]
  congr 1
  funext σ
  rw [Tiled.foldl_tuple (fun σ a t => arithmetic.fma (A (laneTile.row σ) (ρ * width + t))
    (B (laneTile.col σ) (ρ * width + t)) a)]
  unfold blockDot
  rw [Nat.add_sub_cancel_left, show List.range' (ρ * width) (terms s ρ) =
      (List.range' 0 (terms s ρ)).map (ρ * width + ·) by
    simpa using (List.map_add_range' (a := ρ * width) 0 (terms s ρ) 1).symm, List.foldl_map]

end Step

/-! ## Every entry computes `kernelEntry` -/

section Run

variable {s : Problem} (arithmetic : Arithmetic α) (read : Reader α)

/-- The left operand's values that row `i` of lane `ℓ` of block `b` reads, its row clamped. -/
def leftOf (s : Problem) (load : Nat → UInt64 → α) (b ℓ : Nat) (i : Fin laneTile.rows) (t : Nat) :
    α :=
  load 0 (s.left.address (tileMatrix s blockTile b) (clamp s.m (row s b ℓ i)) t).toUInt64

/-- The right operand's values that column `j` of lane `ℓ` of block `b` reads, its column
clamped. -/
def rightOf (s : Problem) (load : Nat → UInt64 → α) (b ℓ : Nat) (j : Fin laneTile.cols) (t : Nat) :
    α :=
  load 1 (s.right.address (tileMatrix s blockTile b) (clamp s.p (col s b ℓ j)) t).toUInt64

/-- The sums of lane `ℓ` of block `b` after `ρ` rounds. -/
def sums (arithmetic : Arithmetic α) (s : Problem) (zero : α) (start : Bool)
    (load : Nat → UInt64 → α) (b ℓ : Nat) : Nat → Fin laneTile.slots → α
  | 0 => fun σ =>
    if start then load 2 (startAt s b ℓ (laneTile.row σ) (laneTile.col σ)).toUInt64 else zero
  | ρ + 1 => fun σ => updated arithmetic start ρ (sums arithmetic s zero start load b ℓ ρ σ)
      (blockDot arithmetic.fma zero (leftOf s load b ℓ (laneTile.row σ))
        (rightOf s load b ℓ (laneTile.col σ)) (ρ * width) (ρ * width + terms s ρ))

/-- Term `t` of row `i` of lane `ℓ`'s entries is at the shared slot of row `ℓ / 16 + 16 i` and term
`t`. -/
theorem rowSlot_add {ℓ t : Nat} (i : Fin laneTile.rows) :
    rowSlot ℓ i.val + t = slotOf (ℓ / 16 + 16 * i.val, t) := rfl

/-- Term `t` of column `j` of lane `ℓ`'s entries is at the shared slot of column `ℓ % 16 + 16 j` and
term `t`. -/
theorem colSlot_add {ℓ t : Nat} (j : Fin laneTile.cols) :
    colSlot ℓ j.val + t = slotOf (ℓ % 16 + 16 * j.val, t) := rfl

/-- The reads of a step after the round's staging: the shared slots hold the operands at the
round's terms. -/
theorem reads_apply_blockWrites {start : Bool} {load : Nat → UInt64 → α} {b ℓ ρ : Nat}
    (hℓ : ℓ < lanes) (hρ : ρ < rounds s) (shared : Shared α) :
    (∀ (i : Fin laneTile.rows) t, t < terms s ρ →
      reader read (s.need start).size [extent, extent] (apply shared (blockWrites s load b ρ))
        (s.need start).size (rowSlot ℓ i.val + t).toUInt64 =
        .ok (leftOf s load b ℓ i (ρ * width + t))) ∧
    (∀ (j : Fin laneTile.cols) t, t < terms s ρ →
      reader read (s.need start).size [extent, extent] (apply shared (blockWrites s load b ρ))
        ((s.need start).size + 1) (colSlot ℓ j.val + t).toUInt64 =
        .ok (rightOf s load b ℓ j (ρ * width + t))) := by
  have hend := terms_eq hρ
  have hterm : ∀ t, t < terms s ρ → ρ * width + t < s.k := fun t ht => by
    have := Nat.min_le_right ((ρ + 1) * width) s.k; omega
  have hw : ∀ t, t < terms s ρ → t < width := fun t ht => by
    unfold terms width at *; split at ht <;> omega
  have hℓ16 : ℓ / 16 < 16 := by unfold lanes at hℓ; omega
  have hℓ16' : ℓ % 16 < 16 := Nat.mod_lt _ (by decide)
  constructor
  · intro i t ht
    have hi : i.val < 4 := i.isLt
    have hr : ℓ / 16 + 16 * i.val < tileSize := by unfold tileSize; omega
    have hlt : slotOf (ℓ / 16 + 16 * i.val, t) < extent := by
      have := hw t ht
      show (ℓ / 16 + 16 * i.val) * 33 + t < 64 * 33
      unfold width at this; unfold tileSize at hr; omega
    simp only [reader, Nat.lt_irrefl, ↓reduceIte, Nat.sub_self, List.getElem?_cons_zero,
      rowSlot_add]
    rw [Nat.toNat_toUInt64_of_lt (by unfold extent stride tileSize at hlt; omega)]
    simp only [hlt, ↓reduceIte, (apply_blockWrites load b ρ shared hr (hw t ht)).1]
    unfold leftOf row
    rw [clamp_of_lt (hterm t ht), Nat.add_assoc]
  · intro j t ht
    have hj : j.val < 4 := j.isLt
    have hr : ℓ % 16 + 16 * j.val < tileSize := by unfold tileSize; omega
    have hlt : slotOf (ℓ % 16 + 16 * j.val, t) < extent := by
      have := hw t ht
      show (ℓ % 16 + 16 * j.val) * 33 + t < 64 * 33
      unfold width at this; unfold tileSize at hr; omega
    simp only [reader, show ¬ (s.need start).size + 1 < (s.need start).size by omega, ↓reduceIte,
      Nat.add_sub_cancel_left, List.getElem?_cons_succ, List.getElem?_cons_zero, colSlot_add]
    rw [Nat.toNat_toUInt64_of_lt (by unfold extent stride tileSize at hlt; omega)]
    simp only [hlt, ↓reduceIte, (apply_blockWrites load b ρ shared hr (hw t ht)).2]
    unfold rightOf col
    rw [clamp_of_lt (hterm t ht), Nat.add_assoc]

/-- **A round of a block.** Whatever the storage holds, a round takes every lane's sums after `ρ`
rounds to its sums after `ρ + 1`. -/
theorem round_eq (h : Representable s) (zero : α) {start : Bool} {size : Nat → UInt64}
    {load : Nat → UInt64 → α} (hReads : read.Checked (s.need start) size load) {b ρ : Nat}
    (hb : b < tiles s blockTile) (hρ : ρ < rounds s) (shared : Shared α) :
    (program s zero start).round arithmetic read b ρ
        (shared, (List.range lanes).map (sums arithmetic s zero start load b · ρ)) =
      pure (apply shared (blockWrites s load b ρ),
        (List.range lanes).map (sums arithmetic s zero start load b · (ρ + 1))) := by
  refine Program.round_ok arithmetic read (program s zero start) b ρ shared _ _
    (fun ℓ => writesOf s load b ℓ ρ) (fun ℓ hℓ => run_stage arithmetic read h hReads hb hℓ hρ)
    (disjointWrites_blockWrites load b ρ) fun ℓ hℓ => ?_
  obtain ⟨ha, hb'⟩ := reads_apply_blockWrites read (start := start) hℓ hρ shared
  exact eval_step arithmetic _ h zero (s.need start).size start hb hℓ hρ _ _ _ ha hb'

/-- A lane's initial sums: its start values, read at its clamped output indices, or zero. -/
theorem eval_init (h : Representable s) (zero : α) {start : Bool} {size : Nat → UInt64}
    {load : Nat → UInt64 → α} (hReads : read.Checked (s.need start) size load) {b ℓ : Nat}
    (hb : b < tiles s blockTile) (hℓ : ℓ < lanes) :
    (init s zero start).eval arithmetic read (Env.output (thread lanes b ℓ)) =
      .ok (sums arithmetic s zero start load b ℓ 0) := by
  have hA : ThreadAt (Γ := [.index]) .zero (Env.output (α := α) (thread lanes b ℓ)) s b ℓ :=
    ⟨hb, hℓ, rfl⟩
  unfold init
  cases start with
  | true =>
    simp only [↓reduceIte]
    rw [Body.eval_bindAll arithmetic read _ laneTile.slots _
      (fun σ => load 2 (startAt s b ℓ (laneTile.row σ) (laneTile.col σ)).toUInt64)]
    · simp only [Body.eval, Env.get_slots_slot]
      rfl
    · intro σ
      simp only [Expr.eval,
        eval_startAt arithmetic read _ _ h hA (laneTile.row σ).isLt (laneTile.col σ).isLt,
        bind, Except.bind]
      obtain ⟨-, -, hmat, -, -⟩ := tile_lt hb
      obtain ⟨hm0, hp0⟩ := pos_of_tiles (by decide) (by decide) hb
      exact hReads.read_lt (n := s.count) rfl
        (Problem.index_lt hmat (clamp_lt hm0) (clamp_lt hp0)) h.1.1
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, Body.eval, Expr.eval, bind, Except.bind]
    rfl

/-- The stores of lane `ℓ` of block `b`: its entries inside the product, each at its output
index, with its sum. -/
def storesOf (s : Problem) (b ℓ : Nat) (value : Fin laneTile.slots → α) : List (UInt64 × α) :=
  (List.finRange laneTile.slots).filterMap fun σ =>
    if valid s b ℓ σ then some ((outputIndex s b ℓ σ).toUInt64, value σ) else none

/-- For a representable tiling and thread `ℓ` of block `b` below the block count, the program's
stores from the lane's final sums `value` are `storesOf s b ℓ value`: its entries inside the
product, in entry order, each at its output index. -/
theorem eval_stores (h : Representable s) (zero : α) (start : Bool) {b ℓ : Nat}
    (hb : b < tiles s blockTile) (hℓ : ℓ < lanes) (value : Fin laneTile.slots → α) :
    (program s zero start).stores arithmetic read (thread lanes b ℓ) value =
      .ok (storesOf s b ℓ value) := by
  have hA : ThreadAt (Γ := [.index]) .zero (Env.output (α := α) (thread lanes b ℓ)) s b ℓ :=
    ⟨hb, hℓ, rfl⟩
  unfold Program.stores
  simp only [program]
  rw [evalMasked_ok arithmetic read _ _ _ _ (fun σ => decide (valid s b ℓ σ))
    (fun σ => (outputIndex s b ℓ σ).toUInt64)
    (fun σ _ => by
      rw [eval_valid arithmetic read _ _ h hA (laneTile.row σ).isLt (laneTile.col σ).isLt]; rfl)
    (fun σ _ => eval_outputIndex arithmetic read _ _ h hA _ _)]
  simp only [bind, Except.bind, pure, Except.pure, Except.ok.injEq, masked, List.filterMap_map,
    storesOf]
  apply List.filterMap_congr rfl
  intro σ _
  by_cases hv : valid s b ℓ σ <;> simp [hv]

/-- The block partial `u` of entry `σ` of lane `ℓ`. -/
abbrev partOf (arithmetic : Arithmetic α) (s : Problem) (zero : α) (load : Nat → UInt64 → α)
    (b ℓ : Nat) (σ : Fin laneTile.slots) (u : Nat) : α :=
  blockPartial arithmetic.fma zero (leftOf s load b ℓ (laneTile.row σ))
    (rightOf s load b ℓ (laneTile.col σ)) width s.k u

/-- The sums after `r` rounds are the block partials folded in order, from the start value or
the first partial. -/
theorem sums_eq (zero : α) (start : Bool) (load : Nat → UInt64 → α) (b ℓ : Nat)
    (σ : Fin laneTile.slots) : (r : Nat) → r ≤ rounds s →
    sums arithmetic s zero start load b ℓ r σ =
      if start then (List.range' 0 r).foldl (fun acc u =>
          arithmetic.binary .add acc (partOf arithmetic s zero load b ℓ σ u))
        (load 2 (startAt s b ℓ (laneTile.row σ) (laneTile.col σ)).toUInt64)
      else if r = 0 then zero
      else (List.range' 1 (r - 1)).foldl (fun acc u =>
          arithmetic.binary .add acc (partOf arithmetic s zero load b ℓ σ u))
        (partOf arithmetic s zero load b ℓ σ 0)
  | 0, _ => by cases start <;> rfl
  | r + 1, hr => by
    have ih := sums_eq zero start load b ℓ σ r (by omega)
    have hpart : blockDot arithmetic.fma zero (leftOf s load b ℓ (laneTile.row σ))
        (rightOf s load b ℓ (laneTile.col σ)) (r * width) (r * width + terms s r) =
        partOf arithmetic s zero load b ℓ σ r := by
      unfold partOf blockPartial
      rw [terms_eq (by omega)]
    simp only [sums, hpart, ih]
    unfold updated
    cases start with
    | true =>
      simp only [↓reduceIte, List.range'_concat, List.foldl_append, List.foldl_cons,
        List.foldl_nil, Nat.zero_add, Nat.one_mul]
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      by_cases h0 : r = 0
      · subst h0; rfl
      · simp only [h0, ↓reduceIte, Nat.add_sub_cancel, Nat.add_eq_zero_iff, one_ne_zero,
          and_false]
        obtain ⟨q, rfl⟩ : ∃ q, r = q + 1 := ⟨r - 1, by omega⟩
        simp only [Nat.add_sub_cancel, List.range'_concat, List.foldl_append, List.foldl_cons,
          List.foldl_nil, Nat.one_mul, Nat.add_comm 1 q]

/-- The sums after the last round are `kernelEntry` of each entry's row and column. -/
theorem sums_rounds (zero : α) (start : Bool) (load : Nat → UInt64 → α) (b ℓ : Nat)
    (σ : Fin laneTile.slots) :
    sums arithmetic s zero start load b ℓ (rounds s) σ =
      kernelEntry arithmetic.fma (arithmetic.binary .add) zero (leftOf s load b ℓ (laneTile.row σ))
        (rightOf s load b ℓ (laneTile.col σ)) width s.k
        (if start then some (load 2 (startAt s b ℓ (laneTile.row σ) (laneTile.col σ)).toUInt64)
          else none) := by
  rw [sums_eq arithmetic zero start load b ℓ σ _ (Nat.le_refl _)]
  cases start with
  | true => rfl
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, kernelEntry]
    by_cases h0 : rounds s = 0
    · rw [ite_eq_left h0]
      have hk : s.k = 0 := by
        have hcount := blockCount_eq_div_add (show 0 < width by decide) s.k
        unfold rounds at h0
        rw [h0] at hcount
        unfold width at hcount
        split at hcount <;> omega
      unfold rounds at h0
      rw [h0]
      simp only [Nat.zero_sub, List.range'_zero, List.foldl_nil]
      unfold blockPartial blockDot
      rw [hk]
      simp
    · rw [ite_eq_right h0]
      rfl

/-- A lane's stores after the last round are its valid entries with `kernelEntry` of their row and
column. -/
theorem storesOf_sums (zero : α) (start : Bool) (load : Nat → UInt64 → α) (b ℓ : Nat) :
    storesOf s b ℓ (sums arithmetic s zero start load b ℓ (rounds s)) =
      (List.finRange laneTile.slots).filterMap fun σ =>
        if valid s b ℓ σ then
          some ((outputIndex s b ℓ σ).toUInt64,
            entryAt arithmetic zero s start load (outputIndex s b ℓ σ))
        else none := by
  unfold storesOf
  refine List.filterMap_congr rfl fun σ _ => ?_
  by_cases hv : valid s b ℓ σ
  · simp only [hv, ↓reduceIte, Option.some.injEq, Prod.mk.injEq, true_and]
    obtain ⟨hr, hc⟩ := hv
    obtain ⟨hmat, hrow, hcol⟩ :=
        Problem.matrix_row_col_index (s := s) (b := tileMatrix s blockTile b) hr hc
    rw [sums_rounds]
    unfold entryAt outputIndex
    rw [hmat, hrow, hcol]
    have hstart : startAt s b ℓ (laneTile.row σ) (laneTile.col σ) =
        s.index (tileMatrix s blockTile b) (row s b ℓ (σ.val / 4)) (col s b ℓ (σ.val % 4)) := by
      unfold startAt
      rw [clamp_of_lt hr, clamp_of_lt hc]
    unfold leftOf rightOf
    rw [hstart]
    simp only [clamp_of_lt hr, clamp_of_lt hc]
    rfl
  · simp only [hv, ↓reduceIte]

/-- **Every store of a block is `kernelEntry`.** Block `b` below the block count, from any shared
contents, stores exactly the valid entries of its lanes, in lane and entry order, each at its
output index `q` with `kernelEntry` of `q`'s row and column (`entryAt`). -/
theorem runBlock_eq (h : Representable s) (zero : α) (start : Bool) {size : Nat → UInt64}
    {load : Nat → UInt64 → α} (hReads : read.Checked (s.need start) size load) {b : Nat}
    (hb : b < tiles s blockTile) (junk : Shared α) :
    (program s zero start).runBlock arithmetic read b junk =
      pure ((List.range lanes).map fun ℓ => (List.finRange laneTile.slots).filterMap fun σ =>
        if valid s b ℓ σ then
          some ((outputIndex s b ℓ σ).toUInt64,
            entryAt arithmetic zero s start load (outputIndex s b ℓ σ))
        else none).flatten := by
  rw [Program.runBlock_ok arithmetic read (program s zero start) b
    (fun r ℓ => sums arithmetic s zero start load b ℓ r)
    (fun ℓ hℓ => eval_init arithmetic read h zero hReads hb hℓ)
    (fun r hr shared => ⟨_, round_eq arithmetic read h zero hReads hb hr shared⟩)
    (fun ℓ => storesOf s b ℓ (sums arithmetic s zero start load b ℓ (rounds s)))
    (fun ℓ hℓ => eval_stores arithmetic read h zero start hb hℓ _) junk]
  congr 2
  exact List.map_congr_left fun ℓ _ => storesOf_sums arithmetic zero start load b ℓ

end Run

/-! ## Each output entry has one owner -/

section Owner

variable {s : Problem}

/-- **Each output entry has one owner**: two valid entries with the same output index are the same
entry of the same lane of the same block. -/
theorem owner_unique {b b' ℓ ℓ' : Nat} {σ σ' : Fin laneTile.slots}
    (hℓ : ℓ < lanes) (hℓ' : ℓ' < lanes) (hv : valid s b ℓ σ)
    (hv' : valid s b' ℓ' σ') (h : outputIndex s b ℓ σ = outputIndex s b' ℓ' σ') :
    b = b' ∧ ℓ = ℓ' ∧ σ = σ' := by
  obtain ⟨hm, hr, hc⟩ :=
      Problem.matrix_row_col_index (s := s) (b := tileMatrix s blockTile b) hv.1 hv.2
  obtain ⟨hm', hr', hc'⟩ :=
      Problem.matrix_row_col_index (s := s) (b := tileMatrix s blockTile b') hv'.1 hv'.2
  unfold outputIndex at h
  rw [h] at hm hr hc
  have hM : tileMatrix s blockTile b = tileMatrix s blockTile b' := hm.symm.trans hm'
  have hR : row s b ℓ (σ.val / 4) = row s b' ℓ' (σ'.val / 4) := hr.symm.trans hr'
  have hC : col s b ℓ (σ.val % 4) = col s b' ℓ' (σ'.val % 4) := hc.symm.trans hc'
  have hσ := σ.isLt
  have hσ' := σ'.isLt
  change σ.val < 16 at hσ
  change σ'.val < 16 at hσ'
  unfold lanes at hℓ hℓ'
  unfold row tileSize at hR
  unfold col tileSize at hC
  have hTR : tileRow s blockTile b = tileRow s blockTile b' := by omega
  have hTC : tileCol s blockTile b = tileCol s blockTile b' := by omega
  have hI : ℓ / 16 = ℓ' / 16 ∧ σ.val / 4 = σ'.val / 4 := by omega
  have hJ : ℓ % 16 = ℓ' % 16 ∧ σ.val % 4 = σ'.val % 4 := by omega
  refine ⟨?_, by omega, Fin.ext (by omega)⟩
  rw [tile_eq (s := s) (g := blockTile) b, tile_eq (s := s) (g := blockTile) b', hM, hTR, hTC]

/-- **Every output entry has an owner.** -/
theorem owner_exists {q : Nat} (hq : q < s.count) :
    ∃ b < tiles s blockTile, ∃ ℓ < lanes, ∃ σ : Fin laneTile.slots, valid s b ℓ σ ∧
      outputIndex s b ℓ σ = q := by
  obtain ⟨hm, hp, hbq, hr, hcq⟩ := Problem.coordinates_lt hq
  have hd : s.row q / tileSize < tileRows s blockTile := lt_tileRows (g := blockTile) (by decide) hr
  have ha : s.col q / tileSize < across s blockTile := lt_across (g := blockTile) (by decide) hcq
  let tr := s.row q / tileSize
  let tc := s.col q / tileSize
  let b := s.matrix q * (tileRows s blockTile * across s blockTile) + tr * across s blockTile + tc
  obtain ⟨hMb, hTR, hTC, hb⟩ := tile_of (s := s) (g := blockTile) (b := s.matrix q) hd ha
  let ℓ := s.row q % tileSize % 16 * 16 + s.col q % tileSize % 16
  let σ : Fin laneTile.slots := ⟨s.row q % tileSize / 16 * 4 + s.col q % tileSize / 16, by
    change _ < 16; unfold tileSize; omega⟩
  have hrow : row s b ℓ (σ.val / 4) = s.row q := by
    unfold row
    rw [hTR]
    simp only [ℓ, σ]
    unfold tileSize
    omega
  have hcol : col s b ℓ (σ.val % 4) = s.col q := by
    unfold col
    rw [hTC]
    simp only [ℓ, σ]
    unfold tileSize
    omega
  refine ⟨b, hb hbq, ℓ, by simp only [ℓ]; unfold lanes tileSize; omega, σ,
    ⟨by rw [hrow]; exact hr, by rw [hcol]; exact hcq⟩, ?_⟩
  unfold outputIndex
  rw [hMb, hrow, hcol]
  exact Problem.index_eq q

end Owner

/-- **Direct reads are safe for the staged product.** With inputs at least `need` long, every block
below the block count runs without a failed read, from any shared contents. -/
theorem fits (format : TorchLean.Kernel.CUDA.Format) (s : Problem) (start : Bool)
    (h : Representable s) :
    Kernel.Block.Program.Fits (program s (Kernel.CUDA.Format.zero format) start)
    (tiles s blockTile) (s.need start) :=
  fun arithmetic read _ _ hReads _ hb junk =>
    ⟨_, runBlock_eq arithmetic read h (Kernel.CUDA.Format.zero format) start hReads hb junk⟩

/-- **The staged product owns a fresh output.** For a representable tiling, the valid entries of
the lanes of the blocks below the block count write every output entry exactly once, from any
shared contents: each entry is the output index of exactly one valid entry of one lane of one block
(`owner_exists`, `owner_unique`). -/
theorem owns (format : TorchLean.Kernel.CUDA.Format) (s : Problem) (start : Bool)
    (h : Representable s) :
    Kernel.Block.Program.Owns (program s (Kernel.CUDA.Format.zero format) start)
      (tiles s blockTile) s.count (s.need start) := by
  intro arithmetic read size load hReads junk stores hStores
  let entries := (List.range lanes).flatMap fun ℓ => (List.finRange laneTile.slots).map (ℓ, ·)
  have hL : ((List.range (tiles s blockTile)).flatMap fun b => (stores b).map fun entry =>
      entry.1.toNat) =
      (List.range (tiles s blockTile)).flatMap fun b => (entries.filterMap fun e =>
        if valid s b e.1 e.2 then
          some ((outputIndex s b e.1 e.2).toUInt64,
            entryAt arithmetic (Kernel.CUDA.Format.zero format) s start load
              (outputIndex s b e.1 e.2))
        else none).map fun entry => entry.1.toNat := by
    simp only [List.flatMap_def]
    refine congrArg List.flatten <| List.map_congr_left fun b hb => ?_
    have hb : b < tiles s blockTile := List.mem_range.mp hb
    have hRun := congrArg ExceptT.run ((hStores b hb).symm.trans
      (runBlock_eq arithmetic read h (Kernel.CUDA.Format.zero format) start hReads hb (junk b)))
    simp only [ExceptT.run_pure, Option.pure_def, Option.some.injEq, Except.ok.injEq] at hRun
    rw [hRun]
    simp only [entries, List.filterMap_flatMap, List.filterMap_map]
    rfl
  rw [hL]
  have hEntries : entries.Nodup := by
    refine List.pairwise_flatMap.mpr ⟨fun ℓ _ => ?_, ?_⟩
    · exact List.pairwise_map.mpr ((List.nodup_finRange _).imp fun hne h => hne (Prod.mk.inj h).2)
    · refine (List.Pairwise.and_mem.mp List.nodup_range).imp ?_
      rintro ℓ ℓ' ⟨-, -, hne⟩ x hx y hy rfl
      simp only [List.mem_map] at hx hy
      obtain ⟨σ, -, rfl⟩ := hx
      obtain ⟨σ', -, hy⟩ := hy
      exact hne (Prod.mk.inj hy).1.symm
  have hmem : ∀ {e : Nat × Fin laneTile.slots}, e ∈ entries ↔ e.1 < lanes := by
    rintro ⟨ℓ, σ⟩
    simp [entries]
  refine Kernel.Thread.perm_range_of_owner h.1.1 hEntries (fun b e => valid s b e.1 e.2)
    (fun b e => outputIndex s b e.1 e.2) _ (fun b hb e _ hv => ?_) (fun q hq => ?_)
    (fun b hb b' hb' e he e' he' hv hv' hq => ?_)
  · obtain ⟨-, -, hm, -, -⟩ := tile_lt (g := blockTile) hb
    exact Problem.index_lt hm hv.1 hv.2
  · obtain ⟨b, hb, ℓ, hℓ, σ, hv, hq⟩ := owner_exists hq
    exact ⟨b, hb, (ℓ, σ), hmem.mpr hℓ, hv, hq⟩
  · obtain ⟨hbb, hℓ, hσ⟩ := owner_unique (hmem.mp he) (hmem.mp he') hv hv' hq
    exact ⟨hbb, Prod.ext hℓ hσ⟩

/-- The CUDA source of the staged product, when the tiling is representable and the product has
at least as many entries as the kernel has threads, which the native launch requires. -/
def source (format : TorchLean.Kernel.CUDA.Format) (s : Problem) (start : Bool) :
    Except String TorchLean.Kernel.CUDA.Source :=
  if workers s ≤ s.count then
    if h : Representable s then
      Kernel.CUDA.Block.source format
          (program s (Kernel.CUDA.Format.zero format) start) (tiles s blockTile)
        (s.need start) (fits format s start h) s.count (owns format s start h)
    else .error "rgemm: the staged tiling does not fit the shape"
  else .error "rgemm: the staged kernel has more threads than the product has entries"

/-- **The emitted staged text computes the reproducible product.** For a representable tiling the
generated source denotes a block-level execution relation (`Kernel.CUDA.Block.Denotes`) under which,
when the inputs hold at least `need` scalars and the logical thread count is the program's, every
block has one outcome, from any locals and any shared contents: a block below the block count stores
exactly the valid entries of its lanes, in lane and entry order, each at its output index `q` with
`kernelEntry` of `q`'s row and column (`entryAt`), and a block past it stores nothing, in blocks of
the source's `lanes`, which the native launch reads. By `owns`, a launch of all
`tiles s blockTile` blocks stores every output entry once. The arithmetic, buffers,
launch shape, shared memory, barriers and compilation are the explicit contracts of
`Kernel.CUDA.Block.Denotes`. -/
theorem source_denotes (format : TorchLean.Kernel.CUDA.Format)
    (arithmetic : Arithmetic format.Value)
    (read : Reader format.Value) (size : Nat → UInt64) (load : Nat → UInt64 → format.Value)
    (s : Problem) (start : Bool) (h : Representable s)
    (hRead : ∀ operand, operand < (s.need start).size → ∀ index,
      read operand index = if index ≥ size operand then
        .error (.bounds operand index (size operand).toNat) else .ok (load operand index))
    {generated : TorchLean.Kernel.CUDA.Source} (hSource : source format s start = .ok generated) :
    ∃ R, Kernel.CUDA.Block.Denotes format arithmetic (s.need start).size size
    load generated.text R ∧
      ∀ b < 2 ^ 32, ∀ count locals junk result,
        (∀ operand n, (s.need start)[operand]? = some n → n ≤ size operand) →
        count = (workers s).toUInt64 →
        (R b.toUInt32 generated.lanes.toUInt32 count locals junk result ↔
          result = some (.ok (if b < tiles s blockTile then
            ((List.range lanes).map fun ℓ => (List.finRange laneTile.slots).filterMap fun σ =>
              if valid s b ℓ σ then
                some ((outputIndex s b ℓ σ).toUInt64,
                  entryAt arithmetic (Kernel.CUDA.Format.zero format) s start load
                      (outputIndex s b ℓ σ))
              else none).flatten
            else []))) := by
  unfold source at hSource
  have hfit : workers s ≤ s.count := by
    by_contra hfit
    simp [hfit] at hSource
  simp only [hfit, h, ↓reduceIte, ↓reduceDIte] at hSource
  refine ⟨_, Kernel.CUDA.Block.denotes_source format arithmetic read size load _
      _ _ _ hRead hSource,
    fun b hb32 count locals junk result hExtents hCount => ?_⟩
  have hReads : read.Checked (s.need start) size load := .of hRead hExtents
  have hW64 := h.2.1
  have hpasses :=
      (TorchLean.Kernel.CUDA.Guard.isSatisfied_extentChecks (s.need start) size).mpr hExtents
  have hcount : count = (tiles s blockTile * lanes).toUInt64 := by
    rw [hCount]; rfl
  rw [Kernel.CUDA.Block.source_lanes hSource]
  by_cases hb : b < tiles s blockTile
  · simp only [hb, ↓reduceIte]
    have hR : (program s (Kernel.CUDA.Format.zero format) start).rounds < 2 ^ 64 := by
      show rounds s < 2 ^ 64
      have := h.2.2.2.2.2.2
      have hcount := blockCount_eq_div_add (show 0 < width by decide) s.k
      unfold rounds
      rw [hcount]
      unfold width at *
      split <;> omega
    have hRun := Kernel.CUDA.Block.run_full
        (program s (Kernel.CUDA.Format.zero format) start) arithmetic read b
      (fun r ℓ => sums arithmetic s (Kernel.CUDA.Format.zero format) start load b ℓ r)
      (fun r ℓ => writesOf s load b ℓ r)
      (fun ℓ => storesOf s b ℓ
          (sums arithmetic s (Kernel.CUDA.Format.zero format) start load b ℓ (rounds s)))
      (fun ℓ hℓ => eval_init arithmetic read h _ hReads hb hℓ)
      (fun r hr ℓ hℓ => run_stage arithmetic read h hReads hb hℓ hr)
      (fun r _ => disjointWrites_blockWrites load b r)
      (fun r hr shared ℓ hℓ => by
        obtain ⟨ha, hb'⟩ := reads_apply_blockWrites read (start := start) hℓ hr shared
        exact eval_step arithmetic _ h _ (s.need start).size start hb hℓ hr _ _ _ ha hb')
      (fun ℓ hℓ => eval_stores arithmetic read h _ start hb hℓ _) hR hb32 lanes_pos
      (show lanes < 2 ^ 32 by decide)
      (passes := fun _ => TorchLean.Kernel.CUDA.Guard.isSatisfied
        ((s.need start).toList.zipIdx.map fun (n, i) => (i, n)) size)
      (locals := locals) (junk := junk) (result := result) ⟨hcount, hpasses⟩ (fun ℓ hℓ => by
        have hℓ : ℓ < lanes := hℓ
        show (b * lanes + ℓ).toUInt64 < count
        rw [hcount]
        have hw := thread_lt (s := s) hb hℓ
        unfold workers at hw
        have hW : tiles s blockTile * lanes < 2 ^ 64 := hW64
        rw [Nat.toUInt64_lt_iff (by omega) hW]
        exact hw)
    have hStores : ((List.range lanes).map fun ℓ =>
        storesOf s b ℓ
            (sums arithmetic s (Kernel.CUDA.Format.zero format) start load b ℓ (rounds s))) =
        (List.range lanes).map fun ℓ => (List.finRange laneTile.slots).filterMap fun σ =>
          if valid s b ℓ σ then
            some ((outputIndex s b ℓ σ).toUInt64,
              entryAt arithmetic (Kernel.CUDA.Format.zero format) s start load
                  (outputIndex s b ℓ σ))
          else none :=
      List.map_congr_left fun ℓ _ => storesOf_sums arithmetic _ start load b ℓ
    exact hRun.trans (by rw [program_lanes, hStores])
  · simp only [hb, ↓reduceIte]
    -- Every lane of a block past the block count is past the thread count.
    have hpast : ∀ ℓ < lanes.toUInt32.toNat,
        b.toUInt32.toUInt64 * lanes.toUInt32.toUInt64 + ℓ.toUInt64 ≥ count := by
      intro ℓ hℓ
      have hsize : lanes.toUInt32.toNat = lanes := rfl
      rw [hsize] at hℓ
      have hW : tiles s blockTile * lanes < 2 ^ 64 := hW64
      have hge := Nat.mul_le_mul_right lanes (Nat.le_of_not_lt hb)
      have hthread : b * lanes + ℓ < 2 ^ 64 := by
        show b * 256 + ℓ < 2 ^ 64
        have : ℓ < 256 := hℓ
        omega
      rw [Kernel.CUDA.Block.thread_eq (show lanes < 2 ^ 32 by decide) hb32, hcount, ge_iff_le,
        UInt64.le_iff_toNat_le]
      unfold thread
      rw [Nat.toNat_toUInt64_of_lt hthread, Nat.toNat_toUInt64_of_lt hW]
      omega
    exact Kernel.CUDA.Block.Run.idle_iff (show 0 < lanes.toUInt64.toNat by decide) hpast

end TorchLean.Kernel.Matmul.Staged
