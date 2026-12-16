/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Matmul
public import TorchLean.CUDA.Kernel.Emit.Thread

/-!
# The reproducible matrix product with register tiles

`Matmul.entry` computes one output entry per thread, so every thread reads its own row of the left
operand and its own column of the right one. Here a thread computes a tile of `rows × cols` entries
(`Tile`): at each term it reads `rows` values of the left operand and `cols` of the right one, once,
and runs the fused multiply-add of each of its `rows * cols` entries. Each entry keeps its own
partial sum per block of 32 terms and its own running sum, so it is computed by exactly the
operations of `kernelEntry`, in their order (`run_eq`).

The threads cover the output in tiles: thread `w` takes matrix `w / (T_r T_c)`, tile row
`w / T_c % T_r` and tile column `w % T_c`, where `T_r` and `T_c` count the tiles down and across.
Its slot `(i, j)` is row `rows` times its tile row plus `i` and column its tile column plus
`j T_c`, so that neighbouring threads read neighbouring columns. Slots past the last row or column
read a clamped row or column, so that every read stays inside the operand, and are not stored.
-/

@[expose] public section

namespace TorchLean.Kernel.Matmul.Tiled

open TorchLean.Kernel

open Thread FloatLib.Numerics.BlockedDot

variable {α : Type}

/-! ## A tuple of partial sums -/

section Dot

variable {Γ : List Ty} (g : Tile) (s : Problem)

/-- One fused multiply-add per slot of a tile, each on the slot's own sum: bind the `rows` values
`left i`, then the `cols` values `right j`, then give slot `σ` the sum
`fma (left (row σ)) (right (col σ)) (sum σ)`. The sums are the newest tuple of the scope. -/
def outer {Δ : List Ty} (left : Fin g.rows → Expr α (tuple .scalar g.slots ++ Δ) .scalar)
    (right : Fin g.cols → Expr α (tuple .scalar g.slots ++ Δ) .scalar) :
    Body α (tuple .scalar g.slots ++ Δ) g.slots :=
  Body.bindAll g.rows left
    (Body.bindAll g.cols (fun j => (right j).rename (Var.skip g.rows))
      (Body.bindAll g.slots (fun σ => .fma (.var (Var.skip g.cols (Var.slot _ (g.row σ))))
          (.var (Var.slot _ (g.col σ)))
          (.var (Var.skip g.cols (Var.skip g.rows (Var.slot _ σ)))))
        (.result fun σ => Var.slot _ σ)))

/-- One term of the partial sums of a tile: read `rows` values of the left operand and `cols` of
the right one at term `base + t`, then one fused multiply-add per slot (`outer`). -/
def dotStep (rowAt : Fin g.rows → Var Γ .index) (colAt : Fin g.cols → Var Γ .index)
    (base : Expr α Γ .index) : Body α (tuple .scalar g.slots ++ .index :: Γ) g.slots :=
  let up : Renaming Γ (tuple .scalar g.slots ++ .index :: Γ) := fun v => Var.skip _ (.succ v)
  let term : Expr α (tuple .scalar g.slots ++ .index :: Γ) .index :=
    plus (base.rename up) (.var (Var.skip _ .zero))
  outer g (fun i => .load 0 (plus (.var (up (rowAt i))) (times term (lit s.left.inner))))
    (fun j => .load 1 (plus (.var (up (colAt j))) (times term (lit s.right.inner))))

/-- The partial sums of the terms `[base, base + count)` of every slot, from `zero`, then `rest`
with them in scope. -/
def dot {n : Nat} (rowAt : Fin g.rows → Var Γ .index) (colAt : Fin g.cols → Var Γ .index)
    (zero : Var Γ .scalar) (base : Expr α Γ .index) (count : Nat)
    (rest : Body α (tuple .scalar g.slots ++ Γ) n) : Body α Γ n :=
  .loop (lit count) (fun _ => zero) (dotStep g s rowAt colAt base) rest

end Dot

end TorchLean.Kernel.Matmul.Tiled

namespace TorchLean.Kernel

variable {α : Type} {Γ : List Ty}

/-- Looking past a pushed tuple and one more binding recovers the environment below them. -/
@[simp] theorem Env.pull_slots_push {s t : Ty} {k : Nat} (values : Fin k → s.Value α)
    (env : Env α Γ) (x : t.Value α) :
    (Env.slots k values (env.push x)).pull (fun v => Var.skip k (.succ v)) = env := by
  apply congrArg (@Env.mk α Γ)
  funext u v
  change (Env.slots k values (env.push x)).get (Var.skip k (.succ v)) = env.get v
  rw [Env.get_slots_skip]
  rfl

end TorchLean.Kernel

namespace TorchLean.Kernel.Matmul.Tiled

open TorchLean.Kernel

open Thread FloatLib.Numerics.BlockedDot

variable {α : Type}

section Dot

variable {Γ : List Ty} (g : Tile) (s : Problem)

/-- A fold over tuples that updates each component from itself is the fold of that component. -/
theorem foldl_tuple {β ι : Type} {k : Nat} (f : Fin k → β → ι → β) (l : List ι)
    (init : Fin k → β) (σ : Fin k) :
    (l.foldl (fun state i => fun τ => f τ (state τ) i) init) σ =
      l.foldl (fun a i => f σ a i) (init σ) :=
  (List.foldl_hom (fun state : Fin k → β => state σ) fun _ _ => rfl).symm

variable (arithmetic : Arithmetic α) (read : Reader α)

/-- `outer` advances every slot's sum by its own fused multiply-add of its row's and its column's
values. -/
theorem eval_outer {Δ : List Ty} (left : Fin g.rows → Expr α (tuple .scalar g.slots ++ Δ) .scalar)
    (right : Fin g.cols → Expr α (tuple .scalar g.slots ++ Δ) .scalar) (env : Env α Δ)
    (state : Fin g.slots → α) (A : Fin g.rows → α) (B : Fin g.cols → α)
    (ha : ∀ i, (left i).eval arithmetic read (Env.slots g.slots state env) = .ok (A i))
    (hb : ∀ j, (right j).eval arithmetic read (Env.slots g.slots state env) = .ok (B j)) :
    (outer g left right).eval arithmetic read (Env.slots g.slots state env) =
      .ok fun σ => arithmetic.fma (A (g.row σ)) (B (g.col σ)) (state σ) := by
  unfold outer
  rw [Body.eval_bindAll arithmetic read _ g.rows _ A _ ha,
    Body.eval_bindAll arithmetic read _ g.cols _ B _ fun j => by
      rw [Expr.eval_rename, Env.pull_slots_skip]; exact hb j,
    Body.eval_bindAll arithmetic read _ g.slots _
      (fun σ => arithmetic.fma (A (g.row σ)) (B (g.col σ)) (state σ))]
  · simp only [Body.eval, Env.get_slots_slot]
  · intro σ
    simp only [Expr.eval, Env.get_slots_slot, Env.get_slots_skip, bind, Except.bind, pure,
      Except.pure]

/-- One step of `dot` at term `lo + i` reads that term of each row and column and advances every
slot's partial sum by its own fused multiply-add. -/
theorem eval_dotStep (rowAt : Fin g.rows → Var Γ .index) (colAt : Fin g.cols → Var Γ .index)
    (base : Expr α Γ .index) (env : Env α Γ) (lo i : Nat) (R : Fin g.rows → Nat)
    (C : Fin g.cols → Nat) (A : Fin g.rows → Nat → α) (B : Fin g.cols → Nat → α)
    (hbase : base.eval arithmetic read env = .ok lo.toUInt64)
    (hrow : ∀ i, env.get (rowAt i) = (R i).toUInt64)
    (hcol : ∀ j, env.get (colAt j) = (C j).toUInt64)
    (ha : ∀ r, read 0 (R r + (lo + i) * s.left.inner).toUInt64 = .ok (A r (lo + i)))
    (hb : ∀ c, read 1 (C c + (lo + i) * s.right.inner).toUInt64 = .ok (B c (lo + i)))
    (state : Fin g.slots → α) :
    (dotStep g s rowAt colAt base).eval arithmetic read
        (Env.slots g.slots state (env.push (t := .index) i.toUInt64)) =
      .ok fun σ => arithmetic.fma (A (g.row σ) (lo + i)) (B (g.col σ) (lo + i)) (state σ) := by
  unfold dotStep
  dsimp only
  refine eval_outer g arithmetic read _ _ _ state (fun r => A r (lo + i)) (fun c => B c (lo + i))
    ?_ ?_
  · intro r
    simp only [Expr.eval, Expr.eval_rename, Env.pull_slots_push, hbase, Env.get_slots_skip,
      Env.get_push_zero, Env.get_push_succ, hrow, bind, Except.bind, IndexOp.eval, pure,
      Except.pure]
    have := ha r
    simpa only [Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul] using this
  · intro c
    simp only [Expr.eval, Expr.eval_rename, Env.pull_slots_push, hbase, Env.get_slots_skip,
      Env.get_push_zero, Env.get_push_succ, hcol, bind, Except.bind, IndexOp.eval, pure,
      Except.pure]
    have := hb c
    simpa only [Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul] using this

/-- `dot` gives every slot the partial sum `blockDot` of its row and column over its terms. -/
theorem eval_dot {n : Nat} (rowAt : Fin g.rows → Var Γ .index) (colAt : Fin g.cols → Var Γ .index)
    (zero : Var Γ .scalar) (base : Expr α Γ .index) (count : Nat)
    (rest : Body α (tuple .scalar g.slots ++ Γ) n) (env : Env α Γ) (lo : Nat)
    (R : Fin g.rows → Nat) (C : Fin g.cols → Nat) (A : Fin g.rows → Nat → α)
    (B : Fin g.cols → Nat → α)
    (hbase : base.eval arithmetic read env = .ok lo.toUInt64)
    (hrow : ∀ i, env.get (rowAt i) = (R i).toUInt64)
    (hcol : ∀ j, env.get (colAt j) = (C j).toUInt64) (hcount : count < 2 ^ 64)
    (ha : ∀ r t, lo ≤ t → t < lo + count →
      read 0 (R r + t * s.left.inner).toUInt64 = .ok (A r t))
    (hb : ∀ c t, lo ≤ t → t < lo + count →
      read 1 (C c + t * s.right.inner).toUInt64 = .ok (B c t)) :
    (dot g s rowAt colAt zero base count rest).eval arithmetic read env =
      rest.eval arithmetic read (Env.slots g.slots (fun σ => blockDot arithmetic.fma
        (env.get zero) (A (g.row σ)) (B (g.col σ)) lo (lo + count)) env) := by
  unfold dot
  simp only [Body.eval, Expr.eval, bind, Except.bind, Nat.toNat_toUInt64_of_lt hcount]
  rw [show (0 : UInt64) = (0 : Nat).toUInt64 from rfl,
    iterate_ok _ (fun state i => fun σ =>
      arithmetic.fma (A (g.row σ) (lo + i)) (B (g.col σ) (lo + i)) (state σ)) count 0 _
      (fun i _ hi state => eval_dotStep g s arithmetic read rowAt colAt base env lo i R C A B
        hbase hrow hcol (fun r => ha r (lo + i) (by omega) (by omega))
        (fun c => hb c (lo + i) (by omega) (by omega)) state)]
  dsimp only
  congr 2
  funext σ
  rw [foldl_tuple (fun σ a i => arithmetic.fma (A (g.row σ) (lo + i)) (B (g.col σ) (lo + i)) a)]
  unfold blockDot
  rw [Nat.add_sub_cancel_left, show List.range' lo count = (List.range' 0 count).map (lo + ·) by
    simpa using (List.map_add_range' (a := lo) 0 count 1).symm, List.foldl_map]

end Dot

/-! ## The program -/

section Program

variable (s : Problem) (g : Tile)

/-- Row `i` of thread `w`'s tile: thread `w` computes tile `w` (`tiles`). -/
def row (w i : Nat) : Nat := tileRow s g w * g.rows + i

/-- Column `j` of thread `w`'s tile: neighbouring threads have neighbouring columns. -/
def col (w j : Nat) : Nat := tileCol s g w + j * across s g

/-- Whether slot `σ` of thread `w` is an output entry. -/
def valid (w : Nat) (σ : Fin g.slots) : Prop :=
  row s g w (g.row σ) < s.m ∧ col s g w (g.col σ) < s.p

/-- Whether a slot of a thread is an output entry is decidable. -/
instance (w : Nat) (σ : Fin g.slots) : Decidable (valid s g w σ) :=
  inferInstanceAs (Decidable (_ ∧ _))

/-- The output index of slot `σ` of thread `w`. -/
def output (w : Nat) (σ : Fin g.slots) : Nat :=
  s.index (tileMatrix s g w) (row s g w (g.row σ)) (col s g w (g.col σ))

/-- The output index of slot `(i, j)` of thread `w`, its row and column clamped: where its start
value is. -/
def startAt (w i j : Nat) : Nat :=
  s.index (tileMatrix s g w) (clamp s.m (row s g w i)) (clamp s.p (col s g w j))

namespace Index

/-- The thread index. -/
abbrev thread : Expr α [.index] .index := .var .zero

/-- `row`. -/
def row (i : Nat) : Expr α [.index] .index :=
  plus (times (Matmul.Index.tileRow s g thread) (lit g.rows)) (lit i)

/-- `col`. -/
def col (j : Nat) : Expr α [.index] .index :=
  plus (Matmul.Index.tileCol s g thread) (times (lit j) (lit (across s g)))

/-- Where row `i` of the tile starts in the left operand. -/
def rowAt (i : Nat) : Expr α [.index] .index :=
  Matmul.Index.start s.left (Matmul.Index.tileMatrix s g thread)
    (Matmul.Index.clamp s.m (row s g i))

/-- Where column `j` of the tile starts in the right operand. -/
def colAt (j : Nat) : Expr α [.index] .index :=
  Matmul.Index.start s.right (Matmul.Index.tileMatrix s g thread)
    (Matmul.Index.clamp s.p (col s g j))

/-- `startAt`. -/
def startAt (i j : Nat) : Expr α [.index] .index :=
  Matmul.Index.index s (Matmul.Index.tileMatrix s g thread) (Matmul.Index.clamp s.m (row s g i))
    (Matmul.Index.clamp s.p (col s g j))

/-- `output`. -/
def output (i j : Nat) : Expr α [.index] .index :=
  Matmul.Index.index s (Matmul.Index.tileMatrix s g thread) (row s g i) (col s g j)

/-- `valid`. -/
def valid (i j : Nat) : Expr α [.index] .predicate := Matmul.Index.inside s (row s g i) (col s g j)

end Index

/-- Add each slot's partial sum to its running sum: the partials are the newest tuple, the sums
the one below it. -/
def addAll {Γ : List Ty} :
    Body α (tuple .scalar g.slots ++ (tuple .scalar g.slots ++ Γ)) g.slots :=
  Body.bindAll g.slots (fun σ => .binary .add (.var (Var.skip _ (Var.slot _ σ)))
    (.var (Var.slot _ σ))) (.result fun σ => Var.slot _ σ)

/-- One full block of every slot: its partial sum over the 32 terms of block `u + first`, where
`u` is the loop counter, added to the slot's running sum. -/
def step (first : Nat) {Γ : List Ty} (rowAt : Fin g.rows → Var Γ .index)
    (colAt : Fin g.cols → Var Γ .index) (zeroAt : Var Γ .scalar) :
    Body α (tuple .scalar g.slots ++ .index :: (tuple .scalar g.slots ++ Γ)) g.slots :=
  let up : Renaming Γ (tuple .scalar g.slots ++ .index :: (tuple .scalar g.slots ++ Γ)) :=
    fun v => Var.skip _ (.succ (Var.skip _ v))
  dot g s (fun i => up (rowAt i)) (fun j => up (colAt j)) (up zeroAt)
    (times (plus (.var (Var.skip _ .zero)) (lit first)) (lit 32)) 32 (addAll g)

/-- The short last block, if any, added to every slot's running sum. -/
def tail (first : Nat) {Γ : List Ty} (rowAt : Fin g.rows → Var Γ .index)
    (colAt : Fin g.cols → Var Γ .index) (zeroAt : Var Γ .scalar) :
    Body α (tuple .scalar g.slots ++ (tuple .scalar g.slots ++ Γ)) g.slots :=
  if 0 < s.k % 32 ∧ first ≤ s.k / 32 then
    let up : Renaming Γ (tuple .scalar g.slots ++ (tuple .scalar g.slots ++ Γ)) :=
      fun v => Var.skip _ (Var.skip _ v)
    dot g s (fun i => up (rowAt i)) (fun j => up (colAt j)) (up zeroAt) (lit (s.k / 32 * 32))
      (s.k % 32) (addAll g)
  else .result fun σ => Var.slot _ σ

/-- From the running sums in scope: the full blocks from `first` on, then the short last block. -/
def sums (first : Nat) {Γ : List Ty} (rowAt : Fin g.rows → Var Γ .index)
    (colAt : Fin g.cols → Var Γ .index) (zeroAt : Var Γ .scalar) :
    Body α (tuple .scalar g.slots ++ Γ) g.slots :=
  .loop (lit (s.k / 32 - first)) (fun σ => Var.slot _ σ) (step s g first rowAt colAt zeroAt)
    (tail s g first rowAt colAt zeroAt)

/-- The sums of every slot of a tile, from the start values or the first block, over the full
blocks, then the short last block: `kernelEntry` per slot (`eval_blocks`). -/
def blocks (start : Bool) {Γ : List Ty} (rowAt : Fin g.rows → Var Γ .index)
    (colAt : Fin g.cols → Var Γ .index) (zeroAt : Var Γ .scalar)
    (startAt : Fin g.slots → Expr α Γ .index) : Body α Γ g.slots :=
  if start then Body.bindAll g.slots (fun σ => .load 2 (startAt σ)) (sums s g 0 rowAt colAt zeroAt)
  else dot g s rowAt colAt zeroAt (lit 0) (min 32 s.k) (sums s g 1 rowAt colAt zeroAt)

/-- The tiled program of the product of shape `s` with `g`-tiles, continuing from input 2 when
`start` is set. -/
def program (zero : α) (start : Bool) : Thread.Program α (List (UInt64 × α)) where
  slots := g.slots
  body :=
    Body.bindAll g.rows (fun i => Index.rowAt s g i)
      (Body.bindAll g.cols (fun j => (Index.colAt s g j).rename (Var.skip g.rows))
        (.bind (.scalar zero)
          (blocks s g start (fun i => .succ (Var.skip g.cols (Var.slot _ i)))
            (fun j => .succ (Var.slot _ j)) .zero
            (fun σ => (Index.startAt s g (g.row σ) (g.col σ)).rename
              fun v => .succ (Var.skip g.cols (Var.skip g.rows v))))))
  store := .masked (fun σ => Index.valid s g (g.row σ) (g.col σ))
    (fun σ => Index.output s g (g.row σ) (g.col σ))

/-- The tile fits the shape and the unsigned index arithmetic: positive tile dimensions, and the
thread count, the coordinates of every slot and every address a thread reads or stores below
`2 ^ 64`. The output index of a slot past the last row or column is computed but not stored, and it
may wrap. -/
def Representable : Prop :=
  s.Representable ∧ 0 < g.rows ∧ 0 < g.cols ∧ tiles s g < 2 ^ 64 ∧
    tileRows s g * across s g < 2 ^ 64 ∧ s.m * s.p < 2 ^ 64 ∧ s.m + g.rows < 2 ^ 64 ∧
    s.p + g.cols < 2 ^ 64

/-- Whether a tiling is representable is decidable, so `source` can check it. -/
instance : Decidable (Representable s g) := inferInstanceAs (Decidable (_ ∧ _))

end Program

/-! ## Coordinates -/

section Coordinates

variable {s : Problem} {g : Tile}

/-- The tile columns cover every column of a matrix: `s.p ≤ across s g * g.cols`, for tiles with at
least one column. -/
theorem le_across_mul (hg : 0 < g.cols) : s.p ≤ across s g * g.cols := by
  unfold across
  have h := Nat.lt_mul_div_succ (s.p + g.cols - 1) hg
  rw [Nat.mul_succ] at h
  rw [Nat.mul_comm]
  omega

/-- The slot column `x / across s g` of an output column `x < s.p` is below `g.cols`, for tiles with
at least one column. -/
theorem lt_cols {x : Nat} (hg : 0 < g.cols) (hx : x < s.p) : x / across s g < g.cols := by
  have hA : 0 < across s g := by
    unfold across
    exact Nat.div_pos (by omega) hg
  rw [Nat.div_lt_iff_lt_mul hA, Nat.mul_comm]
  exact Nat.lt_of_lt_of_le hx (le_across_mul hg)

/-- Row `i < g.rows` of the tile of a thread below the thread count is below `s.m + g.rows`, for
tiles with at least one row. -/
theorem row_lt (hg : 0 < g.rows) {w i : Nat} (hw : w < tiles s g) (hi : i < g.rows) :
    row s g w i < s.m + g.rows := by
  obtain ⟨-, -, -, htr, -⟩ := tile_lt hw
  unfold row
  have := Nat.mul_le_mul_right g.rows (show tileRow s g w + 1 ≤ tileRows s g by omega)
  have := tileRows_mul_lt (s := s) hg
  rw [Nat.add_mul, Nat.one_mul] at *
  omega

/-- Column `j < g.cols` of the tile of a thread below the thread count is below `s.p + g.cols`, for
tiles with at least one column. -/
theorem col_lt (hg : 0 < g.cols) {w j : Nat} (hw : w < tiles s g) (hj : j < g.cols) :
    col s g w j < s.p + g.cols := by
  obtain ⟨-, -, -, -, htc⟩ := tile_lt hw
  unfold col
  have := Nat.mul_le_mul_right (across s g) (show j + 1 ≤ g.cols by omega)
  have := across_mul_lt (s := s) hg
  rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm g.cols] at *
  omega

end Coordinates

/-! ## The index arithmetic is exact -/

section Index

variable {s : Problem} {g : Tile} (arithmetic : Arithmetic α) (read : Reader α)

/-- The coordinate bounds a representable tiling gives every thread below the thread count. -/
theorem Representable.bounds (h : Representable s g) {w : Nat} (hw : w < tiles s g) :
    w < 2 ^ 64 ∧ tileRows s g < 2 ^ 64 ∧ across s g < 2 ^ 64 ∧ 0 < s.m ∧ 0 < s.p := by
  obtain ⟨-, hr, hc, hW, hDA, -, -, -⟩ := h
  obtain ⟨hd, ha, -, -, -⟩ := tile_lt hw
  have hd' : tileRows s g ≤ tileRows s g * across s g := Nat.le_mul_of_pos_right _ ha
  have ha' : across s g ≤ tileRows s g * across s g := Nat.le_mul_of_pos_left _ hd
  obtain ⟨hm, hp⟩ := pos_of_tiles hr hc hw
  exact ⟨by omega, by omega, by omega, hm, hp⟩

/-- The thread index expression evaluates to the thread index. -/
theorem eval_thread (w : Nat) :
    (Index.thread : Expr α [.index] .index).eval arithmetic read (Env.output w.toUInt64) =
      .ok w.toUInt64 := rfl

/-- For a representable tiling and a thread `w` below the thread count, the output matrix of its
tile evaluates to `tileMatrix s g w`, for every arithmetic and reader. -/
theorem eval_tileMatrix (h : Representable s g) {w : Nat} (hw : w < tiles s g) :
    (Matmul.Index.tileMatrix s g Index.thread : Expr α [.index] .index).eval arithmetic read
      (Env.output w.toUInt64) = .ok (tileMatrix s g w).toUInt64 :=
  Matmul.eval_tileMatrix arithmetic read _ s g _ w (eval_thread arithmetic read w)
      (Representable.bounds h hw).1
    h.2.2.2.2.1

/-- For a representable tiling and a thread `w` below the thread count, `Index.row s g i` evaluates
to row `row s g w i` of its tile, for every `i`, in unsigned 64-bit arithmetic. -/
theorem eval_row (h : Representable s g) {w : Nat} (hw : w < tiles s g) (i : Nat) :
    (Index.row s g i : Expr α [.index] .index).eval arithmetic read (Env.output w.toUInt64) =
      .ok (row s g w i).toUInt64 := by
  obtain ⟨hw', hd, ha, -, -⟩ := Representable.bounds h hw
  simp only [Index.row, Expr.eval, eval_tileRow arithmetic read _ s g _ w
    (eval_thread arithmetic read w) hw' hd ha, bind, Except.bind, pure, Except.pure, IndexOp.eval]
  simp only [row, Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul]

/-- For a representable tiling and a thread `w` below the thread count, `Index.col s g j` evaluates
to column `col s g w j` of its tile, for every `j`, in unsigned 64-bit arithmetic. -/
theorem eval_col (h : Representable s g) {w : Nat} (hw : w < tiles s g) (j : Nat) :
    (Index.col s g j : Expr α [.index] .index).eval arithmetic read (Env.output w.toUInt64) =
      .ok (col s g w j).toUInt64 := by
  obtain ⟨hw', -, ha, -, -⟩ := Representable.bounds h hw
  simp only [Index.col, Expr.eval, eval_tileCol arithmetic read _ s g _ w
    (eval_thread arithmetic read w) hw' ha, bind, Except.bind, pure, Except.pure, IndexOp.eval]
  simp only [col, Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul]

/-- For a representable tiling, a thread `w` below the thread count and `i < g.rows`, the clamped
row expression evaluates to `clamp s.m (row s g w i)`. -/
theorem eval_clampRow (h : Representable s g) {w : Nat} (hw : w < tiles s g) {i : Nat}
    (hi : i < g.rows) :
    (Matmul.Index.clamp s.m (Index.row s g i) : Expr α [.index] .index).eval arithmetic read
      (Env.output w.toUInt64) = .ok (clamp s.m (row s g w i)).toUInt64 :=
  eval_clamp arithmetic read _ s.m _ _ (eval_row arithmetic read h hw i)
    (by have := row_lt h.2.1 hw hi; have := h.2.2.2.2.2.2.1; omega)
    (by have := h.2.2.2.2.2.2.1; omega)

/-- For a representable tiling, a thread `w` below the thread count and `j < g.cols`, the clamped
column expression evaluates to `clamp s.p (col s g w j)`. -/
theorem eval_clampCol (h : Representable s g) {w : Nat} (hw : w < tiles s g) {j : Nat}
    (hj : j < g.cols) :
    (Matmul.Index.clamp s.p (Index.col s g j) : Expr α [.index] .index).eval arithmetic read
      (Env.output w.toUInt64) = .ok (clamp s.p (col s g w j)).toUInt64 :=
  eval_clamp arithmetic read _ s.p _ _ (eval_col arithmetic read h hw j)
    (by have := col_lt h.2.2.1 hw hj; have := h.2.2.2.2.2.2.2; omega)
    (by have := h.2.2.2.2.2.2.2; omega)

/-- For a representable tiling, a thread `w` below the thread count and `i < g.rows`, `Index.rowAt s
g i` evaluates to where the clamped row `i` of the tile starts in the left operand. -/
theorem eval_rowAt (h : Representable s g) {w : Nat} (hw : w < tiles s g) {i : Nat}
    (hi : i < g.rows) :
    (Index.rowAt s g i : Expr α [.index] .index).eval arithmetic read (Env.output w.toUInt64) =
      .ok (s.left.start (tileMatrix s g w) (clamp s.m (row s g w i))).toUInt64 :=
  eval_start arithmetic read _ s.left _ _ _ _ (eval_tileMatrix arithmetic read h hw)
    (eval_clampRow arithmetic read h hw hi)

/-- For a representable tiling, a thread `w` below the thread count and `j < g.cols`, `Index.colAt s
g j` evaluates to where the clamped column `j` of the tile starts in the right operand. -/
theorem eval_colAt (h : Representable s g) {w : Nat} (hw : w < tiles s g) {j : Nat}
    (hj : j < g.cols) :
    (Index.colAt s g j : Expr α [.index] .index).eval arithmetic read (Env.output w.toUInt64) =
      .ok (s.right.start (tileMatrix s g w) (clamp s.p (col s g w j))).toUInt64 :=
  eval_start arithmetic read _ s.right _ _ _ _ (eval_tileMatrix arithmetic read h hw)
    (eval_clampCol arithmetic read h hw hj)

/-- For a representable tiling, a thread `w` below the thread count and a slot `(i, j)` of the tile,
`Index.startAt s g i j` evaluates to `startAt s g w i j`, the output index of the clamped row
and column, where the start value of the slot is read. -/
theorem eval_startAt (h : Representable s g) {w : Nat} (hw : w < tiles s g) {i j : Nat}
    (hi : i < g.rows) (hj : j < g.cols) :
    (Index.startAt s g i j : Expr α [.index] .index).eval arithmetic read
      (Env.output w.toUInt64) = .ok (startAt s g w i j).toUInt64 :=
  eval_index arithmetic read _ s _ _ _ _ _ _ (eval_tileMatrix arithmetic read h hw)
    (eval_clampRow arithmetic read h hw hi) (eval_clampCol arithmetic read h hw hj)

/-- For a representable tiling and a thread `w` below the thread count, the address of slot `σ`
evaluates to its output index `output s g w σ`. -/
theorem eval_output (h : Representable s g) {w : Nat} (hw : w < tiles s g) (σ : Fin g.slots) :
    (Index.output s g (g.row σ) (g.col σ) : Expr α [.index] .index).eval arithmetic read
      (Env.output w.toUInt64) = .ok (output s g w σ).toUInt64 :=
  eval_index arithmetic read _ s _ _ _ _ _ _ (eval_tileMatrix arithmetic read h hw)
    (eval_row arithmetic read h hw _) (eval_col arithmetic read h hw _)

/-- For a representable tiling and a thread `w` below the thread count, the mask of slot `σ`
evaluates to whether the slot is an output entry (`valid s g w σ`). -/
theorem eval_valid (h : Representable s g) {w : Nat} (hw : w < tiles s g) (σ : Fin g.slots) :
    (Index.valid s g (g.row σ) (g.col σ) : Expr α [.index] .predicate).eval arithmetic read
      (Env.output w.toUInt64) = .ok (decide (valid s g w σ)) := by
  have hr := row_lt h.2.1 hw (g.row σ).isLt
  have hc := col_lt h.2.2.1 hw (g.col σ).isLt
  have hm := h.2.2.2.2.2.2.1
  have hp := h.2.2.2.2.2.2.2
  exact eval_inside arithmetic read _ s _ _ _ _ (eval_row arithmetic read h hw _)
    (eval_col arithmetic read h hw _) (by omega) (by omega) (by omega) (by omega)

end Index

/-! ## Every slot computes `kernelEntry` -/

section Blocks

variable {s : Problem} {g : Tile} (arithmetic : Arithmetic α) (read : Reader α)

/-- With the partial sums `partials` the newest tuple and the running sums `sums` below them,
`addAll` gives each slot `σ` the sum `sums σ + partials σ` of the arithmetic, for every
arithmetic and reader. -/
theorem eval_addAll {Γ : List Ty} (env : Env α Γ) (sums partials : Fin g.slots → α) :
    (addAll g : Body α (tuple .scalar g.slots ++ (tuple .scalar g.slots ++ Γ)) g.slots).eval
      arithmetic read (Env.slots g.slots partials (Env.slots g.slots sums env)) =
      .ok fun σ => arithmetic.binary .add (sums σ) (partials σ) := by
  unfold addAll
  rw [Body.eval_bindAll arithmetic read _ g.slots _
    (fun σ => arithmetic.binary .add (sums σ) (partials σ))]
  · simp only [Body.eval, Env.get_slots_slot]
  · intro σ
    simp only [Expr.eval, Env.get_slots_slot, Env.get_slots_skip, bind, Except.bind, pure,
      Except.pure]

/-- The reads every block of every slot makes, at the terms below `k`. -/
structure Reads {Γ : List Ty} (rowAt : Fin g.rows → Var Γ .index)
    (colAt : Fin g.cols → Var Γ .index) (env : Env α Γ) (R : Fin g.rows → Nat)
    (C : Fin g.cols → Nat) (A : Fin g.rows → Nat → α) (B : Fin g.cols → Nat → α) : Prop where
  /-- Row variable `i` holds where row `i` starts in the left operand, `R i`. -/
  row : ∀ i, env.get (rowAt i) = (R i).toUInt64
  /-- Column variable `j` holds where column `j` starts in the right operand, `C j`. -/
  col : ∀ j, env.get (colAt j) = (C j).toUInt64
  /-- Term `t < s.k` of row `r` reads `A r t` from input 0. -/
  left : ∀ r t, t < s.k → read 0 (R r + t * s.left.inner).toUInt64 = .ok (A r t)
  /-- Term `t < s.k` of column `c` reads `B c t` from input 1. -/
  right : ∀ c t, t < s.k → read 1 (C c + t * s.right.inner).toUInt64 = .ok (B c t)

/-- Under the reads `Reads` of every term below `k`, a loop step at counter `i`, for a full block `i
+ first`, adds to each slot's state the partial sum (`blockDot`, from `zeroAt`) of the block's
32 terms of the slot's row and column. -/
theorem eval_step (first : Nat) {Γ : List Ty} (rowAt : Fin g.rows → Var Γ .index)
    (colAt : Fin g.cols → Var Γ .index) (zeroAt : Var Γ .scalar) (env : Env α Γ)
    (R : Fin g.rows → Nat) (C : Fin g.cols → Nat) (A : Fin g.rows → Nat → α)
    (B : Fin g.cols → Nat → α) (h : Reads (s := s) read rowAt colAt env R C A B)
    (initial : Fin g.slots → α) (i : Nat) (hi : (i + first) * 32 + 32 ≤ s.k)
    (state : Fin g.slots → α) :
    (step s g first rowAt colAt zeroAt).eval arithmetic read
        (Env.slots g.slots state ((Env.slots g.slots initial env).push (t := .index)
          i.toUInt64)) =
      .ok fun σ => arithmetic.binary .add (state σ) (blockDot arithmetic.fma (env.get zeroAt)
        (A (g.row σ)) (B (g.col σ)) ((i + first) * 32) ((i + first) * 32 + 32)) := by
  unfold step
  dsimp only
  rw [eval_dot g s arithmetic read _ _ _ _ 32 _ _ ((i + first) * 32) R C A B]
  · rw [Env.get_slots_skip, Env.get_push_succ, Env.get_slots_skip]
    exact eval_addAll arithmetic read _ state _
  · simp only [Expr.eval, Env.get_slots_skip, Env.get_push_zero, bind, Except.bind, pure,
      Except.pure, IndexOp.eval, Nat.toUInt64_eq, UInt64.ofNat_add, UInt64.ofNat_mul]
  · intro r
    rw [Env.get_slots_skip, Env.get_push_succ, Env.get_slots_skip]
    exact h.row r
  · intro c
    rw [Env.get_slots_skip, Env.get_push_succ, Env.get_slots_skip]
    exact h.col c
  · omega
  · intro r t _ ht
    exact h.left r t (by omega)
  · intro c t _ ht
    exact h.right c t (by omega)

/-- Under the reads `Reads`, `tail` adds to each slot's state the partial sum of the short last
block when the last block is short (`0 < s.k % 32`) and is not the first block taken as the
initial sum (`first ≤ s.k / 32`), and leaves the state unchanged otherwise. -/
theorem eval_tail (first : Nat) {Γ : List Ty} (rowAt : Fin g.rows → Var Γ .index)
    (colAt : Fin g.cols → Var Γ .index) (zeroAt : Var Γ .scalar) (env : Env α Γ)
    (R : Fin g.rows → Nat) (C : Fin g.cols → Nat) (A : Fin g.rows → Nat → α)
    (B : Fin g.cols → Nat → α) (h : Reads (s := s) read rowAt colAt env R C A B)
    (initial state : Fin g.slots → α) :
    (tail s g first rowAt colAt zeroAt).eval arithmetic read
        (Env.slots g.slots state (Env.slots g.slots initial env)) =
      .ok fun σ => if 0 < s.k % 32 ∧ first ≤ s.k / 32 then
        arithmetic.binary .add (state σ) (blockDot arithmetic.fma (env.get zeroAt) (A (g.row σ))
          (B (g.col σ)) (s.k / 32 * 32) (s.k / 32 * 32 + s.k % 32))
      else state σ := by
  unfold tail
  split
  · dsimp only
    rw [eval_dot g s arithmetic read _ _ _ _ _ _ _ (s.k / 32 * 32) R C A B]
    · rw [Env.get_slots_skip, Env.get_slots_skip]
      exact eval_addAll arithmetic read _ state _
    · rfl
    · intro r
      rw [Env.get_slots_skip, Env.get_slots_skip]
      exact h.row r
    · intro c
      rw [Env.get_slots_skip, Env.get_slots_skip]
      exact h.col c
    · omega
    · intro r t _ ht
      exact h.left r t (by omega)
    · intro c t _ ht
      exact h.right c t (by omega)
  · simp only [Body.eval, Env.get_slots_slot]

/-- Under the reads `Reads` and `s.k < 2 ^ 64`, `sums` from the running sums `initial` gives each
slot the left fold over the full blocks from `first` on, each block's partial sum added in turn,
followed by the short last block as in `eval_tail`. -/
theorem eval_sums (first : Nat) {Γ : List Ty} (rowAt : Fin g.rows → Var Γ .index)
    (colAt : Fin g.cols → Var Γ .index) (zeroAt : Var Γ .scalar) (env : Env α Γ)
    (R : Fin g.rows → Nat) (C : Fin g.cols → Nat) (A : Fin g.rows → Nat → α)
    (B : Fin g.cols → Nat → α) (h : Reads (s := s) read rowAt colAt env R C A B)
    (hk : s.k < 2 ^ 64) (initial : Fin g.slots → α) :
    (sums s g first rowAt colAt zeroAt).eval arithmetic read (Env.slots g.slots initial env) =
      .ok fun σ =>
        let run := (List.range' first (s.k / 32 - first)).foldl (fun acc u =>
          arithmetic.binary .add acc (blockDot arithmetic.fma (env.get zeroAt) (A (g.row σ))
            (B (g.col σ)) (u * 32) (u * 32 + 32))) (initial σ)
        if 0 < s.k % 32 ∧ first ≤ s.k / 32 then
          arithmetic.binary .add run (blockDot arithmetic.fma (env.get zeroAt) (A (g.row σ))
            (B (g.col σ)) (s.k / 32 * 32) (s.k / 32 * 32 + s.k % 32))
        else run := by
  unfold sums
  simp only [Body.eval, Expr.eval, bind, Except.bind,
    Nat.toNat_toUInt64_of_lt (n := s.k / 32 - first) (by omega), Env.get_slots_slot]
  rw [show (0 : UInt64) = (0 : Nat).toUInt64 from rfl,
    iterate_ok _ (fun state i => fun σ => arithmetic.binary .add (state σ)
      (blockDot arithmetic.fma (env.get zeroAt) (A (g.row σ)) (B (g.col σ)) ((i + first) * 32)
        ((i + first) * 32 + 32))) _ 0 _
      (fun i _ hi state => eval_step arithmetic read first rowAt colAt zeroAt env R C A B h
        initial i (by
          have := Nat.div_mul_le_self s.k 32
          have : i + first + 1 ≤ s.k / 32 := by omega
          have := Nat.mul_le_mul_right 32 this
          omega) state)]
  dsimp only
  rw [eval_tail arithmetic read first rowAt colAt zeroAt env R C A B h]
  congr 1
  funext σ
  rw [foldl_tuple (fun σ a i => arithmetic.binary .add a (blockDot arithmetic.fma (env.get zeroAt)
    (A (g.row σ)) (B (g.col σ)) ((i + first) * 32) ((i + first) * 32 + 32)))]
  rw [show List.range' first (s.k / 32 - first) =
      (List.range' 0 (s.k / 32 - first)).map (first + ·) by
    simpa using (List.map_add_range' (a := first) 0 (s.k / 32 - first) 1).symm, List.foldl_map]
  simp only [Nat.add_comm first]

/-- **Every slot computes `kernelEntry`.** With each slot's reads succeeding, `blocks` gives slot
`σ` the entry of its row `R (g.row σ)` and column `C (g.col σ)`, from its start value when `start`
is set. -/
theorem eval_blocks (start : Bool) {Γ : List Ty} (rowAt : Fin g.rows → Var Γ .index)
    (colAt : Fin g.cols → Var Γ .index) (zeroAt : Var Γ .scalar)
    (startAt : Fin g.slots → Expr α Γ .index) (env : Env α Γ)
    (R : Fin g.rows → Nat) (C : Fin g.cols → Nat) (A : Fin g.rows → Nat → α)
    (B : Fin g.cols → Nat → α) (X : Fin g.slots → α)
    (h : Reads (s := s) read rowAt colAt env R C A B) (hk : s.k < 2 ^ 64)
    (hstart : start = true → ∀ σ, (Expr.load 2 (startAt σ)).eval arithmetic read env = .ok (X σ)) :
    (blocks s g start rowAt colAt zeroAt startAt).eval arithmetic read env =
      .ok fun σ => kernelEntry arithmetic.fma (arithmetic.binary .add) (env.get zeroAt)
        (A (g.row σ)) (B (g.col σ)) 32 s.k (if start then some (X σ) else none) := by
  unfold blocks
  cases start with
  | true =>
      simp only [↓reduceIte]
      rw [Body.eval_bindAll arithmetic read _ g.slots _ X _ (hstart rfl),
        eval_sums arithmetic read 0 rowAt colAt zeroAt env R C A B h hk]
      congr 1
      funext σ
      rw [kernelEntry_eq_blocks _ _ _ _ _ (by decide : 0 < 32)]
      simp
  | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      rw [eval_dot g s arithmetic read _ _ _ _ _ _ _ 0 R C A B rfl h.row h.col (by omega)
        (fun r t _ ht => h.left r t (by omega)) (fun c t _ ht => h.right c t (by omega)),
        eval_sums arithmetic read 1 rowAt colAt zeroAt env R C A B h hk]
      congr 1
      funext σ
      rw [kernelEntry_eq_blocks _ _ _ _ _ (by decide : 0 < 32)]
      simp

end Blocks

/-! ## Each valid slot writes its own output entry -/

section Output

variable {s : Problem} {g : Tile}

/-- **Each output entry has one owner.** Two valid slots with the same output index are the same
slot of the same thread. -/
theorem owner_unique {w w' : Nat} {σ σ' : Fin g.slots} (hg : 0 < g.rows)
    (hw : w < tiles s g) (hw' : w' < tiles s g) (hv : valid s g w σ) (hv' : valid s g w' σ')
    (h : output s g w σ = output s g w' σ') : w = w' ∧ σ = σ' := by
  obtain ⟨hm, hr, hc⟩ := Problem.matrix_row_col_index (b := tileMatrix s g w) hv.1 hv.2
  obtain ⟨hm', hr', hc'⟩ := Problem.matrix_row_col_index (b := tileMatrix s g w') hv'.1 hv'.2
  unfold output at h
  rw [h] at hm hr hc
  have hM : tileMatrix s g w = tileMatrix s g w' := hm.symm.trans hm'
  have hR : row s g w (g.row σ) = row s g w' (g.row σ') := hr.symm.trans hr'
  have hC : col s g w (g.col σ) = col s g w' (g.col σ') := hc.symm.trans hc'
  obtain ⟨-, ha, -, -, htc⟩ := tile_lt hw
  obtain ⟨-, -, -, -, htc'⟩ := tile_lt hw'
  -- The row splits into tile row and row in the tile.
  have hi := (g.row σ).isLt
  have hi' := (g.row σ').isLt
  unfold row at hR
  have hTR : tileRow s g w = tileRow s g w' := by
    have := congrArg (· / g.rows) hR
    simp only [Nat.mul_comm _ g.rows, Nat.mul_add_div hg, Nat.div_eq_of_lt hi,
      Nat.div_eq_of_lt hi', Nat.add_zero] at this
    exact this
  have hI : (g.row σ).val = (g.row σ').val := by
    rw [hTR] at hR; omega
  -- The column splits into tile column and column in the tile.
  unfold col at hC
  have hTC : tileCol s g w = tileCol s g w' := by
    have := congrArg (· % across s g) hC
    simp only [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt htc, Nat.mod_eq_of_lt htc'] at this
    exact this
  have hJ : (g.col σ).val = (g.col σ').val := by
    rw [hTC] at hC
    have := Nat.eq_of_mul_eq_mul_right ha (show (g.col σ).val * across s g =
      (g.col σ').val * across s g by omega)
    exact this
  refine ⟨?_, ?_⟩
  · rw [tile_eq (s := s) (g := g) w, tile_eq (s := s) (g := g) w', hM, hTR, hTC]
  · apply Fin.ext
    rw [← Nat.div_add_mod σ.val g.cols, ← Nat.div_add_mod σ'.val g.cols]
    rw [show σ.val / g.cols = σ'.val / g.cols from hI,
      show σ.val % g.cols = σ'.val % g.cols from hJ]

/-- **Every output entry has an owner.** -/
theorem owner_exists (hg : 0 < g.rows) (hc : 0 < g.cols) {q : Nat} (hq : q < s.count) :
    ∃ w < tiles s g, ∃ σ : Fin g.slots, valid s g w σ ∧ output s g w σ = q := by
  obtain ⟨hm, hp, hb, hr, hcq⟩ := Problem.coordinates_lt hq
  have hd : s.row q / g.rows < tileRows s g := lt_tileRows hg hr
  have ha : 0 < across s g := by unfold across; exact Nat.div_pos (by omega) hc
  have hj : s.col q / across s g < g.cols := lt_cols hc hcq
  let tr := s.row q / g.rows
  let tc := s.col q % across s g
  let w := s.matrix q * (tileRows s g * across s g) + tr * across s g + tc
  obtain ⟨hMw, hTR, hTC, hw⟩ := tile_of (s := s) (g := g) (b := s.matrix q) hd
    (Nat.mod_lt (s.col q) ha)
  have hσ : (s.row q % g.rows) * g.cols + s.col q / across s g < g.slots := by
    have := Nat.mul_le_mul_right g.cols (show s.row q % g.rows + 1 ≤ g.rows from Nat.mod_lt _ hg)
    rw [Nat.add_mul, Nat.one_mul] at this
    unfold Tile.slots
    omega
  let σ : Fin g.slots := ⟨(s.row q % g.rows) * g.cols + s.col q / across s g, hσ⟩
  have hgr : (g.row σ).val = s.row q % g.rows := by
    simp only [σ]
    rw [Nat.mul_comm, Nat.mul_add_div hc, Nat.div_eq_of_lt hj, Nat.add_zero]
  have hgc : (g.col σ).val = s.col q / across s g := by
    simp only [σ]
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hj]
  have hrow : row s g w (g.row σ) = s.row q := by
    unfold row
    rw [hTR, hgr]
    rw [Nat.mul_comm]
    exact Nat.div_add_mod _ _
  have hcol : col s g w (g.col σ) = s.col q := by
    unfold col
    rw [hTC, hgc]
    rw [Nat.mul_comm]
    exact Nat.mod_add_div _ _
  refine ⟨w, hw hb, σ, ⟨by rw [hrow]; exact hr, by rw [hcol]; exact hcq⟩, ?_⟩
  unfold output
  rw [hMw, hrow, hcol]
  exact Problem.index_eq q

end Output

/-! ## The program's stores -/

section Run

variable {s : Problem} {g : Tile} (arithmetic : Arithmetic α) (read : Reader α)

/-- The scalars of a thread's tile: each slot's entry at its clamped row and column. -/
theorem eval_body (zero : α) (start : Bool) (h : Representable s g) (size : Nat → UInt64)
    (load : Nat → UInt64 → α)
    (hReads : read.Checked (s.need start) size load)
    {w : Nat} (hw : w < tiles s g) :
    (program s g zero start).body.eval arithmetic read (Env.output w.toUInt64) =
      .ok fun σ => kernelEntry arithmetic.fma (arithmetic.binary .add) zero
        (fun t => load 0
          (s.left.address (tileMatrix s g w) (clamp s.m (row s g w (g.row σ))) t).toUInt64)
        (fun t => load 1
          (s.right.address (tileMatrix s g w) (clamp s.p (col s g w (g.col σ))) t).toUInt64)
        32 s.k (if start then some (load 2 (startAt s g w (g.row σ) (g.col σ)).toUInt64)
          else none) := by
  obtain ⟨hCount, hk, hLeft, hRight⟩ := h.1
  obtain ⟨-, -, hb, -, -⟩ := tile_lt hw
  obtain ⟨-, -, -, hm, hp⟩ := Representable.bounds h hw
  unfold program
  dsimp only
  rw [Body.eval_bindAll arithmetic read _ g.rows _
    (fun i => (s.left.start (tileMatrix s g w) (clamp s.m (row s g w i))).toUInt64) _
    (fun i => eval_rowAt arithmetic read h hw i.isLt)]
  rw [Body.eval_bindAll arithmetic read _ g.cols _
    (fun j => (s.right.start (tileMatrix s g w) (clamp s.p (col s g w j))).toUInt64) _
    (fun j => by
      rw [Expr.eval_rename, Env.pull_slots_skip]
      exact eval_colAt arithmetic read h hw j.isLt)]
  simp only [Body.eval, Expr.eval, bind, Except.bind]
  rw [eval_blocks arithmetic read start _ _ _ _ _
    (fun i => s.left.start (tileMatrix s g w) (clamp s.m (row s g w i)))
    (fun j => s.right.start (tileMatrix s g w) (clamp s.p (col s g w j)))
    (fun i t => load 0 (s.left.address (tileMatrix s g w) (clamp s.m (row s g w i)) t).toUInt64)
    (fun j t => load 1 (s.right.address (tileMatrix s g w) (clamp s.p (col s g w j)) t).toUInt64)
    (fun σ => load 2 (startAt s g w (g.row σ) (g.col σ)).toUInt64)]
  · rfl
  · constructor
    · intro i
      simp only [Env.get_push_succ, Env.get_slots_skip, Env.get_slots_slot]
    · intro j
      simp only [Env.get_push_succ, Env.get_slots_slot]
    · intro r t ht
      change read 0 (s.left.address (tileMatrix s g w) (clamp s.m (row s g w r)) t).toUInt64 = _
      exact hReads.read_lt (by cases start <;> rfl)
        (Operand.address_lt_extent s.left hb (clamp_lt hm) ht) hLeft
    · intro c t ht
      change read 1 (s.right.address (tileMatrix s g w) (clamp s.p (col s g w c)) t).toUInt64 = _
      exact hReads.read_lt (by cases start <;> rfl)
        (Operand.address_lt_extent s.right hb (clamp_lt hp) ht) hRight
  · exact hk
  · intro hs σ
    subst hs
    have hlt : startAt s g w (g.row σ) (g.col σ) < s.count :=
      Problem.index_lt hb (clamp_lt hm) (clamp_lt hp)
    have hpull : ∀ (z : α) (C : Fin g.cols → UInt64) (R : Fin g.rows → UInt64),
        ((Env.slots (t := .index) g.cols C (Env.slots (t := .index) g.rows R
          (Env.output (α := α) w.toUInt64))).push (t := .scalar) z).pull
          (fun v => .succ (Var.skip g.cols (Var.skip g.rows v))) = Env.output w.toUInt64 := by
      intro z C R
      apply congrArg (@Env.mk α [.index])
      funext t v
      exact (Env.get_slots_skip (α := α) (s := .index) _ (Var.skip g.rows v) _ C).trans
        (Env.get_slots_skip (α := α) (s := .index) _ v _ R)
    simp only [Expr.eval, Expr.eval_rename, hpull,
      eval_startAt arithmetic read h hw (g.row σ).isLt (g.col σ).isLt, bind, Except.bind]
    exact hReads.read_lt (n := s.count) rfl hlt hCount

/-- **The stores of a thread.** Thread `w` stores exactly its valid slots, in slot order, each at
its output index `q` with `kernelEntry` of `q`'s row and column (`entryAt`). -/
theorem run_eq (zero : α) (start : Bool) (h : Representable s g) (size : Nat → UInt64)
    (load : Nat → UInt64 → α)
    (hReads : read.Checked (s.need start) size load)
    {w : Nat} (hw : w < tiles s g) :
    (program s g zero start).run arithmetic read w.toUInt64 =
      .ok ((List.finRange g.slots).filterMap fun σ =>
        if valid s g w σ then
          some ((output s g w σ).toUInt64, entryAt arithmetic zero s start load (output s g w σ))
        else none) := by
  unfold Thread.Program.run
  rw [eval_body arithmetic read zero start h size load hReads hw]
  dsimp only [program, Thread.Store.run]
  rw [evalMasked_ok arithmetic read _ _ _ _ (fun σ => decide (valid s g w σ))
    (fun σ => (output s g w σ).toUInt64) (fun σ _ => eval_valid arithmetic read h hw σ)
    (fun σ _ => eval_output arithmetic read h hw σ)]
  simp only [bind, Except.bind, pure, Except.pure, Except.ok.injEq, masked, List.filterMap_map]
  apply List.filterMap_congr rfl
  intro σ _
  by_cases hv : valid s g w σ
  · obtain ⟨hm, hr, hc⟩ := Problem.matrix_row_col_index (b := tileMatrix s g w) hv.1 hv.2
    change s.matrix (output s g w σ) = _ at hm
    change s.row (output s g w σ) = _ at hr
    change s.col (output s g w σ) = _ at hc
    simp only [Function.comp_apply, hv, decide_true, ↓reduceIte, Option.some.injEq,
      Prod.mk.injEq, true_and]
    have hs : startAt s g w (σ.val / g.cols) (σ.val % g.cols) = output s g w σ := by
      unfold startAt output
      rw [clamp_of_lt hv.1, clamp_of_lt hv.2]
    unfold entryAt
    rw [hm, hr, hc, clamp_of_lt hv.1, clamp_of_lt hv.2, hs]
  · simp [hv]

end Run

/-- **Direct reads are safe for the tiled product.** With inputs at least `need` long, every thread
below the thread count runs without a failed read. -/
theorem fits (format : TorchLean.Kernel.CUDA.Format) (s : Problem) (g : Tile) (start : Bool)
    (h : Representable s g) :
    (program s g (Kernel.CUDA.Format.zero format) start).Fits (tiles s g).toUInt64
    (s.need start) := by
  intro arithmetic read size load hReads index hIndex
  have hw : index.toNat < tiles s g := by
    have := UInt64.lt_iff_toNat_lt.mp hIndex
    rwa [Nat.toNat_toUInt64_of_lt h.2.2.2.1] at this
  have hIndexEq : index = index.toNat.toUInt64 := by simp [Nat.toUInt64_eq]
  rw [hIndexEq]
  exact ⟨_, run_eq arithmetic read (Kernel.CUDA.Format.zero format) start h size load hReads hw⟩

/-- **The tiled product owns a fresh output.** For a representable tiling, the valid slots of the
threads below the thread count write every output entry exactly once: each entry is the output
index of exactly one valid slot of one thread (`owner_exists`, `owner_unique`). -/
theorem owns (format : TorchLean.Kernel.CUDA.Format) (s : Problem) (g : Tile) (start : Bool)
    (h : Representable s g) :
    (program s g (Kernel.CUDA.Format.zero format) start).Owns (tiles s g).toUInt64 s.count
      (s.need start) := by
  intro arithmetic read size load hReads stores hStores
  have hT := h.2.2.2.1
  rw [Nat.toNat_toUInt64_of_lt hT]
  have hL : ((List.range (tiles s g)).flatMap fun w =>
      (program s g (Kernel.CUDA.Format.zero format) start).store.addresses w.toUInt64
        (stores w.toUInt64)) =
      (List.range (tiles s g)).flatMap fun w => ((List.finRange g.slots).filterMap fun σ =>
        if valid s g w σ then
          some ((output s g w σ).toUInt64,
            entryAt arithmetic (Kernel.CUDA.Format.zero format) s start load (output s g w σ))
        else none).map fun entry => entry.1.toNat := by
    simp only [List.flatMap_def]
    refine congrArg List.flatten <| List.map_congr_left fun w hw => ?_
    have hw : w < tiles s g := List.mem_range.mp hw
    have hRun := (hStores w.toUInt64
      ((Nat.toUInt64_lt_iff (Nat.lt_trans hw hT) hT).mpr hw)).symm.trans
      (run_eq arithmetic read (Kernel.CUDA.Format.zero format) start h size load hReads hw)
    injection hRun with hRun
    rw [hRun]
    rfl
  rw [hL]
  refine Kernel.Thread.perm_range_of_owner h.1.1 (List.nodup_finRange _) (valid s g) (output s g) _
    (fun w hw σ _ hv => ?_) (fun q hq => ?_) (fun w hw w' hw' σ _ σ' _ hv hv' hq => ?_)
  · obtain ⟨-, -, hb, -, -⟩ := tile_lt hw
    exact Problem.index_lt hb hv.1 hv.2
  · obtain ⟨w, hw, σ, hv, hq⟩ := owner_exists h.2.1 h.2.2.1 hq
    exact ⟨w, hw, σ, List.mem_finRange σ, hv, hq⟩
  · exact owner_unique h.2.1 hw hw' hv hv' hq

/-- The CUDA source of the tiled product with `g`-tiles, when the tiling is representable. -/
def source (format : TorchLean.Kernel.CUDA.Format) (s : Problem) (g : Tile) (start : Bool) :
    Except String TorchLean.Kernel.CUDA.Source :=
  if h : Representable s g then
    Kernel.CUDA.Thread.source format (program s g (Kernel.CUDA.Format.zero format) start)
        (tiles s g).toUInt64
      (s.need start) (fits format s g start h) s.count (owns format s g start h)
  else .error "rgemm: the tile does not fit the shape"

/-- **The emitted tiled text computes the reproducible product.** For a representable tiling, a
thread below the logical thread count, when that count is at most `tiles` and the inputs hold
at least `need` scalars, stores exactly its valid slots, in slot order, each at its output index
`q` with `kernelEntry` of `q`'s row and column (`entryAt`); under other launches threads return
before reading. A launch with logical thread count `tiles` whose threads cover every index below
it stores every output entry exactly once (`owns`, `Kernel.CUDA.Thread.launch_owns`); a smaller
count stores fewer. The arithmetic and buffer contents are the explicit contracts of
`Kernel.CUDA.Thread.Denotes`. -/
theorem source_denotes (format : TorchLean.Kernel.CUDA.Format)
    (arithmetic : Arithmetic format.Value)
    (read : Reader format.Value) (size : Nat → UInt64) (load : Nat → UInt64 → format.Value)
    (s : Problem) (g : Tile) (start : Bool) (h : Representable s g)
    (hRead : ∀ operand, operand < (s.need start).size → ∀ index,
      read operand index = if index ≥ size operand then
        .error (.bounds operand index (size operand).toNat) else .ok (load operand index))
    {generated : TorchLean.Kernel.CUDA.Source} (hSource : source format s g start = .ok generated) :
    Kernel.CUDA.Thread.Denotes format arithmetic (s.need start).size size load generated.text
      (fun block blockSize thread count _ =>
        let index := block.toUInt64 * blockSize.toUInt64 + thread.toUInt64
        if index ≥ count then some (.ok [])
        else if TorchLean.Kernel.CUDA.isWithinExtents (tiles s g).toUInt64
            (s.need start) size count then
          some (.ok ((List.finRange g.slots).filterMap fun σ =>
            if valid s g index.toNat σ then
              some ((output s g index.toNat σ).toUInt64,
                entryAt arithmetic (Kernel.CUDA.Format.zero format) s start load
                    (output s g index.toNat σ))
            else none))
        else some (.ok [])) := by
  unfold source at hSource
  simp only [h, ↓reduceDIte] at hSource
  have hD := Kernel.CUDA.Thread.denotes_source format arithmetic read size load
      _ _ _ _ hRead hSource
  rw [TorchLean.Kernel.CUDA.guarded_fits_congr (bound := (tiles s g).toUInt64) hRead
    fun index hIndex hReads =>
      have hw : index.toNat < tiles s g := by
        have := UInt64.lt_iff_toNat_lt.mp hIndex
        rwa [Nat.toNat_toUInt64_of_lt h.2.2.2.1] at this
      have hEq : index.toNat.toUInt64 = index := by rw [Nat.toUInt64_eq, UInt64.ofNat_toNat]
      (congrArg ((program s g (Kernel.CUDA.Format.zero format) start).run arithmetic read)
          hEq).symm.trans
        (run_eq arithmetic read (Kernel.CUDA.Format.zero format) start h size load hReads hw)] at hD
  exact hD

end TorchLean.Kernel.Matmul.Tiled
