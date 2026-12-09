/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Tree.Run
import all TorchLean.CUDA.Tree.Device

/-!
# Expansions of calls

An `Expansion` describes the calls of a recursive function over rows of slots: a call with the
slots of a row makes `calls` calls, and call `j` has the slots `argIndex` and `argValue` at `j`.
`Expansion.expand` unfolds the calls from the roots, one level per depth of the recursion: the
calls of row `k` are consecutive rows of the next level from the sum of the numbers of calls of the
rows before it, and that position is the tag of row `k`. Every level is built by one parallel pass
and a prefix sum of the numbers of calls (Blelloch 1990), as frontiers of graph searches are
expanded on GPUs (Merrill, Garland and Grimshaw 2012). The expansion gives `none` when the levels
would hold more than `capacity` rows or a number of calls or a slot of a call fails.
`Expansion.exists_counts_of_round_eq_some` states what one round computes, which is all that the
hylomorphisms of `Tree.Hylo` and the unfolds of `Tree.Unfold` use. These hold in the arithmetic of
the expansion, any `Kernel.Arithmetic`.

On the device, `Expansion.expandDevice` builds the levels through the private `@[extern]` entry
point `Arena.Handle.expand` of `csrc/libtorch/tree.cpp`: for each level, one launch of the row
kernel of `calls` over the rows, a prefix sum of the numbers of calls, and one launch of the row
kernel of each slot over the calls. Each kernel is compiled at its first launch and held for the
later levels. `Expansion.buildNodes` launches row kernels of node columns on every level as well and
keeps their columns in place of the slots, which is how an unfold builds the arena of its values.
Both keep the levels in device memory as a `Tree.DeviceArena`, of the slots of the expansion or of
the nodes, which a fold reads in place and `DeviceArena.download` copies to the host. They run an
expansion only with a `Scalar` instance whose arithmetic is the expansion's (the premise `native`).
The native expansion is trusted like the fold launches of `Step.runDevice`: the kernels are assumed
to compute the arithmetic of the format of the `Scalar` instance (`ScalarFormat.arithmetic`), and
the tests compare the downloaded levels with those of `Expansion.expand` bit for bit.
-/

@[expose] public section

namespace TorchLean.List

/-- The sum of the first `k` numbers is at most the sum of the first `n` when `k ≤ n`. -/
theorem sum_range_le (c : Nat → Nat) {k n : Nat} (h : k ≤ n) :
    ((List.range k).map c).sum ≤ ((List.range n).map c).sum :=
  ((List.range_sublist.2 h).map c).sum_le_sum fun _ _ => Nat.zero_le _

end TorchLean.List

namespace TorchLean.Tree

variable {α : Type}

/-- The slots of row `k` of a level with `m` index slots and `s` scalar slots, with defaults past
the end of a column. -/
def Arena.Level.slots [Inhabited α] (m s : Nat) (level : Arena.Level α) (k : Nat) :
    Kernel.Env α (slotScope m s) :=
  slotScope.env (fun i => (level.index[i]?.bind (·[k]?)).getD 0)
    (fun j => (level.scalar[j]?.bind (·[k]?)).getD default)

/-- The calls of a recursive function over rows with `m` index slots and `s` scalar slots: a call
with the slots of a row makes `calls` calls, and call `j` has the slots `argIndex` and `argValue`
at `j`. -/
structure Expansion (α : Type) (m s : Nat) where
  /-- The arithmetic of the expressions. -/
  arithmetic : Kernel.Arithmetic α
  /-- The number of inputs that the expressions read. -/
  inputs : Nat
  /-- The number of calls that a call makes, from its slots. -/
  calls : Kernel.Expr α (slotScope m s) .index
  /-- Index slot `i` of call `j`, from `j` and the slots of the caller. -/
  argIndex : Fin m → Kernel.Expr α (rowScope m s) .index
  /-- Scalar slot `i` of call `j`, from `j` and the slots of the caller. -/
  argValue : Fin s → Kernel.Expr α (rowScope m s) .scalar

namespace Expansion

/-- The exclusive prefix sums of the numbers `c 0, ..., c (n - 1)`, with their total. -/
def offsets (c : Nat → Nat) (n : Nat) : Array Nat × Nat :=
  Nat.fold n (fun k _ acc => (acc.1.push acc.2, acc.2 + c k)) (#[], 0)

/-- Entry `k` of the prefix sums is the sum of the numbers before `k`. -/
theorem offsets_eq (c : Nat → Nat) : ∀ n : Nat,
    offsets c n = ((Array.range n).map fun k => ((List.range k).map c).sum,
      ((List.range n).map c).sum)
  | 0 => by simp [offsets]
  | n + 1 => by
    have h : offsets c (n + 1) =
        ((offsets c n).1.push (offsets c n).2, (offsets c n).2 + c n) := by
      simp only [offsets, Nat.fold_succ]
    rw [h, offsets_eq c n, Array.range_succ, Array.map_append, List.range_succ,
      List.map_append, List.sum_append]
    simp

/-- The entries `f k j` for `k < n` and `j < c k`, in this order. -/
def spread {β : Type} (c : Nat → Nat) (f : Nat → Nat → β) (n : Nat) : Array β :=
  (Array.range n).flatMap fun k => (Array.range (c k)).map (f k)

/-- A spread over `n + 1` rows ends with the block of row `n`. -/
theorem spread_succ {β : Type} (c : Nat → Nat) (f : Nat → Nat → β) (n : Nat) :
    spread c f (n + 1) = spread c f n ++ (Array.range (c n)).map (f n) := by
  simp [spread, Array.range_succ]

/-- A spread has as many entries as the numbers add up to. -/
theorem size_spread {β : Type} (c : Nat → Nat) (f : Nat → Nat → β) :
    ∀ n, (spread c f n).size = ((List.range n).map c).sum
  | 0 => by simp [spread, (Array.range_eq_empty_iff (n := 0)).2 rfl]
  | n + 1 => by
    rw [spread_succ, Array.size_append, size_spread c f n, List.range_succ,
      List.map_append, List.sum_append]
    simp

/-- Entry `j` of the block `k` of a spread is at the sum of the sizes of the blocks before. -/
theorem getElem?_spread {β : Type} (c : Nat → Nat) (f : Nat → Nat → β) :
    ∀ {n k j : Nat}, k < n → j < c k →
      (spread c f n)[((List.range k).map c).sum + j]? = some (f k j)
  | 0, _, _, hk, _ => absurd hk (Nat.not_lt_zero _)
  | n + 1, k, j, hk, hj => by
    rw [spread_succ]
    by_cases hkn : k < n
    · have hle : ((List.range (k + 1)).map c).sum ≤ ((List.range n).map c).sum :=
        List.sum_range_le c hkn
      rw [List.range_succ, List.map_append, List.sum_append] at hle
      rw [Array.getElem?_append_left (by rw [size_spread]; simp at hle; omega)]
      exact getElem?_spread c f hkn hj
    · have hk' : k = n := by omega
      subst hk'
      rw [Array.getElem?_append_right (by rw [size_spread]; omega), size_spread]
      simp [hj]

variable {m s : Nat} [Inhabited α]

/-- The numbers of calls of the rows of a frontier, or `none` when one fails. -/
def counts (E : Expansion α m s) (read : Kernel.Reader α) (frontier : Arena.Level α) :
    Option (Array UInt64) :=
  (Array.ofFn fun k : Fin frontier.tag.size =>
    E.calls.eval E.arithmetic read (frontier.slots m s k)).mapM Except.toOption

/-- The values of `e` on the calls of a frontier whose row `k` makes `c k` calls, or `none` when
one fails: entry `j` of the block of row `k` evaluates `e` with `j` and the slots of row `k`. -/
def children (E : Expansion α m s) (read : Kernel.Reader α)
    (frontier : Arena.Level α) (c : Nat → Nat)
    {t : Kernel.Ty} (e : Kernel.Expr α (rowScope m s) t) : Option (Array (t.Value α)) :=
  (spread c (fun k j => e.eval E.arithmetic read
    (Kernel.Env.push (t := .index) j.toUInt64 (frontier.slots m s k))) frontier.tag.size).mapM
    Except.toOption

/-- One round of the expansion: the frontier with the positions of the first calls of its rows as
tags, and the level of all calls, or `none` when a number of calls or a slot of a call fails, or
when the calls are more than `budget`. -/
def round (E : Expansion α m s) (read : Kernel.Reader α) (budget : Nat) (frontier : Arena.Level α) :
    Option (Arena.Level α × Arena.Level α) :=
  (E.counts read frontier).bind fun counts =>
    let c := fun k => (counts[k]?.getD 0).toNat
    let o := offsets c frontier.tag.size
    if o.2 ≤ budget ∧ o.2 < UInt64.size then
      ((Array.finRange m).mapM fun i => E.children read frontier c (E.argIndex i)).bind
        fun index =>
      ((Array.finRange s).mapM fun j => E.children read frontier c (E.argValue j)).bind
        fun scalar =>
      some (⟨o.1.map (·.toUInt64), frontier.index, frontier.scalar⟩,
        ⟨Array.replicate o.2 0, index, scalar⟩)
    else none

/-- The levels of the calls from a frontier on, with at most `budget` rows after the frontier and
at most `fuel` rounds. -/
def expandFrom (E : Expansion α m s) (read : Kernel.Reader α) :
    Nat → Nat → Arena.Level α → Option (List (Arena.Level α))
  | 0, _, _ => none
  | fuel + 1, budget, frontier =>
    if frontier.tag.size = 0 then some []
    else match E.round read budget frontier with
      | none => none
      | some (level, next) =>
        (E.expandFrom read fuel (budget - next.tag.size) next).map (level :: ·)

/-- The levels of the calls from the roots on, or `none` when they would hold more than `capacity`
rows or a number of calls or a slot of a call fails. Every round adds a row, so `capacity + 1`
rounds are enough. -/
def expand (E : Expansion α m s) (read : Kernel.Reader α) (capacity : Nat) (roots : Arena.Level α) :
    Option (List (Arena.Level α)) :=
  if roots.tag.size ≤ capacity then
    E.expandFrom read (capacity + 1) (capacity - roots.tag.size) roots
  else none

/-- The column `e` of the calls of a frontier: entry `first + j` is the value of `e` on call `j`
of the row whose calls start at `first`. -/
theorem exists_eval_eq_getElem_of_children_eq_some {E : Expansion α m s} {read : Kernel.Reader α}
    {frontier : Arena.Level α}
    {c : Nat → Nat} {t : Kernel.Ty} {e : Kernel.Expr α (rowScope m s) t}
    {column : Array (t.Value α)}
    (h : E.children read frontier c e = some column) {k j : Nat} (hk : k < frontier.tag.size)
    (hj : j < c k) :
    ∃ hp : ((List.range k).map c).sum + j < column.size,
      e.eval E.arithmetic read
          (Kernel.Env.push (t := .index) j.toUInt64 (frontier.slots m s k)) =
        .ok column[((List.range k).map c).sum + j] := by
  have hsize := TorchLean.Array.size_of_mapM_some h
  have hget := getElem?_spread c (fun k j => e.eval E.arithmetic read
    (Kernel.Env.push (t := .index) j.toUInt64 (frontier.slots m s k))) hk hj
  obtain ⟨hp, hval⟩ := Array.getElem?_eq_some_iff.1 hget
  have hp' : ((List.range k).map c).sum + j < column.size := by omega
  refine ⟨hp', ?_⟩
  have hv := TorchLean.Array.getElem?_of_mapM_some h _ hp
  rw [hval, Array.getElem?_eq_getElem hp'] at hv
  exact TorchLean.Except.toOption_eq_some_iff.1 hv.symm

/-- A round tags the frontier with the positions of the first calls of its rows, and the next
level holds the slots of the calls of row `k` from that position on. -/
theorem exists_counts_of_round_eq_some {E : Expansion α m s} {read : Kernel.Reader α} {budget : Nat}
    {frontier level next : Arena.Level α} (h : E.round read budget frontier = some (level, next)) :
    ∃ c : Nat → Nat,
      level.tag =
        (Array.range frontier.tag.size).map (fun k => ((List.range k).map c).sum.toUInt64) ∧
      level.index = frontier.index ∧ level.scalar = frontier.scalar ∧
      next.tag.size = ((List.range frontier.tag.size).map c).sum ∧
      ((List.range frontier.tag.size).map c).sum < UInt64.size ∧
      (∀ k, k < frontier.tag.size →
        E.calls.eval E.arithmetic read (frontier.slots m s k) = .ok (c k).toUInt64) ∧
      (∀ k j, k < frontier.tag.size → j < c k →
        (∀ i : Fin m, (E.argIndex i).eval E.arithmetic read
          (Kernel.Env.push (t := .index) j.toUInt64 (frontier.slots m s k)) =
            .ok ((next.index[i]?.bind (·[((List.range k).map c).sum + j]?)).getD 0)) ∧
        (∀ i : Fin s, (E.argValue i).eval E.arithmetic read
          (Kernel.Env.push (t := .index) j.toUInt64 (frontier.slots m s k)) =
            .ok ((next.scalar[i]?.bind (·[((List.range k).map c).sum + j]?)).getD default))) := by
  simp only [round] at h
  obtain ⟨counts, hcounts, h⟩ := Option.bind_eq_some_iff.1 h
  split at h
  case isFalse => cases h
  case isTrue hbound =>
  obtain ⟨index, hindex, h⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨scalar, hscalar, h⟩ := Option.bind_eq_some_iff.1 h
  cases h
  refine ⟨fun k => (counts[k]?.getD 0).toNat, ?_, rfl, rfl, ?_, ?_, ?_, ?_⟩
  · simp [offsets_eq]
  · simp [offsets_eq]
  · simpa [offsets_eq] using hbound.2
  · intro k hk
    have hs := TorchLean.Array.size_of_mapM_some hcounts
    have hk' : k < counts.size := by simp at hs; omega
    have hv := TorchLean.Array.getElem?_of_mapM_some hcounts k (by simpa using hk)
    rw [Array.getElem?_eq_getElem hk'] at hv
    have := TorchLean.Except.toOption_eq_some_iff.1 hv.symm
    simp only [Array.getElem_ofFn] at this
    rw [this]
    simp [hk']
  · intro k j hk hj
    constructor
    · intro i
      have hs := TorchLean.Array.size_of_mapM_some hindex
      have hi : i.1 < index.size := by simp at hs; omega
      have hv := TorchLean.Array.getElem?_of_mapM_some hindex i.1 (by simp)
      rw [Array.getElem?_eq_getElem hi] at hv
      simp only [Array.getElem_finRange, Fin.cast_mk, Fin.eta] at hv
      obtain ⟨hp, hval⟩ := exists_eval_eq_getElem_of_children_eq_some hv.symm hk hj
      rw [hval]
      simp [hi, hp]
    · intro i
      have hs := TorchLean.Array.size_of_mapM_some hscalar
      have hi : i.1 < scalar.size := by simp at hs; omega
      have hv := TorchLean.Array.getElem?_of_mapM_some hscalar i.1 (by simp)
      rw [Array.getElem?_eq_getElem hi] at hv
      simp only [Array.getElem_finRange, Fin.cast_mk, Fin.eta] at hv
      obtain ⟨hp, hval⟩ := exists_eval_eq_getElem_of_children_eq_some hv.symm hk hj
      rw [hval]
      simp [hi, hp]

end Expansion

/-- The levels of the calls from `count` roots, unfolded on the device. The roots are the blocks
`words` and `scalars` of a native handle, whose tags are not read. For each level, the row kernel
`calls` gives the number of calls of every row from its slots, a prefix sum of the numbers gives
the position of the first call of every row, which becomes its tag, and the row kernel
`arguments[p]` gives slot `p` of every call from its number within its row and the slots of the row:
the index slots first, then the scalar slots. The blocks `inputs` are the first `arity` inputs of
every kernel. Without node kernels, returns the handle of all levels, root level first, which
keeps their sizes (`Arena.Handle.sizes`). With node kernels, the row kernel `nodes[p]` gives column
`p` of the node of every row from the position of its first call and its slots: the tag, then
`nodeIndexSlots` index columns and `nodeScalarSlots` scalar columns, and the handle holds these
columns instead.
Returns `none` when a read failed, or when the levels would hold more than `capacity` rows. The
runtime rejects a capacity of `2 ^ 31` or more, blocks or kernels that do not match the slots, and
a count of input blocks other than `arity` or a block that ends in a partial word before it uploads
any.
-/
@[never_extract, extern "torchlean_tree_expand"]
private opaque Arena.Handle.expand (format : UInt32) (descriptor : @& String)
    (width indexSlots scalarSlots count : UInt64) (words scalars : @& ByteArray)
    (calls : @& String) (arguments nodes : @& Array String)
    (nodeIndexSlots nodeScalarSlots : UInt64) (arity : UInt64) (inputs : @& Array ByteArray)
    (capacity : UInt64) : IO (Option Arena.Handle)

namespace Expansion

/-- The largest number of rows of the levels of a device expansion, whose positions the runtime
keeps in 64-bit signed integers and launches over in grids of at most `2 ^ 31` threads. -/
def deviceCapacity : Nat := 2 ^ 31 - 1

variable {m s : Nat} [Inhabited α]

/-- The device expansion from the roots `roots` with the inputs `blocks`, packed by the scalars
`scalar`, whose arithmetic `_native` requires to be the expansion's, and the rendered node kernels
`nodes` of `nodeIndexSlots` index and `nodeScalarSlots` scalar columns, none for the levels of the
calls. -/
-- `_native` ties the device's arithmetic to the expansion's. The body does not use it, which is
-- what unusedArguments reports.
@[nolint unusedArguments]
private def launch [scalar : Kernel.Scalar α] (E : Expansion α m s) (capacity : Nat)
    (roots : Arena.Level α) (blocks : Inputs scalar E.inputs) (nodes : Array String)
    (nodeIndexSlots nodeScalarSlots : Nat) (_native : E.arithmetic = scalar.arithmetic) :
    IO (Option Arena.Handle) := do
  let count := roots.tag.size
  unless roots.index.size == m && roots.scalar.size == s &&
      roots.index.all (·.size == count) && roots.scalar.all (·.size == count) do
    throw <| IO.userError "tree expand: the roots do not have the slots of the expansion"
  unless count < UInt64.size ∧ m < UInt64.size ∧ s < UInt64.size ∧
      nodeIndexSlots < UInt64.size ∧ nodeScalarSlots < UInt64.size ∧ E.inputs < UInt64.size do
    throw <| IO.userError "tree expand: more roots, slots or inputs than 64 bits count"
  let precision := scalar.precision
  unless precision.isSupportedOnGPU do
    throw <| IO.userError "tree expand: the device has no arithmetic for the scalar format"
  let width := precision.bytes
  let calls ← IO.ofExcept (Step.rowSource scalar E.inputs E.calls)
  let index ← IO.ofExcept ((List.finRange m).mapM fun i =>
    Step.rowSource scalar E.inputs (E.argIndex i))
  let value ← IO.ofExcept ((List.finRange s).mapM fun j =>
    Step.rowSource scalar E.inputs (E.argValue j))
  let c : Arena.Columns α := ⟨#[count], roots.tag, roots.index, roots.scalar⟩
  Arena.Handle.expand precision.tag precision.descriptor width.toUInt64 m.toUInt64 s.toUInt64
    count.toUInt64 c.words (c.scalars width) calls (index ++ value).toArray nodes
    nodeIndexSlots.toUInt64 nodeScalarSlots.toUInt64 E.inputs.toUInt64 blocks.blocks
    (min capacity deviceCapacity).toUInt64

/-- The levels of the calls from the roots `roots`, unfolded on the device by `Arena.Handle.expand`
with the row kernels of `calls` and of the slots and the inputs `blocks`, packed by the scalars
`scalar`, as the inputs, and kept in device memory as an arena of `m` index and `s`
scalar slots, whose handle keeps the level sizes. Returns `none` when a read failed, or when the
levels would hold more than `capacity` rows, or more than `deviceCapacity`. Fails when a source
does not render or compile, when the device has no arithmetic for the scalars, or when the roots
do not have `m` index and `s` scalar columns of one entry per row. -/
@[no_expose] def expandBlocks [scalar : Kernel.Scalar α] (E : Expansion α m s) (capacity : Nat)
    (roots : Arena.Level α) (blocks : Inputs scalar E.inputs)
    (native : E.arithmetic = scalar.arithmetic := by rfl) : IO (Option (DeviceArena α)) :=
  Option.map (fun h => DeviceArena.ofHandle h m s) <$> E.launch capacity roots blocks #[] 0 0 native

/-- The levels of the calls from the roots `roots`, unfolded on the device with the arrays
`inputs` as the inputs (`Expansion.expandBlocks`) and kept in device memory as an arena of `m`
index and `s` scalar slots. `DeviceArena.download` copies it to the host, where the tests compare
its levels with `Expansion.expand` at the capacity `min capacity deviceCapacity`. Returns `none`
and fails as `Expansion.expandBlocks` does. -/
@[no_expose] def expandDevice [scalar : Kernel.Scalar α] (E : Expansion α m s) (capacity : Nat)
    (roots : Arena.Level α) (inputs : Array (Array α))
    (native : E.arithmetic = scalar.arithmetic := by rfl) : IO (Option (DeviceArena α)) :=
  E.expandBlocks capacity roots (Inputs.pack scalar E.inputs inputs) native

/-- The nodes of the levels of the calls from the roots `roots`, built on the device by
`Arena.Handle.expand`: on every level, the row kernels of `tag`, `nodeIndex` and `nodeScalar` give
the columns of the node of every row from the position of its first call and its slots. Returns
the node columns of all levels, kept in device memory as an arena of `a` index and `b` scalar
slots, or `none` as `Expansion.expandDevice` does, also when a read of a node kernel failed. -/
@[no_expose] def buildNodes [scalar : Kernel.Scalar α] (E : Expansion α m s) {a b : Nat}
    (capacity : Nat) (roots : Arena.Level α) (inputs : Array (Array α))
    (tag : Kernel.Expr α (rowScope m s) .index)
    (nodeIndex : Fin a → Kernel.Expr α (rowScope m s) .index)
    (nodeScalar : Fin b → Kernel.Expr α (rowScope m s) .scalar)
    (native : E.arithmetic = scalar.arithmetic := by rfl) : IO (Option (DeviceArena α)) := do
  let tag ← IO.ofExcept (Step.rowSource scalar E.inputs tag)
  let index ← IO.ofExcept ((List.finRange a).mapM fun i =>
    Step.rowSource scalar E.inputs (nodeIndex i))
  let value ← IO.ofExcept ((List.finRange b).mapM fun j =>
    Step.rowSource scalar E.inputs (nodeScalar j))
  let handle ← E.launch capacity roots (Inputs.pack scalar E.inputs inputs)
    (#[tag] ++ (index ++ value).toArray) a b native
  return handle.map fun h => DeviceArena.ofHandle h a b

end Expansion

end TorchLean.Tree
