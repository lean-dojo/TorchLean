/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.Replay

/-!
# Replay-Buffer Proofs

The runtime replay buffer behaves as a bounded FIFO queue, the invariant that DQN-style replay
relies on:

- an empty buffer has size zero,
- a push keeps the capacity, so every buffer stays within the capacity it was created with
  (`Buffer.size_le` is part of the buffer),
- a zero-capacity buffer stays empty after a push,
- a push below capacity adds one to the size,
- a push at capacity keeps the size at the capacity by evicting the oldest item,
- the remaining items keep their order, and the pushed item is last.
-/

@[expose] public section

namespace TorchLean
namespace RL
namespace Replay

variable {Item : Type}

/-- Empty replay buffers contain no stored items. -/
@[simp] theorem Buffer.size_items_empty (capacity : Nat) :
    ((Buffer.empty (Item := Item) capacity).items.size) = 0 := by
  simp [Buffer.empty]

/-- Empty replay buffers report size zero through the public `size` helper. -/
@[simp] theorem Buffer.size_empty (capacity : Nat) :
    (Buffer.empty (Item := Item) capacity).size = 0 := by
  simp [Buffer.size]

/-- A push keeps the capacity. -/
@[simp] theorem Buffer.capacity_push (b : Buffer Item) (t : Item) :
    (b.push t).capacity = b.capacity := by
  unfold Buffer.push
  split
  · rfl
  · dsimp only
    split <;> rfl

/-- After a push the buffer holds at most the capacity it had before. -/
theorem Buffer.size_push_le (b : Buffer Item) (t : Item) : (b.push t).size ≤ b.capacity :=
  Buffer.capacity_push b t ▸ (b.push t).size_le

/-- A zero-capacity replay buffer remains empty after any push. -/
@[simp] theorem Buffer.size_items_push_of_capacity_eq_zero
    (b : Buffer Item) (t : Item)
    (hcap : b.capacity = 0) :
    (b.push t).items.size = 0 := by
  simp [Buffer.push, hcap]

/-- If there is room for one more item, `push` increases the size by exactly one. -/
theorem Buffer.size_items_push_of_room
    (b : Buffer Item) (t : Item)
    (hroom : b.items.size + 1 ≤ b.capacity) :
    (b.push t).items.size = b.items.size + 1 := by
  have hcap : b.capacity ≠ 0 := by omega
  simp [Buffer.push, hcap, hroom, Array.size_push]

/--
If the buffer is full and its capacity is positive, `push` keeps the size at the capacity: it
evicts the oldest item and appends the pushed one.
-/
theorem Buffer.size_items_push_of_full
    (b : Buffer Item) (t : Item)
    (hcap : 0 < b.capacity) (hfull : b.items.size = b.capacity) :
    (b.push t).items.size = b.capacity := by
  have hcapNe : b.capacity ≠ 0 := hcap.ne'
  simp [Buffer.push, hcapNe, hfull, Array.size_extract, Array.size_push]

/-- Below capacity, `push` keeps every stored item in order and appends `t`. -/
theorem Buffer.toList_items_push_of_room
    (b : Buffer Item) (t : Item)
    (hroom : b.items.size + 1 ≤ b.capacity) :
    (b.push t).items.toList = b.items.toList ++ [t] := by
  have hcap : b.capacity ≠ 0 := by omega
  simp [Buffer.push, hcap, hroom]

/-- On a full buffer of positive capacity, `push` evicts only the oldest item and appends `t`
after the others, which keep their order. -/
theorem Buffer.toList_items_push_of_full
    (b : Buffer Item) (t : Item)
    (hcap : 0 < b.capacity) (hfull : b.items.size = b.capacity) :
    (b.push t).items.toList = b.items.toList.drop 1 ++ [t] := by
  have hcapNe : b.capacity ≠ 0 := hcap.ne'
  have hlength : 1 ≤ b.items.toList.length := by
    have : b.items.toList.length = b.capacity := by simpa using hfull
    omega
  simp [Buffer.push, hcapNe, hfull, hcap, Array.toList_extract,
    List.drop_append_of_le_length hlength]

end Replay
end RL
end TorchLean
