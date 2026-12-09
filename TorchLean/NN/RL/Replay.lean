/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.Transition
public import TorchLean.Tensor.Random

/-!
# Experience Replay Buffers

A small typed replay buffer for off-policy learning (DQN, Double DQN, DDPG, TD3, SAC and
AlphaZero). A buffer holds items of one type: `TorchLean.RL.Transition` values for the value
learners, with `Fin n` for discrete actions and `Tensor α [d]` for continuous ones, and the
self-play positions of `RL.Search.AlphaZero`. The buffer is a bounded FIFO array, which is enough
for examples, tests and simple training loops. Sampling is a
pure function of `(seed, counter)`, so a run draws the same minibatches each time it is replayed
inside Lean.

Prioritized replay needs a priority tree and importance-sampling weights, and is not implemented
here.

We built the buffer by hand after the replay memory in the Methods of Mnih et al., which keeps the
last $N$ transitions and samples uniformly from them. `push` drops the oldest transition at
capacity, and `sampleRandom` draws with replacement. A draw reduces a 64-bit SplitMix64 word
modulo the size, so over all $2^{64}$ words each index has probability within $2^{-64}$ of
$1/\mathrm{size}$. The FIFO facts are proved in `TorchLean.NN.RL.Replay.Capacity`
(`Buffer.size_items_push_of_full`, `Buffer.toList_items_push_of_full` and the rest). Sampling has no
theorem or test.

References:
- Lin, "Self-Improving Reactive Agents Based on Reinforcement Learning, Planning and Teaching"
  (1992), Machine Learning 8(3-4):293-321, early experience replay:
  https://doi.org/10.1007/BF00992699
- Mnih et al., "Human-level control through deep reinforcement learning" (2015), Nature
  518(7540):529-533, replay memory in Methods: https://doi.org/10.1038/nature14236
- Schaul, Quan, Antonoglou and Silver, "Prioritized Experience Replay" (2015), ICLR 2016:
  https://arxiv.org/abs/1511.05952
-/

@[expose] public section

namespace TorchLean
namespace RL

namespace Replay
open TorchLean.Tensor
variable {Item : Type}

/--
Bounded FIFO replay buffer: at most `capacity` items, oldest first. `empty` and `push` are its
only constructions, so no buffer holds more items than its capacity.

A buffer with `capacity = 0` is disabled: every push leaves it empty.
-/
structure Buffer (Item : Type) where
  /-- Maximum number of items retained. -/
  capacity : Nat
  /-- Stored items, oldest first. -/
  items : Array Item
  /-- The buffer holds at most `capacity` items. -/
  size_le : items.size ≤ capacity

namespace Buffer

/-- Create an empty replay buffer with the requested capacity. -/
def empty (capacity : Nat) : Buffer Item :=
  { capacity := capacity, items := #[], size_le := Nat.zero_le _ }

instance : Inhabited (Buffer Item) := ⟨empty 0⟩

/-- Current number of stored items. -/
def size (b : Buffer Item) : Nat :=
  b.items.size

/-- Dropping the oldest item after a push leaves at most `capacity` items. -/
theorem size_extract_push_le (b : Buffer Item) (t : Item) :
    ((b.items.push t).extract 1 (b.items.push t).size).size ≤ b.capacity := by
  have := b.size_le
  simp only [Array.size_extract, Array.size_push, Nat.min_self]
  omega

/-- Append one item, dropping the oldest one when the buffer is full. -/
def push (b : Buffer Item) (t : Item) :
    Buffer Item :=
  if b.capacity = 0 then
    { b with items := #[], size_le := Nat.zero_le _ }
  else
    let withNew := b.items.push t
    if hRoom : withNew.size ≤ b.capacity then
      { b with items := withNew, size_le := hRoom }
    else
      { b with items := withNew.extract 1 withNew.size, size_le := size_extract_push_le b t }

/-- Push a batch of items in order. -/
def pushMany (b : Buffer Item)
    (ts : Array Item) : Buffer Item :=
  ts.foldl (fun acc t => acc.push t) b

/--
`batchSize` items read in order from index `start`, wrapping around the end of the buffer
(entry `k` is `items[(start + k) % size]`). Tests and simple off-policy examples use it where
reproducibility matters more than random sampling. An empty buffer gives an empty batch.
-/
def sampleContiguous (b : Buffer Item) (start batchSize : Nat) :
    Array Item :=
  if h : b.items.size = 0 then
    #[]
  else
    Id.run do
      let mut out := #[]
      for k in [0:batchSize] do
        out := out.push (b.items[(start + k) % b.items.size]'(Nat.mod_lt _ (Nat.pos_of_ne_zero h)))
      return out

/--
Pseudo-random sample of `batchSize` items, drawn with replacement and determined by
`(seed, counter)`. Draw `k` reads index
`Random.sampleNat (Random.keyOf seed (counter + k)) 0 size`, an integer computation
with no rounding.

The result pairs the batch with the next counter, `counter + batchSize`, which the caller passes
to the following call. An empty buffer gives an empty batch and the counter unchanged.
-/
def sampleRandom (b : Buffer Item) (seed counter batchSize : Nat) :
    Nat × Array Item :=
  if h : b.items.size = 0 then
    (counter, #[])
  else
    Id.run do
      let mut out := #[]
      let mut c := counter
      for _ in [0:batchSize] do
        let idx := Random.sampleNat (Random.keyOf seed c) 0 b.items.size
        out := out.push (b.items[idx]'(Nat.mod_lt _ (Nat.pos_of_ne_zero h)))
        c := c + 1
      return (c, out)

end Buffer

end Replay
end RL
end TorchLean
