/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session.Backend
public import TorchLean.NN.Session.Recording
public import TorchLean.Tensor.Random

/-!
# Eager Random Tensors

A session counter gives repeated seeded calls distinct keys, including calls after a tape reset.
While a training sample is recorded, keys come instead from that sample's random stream
(`randomStream`): the `i`-th random tensor of the sample uses key `keyOf (keyOf seed stream) i`.
A sample's dropout masks then depend on the step and the sample's position in it, not on how many
random tensors the samples before it drew or on which path computes it. CPU and CUDA dispatch use
the same key schedule.
-/

public section

namespace TorchLean

namespace Session

/-- The key the next random operation draws for `seed`, without taking it: key `drawn` of the
sample's stream (`keyOf (keyOf seed stream) drawn`) while one is set, key `invocation` of the
session counter otherwise. -/
def peekRandomKey {α : Type} [Storage α] (session : Session α) (seed : Nat) : IO UInt64 := do
  match ← session.randomStream.get with
  | some (stream, drawn) => pure <| Random.keyOf (Random.keyOf seed stream).toNat drawn
  | none => pure <| Random.keyOf seed (← session.rngCounter.get)

/-- Take the key of the next random operation (`peekRandomKey`): advance the sample's stream while
one is set, the session counter otherwise, once per random operation, including operations after a
tape reset. -/
def advanceRandomKey {α : Type} [Storage α] (session : Session α) : IO Unit := do
  match ← session.randomStream.get with
  | some (stream, drawn) => session.randomStream.set (some (stream, drawn + 1))
  | none => session.rngCounter.modify (· + 1)

end Session

end TorchLean
