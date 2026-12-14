/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/


module

public import TorchLean.NN.Tape.CPU

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

namespace Tape

/-!
## Sparse gradient maps

The reverse sweeps live with the tape in `TorchLean.NN.Tape`, and the helpers here turn the
optional gradients of a sweep into the sparse map that training code reads.
-/

/--
Convert the optional dense gradient array returned by `backwardDense` into a sparse `HashMap`.

Only entries that are present (`some (some g)`) are kept, so the map records exactly the nodes
reached by reverse-mode propagation: an unreached node is absent, and a reached node keeps its
gradient even when that gradient is zero.
-/
def denseToHashMap {V : Type} (grads : Array (Option V)) : Std.HashMap Nat V :=
  (List.range grads.size).foldl (fun acc id =>
    match grads[id]? with
    | some (some g) => acc.insert id g
    | _ => acc
  ) (Std.HashMap.emptyWithCapacity)

/--
Reverse-mode backpropagation from node `outId` with gradient `seed`, returning a `HashMap` of only
the nodes that received gradients.

On the eager CPU tape and on a lowered tape of tensors the seed defaults to the scalar `1`, as
`loss.backward()` for a scalar loss. The
default is elaborated only where the seed is omitted, so a caller that passes a seed needs no `One`
instance, and on a tape of any other values the seed must be passed.

The sparse public form of `backwardDense`: the dense sweep runs first, and `denseToHashMap` then
drops the nodes that received no gradient.
-/
def backward {V : Type} [GradValue V] (t : Tape V) (outId : Nat)
    (seed : V := by
      first
      | exact Value.ofTensor (Tensor.scalar 1)
      | exact SomeTensor.ofTensor (Tensor.scalar 1)) :
    Result (Std.HashMap Nat V) := do
  let dense ← backwardDense (t := t) outId seed
  pure (denseToHashMap dense)

end Tape
end TorchLean
