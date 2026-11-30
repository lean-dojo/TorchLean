/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.NN.Tape.Apply
public import TorchLean.NN.Tape.Backward
public import TorchLean.Tensor.Literal
public meta import TorchLean.NN.Tape.Apply
public meta import TorchLean.NN.Tape.Backward
public meta import TorchLean.Tensor.Literal

/-!
# Comparisons and `select` on masks of the scalar

`Op.ltMask`, `Op.leMask`, `Op.gtMask` and `Op.geMask` give `1` or `0` in `Float` and `Float32` on
every ordered pair of a NaN, the signed zeros, `±1` and the infinities, and `Op.selectMask` reads
a condition as nonzero and returns the selected branch bit for bit. On the CPU tape the operands of
a comparison and the condition of a selection are parents of the node and receive no gradient.
-/

@[expose] public section

namespace TorchLean.Test.Mask

/-- A NaN, `-∞`, `-1`, `-0`, `+0`, `1` and `+∞`. -/
def probes : Array Float := #[0 / 0, -(1 / 0), -1, -0.0, 0, 1, 1 / 0]

/-- Every ordered pair of `probes`: the first entries, then the second, row by row. -/
def pairs : Array Float × Array Float :=
  (probes.flatMap fun x => probes.map fun _ => x, probes.flatMap fun _ => probes)

/-- The forward of the binary operator `op` on `pairs` at the scalar `α`, as `Float` entries. -/
def compare {α : Type} [Storage α] [Context α] [Op.Capabilities α] (ofFloat : Float → α)
    (toFloat : α → Float) (op : Op [.detached [49], .detached [49]] [.value [49]]) :
    Option (Array Float) := do
  let rule ← op.rule? (α := α)
  let x : Tensor α [49] := Tensor.ofFn fun i => ofFloat (pairs.1.getD i.val 0)
  let y : Tensor α [49] := Tensor.ofFn fun i => ofFloat (pairs.2.getD i.val 0)
  pure (((rule.forward (x, y, ())).1.to (Array α)).map toFloat)

/-- The IEEE 754 comparisons of `pairs`, written out row by row: a NaN operand gives `0` and the
two zeros compare equal. -/
def expectedLt : Array Float :=
  #[0, 0, 0, 0, 0, 0, 0,
    0, 0, 1, 1, 1, 1, 1,
    0, 0, 0, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 1, 1,
    0, 0, 0, 0, 0, 1, 1,
    0, 0, 0, 0, 0, 0, 1,
    0, 0, 0, 0, 0, 0, 0]

/-- `expectedLt` with the equal pairs set: the diagonal off the NaN and the two zeros. -/
def expectedLe : Array Float :=
  #[0, 0, 0, 0, 0, 0, 0,
    0, 1, 1, 1, 1, 1, 1,
    0, 0, 1, 1, 1, 1, 1,
    0, 0, 0, 1, 1, 1, 1,
    0, 0, 0, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 1, 1,
    0, 0, 0, 0, 0, 0, 1]

/-- The transpose of `expectedLt`. -/
def expectedGt : Array Float :=
  #[0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0,
    0, 1, 0, 0, 0, 0, 0,
    0, 1, 1, 0, 0, 0, 0,
    0, 1, 1, 0, 0, 0, 0,
    0, 1, 1, 1, 1, 0, 0,
    0, 1, 1, 1, 1, 1, 0]

/-- The transpose of `expectedLe`. -/
def expectedGe : Array Float :=
  #[0, 0, 0, 0, 0, 0, 0,
    0, 1, 0, 0, 0, 0, 0,
    0, 1, 1, 0, 0, 0, 0,
    0, 1, 1, 1, 1, 0, 0,
    0, 1, 1, 1, 1, 0, 0,
    0, 1, 1, 1, 1, 1, 0,
    0, 1, 1, 1, 1, 1, 1]

/-- Whether two arrays agree bit for bit. -/
def sameBits (x y : Array Float) : Bool := x.map Float.toBits == y.map Float.toBits

#guard (compare id id .ltMask).any (sameBits expectedLt)
#guard (compare id id .leMask).any (sameBits expectedLe)
#guard (compare id id .gtMask).any (sameBits expectedGt)
#guard (compare id id .geMask).any (sameBits expectedGe)
#guard (compare Float.toFloat32 Float32.toFloat .ltMask).any (sameBits expectedLt)
#guard (compare Float.toFloat32 Float32.toFloat .leMask).any (sameBits expectedLe)
#guard (compare Float.toFloat32 Float32.toFloat .gtMask).any (sameBits expectedGt)
#guard (compare Float.toFloat32 Float32.toFloat .geMask).any (sameBits expectedGe)

/-- The forward of `Op.selectMask` on the conditions `probes` and `1 / 2`, then the pullbacks of
the seed `g` to the two branches. -/
def select {α : Type} [Storage α] [Context α] [Op.Capabilities α] (ofFloat : Float → α)
    (toFloat : α → Float) (x y g : Array Float) :
    Option (Array Float × Array Float × Array Float) := do
  let rule ← (Op.selectMask (s := [8])).rule? (α := α)
  let read (v : Array Float) : Tensor α [8] := Tensor.ofFn fun i => ofFloat (v.getD i.val 0)
  let out (v : Tensor α [8]) : Array Float := (v.to (Array α)).map toFloat
  let xs := (read (probes.push (1 / 2)), read x, read y, ())
  let gradients := rule.backward xs (read g, ())
  pure (out (rule.forward xs).1, out gradients.2.1, out gradients.2.2.1)

/-- First branches: ordinary values with a zero of each sign. -/
def firsts : Array Float := #[1, 2, 3, 4, -0.0, 6, 7, 8]

/-- Second branches: ordinary values with a zero of each sign. -/
def seconds : Array Float := #[-1, -2, -3, -0.0, 0, -6, -7, -8]

/-- Branches that are a NaN or an infinity at every entry. -/
def poison : Array Float := #[0 / 0, 1 / 0, -(1 / 0), 0 / 0, 0 / 0, 1 / 0, 0 / 0, -(1 / 0)]

/-- An upstream gradient with distinct entries. -/
def seed : Array Float := #[10, 20, 30, 40, 50, 60, 70, 80]

/-- Whether `select` gives the value `value` and the pullbacks `dx` and `dy`, bit for bit. -/
def selects (r : Option (Array Float × Array Float × Array Float)) (value dx dy : Array Float) :
    Bool :=
  r.any fun (v, gx, gy) => sameBits v value && sameBits gx dx && sameBits gy dy

-- A NaN condition and every nonzero one take the first branch, a zero of either sign the second.
#guard selects (select id id firsts seconds seed) #[1, 2, 3, -0.0, 0, 6, 7, 8]
  #[10, 20, 30, 0, 0, 60, 70, 80] #[0, 0, 0, 40, 50, 0, 0, 0]
#guard selects (select Float.toFloat32 Float32.toFloat firsts seconds seed)
  #[1, 2, 3, -0.0, 0, 6, 7, 8] #[10, 20, 30, 0, 0, 60, 70, 80] #[0, 0, 0, 40, 50, 0, 0, 0]
-- A NaN or an infinity in the branch that is not taken does not reach the value.
#guard selects (select id id (firsts.zipWith (fun a p => if a == 4 || a == 0 then p else a) poison)
    (seconds.zipWith (fun b p => if b == 0 then b else p) poison) seed)
  #[1, 2, 3, -0.0, 0, 6, 7, 8] #[10, 20, 30, 0, 0, 60, 70, 80] #[0, 0, 0, 40, 50, 0, 0, 0]
#guard selects (select Float.toFloat32 Float32.toFloat
    (firsts.zipWith (fun a p => if a == 4 || a == 0 then p else a) poison)
    (seconds.zipWith (fun b p => if b == 0 then b else p) poison) seed)
  #[1, 2, 3, -0.0, 0, 6, 7, 8] #[10, 20, 30, 0, 0, 60, 70, 80] #[0, 0, 0, 40, 50, 0, 0, 0]

/-- The tape of `selectMask (ltMask a b) x y` over four leaves: the parents of the two recorded
nodes, the value, and the ids that receive a gradient from the seed `1` with the gradients. -/
def recorded (a b x y : Float) :
    Result (Array Nat × Array Nat × Array Float × Array (Nat × Array Float)) := do
  let leaf (t : Tape (SomeTensor Float)) (v : Float) :=
    t.leaf (SomeTensor.ofTensor (Tensor.full [1] v))
  let (t, ia) := leaf Tape.empty a
  let (t, ib) := leaf t b
  let (t, ix) := leaf t x
  let (t, iy) := leaf t y
  let (t, (mask, ())) ← Tape.apply t "lt" (Op.ltMask (s := [1])) (ia, ib, ())
  let (t, (out, ())) ← Tape.apply t "select" (Op.selectMask (s := [1])) (mask, ix, iy, ())
  let value ← Tape.requireValue (s := [1]) t out
  let gradients ← Tape.backward t out (SomeTensor.ofTensor (Tensor.full [1] (1 : Float)))
  let received := (List.range t.size).toArray.filterMap fun id =>
    (gradients.get? id).map fun g => (id, g.tensor.to (Array Float))
  pure ((t.getNode? mask).elim #[] (·.parents), (t.getNode? out).elim #[] (·.parents),
    value.to (Array Float), received)

/-- Whether `recorded` gives the parents, the value and the gradient of the selected branch. -/
def records (r : Result (Array Nat × Array Nat × Array Float × Array (Nat × Array Float)))
    (value : Float) (branch : Nat) : Bool :=
  match r with
  | .ok (maskParents, parents, v, received) =>
      maskParents == #[0, 1] && parents == #[4, 2, 3] && sameBits v #[value] &&
        (received.filter fun (_, g) => g != #[0]) == #[(branch, #[1]), (5, #[1])] &&
        received.all fun (id, _) => id != 0 && id != 1 && id != 4
  | .error _ => false

-- Both operands of the comparison and the mask of the selection are parents with no gradient.
#guard records (recorded 1 2 3 4) 3 2
#guard records (recorded 2 1 3 4) 4 3
#guard records (recorded (0 / 0) 1 3 4) 4 3
#guard records (recorded 1 2 3 (0 / 0)) 3 2

end TorchLean.Test.Mask
