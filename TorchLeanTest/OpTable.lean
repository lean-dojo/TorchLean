/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Table.Rule
public import TorchLean.Tensor.Literal
public meta import TorchLean.Tensor.Op.Table.Rule
public meta import TorchLean.Tensor.Literal

/-!
# Gradients of captured operators against torch autograd

The PyTorch importer translates `scatter_reduce` with `sum`, `prod`, `amax` and `amin`, with the
base and without it, to `Op.scatter`. On the same vectors its rules reproduce torch autograd's
values and gradients in `Float`, and in `Float32` for `prod`, `amax` and `amin`. The rules of
`Op.leakyReLU`, `Op.softplus` and `Op.clamp` match torch's gradients at the points where torch's
conventions choose them: `leaky_relu` at zero, `softplus` above its threshold, and `clamp` and
`hardtanh` at a bound. Below its threshold both tails of `Op.softplus` give torch's values and
slopes within the roundings of the two computations.
-/

@[expose] public section

namespace TorchLeanTest.OpTable
open TorchLean

/-- The value and the gradients at `g` of `base.scatter_reduce(0, index, updates, rule)` as the
PyTorch capture imports it: `Op.scatter rule` at the index, `rule` with or without the base. The
value, the base gradient, then the update gradient. -/
@[noinline, nospecialize]
def scatterGradients {α : Type} [Storage α] [Context α] [Op.Capabilities α]
    (rule : Tensor.ScatterOp) {n m : Nat} (base : Tensor α [n]) (index : Tensor (Fin n) [m])
    (updates : Tensor α [m]) (g : Tensor α [n]) : Option (Array α × Array α × Array α) := do
  let reduced ← Op.ruleAt? (α := α) (Op.scatter (s := [n]) (t := [m]) rule [⟨0, Nat.one_pos⟩]
    (by simp))
  let gradients := reduced.backward (base, index, updates, ()) (g, ())
  pure ((reduced.forward (base, index, updates, ())).1.to (Array α), gradients.1.to (Array α),
    gradients.2.2.1.to (Array α))

-- Gradient parity with torch autograd (torch 2.8.0, CPU, binary64 for `Float` and binary32 for
-- `Float32`) of the `Op.scatter` rules that `scatter_reduce` is imported as, evaluated here
-- in `Float` and `Float32`, not in the IR's binary formats and not by running a captured graph's
-- backward. `amax` and `amin` are the rules `max` and `min`, and ties share evenly.
/-- The index sending both updates to entry `0` of a vector of two. -/
def pair0 : Tensor (Fin 2) [2] := [0, 0]
/-- The index sending one update to entry `0` of a vector of two. -/
def first0 : Tensor (Fin 2) [1] := [0]
/-- The cotangent of ones on a vector of two, in `Float`. -/
def ones2 : Tensor Float [2] := [1, 1]
/-- The index sending three updates to entries `0, 1, 1` of a vector of three. -/
def spread : Tensor (Fin 3) [3] := [0, 1, 1]
/-- The index sending three updates to entries `2, 2, 0` of a vector of three. -/
def reversed : Tensor (Fin 3) [3] := [2, 2, 0]
/-- The updates of the `spread` cases, in `Float`. -/
def spreadUpdates : Tensor Float [3] := [4, 2, 1 / 2]
/-- A cotangent on a vector of three, in `Float`. -/
def upstream3 : Tensor Float [3] := [7, 8, 9]
/-- A cotangent on a vector of two, in `Float`. -/
def upstream2 : Tensor Float [2] := [5, 6]
#guard scatterGradients (.reduce .min) ([-0.0, 0] : Tensor Float [2]) first0
    ([0] : Tensor Float [1]) ones2 == some (#[0, 0], #[1 / 2, 1], #[1 / 2])
#guard scatterGradients (.reduce .sum) ([2, 1] : Tensor Float [2]) pair0
    ([4, 3] : Tensor Float [2]) upstream2 == some (#[9, 1], #[5, 6], #[5, 5])
#guard scatterGradients (.reduce .sum false) ([2, 1] : Tensor Float [2]) pair0
    ([4, 3] : Tensor Float [2]) upstream2 == some (#[7, 1], #[0, 6], #[5, 5])
#guard scatterGradients (.reduce .prod) ([2, 1] : Tensor Float [2]) pair0
    ([4, 3] : Tensor Float [2]) ones2 == some (#[24, 1], #[12, 1], #[6, 8])
#guard scatterGradients (.reduce .prod false) ([2, 1] : Tensor Float [2]) pair0
    ([4, 3] : Tensor Float [2]) ones2 == some (#[12, 1], #[0, 1], #[3, 4])
#guard scatterGradients (.reduce .prod) ([2, 1] : Tensor Float [2]) pair0
    ([0, 3] : Tensor Float [2]) ones2 == some (#[0, 1], #[0, 1], #[6, 0])
#guard scatterGradients (.reduce .prod false) ([0, 1] : Tensor Float [2]) pair0
    ([0, 3] : Tensor Float [2]) ones2 == some (#[0, 1], #[0, 1], #[3, 0])
#guard scatterGradients (.reduce .max) ([1, 2, 3] : Tensor Float [3]) spread
    spreadUpdates upstream3 == some (#[4, 2, 3], #[0, 4, 9], #[7, 4, 0])
#guard scatterGradients (.reduce .max false) ([5, 0] : Tensor Float [2]) pair0
    ([1, 3] : Tensor Float [2]) ones2 == some (#[3, 0], #[0, 1], #[0, 1])
#guard scatterGradients (.reduce .min false) ([-5, 0] : Tensor Float [2]) pair0
    ([1, 3] : Tensor Float [2]) ones2 == some (#[1, 0], #[0, 1], #[1, 0])

/-- The cases of both widths in the scalar `α`: ties of `max` share evenly, `min` without the base
sends nothing to a written base entry, and a product sends each factor the product of the others,
`27 / 2` and `21 / 2` included. Without the base the updates tied at a maximum share it, `1 / 2`
each, where torch 2.8 also counts the base entry equal to them and gives it nothing, `1 / 3`
each. -/
def isScatterCorrect (α : Type) [Storage α] [Context α] [Op.Capabilities α] : Bool :=
  scatterGradients (.reduce .max) ([1, 0] : Tensor α [2]) pair0 [1, 1] [1, 1] ==
      some (#[1, 0], #[1 / 3, 1], #[1 / 3, 1 / 3]) &&
    scatterGradients (.reduce .max false) ([1, 0] : Tensor α [2]) pair0 [1, 1] [1, 1] ==
      some (#[1, 0], #[0, 1], #[1 / 2, 1 / 2]) &&
    scatterGradients (.reduce .min false) ([1, 2, 3] : Tensor α [3]) spread [4, 2, 1 / 2]
      [7, 8, 9] == some (#[4, 1 / 2, 3], #[0, 0, 9], #[7, 0, 8]) &&
    scatterGradients (.reduce .prod) ([3 / 2, 2, 3] : Tensor α [3]) reversed [2, 1 / 2, 4]
      [7, 8, 9] == some (#[6, 2, 3], #[28, 8, 9], #[27 / 2, 54, 21 / 2])

#guard isScatterCorrect Float
#guard isScatterCorrect Float32

/-- The gradient at `x` of seed `1` through `leaky_relu` with slope `1 / 2`: by `Op.leakyReLU`,
then by `maximum (x, x * slope)`, `Op.maximum` after `Op.mul`. -/
def leakyReLUGradients (x : Float) : Option (Array Float × Array Float) := do
  let leaky ← Op.ruleAt? (α := Float) (Op.leakyReLU (s := [1]))
  let product ← Op.ruleAt? (α := Float) (Op.mul (s := [1]))
  let larger ← Op.ruleAt? (α := Float) (Op.maximum (s := [1]))
  let input : Tensor Float [1] := Tensor.full _ x
  let slope : Tensor Float [1] := Tensor.full _ (1 / 2)
  let seed : Tensor Float [1] := Tensor.full _ 1
  let registered := (leaky.backward (input, Tensor.full [] (1 / 2), ()) (seed, ())).1
  let scaled := (product.forward (input, slope, ())).1
  let split := larger.backward (input, scaled, ()) (seed, ())
  let composed := split.1 + (product.backward (input, slope, ()) (split.2.1, ())).1
  pure (registered.to (Array Float), composed.to (Array Float))

-- torch's `leaky_relu_backward` (torch 2.13, `torch/_decomp/decompositions.py:244`) sends the
-- slope wherever `x > 0` fails, so `1 / 2` at zero. The maximum ties there and splits the seed,
-- `1 / 2` to `x` and `1 / 2` to `x * slope`, which sends `1 / 4` more.
#guard leakyReLUGradients 0 == some (#[1 / 2], #[3 / 4])
#guard leakyReLUGradients (-2) == some (#[1 / 2], #[1 / 2])
#guard leakyReLUGradients 2 == some (#[1], #[1])

/-- The value and the gradient at `x` of seed `1` through `softplus(x, beta, threshold)`, by
`Op.softplus` at its linear tail, which the PyTorch capture writes, then by its smooth tail at the
same `beta`. -/
def softplusGradients (x beta threshold : Float) : Option ((Float × Float) × Float × Float) := do
  let linear ← Op.ruleAt? (α := Float) (Op.softplus (s := []) .linear)
  let smooth ← Op.ruleAt? (α := Float) (Op.softplus (s := []))
  let (input, b, t) := (Tensor.scalar x, Tensor.scalar beta, Tensor.scalar threshold)
  let seed : Tensor Float [] := Tensor.scalar 1
  pure (((linear.forward (input, b, t, ())).1.item,
      (linear.backward (input, b, t, ()) (seed, ())).1.item),
    (smooth.forward (input, b, ())).1.item, (smooth.backward (input, b, ()) (seed, ())).1.item)

-- Where `x * beta` is above the threshold the linear tail gives torch's `x` and slope `1`.
#guard (softplusGradients 21 1 20).map (·.1) == some (21, 1)
#guard (softplusGradients 11 2 20).map (·.1) == some (11, 1)
-- Below it both tails give torch 2.13's value and slope within `2⁻⁴⁹` relatively, at `x * beta`
-- positive, negative, and negative at a negative `beta`. Each side computes the value with an
-- exponential, a `log1p`, a quotient and at most a sum of terms of one sign, and the slope with an
-- exponential, a sum and a quotient, from `x * beta`, exact at these points. With `exp` and `log1p`
-- within an ulp in both libms, each result is within `6 · 2⁻⁵³` of the exact one relatively, to
-- first order, so two of them are within `12 · 2⁻⁵³`, below `2⁻⁴⁹`. torch's value at `x = 1` and
-- `beta = -1` is an ulp from the exact one, and so is its slope at `x = -3` and `beta = 2`.
#guard [(1, 2, 1.0634640055214863, 0.8807970779778824),
    (-3, 2, 0.0012378425688652247, 0.0024726231566347748),
    (1, -1, -0.31326168751822286, 0.2689414213699951)].all fun (x, beta, value, slope) =>
  (softplusGradients x beta 20).any fun ((v, d), w, e) =>
    [(v, value), (w, value), (d, slope), (e, slope)].all fun (a, r) =>
      (a - r).abs ≤ Float.scaleB r.abs (-49)

/-- The value of `clamp x lo hi` by `Op.clamp` at tensor bounds and `ties`, the pullbacks of seed
`1` to `x`, `lo` and `hi`, and the pullback to `x` at the same bounds frozen. -/
def clampGradients (ties : Tensor.ClampTies) (x lo hi : Float) :
    Option (Float × Float × Float × Float × Float) := do
  let tensor ← Op.ruleAt? (α := Float) (Op.clamp (s := []) .both .tensor ties)
  let frozen ← Op.ruleAt? (α := Float) (Op.clamp (s := []) .both .frozen ties)
  let (input, l, h) := (Tensor.scalar x, Tensor.scalar lo, Tensor.scalar hi)
  let seed : Tensor Float [] := Tensor.scalar 1
  let (dx, dlo, dhi, ()) := tensor.backward (input, l, h, ()) (seed, ())
  pure ((tensor.forward (input, l, h, ())).1.item, dx.item, dlo.item, dhi.item,
    (frozen.backward (input, l, h, ()) (seed, ())).1.item)

-- At a bound `x` receives the seed at `.closed`, as from PyTorch 2.13's `torch.clamp`, and the
-- bound receives it at `.interior`, where `F.hardtanh` gives `x` nothing; a bound receives it where
-- `x` lies beyond it, and where `lo > hi`, where the value is `hi`, the upper bound does.
#guard clampGradients .closed 0 0 1 == some (0, 1, 0, 0, 1)
#guard clampGradients .interior 0 0 1 == some (0, 0, 1, 0, 0)
#guard clampGradients .closed 1 0 1 == some (1, 1, 0, 0, 1)
#guard clampGradients .interior 1 0 1 == some (1, 0, 0, 1, 0)
-- At `.split`, PyTorch 2.14's rule, an ordinary tie gives `x` and the tied bound half each, `x`
-- receives the seed at `x = lo = hi` and at a NaN operand, and the lower bound at `x < lo = hi`.
#guard clampGradients .split 0 0 1 == some (0, 0.5, 0.5, 0, 0.5)
#guard clampGradients .split 1 0 1 == some (1, 0.5, 0, 0.5, 0.5)
#guard clampGradients .split 0 0 0 == some (0, 1, 0, 0, 1)
#guard clampGradients .split (-1) 0 0 == some (0, 0, 1, 0, 0)
#guard clampGradients .split 1 0 0 == some (0, 0, 0, 1, 0)
#guard [(0 / 0, 0, 1), (0.5, 0 / 0, 1), (0.5, 0, 0 / 0)].all fun (x, lo, hi) =>
  ((clampGradients .split x lo hi).map fun (v, d) => (v.isNaN, d)) == some (true, 1, 0, 0, 1)
#guard Tensor.ClampTies.all.all fun ties =>
  clampGradients ties 0.5 0 1 == some (0.5, 1, 0, 0, 1) &&
    clampGradients ties (-2) 0 1 == some (0, 0, 1, 0, 0) &&
    clampGradients ties 3 0 1 == some (1, 0, 0, 1, 0) &&
    clampGradients ties 0.5 2 1 == some (1, 0, 0, 1, 0)
#guard [Tensor.ClampTies.interior, .closed].all fun ties =>
  ((clampGradients ties (0 / 0) 0 1).map fun (v, d) => (v.isNaN, d)) == some (true, 0, 0, 0, 0)

/-- The value of `Op.clamp` at the one tensor bound `b` below (`maximum`) and above (`minimum`) at
`ties`, and the pullbacks of seed `1` to `x` and `b`. -/
def clampOneGradients (ties : Tensor.ClampTies) (x b : Float) :
    Option ((Float × Float × Float) × Float × Float × Float) := do
  let below ← Op.ruleAt? (α := Float) (Op.clamp (s := []) .below .tensor ties)
  let above ← Op.ruleAt? (α := Float) (Op.clamp (s := []) .above .tensor ties)
  let (input, bound) := (Tensor.scalar x, Tensor.scalar b)
  let seed : Tensor Float [] := Tensor.scalar 1
  let (dx, db, ()) := below.backward (input, bound, ()) (seed, ())
  let (ex, eb, ()) := above.backward (input, bound, ()) (seed, ())
  pure (((below.forward (input, bound, ())).1.item, dx.item, db.item),
    (above.forward (input, bound, ())).1.item, ex.item, eb.item)

-- At a tie `x` receives the seed at `.closed` and the bound receives it at `.interior`, below and
-- above; the bound also receives it where `x` lies strictly beyond it. Below `+0` the value at
-- `x = -0` is the IEEE maximum `+0`.
#guard clampOneGradients .closed 1 1 == some ((1, 1, 0), 1, 1, 0)
#guard clampOneGradients .interior 1 1 == some ((1, 0, 1), 1, 0, 1)
-- At `.split` a tie gives each half, and a NaN gives both the seed, as PyTorch 2.14 does.
#guard clampOneGradients .split 1 1 == some ((1, 0.5, 0.5), 1, 0.5, 0.5)
#guard [(0 / 0, 1), (1, 0 / 0)].all fun (x, b) =>
  ((clampOneGradients .split x b).map fun ((v, d, e), w, f, g) => (v.isNaN, d, e, w.isNaN, f, g)) ==
    some (true, 1, 1, true, 1, 1)
#guard Tensor.ClampTies.all.all fun ties =>
  clampOneGradients ties (-1) 0 == some ((0, 0, 1), -1, 1, 0) &&
    clampOneGradients ties 2 0 == some ((2, 1, 0), 0, 0, 1) &&
    ((clampOneGradients ties (-0.0) 0).map fun ((v, _), w, _) => (1 / v, 1 / w)) ==
      some (1 / 0, -1 / 0)

end TorchLeanTest.OpTable
