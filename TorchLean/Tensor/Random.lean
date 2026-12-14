/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Context
public import TorchLean.Tensor.Datatype

/-!
# Random

Deterministic pseudorandom draws: each one is a pure function of a seed, a counter and a linear
index, in the functional style of JAX's keyed generators.

## Seeded draws and `IO`

Lean can generate random numbers in `IO`, but the results depend on hidden runtime state, which is
a poor fit for TorchLean. Lowering and verification share one semantics, and a graph stops being a
pure mathematical object unless the RNG state is modeled. Replays and certificate checks would
depend on that state, and typed graph recording would have to handle effects and mixed dtypes.
Seeded draws keep the semantic core pure.

## Main definitions

- `splitmix64`, one SplitMix64 step on 64-bit words, the odd counter step `counterStep`, and the
  keys, seeds and per-item streams built on them (`keyOf`, `nextSeed`, `streamOf`)
- `sampleNat`, scalar draws keyed by `(seed, counter, linearIndex)`, and `sampleUnit` and
  `keepBit`, which turn a draw into a fraction of its range and into a keep bit
- `uniform`, `normal` and `bernoulli`, shape-indexed tensors of uniform draws, approximate standard
  normal draws (Box-Muller) and Bernoulli `{0,1}` draws

`keyOf` applies `splitmix64` to the Weyl sequence `seed + counter * counterStep` in `UInt64`, and
`nextSeed` to the same sequence offset by `0x9e3779b97f4a7c15`. With the odd step `counterStep`,
two distinct seeds at most `10 ^ 5` apart give `splitmix64` the same input only at counters at
least `87435955166711` apart. That bound is a computation over the seed offsets `1` to `10 ^ 5`
with the inverse of `counterStep` modulo `2 ^ 64`. No theorem in this library states it.

We copied `splitmix64` by hand from Sebastiano Vigna's `splitmix.c`, "a fixed-increment version
of Java 8's SplittableRandom generator" in his words, the generator of Steele, Lea and Flood
(2014). The mixer, shifts `30`, `27` and `31` with its two multipliers, is the paper's
`mix64variant13` (Figure 16), David Stafford's Mix13. So `splitmix64 0` is `0xe220a8397b1dcdaf`,
the first output of Vigna's generator from the state `0`. Our keys don't split the way the paper's
generators do: a key is `splitmix64` of the Weyl sequence above.

The module lives in the spec layer because the registered operators `Op.rand`, `Op.randn` and
`Op.bernoulli` (`TorchLean.Tensor.Op.Table`) denote pure tensors through it. Runtime code calls
these same definitions: an eager session counts the random tensors it draws (`rngCounter`) and
derives each one's key from that count, so its masks are reproducible.

For PyTorch-like randomness at the boundary, sample an initial seed in `IO` once and pass it as the
runtime `seed`. Everything after that point is seeded.

## References

- Guy L. Steele Jr., Doug Lea and Christine H. Flood (2014), "Fast splittable pseudorandom number
  generators", Proceedings of the 2014 ACM International Conference on Object Oriented Programming
  Systems Languages & Applications (OOPSLA), 453-472, `https://doi.org/10.1145/2660193.2660195`.
- Sebastiano Vigna (2015), `splitmix.c`: `https://prng.di.unimi.it/splitmix.c`
-/

@[expose] public section


open FloatLib.Numerics (MathFunctions)
open TorchLean.Shape.Coord (linearize)

namespace TorchLean.Random

open TorchLean.Tensor
open Shape (Coord)

/-! ### SplitMix64-style mixing -/

/--
One step of SplitMix64 from the state `x`: add the increment `0x9e3779b97f4a7c15`, then mix the
sum with two xor-shift-multiply rounds and a final xor-shift. It is the mixing core of every key,
seed and draw below.
-/
def splitmix64 (x : UInt64) : UInt64 :=
  let z1 := x + 0x9e3779b97f4a7c15
  let z2 := (z1 ^^^ (z1 >>> 30)) * 0xbf58476d1ce4e5b9
  let z3 := (z2 ^^^ (z2 >>> 27)) * 0x94d049bb133111eb
  z3 ^^^ (z3 >>> 31)

/-- The odd constant by which the counter steps the Weyl sequence of `keyOf` and `nextSeed`, as
SplitMix64 steps its state by `0x9e3779b97f4a7c15`. -/
def counterStep : UInt64 := 0xd1b54a32d192ed03

/-- The key of draw `counter` under `seed`: `splitmix64` of `seed + counter * counterStep` in
`UInt64`. As `counterStep` is odd, one seed gives `splitmix64` distinct inputs at counters that
differ modulo `2 ^ 64`, and two distinct seeds at most `10 ^ 5` apart give it the same input only
at counters at least `87435955166711` apart. Neither fact is a theorem here: the first holds as
an odd number is a unit modulo `2 ^ 64`, the second is the computation of the module doc. -/
def keyOf (seed counter : Nat) : UInt64 :=
  splitmix64 (UInt64.ofNat seed + UInt64.ofNat counter * counterStep)

/-- A fresh seed from `seed` and `counter`, as a natural number: the SplitMix64 output one step
after `keyOf seed counter`. -/
def nextSeed (seed counter : Nat) : Nat :=
  (splitmix64 (UInt64.ofNat seed + UInt64.ofNat counter * counterStep + 0x9e3779b97f4a7c15)).toNat

/-- The random stream of item `k` of a group whose stream base is `base`, such as sample `k` of
a training step. The base is mixed before `k` is added, so groups with consecutive bases, such as
consecutive steps, get unrelated streams rather than shifted copies of each other. -/
def streamOf (base k : Nat) : Nat :=
  (keyOf (splitmix64 (UInt64.ofNat base)).toNat k).toNat

/-! ### Sampling helpers -/

/-- A pseudorandom natural number in `[0, denom)` for `denom > 0`: `splitmix64` of `key` plus the
linear index, reduced modulo `denom`. At the default `2 ^ 32` each residue has `2 ^ 32` preimages
among the 64-bit words. For another `denom` the residues below `2 ^ 64 % denom` get one more, the
usual modulo bias, which we accept: at `denom = 3`, `0` has `6148914691236517206` preimages and
`1` and `2` one fewer. -/
def sampleNat (key : UInt64) (linearIndex : Nat) (denom : Nat := (2:Nat) ^ 32) : Nat :=
  (splitmix64 (key + UInt64.ofNat linearIndex)).toNat % denom

/--
`sampleNat` reduced in `UInt64` whenever the denominator fits. Half of all draws exceed the range
of a small natural number, so reducing after `toNat` allocates a big natural for each of them. The
fit test is a round trip through `UInt64`, so it never builds `2 ^ 64` either.
-/
def sampleNatFast (key : UInt64) (linearIndex : Nat) (denom : Nat) : Nat :=
  let x := splitmix64 (key + UInt64.ofNat linearIndex)
  let d := UInt64.ofNat denom
  if d.toNat = denom then (x % d).toNat else x.toNat

/-- Compiled code computes `sampleNat` as `sampleNatFast`, which has the same value. -/
@[csimp] theorem sampleNat_eq_sampleNatFast : @sampleNat = @sampleNatFast := by
  funext key linearIndex denom
  simp only [sampleNat, sampleNatFast]
  split
  · rename_i h
    rw [UInt64.toNat_mod, h]
  · rename_i h
    have hd : UInt64.size ≤ denom := by
      by_contra hlt
      exact h (UInt64.toNat_ofNat_of_lt' (Nat.lt_of_not_le hlt))
    exact Nat.mod_eq_of_lt
      (Nat.lt_of_lt_of_le (UInt64.toNat_lt_size (splitmix64 (key + UInt64.ofNat linearIndex))) hd)

/-- The fraction `u / denom`, formed exactly and rounded into the scalar type.

Forming the fraction before the cast keeps either integer from overflowing a low-precision format.
Rounding can send a draw below `1` to the endpoint `1`. At `denom = 0` the result is the
backend's own `u / 0`, and the generators always pass a positive denominator. -/
def sampleUnit {α : Type} [Context α] (u denom : Nat) : α :=
  if denom = 0 then (u : α) / (denom : α)
  else Rat.cast ((u : Rat) / (denom : Rat))

/-- `sampleUnit` through the scalar type's unit of a 32-bit draw (`Algebraic.unitDraw`) at the
denominator `2^32`: binary64 divides the draw by `2^32` in binary64, with no rational formed. -/
def sampleUnitFast {α : Type} [Context α] (u denom : Nat) : α :=
  if denom = Numeric.HostFloat.drawCount ∧ u < Numeric.HostFloat.drawCount then
    (Algebraic.unitDraw (α := α)).val u
  else if denom = 0 then (u : α) / (denom : α)
  else Rat.cast ((u : Rat) / (denom : Rat))

/-- Compiled code computes `sampleUnit` as `sampleUnitFast`, which has the same value for every
scalar type, draw and denominator: at `2^32` the unit of `Algebraic.unitDraw` is the cast of the
fraction by its law. -/
@[csimp] theorem sampleUnit_eq_sampleUnitFast : @sampleUnit = @sampleUnitFast := by
  funext α context u denom
  unfold sampleUnit sampleUnitFast
  by_cases h : denom = Numeric.HostFloat.drawCount ∧ u < Numeric.HostFloat.drawCount
  · obtain ⟨hd, hu⟩ := h
    have hd' : denom = 2 ^ 32 := hd
    subst hd'
    have hu' : u < 2 ^ 32 := hu
    have hcond : 2 ^ 32 = Numeric.HostFloat.drawCount ∧ u < Numeric.HostFloat.drawCount :=
      ⟨rfl, hu⟩
    simp only [hcond, and_self, ↓reduceIte, (Algebraic.unitDraw (α := α)).property u hu']
    simp [Numeric.HostFloat.drawCount]
  · simp only [h, ↓reduceIte]

/-- The keep bit of a draw `u ∈ [0, denom)`: `1` when the converted draw `sampleUnit u denom` is
below `keepProb`, and `0` otherwise.

The endpoints come first: a probability that is not positive drops every element and one of `1`
or more keeps every element. Binary32 can round the largest 32-bit draw to `1`, so comparing that
draw with a keep probability of `1` would drop it. -/
def keepBit {α : Type} [Context α] (keepProb : α) (u denom : Nat) : α :=
  if keepProb > 0 then
    if (1 : α) > keepProb then
      if keepProb > sampleUnit (α := α) u denom then 1 else 0
    else 1
  else 0

/-- The first index `i` whose running sum of `weights` exceeds `threshold`: the inverse-CDF draw
from the weights for a `threshold` uniform in `[0, Σ weights)`, as k-means++ seeding
(`KMeans.plusPlus`) and categorical policies (`RL.PolicyGradient.sample`) draw. A zero weight
leaves the running sum as it was, so its index is never the first to exceed `threshold`. When no
running sum does, as for a `threshold` rounded up to the sum, the result is the last index of
positive weight, and the last index when no weight is positive. -/
def sampleIndex {α : Type} [Context α] {n : Nat} (hn : 0 < n) (weights : Fin n → α)
    (threshold : α) : Fin n :=
  let (chosen, lastPositive, _) := (List.finRange n).foldl
    (fun (chosen, lastPositive, running) i =>
      let lastPositive := if Context.isGreater (weights i) 0 then some i else lastPositive
      match chosen with
      | some _ => (chosen, lastPositive, running)
      | none =>
          let next := running + weights i
          (if Context.isGreater next threshold then some i else none, lastPositive, next))
    ((none : Option (Fin n)), (none : Option (Fin n)), (0 : α))
  (chosen <|> lastPositive).getD ⟨n - 1, by omega⟩

/-! ### Uniform tensors -/

/-- A tensor of deterministic unit draws: the entry at a coordinate is the draw of `key` at its
row-major index, its exact fraction `u / 2 ^ 32` cast to the backend, which can round it to `1`. -/
def uniform {α : Type} [Storage α] [Context α] (key : UInt64) {s : Shape} :
    Tensor α s :=
  Tensor.ofCoordFn fun coordinate =>
    let denom : Nat := (2:Nat) ^ 32
    let u := sampleNat key (Coord.linearize coordinate).val denom
    sampleUnit (α := α) u denom

/-- `uniform` built by the native flat-index loop: a draw is keyed by its row-major position, so the
loop passes that position directly instead of building each coordinate and linearizing it again. -/
def uniformFast {α : Type} [Storage α] [Context α] (key : UInt64) {s : Shape} : Tensor α s :=
  Tensor.ofFlatNativeFn
    (fun index _ => sampleUnit (α := α) (sampleNat key index.toNat Numeric.HostFloat.drawCount)
      Numeric.HostFloat.drawCount)
    (fun index => sampleUnit (α := α) (sampleNat key index.val Numeric.HostFloat.drawCount)
      Numeric.HostFloat.drawCount)
    (by intros; rfl)

/-- Compiled code computes `uniform` as `uniformFast`, which has the same value. -/
@[csimp] theorem uniform_eq_uniformFast : @uniform = @uniformFast := by
  funext α storage context key s
  rw [uniformFast, Tensor.ofFlatNativeFn_eq_ofFlatFn]
  simp only [uniform, Tensor.ofCoordFn, Shape.Coord.linearize_unlinearize,
    Numeric.HostFloat.drawCount]

/-! ### Bernoulli draws -/

/-- Keyed keep bits with threshold `p`: the entry at a coordinate is `keepBit p u (2 ^ 32)` for the
draw `u = sampleNat key i (2 ^ 32)` at its row-major index `i`, one when the rounded fraction
`sampleUnit u (2 ^ 32)` is below `p` and zero otherwise (all ones from `p ≥ 1`, all zeros from a
`p` that is not positive). A fixed key gives fixed bits. Over a key drawn uniformly from the 64-bit
words, the entry at `i` is one with the probability `k / 2 ^ 32`, where `k` counts the residues
`u < 2 ^ 32` at which `keepBit p u (2 ^ 32)` is one: all of them from `p ≥ 1`, none from a `p` that
is not positive, and for `0 < p < 1` those whose rounded fraction is below `p`. That is a multiple
of `2 ^ -32` and need not equal `p`: a binary64 `p = 2 ^ -40` keeps only `u = 0`, with the
probability `2 ^ -32`, and in binary32 the largest residues round to the fraction `1`, which no
`p < 1` keeps. The index enters as
`UInt64.ofNat i`, so the indices `i` and `i + 2 ^ 64` give the same bit for every key. No theorem
states a law or an independence of the entries; they are deterministic functions of the key. -/
def bernoulli {α : Type} [Storage α] [Context α]
    (key : UInt64) (p : α) {s : Shape} : Tensor α s :=
  Tensor.ofCoordFn fun coordinate =>
    let denom : Nat := (2:Nat) ^ 32
    let u := sampleNat key (Coord.linearize coordinate).val denom
    keepBit (α := α) p u denom

/-! ### Standard normal tensors -/

/--
The cosine branch of the Box-Muller transform, `z = sqrt(-2 * log u1) * cos(2π * u2)`, which
turns two independent uniforms `u1,u2 ∈ (0,1)` into a standard normal sample.

We clamp `u1` below by the backend's default safeguard (`Algebraic.defaultEpsilon`). That avoids
`log 0` only when the safeguard is positive and the backend's `max` selects it, a law `Context`
alone does not give. The sampler is deterministic and meant for examples and benchmarks. It is
not a cryptographic generator. Box and Muller give a pair of normals from `u1` and `u2`, the cosine
one and a sine one, and we keep the cosine one, so `normalScalar` spends two draws per sample.

Reference: G. E. P. Box and Mervin E. Muller (1958), "A Note on the Generation of Random Normal
Deviates", The Annals of Mathematical Statistics 29(2), 610-611,
`https://doi.org/10.1214/aoms/1177706645`.
-/
def boxMullerCos {α : Type} [Context α] (u1 u2 : α) : α :=
  let u1' := Max.max u1 Algebraic.defaultEpsilon
  let r : α := MathFunctions.sqrt (-2 * MathFunctions.log u1')
  let theta : α := (2 * MathFunctions.pi) * u2
  r * MathFunctions.cos theta

/--
An approximate standard normal sample: `boxMullerCos` of the 32-bit uniform draws of `key` at the
indices `2 * linearIndex` and `2 * linearIndex + 1`. The finite grid, the clamp and the backend's
arithmetic keep the law from being exactly `N(0,1)`.
-/
def normalScalar {α : Type} [Context α] (key : UInt64) (linearIndex : Nat) :
    α :=
  let denom : Nat := (2:Nat) ^ 32
  let u1n := sampleNat key (2 * linearIndex) denom
  let u2n := sampleNat key (2 * linearIndex + 1) denom
  let u1 : α := sampleUnit (α := α) u1n denom
  let u2 : α := sampleUnit (α := α) u2n denom
  boxMullerCos (α := α) u1 u2

/-- A tensor of approximate standard-normal draws: the entry at a coordinate is
`normalScalar key` at its row-major index. -/
def normal {α : Type} [Storage α] [Context α]
    (key : UInt64) {s : Shape} : Tensor α s :=
  Tensor.ofCoordFn fun coordinate =>
    normalScalar (α := α) key (Coord.linearize coordinate).val

/-- `normal` built by the native flat-index loop. A draw is keyed by its row-major position, so the
loop passes that position directly instead of building each coordinate and linearizing it again. -/
def normalFast {α : Type} [Storage α] [Context α] (key : UInt64)
    {s : Shape} : Tensor α s :=
  Tensor.ofFlatNativeFn
    (fun index _ => normalScalar (α := α) key index.toNat)
    (fun index => normalScalar (α := α) key index.val)
    (by intros; rfl)

/-- Compiled code computes `normal` as `normalFast`, which has the same value. -/
@[csimp] theorem normal_eq_normalFast : @normal = @normalFast := by
  funext α storage context key s
  rw [normalFast, Tensor.ofFlatNativeFn_eq_ofFlatFn]
  simp only [normal, Tensor.ofCoordFn, Shape.Coord.linearize_unlinearize]

end TorchLean.Random
