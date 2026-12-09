/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Arithmetic
public import TorchLean.Tensor.ArgMax
public import TorchLean.Tensor.Rescale

/-!
# Positional encodings (spec layer)

The sinusoidal positional encoding and the rotary position embedding (RoPE) work on tensors of any
shape, with positions along one axis `dim`, features along a different axis `featureDim`, and
every other axis a batch axis. The four tensor definitions take a proof `h : dim ≠ featureDim`
that the two axes differ, and no entry depends on it.

- `Tensor.sinusoidalPositionalEncoding s dim featureDim h startPos` is the table of
  "Attention Is All You Need": feature `2 * i` at position `p` is `sin θ` and feature `2 * i + 1`
  is `cos θ`, for `θ = (p + startPos) / exp (log base * (2 * i / d))`, the feature extent `d` and
  `base = 10000` unless given. The model adds it to its input with broadcasting.
- `Tensor.rope x dim featureDim h startPos` rotates each feature pair `(a, b)` at position `p` to
  `(a * cos θ + (-b) * sin θ, b * cos θ + a * sin θ)` with the same angle `θ` (Su et al., 2021),
  and returns an unpaired last feature (odd feature extent) unchanged. Its factors
  `(cos θ, sin θ)`, `(1, 0)` at an unpaired feature, come from `PositionalEncoding.ropeFactors`,
  and `Tensor.ropeCos` and `Tensor.ropeSin` are their tables, which a layer computes once and
  reuses. Llama 3, for one, sets `base = 500000` (its `rope_theta`).

Each takes a block size, `256` by default. The position `p` is written as `h + l` with
`l = p % b`, for `b` the largest power of two at most the block (`1` at block `0`), and the sines
and cosines of the angles of `h` and `l` are joined by the angle-addition formulas
(`PositionalEncoding.sinCos`), so the low digits of a large position are not lost when it is cast
into the scalar: in binary32 the positions `2 ^ 24` and `2 ^ 24 + 1` cast to the same scalar, so
one rounded angle gives them equal rows. Both parts take binary digits of `p`, so a binary format
that represents `p` exactly represents them. At block `1` the result is that of the one rounded
angle `θ` by bits in an IEEE format, where `sin 0 = 0` and `cos 0 = 1`. Over `ℝ` every block gives
the same result, and below position `b` the result is that of block `1` by bits.

A learnable positional table needs no definition of its own: it is a parameter tensor added to the
input, as `x + pos[:seqLen]` in PyTorch.

Vaswani et al.'s table is coded by hand, with the feature extent `d` as their `d_model`. RoPE,
also by hand, is eq. (34) of Su et al., the pairwise form of the block-diagonal rotation in
eq. (15). Their frequencies `θ_k = 10000^(-2 (k - 1) / d)` count pairs from `k = 1`, so our pair
`i` (features `2 * i` and `2 * i + 1`) uses `θ_(i+1)`. Su et al. take `d` even, and passing an odd
last feature through is our choice. Both encodings divide the position by `base^(2 * i / d)`, the
way Vaswani et al. write it, where that power and the quotient are finite in the scalar, and
elsewhere take the same power of two out of both (`PositionalEncoding.angle`). Su et al.
multiply `m` by `θ_(i+1)`, which agrees over `ℝ` and can round differently in a binary format.

Reference (sinusoidal): Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser and Polosukhin,
"Attention Is All You Need", NIPS 2017, arXiv:1706.03762, Sec. 3.5:
  https://arxiv.org/abs/1706.03762
Reference (RoPE): Su, Lu, Pan, Murtadha, Wen and Liu, "RoFormer: Enhanced Transformer with Rotary
Position Embedding" (2021), arXiv:2104.09864, Sec. 3.2.2 and 3.4.2:
  https://arxiv.org/abs/2104.09864
-/

@[expose] public section


open FloatLib.Numerics (MathFunctions)

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/--
Frequency denominator used by both sinusoidal PE and RoPE:

`denom(i; d) = base^(2*i / d)`, by default `base = 10000`,

implemented as:

`exp(log(base) * (2*i / d))`

The base and the exponent `2*i / d` are exact ratios, each cast once into the scalar, and every
other operation uses the selected scalar backend. On a grid that cannot represent the base, the
logarithm receives the rounded base, so its result is not a single rounding of the real `log base`.
The result is not finite where the base or its power overflows, as at every pair for `500000` in
binary16, and `angle` computes another way there. A base that is not positive has no real
logarithm; the layers that store RoPE tables reject it (`nn.RoPE.Config.validate`,
`nn.Layer.multiheadAttention`).
-/
def PositionalEncoding.frequencyDenominator (i d : Nat) (base : Rat := 10000) : α :=
  MathFunctions.exp ((MathFunctions.log (base : α)) * ((2 * i / d : Rat) : α))

/--
Common angle used by sinusoidal PE and RoPE:

`θ(pos, i; d) = pos / base^(2*i/d)`,

the position divided by `frequencyDenominator` where both the denominator and the quotient are
finite. A denominator that is not finite gives way to `0` (`Context.orFinite`), so its quotient is
not finite either. Elsewhere, as where the base or its power overflows, take `e = 2*i/d`,
`base = m * 2^k` with `1 ≤ m < 2` and `j = ⌈e * (k + 1)⌉`: the power is `2^j * c` with
`c = exp((e * k - j) * log 2 + e * log m)`, and the angle is `pos / 2^(j - a)` for
`a = max (j - 2) 0`, an exact ratio cast once, divided by `c` and then by `2^a`, rounded once
(`Algebraic.divNat`). For `0 < e < 1`, `c` lies in `(1/4, 1)`, so it does not overflow, and the
quotient by `c` is above `pos / 4`, so it does not underflow and a subnormal angle is kept: in
binary16 at base `2^48`, `pos = 1`, `i = 1` and `d = 4` the angle is `2^-24`, where
`pos / 2^j = 2^-25` rounds to zero. At `e = 0`, `j = a = 0` and both computations divide the
cast position by `exp 0`, so in an IEEE format pair `0` has the angle `pos` at every base.
-/
def PositionalEncoding.angle (pos i d : Nat) (base : Rat := 10000) : α :=
  Context.orFinite ((pos : α) / Context.orFinite (frequencyDenominator i d base) fun _ => 0)
    fun _ =>
      let e : Rat := 2 * i / d
      let k := Int.log 2 base
      let j := ⌈e * (k + 1)⌉
      let a := (j - 2).toNat
      Algebraic.divNat (((pos / 2 ^ (j - a) : Rat) : α) / MathFunctions.exp
        (((e * k - j : Rat) : α) * MathFunctions.log ((2 : Rat) : α)
          + (e : α) * MathFunctions.log ((base / 2 ^ k : Rat) : α))) (2 ^ a)

/-- The sine and cosine of `θ(pos, i; d)`, from `pos = h + l` with `l = pos % 2 ^ Nat.log2 block`,
the remainder by the largest power of two at most `block` (`1` at `block = 0`): the sines and
cosines of `angle h i d` and `angle l i d`, joined by the angle-addition formulas. Both parts take
binary digits of `pos`, so a binary format that represents `pos` exactly represents them. A format
with eight significand bits casts every `l` below `256` exactly, so consecutive positions keep
distinct angles while `h` is representable. At block `1`, `l = 0`. -/
def PositionalEncoding.sinCos (block pos i d : Nat) (base : Rat := 10000) : α × α :=
  let low := pos % 2 ^ Nat.log2 block
  let a : α := angle (pos - low) i d base
  let b : α := angle low i d base
  (MathFunctions.sin a * MathFunctions.cos b + MathFunctions.cos a * MathFunctions.sin b,
    MathFunctions.cos a * MathFunctions.cos b - MathFunctions.sin a * MathFunctions.sin b)

/-- The RoPE factors `(cos θ, sin θ)` of feature `j` of `d` at position `pos`, for the angle `θ`
of pair `j / 2` (`sinCos`), and `(1, 0)` at an unpaired last feature (`j` even and `j + 1 = d`),
which the rotation returns unchanged. -/
def PositionalEncoding.ropeFactors (block pos j d : Nat) (base : Rat := 10000) : α × α :=
  let θ : α × α := sinCos block pos (j / 2) d base
  (if j % 2 = 0 ∧ j + 1 = d then 1 else θ.2, if j % 2 = 0 ∧ j + 1 = d then 0 else θ.1)

end TorchLean

namespace TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/-- The sinusoidal positional encoding of shape `s`, positions along `dim` and features along
`featureDim`: feature `2 * i` is `sin θ` and feature `2 * i + 1` is `cos θ` for the angle
`θ(p + startPos, i; d)` of position `p` and feature extent `d`, formed with `block` and `base`
(`PositionalEncoding.sinCos`). -/
def sinusoidalPositionalEncoding (s : Shape) (dim featureDim : Fin s.rank)
    (_h : dim ≠ featureDim) (startPos : Nat := 0)
    (block : Nat := 256) (base : Rat := 10000) : Tensor α s :=
  Tensor.ofCoordFn fun c =>
    let j := (Shape.Coord.get c featureDim).val
    let θ : α × α := PositionalEncoding.sinCos block (startPos + (Shape.Coord.get c dim).val)
      (j / 2) (s.extent featureDim) base
    if j % 2 = 0 then θ.1 else θ.2

/-- The cosine factors of `rope` on shape `s`, positions along `dim` and features along
`featureDim`: the first component of `PositionalEncoding.ropeFactors`, `cos θ` at feature `j` for
the angle `θ` of pair `j / 2`, formed with `block` and `base`, and `1` at an unpaired last
feature. -/
def ropeCos (s : Shape) (dim featureDim : Fin s.rank) (_h : dim ≠ featureDim)
    (startPos : Nat := 0) (block : Nat := 256) (base : Rat := 10000) : Tensor α s :=
  Tensor.ofCoordFn fun c =>
    (PositionalEncoding.ropeFactors (α := α) block (startPos + (Shape.Coord.get c dim).val)
      (Shape.Coord.get c featureDim).val (s.extent featureDim) base).1

/-- The sine factors of `rope` on shape `s`, positions along `dim` and features along
`featureDim`: the second component of `PositionalEncoding.ropeFactors`, `sin θ` at feature `j`
for the angle `θ` of pair `j / 2`, formed with `block` and `base`, and `0` at an unpaired last
feature. -/
def ropeSin (s : Shape) (dim featureDim : Fin s.rank) (_h : dim ≠ featureDim)
    (startPos : Nat := 0) (block : Nat := 256) (base : Rat := 10000) : Tensor α s :=
  Tensor.ofCoordFn fun c =>
    (PositionalEncoding.ropeFactors (α := α) block (startPos + (Shape.Coord.get c dim).val)
      (Shape.Coord.get c featureDim).val (s.extent featureDim) base).2

/-- Rotary position embedding of `x`, positions along `dim` and feature pairs along `featureDim`:
the pair `(a, b)` becomes `(a * cos θ + (-b) * sin θ, b * cos θ + a * sin θ)` with the factors
`(cos θ, sin θ)` of `PositionalEncoding.ropeFactors`, read once per entry, and an unpaired last
feature is returned unchanged. -/
def rope {s : Shape} (x : Tensor α s) (dim featureDim : Fin s.rank) (_h : dim ≠ featureDim)
    (startPos : Nat := 0) (block : Nat := 256) (base : Rat := 10000) : Tensor α s :=
  Tensor.ofCoordFn fun c =>
    let j := Shape.Coord.get c featureDim
    let factors : α × α := PositionalEncoding.ropeFactors block
      (startPos + (Shape.Coord.get c dim).val) j.val (s.extent featureDim) base
    if j.val % 2 = 0 then
      if hNext : j.val + 1 < s.extent featureDim then
        x c * factors.1 + -x (Shape.Coord.update c featureDim ⟨j.val + 1, hNext⟩) * factors.2
      else x c
    else
      x c * factors.1 + x (Shape.Coord.update c featureDim
        ⟨j.val - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ 1) j.isLt⟩) * factors.2

end TorchLean.Tensor
