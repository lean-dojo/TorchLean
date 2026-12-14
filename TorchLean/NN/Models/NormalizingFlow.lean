/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder
public import TorchLean.NN.Loss
public import TorchLean.Tensor.LinearAlgebra.Algorithms
public import TorchLean.Tensor.LinearAlgebra.Identity

/-!
# Normalizing flows: RealNVP and Glow

A normalizing flow models a density on `ℝⁿ` by an invertible map `f` onto a standard normal latent
`z = f(x)`. By the change of variables its log-likelihood is exact,

`log p(x) = log 𝒩(f(x); 0, I) + log |det ∂f/∂x| = -½ ‖f(x)‖² - (n/2) log 2π + log |det ∂f/∂x|`,

and a sample is `f⁻¹(z)` for `z ~ 𝒩(0, I)`. `nn.NormalizingFlow batchShape event` is such a map on
the events `event` of a batch: `forward` returns `f(x)` and the log-determinant `log |det ∂f/∂x|` of
each sample, composed from the registered operators, and `inverse` is `f⁻¹`. `NormalizingFlow.comp`
runs one flow after another and adds their log-determinants. `NormalizingFlow.logProb` is the
log-likelihood as a model, trained by minimizing `Loss.negativeLogLikelihood` with gradients from
the autograd tape, and `NormalizingFlow.transform` is `f`.

Each step has a triangular or LU-factored Jacobian, so its log-determinant is a sum:

- `NormalizingFlow.affineCoupling mask scale translation` (Dinh, Sohl-Dickstein and Bengio,
  Sections 3.2-3.4). With `b` the mask, `s` the scale and `t` the translation network, and
  `where(b, u, v)` the entry of `u` where `b` holds and of `v` elsewhere, the networks read
  `x' = where(b, x, 0)`, `s' = where(b, 0, s(x'))` and `t' = where(b, 0, t(x'))`, and
  `y = where(b, x, x ⊙ exp(s') + t')`. The entries that the mask keeps pass through and condition
  the others, so the Jacobian is triangular with diagonal `exp(s')` and `log |det| = Σ s'`. The
  inverse is `x = where(b, y, (y - t'(y)) ⊙ exp(-s'(y)))`. The selections are Boolean: a kept
  entry keeps the input's bit representation, a negative zero included, and a prediction of the
  networks at a kept entry, even `±∞`, does not reach the output or the log-determinant, where a
  `0/1` mask would multiply it by zero (`∞ · 0` is a NaN).
- `NormalizingFlow.actNorm` (Kingma and Dhariwal, Section 3.1): the per-channel affine map
  `y = exp(logScale) ⊙ x + bias`, with `log |det| = P Σ logScale` over `P` positions. The inverse
  is `x = exp(-logScale) ⊙ (y - bias)`, the bias taken off first.
- `NormalizingFlow.invertibleConv1x1` (Section 3.2): the `1 × 1` convolution by a `C × C` matrix in
  the LU form `W = P L (U + diag(exp(logScale)))`, `P` the fixed reversal of the channels, `L` unit
  lower and `U` strictly upper triangular, so `log |det W| = Σ logScale` and
  `log |det| = P Σ logScale`.

Both inverses take the difference, `y - bias` or `y - t'(y)`, before the scaling, so that a `y`
near the offset cancels exactly. Where that unscaled difference is not finite, they halve each
operand and double the scale (`scaledDifference`), so that the result is finite where the scaling
shrinks the difference enough.

`nn.realNVP` alternates affine couplings with checkerboard masks on vectors, each scale network
`nn.mlp` followed by `tanh`. `nn.glow` stacks Glow steps (actnorm, invertible `1 × 1` convolution,
affine coupling over the channel halves with convolutional networks) on images. Both are the flows
of one scale: the multi-scale architecture of the papers, which squeezes the image and factors out
half of the variables at each level, is not built. Actnorm starts at the identity rather than from
the statistics of a first batch, and the scale and translation networks of a coupling read all the
channels with the transformed ones masked to zero, instead of the kept half alone.

References:

- L. Dinh, J. Sohl-Dickstein and S. Bengio, "Density estimation using Real NVP", ICLR 2017.
  https://arxiv.org/abs/1605.08803
- D. P. Kingma and P. Dhariwal, "Glow: Generative Flow with Invertible 1x1 Convolutions",
  NeurIPS 2018. https://arxiv.org/abs/1807.03039
-/

@[expose] public section

open scoped TorchLean.nn.Sequential
open FloatLib.Numerics (MathFunctions)

namespace TorchLean

open Ops

namespace nn

/-- An invertible map `f` on the events `event` of the samples of `batchShape`, a step or a stack of
steps of a normalizing flow. Its state, roles and checks are a `StateSpec`, as a layer's. -/
structure NormalizingFlow (batchShape event : Shape) extends StateSpec where
  kind := "NormalizingFlow"
  /-- What a training forward does to the buffers, none by default, as `Layer.bufferEffect`. -/
  bufferEffect : BufferEffect stateShapes (batchShape ++ event) := .none
  /-- `f(x)` and the log-determinant `log |det ∂f/∂x|` of each sample. -/
  forward : Mode → ∀ {α : Type}, [Storage α] → [Context α] →
    ∀ {m : Type → Type}, [Monad m] → [Ops (m := m) (α := α)] →
      Pack (Ref (m := m) (α := α)) stateShapes → Ref (m := m) (α := α) (batchShape ++ event) →
        m (Ref (m := m) (α := α) (batchShape ++ event) × Ref (m := m) (α := α) batchShape)
  /-- `f⁻¹` in evaluation mode, `none` when a matrix inverse fails or when a coupling's networks
  fail under the checked pure interpreter: an operator with no rule at the scalar, or an argument
  outside the domain of an operator's rule. -/
  inverse : ∀ {α : Type}, [Storage α] → [Context α] →
    TensorPack α stateShapes → Tensor α (batchShape ++ event) →
      Option (Tensor α (batchShape ++ event))

namespace NormalizingFlow

/-- The sum over the event axes of each sample of `x`. -/
def sumEvent {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (batchShape event : Shape) (x : Ref (m := m) (α := α) (batchShape ++ event)) :
    m (Ref (m := m) (α := α) batchShape) := do
  let rows ← Ops.apply (m := m) (α := α)
    (.reshape (s := batchShape ++ event) (t := [batchShape.size, event.size])
      (by simp [Shape.size_append])) (x, ())
  let sums ← functional.sum (m := m) (α := α) rows (some [⟨1, by simp⟩])
  Ops.apply (m := m) (α := α)
    (.reshape (s := [batchShape.size]) (t := batchShape) (by simp)) (sums, ())

/-- The samples of `batchShape ++ channels × rest` as `[samples, channels, positions]`. -/
def channelRows {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Ops (m := m) (α := α)] [Functor m] {channels : Nat} {rest : Shape}
    (batchShape : Shape) (x : Ref (m := m) (α := α) (batchShape ++ .dim channels rest)) :
    m (Ref (m := m) (α := α) [batchShape.size, channels, rest.size]) :=
  Ops.apply (m := m) (α := α)
    (.reshape (s := batchShape ++ .dim channels rest) (t := [batchShape.size, channels, rest.size])
      (by simp [Shape.size_append])) (x, ())

/-- The inverse of `channelRows`. -/
def ofChannelRows {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Ops (m := m) (α := α)] [Functor m] {channels : Nat} {rest : Shape}
    (batchShape : Shape) (x : Ref (m := m) (α := α) [batchShape.size, channels, rest.size]) :
    m (Ref (m := m) (α := α) (batchShape ++ .dim channels rest)) :=
  Ops.apply (m := m) (α := α)
    (.reshape (s := [batchShape.size, channels, rest.size])
      (t := batchShape ++ Shape.dim channels rest) (by simp [Shape.size_append])) (x, ())

/-- `exp(logScale) ⊙ x + bias` on each channel of `[samples, channels, positions]`. -/
def channelAffine {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {samples channels positions : Nat}
    (logScale bias : Ref (m := m) (α := α) [channels])
    (x : Ref (m := m) (α := α) [samples, channels, positions]) :
    m (Ref (m := m) (α := α) [samples, channels, positions]) := do
  let column := fun (v : Ref (m := m) (α := α) [channels]) =>
    Ops.apply (m := m) (α := α) (.reshape (s := [channels]) (t := [channels, 1]) (by simp)) (v, ())
  let growth ← Ops.apply (m := m) (α := α) (.exp (s := [channels, 1])) (← column logScale, ())
  let scaled ← functional.mul (m := m) (α := α) x growth
  functional.add (m := m) (α := α) scaled (← column bias)

/-- `(y - b) * c` entry by entry, the difference taken first, so that a `y` near `b` cancels before
the scaling and the product `b * c`, which can overflow on its own, is not formed. Where `y - b` is
not finite, it is `(y / 2 - b / 2) * (2 c)`; that difference does not overflow for finite `y` and
`b`, so in binary64 `y = 2^1023`, `b = -2^1023` and `c = 1/2` give `2^1023`, not an infinity.
Halving and doubling are exact unless a value is subnormal or the doubling overflows. Where
`y - b` overflows, its half times `2 c` for a nonzero `c` is normal and an operand whose halving is
inexact is too small to move the rounded difference, so for finite `y` and `b` the second form is
the first rounded as if the exponent were unbounded.

A run of `y - b` that `Op.detach` cuts from the tape gives the factor `f`, `1` or `1/2`, and the
value is `(y f - b f) * (c / f)`, one form on the tape, so the cotangent and the tangent are those
of the form the value takes. The cotangent of the value meets `c / f` before `f`, so in binary64 at
`y = 2^1023`, `b = -2^1023` and `c = 2^-1024` the cotangent `2^1023` gives `y` the gradient `1/2`
rather than doubling to an infinity. At the same `y` and `b` and `c = 3/4`, the cotangent
`3 * 2^1022` times `c / f = 3/2` overflows, so `y` gets an infinity where the cotangent times `c` is
the finite `9 * 2^1020`; that product in one step needs an operator of its own. Choosing between
the two results would split the cotangent where they tie, so that at `y = 1`, `b = 0`, `c = 1` the
cotangent `2^-1074` would give `y` nothing, and would give `c` the gradient `0 * ∞` where `y - b`
overflows. -/
def scaledDifference {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {s : Shape}
    (y b c : Ref (m := m) (α := α) s) : m (Ref (m := m) (α := α) s) := do
  let constant (value : α) := Ops.dataConst (m := m) (α := α) (Tensor.scalar value)
  let probe ← Ops.apply (m := m) (α := α) (.detach (s := s))
    ((← Ops.apply (m := m) (α := α) (.sub (s := s)) (y, b, ())), ())
  let factor ← Ops.apply (m := m) (α := α) (.add (s := s))
    ((← nn.functional.full (m := m) (α := α) s 1),
      (← Ops.apply (m := m) (α := α) (.nanToNum (s := s))
        ((← Ops.apply (m := m) (α := α) (.sub (s := s)) (probe, probe, ())),
          .data (constant (-1 / 2)), .data (constant 0), .data (constant 0), ())), ())
  let scale := fun (x : Ref (m := m) (α := α) s) =>
    Ops.apply (m := m) (α := α) (.mul (s := s)) (x, factor, ())
  let shrink ← Ops.apply (m := m) (α := α) (.mul (s := s))
    (c, (← Ops.apply (m := m) (α := α) (.reciprocal (s := s)) (factor, ())), ())
  Ops.apply (m := m) (α := α) (.mul (s := s))
    ((← Ops.apply (m := m) (α := α) (.sub (s := s)) ((← scale y), (← scale b), ())), shrink, ())

/-- `exp(-logScale) ⊙ (y - bias)` on each channel of `[samples, channels, positions]`, the inverse
of `channelAffine logScale bias`, by `scaledDifference`. -/
def channelAffineInverse {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {samples channels positions : Nat}
    (logScale bias : Ref (m := m) (α := α) [channels])
    (y : Ref (m := m) (α := α) [samples, channels, positions]) :
    m (Ref (m := m) (α := α) [samples, channels, positions]) := do
  let spread := fun (v : Ref (m := m) (α := α) [channels]) => do
    functional.broadcastTo (m := m) (α := α) (t := [samples, channels, positions])
      (← Ops.apply (m := m) (α := α) (.reshape (s := [channels]) (t := [channels, 1]) (by simp))
        (v, ()))
  let shrink ← Ops.apply (m := m) (α := α) (.neg (s := [channels])) (logScale, ())
  let shrink ← Ops.apply (m := m) (α := α) (.exp (s := [channels])) (shrink, ())
  scaledDifference (m := m) (α := α) y (← spread bias) (← spread shrink)

/-- `positions Σ logScale` on every sample, the log-determinant of a per-channel map whose
log-scales are `logScale`. At `batchShape = []` it is the scaled sum itself, with no broadcast node
(`functional.broadcastTo`). -/
def channelLogDet {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {channels : Nat}
    (batchShape : Shape) (positions : Nat) (logScale : Ref (m := m) (α := α) [channels]) :
    m (Ref (m := m) (α := α) batchShape) := do
  let total ← functional.sum (m := m) (α := α) logScale (some [⟨0, by simp⟩])
  let total ← Ops.apply (m := m) (α := α) (.scale (s := Shape.scalar))
    (total, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar (positions : α))), ())
  have : Shape.BroadcastTo Shape.scalar batchShape := ⟨Shape.scalar_canBroadcastTo batchShape⟩
  functional.broadcastTo (m := m) (α := α) total

/-- Glow's actnorm on `batchShape ++ channels × rest`: `exp(logScale) ⊙ x + bias` per channel,
both parameters `[channels]` and zero at the start. PyTorch analogue: the `ActNorm` of the Glow
reference code. -/
def actNorm (channels : Nat) (rest : Shape) (batchShape : Shape := []) :
    NormalizingFlow batchShape (.dim channels rest) where
  kind := s!"ActNorm({channels})"
  stateShapes := [[channels], [channels]]
  init := .cons (.scheme .zeros) (.cons (.scheme .zeros) .nil)
  validateConfig :=
    if channels = 0 then .error "ActNorm: channel count must be positive" else pure ()
  forward := fun _ {α} _ _ {m} _ _ state x =>
    match state with
    | .cons logScale (.cons bias .nil) => do
        let rows ← channelRows (m := m) (α := α) batchShape x
        let y ← channelAffine (m := m) (α := α) logScale bias rows
        pure (← ofChannelRows (m := m) (α := α) batchShape y,
          ← channelLogDet (m := m) (α := α) batchShape rest.size logScale)
  inverse := fun {α} _ _ state y =>
    match state with
    | .cons logScale (.cons bias .nil) =>
        some <| Id.run do
          let rows ← channelRows (m := Id) (α := α) batchShape y
          let x ← channelAffineInverse (m := Id) (α := α) logScale bias rows
          ofChannelRows (m := Id) (α := α) batchShape x

/-- The matrix `P L (U + diag(exp(logScale)))` of `invertibleConv1x1`: `P` the reversal of the
channels, `L` the strict lower triangle of `lower` plus the identity, `U` the strict upper triangle
of `upper`. -/
def luWeight {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {channels : Nat}
    (lower upper : Ref (m := m) (α := α) [channels, channels])
    (logScale : Ref (m := m) (α := α) [channels]) :
    m (Ref (m := m) (α := α) [channels, channels]) := do
  let pattern := fun (keep : Nat → Nat → Bool) =>
    Ops.const (m := m) (α := α) (Tensor.ofCoordFn (s := [channels, channels])
      fun (⟨i, _⟩, ⟨j, _⟩, _) => if keep i j then (1 : α) else 0)
  let matmul := fun (a b : Ref (m := m) (α := α) [channels, channels]) =>
    Ops.apply (m := m) (α := α)
      (.matmul (batchA := []) (batchB := []) (batch := []) (m := channels) (n := channels)
        (p := channels) false false (fun h => nomatch h) (fun h => nomatch h)
        (Shape.CanBroadcastTo.refl _) (Shape.CanBroadcastTo.refl _)) (a, b, ())
  let identity ← pattern (· == ·)
  let lowerMask ← pattern fun i j => j < i
  let upperMask ← pattern fun i j => i < j
  let reversal ← pattern fun i j => i + j + 1 == channels
  let l ← Ops.apply (m := m) (α := α) (.mul (s := [channels, channels])) (lower, lowerMask, ())
  let l ← Ops.apply (m := m) (α := α) (.add (s := [channels, channels])) (l, identity, ())
  let u ← Ops.apply (m := m) (α := α) (.mul (s := [channels, channels])) (upper, upperMask, ())
  let growth ← Ops.apply (m := m) (α := α) (.exp (s := [channels])) (logScale, ())
  let growth ← Ops.apply (m := m) (α := α)
    (.reshape (s := [channels]) (t := [1, channels]) (by simp)) (growth, ())
  let diagonal ← functional.mul (m := m) (α := α) identity growth
  let u ← Ops.apply (m := m) (α := α) (.add (s := [channels, channels])) (u, diagonal, ())
  matmul reversal (← matmul l u)

/-- `W x` at every position of `[samples, channels, positions]`. -/
def mixChannels {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Ops (m := m) (α := α)] [Functor m] {samples channels positions : Nat}
    (weight : Ref (m := m) (α := α) [channels, channels])
    (x : Ref (m := m) (α := α) [samples, channels, positions]) :
    m (Ref (m := m) (α := α) [samples, channels, positions]) :=
  Ops.apply (m := m) (α := α)
    (.matmul (batchA := []) (batchB := [samples]) (batch := [samples]) (m := channels)
      (n := channels) (p := positions) false false (fun h => nomatch h) (fun h => nomatch h)
      (Shape.scalar_canBroadcastTo [samples]) (Shape.CanBroadcastTo.refl _)) (weight, x, ())

/-- Glow's invertible `1 × 1` convolution on `batchShape ++ channels × rest` in the LU form
`W = P L (U + diag(exp(logScale)))` of `luWeight`. Its parameters are `lower` and `upper`
(`[channels, channels]`, from `weightInit`) and `logScale` (`[channels]`, zero), so `W` starts near
the reversal of the channels; Kingma and Dhariwal start from the LU form of a random rotation. The
inverse inverts `W` by `Tensor.inv?`. -/
def invertibleConv1x1 (channels : Nat) (rest : Shape) (batchShape : Shape := [])
    (weightInit : Init.Scheme := .uniform (-0.1) 0.1) :
    Builder (NormalizingFlow batchShape (.dim channels rest)) :=
  withInitializationSeed weightInit fun lowerSeed =>
  withInitializationSeed weightInit fun upperSeed =>
    pure
      { kind := s!"InvertibleConv1x1({channels})"
        stateShapes := [[channels, channels], [channels, channels], [channels]]
        init := .cons (.scheme weightInit lowerSeed)
          (.cons (.scheme weightInit upperSeed) (.cons (.scheme .zeros) .nil))
        validateConfig := do
          if channels = 0 then throw "InvertibleConv1x1: channel count must be positive"
          weightInit.validate
        forward := fun _ {α} _ _ {m} _ _ state x =>
          match state with
          | .cons lower (.cons upper (.cons logScale .nil)) => do
              let weight ← luWeight (m := m) (α := α) lower upper logScale
              let rows ← channelRows (m := m) (α := α) batchShape x
              let y ← mixChannels (m := m) (α := α) weight rows
              pure (← ofChannelRows (m := m) (α := α) batchShape y,
                ← channelLogDet (m := m) (α := α) batchShape rest.size logScale)
        inverse := fun {α} _ _ state y =>
          match state with
          | .cons lower (.cons upper (.cons logScale .nil)) => do
              let weight : Tensor α [channels, channels] :=
                Id.run (luWeight (m := Id) (α := α) lower upper logScale)
              let inverted ← Tensor.inv? weight
              some <| Id.run do
                let rows ← channelRows (m := Id) (α := α) batchShape y
                let x ← mixChannels (m := Id) (α := α) inverted rows
                ofChannelRows (m := Id) (α := α) batchShape x }

variable {batchShape event : Shape}

/-- `f`, then `g`: the log-determinants add, the inverse runs `g⁻¹` and then `f⁻¹`, and the state
is that of `f` followed by that of `g`. The buffer effect of each runs after its forward
(`nn.BufferEffect.observe`), so the composite's is `inForward` when either updates buffers. -/
def comp (f g : NormalizingFlow batchShape event) : NormalizingFlow batchShape event :=
  { f.toStateSpec.append s!"{f.kind}, {g.kind}" g.toStateSpec with
    bufferEffect :=
      if f.bufferEffect.updatesBuffers || g.bufferEffect.updatesBuffers then .inForward else .none
    forward := fun mode {α} _ _ {m} _ _ state x => do
      let (first, second) := Pack.split (F := Ref (m := m) (α := α))
        (ss₁ := f.stateShapes) (ss₂ := g.stateShapes) state
      let (y, logDetF) ← f.forward mode first x
      f.bufferEffect.observe f.roles mode first x
      let (z, logDetG) ← g.forward mode second y
      g.bufferEffect.observe g.roles mode second y
      pure (z, ← Ops.apply (m := m) (α := α) (.add (s := batchShape)) (logDetF, logDetG, ()))
    inverse := fun {α} _ _ state z => do
      let (first, second) := Pack.split (F := fun s => Tensor α s)
        (ss₁ := f.stateShapes) (ss₂ := g.stateShapes) state
      f.inverse first (← g.inverse second z) }

/-- The flows of `rest` after `first`, by `comp`. -/
def stack (first : NormalizingFlow batchShape event)
    (rest : List (NormalizingFlow batchShape event)) : NormalizingFlow batchShape event :=
  rest.foldl comp first

/-- `where(mask, x, y)` with the full-shape condition `mask` (`Tensor.broadcastLeading` of an
event mask): the entry of `x` where `mask` holds and of `y` elsewhere, by `Op.select`, which sends
the gradient to the selected input only. -/
def selectEvent {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Ops (m := m) (α := α)] [Functor m]
    (batchShape : Shape) {event : Shape} (mask : Tensor Bool (batchShape ++ event))
    (x y : Ref (m := m) (α := α) (batchShape ++ event)) :
    m (Ref (m := m) (α := α) (batchShape ++ event)) :=
  Ops.apply (m := m) (α := α) (.select (s := batchShape ++ event))
    (Ops.dataConst (m := m) (α := α) mask, x, y, ())

/-- The log-scale and translation of `affineCoupling`, `where(b, 0, s(x'))` and
`where(b, 0, t(x'))` on the conditioning input `x' = where(b, x, 0)`, for the full-shape mask `b`
(`Tensor.broadcastLeading` of the event mask). -/
def couplingTerms {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (mask : Tensor Bool (batchShape ++ event)) (scale translation : Sequential (batchShape ++ event)
      (batchShape ++ event)) (mode : Mode)
    (scaleState : Pack (Ref (m := m) (α := α)) (Sequential.stateShapes scale))
    (translationState : Pack (Ref (m := m) (α := α)) (Sequential.stateShapes translation))
    (x : Ref (m := m) (α := α) (batchShape ++ event)) :
    m (Ref (m := m) (α := α) (batchShape ++ event) ×
      Ref (m := m) (α := α) (batchShape ++ event)) := do
  let zeros ← nn.functional.full (m := m) (α := α) (batchShape ++ event) 0
  let input ← selectEvent (m := m) (α := α) batchShape mask x zeros
  let s ← Sequential.forwardState scale mode scaleState input
  let t ← Sequential.forwardState translation mode translationState input
  pure (← selectEvent (m := m) (α := α) batchShape mask zeros s,
    ← selectEvent (m := m) (α := α) batchShape mask zeros t)

/-- The affine coupling of RealNVP: the entries where `mask` is `true` pass through, selected, and
the others are scaled by `exp(s)` and shifted by `t`, the outputs of `scale` and `translation` on
the kept entries (the others set to zero). Its state is that of `scale` followed by that of
`translation`. -/
def affineCoupling (mask : Tensor Bool event)
    (scale translation : Sequential (batchShape ++ event) (batchShape ++ event)) :
    NormalizingFlow batchShape event :=
  -- The event mask at every index of `batchShape`, built once per flow, so every call of
  -- `selectEvent` passes the same tensor, which the CUDA tape uploads once (`LibTorch.uploadMask`).
  let mask := Tensor.broadcastLeading batchShape mask
  { kind := "AffineCoupling"
    stateShapes := Sequential.stateShapes scale ++ Sequential.stateShapes translation
    init := (Sequential.init scale).append (Sequential.init translation)
    roles := (Sequential.roles scale).append (Sequential.roles translation)
    bufferEffect :=
      if Sequential.isBufferUpdating scale || Sequential.isBufferUpdating translation then
        .inForward
      else .none
    validateConfig := do
      Sequential.validate scale
      Sequential.validate translation
    forward := fun mode {α} _ _ {m} _ _ state x => do
      let (scaleState, translationState) := Pack.split (F := Ref (m := m) (α := α))
        (ss₁ := Sequential.stateShapes scale) (ss₂ := Sequential.stateShapes translation) state
      let (s, t) ← couplingTerms (m := m) (α := α) mask scale translation mode scaleState
        translationState x
      let growth ← Ops.apply (m := m) (α := α) (.exp (s := batchShape ++ event)) (s, ())
      let scaled ← Ops.apply (m := m) (α := α) (.mul (s := batchShape ++ event)) (x, growth, ())
      let moved ← Ops.apply (m := m) (α := α) (.add (s := batchShape ++ event)) (scaled, t, ())
      let y ← selectEvent (m := m) (α := α) batchShape mask x moved
      pure (y, ← sumEvent (m := m) (α := α) batchShape event s)
    inverse := fun {α} _ _ state y =>
      let (scaleState, translationState) := Pack.split (F := fun s => Tensor α s)
        (ss₁ := Sequential.stateShapes scale) (ss₂ := Sequential.stateShapes translation) state
      Except.toOption (ε := String) do
        let (s, t) ← couplingTerms (m := Except String) (α := α) mask scale translation .eval
          scaleState translationState y
        let shrink ← Ops.apply (m := Except String) (α := α) (.neg (s := batchShape ++ event))
          (s, ())
        let shrink ← Ops.apply (m := Except String) (α := α) (.exp (s := batchShape ++ event))
          (shrink, ())
        selectEvent (m := Except String) (α := α) batchShape mask y
          (← scaledDifference (m := Except String) (α := α) y t shrink) }

/-- `flow` as a layer whose output `read` computes from `f(x)` and the log-determinant. -/
def toLayer {τ : Shape} (flow : NormalizingFlow batchShape event) (kind : String)
    (read : ∀ {α : Type}, [Storage α] → [Context α] →
      ∀ {m : Type → Type}, [Monad m] → [Ops (m := m) (α := α)] →
        Ref (m := m) (α := α) (batchShape ++ event) → Ref (m := m) (α := α) batchShape →
          m (Ref (m := m) (α := α) τ)) :
    Layer (batchShape ++ event) τ where
  toStateSpec := { flow.toStateSpec with kind }
  bufferEffect := flow.bufferEffect
  forward := fun mode {α} _ _ =>
    fun {m} _ _ =>
      CurriedRef.curry
        (Ref := fun sh => Ops.Ref (m := m) (α := α) sh)
        (ss := flow.stateShapes ++ [batchShape ++ event])
        (β := m (Ops.Ref (m := m) (α := α) τ))
        (fun arguments => do
          let (state, x) :=
            Pack.unsnoc (F := fun sh => Ops.Ref (m := m) (α := α) sh)
              (ss := flow.stateShapes) (τ := batchShape ++ event) arguments
          let (z, logDet) ← flow.forward mode state x
          read z logDet)

/-- The flow `f` itself, `x ↦ f(x)`, as a model. -/
def transform (flow : NormalizingFlow batchShape event) :
    Sequential (batchShape ++ event) (batchShape ++ event) :=
  Sequential.fromLayer (flow.toLayer flow.kind fun {_} _ _ {_} _ _ z _ => pure z)

/-- The exact log-likelihood of each sample under the flow onto a standard normal,
`log p(x) = -½ ‖f(x)‖² - (n/2) log 2π + log |det ∂f/∂x|` with `n = event.size`, as a model.
PyTorch analogue: `TransformedDistribution(Normal(0, 1), ...).log_prob(x)`. -/
def logProb (flow : NormalizingFlow batchShape event) :
    Sequential (batchShape ++ event) batchShape :=
  Sequential.fromLayer <| flow.toLayer s!"LogProb({flow.kind})" fun {α} _ _ {m} _ _ z logDet => do
    let squared ← functional.square (m := m) (α := α) z
    let energy ← sumEvent (m := m) (α := α) batchShape event squared
    let n : α := (event.size : α)
    let logNormal ← functional.affine (m := m) (α := α) energy (-1 / 2)
      (-(n / 2) * MathFunctions.log (2 * MathFunctions.pi))
    Ops.apply (m := m) (α := α) (.add (s := batchShape)) (logNormal, logDet, ())

/-- `logProb` holds the flow's parameters, in the flow's order. -/
theorem stateShapes_logProb (flow : NormalizingFlow batchShape event) :
    Sequential.stateShapes flow.logProb = flow.stateShapes :=
  List.append_nil _

/-- The flow's parameters read from those of `logProb`, such as a trained session's state. -/
def ofLogProbState {α : Type} [Storage α] (flow : NormalizingFlow batchShape event)
    (state : TensorPack α (Sequential.stateShapes flow.logProb)) :
    TensorPack α flow.stateShapes :=
  flow.stateShapes_logProb ▸ state

/-- `f(x)` and the log-determinant under the parameters `state` on tensors, as
`Sequential.functionalCall`: the checks of the flow as a model (`Sequential.validate` of
`transform`), then `forward` under the checked pure interpreter. -/
def functionalCall {α : Type} [Storage α] [Context α] (flow : NormalizingFlow batchShape event)
    (state : TensorPack α flow.stateShapes) (x : Tensor α (batchShape ++ event))
    (mode : Mode := .eval) :
    Except String (Tensor α (batchShape ++ event) × Tensor α batchShape) := do
  Sequential.validate flow.transform
  flow.forward mode (m := Except String) state x

/-- A draw from the flow's distribution: `f⁻¹(z)` for the standard normal draw `z` of `key`
(`Random.normal`), or `none` where `inverse` gives none, such as when a 1×1 convolution's weight
is singular. PyTorch analogue: `TransformedDistribution(Normal(0, 1), ...).sample()`. -/
def sample {α : Type} [Storage α] [Context α] (flow : NormalizingFlow batchShape event)
    (state : TensorPack α flow.stateShapes) (key : UInt64) :
    Option (Tensor α (batchShape ++ event)) :=
  flow.inverse state (Random.normal key)

end NormalizingFlow

/-- Configuration of `nn.realNVP`. -/
structure RealNVP.Config where
  /-- Affine coupling layers; coupling `k` keeps the features `i` with `i % 2 = k % 2`. -/
  couplings : Nat := 4
  /-- The hidden layers of the scale and translation networks, both `nn.mlp`. -/
  network : MLP.Config := { hiddenWidths := [32, 32] }

/-- RealNVP on vectors of `features` entries: `config.couplings` affine couplings with alternating
checkerboard masks, the scale network of each `nn.mlp` followed by `tanh`, its translation network
`nn.mlp`. -/
def realNVP (features : Nat) (config : RealNVP.Config := {}) (batchShape : Shape := []) :
    Builder (NormalizingFlow batchShape [features]) := do
  let coupling (k : Nat) : Builder (NormalizingFlow batchShape [features]) := do
    let mask : Tensor Bool [features] :=
      Tensor.ofFn fun i => i.val % 2 == k % 2
    let scale ← nn.Sequential![mlp features features config.network batchShape, activation .tanh]
    let translation ← mlp features features config.network batchShape
    pure (NormalizingFlow.affineCoupling mask scale translation)
  let first ← coupling 0
  let rest ← (List.range' 1 (config.couplings - 1)).mapM coupling
  let flow := first.stack rest
  pure { flow with
    validateConfig := do
      if features < 2 then throw "RealNVP: at least two features are needed"
      if config.couplings = 0 then throw "RealNVP: at least one coupling is needed"
      flow.validateConfig }

/-- Configuration of `nn.glow`. -/
structure Glow.Config where
  /-- Glow steps, Kingma and Dhariwal's `K`. -/
  steps : Nat := 4
  /-- Hidden channels of the coupling networks (512 in the paper). -/
  hiddenChannels : Nat := 16

/-- A `3 × 3` same-padding convolution from `inChannels` to `outChannels` channels, its kernel drawn
from `weightInit`. -/
def Glow.conv3x3 {inChannels : Nat} (spatial : Tensor Nat [2]) (outChannels : Nat)
    (weightInit : Init.Scheme) (batchShape : Shape) :
    Builder (Sequential (batchShape ++ Shape.dim inChannels (spatial.to Shape))
      (batchShape ++ Shape.dim outChannels (spatial.to Shape))) :=
  conv spatial
    { Shape.Window.samePadding (fun _ => 1) with
      outChannels := outChannels, weightInit? := some weightInit }
    (inChannels := inChannels) (batchShape := batchShape) (outSpatial := spatial)
    (hOut := Shape.Window.convOutputSpatial_samePadding spatial (fun _ => 1))

/-- The coupling network of Glow, `3 × 3 conv → ReLU → 1 × 1 conv → ReLU → 3 × 3 conv` from
`channels` to `channels` channels, its last kernel zero so that the coupling starts as the identity
(Kingma and Dhariwal, Section 3.3). -/
def Glow.network (channels hiddenChannels : Nat) (spatial : Tensor Nat [2]) (batchShape : Shape) :
    Builder (Sequential (batchShape ++ Shape.dim channels (spatial.to Shape))
      (batchShape ++ Shape.dim channels (spatial.to Shape))) :=
  nn.Sequential![
    Glow.conv3x3 spatial hiddenChannels (.uniform (-0.1) 0.1) batchShape (inChannels := channels),
    op .relu,
    conv spatial ((Shape.Window.unit _).convolution hiddenChannels) batchShape
      (inChannels := hiddenChannels) (outSpatial := spatial),
    op .relu,
    Glow.conv3x3 spatial channels .zeros batchShape (inChannels := hiddenChannels)]

/-- Glow on `channels × spatial` images: `config.steps` steps of actnorm, an invertible `1 × 1`
convolution and an affine coupling that keeps the first `channels / 2` channels, its scale network
`Glow.network` followed by `tanh` and its translation network `Glow.network`. -/
def glow (channels : Nat) (spatial : Tensor Nat [2]) (config : Glow.Config := {})
    (batchShape : Shape := []) :
    Builder (NormalizingFlow batchShape (Shape.dim channels (spatial.to Shape))) := do
  let rest := spatial.to Shape
  let mask : Tensor Bool (Shape.dim channels rest) :=
    Tensor.ofCoordFn fun (c, _) => decide (c.val < channels / 2)
  let step (_ : Nat) : Builder (NormalizingFlow batchShape (Shape.dim channels rest)) := do
    let mixing ← NormalizingFlow.invertibleConv1x1 channels rest batchShape
    let scale ← nn.Sequential![Glow.network channels config.hiddenChannels spatial batchShape,
      activation .tanh]
    let translation ← Glow.network channels config.hiddenChannels spatial batchShape
    pure <| (NormalizingFlow.actNorm channels rest batchShape).stack
      [mixing, NormalizingFlow.affineCoupling mask scale translation]
  let first ← step 0
  let others ← (List.range' 1 (config.steps - 1)).mapM step
  let flow := first.stack others
  pure { flow with
    validateConfig := do
      if channels < 2 then throw "Glow: at least two channels are needed"
      if config.steps = 0 then throw "Glow: at least one step is needed"
      if config.hiddenChannels = 0 then throw "Glow: hidden channel count must be positive"
      flow.validateConfig }

end nn

namespace Loss

/-- The negative log-likelihood `-log p(x)` of the samples from their log-likelihoods `logProb`,
the output of `nn.NormalizingFlow.logProb`, reduced by `reduction` (default the mean): the loss of
maximum-likelihood training. -/
def negativeLogLikelihood {α : Type} [TorchLean.Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {batch : Shape} (logProb : Ref (m := m) (α := α) batch) (reduction : Reduction := .mean) :
    m (Ref (m := m) (α := α) Shape.scalar) := do
  let negated ← Ops.apply (m := m) (α := α) (.neg (s := batch)) (logProb, ())
  reduce (m := m) (α := α) negated reduction

end Loss

end TorchLean
