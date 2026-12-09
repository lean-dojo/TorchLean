/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Functional

/-!
# Selective Mamba

The Mamba-1 recurrence, expressed through the same differentiable operations used by other
TorchLean layers. A token determines its convolution feature, time step, and input/output state
vectors. The previous hidden state enters only the affine state update.

Projection matrices are `[out, in]`, the layout of `Linear`, and each projection of a vector is
one `nn.functional.linear`, with the time-step bias for `dtProj` and no bias for the others. The
convolution kernel is newest-first. The parameters store `logA`, and `A = exp(logA)` is computed
before the recurrence, so over the reals every continuous-time rate `-A` is negative throughout
training. Floating-point overflow and underflow follow the chosen backend's arithmetic.

`step` and `run` carry both the hidden state and projected-token history. Keeping references
in that cache lets a continued computation retain gradients through earlier chunks. Callers that
want truncated backpropagation can detach those references themselves.

We wrote the step by hand from Algorithm 2 and Figure 3 of Gu and Dao (2024). `Delta` is `softplus`
of a bias plus a projection (Algorithm 2, line 4), `B_t` and `C_t` are the `Linear_N` maps of their
Section 3.2, and SiLU acts on both branches as in Figure 3. Our rates `exp(logA)` are the positive
`−A` of the paper. The transition `exp(-Delta * A)` is the zero-order hold of their eq. (4), but the
input term is the first-order `Delta * B`, the `dB` of the authors' `mamba_simple.py`, where eq. (4)
multiplies it by `(ΔA)⁻¹(exp(ΔA) − I)`. At `Delta = 0.01` that factor is about `0.995` for rate `1`
and `0.924` for rate `16`. The `dSkip * u` readout term is the same code's `D * x`, which eq. (2b)
leaves out. `dtProj` is Section 3.6's low-rank `Linear_D(Linear_R(x))` taken at full rank. The layer
runs token by token, where the authors' default block uses a fused variable-coefficient scan.

Importing a reference checkpoint:

- `convKernel` is indexed `(tap, channel)` with taps newest-first. PyTorch's depthwise `conv1d`
  weight is `(channel, 1, tap)` with taps oldest-first, so import needs a transpose and a reversal.
- The projections are stored as `nn.Linear` stores its weight: `xProj` and `zProj` are the two
  halves of the rows of `in_proj.weight` and `outProj` is `out_proj.weight`, with no transpose.
- `dtProj` is one square `innerWidth × innerWidth` map. The reference model factors it through
  `dt_rank` (`x_proj` then `dt_proj`), and the two factors must be multiplied out before loading.
- `bProj` and `cProj` are separate `stateWidth × innerWidth` matrices, while the reference model
  packs `B`, `C`, and the `dt` input into one `x_proj` output.

The stages of a step are separate functions over arbitrary intermediate references:
`causalDepthwiseConv` of a projected history, `delta`, `stateStep` and `stateReadout`.
`step` also accepts rate magnitudes, an already-projected history and a gate input in place of
`exp(logA)` and the raw token.
Three forms that agree over the reals and round differently are options of `Schedule`: where the
readout adds `dSkip * u` (after the state product, or folded in first), the operand order of the
convolution products, and whether the rate exponent is negated or multiplied by `-1`.

Under the pure interpreter `run` is a stateful scan of `step`, and
`TorchLean/NN/StateSpace/Causality.lean` proves, at every schedule and rate tensor, that chunks
compose (`Mamba.run_append`) and that appended tokens leave earlier outputs unchanged
(`Mamba.run_causal`). No theorem proves its
gradients, and no test compares it with PyTorch.

References:
- Albert Gu and Tri Dao (2024), "Mamba: Linear-Time Sequence Modeling with Selective State
  Spaces", COLM 2024, arXiv:2312.00752, eqs. (2a), (2b) and (4), Algorithm 2, Sections 3.2 and
  3.6, Figure 3.
- `mamba_ssm/modules/mamba_simple.py` in github.com/state-spaces/mamba, the `Mamba.step` update.
-/

@[expose] public section

namespace TorchLean.Mamba

open TorchLean.Tensor
open Ops

/-- Dimensions inside a selective Mamba layer, independently of its input and output widths. -/
structure Options where
  /-- Expanded channels per output feature: `innerWidth = expansion * outputWidth`. -/
  expansion : Nat := 2
  /-- Number of diagonal recurrent states carried by each expanded channel. -/
  stateWidth : Nat := 16
  /-- Number of newest-first taps in the causal depthwise convolution. -/
  kernelWidth : Nat := 4
deriving Repr, DecidableEq

/-- Reject empty internal axes before a layer allocates parameters or records operations. -/
def Options.validate (options : Options) : Except String Unit := do
  if options.expansion = 0 then
    throw "Mamba: expansion must be positive"
  if options.stateWidth = 0 then
    throw "Mamba: state width must be positive"
  if options.kernelWidth = 0 then
    throw "Mamba: kernel width must be positive"

/--
The eleven trainable tensors, the projections `[out, in]` as in `Linear`.

The content, gate, B, C, and output projections have no bias. The convolution and time-step
projection each have a bias. `logA` parameterizes positive rate magnitudes, and `dSkip` multiplies
the activated convolution feature `u` in the readout term `dSkip * u`.
-/
structure Parameters (T : Shape → Type)
    (inputWidth innerWidth stateWidth outputWidth kernelWidth : Nat) where
  /-- Project raw tokens into the content path carried by the convolution cache. -/
  xProj : T [innerWidth, inputWidth]
  /-- Project raw tokens into the SiLU gate, independently of the convolution path. -/
  zProj : T [innerWidth, inputWidth]
  /-- Depthwise taps: row zero multiplies the current projected token. -/
  convKernel : T [kernelWidth, innerWidth]
  /-- Additive channel bias before the content SiLU. -/
  convBias : T [innerWidth]
  /-- Dense map from activated content to per-channel time steps before softplus. -/
  dtProj : T [innerWidth, innerWidth]
  /-- Time-step bias before softplus, stored separately from the dense projection. -/
  dtBias : T [innerWidth]
  /-- Logarithms of rate magnitudes, with transitions `exp(-delta * exp(logA))`. -/
  logA : T [innerWidth, stateWidth]
  /-- Produce a token's B vector, shared by the expanded channels. -/
  bProj : T [stateWidth, innerWidth]
  /-- Produce a token's C vector for reading out the updated state. -/
  cProj : T [stateWidth, innerWidth]
  /-- Per-channel coefficient of the direct `D * u` readout path. -/
  dSkip : T [innerWidth]
  /-- Project gated expanded channels back to the requested output width. -/
  outProj : T [outputWidth, innerWidth]

/--
State at a chunk boundary.

`history[0]` is the most recent projected content token, before convolution and SiLU. A step
prepends the current token's projection and keeps at most `kernelWidth` entries, and missing
entries mean zero padding. The hidden state has one `stateWidth` vector for each expanded channel.
-/
structure State (T : Shape → Type) (innerWidth stateWidth : Nat) where
  /-- Diagonal state after the last processed token. -/
  hidden : T [innerWidth, stateWidth]
  /-- Projected content tokens in newest-first order. -/
  history : Array (T [innerWidth])

variable {α : Type} [Storage α] [Context α]
variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
variable {inputWidth innerWidth stateWidth outputWidth kernelWidth : Nat}

/--
Forms of a step that agree over the reals and round differently. The defaults are what `nn.mamba`
executes.
-/
structure Schedule where
  /-- Start each channel's readout sum at `dSkip * u` and add the state terms `h[d,n] * C[n]` in
  increasing `n`. By default the state is contracted with `C` from zero and `dSkip * u` is added
  to the product. -/
  skipFirst : Bool := false
  /-- Multiply each convolution history token by its tap weight with the token on the left. By
  default the tap weight is on the left. -/
  tokenFirst : Bool := false
  /-- Negate the scaled rates `Delta * rate` with `neg`. By default they are multiplied by `-1`. -/
  negate : Bool := false
deriving Repr, DecidableEq

/--
Causal depthwise convolution of a newest-first history of projected content tokens.

`history[0]` is the current projected token, `history[1]` the previous one, and missing entries
are zero padding. Channel `c` of the result is `convBias[c] + Σ_tap convKernel[tap, c] *
history[tap][c]`, added in tap order. With `tokenFirst` each product is
`history[tap][c] * convKernel[tap, c]`.
-/
def causalDepthwiseConv
    (parameters : Parameters (Ref (m := m) (α := α))
      inputWidth innerWidth stateWidth outputWidth kernelWidth)
    (history : Array (Ref (m := m) (α := α) [innerWidth]))
    (tokenFirst : Bool := false) :
    m (Ref (m := m) (α := α) [innerWidth]) := do
  let padding ← Ops.const (m := m) (α := α) (Tensor.full [innerWidth] (0 : α))
  (List.finRange kernelWidth).foldlM (init := parameters.convBias)
    fun acc tap => do
      let weight ← Ops.apply (m := m) (α := α)
          (.indexAt ⟨0, Shape.AxisInBounds.proof⟩ tap) (parameters.convKernel, ())
      let token := history[tap.val]?.getD padding
      let term ←
        if tokenFirst then
          Ops.apply (m := m) (α := α) .mul (token, weight, ())
        else
          Ops.apply (m := m) (α := α) .mul (weight, token, ())
      Ops.apply (m := m) (α := α) .add (acc, term, ())

/-- The positive time steps `Delta = softplus(dtProj u + dtBias)` of an activated convolution
feature `u`. -/
def delta
    (parameters : Parameters (Ref (m := m) (α := α))
      inputWidth innerWidth stateWidth outputWidth kernelWidth)
    (u : Ref (m := m) (α := α) [innerWidth]) :
    m (Ref (m := m) (α := α) [innerWidth]) := do
  let deltaPre ← nn.functional.linear (m := m) (α := α) (leadingShape := []) u parameters.dtProj
      (some parameters.dtBias)
  Ops.apply (m := m) (α := α) (.softplus (s := [innerWidth]))
    (deltaPre, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar 1)), ())

/--
The diagonal state update from the time steps `delta`, the token's `B` vector `b` and the feature
`u`:

`h'[d,n] = exp(-(delta[d] * rates[d,n])) * h[d,n] + (delta[d] * b[n]) * u[d]`.

The step passes `delta parameters u` and `bProj u`. By default the exponent is
`(delta[d] * rates[d,n]) * -1`, and `negate` takes `neg` instead.
-/
def stateStep
    (rates : Ref (m := m) (α := α) [innerWidth, stateWidth])
    (hidden : Ref (m := m) (α := α) [innerWidth, stateWidth])
    (u delta : Ref (m := m) (α := α) [innerWidth])
    (b : Ref (m := m) (α := α) [stateWidth])
    (negate : Bool := false) :
    m (Ref (m := m) (α := α) [innerWidth, stateWidth]) := do
  -- Each channel has its own time step across its state coordinates, and all channels share the
  -- token's B vector.
  let deltaState ← Ops.apply (m := m) (α := α)
      (.broadcast (Shape.canBroadcastTo_keepAxis [innerWidth, stateWidth] 1).dims
        (Shape.canBroadcastTo_keepAxis [innerWidth, stateWidth] 1).broadcastDims)
      ((← Ops.apply (m := m) (α := α)
          (.reshape (t := Shape.keepAxis [innerWidth, stateWidth] 1)
            (Shape.size_keepAxis [innerWidth, stateWidth] 1).symm) (delta, ())), ())
  let bState ← Ops.apply (m := m) (α := α)
      (.broadcast (Shape.canBroadcastTo_keepAxis [innerWidth, stateWidth] 0).dims
        (Shape.canBroadcastTo_keepAxis [innerWidth, stateWidth] 0).broadcastDims)
      ((← Ops.apply (m := m) (α := α)
          (.reshape (t := Shape.keepAxis [innerWidth, stateWidth] 0)
            (Shape.size_keepAxis [innerWidth, stateWidth] 0).symm) (b, ())), ())
  let uState ← Ops.apply (m := m) (α := α)
      (.broadcast (Shape.canBroadcastTo_keepAxis [innerWidth, stateWidth] 1).dims
        (Shape.canBroadcastTo_keepAxis [innerWidth, stateWidth] 1).broadcastDims)
      ((← Ops.apply (m := m) (α := α)
          (.reshape (t := Shape.keepAxis [innerWidth, stateWidth] 1)
            (Shape.size_keepAxis [innerWidth, stateWidth] 1).symm) (u, ())), ())
  let scaledRates ← Ops.apply (m := m) (α := α) .mul (deltaState, rates, ())
  let negativeRates ←
    if negate then
      Ops.apply (m := m) (α := α) .neg (scaledRates, ())
    else
      Ops.apply (m := m) (α := α) .scale
        (scaledRates, .data
          (Ops.dataConst (m := m) (α := α) (Tensor.scalar (-1 : α))), ())
  let retention ← Ops.apply (m := m) (α := α) .exp (negativeRates, ())
  let retained ← Ops.apply (m := m) (α := α) .mul
      (retention, hidden, ())
  let deltaB ← Ops.apply (m := m) (α := α) .mul (deltaState, bState, ())
  let written ← Ops.apply (m := m) (α := α) .mul (deltaB, uState, ())
  Ops.apply (m := m) (α := α) .add (retained, written, ())

/--
The readout of the updated state `hidden` with the token's `C` vector `c`, plus the skip term:
`y[d] = dSkip[d] * u[d] + Σ_n hidden[d,n] * c[n]`.

By default the state is contracted with `c` from zero and `dSkip * u` is added to the product.
With `skipFirst` each channel's sum starts at `dSkip[d] * u[d]` and adds `hidden[d,n] * c[n]` in
increasing `n`.
-/
def stateReadout
    (parameters : Parameters (Ref (m := m) (α := α))
      inputWidth innerWidth stateWidth outputWidth kernelWidth)
    (hidden : Ref (m := m) (α := α) [innerWidth, stateWidth])
    (u : Ref (m := m) (α := α) [innerWidth])
    (c : Ref (m := m) (α := α) [stateWidth])
    (skipFirst : Bool := false) :
    m (Ref (m := m) (α := α) [innerWidth]) := do
  if skipFirst then
    let cState ← Ops.apply (m := m) (α := α)
        (.broadcast (Shape.canBroadcastTo_keepAxis [innerWidth, stateWidth] 0).dims
          (Shape.canBroadcastTo_keepAxis [innerWidth, stateWidth] 0).broadcastDims)
        ((← Ops.apply (m := m) (α := α)
            (.reshape (t := Shape.keepAxis [innerWidth, stateWidth] 0)
              (Shape.size_keepAxis [innerWidth, stateWidth] 0).symm) (c, ())), ())
    let terms ← Ops.apply (m := m) (α := α) .mul (hidden, cState, ())
    let columns ← Ops.apply (m := m) (α := α)
        (.permute (s := [innerWidth, stateWidth])
          (Shape.adjacentSwap [innerWidth, stateWidth] 0) [stateWidth, innerWidth]
          (by tensor_shape)) (terms, ())
    let skip ← Ops.apply (m := m) (α := α) .mul (parameters.dSkip, u, ())
    (List.finRange stateWidth).foldlM (init := skip) fun acc n => do
      let column ← Ops.apply (m := m) (α := α)
          (.indexAt ⟨0, Shape.AxisInBounds.proof⟩ n) (columns, ())
      Ops.apply (m := m) (α := α) .add (acc, column, ())
  else
    let cColumn ← Ops.apply (m := m) (α := α)
        (.reshape (t := [stateWidth, 1]) (by simp)) (c, ())
    let readoutColumn : Ref (m := m) (α := α) [innerWidth, 1] ←
      Ops.apply (m := m) (α := α)
        (.matmul (batchA := []) (batchB := []) (batch := []) false false (fun h => nomatch h)
          (fun h => nomatch h) Shape.BroadcastTo.proof Shape.BroadcastTo.proof)
        (hidden, cColumn, ())
    let readout ← Ops.apply (m := m) (α := α)
        (.reshape (t := [innerWidth]) (by simp)) (readoutColumn, ())
    let skip ← Ops.apply (m := m) (α := α) .mul (parameters.dSkip, u, ())
    Ops.apply (m := m) (α := α) .add (skip, readout, ())

/-- Start a fresh sequence with zero recurrent state and zero-padded convolution history. -/
def zeroState : m (State (Ref (m := m) (α := α)) innerWidth stateWidth) := do
  let hidden ← Ops.const (m := m) (α := α) (Tensor.full [innerWidth, stateWidth] (0 : α))
  pure ⟨hidden, #[]⟩

/--
Advance one token using the selective Mamba-1 equations.

With `u = SiLU(causalConv(xProj x))`, the update is
`h'[d,n] = exp(-softplus(dtProj u + dtBias)[d] * exp(logA[d,n])) * h[d,n]
          + (delta[d] * (bProj u)[n]) * u[d]`.
The readout contracts `h'` with `cProj u`, adds `dSkip * u`, gates by `SiLU(zProj x)`,
and applies `outProj`. `schedule` selects the rounding forms.

`rates` replaces the rate magnitudes `exp(logA)`, which are then not computed and `logA` is not
read. Sharing one rate reference across a sequence, as `run` does, avoids recording the same
exponential for every token; the reference participates in every transition, so reverse
accumulation sums the rate gradients of all tokens.

`projectedHistory` replaces the newest-first history `xProj x` followed by `state.history`: it
must hold the current projected content token first. `projectedGate` replaces the gate input
`zProj x`. With both, `x` and `state.history` are not read. The returned history is the one the
convolution read, cut to `kernelWidth` entries.
-/
def step
    (parameters : Parameters (Ref (m := m) (α := α))
      inputWidth innerWidth stateWidth outputWidth kernelWidth)
    (state : State (Ref (m := m) (α := α)) innerWidth stateWidth)
    (x : Ref (m := m) (α := α) [inputWidth])
    (schedule : Schedule := {})
    (rates : Option (Ref (m := m) (α := α) [innerWidth, stateWidth]) := none)
    (projectedHistory : Option (Array (Ref (m := m) (α := α) [innerWidth])) := none)
    (projectedGate : Option (Ref (m := m) (α := α) [innerWidth]) := none) :
    m (State (Ref (m := m) (α := α)) innerWidth stateWidth ×
      Ref (m := m) (α := α) [outputWidth]) := do
  let rates ← match rates with
    | some rates => pure rates
    | none => Ops.apply (m := m) (α := α) .exp (parameters.logA, ())
  let history ← match projectedHistory with
    | some history => pure (history.take kernelWidth)
    | none => do
        let xPath : Ref (m := m) (α := α) [innerWidth] ←
          nn.functional.linear (m := m) (α := α) (leadingShape := []) x parameters.xProj
        pure ((#[xPath] ++ state.history).take kernelWidth)
  let zPath ← match projectedGate with
    | some zPath => pure zPath
    | none => nn.functional.linear (m := m) (α := α) (leadingShape := []) x parameters.zProj
  let convolution ← causalDepthwiseConv parameters history schedule.tokenFirst
  let u ← Ops.apply (m := m) (α := α) .silu (convolution, ())
  let timeSteps ← delta parameters u
  let b ← nn.functional.linear (m := m) (α := α) (leadingShape := []) u parameters.bProj
  let c ← nn.functional.linear (m := m) (α := α) (leadingShape := []) u parameters.cProj
  let hidden ← stateStep rates state.hidden u timeSteps b schedule.negate
  -- Contract the updated state against C and add D*u, then apply the SiLU output gate.
  let y ← stateReadout parameters hidden u c schedule.skipFirst
  let gate ← Ops.apply (m := m) (α := α) .silu (zPath, ())
  let gated ← Ops.apply (m := m) (α := α) .mul (y, gate, ())
  let output ← nn.functional.linear (m := m) (α := α) (leadingShape := []) gated parameters.outProj
  pure (⟨hidden, history⟩, output)

/--
Run a chunk and return the complete cache needed by the next chunk, together with its outputs.

An empty chunk preserves both pieces of state. Chunk boundaries introduce no detach operation:
using the returned references in a later chunk keeps gradients through the earlier computation.

Every token is a `step` at `schedule` on one rate reference: `rates`, or else `exp(logA)` computed
once. With `rates`, `logA` is not read, so any rate tensor can drive the recurrence.
-/
def run
    (parameters : Parameters (Ref (m := m) (α := α))
      inputWidth innerWidth stateWidth outputWidth kernelWidth)
    (state : State (Ref (m := m) (α := α)) innerWidth stateWidth)
    (xs : Array (Ref (m := m) (α := α) [inputWidth]))
    (schedule : Schedule := {})
    (rates : Option (Ref (m := m) (α := α) [innerWidth, stateWidth]) := none) :
    m (State (Ref (m := m) (α := α)) innerWidth stateWidth ×
      Array (Ref (m := m) (α := α) [outputWidth])) := do
  if xs.isEmpty then
    return (state, #[])
  let rates ← match rates with
    | some rates => pure rates
    | none => Ops.apply (m := m) (α := α) .exp (parameters.logA, ())
  xs.foldlM (init := (state, #[])) fun (previous, outputs) x => do
    let (next, output) ← step parameters previous x schedule (some rates)
    pure (next, outputs.push output)

end TorchLean.Mamba
