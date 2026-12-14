/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Work
public import TorchLean.NN.IR.Pointwise
public import TorchLeanTest.Harness

/-!
# Checks of the operators' static cost

Checks of `Op.work` (`TorchLean.Tensor.Op.Work`) at generated shapes and attributes.

- The contractions against the formulas of PyTorch 2.13's `torch/utils/flop_counter.py`,
  transcribed below (`mmFlop`, `bmmFlop`, `convFlopCount`, `sdpaFlopCount`): `linear` against
  `addmm`, `matmul` and `scaledMatmul` against `mm` and `bmm`, `contract` of one axis pair
  against `mm`, `conv` in one and two spatial dimensions with groups, stride, padding and
  dilation against the convolution formula, `convTranspose` against its transposed form,
  `scaledDotProductAttention` against SDPA's, `attentionFromScores` against its second `bmm`,
  and `multiheadAttention` against the four `mm`s and the SDPA that PyTorch decomposes it into.
  The convolutions are built by the wire decoder (`Op.decode`) from generated records, which
  decides their proofs.
- Every pointwise operator of `IR.Pointwise.entries` (the registered operators of each entry's
  fragments at the scalar, at Booleans and at integers) and its cost at three shapes: FLOPs are
  counted, FLOPs and transcendentals are a fixed number per entry at every shape, and the
  elements written are the entries of the output ports.
- `Port.bytes` at each element sort, and `custom` without FLOPs.

The shapes are drawn from a fixed seed, so each run checks the same cases.
-/

@[expose] public section

namespace TorchLeanTest.Profiler.Work

open TorchLean
open TorchLeanTest.Harness (expect)

/-! ## PyTorch's formulas, transcribed from `torch/utils/flop_counter.py` -/

/-- `mm_flop`: `m * n * 2 * k` for `[m, k] @ [k, n]`; `addmm_flop` is the same. -/
def mmFlop : List Nat → List Nat → Nat
  | [m, k], [_, n] => m * n * 2 * k
  | _, _ => 0

/-- `bmm_flop`: `b * m * n * 2 * k` for `[b, m, k] @ [b, k, n]`. -/
def bmmFlop : List Nat → List Nat → Nat
  | [b, m, k], [_, _, n] => b * m * n * 2 * k
  | _, _ => 0

/-- `conv_flop_count`: `prod(conv_shape) * prod(filter_size) * batch_size * c_out * c_in * 2`,
with `conv_shape` the spatial extents of the input when `transposed` and of the output
otherwise, and `c_out, c_in, *filter_size = w_shape`. -/
def convFlopCount (x w out : List Nat) (transposed : Bool) : Nat :=
  let convShape := ((if transposed then x else out).drop 2).foldl (· * ·) 1
  match w with
  | cOut :: cIn :: filter => convShape * filter.foldl (· * ·) 1 * x.headD 0 * cOut * cIn * 2
  | _ => 0

/-- `sdpa_flop_count`: `bmm(q, kᵀ) + bmm(attn, v)` over the batch times the heads. -/
def sdpaFlopCount : List Nat → List Nat → List Nat → Nat
  | [b, h, sq, dq], [_, _, sk, _], [_, _, _, dv] =>
    bmmFlop [b * h, sq, dq] [b * h, dq, sk] + bmmFlop [b * h, sq, sk] [b * h, sk, dv]
  | _, _, _ => 0

/-! ## Generated cases -/

/-- A small extent from `1` to `bound`, the `i`-th of seed `seed`. -/
def draw (seed i bound : Nat) : Nat :=
  (seed * 2654435761 + i * 40503 + (seed * i) % 977) % bound + 1

/-- The FLOPs of an erased operator. -/
def flops (o : Σ ins outs, Op ins outs) : Option Nat := o.2.2.work.flops

/-- The shape of the first output port of an erased operator. -/
def outShape (o : Σ ins outs, Op ins outs) : List Nat := (o.2.1.headD default).shape

/-- A convolution in PyTorch's layout from a wire record: input `x`, kernel `w`, and `r` spatial
axes with `stride`, `pad` on both sides, `dilation` and `groups`. -/
def convOf (x w : List Nat) (r stride pad dilation groups : Nat) :
    Option (Σ ins outs, Op ins outs) :=
  let axes := List.range (r + 2)
  let each (n : Nat) := List.replicate r n
  Op.decode ⟨Op.Wire.formatVersion, "conv", [.shape x, .shape w, .nat r, .nats axes, .nats axes,
    .nats (each stride), .nats (each pad), .nats (each pad), .nats (each dilation), .nat groups,
    .shape [x.headD 0]]⟩

/-- A transposed convolution in PyTorch's layout `(I, O / groups, kernel...)` from a wire record,
as `convOf`, with output padding `0`. -/
def convTransposeOf (x w : List Nat) (r stride pad dilation groups : Nat) :
    Option (Σ ins outs, Op ins outs) :=
  let each (n : Nat) := List.replicate r n
  Op.decode ⟨Op.Wire.formatVersion, "convTranspose", [.shape x, .shape w, .nat r,
    .nats (List.range (r + 2)), .nats ([1, 0] ++ (List.range r).map (· + 2)), .nats (each stride),
    .nats (each pad), .nats (each pad), .nats (each 0), .nats (each dilation), .nat groups]⟩

/-- The contraction of the last axis of `[m, n]` with the first of `[n, p]`, from a wire record. -/
def contractOf (m n p : Nat) : Option (Σ ins outs, Op ins outs) :=
  Op.decode ⟨Op.Wire.formatVersion, "contract",
    [.shape [m, n], .shape [n, p], .pairs [(1, 0)], .pairs [], .order .leftFold]⟩

/-- The contractions at 40 generated cases against PyTorch's formulas. -/
def runContractions : IO Unit := do
  for seed in [1:41] do
    let d (i bound : Nat) := draw seed i bound
    let (a, b, m, n, p) := (d 0 3, d 1 3, d 2 6, d 3 6, d 4 6)
    let linear := Op.linear (lead := [a, b]) (inDim := n) (outDim := p)
    expect s!"linear {seed}" (linear.work.flops == some (mmFlop [a * b, n] [n, p]))
    let mm := Op.matmul (batchA := []) (batchB := []) (batch := []) (m := m) (n := n) (p := p)
      false false (fun h => nomatch h) (fun h => nomatch h) (.refl _) (.refl _)
    expect s!"mm {seed}" (mm.work.flops == some (mmFlop [m, n] [n, p]))
    let bmm := Op.scaledMatmul (batchA := [a]) (batchB := [a]) (batch := [a]) (m := m) (n := n)
      (p := p) false false (fun h => nomatch h) (fun h => nomatch h) (.refl _) (.refl _)
    expect s!"bmm {seed}" (bmm.work.flops == some (bmmFlop [a, m, n] [a, n, p]))
    expect s!"contract {seed}" (((contractOf m n p).bind flops) == some (mmFlop [m, n] [n, p]))
    -- Convolutions in one and two spatial dimensions, with groups.
    let (groups, cin, cout, k) := (d 5 2, d 6 3, d 7 3, d 8 3)
    let (stride, pad, dilation) := (d 9 2, d 10 2 - 1, d 11 2)
    for r in [1, 2] do
      let spatial := List.replicate r (k * dilation + d 12 4)
      let x := [a, groups * cin] ++ spatial
      let w := [groups * cout, cin] ++ List.replicate r k
      let some conv := convOf x w r stride pad dilation groups
        | throw <| IO.userError s!"conv {seed} at {r} axes does not decode"
      expect s!"conv {seed} at {r} axes: {flops conv}"
        (flops conv == some (convFlopCount x w (outShape conv) false))
      let wt := [groups * cin, cout] ++ List.replicate r k
      let some transposed := convTransposeOf x wt r stride pad dilation groups
        | throw <| IO.userError s!"conv_transpose {seed} at {r} axes does not decode"
      expect s!"conv_transpose {seed} at {r} axes: {flops transposed}"
        (flops transposed == some (convFlopCount x wt (outShape transposed) true))
    -- Attention.
    let (heads, keys, depth, width) := (d 13 3, d 15 5, d 16 4, d 17 4)
    let rows := draw seed 14 5
    let sdpa := Op.scaledDotProductAttention (batch := [a, heads]) (rows := rows) (keys := keys)
      (depth := depth) (width := width) .unmasked .twoPass
    expect s!"sdpa {seed}" (sdpa.work.flops == some (sdpaFlopCount [a, heads, rows, depth]
      [a, heads, keys, depth] [a, heads, keys, width]))
    let weighted := Op.attentionFromScores (batch := [a, heads]) (rows := rows) (keys := keys)
      (width := width) .unmasked
    expect s!"attention from scores {seed}"
      (weighted.work.flops == some (bmmFlop [a * heads, rows, keys] [a * heads, keys, width]))
    let model := heads * depth
    let mha := Op.multiheadAttention (batch := [a]) (n := rows) (numHeads := heads)
      (dModel := width) (headDim := depth) (Nat.succ_ne_zero _) .unmasked
    let projections :=
      3 * mmFlop [a * rows, width] [width, model] + mmFlop [a * rows, model] [model, width]
    expect s!"multihead attention {seed}" (mha.work.flops == some (projections +
      sdpaFlopCount [a, heads, rows, depth] [a, heads, rows, depth] [a, heads, rows, depth]))

/-- The registered operators of every fragment of every entry of `IR.Pointwise.entries` at the
shape `s`: at the scalar, at Booleans and at integers. -/
def pointwise (s : Shape) : List (Σ ins outs, Op ins outs) :=
  IR.Pointwise.entries.flatMap fun e =>
    (((e.atScalar s).getD []) ++ ((e.atInteger s).getD [])).map (·.1) ++ (e.atBool s).toList

/-- Every pointwise operator costs a fixed number of FLOPs and transcendentals per entry. -/
def runPointwise : IO Unit := do
  let shapes : List Shape := [[1], [3], [2, 5]]
  let costs := shapes.map fun s => (pointwise s).map fun o => (s.size, o.2.2.work, o.2.1)
  let some base := costs.head? | throw <| IO.userError "no shapes"
  expect s!"pointwise operators at each shape {costs.map (·.length)}"
    (costs.all (·.length == base.length) && base.length ≥ 100)
  for cs in costs do
    for ((size, w, outs), (_, w₁, _)) in cs.zip base do
      expect s!"pointwise cost {repr w} at {size} entries, {repr w₁} at one"
        (w.flops.isSome && w.flops == w₁.flops.map (· * size) &&
          w.transcendentals == w₁.transcendentals * size && !outs.isEmpty)
  IO.println s!"op work: {base.length} pointwise operators at {shapes.length} shapes"

/-- `Port.bytes` at each element sort, and `custom`. -/
def runPorts : IO Unit := do
  expect "scalar bytes" ((Port.value [2, 3]).bytes 4 == 24 && (Port.frozen []).bytes 8 == 8)
  expect "Boolean bytes" ((Port.bool [5]).bytes 4 == 5)
  expect "integer bytes" ((Port.integer true 32 [3]).bytes 2 == 12 &&
    (Port.integer false 1 [3]).bytes 2 == 3)
  expect "index bytes" ((Port.index [4] [3]).bytes 2 == 24 && (Port.index [4, 5] [3]).bytes 2 == 48)
  let custom := Op.custom "f" [[2], [3]] [4]
  expect "custom" (custom.work == { flops := none, transcendentals := 0 })

/-- The checks of this module. -/
def run : IO Unit := do
  runPorts
  runContractions
  runPointwise

end TorchLeanTest.Profiler.Work
