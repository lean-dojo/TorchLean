/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Harness.CUDA
public import TorchLeanTest.Harness.Exact
public import TorchLeanTest.Harness.Sequence

/-!
# The executed Transformer block within its rounding bound

`TorchLeanExamples.Models.Sequence.GPT2BlockBound.sqrt_sum_sq_block_sub_le` proves that a
GPT-2-small block evaluated at the nearest rounding of a format no coarser than `binary32` is within
`0.589` of the exact block at every token in Euclidean norm, and
`TorchLean.Roundoff.TransformerBlock.nearest_block_eq_forward` that the op-table block at
`Rounded format` is that evaluation. `run` executes the op-table block in the order of that theorem
on four tokens of width 768 under a causal mask: on the host by the rules of `Op.rule?` at `Float32`
and at `Float`, and on CUDA in float32. It checks that the inputs, the weights and the stages of
the block in `Binary128` meet the hypotheses of the theorem, and that each output is within the
bound of the `Binary128` block at every token, the differences taken exactly.

The inputs drive the rounding: the tokens have norms near the `29.8` the theorem allows and means
away from zero, so the normalizations cancel, every input is a binary32 number with a full
significand, so products and sums round, and the spectral norms of the weights are near the bounds
the theorem assumes. Each weight is a Walsh pattern: with its outputs in blocks of `m`, entry
`(c, j)` is the amplitude of block `c / m` at `j`, signed by the Sylvester-Hadamard entry at `j % m`
and `c % m`. Writing `u r` for the sum of `v j` times the amplitude over `j % m = r`, the block's
outputs at `v` are the Hadamard transform of `u`, of squared norm `m ∑ r, u r²`, so
`√(m ∑ blocks, max r, ∑ (j % m = r), amplitude²)` bounds the spectral norm by Cauchy-Schwarz.

The theorem covers the `Rounded` carrier, where each operation rounds its exact result once. The
host floats and CUDA are checked against its bound but are not covered by it: at `Float32` and at
`Float` attention may compute a dot product exactly and round it once, `exp` and `tanh` are those
of the platform, and CUDA adds in its own order. The activation is `gelu` with the `tanh`
approximation, for which `|gelu t| ≤ |t|` and whose Lipschitz constant, about `1.13`, is below the
`2.11` the theorem assumes.
-/

@[expose] public section

namespace TorchLeanTest.Verification.BlockRounding

open TorchLean
open TorchLeanTest.Harness.Exact (Wide wideOfFloat floatOfRat)
open TorchLeanTest.Harness.Sequence (scientific)

/-- The number of tokens. -/
abbrev n : Nat := 4
/-- The width of a token. -/
abbrev d : Nat := 768
/-- The number of heads. -/
abbrev heads : Nat := 12
/-- The width of a head. -/
abbrev e : Nat := 64
/-- The hidden width of the feed-forward layer. -/
abbrev f : Nat := 3072

/-- The proved bound on the distance of the block from the exact block at a token. -/
def bound : Float := 0.589

/-! ## The block -/

/-- Layer normalization of each token. -/
def layerNorm : Op [.value [n, d], .value [d], .value [d], .frozen []] [.value [n, d]] :=
  Op.layerNorm (seqLen := n) (embedDim := d) (lead := [n]) (normalized := [d]) (by decide)
    (by decide) rfl

/-- The affine map of each token from width `k` to width `m`. -/
def linear (k m : Nat) : Op [.value [m, k], .value [m], .value [n, k]] [.value [n, m]] :=
  Op.linear (lead := [n])

/-- A projection of each token split into the heads. -/
def split : Op [.value [n, heads * e]] [.value [n, heads, e]] := Op.reshape (by decide)

/-- The token and head axes exchanged. -/
def toHeads : Op [.value [n, heads, e]] [.value [heads, n, e]] :=
  Op.permute (Shape.adjacentSwap [n, heads, e] 0) [heads, n, e]
    (by rw [Shape.permute_adjacentSwap])

/-- The head and token axes exchanged back. -/
def fromHeads : Op [.value [heads, n, e]] [.value [n, heads, e]] :=
  Op.permute (Shape.adjacentSwap [heads, n, e] 0) [n, heads, e]
    (by rw [Shape.permute_adjacentSwap])

/-- The heads of each token merged. -/
def merge : Op [.value [n, heads, e]] [.value [n, heads * e]] := Op.reshape (by decide)

/-- The causal mask: token `t` attends to the tokens `j ≤ t`. -/
def mask : Tensor Bool [n, n] := Tensor.ofFlatFn fun p => p.val % n ≤ p.val / n

/-- Two-pass scaled dot-product attention of every head under `mask`. -/
def attention :
    Op [.value [heads, n, e], .value [heads, n, e], .value [heads, n, e], .frozen [],
      .bool [n, n]] [.value [heads, n, e]] :=
  Op.scaledDotProductAttention (batch := [heads]) (rows := n) (keys := n) (depth := e)
    (width := e) .masked .twoPass

/-- The residual sum. -/
def add : Op [.value [n, d], .value [n, d]] [.value [n, d]] := Op.add

/-- The activation. -/
def gelu : Op [.value [n, f]] [.value [n, f]] := Op.gelu .tanh

/-- The parameters of the block over `α`, a weight from width `k` to width `m` an `m × k` tensor as
`Op.linear` takes it, with the `ε` of both normalizations and the attention scale `τ`. -/
structure Weights (α : Type) [Storage α] where
  /-- The scale of the first normalization. -/
  γ1 : Tensor α [d]
  /-- The shift of the first normalization. -/
  β1 : Tensor α [d]
  /-- The query weight. -/
  wq : Tensor α [heads * e, d]
  /-- The query bias. -/
  bq : Tensor α [heads * e]
  /-- The key weight. -/
  wk : Tensor α [heads * e, d]
  /-- The key bias. -/
  bk : Tensor α [heads * e]
  /-- The value weight. -/
  wv : Tensor α [heads * e, d]
  /-- The value bias. -/
  bv : Tensor α [heads * e]
  /-- The output weight of attention. -/
  wo : Tensor α [d, heads * e]
  /-- The output bias of attention. -/
  bo : Tensor α [d]
  /-- The scale of the second normalization. -/
  γ2 : Tensor α [d]
  /-- The shift of the second normalization. -/
  β2 : Tensor α [d]
  /-- The weight of the hidden layer. -/
  w1 : Tensor α [f, d]
  /-- The bias of the hidden layer. -/
  b1 : Tensor α [f]
  /-- The output weight of the feed-forward layer. -/
  w2 : Tensor α [d, f]
  /-- The output bias of the feed-forward layer. -/
  b2 : Tensor α [d]
  /-- The `ε` of both normalizations. -/
  ε : Tensor α []
  /-- The attention scale. -/
  τ : Tensor α []

/-- `g` applied to every entry of every parameter. -/
def Weights.map {α β : Type} [Storage α] [Storage β] (g : α → β) (w : Weights α) : Weights β where
  γ1 := Tensor.map g w.γ1
  β1 := Tensor.map g w.β1
  wq := Tensor.map g w.wq
  bq := Tensor.map g w.bq
  wk := Tensor.map g w.wk
  bk := Tensor.map g w.bk
  wv := Tensor.map g w.wv
  bv := Tensor.map g w.bv
  wo := Tensor.map g w.wo
  bo := Tensor.map g w.bo
  γ2 := Tensor.map g w.γ2
  β2 := Tensor.map g w.β2
  w1 := Tensor.map g w.w1
  b1 := Tensor.map g w.b1
  w2 := Tensor.map g w.w2
  b2 := Tensor.map g w.b2
  ε := Tensor.map g w.ε
  τ := Tensor.map g w.τ

/-- The stages of the block: the first normalization `a`, the query, key and value heads, the heads
`o` of attention, the first residual `s`, the second normalization `b`, the hidden layer `r` before
and `g` after the activation, and the output `y`. -/
structure Stages (α : Type) [Storage α] where
  /-- The first normalization. -/
  a : Tensor α [n, d]
  /-- The query heads. -/
  q : Tensor α [heads, n, e]
  /-- The key heads. -/
  k : Tensor α [heads, n, e]
  /-- The value heads. -/
  v : Tensor α [heads, n, e]
  /-- The heads of attention. -/
  o : Tensor α [heads, n, e]
  /-- The first residual. -/
  s : Tensor α [n, d]
  /-- The second normalization. -/
  b : Tensor α [n, d]
  /-- The hidden layer before the activation. -/
  r : Tensor α [n, f]
  /-- The hidden layer after the activation. -/
  g : Tensor α [n, f]
  /-- The output. -/
  y : Tensor α [n, d]

/-- The output of `op` at `xs` by its rule at `α`, after the rule's value check. -/
def forward {α : Type} [Storage α] [Context α] [Op.Capabilities α] {ins : List Port} {s : Shape}
    (op : Op ins [.value s]) (xs : Port.Values α ins) : Except String (Tensor α s) := do
  let some rule := op.rule? (α := α) | throw "the operator has no rule at this scalar"
  rule.validate xs
  pure (rule.forward xs).1

/-- The heads of the projection of the tokens `a` by the weight `W` and the bias `c`. -/
def project {α : Type} [Storage α] [Context α] [Op.Capabilities α] (W : Tensor α [heads * e, d])
    (c : Tensor α [heads * e]) (a : Tensor α [n, d]) : Except String (Tensor α [heads, n, e]) := do
  let p ← forward (linear d (heads * e)) (W, c, a, ())
  let p ← forward split (p, ())
  forward toHeads (p, ())

/-- The block at the tokens `x` through the forwards of the op table at `α`, in the order of
`TorchLean.Roundoff.TransformerBlock.nearest_block_eq_forward`, with its stages. `nospecialize`
keeps the compiler from making a copy of the block for each of the three scalars `run` uses. -/
@[nospecialize]
def block {α : Type} [Storage α] [Context α] [Op.Capabilities α] (w : Weights α)
    (x : Tensor α [n, d]) : Except String (Stages α) := do
  let a ← forward layerNorm (x, w.γ1, w.β1, w.ε, ())
  let q ← project w.wq w.bq a
  let k ← project w.wk w.bk a
  let v ← project w.wv w.bv a
  let o ← forward attention (q, k, v, w.τ, mask, ())
  let m ← forward fromHeads (o, ())
  let m ← forward merge (m, ())
  let p ← forward (linear (heads * e) d) (w.wo, w.bo, m, ())
  let s ← forward add (x, p, ())
  let b ← forward layerNorm (s, w.γ2, w.β2, w.ε, ())
  let r ← forward (linear d f) (w.w1, w.b1, b, ())
  let g ← forward gelu (r, ())
  let p ← forward (linear f d) (w.w2, w.b2, g, ())
  let y ← forward add (s, p, ())
  pure { a, q, k, v, o, s, b, r, g, y }

open LibTorch in
/-- `Op.linear` from width `k` to width `m` on the CUDA tape at the tokens of node `x`: its CUDA
kernel maps one vector, so `Op.indexAt` selects each token, the kernel maps it, and `Op.reshape`
and `Op.cat` stack the rows. -/
def cudaLinear (k m : Nat) (t : Tape SomeBuffer) (wId bId xId : Nat) :
    IO (Tape SomeBuffer × Nat) := do
  let mut t := t
  let mut rows := 0
  for i in List.finRange n do
    let (t1, row) ← Harness.CUDA.record t "select"
      (Op.indexAt (s := [n, k]) ⟨0, by simp [Shape.rank]⟩ i) (xId, ())
    let (t2, row) ← Harness.CUDA.record t1 "linear"
      (Op.linear (lead := []) (inDim := k) (outDim := m)) (wId, bId, row, ())
    let (t3, row) ← Harness.CUDA.record t2 "row"
      (Op.reshape (s := [m]) (t := [1, m]) (by simp [Shape.size])) (row, ())
    if i.val = 0 then
      t := t3
      rows := row
    else
      let (t4, stacked) ← Harness.CUDA.record t3 "stack"
        (Op.cat (s := [n, m]) ⟨0, by simp [Shape.rank]⟩ [i.val, 1]) (rows, row, ())
      t := t4
      rows := stacked
  pure (t, rows)

open LibTorch Harness.CUDA in
/-- `project` on the CUDA tape at the weight `wId`, the bias `bId` and the tokens `aId`. -/
def cudaProject (t : Tape SomeBuffer) (wId bId aId : Nat) : IO (Tape SomeBuffer × Nat) := do
  let (t, p) ← cudaLinear d (heads * e) t wId bId aId
  let (t, p) ← record t "split" split (p, ())
  record t "to_heads" toHeads (p, ())

open LibTorch Harness.CUDA in
/-- The block on the CUDA tape in float32: the operators of `block`, with `cudaLinear` for the
affine maps. -/
def cudaBlock (w : Weights Float) (x : Tensor Float [n, d]) : IO (Tensor Float [n, d]) := do
  let (t, xI) := Tape.leaf (t := (Tape.empty : Tape SomeBuffer)) (tensorToSomeBuffer x)
  let (t, γ1) := Tape.leaf (t := t) (tensorToSomeBuffer w.γ1)
  let (t, β1) := Tape.leaf (t := t) (tensorToSomeBuffer w.β1)
  let (t, wq) := Tape.leaf (t := t) (tensorToSomeBuffer w.wq)
  let (t, bq) := Tape.leaf (t := t) (tensorToSomeBuffer w.bq)
  let (t, wk) := Tape.leaf (t := t) (tensorToSomeBuffer w.wk)
  let (t, bk) := Tape.leaf (t := t) (tensorToSomeBuffer w.bk)
  let (t, wv) := Tape.leaf (t := t) (tensorToSomeBuffer w.wv)
  let (t, bv) := Tape.leaf (t := t) (tensorToSomeBuffer w.bv)
  let (t, wo) := Tape.leaf (t := t) (tensorToSomeBuffer w.wo)
  let (t, bo) := Tape.leaf (t := t) (tensorToSomeBuffer w.bo)
  let (t, γ2) := Tape.leaf (t := t) (tensorToSomeBuffer w.γ2)
  let (t, β2) := Tape.leaf (t := t) (tensorToSomeBuffer w.β2)
  let (t, w1) := Tape.leaf (t := t) (tensorToSomeBuffer w.w1)
  let (t, b1) := Tape.leaf (t := t) (tensorToSomeBuffer w.b1)
  let (t, w2) := Tape.leaf (t := t) (tensorToSomeBuffer w.w2)
  let (t, b2) := Tape.leaf (t := t) (tensorToSomeBuffer w.b2)
  let (t, a) ← record t "layer_norm" layerNorm (xI, γ1, β1, .data w.ε, ())
  let (t, q) ← cudaProject t wq bq a
  let (t, k) ← cudaProject t wk bk a
  let (t, v) ← cudaProject t wv bv a
  let (t, o) ← record t "attention" attention (q, k, v, .data w.τ, .data mask, ())
  let (t, m) ← record t "from_heads" fromHeads (o, ())
  let (t, m) ← record t "merge" merge (m, ())
  let (t, p) ← cudaLinear (heads * e) d t wo bo m
  let (t, s) ← record t "residual" add (xI, p, ())
  let (t, b) ← record t "layer_norm" layerNorm (s, γ2, β2, .data w.ε, ())
  let (t, r) ← cudaLinear d f t w1 b1 b
  let (t, g) ← record t "gelu" gelu (r, ())
  let (t, p) ← cudaLinear f d t w2 b2 g
  let (t, y) ← record t "residual" add (s, p, ())
  cudaValue (s := [n, d]) t y

/-! ## The inputs -/

/-- A draw in `[0, 1)` at index `i` of stream `k`, by splitmix64. -/
def unit (k i : Nat) : Float :=
  let z := (UInt64.ofNat (k * 2 ^ 32 + i) + 1) * 0x9E3779B97F4A7C15
  let z := (z ^^^ (z >>> 30)) * 0xBF58476D1CE4E5B9
  let z := (z ^^^ (z >>> 27)) * 0x94D049BB133111EB
  ((z ^^^ (z >>> 31)) >>> 11).toFloat / 9007199254740992

/-- `v` rounded to the nearest binary32 number. -/
def round32 (v : Float) : Float := v.toFloat32.toFloat

/-- A draw in `[lo, hi]` at index `i` of stream `k`, rounded to binary32. -/
def draw (k i : Nat) (lo hi : Float) : Float := round32 (lo + (hi - lo) * unit k i)

/-- A vector of draws in `[lo, hi]` from stream `k`. -/
def draws (m k : Nat) (lo hi : Float) : Tensor Float [m] :=
  Tensor.ofFlatFn fun p => draw k p.val lo hi

/-- Whether `a` has an odd number of set bits, `a < 2 ^ 12`: the Sylvester-Hadamard entry at `b`
and `c` is `-1` when `b &&& c` has. -/
def oddBits (a : Nat) : Bool := (List.range 12).foldl (fun p i => p ^^ a.testBit i) false

/-- A weight from width `k` to width `C` with outputs in blocks of `m`: entry `(c, j)` is a draw in
`[lo, hi]` from stream `k'` for block `c / m` at `j`, signed by the Sylvester-Hadamard entry at
`j % m` and `c % m`. -/
def walsh (C k m k' : Nat) (lo hi : Float) : Tensor Float [C, k] :=
  Tensor.ofFlatFn fun p =>
    let (c, j) := (p.val / k, p.val % k)
    let a := draw k' (c / m * k + j) lo hi
    if oddBits (j % m &&& c % m) then -a else a

/-- The mean and the standard deviation of each token. -/
def moments : Array (Float × Float) := #[(0.25, 0.96), (-0.3, 0.95), (0.1, 0.98), (0, 0.99)]

/-- The tokens: draws shifted and scaled to the means and standard deviations of `moments`, rounded
to binary32. -/
def tokens (_ : Unit) : Tensor Float [n, d] :=
  let row (t : Nat) : Array Float :=
    let z := (Array.range d).map fun j => unit 1 (t * d + j)
    let μ := z.foldl (· + ·) 0 / d.toFloat
    let σ := Float.sqrt (z.foldl (fun acc v => acc + (v - μ) * (v - μ)) 0 / d.toFloat)
    let (mean, deviation) := moments[t]!
    z.map fun v => round32 (mean + deviation * ((v - μ) / σ))
  let rows := (Array.range n).map row
  Tensor.ofFlatFn fun p => (rows[p.val / d]!)[p.val % d]!

/-- The binary32 number nearest `10⁻⁵`. -/
def epsilon : Float := round32 1e-5

/-- The weights: Walsh patterns of 12 blocks of 64 outputs for the query, the key and the value,
one per head, and of blocks of 256 outputs for the other weights. -/
def weights (_ : Unit) : Weights Float where
  γ1 := draws d 2 0.9 1
  β1 := draws d 3 (-0.05) 0.05
  wq := walsh (heads * e) d e 4 0.01 0.02
  bq := draws (heads * e) 5 (-0.02) 0.02
  wk := walsh (heads * e) d e 6 0.01 0.02
  bk := draws (heads * e) 7 (-0.02) 0.02
  wv := walsh (heads * e) d e 8 0.01 0.02
  bv := draws (heads * e) 9 (-0.02) 0.02
  wo := walsh d (heads * e) 256 10 0.002 0.0045
  bo := draws d 11 (-0.02) 0.02
  γ2 := draws d 12 0.9 1
  β2 := draws d 13 (-0.05) 0.05
  w1 := walsh f d 256 14 0.008 0.017
  b1 := draws f 15 (-0.025) 0.025
  w2 := walsh d f 256 16 0.0015 0.0035
  b2 := draws d 17 (-0.02) 0.02
  ε := Tensor.scalar epsilon
  τ := Tensor.scalar 0.125

/-! ## The hypotheses -/

/-- The entries of `x`, row-major. -/
def entries {α : Type} [Storage α] {s : Shape} (x : Tensor α s) : Array α := Tensor.toArray x

/-- The exact value of `x`, after checking that it is finite. -/
def exactOfFloat (what : String) (x : Float) : IO ℚ :=
  match x.toRat? with
  | some q => pure q
  | none => throw <| IO.userError s!"block rounding: {what} is {x}, not finite"

/-- The exact value of `x`, after checking that it is finite. -/
def exactOfWide (what : String) (x : Wide) : IO ℚ :=
  match FloatLib.Floats.ExecFloat.Binary.toRat? x with
  | some q => pure q
  | none => throw <| IO.userError s!"block rounding: {what} is not finite"

/-- The entries of the stage `what` of the block in `Wide`, rounded to `Float`, after checking
that each is finite. -/
def widen {s : Shape} (what : String) (x : Tensor Wide s) : IO (Array Float) :=
  (entries x).mapIdxM fun i v => return floatOfRat (← exactOfWide s!"the stage {what} entry {i}" v)

/-- `√(∑ i ∈ [lo, lo + len), xs[i]²)`. -/
def norm (xs : Array Float) (lo len : Nat) : Float :=
  Float.sqrt ((List.range' lo len).foldl (fun acc i => acc + xs[i]! * xs[i]!) 0)

/-- `√(var + ε)` of the entries `[lo, lo + len)` of `xs`, the variance over their number. -/
def deviation (xs : Array Float) (lo len : Nat) (ε : Float) : Float :=
  let μ := (List.range' lo len).foldl (fun acc i => acc + xs[i]!) 0 / len.toFloat
  Float.sqrt ((List.range' lo len).foldl (fun acc i => acc + (xs[i]! - μ) * (xs[i]! - μ)) 0 /
    len.toFloat + ε)

/-- Throw unless `lo ≤ value ≤ hi`. -/
def within (what : String) (value lo hi : Float) : IO Unit :=
  unless lo ≤ value && value ≤ hi do
    throw <| IO.userError s!"block rounding: {what} is {value}, outside [{lo}, {hi}]"

/-- The bound `√(m ∑ blocks, max r, ∑ (j % m = r), |W (blk * m) j|²)` on the spectral norm of the
outputs in `blocks` of a weight `W` from width `k` with outputs in blocks of `m`, after checking
that in each block entry `(c, j)` is `|W (blk * m) j|` signed by the Sylvester-Hadamard entry at
`j % m` and `c % m`. -/
def walshSpectral (what : String) (W : Array Float) (k m : Nat) (blocks : List Nat) :
    IO Float := do
  let mut total := 0
  for blk in blocks do
    let mut sums := Array.replicate m (0 : Float)
    for j in List.range k do
      let a := W[blk * m * k + j]!.abs
      sums := sums.modify (j % m) (· + a * a)
      for c in List.range' (blk * m) m do
        unless W[c * k + j]! == (if oddBits (j % m &&& c % m) then -a else a) do
          throw <| IO.userError s!"block rounding: {what} ({c}, {j}) is not a Walsh entry"
    total := total + sums.foldl max 0
  pure (Float.sqrt (m.toFloat * total))

/-- Check `LinearBound` of the outputs `[lo, lo + len)` of `W` and `c` at `S`, `F` and `B`: the
spectral norm by `walshSpectral`, the Frobenius norm of the weight and the norm of the bias. -/
def checkLinear (what : String) (W c : Array Float) (k m : Nat) (lo len : Nat) (S F B : Float) :
    IO Unit := do
  within s!"the spectral bound of {what}"
    (← walshSpectral what W k m ((List.range (len / m)).map (lo / m + ·))) 0 S
  within s!"the Frobenius norm of {what}" (norm W (lo * k) (len * k)) 0 F
  within s!"the bias norm of {what}" (norm c lo len) 0 B

/-- Check the hypotheses of `sqrt_sum_sq_block_sub_le` at the weights `w`, the tokens `x` and the
stages `ref` of the block in `Wide`: the bounds on the stages at every token and head, the scales,
and the bounds on the weights. -/
def checkHypotheses (w : Weights Float) (x : Tensor Float [n, d]) (ref : Stages Wide) :
    IO Unit := do
  let ε := epsilon
  let xs := entries x
  let (a, q, k, v) := (← widen "a" ref.a, ← widen "q" ref.q, ← widen "k" ref.k, ← widen "v" ref.v)
  let (o, s, b, r) := (← widen "o" ref.o, ← widen "s" ref.s, ← widen "b" ref.b, ← widen "r" ref.r)
  let (g, y) := (← widen "g" ref.g, ← widen "y" ref.y)
  for t in List.range n do
    within s!"‖x {t}‖" (norm xs (t * d) d) 0 29.8
    within s!"√(var (x {t}) + ε)" (deviation xs (t * d) d ε) 0.92 1.08
    within s!"‖a {t}‖" (norm a (t * d) d) 0 28.3
    for z in List.range heads do
      for (name, p) in [("q", q), ("k", k), ("v", v)] do
        within s!"‖{name} {t} {z}‖" (norm p ((z * n + t) * e) e) 0 6
    within s!"‖o {t}‖" (Float.sqrt ((List.range heads).foldl (fun acc z =>
      let c := norm o ((z * n + t) * e) e
      acc + c * c) 0)) 0 15.5
    within s!"‖s {t}‖" (norm s (t * d) d) 0 29.8
    within s!"√(var (s {t}) + ε)" (deviation s (t * d) d ε) 0.92 1.08
    within s!"‖b {t}‖" (norm b (t * d) d) 0 28.4
    within s!"‖r {t}‖" (norm r (t * f) f) 0 32.5
    within s!"‖gelu (r {t})‖" (norm g (t * f) f) 0 19.7
    within s!"‖y {t}‖" (norm y (t * d) d) 0 29.8
  for γ in [entries w.γ1, entries w.γ2] do
    within "max |γ|" (γ.foldl (fun m c => max m c.abs) 0) 0 1.3
  for z in List.range heads do
    for (name, W, c) in [("wq", w.wq, w.bq), ("wk", w.wk, w.bk), ("wv", w.wv, w.bv)] do
      checkLinear s!"{name} at head {z}" (entries W) (entries c) d e (z * e) e 0.72 4.5 0.2
  checkLinear "wo" (entries w.wo) (entries w.bo) (heads * e) 256 0 d 0.23 3.2 0.53
  checkLinear "w1" (entries w.w1) (entries w.b1) d 256 0 f 1.67 30.8 1.11
  checkLinear "w2" (entries w.w2) (entries w.b2) f 256 0 d 0.34 6.3 0.56

/-! ## The check -/

/-- The largest distance over the tokens, in Euclidean norm, of the `what` output `y` from the
output `ref` of the block in `Wide`, each difference taken exactly and then rounded, after checking
that every entry of both is finite. -/
def distance (what : String) (y : Array Float) (ref : Tensor Wide [n, d]) : IO Float := do
  let ref := entries ref
  let mut worst := 0
  for t in List.range n do
    let mut sum := 0
    for i in List.range d do
      let j := t * d + i
      let δ := floatOfRat ((← exactOfFloat s!"the {what} output entry {j}" y[j]!) -
        (← exactOfWide s!"the exact output entry {j}" ref[j]!))
      sum := sum + δ * δ
    worst := max worst (Float.sqrt sum)
  pure worst

/-- Throw unless the output `y` is within `bound` of the block in `Wide` at every token, and print
the distance. -/
def checkOutput (what : String) (y : Array Float) (ref : Tensor Wide [n, d]) : IO Unit := do
  let δ ← distance what y ref
  unless δ ≤ bound do
    throw <| IO.userError
      s!"block rounding: the {what} block is {scientific δ} from the exact block"
  IO.println s!"  {what} GPT-2-small block: {scientific δ} from the exact block, within {bound}"

/-- Check that a NaN, `+∞` or `-∞` in an output or in the exact output fails `checkOutput` against
a zero output, where the conversion to exact values would read it as zero, and that one in a stage
fails `widen`. -/
def checkNonfinite : IO Unit := do
  let zeros := Array.replicate (n * d) (0 : Float)
  let zero : Tensor Wide [n, d] := Tensor.ofFlatFn fun _ => 0
  let cases : List (String × Float × Wide) :=
    [("NaN", 0 / 0, 0 / 0), ("+∞", 1 / 0, 1 / 0), ("-∞", -1 / 0, -1 / 0)]
  for (name, x, w) in cases do
    let bad : Tensor Wide [n, d] := Tensor.ofFlatFn fun p => if p.val = 0 then w else 0
    Harness.refuses s!"block rounding: an output {name}" "not finite"
      (checkOutput "test" (zeros.set! 0 x) zero)
    Harness.refuses s!"block rounding: an exact output {name}" "not finite"
      (checkOutput "test" zeros bad)
    Harness.refuses s!"block rounding: a stage {name}" "not finite" (widen "test" bad)

/-- Run the block on `device`: at `Float32` and at `Float` on the host, in float32 on CUDA, after
checking the hypotheses of the bound on the block in `Wide`. -/
def run (device : Backend.Device) : IO Unit := do
  checkNonfinite
  let w := weights ()
  let x := tokens ()
  let ref ← IO.ofExcept (block (w.map wideOfFloat) (Tensor.map wideOfFloat x))
  checkHypotheses w x ref
  if device == .cuda then
    checkOutput "CUDA float32" (entries (← cudaBlock w x)) ref.y
  else
    let y32 ← IO.ofExcept (block (w.map Float.toFloat32) (Tensor.map Float.toFloat32 x))
    checkOutput "binary32" ((entries y32.y).map Float32.toFloat) ref.y
    checkOutput "binary64" (entries (← IO.ofExcept (block w x)).y) ref.y

end TorchLeanTest.Verification.BlockRounding
