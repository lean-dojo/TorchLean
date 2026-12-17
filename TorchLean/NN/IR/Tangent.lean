/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Builder

/-!
# Forward-mode tangent graphs

`Graph.tangent G P seed` appends to the graph `G` of registered operators, with payload `P`, the
nodes that compute the tangent of each node along the given seeds, and returns the extended graph,
its payload and the reference of each node's tangent. With `(jets := true)` the tangent of a
`mulDivTangent` node is one `mulDivJet` node (see below). The tangent of node `j` is the reference
`seed j` when there is one, which must name a value port of the same shape as node `j`'s value.
Otherwise it is zero at a graph input and at a constant, and at an operator node it is the rule of
the table below on the node's inputs and their tangents, written with registered operators. These
rules are separate from the op table's forward-mode rules (`Op.Rule.jvp?`).
`TorchLean.NN.IR.TangentEval` proves that the nodes appended at `add`, `sub`, `neg`, `mul`, `log`,
`sin`, `cos`, `reciprocal` and `mulDivJet k`, and at `mulDivTangent` with `(jets := true)` and
checked arithmetic, evaluate to those rules (`Tangent.rule_add`, ...). No theorem relates a whole
tangent graph to them or to a derivative. A tangent that is zero is not built: its entry is `none`.
The graph's outputs are `G`'s outputs followed by their tangents (a zero tangent as zeros,
`State.fill`).

The rules, `x` the input, `y` the node's value and `dx` the input's tangent:

| operator | tangent |
| --- | --- |
| `add`, `sub`, `neg` | the same operator on the tangents |
| `mul` | `dx₁ * x₂ + x₁ * dx₂` |
| `div` (true division) | `dx₁ / x₂ + mulDivTangent x₁ 1 x₂ 0 0 dx₂` |
| `mulDiv` | `mulDivTangent x₁ x₂ x₃ dx₁ dx₂ dx₃` |
| `mulDivTangent` | four `mulDivTangent` and `mulDiv` terms, or `mulDivJet 2` (see below) |
| `mulDivJet k` | `mulDivJet (k + 1)` on the inputs followed by their tangents |
| `square` | `mulDiv x dx (1/2)`, `2 x dx` rounded once |
| `reciprocal` | `(-dx / x) / x` |
| `exp`, `log` | `y * dx`, `dx / x` |
| `sin`, `cos` | `cos x * dx`, `-sin x * dx` |
| `tanh` | `(1 - y ^ 2) * dx` |
| `sigmoid` | `(1/4 - (y - 1/2) ^ 2) * dx` |
| `silu` | `(sigmoid x + x * (1/4 - (sigmoid x - 1/2) ^ 2)) * dx`, a NaN at `±∞` (`siluDeriv`) |
| `relu` | `select (x > 0) 1 0 * dx` |
| `select` | `select c dx₁ dx₂` |
| `linear` | `W dx` with a zero bias, plus `dW x + db` where the parameters vary, at any prefix |
| `conv` | the convolution of `dx` with a zero bias, plus that of `x` by `dW` and `db` |
| `abs` | `sign x * dx` |
| `softplus` (smooth tail) | `sigmoid (x * beta) * dx` at the frozen `beta` |
| `gelu` (tanh) | `((1 + tanh u) + x (1 - (tanh u) ^ 2) u') / 2 * dx` (below) |
| `matmul` | `dA B + A dB` |
| `reshape`, `permute`, `broadcast`, `slice`, `flip`, `indexAt` | the same operator on the tangent |
| `cumsum`, `reduce` (sums), `mean`, `scale`, `cat` | the same operator on the tangents |
| `detach` | zero |
| `straightThrough` | the tangent of the first input, a surrogate |

The `abs` rule is the op table's JVP. The `softplus` rule differs from it at `beta = 0`, where it
is `dx / 2` and the op table's JVP `0`. The `gelu` rule, with `u = β (x + κ x³)` and
`u' = β (1 + 3κ x²)`, `3κ` rounded once, is the derivative of `Activation.geluTanh` at finite `x`
and a NaN at `±∞`, where `Activation.geluTanhDeriv` drops its second term and gives `1` and `+0`;
both read `x` and not the node's value. The linear tail of `softplus` and the exact `gelu` have no
rule.

The `relu` rule is the op table's JVP `Activation.reluDeriv x * dx`: where `x` is not positive a
negative `dx` gives `-0` and an infinite one a NaN. The `exp`, `tanh`, `sigmoid` and `silu` rules
differ from the op table's JVPs (see `rule`).

The squares in the `tanh`, `sigmoid` and `silu` rules are `square` nodes, so interval propagation
bounds `1 - y ^ 2` by `[0, 1]` for `y` in `[-1, 1]` and `1/4 - (y - 1/2) ^ 2` by `[0, 1/4]` for `y`
in `[0, 1]`, the ranges of the derivatives, up to the scalar's outward rounding. A product `y * y`
of two copies of one box would give the wider `[0, 2]` and `[0, 1/2]`.

`mulDiv a b c` is the operator `Op.mulDiv`, `Algebraic.mulDiv a b c`: `a b / c` in two roundings
from the factor order that keeps the quotient in range where `a`, `b`, `c` and the exact `a b / c`
are normal and at most the largest finite value `M`. Past `M` it can be an infinity, as
`Algebraic.mulDiv M 2 1` is. Interval propagation (`CROWN.Op.runIBP`) bounds it by the boxes of
`(a / c) b` and `a (b / c)`, intersected where both are finite.
`mulDivTangent a b c da db dc` is the operator `Op.mulDivTangent`, `Context.mulDivTangent`, the
op table's JVP of `mulDiv`: the sum of `mulDiv da b c`, `mulDiv a db c` and
`-(Context.mulDivSquare dc a b c)`, which forms the last term from `a`, `b` and `c`, rounded once
from the exact tangent where the checked sum loses range. Interval propagation bounds it by the
outward sum of the boxes of its three terms, the last the meet of the boxes of three orders of
`dc a b / c²`. With `x₁, ..., x₆` its inputs, its own tangent is
`mulDivTangent x₁ x₂ x₃ dx₄ dx₅ dx₆ + mulDivTangent dx₁ x₂ x₃ 0 x₅ x₆ +
mulDivTangent dx₂ x₁ x₃ 0 x₄ x₆ - mulDiv (mulDivTangent x₁ x₂ x₃ x₄ x₅ (x₆ + x₆)) dx₃ x₃`, the
terms with a zero tangent left out, whose own tangents are again of this form, in operators that
LibTorch, interval propagation and the PyTorch exporter run. Here the sum of the terms and
`x₆ + x₆` round separately: with the arithmetic of binary64 at `x = (A, 1, 1, 0, 1, 0)` along
`(A, 0, 1, 0, 1, 0)` and `A = 2^1023`, the first two terms are `A` and the sum is `∞`, where the
JVP gives `A`. With `(jets := true)` and a scalar with checked arithmetic
(`Numeric.QuotientArithmetic.supported`) the tangent is instead one `mulDivJet 2` node, the op
table's JVP `Context.mulDivTangentJVP`, which rounds the exact tangent once where a step loses
range; the zero tangents among its inputs share one tensor of zeros. The tangent of a
`mulDivJet k` node is a `mulDivJet (k + 1)` node, its JVP in the op table. LibTorch, interval
propagation and the PyTorch exporter have no `mulDivJet`, and at the other scalars, where
`mulDivJet` of order three and more evaluates the tree expression in their own arithmetic, the
tangent keeps the expansion.
The `div` rule's term in `dx₂`, `mulDivTangent x₁ 1 x₂ 0 0 dx₂`, is formed from the inputs without
the rounded value `y`, which can underflow where the term is normal: in binary64 at
`(x₁, x₂, dx₂) = (2^-1000, 2^100, 2^1000)` the value `y` is zero and the term `-2^-200`. It is the
op table's JVP term `-(Context.mulDivSquare dx₂ x₁ 1 x₂)` but for the sign of a zero, except where
`Context.mulDivTangent` rounds its exact tangent once instead and where `x₁` is infinite or `x₂` is
zero. There a product of a zero tangent, `0 * 1 / x₂` or `x₁ * 0 / x₂`, is a NaN, and so is the
term, where the op table's JVP can be infinite: at `(x₁, x₂, dx₂) = (∞, 1, 1)` and `(1, 0, 1)` it
is `-∞`. `abs`, `gt` and `select` nodes can take the factors in `Context.mulDivSquare`'s order, as
`TorchLean.CUDA.LibTorch.Buffer.mulDivSquare` does in binary16 (the CUDA tape runs `Op.gt` on the
device and keeps its mask as a node); the term is one `mulDivTangent` node, which the LibTorch
backend computes on the device for a native dtype and on the host for a configured format
(`TorchLean.CUDA.LibTorch.Buffer.mulDivTangent`).

A rule reads only its node's inputs, its value and its inputs' tangents. An input at a port that is
not a value port (frozen, detached, Boolean, index, integer) carries no tangent, and a node whose
first output is not a value port has none. A tangent that reaches an operator without a rule is an
error naming the operator, and reading any output but the first of a node that has a tangent is an
error too.
-/

@[expose] public section

namespace TorchLean.IR

namespace Tangent

variable {α : Type} [Storage α] [Context α]

/-- The extended graph so far: its builder, its payload, and the tangent of each node of the
source graph so far (`none`: zero). -/
structure State (α : Type) [Storage α] where
  /-- The nodes so far. -/
  builder : Graph.Builder
  /-- The constants so far. -/
  payload : Payload α
  /-- The tangent of each source node so far. -/
  tangents : Array (Option Ref) := #[]
  /-- Whether the tangent of a `mulDivTangent` node is one `mulDivJet 2` node at a scalar with
  checked arithmetic, not the expansion in `mulDivTangent` and `mulDiv` terms. -/
  jets : Bool := false

/-- Append operator `o` on `refs` and return its first output. -/
def State.op {ins outs : List Port} (st : State α) (o : Op ins outs)
    (refs : List Ref) : State α × Ref :=
  let (b, ys) := st.builder.op o refs
  ({ st with builder := b }, ys.headD ⟨b.nodes.size, 0⟩)

/-- Append the payload constant `Tensor.full s x` at value port `s`. The parameter operands of
`linear` and `conv` take it (`orZeroConstant`): interval propagation reads those operands from
constant nodes (`CROWN.Op.intervalRule`, `consts := 2`), and they have the size of the layer's
parameters, not of its activations. -/
def State.constant (st : State α) (s : Shape) (x : α) : State α × Ref :=
  let (b, P, r) := st.builder.constValue st.payload ⟨.value s, Tensor.full s x⟩
  ({ st with builder := b, payload := P }, r)

/-- Append `x` at value port `s` as the scalar constant `x` broadcast to `s` (`Op.broadcast`), as
`nn.functional.full` builds it. Its value is `Tensor.full s x`, but only one entry enters the
payload, so an interpreter that replays the graph on a device fills the tensor there instead of
building and uploading `s.size` host entries at every application of a rule (`Dual.ruleTangent`).
Interval propagation gives the broadcast the point box of `x` at every entry, as it gives the
constant `Tensor.full s x`. -/
def State.fill (st : State α) (s : Shape) (x : α) : State α × Ref :=
  let (b, P, r) :=
    st.builder.constValue st.payload ⟨.value Shape.scalar, Tensor.full Shape.scalar x⟩
  ({ st with builder := b, payload := P }).op
    (Op.broadcast (s := Shape.scalar) (t := s) (Shape.scalar_canBroadcastTo s).dims
      (Shape.scalar_canBroadcastTo s).broadcastDims) [r]

/-- The sum of two tangents, either of which may be zero. -/
def State.add (st : State α) (s : Shape) : Option Ref → Option Ref → State α × Option Ref
  | some a, some b => let (st, r) := st.op (Op.add (s := s)) [a, b]; (st, some r)
  | some a, none | none, some a => (st, some a)
  | none, none => (st, none)

/-- The tangent of the elementwise map with derivative `d` (a reference) along `dx`. -/
def State.scaleBy (st : State α) (s : Shape) (d dx : Ref) : State α × Option Ref :=
  let (st, r) := st.op (Op.mul (s := s)) [d, dx]
  (st, some r)

/-- `1/4 - (v - 1/2) ^ 2`, the derivative of the logistic sigmoid where its value is `v`. -/
def State.sigmoidSlope (st : State α) (s : Shape) (v : Ref) : State α × Ref :=
  let (st, half) := st.fill s (1 / 2)
  let (st, centered) := st.op (Op.sub (s := s)) [v, half]
  let (st, sq) := st.op (Op.square (s := s)) [centered]
  let (st, quarter) := st.fill s (1 / 4)
  st.op (Op.sub (s := s)) [quarter, sq]

/-- Append operator `o`, its ports forgotten, on `refs` and return its first output. -/
def State.apply (st : State α) (o : Operator) (refs : List Ref) : State α × Ref :=
  let (b, ys) := st.builder.add (.op o refs.toArray)
  ({ st with builder := b }, ys.headD ⟨b.nodes.size, 0⟩)

/-- A tangent, or zeros at value port `s` (`fill`) for a zero tangent. -/
def State.orZero (st : State α) (s : Shape) : Option Ref → State α × Ref
  | some d => (st, d)
  | none => st.fill s 0

/-- A tangent, or a payload constant of zeros at value port `s` (`constant`) for a zero tangent:
`orZero` at a parameter operand of `linear` and `conv`. -/
def State.orZeroConstant (st : State α) (s : Shape) : Option Ref → State α × Ref
  | some d => (st, d)
  | none => st.constant s 0

/-- Tangents at value port `s`, one tensor of zeros (`fill`) for all the zero ones. -/
def State.orZeros (st : State α) (s : Shape) (ds : List (Option Ref)) : State α × List Ref :=
  if ds.all Option.isSome then (st, ds.filterMap id)
  else
    let (st, z) := st.fill s 0
    (st, ds.map (·.getD z))

/-- Appends to `st` the tangent of operator `o` at a node with input references `xs`, value `y`
and input tangents `dxs` (zero at an input that is not a value port). The tangent is zero when
every input tangent is zero or the node's first output is not a value port, and otherwise follows
the rule in the module doc. An operator without a rule is an error.

The `exp`, `tanh` and `sigmoid` rules read the node's rounded value `y`, and the `silu` rule the
rounded value of a `sigmoid` node on `x`, because no registered operator computes the op table's
JVPs, which read the input with its tangent (`Context.expMul x dx`, `Tensor.tanhBackward x dx`,
`Tensor.sigmoidBackward x dx` and `Activation.siluDeriv x * dx`). So these rules can lose a
tangent the JVP keeps: in binary32 the `exp` rule at `x = 100` along `dx = 2^-100` is `∞`, as
`exp 100` overflows, where `Context.expMul` gives about `2.1e13`. -/
def rule (st : State α) (y : Ref) (o : Operator) (xs : List Ref) (dxs : List (Option Ref)) :
    Except String (State α × Option Ref) :=
  if dxs.all Option.isNone || (o.2.1.head?.map (·.kind)) != some .value then pure (st, none)
  else
    let some1 (p : State α × Ref) : State α × Option Ref := (p.1, some p.2)
    match o, xs, dxs with
    | ⟨_, _, .add (s := s)⟩, _, [d₁, d₂] => pure (st.add s d₁ d₂)
    | ⟨_, _, .sub (s := s)⟩, _, [d₁, d₂] => pure <| match d₁, d₂ with
        | some a, some b => some1 (st.op (Op.sub (s := s)) [a, b])
        | some a, none => (st, some a)
        | none, some b => some1 (st.op (Op.neg (s := s)) [b])
        | none, none => (st, none)
    | ⟨_, _, .neg (s := s)⟩, _, [some d] => pure (some1 (st.op (Op.neg (s := s)) [d]))
    | ⟨_, _, .mul (s := s)⟩, [x₁, x₂], [d₁, d₂] =>
        let (st, t₁) := match d₁ with
          | some a => some1 (st.op (Op.mul (s := s)) [a, x₂])
          | none => (st, none)
        let (st, t₂) := match d₂ with
          | some b => some1 (st.op (Op.mul (s := s)) [x₁, b])
          | none => (st, none)
        pure (st.add s t₁ t₂)
    | ⟨_, _, .div (s := s) .none⟩, [x₁, x₂], [d₁, d₂] =>
        let (st, q₁) := match d₁ with
          | some a => some1 (st.op (Op.div (s := s) .none) [a, x₂])
          | none => (st, none)
        let (st, q₂) := match d₂ with
          | some b =>
              let (st, one) := st.fill s 1
              let (st, z) := st.fill s 0
              some1 (st.op (Op.mulDivTangent (s := s)) [x₁, one, x₂, z, z, b])
          | none => (st, none)
        pure (st.add s q₁ q₂)
    | ⟨_, _, .mulDiv (s := s)⟩, [a, b, c], [da, db, dc] =>
        let (st, u) := st.orZero s da
        let (st, v) := st.orZero s db
        let (st, w) := st.orZero s dc
        pure (some1 (st.op (Op.mulDivTangent (s := s)) [a, b, c, u, v, w]))
    | ⟨_, _, .mulDivTangent (s := s)⟩, [a, b, c, da, db, dc], [ta, tb, tc, tda, tdb, tdc] =>
        if st.jets && Numeric.QuotientArithmetic.supported (α := α) then
          let (st, ts) := st.orZeros s [ta, tb, tc, tda, tdb, tdc]
          pure (some1 (st.op (Op.mulDivJet (s := s) 2 (by decide)) ([a, b, c, da, db, dc] ++ ts)))
        else
          let (st, t₁) :=
            if tda.isNone && tdb.isNone && tdc.isNone then (st, none)
            else
              let (st, u) := st.orZero s tda
              let (st, v) := st.orZero s tdb
              let (st, w) := st.orZero s tdc
              some1 (st.op (Op.mulDivTangent (s := s)) [a, b, c, u, v, w])
          let (st, t₂) := match ta with
            | some d =>
                let (st, z) := st.fill s 0
                some1 (st.op (Op.mulDivTangent (s := s)) [d, b, c, z, db, dc])
            | none => (st, none)
          let (st, t₃) := match tb with
            | some d =>
                let (st, z) := st.fill s 0
                some1 (st.op (Op.mulDivTangent (s := s)) [d, a, c, z, da, dc])
            | none => (st, none)
          let (st, t₄) := match tc with
            | some d =>
                let (st, twice) := st.op (Op.add (s := s)) [dc, dc]
                let (st, r) := st.op (Op.mulDivTangent (s := s)) [a, b, c, da, db, twice]
                some1 (st.op (Op.mulDiv (s := s)) [r, d, c])
            | none => (st, none)
          let (st, t) := st.add s t₁ t₂
          let (st, t) := st.add s t t₃
          pure <| match t, t₄ with
            | some p, some q => some1 (st.op (Op.sub (s := s)) [p, q])
            | some p, none => (st, some p)
            | none, some q => some1 (st.op (Op.neg (s := s)) [q])
            | none, none => (st, none)
    | ⟨_, _, .square (s := s)⟩, [x], [some d] =>
        let (st, half) := st.fill s ((1 / 2 : Rat) : α)
        pure (some1 (st.op (Op.mulDiv (s := s)) [x, d, half]))
    | ⟨_, _, .reciprocal (s := s)⟩, [x], [some d] =>
        let (st, n) := st.op (Op.neg (s := s)) [d]
        let (st, q) := st.op (Op.div (s := s) .none) [n, x]
        pure (some1 (st.op (Op.div (s := s) .none) [q, x]))
    | ⟨_, _, .exp (s := s)⟩, _, [some d] => pure (st.scaleBy s y d)
    | ⟨_, _, .log (s := s)⟩, [x], [some d] =>
        pure (some1 (st.op (Op.div (s := s) .none) [d, x]))
    | ⟨_, _, .sin (s := s)⟩, [x], [some d] =>
        let (st, c) := st.op (Op.cos (s := s)) [x]
        pure (st.scaleBy s c d)
    | ⟨_, _, .cos (s := s)⟩, [x], [some d] =>
        let (st, v) := st.op (Op.sin (s := s)) [x]
        let (st, n) := st.op (Op.neg (s := s)) [v]
        pure (st.scaleBy s n d)
    | ⟨_, _, .tanh (s := s)⟩, _, [some d] =>
        let (st, sq) := st.op (Op.square (s := s)) [y]
        let (st, one) := st.fill s 1
        let (st, slope) := st.op (Op.sub (s := s)) [one, sq]
        pure (st.scaleBy s slope d)
    | ⟨_, _, .sigmoid (s := s)⟩, _, [some d] =>
        let (st, slope) := st.sigmoidSlope s y
        pure (st.scaleBy s slope d)
    | ⟨_, _, .silu (s := s)⟩, [x], [some d] =>
        let (st, g) := st.op (Op.sigmoid (s := s)) [x]
        let (st, slope) := st.sigmoidSlope s g
        let (st, t) := st.op (Op.mul (s := s)) [x, slope]
        -- `sigmoid x + x * sigmoid' x` at every input, as `Activation.siluDeriv` takes its formula
        -- everywhere: at `±∞` the product is `∞ · 0`, a NaN, as in reverse mode.
        let (st, slope) := st.op (Op.add (s := s)) [g, t]
        pure (st.scaleBy s slope d)
    | ⟨_, _, .relu (s := s)⟩, [x], [some d] =>
        let (st, zeros) := st.fill s 0
        let (st, positive) := st.op (Op.gt (s := s)) [x, zeros]
        let (st, one) := st.fill s 1
        let (st, slope) := st.op (Op.select (s := s)) [positive, one, zeros]
        pure (st.scaleBy s slope d)
    | ⟨_, _, .select (s := s)⟩, [c, _, _], [_, d₁, d₂] =>
        let (st, a) := st.orZero s d₁
        let (st, b) := st.orZero s d₂
        pure (some1 (st.op (Op.select (s := s)) [c, a, b]))
    | ⟨_, _, @Op.linear lead n m⟩, [w, _, x], [dw, dc, dx] =>
        let (st, t₁) := match dw, dc with
          | none, none => (st, none)
          | _, _ =>
            let (st, a) := st.orZeroConstant [m, n] dw
            let (st, b) := st.orZeroConstant [m] dc
            some1 (st.op (Op.linear (lead := lead) (inDim := n) (outDim := m)) [a, b, x])
        let (st, t₂) := match dx with
          | some d =>
            let (st, zero) := st.constant [m] 0
            some1 (st.op (Op.linear (lead := lead) (inDim := n) (outDim := m)) [w, zero, d])
          | none => (st, none)
        pure (st.add (lead ++ [m]) t₁ t₂)
    | ⟨_, _, .conv ..⟩, [w, _, x], [dw, dc, dx] =>
        let shape (i : Nat) := ((o.1[i]?).map (·.shape)).getD .scalar
        let out := (o.2.1.head?.map (·.shape)).getD .scalar
        let (st, t₁) := match dw, dc with
          | none, none => (st, none)
          | _, _ =>
            let (st, a) := st.orZeroConstant (shape 0) dw
            let (st, b) := st.orZeroConstant (shape 1) dc
            some1 (st.apply o [a, b, x])
        let (st, t₂) := match dx with
          | some d =>
            let (st, zero) := st.constant (shape 1) 0
            some1 (st.apply o [w, zero, d])
          | none => (st, none)
        pure (st.add out t₁ t₂)
    | ⟨_, _, .abs (s := s)⟩, [x], [some d] =>
        let (st, g) := st.op (Op.sign (s := s)) [x]
        pure (st.scaleBy s g d)
    | ⟨_, _, .softplus (s := s) .smooth⟩, [x, beta], [some d, _] =>
        let (st, scaled) := st.op (Op.scale (s := s)) [x, beta]
        let (st, g) := st.op (Op.sigmoid (s := s)) [scaled]
        pure (st.scaleBy s g d)
    | ⟨_, _, .gelu (s := s) .tanh⟩, [x], [some d] =>
        let (st, square) := st.op (Op.square (s := s)) [x]
        let (st, cube) := st.op (Op.mul (s := s)) [square, x]
        let (st, kappa) := st.fill s Activation.geluKappa
        let (st, beta) := st.fill s Activation.geluBeta
        let (st, kc) := st.op (Op.mul (s := s)) [kappa, cube]
        let (st, sum) := st.op (Op.add (s := s)) [x, kc]
        let (st, u) := st.op (Op.mul (s := s)) [beta, sum]
        let (st, t) := st.op (Op.tanh (s := s)) [u]
        let (st, one) := st.fill s 1
        let (st, gate) := st.op (Op.add (s := s)) [one, t]
        let (st, t2) := st.op (Op.square (s := s)) [t]
        let (st, sech) := st.op (Op.sub (s := s)) [one, t2]
        let (st, threeKappa) := st.fill s ((134145 / 1000000 : Rat) : α)
        let (st, k2) := st.op (Op.mul (s := s)) [threeKappa, square]
        let (st, k2one) := st.op (Op.add (s := s)) [one, k2]
        let (st, du) := st.op (Op.mul (s := s)) [beta, k2one]
        let (st, xs) := st.op (Op.mul (s := s)) [x, sech]
        let (st, correction) := st.op (Op.mul (s := s)) [xs, du]
        let (st, total) := st.op (Op.add (s := s)) [gate, correction]
        let (st, half) := st.fill s ((1 / 2 : Rat) : α)
        let (st, slope) := st.op (Op.mul (s := s)) [half, total]
        pure (st.scaleBy s slope d)
    | ⟨_, _, .matmul ..⟩, [a, b], [da, db] =>
        let out := (o.2.1.head?.map (·.shape)).getD .scalar
        let (st, t₁) := match da with
          | some d => some1 (st.apply o [d, b])
          | none => (st, none)
        let (st, t₂) := match db with
          | some d => some1 (st.apply o [a, d])
          | none => (st, none)
        pure (st.add out t₁ t₂)
    | ⟨_, _, .reduce .sum ..⟩, _, [some d] | ⟨_, _, .mean ..⟩, _, [some d]
    | ⟨_, _, .reshape _⟩, _, [some d] | ⟨_, _, .permute ..⟩, _, [some d]
    | ⟨_, _, .broadcast ..⟩, _, [some d] | ⟨_, _, .slice ..⟩, _, [some d]
    | ⟨_, _, .flip _⟩, _, [some d] | ⟨_, _, .cumsum ..⟩, _, [some d]
    | ⟨_, _, .indexAt ..⟩, _, [some d] =>
        pure (some1 (st.apply o [d]))
    | ⟨_, _, .scale⟩, [_, k], [some d, _] => pure (some1 (st.apply o [d, k]))
    | ⟨_, _, .cat ..⟩, _, ds =>
        let (st, refs) := (o.1.zip ds).foldl (fun (st, acc) (p, d) =>
          let (st, r) := st.orZero p.shape d
          (st, acc ++ [r])) (st, [])
        pure (some1 (st.apply o refs))
    | ⟨_, _, .straightThrough⟩, _, [d, _] => pure (st, d)
    | ⟨_, _, .mulDivJet (s := s) k hk⟩, xs, ds =>
        let (st, ts) := st.orZeros s ds
        pure (some1 (st.op (Op.mulDivJet (s := s) (k + 1) (Nat.le_succ_of_le hk)) (xs ++ ts)))
    | _, _, _ => throw s!"tangent: no forward-mode rule for {o.2.2.tag}"

/-- Append the tangent of node `j` of `G` to `st`: `seed j`, or zero at an input or a constant,
or the rule of its operator on the tangents of its inputs. -/
def step (G : Graph) (seed : Nat → Option Ref) (st : State α) (j : Nat) :
    Except String (State α) := do
  let (st, t) ← match seed j, G.nodes[j]? with
    | some r, some n => do
        let some p := n.outs.head? | throw s!"tangent: node {j} has no output to seed"
        unless p.kind = .value do
          throw s!"tangent: node {j} has no value output to seed"
        let some q := (st.builder.nodes[r.node]?).bind (·.outs[r.out]?)
          | throw s!"tangent: seed of node {j} names no output {r.out} of node {r.node}"
        unless q = p do
          throw s!"tangent: seed of node {j} is at port {repr q}, expected {repr p}"
        pure (st, some r)
    | some _, none => throw s!"tangent: no node {j} to seed"
    | none, some (.op o refs) => do
        let dxs ← (o.1.zip refs.toList).mapM fun (p, r) => do
          let d := if p.kind = .value then (st.tangents[r.node]?).join else none
          if d.isSome && r.out ≠ 0 then
            throw s!"tangent: node {j} reads output {r.out} of node {r.node}, which has a tangent"
          pure d
        rule st ⟨j, 0⟩ o refs.toList dxs
    | none, _ => pure (st, none)
  pure { st with tangents := st.tangents.push t }

end Tangent

/-- The tangent graph of `G` with payload `P` along `seed`: `G`'s nodes, then the nodes of each
node's tangent (`Tangent.step`), with `G`'s outputs followed by their tangents (a zero tangent as
zeros, `Tangent.State.fill`). It also returns the extended payload and the tangent of each node of
`G` (`none`: zero). It fails where `Tangent.step` does and at a graph output that is not a node's
first output at a value port. With `(jets := true)` the tangent of a `mulDivTangent` node is one
`mulDivJet 2` node at a scalar with checked arithmetic (`Tangent.State.jets`). -/
def Graph.tangent {α : Type} [Storage α] [Context α] (G : Graph) (P : Payload α)
    (seed : Nat → Option Ref) (jets : Bool := false) :
    Except String (Graph × Payload α × Array (Option Ref)) := do
  let st ← (List.range G.nodes.size).foldlM (Tangent.step G seed)
    ({ builder := ⟨G.nodes⟩, payload := P, jets } : Tangent.State α)
  let (st, outs) ← G.outputs.foldlM (init := (st, (#[] : Array Ref))) fun (st, acc) r => do
    let some p := (G.nodes[r.node]?).bind (·.outs[r.out]?)
      | throw s!"tangent: no output {r.out} of node {r.node}"
    unless r.out = 0 ∧ p.kind = .value do
      throw s!"tangent: output {r.out} of node {r.node} is not a value output with a tangent"
    let (st, t) := st.orZero p.shape (st.tangents[r.node]?).join
    pure (st, acc.push t)
  let g ← st.builder.build (G.outputs ++ outs)
  pure (g, st.payload, st.tangents)

end TorchLean.IR
