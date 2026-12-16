/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Literal
public import TorchLean.Tensor.Layers.Activation
public import TorchLean.Tensor.Operations
public import TorchLean.Tensor.Tactic.Init
public import TorchLeanTest.Harness

/-!
# Elementwise operator checks

Hand-computed values of the elementwise operators of `TorchLean.Tensor.Elementwise` on
host binary64 tensors, at the cases where a policy matters: ties of `round`, signed zeros, NaN
operands of `sign`, `relu`, `maximum` and `fmax`, the signs of `fmod` and `remainder`, and both
branches of `lerp`. The expected values are IEEE 754-2019's, Python's `%` on CPU for `remainder`
(`pythonRemainders`), and `jax.lax.sign`'s for `sign`. PyTorch 2.13 returns them too, except
`torch.sign` at a NaN and at `-0`, the sign of a zero `torch.remainder`, and `torch.relu` at `-0`,
which is `-0` there and `+0` here. Core `max` and `min` of `Float`, which `relu`, the primals of
dual-number extrema and `Tensor.maxAbs` use, are checked as Lean 4.37 defines them, IEEE 754-2019
`maximum` and `minimum`. GELU at `.tanh` is checked against its scalar formula
`Activation.geluTanh` and pullback `Activation.geluTanhDeriv`, which take the formula at `±∞` too
(a NaN value at `-∞`, as PyTorch and onnxruntime give), and at the default against the exact form.
`run` executes the compiled checks.
-/

@[expose] public section

namespace TorchLeanTest.Tensor.Elementwise
open TorchLean

open TorchLean.Tensor
open TorchLeanTest.Harness (expect isBitwiseEqual)

/-- The entries of a vector, as an array. -/
def entries {n : Nat} (x : Tensor Float [n]) : Array Float := x.to (Array Float)

/-- A NaN. -/
def nan : Float := 0.0 / 0.0

/-- Positive infinity. -/
def inf : Float := 1.0 / 0.0

/-- Ties of `round` from `-2.5` to `2.5`, also the inputs of `floor`, `ceil`, `trunc` and `frac`. -/
def halves : Tensor Float [6] := [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]

/-- A NaN, `-0`, `3` and `-∞`, the inputs of `sign`, `isNaN` and `isFinite`. -/
def specials : Tensor Float [4] := [nan, -0.0, 3.0, -inf]

/-- Dividends of `fmod`, with a negative zero. -/
def dividends : Tensor Float [4] := [5.0, -5.0, 5.0, -0.0]

/-- Divisors of `fmod`, one of them negative. -/
def divisors : Tensor Float [4] := [3.0, 3.0, -3.0, 3.0]

/-- Left operands of `maximum` and `fmax`: a NaN, `1` and `-0`. -/
def left : Tensor Float [3] := [nan, 1.0, -0.0]

/-- Right operands of `maximum` and `fmax`: `1`, a NaN and `+0`. -/
def right : Tensor Float [3] := [1.0, nan, 0.0]

/-- Magnitudes for `copysign`. -/
def magnitudes : Tensor Float [3] := [3.0, 2.0, 0.0]

/-- Sign sources for `copysign`, with a negative zero. -/
def signSources : Tensor Float [3] := [-1.0, 1.0, -0.0]

/-- Inputs of GELU: both infinities, a negative zero and finite points of both signs. -/
def geluInputs : Tensor Float [6] := [-inf, -3.0, -0.0, 0.5, 3.0, inf]

/-- Cotangents of GELU's pullback at `geluInputs`. -/
def geluCotangents : Tensor Float [6] := [2.0, -1.5, 1.0, 0.25, -4.0, 3.0]

/-- `Tensor.gelu` defaults to the exact form, `Context.geluErf`, at every scalar with `Erf`. -/
example {α : Type} [Context α] [Erf α] {s : Shape} (x : Tensor α s) :
    Tensor.gelu x = Tensor.map (Context.geluErf (m := Id) Erf.erf) x := rfl

/-- Dividends, divisors and Python's `a % b` for them, computed by CPython 3.12 on x86-64. At the
zero divisor, where Python raises, the entry is NumPy's NaN. -/
def pythonRemainders : List (Float × Float × Float) :=
  [(5.0, 3.0, 2.0), (-5.0, 3.0, 1.0), (5.0, -3.0, -1.0), (-5.0, -3.0, -2.0), (-0.0, 3.0, 0.0),
    (0.0, -3.0, -0.0), (-2.0, 1.0, 0.0), (2.0, -1.0, -0.0), (7.5, -0.25, -0.0), (-7.5, 0.25, 0.0),
    (-1.0e-30, 1.0, 1.0), (1.0e-30, -1.0, -1.0), (1.0, inf, 1.0), (-1.0, inf, inf),
    (1.0, -inf, -inf), (-0.0, inf, 0.0), (0.0, -inf, -0.0), (inf, 3.0, nan), (nan, 1.0, nan),
    (1.0, nan, nan), (1.0, 0.0, nan)]

/-- Run every check. -/
def run : IO Unit := do
  expect "round ties to even" <|
    isBitwiseEqual (entries (Tensor.round halves)) #[-2.0, -2.0, -0.0, 0.0, 2.0, 2.0]
  expect "floor" <|
    isBitwiseEqual (entries (Tensor.floor halves)) #[-3.0, -2.0, -1.0, 0.0, 1.0, 2.0]
  expect "ceil" <|
    isBitwiseEqual (entries (Tensor.ceil halves)) #[-2.0, -1.0, -0.0, 1.0, 2.0, 3.0]
  expect "trunc" <|
    isBitwiseEqual (entries (Tensor.trunc halves)) #[-2.0, -1.0, -0.0, 0.0, 1.0, 2.0]
  expect "frac" <|
    isBitwiseEqual (entries (Tensor.frac halves)) #[-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]
  expect "sign at NaN and zeros" <|
    isBitwiseEqual (entries (Tensor.sign specials)) #[nan, -0.0, 1.0, -1.0]
  expect "isNaN" <|
    entries (Tensor.map (fun b => if b then 1.0 else 0.0) (Tensor.isNaN specials)) ==
    #[1.0, 0.0, 0.0, 0.0]
  expect "isFinite" <|
    entries (Tensor.map (fun b => if b then 1.0 else 0.0) (Tensor.isFinite specials)) ==
    #[0.0, 1.0, 1.0, 0.0]
  expect "fmod sign of dividend" <|
    isBitwiseEqual (entries (Tensor.fmod dividends divisors)) #[2.0, -2.0, 2.0, -0.0]
  for (a, b, r) in pythonRemainders do
    let value := Context.remainder a b
    expect s!"remainder {a} % {b} is Python's {r}" <|
      if r.isNaN then value.isNaN else value.toBits == r.toBits
  expect "maximum propagates NaN" <|
    (entries (Tensor.maximum left right)).map Float.isNaN == #[true, true, false]
  expect "maximum and minimum on signed zeros, the order of IEEE 754-2019 9.6" <|
    isBitwiseEqual (entries (Tensor.maximum ([-0.0, 0.0] : Tensor Float [2]) [0.0, -0.0]) ++
      entries (Tensor.minimum ([-0.0, 0.0] : Tensor Float [2]) [0.0, -0.0])) #[0.0, 0.0, -0.0, -0.0]
  expect "clamp of -0 at a +0 lower bound" <|
    isBitwiseEqual (entries (Tensor.clamp ([-0.0] : Tensor Float [1]) (Tensor.full [1] 0.0)
      (Tensor.full [1] 1.0))) #[0.0]
  expect "relu keeps a NaN and gives +0 at both zeros" <|
    let r := entries (Tensor.relu ([nan, -0.0, 0.0, -1.0, 2.0] : Tensor Float [5]))
    r[0]!.isNaN && isBitwiseEqual (r.extract 1 5) #[0.0, 0.0, 0.0, 2.0]
  expect "core max and min: a NaN on either side, and +0 above -0" <|
    [max 1.0 nan, max nan 1.0, min 1.0 nan, min nan 1.0].all Float.isNaN &&
      isBitwiseEqual #[max 0.0 (-0.0), max (-0.0) 0.0, min 0.0 (-0.0), min (-0.0) 0.0]
        #[0.0, 0.0, -0.0, -0.0]
  expect "fmax ignores NaN" <|
    isBitwiseEqual (entries (Tensor.fmax left right)) #[1.0, 1.0, 0.0]
  expect "fmax and fmin on signed zeros, IEEE 754-2019 maximumNumber and minimumNumber" <|
    isBitwiseEqual (entries (Tensor.fmax ([-0.0, 0.0] : Tensor Float [2]) [0.0, -0.0]) ++
      entries (Tensor.fmin ([-0.0, 0.0] : Tensor Float [2]) [0.0, -0.0])) #[0.0, 0.0, -0.0, -0.0]
  expect "fmax and fmin of two NaNs" <|
    (Context.fmax nan nan).isNaN && (Context.fmin nan nan).isNaN
  expect "copysign sign bits" <|
    isBitwiseEqual (entries (Tensor.copysign magnitudes signSources)) #[-3.0, 2.0, -0.0]
  expect "clamp lo > hi" <|
    isBitwiseEqual (entries (Tensor.clamp ([0.5, 5.0, -5.0] : Tensor Float [3])
    (Tensor.full [3] 2.0) (Tensor.full [3] 1.0))) #[1.0, 1.0, 1.0]
  expect "select" <|
    entries (Tensor.select ([true, false] : Tensor Bool [2]) ([1.0, 2.0] : Tensor Float [2])
    ([3.0, 4.0] : Tensor Float [2])) == #[1.0, 4.0]
  expect "lerp both branches" <|
    entries (Tensor.lerp ([1.0e16, 1.0] : Tensor Float [2]) ([1.0, 1.0e16] : Tensor Float [2])
    ([0.75, -0.25] : Tensor Float [2])) == #[2500000000000001.0, -2499999999999999.0]
  expect "nanToNum" <|
    entries (Tensor.nanToNum ([nan, inf, -inf, 1.0] : Tensor Float [4]) 0.0 7.0 (-7.0)) ==
    #[0.0, 7.0, -7.0, 1.0]
  expect "addcmul" <|
    entries (Tensor.addcmul (Tensor.full [1] 1.0) (Tensor.full [1] 3.0)
    (Tensor.full [1] 0.5) 2.0) == #[4.0]
  let geluTanh := entries (Tensor.gelu geluInputs .tanh)
  expect "gelu at .tanh is Activation.geluTanh, also as Activation.Kind.geluTanh" <|
    isBitwiseEqual geluTanh ((entries geluInputs).map Activation.geluTanh) &&
      isBitwiseEqual (entries (Activation.Kind.apply .geluTanh geluInputs)) geluTanh
  expect "gelu at .tanh is NaN at -inf, -0 at -0 and inf at inf, the formula's values" <|
    geluTanh[0]!.isNaN && isBitwiseEqual #[geluTanh[2]!, geluTanh[5]!] #[-0.0, inf]
  let geluTanhPullback := entries (Tensor.geluBackward geluInputs geluCotangents .tanh)
  expect "geluBackward at .tanh is Activation.geluTanhDeriv times the cotangent" <|
    isBitwiseEqual geluTanhPullback
      (((entries geluInputs).zip (entries geluCotangents)).map fun (x, g) =>
        Activation.geluTanhDeriv x * g)
  expect "geluBackward at .tanh is the formula's slope +0 at -inf and 1 at inf" <|
    isBitwiseEqual #[geluTanhPullback[0]!, geluTanhPullback[5]!] #[0.0, 3.0]
  IO.println "  elementwise operators: passed"

end TorchLeanTest.Tensor.Elementwise
