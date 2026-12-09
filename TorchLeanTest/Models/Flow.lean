/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Autograd.Function
public import TorchLean.NN.Models.NormalizingFlow
public import TorchLeanTest.Harness.Exact

/-!
# A Glow step in native `Float` against binary128

`run` takes one step of `nn.glow` on two-channel `2 × 2` images, an actnorm, an invertible `1 × 1`
convolution and an affine coupling, at its seeded state with every parameter moved by a nonzero
dyadic (`run.shift`). Seeded, the actnorm and the coupling are the identity and the log-scales of
the convolution are zero, so the log-determinant is zero; the shift makes each of the three add to
it. At the input `run.input`:

* the native `Float` image `f(x)` is within `1e-13 (1 + max |f(x)|)` of the binary128 one;
* the native `Float` log-determinant is within `1e-13 (1 + |L|)` of `L = log |det J|`, where `J` is
  the Jacobian of `f` by central differences in binary128 with `h = 2^-40`. Each entry of `J` is
  then within `h² |f'''| / 6 + 2^-113 |f| / h`, about `1e-25 |f'''| + 1e-22 |f|`, of the
  derivative;
* the native `Float` inverse gives back `x` from `f(x)` within `1e-13 (1 + max |x|)`.

The image is not `x` and the log-determinant is about `-0.027`, so each check sees the shifted
parameters. The observed errors are below `2e-16` of the same scales.

`run.checkScaledDifference` takes the gradient of `NormalizingFlow.scaledDifference`, the inverses'
difference before the scaling, where that difference overflows.
-/

@[expose] public section

namespace TorchLeanTest.Models.Flow

open TorchLean
open TorchLeanTest.Harness.Exact
open FloatLib.Floats (ExecFloat)
open FloatLib.Numerics (MathFunctions)

/-- The event shape, two channels of `2 × 2` pixels. -/
abbrev event : Shape := [2, 2, 2]

/-- One Glow step with two hidden channels in each coupling network. -/
def run.flow : nn.NormalizingFlow [] event :=
  nn.build 0 (nn.glow 2 [2, 2] { steps := 1, hiddenChannels := 2 })

/-- Every tensor of `p` with its flat entry `i` moved by `(2 ((3 i + 5) mod 16) - 15) / 1024`,
which is never zero. -/
def run.shift {ss : List Shape} (p : TensorPack Float ss) : TensorPack Float ss :=
  Pack.map (fun x => Tensor.ofFlatFn fun i =>
    Tensor.getFlat x i + (2 * Float.ofNat ((3 * i.val + 5) % 16) - 15) / 1024) p

/-- The input: flat entry `i` is `((7 i + 3) mod 11 - 5) / 4`. -/
def run.input : Tensor Float event :=
  Tensor.ofFlatFn fun i => (Float.ofNat ((7 * i.val + 3) % 11) - 5) / 4

/-- `x` with `h` added to its flat entry `k`. -/
def run.bump {s : Shape} (x : Tensor Wide s) (k : Nat) (h : Wide) : Tensor Wide s :=
  Tensor.ofFlatFn fun i => Tensor.getFlat x i + if i.val = k then h else 0

/-- The rational value of a finite `Float`. -/
def run.expectClose.rational (x : Float) : Option ℚ :=
  ExecFloat.Binary.toRat? (wideOfFloat x)

/-- Fail unless every entry of `actual` is finite and within `tolerance (1 + max |exact|)` of the
same entry of `exact`. -/
def run.expectClose (label : String) (actual : Array Float) (exact : Array ℚ) (tolerance : ℚ) :
    IO Unit := do
  let scale := 1 + exact.foldl (fun m q => max m |q|) 0
  unless actual.size == exact.size &&
      (actual.zip exact).all fun (value, q) =>
        (expectClose.rational value).any fun value => |value - q| ≤ tolerance * scale do
    throw <| IO.userError s!"{label}: {actual}, reference {exact.map fun q : ℚ => (q : Float)}"

/-- In binary64, at `y = 2^1023`, `b = -2^1023` and `c = 2^-1024`, where `y - b` overflows,
`NormalizingFlow.scaledDifference y b c` is `1`, and the cotangent `2^1023` of it gives `y` the
gradient `2^1023 c = 1/2`. -/
def run.checkScaledDifference : IO Unit := do
  let program : Program Float [[1]] [] := fun {m} _ _ => fun y => (do
    let difference ← nn.NormalizingFlow.scaledDifference y
      (← Ops.const (Tensor.full [1] (-Float.scaleB 1 1023)))
      (← Ops.const (Tensor.full [1] (Float.scaleB 1 (-1024))))
    nn.functional.sum (← Ops.apply (m := m) (α := Float) (.mul (s := [1]))
      (difference, (← Ops.const (Tensor.full [1] (Float.scaleB 1 1023))), ()))
    : m (Ops.Ref (m := m) (α := Float) []))
  let (gradient, value) ← autograd.grad program (Tensor.full [1] (Float.scaleB 1 1023))
    (value := true)
  unless value.item == Float.scaleB 1 1023 && gradient.toArray == #[0.5] do
    throw <| IO.userError s!"scaledDifference at y - b = 2^1024: the value {value.item} and the \
      gradient {gradient.toArray}, not 2^1023 and 1/2"

/-- The image, log-determinant and inverse of the Glow step in `Float` against binary128, and
`run.checkScaledDifference`. -/
def run : IO Unit := do
  let state := run.shift run.flow.initState
  let wideState := packToWide state
  let (image, logDet) ← IO.ofExcept (run.flow.functionalCall state run.input)
  let wideImage (x : Tensor Wide event) : IO (Array Wide) := do
    pure (← IO.ofExcept (run.flow.functionalCall wideState x)).1.toArray
  let exactValues (label : String) (xs : Array Wide) : IO (Array ℚ) :=
    xs.mapM fun x => match ExecFloat.Binary.toRat? x with
      | some q => pure q
      | none => throw <| IO.userError s!"{label}: a binary128 entry is not finite"
  let exactImage ← exactValues "Glow image" (← wideImage (toWide run.input))
  run.expectClose "Glow image in Float" image.toArray exactImage (1 / 10 ^ 13)
  let h : Wide := ((1 / 2 ^ 40 : ℚ) : Wide)
  let mut columns : Array (Array Wide) := #[]
  for k in List.range event.size do
    let up ← wideImage (run.bump (toWide run.input) k h)
    let down ← wideImage (run.bump (toWide run.input) k (-h))
    columns := columns.push ((up.zip down).map fun (a, b) => (a - b) / (2 * h))
  let jacobian : Tensor Wide [event.size, event.size] :=
    Tensor.stackLeading fun i => Tensor.ofFn fun j => (columns[j.val]!)[i.val]!
  let logAbsDet ← exactValues "log |det J|"
    #[MathFunctions.log (MathFunctions.abs (Tensor.item (Tensor.det jacobian)))]
  run.expectClose "Glow log-determinant in Float" #[Tensor.item logDet] logAbsDet (1 / 10 ^ 13)
  let some back := run.flow.inverse state image
    | throw <| IO.userError "Glow: the Float inverse failed"
  let exactInput ← exactValues "Glow input" (toWide run.input).toArray
  run.expectClose "Glow inverse in Float" back.toArray exactInput (1 / 10 ^ 13)
  run.checkScaledDifference
  IO.println s!"  Glow step: Float image, log-determinant {Tensor.item logDet} against \
    log |det J| and inverse within their bounds"

end TorchLeanTest.Models.Flow
