import VersoManual
import FloatLib
import FloatLib.Floats.Formats.IEEE754
import FloatLib.Floats.Formats.BinaryInterchange.Analysis.Sterbenz
import FloatLib.Floats
import FloatLib.Floats.Formats.BinaryInterchange.Configured.Transcendentals
import TorchLean.Tensor.Numeric
import FloatLib.Floats.Formats.BinaryInterchange
import FloatLib.Floats.Formats.Flocq.Theory.Rounding.Affine
import TorchLean.Verify.Floats.IEEE754
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open FloatLib.Numerics
open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.Flocq
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)
open TorchLean

-- Verso checks `leanOutput` blocks against the real compiler message. Some records and signatures
-- print wider than this file's 100-column limit, so
-- those blocks ask for `whitespace := lax`, which ignores where the expected text
-- was wrapped. The rendered page still shows the message exactly as Lean printed it.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: FloatLib's formats, rounding rules and the executable scalars. -/

#doc (Manual) "Floating-Point Semantics" =>
%%%
tag := "floats"
file := "Floating-Point-Semantics"
%%%

TorchLean takes the semantics of floating-point operations from FloatLib, a Lean library of
formats, rounding and executable IEEE arithmetic. A floating-point program departs from its
real-valued specification at three levels: it rounds every operation to a finite format, it may
evaluate a sum in any of several orders, and it may hand the work to a native library whose
arithmetic Lean can't inspect. This page keeps the levels apart and states which of them each
theorem is about. The {ref "floating-point-literature"}[error analysis of a whole network] on the
next page composes the local rounding facts collected here.

# Mathematical and Executable Semantics

The scalar models form a chain, from the most abstract to the one closest to hardware:

```
format and rounding theory
        ↓
rounded-real arithmetic
        ↓
binary32-precision rounded-real specialization
        ↓
executable IEEE bit patterns
        ↓
CPU, CUDA, and external providers
```

At the top, the spacing of a format's grid and a rounding rule determine the real value of a
rounded operation. An executable model must also produce the bits and handle signed zeros,
subnormals, infinities and NaNs. A native provider adds one more question: which parenthesization
or fused instruction its reduction actually used. Each arrow in the chain is an agreement
statement that has to be proved or assumed; placing two representations next to each other
doesn't establish one. Keeping the levels apart means a proof about grid spacing never has to
reason about device dispatch.

FloatLib owns the scalar theory: formats, rounding, ULP error, the executable formats and their
connection to Lean's native floats. TorchLean adds tensor semantics, error propagation through
graphs and verification interfaces. A theorem about scalar rounding therefore lives in FloatLib,
and a theorem that carries that error through a backward graph lives in TorchLean. TorchLean
requires FloatLib from its `main` branch and imports its definitions and proofs directly. The lake
manifest records the exact commit, so updating FloatLib means updating the manifest and
rebuilding.

Every `lean` block on this page is elaborated when the guide builds, and each `leanOutput` is
checked against Lean's message. Unlabeled blocks are plain-text sketches. The examples open
`FloatLib.Numerics`, `FloatLib.Floats.Formats.Flocq` and `TorchLean`, and use `ExecFloat` and
`Model` for FloatLib's executable and reference APIs.

# Binary Formats in FloatLib

FloatLib's `ExecFloat.Binary` is parameterized by the exponent width and the stored fraction
width. Binary32 has eight exponent bits and 23 fraction bits, and the implicit leading bit gives
normal values 24 bits of significand precision:

```lean
abbrev ChapterBinary32 :=
  ExecFloat.Binary (exponentBits := 8) (fractionBits := 23)
```

Other parameters select a wider or custom format with the same arithmetic interface. Any of these
types can be the element type of TorchLean's typed CPU tensors and model graphs. The LibTorch
providers use native binary32, binary64, binary16 or bfloat16. Custom scalar functions can also use
configured binary arithmetic on the GPU. The generated kernel is compiled by NVRTC, or by hipRTC in
a ROCm build, and its device template for configured formats is trusted native code that no
FloatLib proof covers. Scalar types without a GPU emission keep their own precision on the CPU.

# Nonassociative Addition

Floating-point addition is commutative but not associative. Take the three real numbers

$$`a=2^{24},\qquad b=1,\qquad c=-2^{24}`.

Over the reals, both parenthesizations give the same value:

$$`(a+b)+c=a+(b+c)=1`.

Binary32 has 24 bits of significand precision, so just above $`2^{24}` adjacent representable
numbers are two apart. The exact value $`2^{24}+1` lies halfway between two of them, and
ties-to-even rounds it back to $`2^{24}`. Therefore

$$`
\operatorname{fl}(\operatorname{fl}(a+b)+c)=0,
\qquad
\operatorname{fl}(a+\operatorname{fl}(b+c))=1.
`

We run the example from the bit patterns. `ExecFloat.Binary.ofBits32` reads a raw 32-bit encoding,
and `+` is FloatLib's software addition, so no native floating-point instruction is involved:

```lean
-- Exact bit patterns, so no decimal conversion is involved.
def bigPower : ChapterBinary32 :=     --  2^24
  ExecFloat.Binary.ofBits32 0x4b800000

def unit : ChapterBinary32 :=         --  1
  ExecFloat.Binary.ofBits32 0x3f800000

def negBigPower : ChapterBinary32 :=  -- -2^24
  ExecFloat.Binary.ofBits32 0xcb800000
```

Adding left to right loses the $`1`:

```lean (name := leftAssoc)
#eval ExecFloat.Binary.toBits32
  ((bigPower + unit) + negBigPower)
```
```leanOutput leftAssoc
0
```

Adding $`1` to $`-2^{24}` first keeps it, because $`1-2^{24}` is exactly representable:

```lean (name := rightAssoc)
#eval ExecFloat.Binary.toBits32
  (bigPower + (unit + negBigPower))
```
```leanOutput rightAssoc
1065353216
```

Each result is printed as its stored word rather than as a decimal, so the comparison doesn't
depend on how many digits a printer chooses: `0` is `0x00000000`, which is $`+0`, and
`1065353216` is `0x3f800000`, which is $`1`. This is the central example of
{Informal.citet goldberg1991}[].

Whether a small term survives depends on the spacing on each side of the large value and, at a
midpoint, on the tie rule. With $`2` in place of $`1`, both groupings agree, because $`2^{24}+2` is
on the grid:

```lean
-- The spacing just above 2^24 is 2.
def two : ChapterBinary32 :=
  ExecFloat.Binary.ofBits32 0x40000000
```
```lean (name := twoLeft)
#eval ExecFloat.Binary.toBits32
  ((bigPower + two) + negBigPower)
```
```leanOutput twoLeft
1073741824
```
```lean (name := twoRight)
#eval ExecFloat.Binary.toBits32
  (bigPower + (two + negBigPower))
```
```leanOutput twoRight
1073741824
```

Here `1073741824` is `0x40000000`, the encoding of $`2`. With $`0.5`, the groupings agree again,
this time because both lose the small addend:

```lean
def oneHalf : ChapterBinary32 :=
  ExecFloat.Binary.ofBits32 0x3f000000
```
```lean (name := halfLeft)
#eval ExecFloat.Binary.toBits32
  ((bigPower + oneHalf) + negBigPower)
```
```leanOutput halfLeft
0
```
```lean (name := halfRight)
#eval ExecFloat.Binary.toBits32
  (bigPower + (oneHalf + negBigPower))
```
```leanOutput halfRight
0
```

Of the three increments, only $`b=1` makes the result depend on the grouping. Its addition on the
positive side is a tie, while $`1-2^{24}` is representable. For $`b=0.5` the addition on the
negative side is also a tie, and it rounds to $`-2^{24}`.

Parentheses in tensor code therefore select which partial result is rounded first. A compiler or
parallel reducer that reassociates a sum computes the same real polynomial and may still return
different bits. The reduction contracts later in the chapter describe an evaluation schedule, or
quantify over an allowed family of schedules, instead of treating associativity of real addition
as a floating-point law.

# Configurable Precision

The exponent and fraction widths are type parameters, so a wider format is another abbreviation:

```lean (name := widerFormats)
abbrev ChapterBinary64 :=
  ExecFloat.Binary (exponentBits := 11) (fractionBits := 52)

abbrev ChapterBinary128 :=
  ExecFloat.Binary (exponentBits := 15)
    (fractionBits := 112)

abbrev ChapterCustom :=
  ExecFloat.Binary (exponentBits := 11) (fractionBits := 80)
```

These give binary64's 53-bit and binary128's 113-bit precision. Each type carries
format-validity proofs: at least two exponent bits, a positive fraction width, and a valid
positive bias. The custom format keeps binary64's exponent width and stores 80 fraction bits, so
normal values have 81 bits of precision. A wider fraction gives finer spacing and a wider exponent
gives more range. Neither removes rounding or exceptional values, and wider arithmetic costs more
time and memory.

Consider $`1+2^{-100}`. The successor of one in binary64 is $`1+2^{-52}`, so adding $`2^{-100}`
rounds back to one, while binary128 retains the increment. We construct $`2^{-100}` by dividing by
the exact integer $`2^{100}`, so no native `Float` occurs on the input path:

```lean
def narrowIncrement : ChapterBinary64 :=
  1 / 1267650600228229401496703205376

def wideIncrement : ChapterBinary128 :=
  1 / 1267650600228229401496703205376
```

`ExecFloat.Binary.toRat?` returns the exact rational of a finite encoding, so both expected values
are written in rational arithmetic, independently of the floating-point implementation:

```lean (name := precisionWitness)
#eval
  (ExecFloat.Binary.toRat?
      ((1 : ChapterBinary64) + narrowIncrement) == some 1,
   ExecFloat.Binary.toRat?
      ((1 : ChapterBinary128) + wideIncrement) ==
     some (1 + 1 / (2 ^ 100 : Nat) : Rat))
```
```leanOutput precisionWitness
(true, true)
```

Constructing a binary64 value first and widening it afterwards would keep the already-rounded
one. Literals and `ExecFloat.Binary.parse` (nearest-even by default) round exact decimal or
radix-two input directly into the destination format. The same holds for tensor inputs and model
parameters: a wide element type can't recover information that an earlier conversion discarded.

Executable addition refines FloatLib's reference semantics for all inputs at the selected type:

```lean
example (a b : ChapterBinary128) :
    a + b = ExecFloat.Spec.add a b :=
  ExecFloat.Proof.add_eq_spec a b
```

The refinement fixes the operation's meaning, special values included. A bound on the distance
from real addition additionally needs the finite-path hypotheses and the format's error theorem.
A wider format also says nothing about the accuracy of an elementary-function approximation.
Configured transcendental functions are an explicit import,
`FloatLib.Floats.Formats.BinaryInterchange.Configured.Transcendentals`.

`TorchLean.NN.Sequential.Execution` connects configured scalars to typed CPU tensors and model
graphs, and keeps the selected type through parameters, forward values, JVPs and VJPs.
`nn.sgdStep` takes a learning rate and a state gradient in the same type, which gives an explicit
SGD loop for models without buffer effects. Frozen state is left unchanged, and a model that
updates running statistics (BatchNorm, for example) is rejected by this entry point. A supervised
loop uses the same state with `trainer.open (.cpu α) (initialState? := some state)`. That CPU
session keeps `α` through samples, predictions, losses and exact model-state checkpoints, and its
finished result is a snapshot independent of later session updates. The
{ref "training-from-scratch"}[training chapter] checks one such update against an exact rational.
Seeded initialization still starts from stored `Float` values when no typed state is supplied, and
optimizer and scheduler settings also start as `Float`. Use `nn.sgdStep` when the update
coefficient itself must be computed in the selected precision.

# Encodings and Exceptional Values

`ofBits32` and `toBits32` preserve the raw `UInt32` encoding of a binary32 value, and FloatLib's
classifiers distinguish zero, subnormal, normal, infinite and NaN values. Core arithmetic is
computed with integer and dyadic arithmetic, so it never delegates to the host's floating-point
instructions. The format parameters fix the encoding, range and spacing, and the rounding mode of
an operation fixes where an exact intermediate lands on that grid.

At $`1`, one ULP is $`2^{-23}` and half an ULP is $`2^{-24}`. We add a quarter, a half and a full
ULP to `unit`, the encoding of one from the nonassociativity example:

```lean
-- A quarter, a half and one ULP at 1.
def quarterUlpAtOne : ChapterBinary32 :=  -- 2^-25
  ExecFloat.Binary.ofBits32 0x33000000

def halfUlpAtOne : ChapterBinary32 :=     -- 2^-24
  ExecFloat.Binary.ofBits32 0x33800000

def oneUlpAtOne : ChapterBinary32 :=      -- 2^-23
  ExecFloat.Binary.ofBits32 0x34000000
```

A quarter ULP is below the midpoint, so nearest-even discards it:

```lean (name := quarterAdd)
#eval ExecFloat.Binary.toBits32 (unit + quarterUlpAtOne)
```
```leanOutput quarterAdd
1065353216
```

Half an ULP is exactly the tie, and nearest-even picks the candidate with the even significand,
which is $`1` again:

```lean (name := halfAdd)
#eval ExecFloat.Binary.toBits32 (unit + halfUlpAtOne)
```
```leanOutput halfAdd
1065353216
```

A full ULP reaches the next representable value, `0x3f800001`:

```lean (name := oneAdd)
#eval ExecFloat.Binary.toBits32 (unit + oneUlpAtOne)
```
```leanOutput oneAdd
1065353217
```

The first two increments are absorbed even though they're positive. Absorption depends on the
spacing at the other operand, so there is no universal smallest increment. In an accumulation, an
absorbed term leaves the accumulator unchanged, and many small contributions can be lost even
though each addition is correctly rounded, as the $`1` was in the nonassociativity example.

Value-only operations have status-bearing variants. FloatLib's `ExecFloat.Binary.IEEEOutcome`
contains the result `value`, its exception `status`, and a `ternary` comparison with the exact
result. The status records the invalid, divide-by-zero, overflow, underflow and inexact flags.
These calls default to nearest-even rounding, and underflow is detected after rounding and raised
only for an inexact tiny result. We project the result's `UInt32` encoding for display. For $`1`
divided by $`+0`, IEEE 754 returns positive infinity and raises divide-by-zero:

```lean (name := divByZero)
#eval
  let result := ExecFloat.Binary.div
    (1 : ChapterBinary32) (0 : ChapterBinary32)
    (status := true)
  (ExecFloat.Binary.toBits32 result.value, result.status)
```
```leanOutput divByZero (whitespace := lax)
(2139095040, { divideByZero := true })
```

For $`0` divided by $`+0`, it returns the canonical NaN and raises `invalid`:

```lean (name := zeroByZero)
#eval
  let result := ExecFloat.Binary.div
    (0 : ChapterBinary32) (0 : ChapterBinary32)
    (status := true)
  (ExecFloat.Binary.toBits32 result.value, result.status)
```
```leanOutput zeroByZero (whitespace := lax)
(2143289344, { invalid := true })
```

`2139095040` is `0x7f800000` (positive infinity), and `2143289344` is `0x7fc00000` (the canonical
quiet NaN). Both statuses are derived from the same exact dyadic or rational intermediate as the
result, without calling a host floating-point instruction. `IEEE754.one_div_zero_status` proves
the flags of $`1 / +0` in binary32 by kernel evaluation.

IEEE 754 doesn't prescribe one correctly rounded result for every elementary function, so
transcendental functions need their own treatment. FloatLib supplies explicit approximation
kernels and, for IEEE formats, correctly rounded `exp`, `log`, `expm1`, `logp1` and `expMul`, which
TorchLean's configured `Context` uses. TorchLean adds correctly rounded `atan`, `asin`, `acos` and
`atan2` for IEEE formats
({src "TorchLean/Tensor/ConfiguredBinary/InverseTrigonometric.lean"}[the inverse
trigonometric functions]). Exact comparisons with rational boundaries decide the rounding, with no
floating-point approximation, and the special values follow C99 Annex F. They form the
`InverseTrig` capability of every configured format.
`ConfiguredBinary.InverseTrigonometric.toReal_atan` and its companions prove the rounding at finite
inputs in the domain. `roundoff` has no numerical rule for these functions, so
`#roundoff_coverage` records their routes as unsupported. The theorems cover these Lean
definitions, not a native `libm`, `libdevice` or LibTorch implementation.

Determinism fixes which answer an algorithm returns. An accuracy claim also needs an error or
interval contract for the function on the relevant range. The executable transcendental kernels
have explicit special-value behavior, but the small Taylor bounds in the rules library don't by
themselves certify every executable `sin`, `cos` or `tanh` input.

# Formats and Rounding
%%%
tag := "TorchLean--Floating-Point-and-Native-Boundaries--Floating-Point-Semantics--\
        Flocq-And-FloatLib___s-Generic-Theory"
%%%

The examples so far ran concrete encodings. The theory behind them separates two choices. A
format says which real numbers are available, and a rounding rule picks one of them for an exact
result. The same binary32 format can round downward, upward, toward zero or to nearest-even, and
the same nearest-even rule applies to binary16, binary32, a fixed-point grid or an experimental
low-precision format. With the two choices separated, theorems about monotonicity, exactness,
neighboring values and ULP error are proved once.

FloatLib's generic theory lives in the `FloatLib.Floats.Formats.Flocq` namespace, which keeps the
name of [Flocq](https://flocq.gitlabpages.inria.fr/), the Rocq (formerly Coq) library by Sylvie
Boldo, Guillaume Melquiond and contributors {Informal.citep flocq2011}[]. For readers moving
between the Flocq literature and FloatLib's Lean source, the corresponding names are:

:::table +header
*
  * Mathematical role
  * Flocq vocabulary
  * FloatLib vocabulary
*
  * radix power $`\beta^e`
  * `bpow`
  * `bpow`
*
  * mantissa/exponent value
  * `F2R`-style representation
  * `FloatRep`, `toReal`
*
  * exponent policy
  * `fexp`
  * `fexp` with `ValidExp`
*
  * representable grid
  * `generic_format`
  * `GenericRepresentable`
*
  * fixed, unbounded, gradual formats
  * `FIX`, `FLX`, `FLT`
  * `fixExp`, `flxExp`, `fltExp`
*
  * rounding to the grid
  * `round`
  * `round`
:::

None of this theory refers to neural networks. Tensor and model proofs choose the radix, exponent
policy and rounding rule as parameters.

# Mantissas and Exponents

Before any precision is imposed, a radix-$`\beta` value is an integer mantissa and an integer
exponent:

$$`\operatorname{value}_{\beta}(m,e)=m\beta^e`.

This is FloatLib's structure `FloatRep β`, defined in
`FloatLib/Floats/Formats/Flocq/Theory/Core.lean`:

```
-- Format membership is a separate predicate.
structure FloatRep (β : Radix) where
  mantissa : ℤ
  exponent : ℤ
```

For example, three quarters is $`3\cdot 2^{-2}`:

```lean
def threeQuarters : FloatRep binaryRadix :=
  { mantissa := 3, exponent := -2 }
```

and `toReal` sends the pair to that real number:

```lean
example : toReal threeQuarters = 3 / 4 := by
  norm_num [toReal, bpow, binaryRadix,
    Radix.toReal, threeQuarters]
```

The structure deliberately has no precision field. The pairs $`(3,-2)` and $`(6,-3)` are different
records that denote the same real number:

```lean
def sixEighths : FloatRep binaryRadix :=
  { mantissa := 6, exponent := -3 }

example :
    toReal sixEighths =
      toReal threeQuarters := by
  norm_num [toReal, bpow, binaryRadix,
    Radix.toReal, threeQuarters, sixEighths]
```

A mantissa/exponent pair is a representation, not a machine format. A theorem about `toReal` can
use the equality of the two values without claiming that the records are equal, and later proofs
can normalize representations and reuse the same carrier at different precisions. The format is a
separate predicate on the real value: it says which values are representable at each magnitude,
and rounding selects one of them. Its parameter `fexp` chooses the exponent at which
representability is tested. Informally,

$$`\operatorname{GenericRepresentable}(\beta,f_{\rm exp},x)`

means that after scaling $`x` by the exponent selected by `fexp`, the resulting mantissa is an
integer. Precision and underflow both enter through this exponent policy.

# Exponent Policies

A format's central parameter is an exponent function

$$`f_{\mathrm{exp}}:\mathbb Z\to\mathbb Z`.

For a nonzero real $`x`, its magnitude is the exponent of the power of $`\beta` just above
$`|x|`. Applying `fexp` to the magnitude gives the canonical exponent at which the mantissa must be
an integer, and `GenericRepresentable β fexp x` says that $`x` lies on this grid. Three standard
policies cover most uses:

- `fixExp emin` always returns `emin`. This is a fixed-point grid with constant spacing
  $`\beta^{e_{\min}}`.
- `flxExp prec` returns `e - prec`. This models a precision of `prec` radix digits with no lower
  exponent bound.
- `fltExp emin prec` returns `max (e - prec) emin`. This is the gradual-underflow format: normal
  values receive `prec` digits, while values near zero stay on the fixed subnormal grid
  $`\beta^{e_{\min}}`.

Precision must be positive. Symbolic theorem statements carry positivity as a hypothesis and use
the raw integer formulas. Code that reads a format configuration uses `FormatPrecision.ofNat?` or
`FormatPrecision.ofInt?`, whose checked value supplies valid FLX, FLT and FTZ exponent selectors,
so zero and negative inputs are rejected instead of being reinterpreted through an absolute value.

Take a toy system with radix two, precision three and minimum exponent $`-4`. Between $`1` and
$`2`, three-bit numbers are spaced by $`1/4`:

$$`1,\quad 1.25,\quad 1.5,\quad 1.75,\quad 2`.

Near zero, `fltExp (-4) 3` stops decreasing the exponent, so the spacing becomes the constant
subnormal step $`2^{-4}=1/16`. `flxExp 3` keeps creating smaller normal scales without bound, and
`fixExp (-4)` uses the $`1/16` grid everywhere. The three policies are three instances of one
exponent-function interface, and they're ordinary integer functions. At magnitude $`1`, the
gradual format chooses exponent $`-2`, the $`1/4` spacing above:

```lean (name := fltNormal)
#eval fltExp (-4) 3 1
```
```leanOutput fltNormal
-2
```

At magnitude $`-2` it has reached the floor and returns `emin` instead of `-5`:

```lean (name := fltClamped)
#eval fltExp (-4) 3 (-2)
```
```leanOutput fltClamped
-4
```

`flxExp` has no floor, so its exponent keeps decreasing:

```lean (name := flxUnbounded)
#eval flxExp 3 (-2)
```
```leanOutput flxUnbounded
-5
```

and `fixExp` ignores the magnitude:

```lean (name := fixConstant)
#eval fixExp (-4) 1
```
```leanOutput fixConstant
-4
```

Binary32 uses radix two, precision 24 and least subnormal exponent $`-149`, and its exponent
policy is checked by `rfl`:

```lean
example :
    Model.fexpOf FloatFormat.binary32 = fltExp (-149) 24 :=
  rfl
```

$`-149` isn't the minimum *normal* exponent. Binary32 normal numbers begin at $`2^{-126}`, and the
23 fraction bits extend the gradual-underflow grid down to $`2^{-149}`. Encoding that in `fltExp`
lets one representability predicate cover normal and subnormal finite values. Well inside the
normal range, the exponent tracks the magnitude:

```lean (name := fexp32Normal)
#eval Model.fexpOf FloatFormat.binary32 100
```
```leanOutput fexp32Normal
76
```

At magnitude $`-120` the values are still normal:

```lean (name := fexp32Subnormal)
#eval Model.fexpOf FloatFormat.binary32 (-120)
```
```leanOutput fexp32Subnormal
-144
```

At magnitude $`-149` the subnormal floor fixes the grid:

```lean (name := fexp32Floor)
#eval Model.fexpOf FloatFormat.binary32 (-149)
```
```leanOutput fexp32Floor
-149
```

The arguments and results are magnitude exponents, not stored IEEE exponent fields: the `76` above
means that values of magnitude $`100` use grid spacing $`2^{76}`. These calculations involve no
special-value encoding. They describe a grid of reals that is later related to the finite
encodings of a bit-level format.

Because the policy is a parameter, monotonicity of rounding, the half-ULP bound for nearest
rounding and fixed-grid exactness are proved once for every precision. A binary32 theorem
specializes the generic result with `binaryRadix`, `Model.fexpOf FloatFormat.binary32` and
nearest-even rounding. Precision and exponent validity play different roles here. A positive
precision gives the number of significant digits, while the `ValidExp` laws govern how the grid
behaves when rounding moves a value across a magnitude boundary. Any function of the right type
can be written down, but the generic rounding theorems require those laws, and the format
constructors provide them for the supported policies.

# Rounding Modes

A rounding rule replaces an exact real by a value of the format. A single binary format supports
rounding toward negative infinity, toward positive infinity, toward zero, and to nearest with ties
to even. FloatLib defines rounding as

$$`\operatorname{round}_{\beta,f,r}(x)
   = \beta^{e}\,r(x\beta^{-e}),
   \qquad e=f(\operatorname{mag}_{\beta}(x))`,

where $`\beta` is the radix, $`f` the exponent policy and $`\operatorname{mag}_{\beta}(x)` the
input's magnitude. Multiplying by $`\beta^{-e}` expresses the input in units of the grid spacing,
$`r:\mathbb R\to\mathbb Z` rounds that scaled mantissa to an integer, and multiplying by
$`\beta^e` restores the scale. The type class `ValidRnd r` records the order properties required
of the integer rounder, and `RoundingMode` packages the standard choices used by APIs.

In the toy three-bit format, round $`1.375`. Its canonical exponent is $`-2`, so the scaled
mantissa is

$$`1.375\cdot2^2=5.5`.

Rounding downward chooses mantissa $`5`, giving $`1.25`. Rounding upward chooses $`6`, giving
$`1.5`. Nearest-even also chooses $`6`, because the two candidates are equally distant and $`6` is
even. The format selected the scale $`2^{-2}`, and the rounding mode selected the integer
mantissa. Everything except that one integer step is exact scaling, which is why the half-ULP
argument is reusable: a half-unit error on the integer grid becomes half a grid spacing after
rescaling. Directed rounding uses a different integer inequality with the same machinery. The
generic theorems include:

- rounding a representable value leaves it unchanged
- every rounded value belongs to the format
- directed rounding returns the greatest representable value below, or least one above, the input
- nearest rounding has error at most half an ULP
- rounding is monotone
- an initial round-to-odd can prevent a later nearest-even double-rounding error

The definition is abstract, so proofs reason about rounding without fixing an algorithm for it.
FloatLib's `Floats.Formats.Flocq.Calculation` modules connect it to calculations on mantissas and
exponents. `Location` and `Inbetween` describe where a value lies between its neighbors, the
rounding calculation uses that position to select a mantissa and then restores the scale, and
`round_nearestEven_computed` proves that this calculation agrees with abstract nearest-even
rounding for the declared radix and exponent policy. Starting from an arbitrary Lean real, these
calculations remain noncomputable. Executable bit-level arithmetic comes from configured
`ExecFloat` values such as FloatLib binary32.

# `NF`: Arithmetic in a Declared Format

The generic theorems are about individual reals and rounding functions. Neural-network proofs need
a scalar type on which `+`, `*`, division, activations and reductions can be written without
repeating the format parameters. That type is

```
-- radix, exponent policy, integer rounder
NF β fexp rnd
```

An `NF` value carries a real number, and its type fixes the radix, format and rounding rule.
Primitive arithmetic computes the exact real operation and rounds the result to the declared grid.
Schematically,

$$`\operatorname{NF.add}(a,b)
  = \operatorname{round}_{\beta,f,r}(a_{\mathbb R}+b_{\mathbb R})`.

Error proofs compare an ideal value with a rounded one, and storing the real projection lets them
write the difference as

$$`|\operatorname{NF.toReal}(\widehat x)-x|`

with the format and rounding rule fixed by the type. `NF.ofReal` rounds a real into the format.
The low-level constructor stays available for approximation relations, so theorems that need a
genuine grid value ask for `NF.IsRepresentable`.

A stored real value isn't necessarily a representable one. Every `NF` operation rounds its
result, but a claim that relies on an operand already lying on the grid needs that evidence, or
has to obtain it from how the operand was constructed. This matters for proofs that start from
arbitrary real inputs: the first conversion can incur error even if every later operation acts on
representable values.

# `Rounded`: Binary Formats over the Reals

`Rounded format` is the specialization

```lean
example (format : FloatFormat) : Rounded format =
    NF binaryRadix (Model.fexpOf format)
      nearestEven := rfl
```

where `nearestEven` breaks ties toward an even significand. The abbreviation is transparent, so a
proof can move between the two spellings without a coercion.

At `FloatFormat.binary32` this is the model for a theorem whose intended reading is "perform the
real operation and round it at binary32 precision with gradual underflow." Its exponent policy has
no upper cutoff, so it isn't the finite set of IEEE bit patterns. The generic functions
`Model.roundAt`, `Model.ulpAt` and `Model.halfUlpAt` expose the rounder, the local spacing and the
half-ULP scale over `ℝ`, each taking the `FloatFormat` as its first argument. `Rounded format`
deliberately omits:

- NaN and positive or negative infinity
- signed zero and NaN payloads
- overflow to infinity
- IEEE exception flags

That makes it the convenient layer for forward-error analysis. A theorem about a linear layer can
compare the exact dot product with a sequence of rounded operations without splitting every line
into finite, infinite and NaN cases. When exceptional values matter, we move down to FloatLib's
executable binary32.

# Domain Hypotheses for Total Operations

`NF` and `Rounded format` use Lean's total real operations. Real division by zero, and square root
or logarithm outside their analytic domains, return Lean's conventional values instead of IEEE
exceptions, and the rounded-real format has no upper exponent bound that models overflow. These
choices keep algebraic definitions total, but they don't make invalid-domain calculations faithful
IEEE executions.

An IEEE correspondence theorem therefore states finiteness, nonzero-denominator, domain and
no-overflow hypotheses where it needs them. At the bit level, `ExecFloat.Binary.toRat?` returns
`none` for NaN and infinity. The projection `Model.toReal` maps those encodings to zero and is only
meaningful under a finiteness hypothesis. Interval work that includes infinities uses the
extended-real semantics instead.

The same applies to derivatives. A total real function returns a value even where the IEEE
operation would signal an exception, and its derivative theorem has to describe that chosen
function. An algebraic inverse or a guarded logarithm doesn't acquire the derivative of the
unguarded expression just because both are written with familiar notation. Domain hypotheses mark
where the ordinary analytic formula applies; outside that region, the declared extension or guard
determines the function to analyze.

# Exact Subtraction and Sterbenz's Lemma

Some floating-point operations are exact, and an error analysis gains a lot from knowing which.
Sterbenz's lemma says that if positive representable $`x` and $`y` are within a factor of two,

$$`\frac{y}{2}\leq x\leq 2y`,

then $`x-y` is representable in the same format. FloatLib proves the fixed-grid and
unbounded-exponent cases first and then extends the argument to the gradual-underflow `FLT`
format. The extension matters near zero: a proof only about normal values would miss subtraction
across the normal/subnormal boundary.

`Model.roundAt_sub_eq_of_sterbenz fmt` applies to the rounded-real grid of any format.
`Model.toReal_sub_eq_of_sterbenz` is the executable version for an IEEE format: bit patterns with
positive values are decoded, shown representable on the format's grid, passed through the
rounded-real theorem and related back to executable subtraction. It derives finiteness of the
result from the operand hypotheses.

Restating the executable theorem for binary32 shows what it costs to use. Its hypotheses are
positivity and the factor-of-two bounds; a positive value is already finite, so no finiteness
hypothesis is needed. The proof unfolds the executable subtraction to its model operation, then
FloatLib's Sterbenz theorem supplies the exact real equality, and `rfl` checks that the binary32
descriptor is an IEEE format:

```lean (name := sterbenzProof)
open FloatLib.Floats.Formats.BinaryInterchange in
example (x y : ExecFloat.Binary 8 23)
    (hxpos : 0 < Model.toReal (ExecFloat.Binary.toModel x))
    (hypos : 0 < Model.toReal (ExecFloat.Binary.toModel y))
    (hxy : Model.toReal (ExecFloat.Binary.toModel x) ≤
      2 * Model.toReal (ExecFloat.Binary.toModel y))
    (hyx : Model.toReal (ExecFloat.Binary.toModel y) ≤
      2 * Model.toReal (ExecFloat.Binary.toModel x)) :
    Model.toReal (ExecFloat.Binary.toModel (x - y)) =
      Model.toReal (ExecFloat.Binary.toModel x) -
      Model.toReal (ExecFloat.Binary.toModel y) := by
  have hsub : ExecFloat.Binary.toModel (x - y) =
      Model.sub (ExecFloat.Binary.toModel x)
        (ExecFloat.Binary.toModel y) := by
    change ExecFloat.Binary.toModel (ExecFloat.sub x y) = _
    rw [ExecFloat.Proof.sub_eq_spec,
      Model.Proof.sub_eq_spec]
    exact ExecFloat.Binary.toModel_ofModel
      (Model.Spec.sub (ExecFloat.Binary.toModel x)
        (ExecFloat.Binary.toModel y))
  rw [hsub]
  exact Model.toReal_sub_eq_of_sterbenz
    (by rfl) hxpos hypos hxy hyx
```

Running the subtraction $`3-2`, with `two` from the nonassociativity example, shows the inexact
flag staying clear:

```lean
def three : ChapterBinary32 :=
  ExecFloat.Binary.ofBits32 0x40400000
```
```lean (name := sterbenzEval)
#eval
  let result := ExecFloat.Binary.sub three two
    (status := true)
  (ExecFloat.Binary.toBits32 result.value, result.status)
```
```leanOutput sterbenzEval (whitespace := lax)
(1065353216, {})
```

Absorption has a contract of the same shape. It turns the decided equality of two configured
values into a statement about `Model.roundAt FloatFormat.binary32` over the reals, which is the
form an error analysis needs:

```lean (name := absorptionProof)
example {a b : ExecFloat.Binary 8 23}
    (hfin : ExecFloat.Binary.isFinite (a + b) = true)
    (habs : decide (a + b = a) = true) :
    Model.roundAt FloatFormat.binary32
      (Model.toReal (ExecFloat.Binary.toModel a) +
        Model.toReal (ExecFloat.Binary.toModel b)) =
      Model.toReal (ExecFloat.Binary.toModel a) :=
  (IEEE754.roundAt_add_eq_left_of_isAddAbsorbed
    hfin habs :)
```

A finite executable sum already forces finite operands, so the contract needs no separate
finiteness hypotheses for them. At $`1 + 2^{-149}` both hypotheses are decided, which gives
`IEEE754.roundAt_one_add_min_subnormal`.

FloatLib's `Formats.BinaryInterchange.Analysis.Sterbenz` supplies both the rounded-real and the
executable Sterbenz theorems, using FloatLib's subtraction specification and codec round trip
directly. The absorption contract and the other links used here come from TorchLean's
{src "TorchLean/Verify/Floats/IEEE754.lean"}[finite arithmetic bridge]. In each case the generic
result supplies the rounding argument, instantiating it at `ExecFloat.Binary 8 23` fixes the
format, and the executable bridge connects the decoded bit patterns to that argument.

Sterbenz's conclusion concerns the represented operands. Their subtraction is exact even when the
operands came from inaccurate earlier computations, and a contribution lost earlier stays lost.
Inside an error analysis, the lemma removes one rounding term when its hypotheses hold and leaves
the operands' existing errors in place. Neither theorem permits reassociating the surrounding
computation.

# Interval Bounds on Real Expressions

Sometimes a formula needs a bound before its floating-point implementation is chosen. FloatLib's
`interval` tactic proves inequalities over boxes of reals. Here a coordinate between one and two
is raised to a real power:

```lean
example (x y : ℝ)
    (hx : x ∈ Set.Icc 1 2)
    (hy : y ∈ Set.Icc (-2) 2) :
    x ^ y < 5 := by
  interval (depth := 0)
```

The inequality holds for every pair in those ranges, not just sampled inputs, and the same proof
applies to tensor coordinates once their bounds are known. Real powers require a strictly positive
base interval. FloatLib also provides `Real.logb` and inverse hyperbolic enclosures, each with its
own domain checks.

To support another named function, `@[interval_extension]` registers an executable enclosure with
its containment proof, and the tactic evaluates that enclosure again when it subdivides an input
box. TorchLean uses this upstream API and doesn't keep a second registry. These proofs are about
real expressions, so relating them to a rounded tensor computation still needs arithmetic and
native-backend contracts.

# Reductions and Accumulation Order

Pointwise tensor operations lift the scalar semantics coordinate by coordinate, so a tensor
theorem over `NF` inherits the declared rounding at each scalar operation. Reductions add a choice
of order. A left fold, a balanced tree, a warp reduction, atomic accumulation and a library matrix
multiplication may all use binary32 addition and still disagree. Contraction raises the same issue
for $`ab+c`: a fused multiply-add rounds once, while separate multiplication and addition round
twice. TorchLean's kernel capsule records a reduction order but has no fields for contraction,
rounding mode or subnormal handling, so an analysis that depends on those choices must state them
in its arithmetic assumptions.

PyTorch also dispatches among numerical policies {Informal.citep pytorch2019}[]. `torch.sum` over
a CUDA tensor need not use the reduction tree of the CPU kernel, `torch.matmul` may or may not
contract with a fused multiply-add depending on the dispatched backend, and
`torch.backends.cuda.matmul.allow_tf32` changes the precision of the multiply without changing the
program text. The nonassociativity example shows why these choices change a numerical claim. In
TorchLean, a certificate for a fixed left fold requires the capsule to declare that order, and an
implementation-defined reduction doesn't supply it.

FloatLib also offers exact accumulation with one final rounding, `ExecFloat.Binary.sum` and
`ExecFloat.Binary.dot`. Their semantics differ from a tree that rounds at every addition or
multiply-add: in the nonassociativity example, exact accumulation keeps the unit contribution to
the end, while a rounded tree may already have lost it. An exact-accumulation theorem therefore
can't replace the local rounding premises of TorchLean's reduction-tree statements on the
corresponding tensor and backend paths.

`TorchLean.Verify.Floats.IEEE754.Reductions` evaluates FloatLib `ReductionTree` schedules with
the executable operations of a configured IEEE format. Its `IEEE754.evalSum_enclosure_depth` rests
on FloatLib's `Model.ReductionTree.abs_toReal_eval_sub_sum_le_depth`, a bound in the depth of the
tree, and `IEEE754.SumResult.enclosure` weakens it to the number of additions. The FloatLib theorem
applies `abs_eval_sub_exact_le_depth`, whose premise is local to the tree: each rounded addition
$`x+y` errs by at most $`u(|x|+|y|)`. Finite evaluation at every leaf and internal node supplies
that premise with the format's unit roundoff, $`2^{-24}` for binary32, subnormal sums included.
No relative bound on rounding arbitrary reals is assumed; binary32 has none with $`u=2^{-24}`,
because subnormal results need an absolute error term. A dot product is the same schedule with
the leaf map `IEEE754.mulLeaf`, the executable product of an operand pair, so its enclosure bounds
the accumulation error relative to the exact sum of the already-rounded products.
`IEEE754.SumResult.enclosure_of_leaf` adds the product errors, given as hypotheses on the leaves.

The schedules themselves are data. `TorchLean.Tensor.Reduce.Schedule` writes down common orders
(`ReductionSchedule.chain`, `pairwise`, strided lanes and their compositions) and proves which
counts they cover and how deep their trees are. Next to it, `TorchLean.Tensor.Reduce.FusedDot`
bounds dot products computed with fused multiply-add, in any order in which no step combines two
products still to be formed, and `TorchLean.Tensor.Reduce.WideSum` bounds dot products
accumulated in a wider format, in any order of the additions.

A native kernel often doesn't document its order, and `TorchLean.Verify.Reveal` recovers it from
the kernel's outputs. It uses the absorption seen in the nonassociativity example: put a large
value $`M` at one entry, $`-M` at another and units everywhere else. Units added to $`\pm M` are
absorbed, the two large values cancel where they meet, and the output counts the units added after
that, which identifies the smallest subtree holding both entries. These meets determine the tree.
This is the method of FPRev by [Xie, Gao, Wang and Xue](https://arxiv.org/abs/2411.00442), and
`#reveal_order k at 1-64 matches o` (or the `torchlean reveal_order` executable, for kernels behind
the LibTorch bridge) fails unless the revealed tree at each count is that of the order `o`. What
it checks is a record of a run, not a theorem. For a fold written in Lean, `reveal_fold` proves the
reconstructed tree in FloatLib's model of the format. For a native kernel, the record describes
the probed runs at those counts.

# Quantization

Affine quantization uses the same generic rounding layer. A `RealAffineQuantizer` has a positive
scale $`s`, a zero point $`z` and integer code bounds. Encoding divides by the scale, rounds to an
integer, shifts by the zero point and clamps to the bounds, and decoding reverses the shift and
scale:

$$`q(x)=\operatorname{clamp}
  \left(\operatorname{round}\left(\frac{x}{s}\right)+z\right)`,

$$`\widehat{x}(q)=s(q-z)`.

Here $`q(x)` is the stored integer code and $`\widehat{x}(q)` its reconstructed real value.
Outside the code range, the distance to the nearest grid point doesn't bound the error, so the
reconstruction-error theorem needs a no-saturation hypothesis. A zero point shifts the code grid
but doesn't remove that check.

The scalar definition and its theorems live in FloatLib. `Tensor.map` applies the same equations at
every coordinate of a shape-indexed tensor, and the facts next to `Tensor.forall_map` carry the
scalar theorems to every coordinate. Together they prove the code range, monotonicity and in-range
round trips of codes. The half-step reconstruction bound additionally needs nearest rounding and
inactive saturation. None of these theorems depends on how the runtime stores codes, so packed
int8 or int4 storage doesn't change them.

# Mixed Precision

Mixed precision is a runtime feature of CUDA execution through LibTorch. A session selects it with
`Session.Config.mixed`, and a training run with `Trainer.RunConfig.mixed` (the `--mixed` flag).
The run's own format stays the master format of the parameters, the optimizer state, the sum of
the samples' gradients and the update, and every tape operation of a sample computes in the
narrower compute format. Each parameter is rounded once from the master format to the compute
format when a sample is recorded. Inputs, constants, random tensors and the backward seed are
uploaded in the compute format. The sample's parameter gradients are converted exactly to the
master format before they're added, and the optimizer updates in the master format. Losses,
predictions and BatchNorm statistics are converted to the master format when they're read back.

The compute format must be narrower than the master format: binary16 or bfloat16 under a binary32
or binary64 master, or binary32 under binary64. Mixed precision needs CUDA, native arithmetic and
eager execution, and a 16-bit compute format excludes the reproducible matrix product.
`Session.Config.lossScale` adds static loss scaling: the seed is multiplied by the scale and the
gradients are divided by it after the conversion. A power of two keeps both steps exact only when
both results are representable, since a scaled gradient can overflow or an unscaled one underflow,
and a static scale detects neither. None of the rounding theorems in this chapter models a
mixed-precision tape. They apply to a computation whose every operation is in one declared format.

# Lean `Float32` and Native Arithmetic

Lean gives core `Float32` operations a kernel-visible semantics through `Float32.Model`. The model
defines bit conversion, classification, comparison, addition, subtraction, multiplication,
division, negation, absolute value and square root. Compiled programs may replace these logical
definitions with native instructions through `@[extern]`, and native conformance is recorded
separately for each runtime provider.

`Float32.Model` stores a `UInt32` together with a proof that every NaN uses Lean's canonical
encoding. Its arithmetic, comparisons and classification unpack the value, compute in Lean's
`UnpackedFloat` model and repack. Transcendental functions such as `sin`, `exp` and `log` remain
opaque and need separate contracts. FloatLib binary32, by contrast, accepts every raw bit pattern,
keeps NaN payloads deterministically, reports IEEE exception status, and connects finite executions
to the rounded-real and interval developments. A comparison that can produce NaN has to account
for Lean's single canonical NaN.

FloatLib connects its configured arithmetic to Lean's model through native adapters. Importing a
native value and exporting it again recovers the same logical value:

```lean (name := nativeRoundTripProof)
example (a : Float32) :
    ExecFloat.Binary.toFloat32
      (ExecFloat.Binary.ofFloat32 a :
        ChapterBinary32) = a :=
  ExecFloat.Binary.toFloat32_ofFloat32 a
```

The theorem ranges over every native value: finite numbers, both signed zeros, infinities and
Lean's canonical NaN. In the other direction, a configured word may carry a NaN payload that Lean
doesn't retain, so export followed by import canonicalizes that NaN and leaves finite bits and
zero signs unchanged.

Addition has a smaller domain than the round trip. Both operands must be finite:

```lean (name := nativeFiniteAddProof)
example (a b : Float32)
    (ha : a.isFinite = true) (hb : b.isFinite = true) :
    (ExecFloat.Binary.ofFloat32 (a + b) : ChapterBinary32) =
      ExecFloat.Binary.ofFloat32 a +
        ExecFloat.Binary.ofFloat32 b :=
  ExecFloat.Binary.ofFloat32_add_of_isFinite a b ha hb
```

The finite inputs include signed zeros and subnormals, and the result has no finiteness premise:
cancellation, rounding, underflow and overflow to infinity are all covered.
`ExecFloat.Binary.ofFloat32_sub_of_isFinite` is the corresponding subtraction theorem. Neither
states agreement for an addition or subtraction with a NaN or infinite input.

Square root covers every configured binary32 word, with native export on both sides:

```lean (name := nativeSqrtProof)
example (x : ExecFloat.Binary 8 23) :
    ExecFloat.Binary.toFloat32 (ExecFloat.sqrt x) =
      (ExecFloat.Binary.toFloat32 x).sqrt :=
  ExecFloat.Binary.toFloat32_sqrt x
```

Negative inputs, signed zeros, infinities and NaNs are included. Export selects Lean's canonical
NaN, so the equality doesn't preserve arbitrary NaN payloads; canonicalization is a change of
representation, not a second rounding of finite results. FloatLib exposes the same round-trip,
finite add/sub and square-root interfaces for binary64 through `ofFloat` and `toFloat`.

The absorption example from above runs the same way in native `Float32`:

```lean
def hostOne : Float32 := 1.0

def hostTiny : Float32 := 1.0 / 33554432.0  -- 2^-25
```
```lean (name := hostAdd)
#eval hostOne + hostTiny
```
```leanOutput hostAdd
1.000000
```
```lean (name := hostAddBits)
#eval (hostOne + hostTiny).toBits
```
```leanOutput hostAddBits
1065353216
```

and `ExecFloat.Binary.ofFloat32` imports the result as a configured value with the same word:

```lean (name := hostBridge)
#eval ExecFloat.Binary.toBits32
  (ExecFloat.Binary.ofFloat32 (hostOne + hostTiny))
```
```leanOutput hostBridge
1065353216
```

Exceptional values have logical native encodings too. Division by zero gives an infinity, which
the finiteness check and the word both show:

```lean (name := hostInf)
#eval Float32.isFinite (hostOne / 0)
```
```leanOutput hostInf
false
```
```lean (name := hostInfBits)
#eval (hostOne / 0).toBits
```
```leanOutput hostInfBits
2139095040
```

The connection between native and configured arithmetic has two parts:

```
Float32 operation
  = Float32.Model operation

Float32.Model operation
  = configured FloatLib operation, through its model conversion
                                             -- operation-specific theorem and hypotheses
```

Lean defines the first equality. FloatLib proves operation-specific forms of the second, between
pure Lean algorithms. Its square-root theorem handles NaNs through canonicalization, while its
native addition and subtraction theorems require finite inputs. A theorem refining configured
division to `Model.div` has a different scope: it doesn't identify arbitrary native `Float32`
division with that operation.

Integer conversion has its own policy. FloatLib's constructor proofs round arbitrary `Nat` and
`Int` inputs without first converting them through a narrower native format. In the other
direction, native signed-integer casts truncate toward zero and then saturate to the target range,
with NaN mapped to zero and infinities to the corresponding endpoint. Checked scalar conversion
can report exceptional or out-of-range inputs instead, and agreement with it needs its range
hypotheses. None of these logical cast theorems asserts hardware exception flags.

Real decoding forgets some of what the bit level observes. Both signed zeros denote the real
number zero, and a NaN has no real value. A real-valued equality therefore can't establish
equality of zero signs or NaN payloads, which is why the host example prints both the value and
its bits, and why canonicalization at export matters exactly when raw NaN encodings would
otherwise distinguish the two sides. For the same reason, the finiteness hypothesis comes before
any real bridge. The total fallback of a decoding function makes it convenient to state
expressions over all bit patterns, but the fallback isn't a real interpretation of infinity or NaN.

The claims established so far, side by side:

:::table +header
*
  * Claim
  * Current status
*
  * A Lean `Float32` core operation denotes its `Float32.Model` operation.
  * Defined by Lean.
*
  * Importing and exporting a native `Float32` recovers it.
  * Proved for every native logical value.
*
  * Native and configured addition/subtraction agree.
  * Proved for finite operands (the result may overflow).
*
  * Configured square root commutes with native export.
  * Proved for every input word, with NaNs canonicalized at export.
*
  * Configured division refines its software model.
  * Proved for all configured operands and the selected rounding mode.
*
  * Native CPU, CUDA, or library code computes the logical result.
  * A provider-specific backend contract, checked separately.
:::

To transfer an error, interval or reduction result to a native logical expression, choose the
matching operation theorem and discharge its hypotheses. Runtime execution separately relies on
the contract of its selected provider.

# Addition Across Numerical Models

The addition `unit + quarterUlpAtOne` has four interpretations. The ideal real expression is

$$`z = 1 + 2^{-25}`,

and nothing is lost in $`\mathbb R`. Rounding theory gives $`\operatorname{round}_{32}(z)=1` from
the binary32 format and nearest-even rounding. Adding `Rounded .binary32` operands applies that
same `Model.roundAt FloatFormat.binary32` policy to the exact sum. FloatLib's executable addition
runs the bit-level algorithm and returns `0x3f800000`. The bridge theorem connects the last two:

$$`\operatorname{toReal}
    (\operatorname{add}(a,b))
  = \operatorname{round}_{32}
    (\operatorname{toReal}(a)+\operatorname{toReal}(b))`,

under its finite-path and result hypotheses, and the absorption theorem above states that when a
finite executable sum equals its left operand, the corresponding
`Model.roundAt FloatFormat.binary32` addition leaves that operand unchanged. The representations
line up as follows:

```
exact real expression
  -> generic format and rounding theorem
  -> Rounded .binary32 finite specialization
  -> FloatLib configured bit-level operation
  <-> Lean Float32.Model
  -> Lean CPU runtime or LibTorch CUDA execution
```

The mathematical layers and both bit-level models are Lean definitions. The last arrow is supplied
by a native backend contract and its validation evidence.

# Native Backend Contracts

Lean `Float32`, C and CUDA `float`, cuBLAS reductions and LibTorch tensors can all appear in one
execution path. FloatLib connects Lean's logical native models to configured software arithmetic
through operation-specific bridge theorems, and TorchLean's runtime contracts separately connect
provider results to configured binary32 error bounds. Native instructions require provider
evidence. A native provider's kernel capsule records:

- the registered operator (attributes included) and its device
- its provider, trust level and backward mode
- shape and layout requirements
- its reduction policy
- the evidence attached to each shape, layout, value and VJP contract

The capsule makes the reduction policy available to graph-level error analysis. Its
`Contract.Evidence` type records a shared definition, a runtime guard, a test suite, a trusted
boundary or `notApplicable`; it has no theorem constructor. The `Float32.Model` bridge concerns
Lean's logical arithmetic model, and it doesn't become a proof about a native provider because a
capsule names that provider.

A backend policy states which numerical choices an execution claims to make. Evidence about
primitive addition doesn't settle whether a dot product used separate multiplication and addition
or a fused multiply-add, because the two round at different points, and a fixed left fold and a
tree reduction call the same addition primitive in different orders. An application must connect
the selected policy to the expression its theorem covers. An evidence record keeps that
information, but constructing the record doesn't prove that the provider follows it on every
execution.

# Guarantees and Limitations

Each numerical model answers a different question, and the right one is the smallest model that
states the claim accurately:

:::table +header
*
  * To find out
  * Representation
*
  * Which values lie on a radix/precision grid
  * `FloatRep` formats
*
  * How a declared format rounds exact real arithmetic
  * `NF`
*
  * The binary32-precision rounded-real error
  * `Rounded .binary32`
*
  * Which bits and IEEE exceptional cases result
  * `ExecFloat.Binary` with the chosen format
*
  * What a Lean `Float32` core operation means in the logic
  * `Float32.Model`
*
  * Whether an interval encloses an operation
  * FloatLib directed operations or proved interval rounders
*
  * What CPU, CUDA, or LibTorch executed
  * runtime result plus an explicit bridge or boundary
:::

The table also helps when a numerical argument gets stuck. A theorem cluttered with NaN cases
while the algorithm assumes a finite path belongs one level up, in `Rounded .binary32`. A proof
that needs the sign of zero or an exception flag belongs in the configured bit-level operations.
When two GPU runs disagree, the reduction and contraction policy is the first thing to inspect,
before the real-valued model.

The proofs cover Lean definitions. Configured arithmetic, `Float32.Model`, the rounded-real models
and their bridges are proved for all inputs within each theorem's hypotheses. Native CPU and GPU
execution, cuBLAS and LibTorch kernels, the runtime compilers and the hardware are covered by
backend contracts and tests, not by these theorems.

To follow a calculation into the source, start with the operation it uses:

* `FloatLib.Floats.Formats.BinaryInterchange.Configured` defines executable formats, values,
  and rounding.
* `FloatLib.Floats.Formats.Flocq` contains the generic format, rounding, and error theory. Its
  `Calculation.Round` and `Calculation.Operations` modules supply the rounding calculations.
* `FloatLib.Floats.Formats.IEEE754` connects configured operations to Lean's native logical models.
* `FloatLib.Numerics.Enclosure.Interval.Runtime` supplies format-independent outward interval
  arithmetic, with containment proofs in `Interval.Proof` and real bounds in `Interval.Real`.
  `ExecFloat.Binary.Interval` adds configured binary operations for arbitrary formats, storage
  plans, and codecs. Decimal and posit endpoints use the corresponding `OutwardRounding` adapters.

TorchLean's numerical graph certificates use `FloatLib.Numerics.Interval (ExecFloat.Binary 8 23)`
directly, and their endpoint contract remains binary32. Choosing another format for a scalar
interval doesn't by itself supply a graph certificate for that format.

The tensor arguments live in TorchLean. `TorchLean.Verify.Floats.Rounded` selects the
gradual-underflow grid of a binary format. The `NF` bounds carry rounding errors through tensor
operations on any such grid, binary32's included, up to whole networks in
`TorchLean.Verify.RuntimeApprox.NF.MLP` and `TorchLean.Verify.RuntimeApprox.NF.CROWN`. The
reduction-tree modules account for accumulation order, and `Tensor.map` applies FloatLib's
real-scale or rational quantizer at every coordinate.

# References

- Lean FRO,
  [`Float32.Model` source
  ](https://github.com/leanprover/lean4/blob/v4.36.0/src/Init/Data/Float/Model/Float32.lean).
- The Lean Language Reference,
  [Floating-Point
  Numbers](https://lean-lang.org/doc/reference/latest/Basic-Types/Floating-Point-Numbers/).
- [Flocq in a Nutshell](https://flocq.gitlabpages.inria.fr/theos.html), an overview of formats,
  rounding, ULP results, double rounding, and effective operators.
- IEEE Computer Society,
  [IEEE Standard for Floating-Point Arithmetic,
  IEEE 754-2019](https://doi.org/10.1109/IEEESTD.2019.8766229).
- Jean-Michel Muller et al.,
  [*Handbook of Floating-Point Arithmetic*](https://doi.org/10.1007/978-3-319-76526-6),
  second edition.
- Nicholas J. Higham,
  [*Accuracy and Stability of Numerical Algorithms*](https://doi.org/10.1137/1.9780898718027),
  second edition.
- Pat H. Sterbenz, *Floating-Point Computation*, Prentice-Hall, 1974.
