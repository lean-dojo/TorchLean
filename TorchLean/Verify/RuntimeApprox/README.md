# `TorchLean/Verify/RuntimeApprox`

We bound the forward and backward error of a runtime computation relative to its real-valued
specification. The theorems depend on local assumptions and tolerances. They cover `NF`, which
rounds after every primitive, and, through FloatLib's `roundoff` analysis, the operators of
TorchLean in a configured binary format, in native `Float32` and in the rounded reals `Rounded
.binary32`.

## Using `roundoff` on your own function

Write the function once over any scalar `α`, with the operations it uses, as TorchLean's
operators are written. A `roundoff mixed theorem` then states its bound at a configured binary
value: `roundoff` reads the code and proves the bound for every IEEE format at once.
`#roundoff_check` evaluates that theorem at concrete inputs:

```lean
import TorchLean.Tensor.Literal
import TorchLean.Verify.RuntimeApprox.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open TorchLean

namespace MyModel

/-- The squared distance between two tensors of one shape. -/
def sqDist {α : Type} [Storage α] [Add α] [Sub α] [Mul α] [Zero α] {s : Shape}
    (x y : Tensor α s) : α :=
  Tensor.sum (Tensor.square (x - y))

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

roundoff mixed theorem sqDist_mixedError :=
  fun [Storage Value] {s : Shape} (x y : Tensor Value s) (hformat : format.isIEEE = true) =>
    ExecFloat.Binary.toReal (sqDist x y)

#roundoff_check sqDist_mixedError (s := [3]) (x := ([0.1, 0.2, 0.3] : Tensor Binary32 [3]))
  (y := ([0.3, 0.1, 0.25] : Tensor Binary32 [3]))

end MyModel
```

The check prints:

```text
evaluated at 1 input
  computed value  5.2500010e-2
  reference       5.2500006e-2 (exact)
  error           3.874e-9
  bound           1.788e-8 (bound / error = 4.62)
  premises        1 hold, 0 do not, 1 not evaluated
  bound / |reference| = 3.41e-7: the bound fixes the sign of the result where the premises hold.
  This is a report at the inputs above, not a proof.
```

`#check @MyModel.sqDist_mixedError` shows the theorem, at every shape `s`. It has two premises: the
format is IEEE, and a condition on each step of the sum. That condition asks that both entries are
finite, that the magnitude of the difference of their decoded values is at most the largest finite
value, and that the square and the partial sum, each enlarged by its error bound, are at most the
largest finite value. Its conclusion is that the computed value is finite and within a mixed
relative and absolute error of the real sum of squares of the decoded inputs. The check decides the
first premise and does not evaluate the second, as it evaluates no condition on every step of a
loop. `roundoff theorem` states an absolute bound instead. A `roundoff` theorem bounds one function;
TorchLean does not compose such theorems into a bound of a whole model.

## An example on a library function

FloatLib's `#roundoff_check` evaluates a generated mixed bound at given inputs and prints the
computed value, the exact or enclosed reference and the bound:

```lean
import TorchLean.Verify.Coverage.Training
import FloatLib.Floats.Formats.BinaryInterchange.Transcendentals.CorrectlyRounded.Runtime
open FloatLib.Floats TorchLean.Roundoff

#roundoff_check RL.tdResidual.value_mixedError (value := (1.5 : Binary32))
  (reward := (0.1 : Binary32)) (gamma := (0.99 : Binary32)) (nextValue := (1.4141414 : Binary32))
  (done := false)
```

`RL.tdResidual` computes `r + γ V' - V`, which is ill-conditioned where `r + γ V'` is close to `V`.
Here it computes `0` against the residual `1.7360605e-8` of its inputs, within the bound
`1.729e-7`, which then does not fix the sign. At `r = 0.5`, `γ = 0.5`, `V' = 4` and the same `V` it
computes `1` with the bound `3.278e-7`. No order of the operations removes this; a result correct
to the rounding needs error-free transformations. A term of `RL.PolicyGradient.weightedExpm1x`
below half the least subnormal rounds to `0`: at `l = -110`, `s = 1/2`, `x = -109.5` and
`quarter = 1/8` the term is about `2.51e-49` and the bound `8.049e-46` is the underflow term, while
at `l = -10` and `x = -9.5` the bound is `1.207e-12` against a term of `6.75e-6`. A report covers
its inputs only; it is not a proof.

## Building and using it

`scripts/lake.sh build TorchLean.Verify` builds the theorems and the coverage modules. A proof
imports the module of the theorem it uses, such as `TorchLean.Verify.RuntimeApprox.NF.EndToEnd`
for the end-to-end `NF` bounds.

- `Tolerance.lean` and `ApproxTensor.lean`: tolerances and the scalar and tensor approximation
  predicates.
- `Graph/`: forward, tangent and reverse composition of local bounds over typed graphs, read on the
  autograd graphs and eager tapes that a program records.
- `NF/`: the `NF` operator bounds and their composition, and linear-layer, MLP and CROWN/IBP box
  bounds.
- `Roundoff.lean` and `Roundoff/`: the tensors of TorchLean in `roundoff`, its rules and
  `#roundoff_coverage`, which the modules under `TorchLean/Verify/Coverage/` run on every
  registered operator.
- `OnlineSoftmax.lean`, `TransformerBlock.lean`, `OptimizerContract.lean` and `RL/`: online
  softmax, the pre-normalization transformer block, optimizer steps and RL.

## Documentation

[docs/ROUNDOFF.md](../../../docs/ROUNDOFF.md) describes every file, the `roundoff` rules, the
coverage check and the analyses that fail, the two error models `NF` and `Roundoff`, and the
numerical certificates. [`docs/TRUST_BOUNDARIES.md`][trust] separates coverage registration from
proved bounds. The guide's page [Runtime Approximation][guide] works through the approximation
relations, and [Registered Operators][ops] lists the operators of the table with their bound
propagations.

[trust]: ../../../docs/TRUST_BOUNDARIES.md#lean-axioms-and-hidden-implementations
[guide]: https://lean-dojo.github.io/TorchLean/blueprint/Floating-Point-Arithmetic-and-Numerical-Analysis/Runtime-Approximation/
[ops]: https://lean-dojo.github.io/TorchLean/blueprint/Mathematical-Semantics-of-ML-Operators/Registered-Operators/
