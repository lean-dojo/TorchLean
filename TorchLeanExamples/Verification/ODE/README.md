# ODE corridor certificates

This directory checks corridor certificates for a scalar ODE `u' = f(t, u)`, following Tanaka and
Yatabe, *Learn and Verify* (arXiv:2601.19818). A corridor gives lower and upper functions around a
proposed solution, and `verify -- ode` tests the corridor inequalities in interval arithmetic.

## An example

From the repository root:

```bash
scripts/lake.sh exe verify -- ode --cert=TorchLeanExamples/Verification/ODE/sample_ode_cert.json
```

```text
[ODE] initial OK at t0=0.000000
[ODE] certificate accepted: every segment passed the check.
```

`sample_ode_cert.json` is the constant zero solution of `u′ = 0`, through a one-layer MLP. The
checker reads both corridor networks from PyTorch JSON weights and bounds them and their tangents
along `dt = 1`, read as time derivatives, with IBP on time boxes. It evaluates the right-hand side
on those boxes and subdivides time until every box passes or a depth or width limit stops it.

## Building and using it

- `AST.lean`: `Arith ι`, the interval syntax of right-hand sides and PINN residuals, and its one
  evaluator `Arith.eval` on endpoint pairs over `Context α`, given the operations of the language
  and a bound for each leaf; right-hand sides are `Expr`, `Arith` over `t` and `u`.
- `Parse.lean`: `Arith.parse`, the parser of every `Arith` language with one depth limit
  (`maxDepth`, the evaluator's) and one size limit, and the right-hand-side language `parseExpr`,
  with `t`, `u`, `pi`, division, `sin`, `cos`, `exp` and `log`.
- `ArithParse.lean`: the arithmetic parser of `Parse.lean` and the PINN residual parser, for any
  expression type that gives its constructors and identifiers.
- `ArithParseLanguage.lean`: four theorems about that parser: its fuel budget suffices, it reads
  the printed text of a well-formed tree back as the tree's value, every value it gives is the
  value of such a tree, and whitespace between tokens does not change its result.
- `TextCursor.lean`: `TextCursor`, its bounded scans, `parseNat` and `parseFloatBounds`, which
  `ArithParse.lean` reads tokens with.
- `Verify.lean`: the executable corridor checker behind `verify -- ode`.

The certificates:

- `sample_ode_cert.json`: the example above. It passes with its pinned IEEE arithmetic.
- `sin_cert.json`: the same zero function through a sine-activation network. It passes with
  `--arithmetic ieee`, while native outward rounding can't close the zero-slack initial bound.
- `logistic_trivial_cert.json`: the coarse corridor `0 ≤ u ≤ 1` for `u′ = u(1-u)`, starting at
  `0.1`. It passes with `--model=direct --arithmetic ieee`, while the native graph path can't
  close its zero-slack differential inequality.

`zero_mlp.json`, `one_mlp.json` and `zero_siren.json` encode the constant functions that the three
certificates use:

```bash
scripts/lake.sh exe verify -- ode --arithmetic ieee \
  --cert=TorchLeanExamples/Verification/ODE/sin_cert.json
scripts/lake.sh exe verify -- ode --model=direct --arithmetic ieee \
  --cert=TorchLeanExamples/Verification/ODE/logistic_trivial_cert.json
```

The verifier checks each segment as its own initial-value problem, from its `init` interval at
`t0`, and nothing requires a segment to start where the one before it ends. When a certificate
declares `settings.arithmetic`, the verifier uses that setting unless the command supplies
`--arithmetic`, and `--model` overrides `settings.modelBackend` the same way. The `ieee`
arithmetic runs the direct backend in binary32, with the weights cast from binary64, and
`--model=torchlean` needs `--arithmetic native`. These commands keep zero slack. Switching
arithmetic or backend changes the computation that judges the candidate, so cite that choice when
reporting the result. A rejection means these bounds didn't establish the required inequality, and
by itself it isn't a counterexample to the ODE claim.

Without `--cert`, the command takes one segment inline: `--rhs`, `--t0`, `--t1`, `--init`, and
`--lower` and `--upper` for the two weight files, with `--maxDepth` (18), `--minWidth` (1e-3),
`--slack` (0) and `--verbose`.

Each input box of the time partitioner is seeded from its endpoints, which avoids reconstructing
them from a rounded center and radius. A failed interval is split recursively until every piece
passes, the depth or width limit is reached, or no representable split point lies strictly inside
it, and the final diagnostic names the condition that stopped it. An initial-time failure concerns a
single point, so subdividing later time intervals can't repair it.

## What acceptance means

Over `ℝ`, the theorems of `TorchLean/Verify/ODE.lean` state what the corridor inequalities give: a
solution of the clamped ODE stays in the corridor and so solves the original ODE. They are
`local_solution_of_clamped` on `[0, T]`, its constant extension after `T`,
`extended_solution_of_clamped`, and `decoded_eq_of_continuousOn`, which proves that a decoded
binary trajectory continuous on an interval is constant there. These theorems assume a continuous
solution with the stated derivative and don't construct one or prove existence or uniqueness.
Sampled trajectories enter through real-valued interpolants.

Right-hand-side evaluation rounds outward: constants through their binary64 bounds, sums and
differences through `BoundOps`, products through `Interval.mul`, and the other functions through
`NonlinearBoundOps`. No theorem states that the evaluator encloses the exact-real expression. No
theorem connects the checker to the corridor theorems: that needs interval soundness, agreement
with the real corridor functions, and a theorem relating a tangent graph to a derivative. Training
and the other producers of the corridor networks are outside the proofs.

## Documentation

The module docstrings of `Verify.lean` and `TorchLean/Verify/ODE.lean` give the checking loop and
the theorems, which a Lean file reaches with `import TorchLean.Verify.ODE`.
[`docs/VERIFY.md`](../../../docs/VERIFY.md#safety-verdicts) places `ode` among the other verdicts,
and [`../README.md`](../README.md) lists the other verification examples.
