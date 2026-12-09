# Check that polynomial pieces meet at their endpoints

`spline-cert` checks a piecewise-polynomial certificate in exact rational arithmetic: the knots
increase, each piece covers its interval, and each piece takes the stated values at both ends.

## An example

From the repository root:

```bash
scripts/lake.sh exe verify -- spline-cert
```

```text
Piecewise polynomial certificate accepted by the exact rational check.
```

No Julia installation or trained model is needed. `piecewise_linear_cert.json` describes three
line segments through `(0,0)`, `(1,1)`, `(2,0)`, `(3,1)`. A piece stores coefficients in the local
coordinate `t = x - lo`: on `[1,2]`, coefficients `[1,-1]` mean `1 - t`.

## Building and using it

- `PiecewisePolyCert.lean`: the checker `checkJson`, for the format `piecewise_poly_v0`.
- `PiecewisePolyCLI.lean`: the `spline-cert` command.
- `Julia.lean`: runs `julia` from `PATH`, or the executable named by `TORCHLEAN_JULIA` when that
  variable is set.
- `fit_piecewise_linear.jl`: prints the same three pieces, using Julia Base alone.

`spline-cert PATH` checks another certificate. `--arithmetic=ieee` then replays the endpoint
equalities in binary32, where every rational in the certificate must be exactly a finite binary32
value, and on success prints `binary32 check passed: exact representability and endpoint
equalities.` The replay evaluates each piece in Horner order, so its verdict says nothing about a
producer that evaluates in another order or with fused operations. `spline-cert --regen` runs
`fit_piecewise_linear.jl`, or the script of `--script=PATH`, and checks the JSON it prints.

## What acceptance means

The checker verifies increasing knots, one piece per interval with matching ends, `degree + 1`
coefficients per piece, and exact agreement at both ends of every piece. Rational numbers are JSON
strings such as `"1/2"`, so these checks do not use a floating-point tolerance. A changed endpoint
or coefficient that breaks an equality is rejected.

A pass shows that the represented pieces and endpoints are consistent. It does not bound the
interior of a higher-degree polynomial or show that the spline approximates a neural network.

## Documentation

The module docstring of `PiecewisePolyCert.lean` lists the checks.
[`docs/VERIFY.md`](../../../docs/VERIFY.md#safety-verdicts) places `spline-cert` among the other
verdicts, and [`../README.md`](../README.md) lists the other verification examples.
