# Uniform stability of 1D ridge regression

`RidgeRegression1D.lean` defines the closed-form fit of one-dimensional ridge regression over any
scalar `Context α` and proves a replace-one uniform stability bound for it over the reals. It also
relates the fit in a configured binary format to rounding after each operation, and evaluates it in
binary32 on a two-point dataset.

## An example

```lean
import TorchLeanExamples.DeepDives.Stability.RidgeRegression1D
open TorchLean.LearningTheory TorchLeanExamples.DeepDives.Stability.RidgeRegression1D

-- For `0 < lam`, replacing one of the `n + 1` bounded training examples changes the squared loss
-- of the fit at a bounded test example by at most `4 X² Y² (lam + X²)² / (lam³ (n + 1))`.
example {n : Nat} {X Y lam : ℝ} (hlam : 0 < lam) :
    UniformStableReplace (fun S => estimator (n := n) (X := X) (Y := Y) lam S) sqLoss
      (4 * X ^ 2 * Y ^ 2 * (lam + X ^ 2) ^ 2 / (lam ^ 3 * ((n + 1 : Nat) : ℝ))) :=
  uniformStableReplace_estimator hlam

#eval Sample.wHat
```

A `BoundedExample X Y` is a pair `(x, y)` with `|x| ≤ X` and `|y| ≤ Y`, and
`sqLoss w (x, y) = (w x - y)²`. For fixed `X`, `Y` and `lam` the bound falls like `1/N`. Its
`1/lam³` factor means it is not a uniform `O(1/(lam N))` estimate as `lam` goes to 0.

`Sample.wHat` fits the examples (1, 2) and (3, 4) in binary32 with `lam = 1`, and `#eval` prints
`1.1666666`. The sums 10 and 14 and the denominator 12 are exact in binary32, so `wHat` is the
real fit 14/12 = 7/6 rounded once.

## Building and using it

```bash
scripts/lake.sh build TorchLeanExamples.DeepDives.Stability.RidgeRegression1D
```

All the names below are in the namespace `TorchLeanExamples.DeepDives.Stability.RidgeRegression1D`.

- `fit lam S` is `sumXY S / (sumXX S + lam * N)` for a dataset `S` of `N = n + 1` pairs. The sums
  add `x * x` and `x * y` from left to right with `Fin.foldl`, and over `ℝ` `sumXX_eq_sum` and
  `sumXY_eq_sum` give the `Finset` sums.
- `estimator lam S` is `fit` over `ℝ` on the pairs of `S`. `estimator_eq` writes it as
  `(Σ xᵢ yᵢ) / (Σ xᵢ² + lam * N)`, for `0 < lam` the minimizer of `(1/N) Σ (w xᵢ - yᵢ)² + lam * w²`.
- `eval_fitExpr` shows that the expression `fitExpr` evaluates to the fit in any configured binary
  format. In an IEEE format, `toReal_fit` equates the real value of the fit with `fitEvalReal`,
  which evaluates `fitExpr` over the reals and rounds after each operation. Its hypothesis `hfin`
  asks that every intermediate result be finite and every divisor nonzero.
- `abs_toReal_fit_sub_fit_le` bounds the distance from the real value of the fit to `fit` over `ℝ`
  at the real values of `lam` and the data by `IEEE754.Expr.errorBound` of `fitExpr`. Besides
  `hfin`, it asks that every divisor exceed its error bound (`hdiv`) and that the count `n + 1`
  convert without rounding (`hN`).

## Documentation

The module docstring of `RidgeRegression1D.lean` outlines the proof and lists its references.
`UniformStableReplace` is defined in `TorchLean/NN/LearningTheory/Stability.lean`, and
[docs/FLOATS.md](../../../docs/FLOATS.md) describes the expression AST of
`TorchLean.Verify.Floats.IEEE754.Expressions`.
