/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.CROWNQuery

/-!
# Proving an MLP keeps its predicted class

We build a two-layer ReLU network with one input and two output scores. Its hidden values are
`relu(x)` and `relu(-x)`, and its scores are `1 + relu(x)` and `relu(-x)`.

We use CROWN to prove that the first score exceeds the second by at least `3/4` whenever
`|x| ≤ 1/4`. Both ReLUs change branch inside this interval. The theorem covers every real input
in the interval, which no finite set of sampled inputs can do.

The weights are defined once. `network.layers` holds the layers and `network.slopes` the slopes,
and `network.layers.model.functionalCall network.layers.params` checks and runs those layers with
the input's scalar type. For example, in the editor:

```lean
-- scores: 1.25 and 0
#eval network.layers.model.functionalCall network.layers.params
  ([0.25] : Tensor Float [1])
-- scores: 1 and 1/4
open scoped TorchLean.RationalAlgebraic in
#eval network.layers.model.functionalCall network.layers.params
  ([-1 / 4] : Tensor ℚ [1])
```

The theorem below is about the model's meaning, `forwardState` under the pure interpreter, which
those calls return.

`query` uses the same network to compute rational bounds. `CROWNQuery.check_sound` turns a
successful check into the requested inequality over real numbers.
`Monotonicity.Certificate.realTensor_forwardState` proves that exact rational execution agrees
with that real model. Bounding floating-point execution also needs rounding error bounds.
-/

@[expose] public section

namespace TorchLeanExamples.Verification.RobustMLP
open TorchLean

open Certificate.CROWNQuery
open CROWN.Graph (encloses_iff_getScalar)

/-- A `1 → 2 → 2` MLP: linear layer, ReLU, then linear layer. -/
def network : Network 1 2 where
  layers := .comp (.linear { weight := [[1], [-1]], bias := [0, 0] })
    (.comp (.relu [2]) (.linear { weight := [[1, 0], [0, 1]], bias := [1, 0] }))
  -- The zeros are CROWN's lower-bound slopes, and the forward pass is a plain ReLU.
  slopes := .comp (.linear ()) (.comp (.relu [0, 0]) (.linear ()))

/-- Require `score₁ - score₀ + 3/4 ≤ 0` throughout the input interval `[-1/4, 1/4]`. -/
def query : Certificate.CROWNQuery 1 2 where
  network := network
  input := { lo := [-1 / 4], hi := [1 / 4] }
  output := {
    numConstraints := 1
    rows := {
      weight := Tensor.ofCoordFn fun (_, j, _) => if j = 0 then -1 else 1
      bias := Tensor.full [1] (3 / 4) }
    strict := false }

/-- Every input within `1/4` of zero keeps class zero ahead by a margin of at least `3/4`. -/
theorem robust (x : Tensor ℝ [1]) (hx : |x.getScalar 0| ≤ 1 / 4) :
    (3 : ℝ) / 4 ≤
    (network.layers.model.forwardState (m := Id) .eval network.layers.params x).getScalar 0 -
      (network.layers.model.forwardState (m := Id) .eval network.layers.params x).getScalar 1 := by
  -- Lean checks CROWN's rational computation, then applies its general soundness theorem.
  have h := query.check_sound (by decide +kernel) x ((encloses_iff_getScalar (x := x)).mpr (by
    intro i
    fin_cases i
    simpa [query, neg_div] using (abs_le.mp hx))) ⟨0, by decide⟩
  -- Unpack the query's affine inequality into the two output scores.
  have hmargin :
      -(network.layers.model.forwardState (m := Id) .eval network.layers.params x).getScalar 0 +
      (network.layers.model.forwardState (m := Id) .eval network.layers.params x).getScalar 1 +
        (3 : ℝ) / 4 ≤ 0 := by
    erw [Tensor.add_def] at h
    simpa [query, Tensor.getScalar_contract_matvec_eq_sum,
      Fin.sum_univ_two] using h
  linarith

end TorchLeanExamples.Verification.RobustMLP
