# `TorchLean/Verify/Robustness`

Theorems that say what robustness certificates mean over `ℝ`. A Lipschitz bound turns an input
perturbation into an output perturbation, and a positive logit margin keeps the `argmax` class
under small enough perturbations. The robustness specifications they prove are in
`TorchLean/NN/Robustness.lean`.

## An example

A two-layer ReLU network keeps its class on an L2 ball when twice its Lipschitz constant times the
radius is below the logit margin:

```lean
import TorchLean.Verify.Robustness.LipschitzCertified
import TorchLean.Verify.Robustness.MLP
open TorchLean Robustness

example {d h n : ℕ} (l1 : Linear ℝ d h) (l2 : Linear ℝ h n) (x₀ : Tensor ℝ [d]) {ε m : ℝ}
    {c : Fin n} (hε : 0 ≤ ε) (hmargin : HasLogitMargin (MLP.forward l1 l2 x₀) c m)
    (hradius : 2 * ((‖l2.weight‖ * ‖l1.weight‖) * ε) < m) :
    IsCertifiedRobust (fun x => argmaxClassifier (MLP.forward l1 l2 x)) (‖·‖) x₀ ε :=
  IsCertifiedRobust.of_l2_lipschitz (by positivity) (MLP.forward_lipschitz l1 l2) hε hmargin
    hradius
```

The constant `‖l2.weight‖ * ‖l1.weight‖`, the product of the Frobenius norms, holds on every
input, so it is usually looser than a CROWN bound on a box.

## Building and using it

`scripts/lake.sh build TorchLean.Verify` builds the theorems. A proof imports the module it uses:

- `LipschitzCertified.lean`: the Lipschitz argument (`IsAdversariallyRobust.of_lipschitz`), the
  margin argument (`argmaxClassifier_eq_of_distance_le`) and certified robustness from both, with
  the bound `2 * (L * ε) < m` (`IsCertifiedRobust.of_lipschitz`, `of_l2_lipschitz`).
- `MLP.lean`: L2 Lipschitz bounds of linear layers and two-layer ReLU MLPs with the Frobenius norms
  of their weights (`Linear.dist_forward_le`, `MLP.forward_lipschitz`).

## Documentation

[docs/VERIFY.md](../../../docs/VERIFY.md) describes the verification layer, and the
[verification examples](../../../TorchLeanExamples/Verification/README.md) prove a margin for a
small ReLU network by a CROWN query. The robustness section of the guide's page
[Learning Theory][guide] works through these theorems.

- Hein and Andriushchenko, "Formal guarantees on the robustness of a classifier against
  adversarial manipulation," NeurIPS 2017.
- Wong and Kolter, "Provable defenses against adversarial examples via the convex outer
  adversarial polytope," ICML 2018.

[guide]: https://lean-dojo.github.io/TorchLean/blueprint/Mathematical-Foundations-of-Machine-Learning/Learning-Theory/
