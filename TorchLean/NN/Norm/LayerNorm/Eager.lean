/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Norm.LayerNorm.FDeriv
public import TorchLean.NN.Tape.Apply.Correctness
public import TorchLean.Tensor.Op.Table.Normalization

/-!
# The eager LayerNorm rule

The eager tape records LayerNorm with `Tape.apply` of `Op.layerNorm`: it checks the shapes of the
input, scale, and bias, then saves those tensors and the frozen epsilon in one node. Its
contributions call `TorchLean.LayerNorm.backward` through the arm and send each cotangent to the
corresponding parent id, in the arm's order.

The theorems here inspect that recorded node. The forward value is the `Tensor.layerNorm` output,
and its contributions at a correctly shaped cotangent are the blocks of the adjoint of the Fréchet
derivative for the parents that need a gradient. The input-read hypotheses describe
successful dynamic shape checks. Both theorems follow from the theorems on `Tape.apply` for every
registered operator (`Tape.exists_apply_eq_ok`, `Tape.apply_value`, `Tape.apply_node` and
`Tape.apply_backward_eq_filter`) at the rule `Op.rule?_layerNorm_matrix`. The backward one also
uses the derivative identity `LayerNorm.adjoint_fderiv_eq_backward`, proved from the LayerNorm
formula over the reals.

Parent ids may coincide, and the node then sends one contribution per argument that needs a
gradient. The tape traversal sums the contributions that reach a shared parent. The theorems
concern the eager tape over `ℝ`, whose tensor arithmetic is exact real arithmetic.
-/

@[expose] public section

namespace TorchLean.LayerNorm

noncomputable section

variable {m n : Nat}

/-- When the input, scale and bias reads succeed, the parents of the LayerNorm node read as those
tensors and the frozen epsilon. -/
private theorem read_eq_ok (t : Tape (SomeTensor ℝ)) (xId gammaId betaId : Nat)
    (x : Tensor ℝ [m, n]) (gamma beta : Tensor ℝ [n]) (ε : ℝ)
    (hx : Tape.requireValue t xId = .ok x)
    (hgamma : Tape.requireValue t gammaId = .ok gamma)
    (hbeta : Tape.requireValue t betaId = .ok beta) :
    Tape.Args.read t [.value [m, n], .value [n], .value [n], .frozen []]
        (xId, gammaId, betaId, Tensor.scalar ε, ()) =
      .ok (x, gamma, beta, Tensor.scalar ε, ()) := by
  simp only [Tape.Args.read, List.TProd.mapM, Tape.Arg.read, hx, hgamma, hbeta, bind,
    Except.bind, pure, Except.pure, Tensor.detach_real]

/-- When the input, scale, and bias reads succeed, recording LayerNorm with `Tape.apply` stores
`Tensor.layerNorm` over the last axis of the tensors read, with the frozen epsilon, at the
returned node id. -/
theorem eager_value_eq_layerNorm (t : Tape (SomeTensor ℝ)) (xId gammaId betaId : Nat)
    (x : Tensor ℝ [m, n]) (gamma beta : Tensor ℝ [n]) (ε : ℝ)
    (hx : Tape.requireValue t xId = .ok x)
    (hgamma : Tape.requireValue t gammaId = .ok gamma)
    (hbeta : Tape.requireValue t betaId = .ok beta) :
    ((Tape.apply t "layer_norm"
        (Op.layerNorm (lead := [m]) (normalized := [n]) (x := [m, n])
          (Shape.size_vector m).symm (Shape.size_vector n).symm rfl)
        (xId, gammaId, betaId, Tensor.scalar ε, ())).toOption.bind
      fun result => result.1.getValue? result.2.1) =
        some (SomeTensor.ofTensor (Tensor.layerNorm x [⟨1, Nat.one_lt_two⟩] gamma beta ε)) := by
  have hxs := read_eq_ok t xId gammaId betaId x gamma beta ε hx hgamma hbeta
  have hspec := Op.rule?_layerNorm_matrix (α := ℝ) (Shape.size_vector m).symm
    (Shape.size_vector n).symm rfl
  obtain ⟨t', o, h⟩ := Tape.exists_apply_eq_ok (name := "layer_norm")
    (by simp only [Op.check]) hspec hxs rfl (Nat.le_of_eq rfl)
  rw [h, Tape.apply_value h hspec hxs]
  simp [Except.toOption, Tape.Outs.ofValues, List.TProd.map, Port.Slot.map, Tape.getValue?,
    Tape.apply_node h hspec hxs rfl, Tape.recordedNode, Tensor.item_scalar]

/-- For positive `ε`, the contributions of the recorded node at a cotangent are the input, scale,
and bias blocks of the adjoint of the LayerNorm derivative, kept for the parents that need a
gradient.

Reading the recorded node and computing its contributions both succeed. Each block carries its
runtime parent id, so the equality also states that every argument slot sends its cotangent to the
right parent. -/
theorem eager_backward_eq_fderiv (hn : 0 < n)
    {ε : ℝ} (hε : 0 < ε)
    (t : Tape (SomeTensor ℝ)) (xId gammaId betaId : Nat)
    (x gradOutput : Tensor ℝ [m, n]) (gamma beta : Tensor ℝ [n])
    (hx : Tape.requireValue t xId = .ok x)
    (hgamma : Tape.requireValue t gammaId = .ok gamma)
    (hbeta : Tape.requireValue t betaId = .ok beta) :
    ((Tape.apply t "layer_norm"
        (Op.layerNorm (lead := [m]) (normalized := [n]) (x := [m, n])
          (Shape.size_vector m).symm (Shape.size_vector n).symm rfl)
        (xId, gammaId, betaId, Tensor.scalar ε, ())).toOption.bind
      fun result =>
        (result.1.getNode? result.2.1).map
          fun node => node.contributions result.2.1 (SomeTensor.ofTensor gradOutput)) =
      let gradient :=
        (fderiv ℝ (forwardVec ε) (pack x gamma beta)).adjoint
          (Tensor.toVec gradOutput)
      some (.ok (#[
        (xId, SomeTensor.ofTensor (inputX gradient)),
        (gammaId, SomeTensor.ofTensor (inputGamma gradient)),
        (betaId, SomeTensor.ofTensor (inputBeta gradient))].filter
          fun c => (t.getNode? c.1).any (·.requiresGrad))) := by
  have hxs := read_eq_ok t xId gammaId betaId x gamma beta ε hx hgamma hbeta
  have hspec := Op.rule?_layerNorm_matrix (α := ℝ) (Shape.size_vector m).symm
    (Shape.size_vector n).symm rfl
  obtain ⟨t', o, h⟩ := Tape.exists_apply_eq_ok (name := "layer_norm")
    (by simp only [Op.check]) hspec hxs rfl (Nat.le_of_eq rfl)
  rw [adjoint_fderiv_eq_backward hn hε]
  dsimp only
  rw [inputX_pack, inputGamma_pack, inputBeta_pack, h, Tape.apply_value h hspec hxs]
  simp only [Except.toOption, Option.bind_some, Tape.Outs.ofValues, List.TProd.map, Port.Slot.map]
  rw [Tape.apply_backward_eq_filter h hspec hxs rfl]
  simp [Tape.prepared, Tape.aliasOf, Tape.seed, Tape.seedAt, List.TProd.mapM, Tape.emit,
    Tape.requireGrad, Tape.gradContributions, Port.Args.refs, List.TProd.toList,
    Port.Tangents.select, List.TProd.zipWith, Port.Flags.all, List.TProd.mk, Port.select,
    Tape.gradContribution?, Port.Slot.ref?, Bind.bind, Except.bind, Pure.pure, Except.pure,
    Except.map, List.finRange, Tensor.item_scalar]

end

end TorchLean.LayerNorm
