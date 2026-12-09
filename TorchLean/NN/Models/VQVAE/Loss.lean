/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.VQVAE
public import Mathlib.Analysis.Normed.Lp.PiLp
public import TorchLean.Tensor.Context.Real
public import TorchLean.Tensor.LinearAlgebra.Matrix

/-!
# VQ-VAE theory

The one mathematically delicate step in VQ-VAE is nearest-neighbor code assignment. TorchLean's
spec takes the assigned codes as an argument, one of type `Fin numCodes` at each position of the
batch, so the codebook semantics are total and easy to audit. Runtime code may compute the codes
with a CUDA, Python or Lean argmin. Once the codes are supplied, the reconstruction and loss facts
here follow from the definitions, and the two purely definitional ones (codebook lookup and the
three-term loss split) are proved next to the spec in `TorchLean.NN.Models.VQVAE`.

The nearest-code predicate `IsNearestCode` compares Euclidean distances of real coordinate
vectors, measured in `WithLp 2 (Fin d → ℝ)`. A code equal to the encoder output is a nearest
code, and a nonempty codebook has a nearest code for every encoder output. The predicate restates
the `argmin_j ‖z_e(x) − e_j‖₂` of eqs. (1) and (2) in van den Oord et al. (2017).
`isNearestCode_nearest` proves that `Codebook.nearest`, evaluated over `ℝ`, returns a nearest
code; at a floating-point scalar the computed distances are rounded and no such theorem is stated.

Reference:
- Aaron van den Oord, Oriol Vinyals, and Koray Kavukcuoglu (2017), "Neural Discrete
  Representation Learning", NIPS 2017, arXiv:1711.00937, eqs. (1) and (2).
-/

@[expose] public section

namespace TorchLean.VQVAE


variable {α : Type} [Storage α] [Context α]
variable {obs batch latent : Shape} {numCodes : Nat}

omit [Context α] in
/-- VQ-VAE reconstruction decodes the selected codebook vectors. -/
@[simp] theorem forward_eq_decoder_codebook
    (model : VQVAE α obs batch latent numCodes) (x : Tensor α obs)
    (codes : Tensor (Fin numCodes) batch) :
    forward model x codes = model.decoder (model.codebook.lookup codes) := by
  rfl

/-! ## Loss identities -/

/-- At commitment weight $\beta=0$, the VQ-VAE loss is reconstruction plus codebook loss. -/
theorem loss_zero_beta
    (model : VQVAE ℝ obs batch latent numCodes) (x : Tensor ℝ obs)
    (codes : Tensor (Fin numCodes) batch) :
    loss model 0 x codes = reconstructionLoss model x codes + codebookLoss model x codes := by
  simp [loss]

/--
If both quantization penalties of the selected codes vanish, the VQ-VAE objective reduces to
reconstruction loss for any β.
-/
theorem loss_eq_of_zero_quantization
    (model : VQVAE ℝ obs batch latent numCodes) (beta : ℝ) (x : Tensor ℝ obs)
    (codes : Tensor (Fin numCodes) batch)
    (hcode : codebookLoss model x codes = 0) (hcommit : commitmentLoss model x codes = 0) :
    loss model beta x codes = reconstructionLoss model x codes := by
  simp [loss, hcode, hcommit]

/--
Commitment-weight monotonicity for the executable VQ-VAE loss.

Once a verifier or model-specific theorem establishes that the commitment term is nonnegative,
increasing β cannot decrease the objective.
-/
theorem loss_mono_beta_of_nonneg
    (model : VQVAE ℝ obs batch latent numCodes) (x : Tensor ℝ obs)
    (codes : Tensor (Fin numCodes) batch) {beta₁ beta₂ : ℝ} (hbeta : beta₁ ≤ beta₂)
    (hcommit : 0 ≤ commitmentLoss model x codes) :
    loss model beta₁ x codes ≤ loss model beta₂ x codes := by
  unfold loss
  exact add_le_add le_rfl (mul_le_mul_of_nonneg_right hbeta hcommit)

/-! ## Nearest codes -/

/--
`idx` is a nearest code for the encoder output `z`: no code is closer to `z` in Euclidean distance.
Ties are allowed.
-/
def IsNearestCode {numCodes d : Nat}
    (embedding : Fin numCodes → Fin d → ℝ) (z : Fin d → ℝ) (idx : Fin numCodes) : Prop :=
  ∀ j, dist (WithLp.toLp 2 z) (WithLp.toLp 2 (embedding idx)) ≤
    dist (WithLp.toLp 2 z) (WithLp.toLp 2 (embedding j))

/-- A code equal to the encoder output is a nearest code. -/
theorem isNearestCode_of_eq
    {numCodes d : Nat} {embedding : Fin numCodes → Fin d → ℝ}
    {z : Fin d → ℝ} {idx : Fin numCodes}
    (hmatch : z = embedding idx) :
    IsNearestCode embedding z idx := by
  intro j
  rw [hmatch, dist_self]
  exact dist_nonneg

/-- A nonempty codebook has a nearest code for every encoder output. -/
theorem exists_isNearestCode {numCodes d : Nat} [NeZero numCodes]
    (embedding : Fin numCodes → Fin d → ℝ) (z : Fin d → ℝ) :
    ∃ idx, IsNearestCode embedding z idx :=
  Finite.exists_min fun i => dist (WithLp.toLp 2 z) (WithLp.toLp 2 (embedding i))

/-- Over `ℝ`, `Codebook.nearest` returns a nearest code: its squared distance is the smallest, so
its Euclidean distance is. -/
theorem isNearestCode_nearest {numCodes d : Nat} (book : Codebook ℝ numCodes [d])
    (z : Tensor ℝ [d]) (h : 0 < numCodes) :
    IsNearestCode (fun i => (book.embedding i).getScalar) z.getScalar (book.nearest z h) := by
  intro j
  have smallest : (book.distances z).getScalar (book.nearest z h) ≤
      (book.distances z).getScalar j :=
    Tensor.getScalar_argmin_le (book.distances z) h id
      (fun _ => (LawfulContext.beq_iff _ _).mpr rfl) (fun _ _ => Iff.rfl) j
  have squared (i : Fin numCodes) :
      ∑ k, dist (z.getScalar k) ((book.embedding i).getScalar k) ^ 2 =
        (book.distances z).getScalar i := by
    simp only [Codebook.getScalar_distances, Real.dist_eq, sq_abs]
  simp only [PiLp.dist_eq_of_L2, squared]
  exact Real.sqrt_le_sqrt smallest

end TorchLean.VQVAE
