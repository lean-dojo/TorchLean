/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Op.Pointwise.Basic

/-!
# The forward-mode rules of the pointwise operators

At every input, the forward-mode rule `jvp?` of `relu`, `sigmoid`, `tanh`, `exp`, `square`, `log`,
`abs`, `reciprocal`, `sqrt` in both modes and `div` is adjoint to the pullback, registered as an
`algebraic` certificate (`relu_jvp_adjoint`, `sigmoid_jvp_adjoint`, `tanh_jvp_adjoint`,
`exp_jvp_adjoint`, `square_jvp_adjoint`, `log_jvp_adjoint`, `abs_jvp_adjoint`,
`reciprocal_jvp_adjoint`, `sqrt_jvp_adjoint`, `sqrt_clampNegative_jvp_adjoint`, `div_jvp_adjoint`);
the first five multiply the tangent and the cotangent by the same slopes (`dot_slope_comm`). A tape
node of these arms takes that rule as its JVP and needs a derivative certificate only where it
claims a derivative.
-/

@[expose] public section

namespace TorchLean.Op
open TorchLean.Tensor
variable {s : Shape}

section ForwardMode

open Tensor (dotProduct)

/-- A tangent map and a pullback that multiply the tangent and the cotangent entrywise by the same
slopes `d` are adjoint. -/
theorem dot_slope_comm (d : s.Coord → ℝ) (dx δ A B : Tensor ℝ s) (hA : ∀ c, A c = d c * dx c)
    (hB : ∀ c, B c = d c * δ c) : Tensor.dotProduct A δ = Tensor.dotProduct dx B := by
  simp only [Tensor.dotProduct, hA, hB]
  exact Finset.sum_congr rfl fun c _ => by ring

/-- The forward-mode rule of `relu` is adjoint to its pullback, at every real input. -/
@[op_cert TorchLean.Op.relu algebraic]
theorem relu_jvp_adjoint (x dx δ : Tensor ℝ s) :
    let rule := (Op.relu (s := s)).rule? (α := ℝ) |>.get rfl
    Tensor.dotProduct ((rule.jvp?.get rfl) (x, ()) (dx, ())).1 δ =
      Tensor.dotProduct dx (rule.backward (x, ()) (δ, ())).1 :=
  dot_slope_comm (fun c => Activation.reluDeriv (x c)) dx δ _ _
    (fun c => by
      show (Tensor.map Activation.reluDeriv x * dx) c = _
      simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.map_apply])
    (fun c => by
      show (Tensor.map Activation.reluDeriv x * δ) c = _
      simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.map_apply])

/-- The forward-mode rule of `sigmoid` is adjoint to its pullback, at every real input. -/
@[op_cert TorchLean.Op.sigmoid algebraic]
theorem sigmoid_jvp_adjoint (x dx δ : Tensor ℝ s) :
    let rule := (Op.sigmoid (s := s)).rule? (α := ℝ) |>.get rfl
    Tensor.dotProduct ((rule.jvp?.get rfl) (x, ()) (dx, ())).1 δ =
      Tensor.dotProduct dx (rule.backward (x, ()) (δ, ())).1 :=
  have h (g : Tensor ℝ s) (c : s.Coord) : (Tensor.sigmoidBackward x g) c =
      TorchLean.Numeric.sigmoidDeriv (x c) * g c := by
    simp only [Tensor.sigmoidBackward, Tensor.zipWith_apply]
    rfl
  dot_slope_comm (fun c => TorchLean.Numeric.sigmoidDeriv (x c)) dx δ _ _ (h dx) (h δ)

/-- The forward-mode rule of `tanh` is adjoint to its pullback, at every real input. -/
@[op_cert TorchLean.Op.tanh algebraic]
theorem tanh_jvp_adjoint (x dx δ : Tensor ℝ s) :
    let rule := (Op.tanh (s := s)).rule? (α := ℝ) |>.get rfl
    Tensor.dotProduct ((rule.jvp?.get rfl) (x, ()) (dx, ())).1 δ =
      Tensor.dotProduct dx (rule.backward (x, ()) (δ, ())).1 :=
  have h (g : Tensor ℝ s) (c : s.Coord) : (Tensor.tanhBackward x g) c =
      TorchLean.Numeric.tanhDeriv (x c) * g c := by
    simp only [Tensor.tanhBackward, Tensor.zipWith_apply]
    rfl
  dot_slope_comm (fun c => TorchLean.Numeric.tanhDeriv (x c)) dx δ _ _ (h dx) (h δ)

/-- The forward-mode rule of `exp` is adjoint to its pullback, at every real input. -/
@[op_cert TorchLean.Op.exp algebraic]
theorem exp_jvp_adjoint (x dx δ : Tensor ℝ s) :
    let rule := (Op.exp (s := s)).rule? (α := ℝ) |>.get rfl
    Tensor.dotProduct ((rule.jvp?.get rfl) (x, ()) (dx, ())).1 δ =
      Tensor.dotProduct dx (rule.backward (x, ()) (δ, ())).1 :=
  have h (g : Tensor ℝ s) (c : s.Coord) : (Tensor.zipWith Context.expMul x g) c =
      Real.exp (x c) * g c := by
    simp only [Tensor.zipWith_apply]
    rfl
  dot_slope_comm (fun c => Real.exp (x c)) dx δ _ _ (h dx) (h δ)

/-- The forward-mode rule of `square` is adjoint to its pullback, at every real input. -/
@[op_cert TorchLean.Op.square algebraic]
theorem square_jvp_adjoint (x dx δ : Tensor ℝ s) :
    let rule := (Op.square (s := s)).rule? (α := ℝ) |>.get rfl
    Tensor.dotProduct ((rule.jvp?.get rfl) (x, ()) (dx, ())).1 δ =
      Tensor.dotProduct dx (rule.backward (x, ()) (δ, ())).1 :=
  dot_slope_comm (fun c => 2 * x c) dx δ _ _ (Tensor.squareBackward_real x dx)
    (Tensor.squareBackward_real x δ)

/-- The forward-mode rule of `log` is adjoint to its pullback, at every real input. -/
@[op_cert TorchLean.Op.log algebraic]
theorem log_jvp_adjoint (x dx δ : Tensor ℝ s) :
    let rule := (Op.log (s := s)).rule? (α := ℝ) |>.get rfl
    Tensor.dotProduct ((rule.jvp?.get rfl) (x, ()) (dx, ())).1 δ =
      Tensor.dotProduct dx (rule.backward (x, ()) (δ, ())).1 := by
  intro rule
  show Tensor.dotProduct (dx / x) δ = Tensor.dotProduct dx (δ / x)
  simp only [Tensor.dotProduct, Tensor.div_def, Tensor.zipWith_apply]
  exact Finset.sum_congr rfl fun c _ => by ring

/-- The forward-mode rule of `abs` is adjoint to its pullback, at every real input. -/
@[op_cert TorchLean.Op.abs algebraic]
theorem abs_jvp_adjoint (x dx δ : Tensor ℝ s) :
    let rule := (Op.abs (s := s)).rule? (α := ℝ) |>.get rfl
    Tensor.dotProduct ((rule.jvp?.get rfl) (x, ()) (dx, ())).1 δ =
      Tensor.dotProduct dx (rule.backward (x, ()) (δ, ())).1 := by
  intro rule
  show Tensor.dotProduct (Tensor.sign x * dx) δ = Tensor.dotProduct dx (Tensor.sign x * δ)
  simp only [Tensor.dotProduct, Tensor.mul_def, Tensor.zipWith_apply]
  exact Finset.sum_congr rfl fun c _ => by ring

/-- The forward-mode rule of `reciprocal` is adjoint to its pullback, at every real input. -/
@[op_cert TorchLean.Op.reciprocal algebraic]
theorem reciprocal_jvp_adjoint (x dx δ : Tensor ℝ s) :
    let rule := (Op.reciprocal (s := s)).rule? (α := ℝ) |>.get rfl
    Tensor.dotProduct ((rule.jvp?.get rfl) (x, ()) (dx, ())).1 δ =
      Tensor.dotProduct dx (rule.backward (x, ()) (δ, ())).1 := by
  intro rule
  show Tensor.dotProduct ((Tensor.neg dx / x) / x) δ = Tensor.dotProduct dx ((Tensor.neg δ / x) / x)
  simp only [Tensor.dotProduct, Tensor.div_def, Tensor.zipWith_apply, Tensor.neg,
    Tensor.map_apply]
  exact Finset.sum_congr rfl fun c _ => by ring

/-- The forward-mode rule of `sqrt .unclamped` is adjoint to its pullback, at every real input. -/
@[op_cert TorchLean.Op.sqrt algebraic]
theorem sqrt_jvp_adjoint (x dx δ : Tensor ℝ s) :
    let rule := (Op.sqrt (s := s) .unclamped).rule? (α := ℝ) |>.get rfl
    Tensor.dotProduct ((rule.jvp?.get rfl) (x, ()) (dx, ())).1 δ =
      Tensor.dotProduct dx (rule.backward (x, ()) (δ, ())).1 := by
  intro rule
  show Tensor.dotProduct (Tensor.zipWith _ x dx) δ = Tensor.dotProduct dx (Tensor.zipWith _ x δ)
  simp only [Tensor.dotProduct, Tensor.zipWith_apply]
  refine Finset.sum_congr rfl fun c _ => ?_
  show dx c / (((2 : ℕ) : ℝ) * |√(x c)|) * δ c = dx c * (δ c / (((2 : ℕ) : ℝ) * |√(x c)|))
  ring

/-- The forward-mode rule of `sqrt .clampNegative` is adjoint to its pullback, at every real
input. -/
@[op_cert TorchLean.Op.sqrt algebraic]
theorem sqrt_clampNegative_jvp_adjoint (x dx δ : Tensor ℝ s) :
    let rule := (Op.sqrt (s := s) .clampNegative).rule? (α := ℝ) |>.get rfl
    Tensor.dotProduct ((rule.jvp?.get rfl) (x, ()) (dx, ())).1 δ =
      Tensor.dotProduct dx (rule.backward (x, ()) (δ, ())).1 := by
  intro rule
  show Tensor.dotProduct (Tensor.zipWith _ x dx) δ = Tensor.dotProduct dx (Tensor.zipWith _ x δ)
  simp only [Tensor.dotProduct, Tensor.zipWith_apply]
  refine Finset.sum_congr rfl fun c _ => ?_
  show (if x c > 0 then dx c / (((2 : ℕ) : ℝ) * √(x c)) else 0 * dx c) * δ c =
    dx c * (if x c > 0 then δ c / (((2 : ℕ) : ℝ) * √(x c)) else 0 * δ c)
  split_ifs <;> ring

/-- The forward-mode rule of true division is adjoint to its pair of pullbacks, at every pair of
real inputs. -/
@[op_cert TorchLean.Op.div algebraic]
theorem div_jvp_adjoint (x y dx dy δ : Tensor ℝ s) :
    let rule := (Op.div (s := s) .none).rule? (α := ℝ) |>.get rfl
    Tensor.dotProduct ((rule.jvp?.get rfl) (x, y, ()) (dx, dy, ())).1 δ =
      Tensor.dotProduct dx (rule.backward (x, y, ()) (δ, ())).1 +
        Tensor.dotProduct dy (rule.backward (x, y, ()) (δ, ())).2.1 := by
  intro rule
  show Tensor.dotProduct (dx / y - Tensor.mulDivSquare dy x (Tensor.full s 1) y) δ =
    Tensor.dotProduct dx (δ / y) +
      Tensor.dotProduct dy (Tensor.neg (Tensor.mulDivSquare δ x (Tensor.full s 1) y))
  simp only [Tensor.dotProduct, Tensor.div_def, Tensor.sub_def, Tensor.zipWith_apply,
    Tensor.mulDivSquare_apply, Tensor.full_apply, Tensor.neg, Tensor.map_apply,
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun c _ => ?_
  simp only [Context.mulDivSquare_real]
  ring

end ForwardMode

end TorchLean.Op
