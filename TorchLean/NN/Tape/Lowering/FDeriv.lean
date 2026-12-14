/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Tape.RealGraph.FDeriv
public import TorchLean.NN.Tape.Lowering.BackwardGraph

/-!
# Over `ℝ`, the tape's reverse pass computes `(fderiv eval)†`

This file combines two results, both stated on the algebraic graphs
`Tape.GraphData α Δ Γ ss` (executable) and `Tape.Graph (α := α) Δ Γ ss` (proof-carrying), with
contexts `TorchLean.TensorPack α Γ`.

* The runtime link (`TorchLean.NN.Tape.Lowering.BackwardGraph`) proves that the
  tape engine's dense reverse pass (`Tape.backwardDenseFrom`) agrees with the algebraic model's full
  backpropagation `backpropAllCtx`, over any commutative semiring carrier and an arbitrary
  non-differentiable environment `Δ`.
* The analytic tape model (`TorchLean.NN.Tape.RealGraph.FDeriv`) proves that
  reverse-mode accumulation computes the adjoint of the Fréchet derivative of the forward
  evaluation, at `α := ℝ` and a fixed environment `d : Δ`.

This file connects them:

* **Input-prefix extraction.** The left half of `TorchLean.Pack.split` is the input (`Γ`-prefix)
  block of a full context, and `GraphData.takeLeft_backpropAllCtx` identifies the input block of
  the full backpropagation with the inputs-only `backpropCtx`: both are requests of the one
  reverse pass `GraphData.backpropWith`.
* **Vectorization transport.** In `TorchLean.NN.Tape.RealGraph.FDeriv`, the `TensorPack.toVec`
  lemmas commute context vectorization with `cast`/`snoc`/`unsnoc`/`add`, so the `TensorPack`-level
  graph semantics coincide with the Euclidean `CtxVec` semantics (`GraphData.evalVec_flattenCtx`,
  `GraphData.jvpVec_flattenCtx`, `GraphData.backpropVec_flattenCtx`).
* **The composed endpoints.** `backpropCtx_eq_fderiv` identifies the algebraic backpropagation at
  `ℝ` with the adjoint of the Fréchet derivative. `backwardDenseFrom_eq_fderiv` combines it with the
  runtime link: on a lowered graph at `α := ℝ`, the tape model's dense reverse pass succeeds with
  the full backpropagation context, whose input prefix is `(fderiv ℝ eval x)† seed`. Both theorems
  assume differentiability only at the actual execution point (`GraphData.FDerivCorrectAt`), which
  admits primitives that are not differentiable everywhere (`relu`, `abs`, `min`/`max`, `log`,
  `sqrt`, …). The nodes' adjoint laws are likewise assumed only where the graph runs
  (`GraphData.IsAdjointAt`), and a `Tape.Graph`, whose nodes satisfy them everywhere, discharges
  them by `Graph.isAdjoint`. A global certificate `hg : GraphData.FDerivCorrect g.toData d` enters
  as `hg.at (TensorPack.toVec x)`.

Throughout, "reverse pass" means the exact tape model: the program `Tape.backwardDenseFrom` at
the exact carrier `α := ℝ`. Native `Float` evaluation and the CUDA execution path lie outside
these statements, and relating them to the exact model is a separate approximation question.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

noncomputable section

-- ---------------------------------------------------------------------------
-- Input-prefix extraction from a full context
-- ---------------------------------------------------------------------------

namespace TensorPack

/-- On a context with no intermediates, the left half of `Pack.split` is the cast along
`Γ ++ [] = Γ`. -/
theorem takeLeft_append_nil {α : Type} [Storage α] {Γ : List Shape}
    (w : TensorPack α (Γ ++ [])) :
    (Pack.split (ss₁ := Γ) (ss₂ := []) w).1 =
      Pack.cast (List.append_nil Γ) w := by
  induction Γ with
  | nil =>
    cases w
    rfl
  | cons s Γ ih =>
    cases w with
    | cons x w' =>
      show .cons x (Pack.split (ss₁ := Γ) (ss₂ := []) w').1 =
          Pack.cast
            (show s :: (Γ ++ []) = s :: Γ from List.append_nil (s :: Γ)) (.cons x w')
      rw [Pack.cast_cons (s := s) (ss₁ := Γ ++ []) (ss₂ := Γ)
        (show s :: (Γ ++ []) = s :: Γ from List.append_nil (s :: Γ)) (List.append_nil Γ) x w', ih]

/-- The left half of `Pack.split` ignores a snoc-ed final block (after recasting the context to
`Γ ++ ts`, as a graph's context grows by one node). -/
theorem takeLeft_cast_snoc {α : Type} [Storage α] {Γ : List Shape} :
    ∀ {ss ts : List Shape} {τ : Shape} (h : (Γ ++ ss) ++ [τ] = Γ ++ ts)
      (w : TensorPack α (Γ ++ ss)) (y : Tensor α τ),
      (Pack.split (ss₁ := Γ) (ss₂ := ts) (Pack.cast h (Pack.snoc w y))).1
        = (Pack.split (ss₁ := Γ) (ss₂ := ss) w).1 := by
  induction Γ with
  | nil =>
    intro ss ts τ h w y
    cases h
    rfl
  | cons s Γ ih =>
    intro ss ts τ h w y
    cases w with
    | cons x w' =>
      have h' : (Γ ++ ss) ++ [τ] = Γ ++ ts :=
        (List.cons.inj (h : s :: ((Γ ++ ss) ++ [τ]) = s :: (Γ ++ ts))).2
      show (Pack.split (ss₁ := s :: Γ) (ss₂ := ts)
            (Pack.cast h (.cons x (Pack.snoc w' y)))).1 =
          .cons x (Pack.split (ss₁ := Γ) (ss₂ := ss) w').1
      rw [Pack.cast_cons (s := s) (ss₁ := (Γ ++ ss) ++ [τ]) (ss₂ := Γ ++ ts) h h' x
        (Pack.snoc w' y)]
      show Pack.cons x (Pack.split (ss₁ := Γ) (ss₂ := ts) (Pack.cast h' (Pack.snoc w' y))).1 =
          Pack.cons x (Pack.split (ss₁ := Γ) (ss₂ := ss) w').1
      rw [ih]

end TensorPack

namespace Tape.GraphData

variable {α : Type} [Storage α] [Add α]
variable {Δ : Type}
variable {Γ : List Shape}

/--
The input (`Γ`-prefix) block of the full backpropagation is the inputs-only backpropagation.

Here `backpropAllCtx` keeps a cotangent for every value, as the tape engine's dense reverse pass
does, while `backpropCtx` returns the input block alone. The left half of `Pack.split` carries
the first request to the second (`map_backpropWith`).
-/
theorem takeLeft_backpropAllCtx {ss : SnocList Shape} (g : GraphData α Δ Γ ss)
    (x : TensorPack α Γ) (d : Δ) (seed : TensorPack α (Γ ++ ss)) :
    (Pack.split (ss₁ := Γ) (backpropAllCtx (α := α) g x d seed)).1
      = backpropCtx (α := α) g x d seed :=
  map_backpropWith (fun {ss} grads => (Pack.split (ss₁ := Γ) (ss₂ := ss) grads).1)
    (fun seed => TensorPack.takeLeft_append_nil seed)
    (fun grads seedOut => TensorPack.takeLeft_cast_snoc _ grads seedOut) g x d seed

end Tape.GraphData

-- ---------------------------------------------------------------------------
-- Composed endpoints: the algebraic reverse pass at `ℝ` is `(fderiv eval)†`
-- ---------------------------------------------------------------------------

namespace Tape.GraphData

variable {Δ : Type}
variable {Γ : List Shape}

/--
**Algebraic reverse pass = adjoint of the derivative.** At carrier `ℝ` and a fixed environment,
the inputs-only backpropagation computes the adjoint of the Fréchet derivative of the graph's
(vectorized) forward evaluation. Differentiability (`GraphData.FDerivCorrectAt`) and the nodes'
adjoint laws (`GraphData.IsAdjointAt`) are assumed only at the values actually encountered,
admitting non-smooth primitives away from their kinks.
-/
theorem backpropCtx_eq_fderiv {ss : SnocList Shape}
    (g : GraphData ℝ Δ Γ ss) (d : Δ) (x : TensorPack ℝ Γ)
    (hg : GraphData.FDerivCorrectAt (Γ := Γ) g d (TensorPack.toVec x))
    (hadj : g.IsAdjointAt x d) (seed : TensorPack ℝ (Γ ++ ss)) :
    TensorPack.toVec (g.backpropCtx x d seed)
      = (fderiv ℝ (g.evalVec d) (TensorPack.toVec x)).adjoint (TensorPack.toVec seed) := by
  rw [← GraphData.backpropVec_flattenCtx]
  exact backpropVec_eq_fderiv g d _ hg (by rwa [TensorPack.ofVec_toVec]) _

/--
**Tape-model reverse pass = adjoint of the Fréchet derivative.** On a lowered graph at `α := ℝ`,
the tape engine's dense reverse pass (`Tape.backwardDenseFrom`) succeeds and returns the full
backpropagation context, whose input (`Γ`-prefix) block is the adjoint of the Fréchet derivative
of the graph's forward evaluation applied to the seed. Differentiability and the nodes' adjoint
laws are assumed only at `x` and the values it reaches (`GraphData.FDerivCorrectAt`,
`GraphData.IsAdjointAt`).

The proof composes the runtime link (`GraphData.backwardDenseFrom_toTape`) with
`backpropCtx_eq_fderiv`. Because the carrier is the exact `ℝ`, native `Float` rounding
and the CUDA path lie outside the statement.
-/
theorem backwardDenseFrom_eq_fderiv {ss : SnocList Shape}
    (g : GraphData ℝ Δ Γ ss) (x : TensorPack ℝ Γ) (d0 : Δ)
    (seed : TensorPack ℝ (Γ ++ ss))
    (hg : GraphData.FDerivCorrectAt (Γ := Γ) g d0 (TensorPack.toVec x))
    (hadj : g.IsAdjointAt x d0) :
    Tape.backwardDenseFrom
        (t := (GraphData.toTape (α := ℝ) (Δ := Δ) (Γ := Γ) (ss := ss) g x d0).1)
        (grads0 := TensorPack.erase (α := ℝ) (ss := Γ ++ ss) seed)
      = .ok (TensorPack.erase (α := ℝ) (ss := Γ ++ ss) (g.backpropAllCtx x d0 seed))
    ∧ TensorPack.toVec (Pack.split (ss₁ := Γ) (g.backpropAllCtx x d0 seed)).1
      = (fderiv ℝ (g.evalVec d0) (TensorPack.toVec x)).adjoint (TensorPack.toVec seed) := by
  refine ⟨GraphData.backwardDenseFrom_toTape g x d0 seed, ?_⟩
  rw [GraphData.takeLeft_backpropAllCtx]
  exact backpropCtx_eq_fderiv g d0 x hg hadj seed

end Tape.GraphData

namespace Tape.Graph

variable {Δ : Type}
variable {Γ : List Shape}

/-- `GraphData.backpropCtx_eq_fderiv` for a `Tape.Graph`, whose nodes satisfy their adjoint laws
everywhere. -/
theorem backpropCtx_eq_fderiv {ss : SnocList Shape}
    (g : Graph (α := ℝ) (Δ := Δ) (Γ := Γ) ss) (d : Δ) (x : TensorPack ℝ Γ)
    (hg : GraphData.FDerivCorrectAt (Γ := Γ) g.toData d (TensorPack.toVec x))
    (seed : TensorPack ℝ (Γ ++ ss)) :
    TensorPack.toVec (g.toData.backpropCtx x d seed)
      = (fderiv ℝ (g.toData.evalVec d) (TensorPack.toVec x)).adjoint (TensorPack.toVec seed) :=
  g.toData.backpropCtx_eq_fderiv d x hg (g.isAdjoint.at x d) seed

/-- `GraphData.backwardDenseFrom_eq_fderiv` for a `Tape.Graph`, whose nodes satisfy their adjoint
laws everywhere. -/
theorem backwardDenseFrom_eq_fderiv {ss : SnocList Shape}
    (g : Graph (α := ℝ) (Δ := Δ) (Γ := Γ) ss) (x : TensorPack ℝ Γ) (d0 : Δ)
    (seed : TensorPack ℝ (Γ ++ ss))
    (hg : GraphData.FDerivCorrectAt (Γ := Γ) g.toData d0 (TensorPack.toVec x)) :
    Tape.backwardDenseFrom
        (t := (GraphData.toTape (α := ℝ) (Δ := Δ) (Γ := Γ) (ss := ss) g.toData x d0).1)
        (grads0 := TensorPack.erase (α := ℝ) (ss := Γ ++ ss) seed)
      = .ok (TensorPack.erase (α := ℝ) (ss := Γ ++ ss)
          (g.toData.backpropAllCtx x d0 seed))
    ∧ TensorPack.toVec (Pack.split (ss₁ := Γ) (g.toData.backpropAllCtx x d0 seed)).1
      = (fderiv ℝ (g.toData.evalVec d0) (TensorPack.toVec x)).adjoint (TensorPack.toVec seed) :=
  g.toData.backwardDenseFrom_eq_fderiv x d0 seed hg (g.isAdjoint.at x d0)

end Tape.Graph

end
end TorchLean
