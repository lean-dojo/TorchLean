/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Op.Directed
public import TorchLean.Verify.CROWN.Activation.IBP

/-!
# Soundness of the IBP certificate on operator graphs

`cert?_encloses` proves the certificate rule `cert?` sound in the sense of `Directed.RuleEncloses`.
Its endpoint min-max boxes for tanh and the sigmoid are sound by `IBP.mapMinmax_sound_real`, and its
clipped midpoint boxes for sine and cosine by `IBP.midpoint_sound_real`. Every other box it gives is
the shared rule's (`cert?_eq_shared?`), sound by `ibp?_encloses` at `ℝ`. `encloses_of_certFixpoint`
proves that every box of a table satisfying `CertFixpoint` encloses the flat value of its node in
every table of node outputs satisfying `EvalFixpoint`, when the seed boxes enclose the graph inputs
their input nodes read. Those tables are exactly the outputs of the successful runs
(`evalFixpoint_iff_run`).
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean.CROWN.Op

open Graph
open IBP Activation Context
open TorchLean.Tensor

noncomputable section

/-- The certificate rule `cert?` is a sound rule (`Directed.RuleEncloses`) for every
real payload `Pr`: at every operator node whose references' boxes enclose the flat values they read
and whose references to constants read their values in `Pr`, each box it returns encloses the flat
value of the node's first output. -/
theorem cert?_encloses {G : IR.Graph} {P Pr : IR.Payload ℝ} :
    Directed.RuleEncloses G P Pr (cert? G P) := by
  intro boxes inputs earlier id o refs B outs hconsts hpe hc h
  by_cases ho : BackendEnclosure o
  case neg =>
    obtain ⟨hk, hs⟩ := shared?_of_cert? ho hc
    exact ibp?_encloses boxes inputs earlier id o refs B outs hconsts hpe
      (by simp only [ibp?, hk, hs]) h
  obtain ⟨ins, outs', op⟩ := o
  cases op <;> (try cases ‹Op.Element›) <;> (try cases ‹Op.NumericElement›) <;>
    (try cases ‹Tensor.ReduceOrder›) <;>
    simp only [BackendEnclosure, intervalRule.eq_def, ite_eq_iff, reduceCtorEq,
      and_false, or_self] at ho
  case tanh s =>
    exact Directed.encloses_unary (F := MathFunctions.tanh)
      (T := fun Bx => some ⟨Bx.dim, IBP.mapMinmax (α := ℝ) MathFunctions.tanh Bx.box⟩)
      Op.rule?_tanh (fun _ => rfl) (fun _ => rfl)
      (fun hx hb => by
        obtain rfl := Option.some.inj hb
        exact rowEncloses_of_contains_map
          (fun x hx => mapMinmax_sound_real _ CROWN.tanh_monotone _ x hx) hx)
      hpe hc (fun _ hb => by
        obtain ⟨_, _ | ⟨hx, _ | _⟩, hT⟩ := readBoxes_eq_some hb
        rw [hx]
        exact hT) h
  case sigmoid s =>
    exact Directed.encloses_unary (F := Context.sigmoid)
      (T := fun Bx => some ⟨Bx.dim, IBP.mapMinmax (α := ℝ) Context.sigmoid Bx.box⟩)
      Op.rule?_sigmoid (fun _ => rfl) (fun _ => rfl)
      (fun hx hb => by
        obtain rfl := Option.some.inj hb
        exact rowEncloses_of_contains_map
          (fun x hx => mapMinmax_sound_real _ sigmoid_monotone_real _ x hx) hx)
      hpe hc (fun _ hb => by
        obtain ⟨_, _ | ⟨hx, _ | _⟩, hT⟩ := readBoxes_eq_some hb
        rw [hx]
        exact hT) h
  case sin s =>
    exact Directed.encloses_unary (F := Real.sin)
      (T := fun Bx => some ⟨Bx.dim, IBP.midpoint (α := ℝ) MathFunctions.sin Bx.box⟩)
      Op.rule?_sin (fun _ => rfl) (fun _ => rfl)
      (fun hx hb => by
        obtain rfl := Option.some.inj hb
        exact rowEncloses_of_contains_map (fun x hx => IBP.midpoint_sound_real Real.sin
          Real.abs_sin_sub_sin_le (fun v => ⟨Real.neg_one_le_sin v, Real.sin_le_one v⟩) _ x hx) hx)
      hpe hc (fun _ hb => by
        obtain ⟨_, _ | ⟨hx, _ | _⟩, hT⟩ := readBoxes_eq_some hb
        rw [hx]
        exact hT) h
  case cos s =>
    exact Directed.encloses_unary (F := Real.cos)
      (T := fun Bx => some ⟨Bx.dim, IBP.midpoint (α := ℝ) MathFunctions.cos Bx.box⟩)
      Op.rule?_cos (fun _ => rfl) (fun _ => rfl)
      (fun hx hb => by
        obtain rfl := Option.some.inj hb
        exact rowEncloses_of_contains_map (fun x hx => IBP.midpoint_sound_real Real.cos
          Real.abs_cos_sub_cos_le (fun v => ⟨Real.neg_one_le_cos v, Real.cos_le_one v⟩) _ x hx) hx)
      hpe hc (fun _ hb => by
        obtain ⟨_, _ | ⟨hx, _ | _⟩, hT⟩ := readBoxes_eq_some hb
        rw [hx]
        exact hT) h

/-- Every box of a certificate (`CertFixpoint`) encloses the flat value of its node in a table of
node outputs that is the fixpoint of `evalNode?` (`EvalFixpoint`), when every seed box encloses the
graph input its input node reads. No operator, parent shape or ordering premise. -/
theorem encloses_of_certFixpoint (G : IR.Graph) (P : IR.Payload ℝ)
    (seeds : Nat → Option (FlatBox ℝ)) (cert : Array (Option (FlatBox ℝ)))
    (inputs : List (ErasedValue ℝ)) (values : Array (List (ErasedValue ℝ)))
    (hcert : CertFixpoint G P seeds cert) (hsem : EvalFixpoint G P inputs values)
    (hin : ∀ id k p, G.nodes[id]? = some (.input k p) → ∀ B, seeds id = some B →
      ∀ x y v, inputs[k]? = some x → p.read x = .ok y → flatOf ⟨p, y⟩ = some v →
        Directed.Encloses B v) :
    ∀ id, id < G.nodes.size → ∀ (B : FlatBox ℝ) (v : FlatTensor ℝ),
      cert[id]! = some B → runValue? values id = some v → Directed.Encloses B v :=
  Directed.encloses_of_step G P P cert?_encloses seeds inputs values (Directed.realPayload_self P)
    hin (evalFixpoint_iff_run.mp hsem) cert fun id hid => ⟨cert, fun _ _ => rfl, hcert.2 id hid⟩

end

end TorchLean.CROWN.Op
