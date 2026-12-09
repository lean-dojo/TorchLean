/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Monotonicity
public import TorchLean.Verify.Certificate.RationalJSON
public import TorchLean.Verify.JSON

/-!
# JSON acceptance implies real monotonicity

A `monotonicity_v1` document records an `input_dim` and a nonempty `layers` array. Linear layers
have `kind = "linear"`, a row-major `weights` array and a `bias` array, and ReLU layers have
`kind = "relu"`. Parameters are exact integer or fraction strings, never rounded JSON numbers.

The decoder builds shape-checked certificates from TorchLean tensors. Acceptance implies that the
decoded model is globally monotone over the reals, with no external transfer-soundness premise.
The guarantee is about the decoded model only: a producer's claim that the document represents
some other model is not checked, and the format neither imports ONNX nor certifies the CROWN JSON
formats.
-/

@[expose] public section

namespace TorchLean.Monotonicity

open Lean
open Certificate.RationalJson
open Monotonicity.Certificate (check check_sound)

/--
Decode a `monotonicity_v1` document into a layer chain, rejecting another `format`, malformed
dimensions and unsupported layer kinds.
-/
def Certificate.ofJson (j : Json) : Except String (Σ n m : Nat, Certificate [n] [m]) := do
  unless (← (← j.getObjVal? "format").getStr?) == "monotonicity_v1" do
    throw "unsupported certificate format"
  let n ← (← j.getObjVal? "input_dim").getNat?
  let layers ← (← j.getObjVal? "layers").getArr?
  let ⟨m, cert⟩ ← decodeChain (Chain := fun n m => Certificate [n] [m])
    (fun layer => pure (.linear layer)) (fun a _ => pure (.relu [a])) .comp n layers.toList
  return ⟨n, m, cert⟩

/-- The executable JSON checker, which rejects malformed documents and failed weight checks. -/
def Certificate.isAcceptedJson (j : Json) : Bool :=
  Json.isAccepted ofJson (fun ⟨_, _, cert⟩ => check cert) j

/-- Every accepted JSON document denotes a globally monotone real TorchLean model. -/
theorem Certificate.isAcceptedJson_sound (j : Json) (h : isAcceptedJson j = true) :
    ∃ (n m : Nat) (cert : Certificate [n] [m]),
      ofJson j = .ok ⟨n, m, cert⟩ ∧
          PreservesOrder (fun x =>
            cert.model.forwardState (m := Id) .eval (cert.params (α := ℝ)) x) := by
  obtain ⟨⟨n, m, cert⟩, hd, hmono⟩ := Json.isAccepted_sound
    (P := fun ⟨_, _, cert⟩ =>
      PreservesOrder (fun x => cert.model.forwardState (m := Id) .eval (cert.params (α := ℝ)) x))
    (fun ⟨_, _, cert⟩ => check_sound (α := ℝ) cert) h
  exact ⟨n, m, cert, hd, hmono⟩

/-- Read and check a certificate document given as text (`Json.checkText`): the decoded
certificate when its linear layers have nonnegative weights, or why the text is rejected. -/
def checkText (source : String) : Except String (Σ n m : Nat, Certificate [n] [m]) :=
  Json.checkText Certificate.ofJson (fun ⟨_, _, cert⟩ => check cert)
    (fun _ => "a linear layer has a negative weight") source

/-- Whether `checkText` accepts the text. -/
def Certificate.isAcceptedText (source : String) : Bool :=
  (checkText source).isOk

/-- Text acceptance establishes monotonicity of the model decoded from that text. -/
theorem Certificate.isAcceptedText_sound (source : String) (h : isAcceptedText source = true) :
    ∃ (j : Json) (n m : Nat) (cert : Certificate [n] [m]),
      Json.readText source = .ok j ∧ ofJson j = .ok ⟨n, m, cert⟩ ∧
        PreservesOrder (fun x =>
          cert.model.forwardState (m := Id) .eval (cert.params (α := ℝ)) x) := by
  unfold isAcceptedText at h
  cases hc : checkText source with
  | error e => simp [hc, Except.isOk, Except.toBool] at h
  | ok v =>
      obtain ⟨n, m, cert⟩ := v
      obtain ⟨j, hr, hd, hmono⟩ := Json.checkText_sound
        (P := fun ⟨_, _, cert⟩ =>
          PreservesOrder (fun x =>
            cert.model.forwardState (m := Id) .eval (cert.params (α := ℝ)) x))
        (fun ⟨_, _, cert⟩ => check_sound (α := ℝ) cert) hc
      exact ⟨j, n, m, cert, hr, hd, hmono⟩

end TorchLean.Monotonicity
