/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.CROWNQuery
public import TorchLean.Verify.Certificate.RationalJSON
public import TorchLean.Verify.JSON

/-!
# JSON acceptance implies output-query safety

A `crown_query_v1` document describes an exact rational dense/ReLU network, an input box, proposed
ReLU α values and affine output inequalities. The checker recomputes affine bounds with the CROWN
transfers, the chord slopes rounded down to multiples of `2⁻ᵇ` for the optional natural
`slope_bits = b` (64 when it is absent, exact when it is `null`). Parameters are integer or
fraction strings, and a numeric JSON literal is rejected.

The soundness theorems concern the real TorchLean model and query decoded from these bytes, and they
do not identify this model with an ONNX file or a floating-point deployment. The format is separate
from the binary32 node-replay transcript and has no β dual variables, cuts or branch trees.
-/

@[expose] public section

namespace TorchLean.Certificate.CROWNQuery

open Lean RationalJson

/-- Decode the model, input domain, and output property from the same document. -/
def decode (j : Json) : Except String (Σ n m : Nat, CROWNQuery n m) := do
  unless (← (← j.getObjVal? "format").getStr?) == "crown_query_v1" do
    throw "unsupported query format"
  let n ← (← j.getObjVal? "input_dim").getNat?
  unless 0 < n do throw "empty input dimension"
  let input ← j.getObjVal? "input"
  let lo ← decodeVector n (← input.getObjVal? "lo") "input.lo"
  let hi ← decodeVector n (← input.getObjVal? "hi") "input.hi"
  -- A linear layer has at least one output, and a ReLU layer carries its α vector.
  let linear {a b : Nat} (layer : Linear ℚ a b) : Except String (Network a b) := do
    unless 0 < b do throw "empty linear layer"
    return ⟨.linear layer, .linear ()⟩
  let relu (a : Nat) (layer : Json) : Except String (Network a a) := do
    return ⟨.relu [a], .relu (← decodeVector a (← layer.getObjVal? "alpha") "alpha")⟩
  let comp {a b c : Nat} (first : Network a b) (rest : Network b c) : Network a c :=
    ⟨.comp first.layers rest.layers, .comp first.slopes rest.slopes⟩
  let ⟨m, network⟩ ← decodeChain linear relu comp n (← (← j.getObjVal? "layers").getArr?).toList
  let query ← j.getObjVal? "query"
  let ⟨k, inequalities⟩ ← decodeLinear m query
  let strict ← (← query.getObjVal? "strict").getBool?
  let q : CROWNQuery n m := { network, input := ⟨lo, hi⟩, output := ⟨k, inequalities, strict⟩ }
  -- An optional `slope_bits` sets the precision of the chord slopes: a natural `b` rounds them
  -- to multiples of `2⁻ᵇ`, and `null` keeps them exact.
  match j.getObjVal? "slope_bits" with
  | .ok .null => return ⟨n, m, { q with slopeBits := none }⟩
  | .ok bits => return ⟨n, m, { q with slopeBits := some (← bits.getNat?) }⟩
  | .error _ => return ⟨n, m, q⟩

/-- Decode and check a query document, rejecting a malformed one. -/
def isJsonAccepted (j : Json) : Bool :=
  Json.isAccepted decode (fun ⟨_, _, q⟩ => q.check) j

/-- Every accepted document denotes a model whose outputs satisfy its query throughout its box. -/
theorem isJsonAccepted_sound (j : Json) (h : isJsonAccepted j = true) :
    ∃ (n m : Nat) (q : CROWNQuery n m), decode j = .ok ⟨n, m, q⟩ ∧ q.Safe := by
  obtain ⟨⟨n, m, q⟩, hd, hq⟩ := Json.isAccepted_sound
    (P := fun ⟨_, _, q⟩ => q.Safe) (fun ⟨_, _, q⟩ => q.check_sound) h
  exact ⟨n, m, q, hd, hq⟩

/-- Read and check a query document given as text (`Json.checkText`): the decoded query when the
recomputed bounds prove it, or why the text is rejected, a reading or decoding error, an ill-formed
query or bounds that do not prove it. The `crown-query` command of `lake exe verify` prints this
verdict. -/
def checkText (source : String) : Except String (Σ n m : Nat, CROWNQuery n m) :=
  Json.checkText decode (fun ⟨_, _, q⟩ => q.check) (fun ⟨_, _, q⟩ =>
    if q.output.isWellFormed q.input then "the recomputed bounds do not prove the query"
    else "the input box is reversed or the query has no inequality") source

/-- Whether `checkText` accepts the text. -/
def isTextAccepted (source : String) : Bool :=
  (checkText source).isOk

/-- Accepted text reads and decodes to a query that is safe for every real input of its box, with
no axiom about the producer. -/
theorem isTextAccepted_sound (source : String) (h : isTextAccepted source = true) :
    ∃ (j : Json) (n m : Nat) (q : CROWNQuery n m),
      Json.readText source = .ok j ∧ decode j = .ok ⟨n, m, q⟩ ∧ q.Safe := by
  unfold isTextAccepted checkText at h
  obtain ⟨j, ⟨n, m, q⟩, hr, hd, hq⟩ := Json.checkText_isOk_sound
    (P := fun ⟨_, _, q⟩ => q.Safe) (fun ⟨_, _, q⟩ => q.check_sound) h
  exact ⟨j, n, m, q, hr, hd, hq⟩

end TorchLean.Certificate.CROWNQuery
