/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.JSON
public import TorchLean.Tensor.Layers.Linear

/-! # Shape-checked decoding of exact rational parameters

The readers shared by the exact certificate formats (`TorchLean.Verify.Monotonicity.JSON`,
`TorchLean.Verify.Certificate.CROWNQuery.JSON`): vectors, linear layers and chains of linear and
ReLU layers whose numbers are integer or fraction strings, read as exact rationals with no
floating-point conversion. A vector must have the length its layer's input dimension requires, and
each layer's input dimension is the output dimension of the layer before it, so a decoded chain is
well typed. -/

@[expose] public section

namespace TorchLean.Certificate.RationalJson

open Lean

/-- Decode a JSON array of exactly `n` integer or fraction strings, such as `"-3"` and `"5/2"`,
into rationals with no floating-point conversion: `Json.tensorOf` with the exact reader
`Json.parseRatString`. An error names the entry it rejects by its index after `ctx`, such as
`rational vector[1]`. -/
def decodeVector (n : Nat) (j : Json) (ctx : String := "rational vector") :
    Except String (Tensor ℚ [n]) :=
  TorchLean.Json.tensorOf
    (fun ctx x => do
      (TorchLean.Json.parseRatString (← TorchLean.Json.string ctx x)).mapError
        (s!"JSON: {ctx}: " ++ ·))
    ctx [n] j

/-- Decode a linear layer from `"weights"`, an array of rows of `n` entries each, and `"bias"`, one
entry per row, so the output dimension is the number of rows. An error names the entry it rejects,
such as `weights[1][0]` or `bias[2]`. -/
def decodeLinear (n : Nat) (j : Json) : Except String (Σ m : Nat, Linear ℚ n m) := do
  let rows ← (← (← j.getObjVal? "weights").getArr?).mapIdxM fun i row =>
    decodeVector n row s!"weights[{i}]"
  let bias ← decodeVector rows.size (← j.getObjVal? "bias") "bias"
  return ⟨rows.size, ⟨Tensor.stackLeading (fun i => rows[i]), bias⟩⟩

/-- Decode one layer of input dimension `n` by its `kind`: a `linear` layer reads `decodeLinear`
and is built by `linear`, a `relu` layer keeps the dimension and is built from its object by
`relu`, and any other `kind` is rejected. -/
def layerOfJson {Chain : Nat → Nat → Type}
    (linear : {n m : Nat} → Linear ℚ n m → Except String (Chain n m))
    (relu : (n : Nat) → Json → Except String (Chain n n)) (n : Nat) (j : Json) :
    Except String (Σ m : Nat, Chain n m) := do
  match ← (← j.getObjVal? "kind").getStr? with
  | "linear" =>
      let ⟨m, layer⟩ ← decodeLinear n j
      return ⟨m, ← linear layer⟩
  | "relu" => return ⟨n, ← relu n j⟩
  | kind => throw s!"unsupported layer kind: {kind}"

/-- Decode a nonempty list of layers (`layerOfJson linear relu`) into a chain: each layer's output
dimension is the next layer's input dimension, and `comp` joins the decoded layers. -/
def decodeChain {Chain : Nat → Nat → Type}
    (linear : {n m : Nat} → Linear ℚ n m → Except String (Chain n m))
    (relu : (n : Nat) → Json → Except String (Chain n n))
    (comp : {n m k : Nat} → Chain n m → Chain m k → Chain n k) (n : Nat) :
    List Json → Except String (Σ m : Nat, Chain n m)
  | [] => .error "expected at least one layer"
  | j :: rest => do
      let ⟨m, first⟩ ← layerOfJson linear relu n j
      match rest with
      | [] => return ⟨m, first⟩
      | _ :: _ =>
          let ⟨k, tail⟩ ← decodeChain linear relu comp m rest
          return ⟨k, comp first tail⟩

end TorchLean.Certificate.RationalJson
