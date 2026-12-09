/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Json
public import TorchLean.Tensor.Layers.Linear
import Lean.Data.Json.Basic

/-!
# Linear layers from nested JSON arrays

Some importers read a model whose layer widths are not fixed in advance, such as a PINN that
takes its hidden widths from the checkpoint. This module reads such models from a state dict
stored as one JSON object of nested arrays (`Json.getObj?`). `parseIndexedKey` extracts the layer
index from a key such as `layers.3.weight`, and `inferMatrixDims` the dimensions of a matrix.
`linearLayers` reads the linear layers `layers.<i>.weight` and `layers.<i>.bias`, each tensor with
`TorchLean.Json.tensorOf` from JSON numbers whose `Float` is finite, and takes each layer's
widths from its weight matrix.
`LinearChain.ofLayers` then assembles the layers into a `LinearChain`, a stack whose type carries
its input and output widths.

Each entry is a decimal JSON number converted with `JsonNumber.toFloat`, so `linearLayers` is not
guaranteed to reproduce the original values bit for bit. For a bit-exact import use
`TorchLean.PyTorch.readState` in `TorchLean.NN.PyTorch.Import.State`, which reads a PyTorch
`state_dict` written as the words of each tensor into the tensors of a signature of names, shapes
and scalar types, or `TorchLean.PyTorch.loadStateDict`, which reads it into
`TensorPack α shapes`.
-/

@[expose] public section


namespace TorchLean
namespace PyTorch

open TorchLean.Tensor
open Lean
open Data
open Json

/-!
## Small parsing helpers used by shape-inferring importers

Some importers accept variable-width stacks, for example a PINN that reads its hidden widths from
the checkpoint, and infer layer indices and matrix dimensions from the JSON with these helpers.
`linearLayers` reads such a stack of linear layers with them.
-/

/--
Parse keys of the form `prefix ++ <nat> ++ suffix`, the number in its decimal spelling without
leading zeros, so each number has one key and the key spells the number back.

Example: `parseIndexedKey "layers." ".weight" "layers.3.weight" = some 3`, and `"layers.03.weight"`
gives `none`.
-/
def parseIndexedKey (pref suff key : String) : Option Nat :=
  if key.startsWith pref && key.endsWith suff then
    -- Convert slices to owned strings before measuring them, so the importer does not depend on
    -- slice-specific API details.
    let core : String := (key.drop pref.length).toString
    let slice : String := (core.take (core.length - suff.length)).toString
    slice.toNat?.filter fun n => toString n == slice
  else
    none

/--
Infer `(rows, cols)` for a JSON matrix encoded as an array of arrays.

The dimensions come from the outer length and the length of the first row, and an empty array gives
`(0, 0)`. Rows are not checked for equal length, so call sites that need it check it themselves.
-/
def inferMatrixDims : Json → Option (Nat × Nat)
  | Json.arr rows =>
      if rows.size = 0 then
        some (0, 0)
      else
        match rows[0]? with
        | some (Json.arr cols) => some (rows.size, cols.size)
        | _ => none
  | _ => none

/-- The linear layers of a state dict: for each `i` with a key `layers.<i>.weight`, in increasing
order, that matrix and the vector `layers.<i>.bias`, the matrix's rows and columns being the layer's
output and input widths. An error unless there is such a key, every entry is a JSON number whose
`Float` is finite, and each layer's input width is the previous layer's output width
(`linearLayers_chain`). The error for an entry names it, such as `layers.0.weight[1][2]`. -/
def linearLayers (sd : Std.TreeMap.Raw String Json) : Except String (Array (SomeLinear Float)) := do
  let indices := (sd.foldl (init := #[]) fun acc key _ =>
    match parseIndexedKey "layers." ".weight" key with
    | some i => acc.push i
    | none => acc).qsort (· < ·) |>.eraseReps
  if indices.isEmpty then
    throw "state dict: expected keys of the form layers.<i>.weight"
  let layers ← indices.mapM fun i => do
    let some w := sd.get? s!"layers.{i}.weight"
      | throw s!"state dict: missing key layers.{i}.weight"
    let some b := sd.get? s!"layers.{i}.bias"
      | throw s!"state dict: missing key layers.{i}.bias"
    let some (rows, cols) := inferMatrixDims w
      | throw s!"layers.{i}.weight: expected a matrix of numbers"
    let finite (ctx : String) (j : Json) : Except String Float := do
      let x ← TorchLean.Json.floatNumber ctx j
      unless x.isFinite do throw s!"JSON: {ctx}: expected a finite number, got {j}"
      pure x
    let weights ← TorchLean.Json.tensorOf finite s!"layers.{i}.weight"
      (.dim rows (.dim cols .scalar)) w
    let bias ← TorchLean.Json.tensorOf finite s!"layers.{i}.bias" (.dim rows .scalar) b
    pure
        ({ inDim := cols, outDim := rows, layer := { weight := weights, bias } } : SomeLinear Float)
  if ∀ i (h : i < layers.size - 1),
      (layers[i]'(by omega)).outDim = (layers[i + 1]'(by omega)).inDim then
    pure layers
  else
    throw s!"state dict: layer widths {layers.map fun l => (l.inDim, l.outDim)} do not chain"

/-- Each layer `linearLayers` returns takes the previous layer's outputs as its inputs. -/
theorem linearLayers_chain {sd : Std.TreeMap.Raw String Json} {layers : Array (SomeLinear Float)}
    (h : linearLayers sd = .ok layers) (i : Nat) (hi : i < layers.size - 1) :
    (layers[i]'(by omega)).outDim = (layers[i + 1]'(by omega)).inDim := by
  unfold linearLayers at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  split at h
  · simp [throw, throwThe, MonadExceptOf.throw] at h
  · split at h
    · cases h
    · split at h
      next hc =>
        cases h
        exact hc i hi
      next => simp [throw, throwThe, MonadExceptOf.throw] at h

/-!
## Linear chains

`LinearChain` is a nonempty stack of linear layers whose type carries its input and output widths,
for importers that lower one stack of layers along more than one route. `LinearChain.ofLayers`
builds it from layers in order, `LinearChain.layers` gives them back (`layers_ofLayers`) and
`LinearChain.map` converts the entries.
-/

/-- A nonempty stack of linear layers from `inDim` inputs to `outDim` outputs, each layer taking the
previous layer's outputs as its inputs. -/
inductive LinearChain (α : Type) [Storage α] : Nat → Nat → Type where
  /-- One layer. -/
  | last {inDim outDim : Nat} : Linear α inDim outDim → LinearChain α inDim outDim
  /-- A layer followed by a chain from its outputs. -/
  | cons {inDim mid outDim : Nat} : Linear α inDim mid → LinearChain α mid outDim →
      LinearChain α inDim outDim

namespace LinearChain

variable {α β : Type} [Storage α] [Storage β]

/-- The layers of a chain, in order. -/
def layers : {inDim outDim : Nat} → LinearChain α inDim outDim → Array (SomeLinear α)
  | _, _, .last l => #[⟨_, _, l⟩]
  | _, _, .cons l tail => #[⟨_, _, l⟩] ++ tail.layers

/-- The chain with every weight and bias entry converted by `f`. -/
def map (f : α → β) : {inDim outDim : Nat} → LinearChain α inDim outDim →
    LinearChain β inDim outDim
  | _, _, .last l => .last (l.map f)
  | _, _, .cons l tail => .cons (l.map f) (tail.map f)

/-- The chain of the layers `ls`, in order: an error when `ls` is empty or a layer's input width is
not the previous layer's output width. -/
def ofLayers : Array (SomeLinear α) → Except String (Σ inDim outDim, LinearChain α inDim outDim)
  | ⟨[]⟩ => .error "linear chain: no layers"
  | ⟨[l]⟩ => .ok ⟨l.inDim, l.outDim, .last l.layer⟩
  | ⟨l :: rest@(_ :: _)⟩ =>
      match ofLayers ⟨rest⟩ with
      | .error e => .error e
      | .ok ⟨mid, outDim, tail⟩ =>
          if h : l.outDim = mid then
            .ok ⟨l.inDim, outDim, .cons (h ▸ l.layer) tail⟩
          else
            .error s!"linear chain: a layer with {l.outDim} outputs before one with {mid} inputs"

/-- `ofLayers` keeps the layers: the chain it returns has the layers `ls`, in order. -/
theorem layers_ofLayers :
    ∀ {ls : Array (SomeLinear α)} {c : Σ inDim outDim, LinearChain α inDim outDim},
      ofLayers ls = .ok c → c.2.2.layers = ls
  | ⟨[]⟩, _, h => by simp [ofLayers] at h
  | ⟨[l]⟩, c, h => by
      simp only [ofLayers, Except.ok.injEq] at h
      subst h
      rfl
  | ⟨l :: m :: rest⟩, c, h => by
      simp only [ofLayers] at h
      split at h
      · cases h
      · next mid outDim tail hr =>
          split at h
          · next hl =>
              cases h
              obtain ⟨inDim, outL, layer⟩ := l
              dsimp only at hl
              subst hl
              simp [layers, layers_ofLayers hr]
          · cases h

end LinearChain

end PyTorch
end TorchLean
