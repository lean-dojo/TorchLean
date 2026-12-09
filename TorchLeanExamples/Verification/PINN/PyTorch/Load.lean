/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.PyTorch.Import
public import TorchLeanExamples.Verification.PINN.Architecture
import Std.Data.TreeMap.Raw.Basic
import Lean.Data.Json.Basic

/-!
# PINN PyTorch Checkpoint Loading

PINN weight import (JSON → typed tensors).

The loading half of the PINN PyTorch bridge works in three steps:

- read a PyTorch-style state dictionary encoded as JSON,
- parse each weight matrix and bias vector into a `Tensor Float ...` whose shape is inferred and
  checked,
- make the layers one `LinearChain`, whose type carries the input and output widths, and read the
  optional activation metadata; `Checkpoint.arch` reads the TorchLean `Architecture` off the chain.

The tensor reader `TorchLean.Json.tensorOf` lives in `TorchLean/NN/Json.lean`, and the layer
helpers (`linearLayers`, …) and `LinearChain` in `TorchLean/NN/PyTorch/Import.lean`.
-/

@[expose] public section


namespace TorchLeanExamples.Verification.PINN.PyTorch.Load
open TorchLean
open TorchLeanExamples.Verification.PINN.Architecture

open TorchLean.Tensor
open Lean Data Json

open PyTorch

/-- A parsed PINN state dict: its linear layers as one chain from `inputDim` inputs to `outputDim`
outputs, and the hidden activation between consecutive layers. The architecture is read off the
chain (`Checkpoint.arch`). -/
structure Checkpoint where
  /-- Input width of the first layer. -/
  inputDim : Nat
  /-- Output width of the last layer. -/
  outputDim : Nat
  /-- The layers, in order, with weights shaped as PyTorch stores `Linear.weight`. -/
  layers : LinearChain Float inputDim outputDim
  /-- Hidden activation between consecutive layers. -/
  activation : HiddenActivation

/-!
## Activation metadata

Python training scripts often record which nonlinearity they used, and the loader reads it as
optional metadata under `meta.activation`. A missing value selects `tanh`, and an unrecognized
one rejects the checkpoint so that a network with another nonlinearity is never bounded as a
tanh network.
-/

namespace Checkpoint

/-- The architecture of a checkpoint, read off its chain: the input width, the output width of
every layer but the last as the hidden widths, the output width and the activation. -/
def arch (sd : Checkpoint) : Architecture :=
  { inputDim := sd.inputDim
    hiddenDims := (sd.layers.layers.map (·.outDim)).pop
    outputDim := sd.outputDim
    activation := sd.activation }

/--
Parse the optional activation metadata `meta.activation`, selecting `tanh` when `meta` or its
`activation` field is absent.

A present value must be a string naming `tanh`, `relu` or `sin` (also spelled `sine` or
`siren`), in any letter case. Anything else, including a `meta` value that is not an object,
gives `none`, which makes `TorchLeanExamples.Verification.PINN.PyTorch.Load.Checkpoint.ofJson?`
fail.
-/
def parseActivation (metaOpt : Option Json) : Option HiddenActivation :=
  match metaOpt with
  | none => some HiddenActivation.tanh
  | some (Json.obj metaObj) =>
    match metaObj.get? "activation" with
    | none => some HiddenActivation.tanh
    | some (Json.str s) =>
      match s.toLower with
      | "tanh" => some HiddenActivation.tanh
      | "relu" => some HiddenActivation.relu
      | "sin" | "sine" | "siren" => some HiddenActivation.sin
      | _ => none
    | some _ => none
  | some _ => none

end Checkpoint

/--
Load a PINN state dict, inferring each layer's `(outDim, inDim)` from the shape of its JSON
weight matrix so that the hidden widths are arbitrary.

Expected keys:

- `layers.<i>.weight` and `layers.<i>.bias` for each layer index `i`
- optional `meta.activation`, read by `parseActivation`, which rejects unsupported
  values

The layers become one chain (`LinearChain.ofLayers`). The result is `none` when the JSON is not
an object, `linearLayers` rejects the state dict or the activation is unsupported. `linearLayers`
rejects a state dict with no `layers.<i>.weight` key, a missing bias, a tensor that fails to parse,
an entry that is not finite or a layer whose input width is not the previous layer's output width.
-/
def Checkpoint.ofJson? (j : Json) : Option Checkpoint := do
  let o ← j.getObj?.toOption
  let ⟨inputDim, outputDim, layers⟩ ←
    (linearLayers o >>= fun layers => LinearChain.ofLayers layers).toOption
  let activation ← parseActivation (o.get? "meta")
  pure { inputDim, outputDim, layers, activation }

end TorchLeanExamples.Verification.PINN.PyTorch.Load
