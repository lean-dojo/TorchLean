/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Lean.Data.Json.Parser
public import TorchLean.NN.PyTorch.Import
public import TorchLean.NN.PyTorch.Import.State
public import TorchLean.Tensor.Datatype
public import TorchLeanExamples.Interop.PyTorch.Roundtrip
public import TorchLeanTest.Harness
public meta import TorchLean.NN.PyTorch.Import

/-!
# PyTorch round trip against recorded outputs

The test loads the checked-in MLP, CNN and transformer state dicts with
`TorchLean.PyTorch.loadStateDict` into the `nn` models of
`TorchLeanExamples/Interop/PyTorch/Roundtrip.lean`, using the parameter names listed there, and
evaluates them in `Float` on that example's fixed inputs. `pytorchOutputs` holds the outputs of the
PyTorch module defined in the script that wrote each state dict, with the state dict loaded by
`torchlean.state.read` and evaluated in float64 on the same inputs, recorded once. The round trip is
tested on these three models, not proved. `PyTorch.linearLayers` takes a layer number only in its
decimal spelling without leading zeros. A document of float32, int64 and Boolean entries is read
with `PyTorch.readState` and written back with `PyTorch.writeState`, and the writers' rejections of
repeated or missing names are checked by evaluation.
-/

@[expose] public section

open Lean
open TorchLean.Tensor

namespace TorchLeanTest
open TorchLean
namespace Interop.PyTorchRoundtrip

/-- The entry of `TorchLeanExamples.Interop.PyTorch.Roundtrip.mlpOutput`, the Lean output of the MLP
fixture at `[0.5, 0.8]`. -/
def leanMLP : IO (Array Float) := do
  let y ← TorchLeanExamples.Interop.PyTorch.Roundtrip.mlpOutput
  pure #[Tensor.getScalar y ⟨0, by decide⟩]

/-- The two entries of `TorchLeanExamples.Interop.PyTorch.Roundtrip.cnnOutput`, the Lean output of
the CNN fixture at the input `1..64`. -/
def leanCNN : IO (Array Float) := do
  let y ← TorchLeanExamples.Interop.PyTorch.Roundtrip.cnnOutput
  pure #[Tensor.getScalar y ⟨0, by decide⟩, Tensor.getScalar y ⟨1, by decide⟩]

/-- The two entries of `TorchLeanExamples.Interop.PyTorch.Roundtrip.transformerOutput`, the Lean
output of the encoder fixture at `[[1.5, 1.5]]`. -/
def leanTransformer : IO (Array Float) := do
  let y ← TorchLeanExamples.Interop.PyTorch.Roundtrip.transformerOutput
  pure #[Tensor.get2 y ⟨0, by decide⟩ ⟨0, by decide⟩,
    Tensor.get2 y ⟨0, by decide⟩ ⟨1, by decide⟩]

/-- PyTorch's float64 outputs of the MLP, CNN and transformer reference modules, flattened, from
`model(x).flatten().tolist()` with torch 2.13.0. -/
def pytorchOutputs : List (String × Array Float) :=
  [("mlp", #[0.9999999112061961]), ("cnn", #[0.9999618741736017, 0.5000140904038091]),
    ("transformer", #[0.9999983489980666, -0.9999983489980665])]

/-- The layer widths `PyTorch.linearLayers` reads from the JSON state dict `json`, or its error. -/
def layerWidths (json : String) : Except String (Array (Nat × Nat)) := do
  let some sd := (Json.parse json).toOption.bind (·.getObj?.toOption) | throw "not an object"
  let layers ← PyTorch.linearLayers sd
  pure (layers.map fun l => (l.inDim, l.outDim))

/-! A layer number has one key, its decimal spelling without leading zeros: `layers.01.weight` is
not a numbered key, so a state dict with only such keys has no layers, and next to `layers.1` it
is not read as a second spelling of layer 1. -/

#guard PyTorch.parseIndexedKey "layers." ".weight" "layers.10.weight" == some 10
#guard PyTorch.parseIndexedKey "layers." ".weight" "layers.0.weight" == some 0
#guard PyTorch.parseIndexedKey "layers." ".weight" "layers.01.weight" == none
#guard PyTorch.parseIndexedKey "layers." ".weight" "layers.1_0.weight" == none
#guard match layerWidths "{\"layers.01.weight\": [[1, 2]], \"layers.01.bias\": [0]}" with
  | .error e => e == "state dict: expected keys of the form layers.<i>.weight"
  | .ok _ => false
#guard match layerWidths
    "{\"layers.1.weight\": [[1, 2]], \"layers.1.bias\": [0], \"layers.01.weight\": [[1]]}" with
  | .ok widths => widths == #[(2, 1)]
  | .error _ => false

/-! An entry is a JSON number: a string holding one is rejected, as is a number whose `Float` is
infinite, and the error names the entry. Lean's JSON reader keeps `1e400` as its 401 digits. -/

#guard match layerWidths "{\"layers.0.weight\": [[\"1\"]], \"layers.0.bias\": [0]}" with
  | .error e => e == "JSON: layers.0.weight[0][0]: expected number, got \"1\""
  | .ok _ => false
#guard match layerWidths "{\"layers.0.weight\": [[1]], \"layers.0.bias\": [1e400]}" with
  | .error e => e == "JSON: layers.0.bias[0]: expected a finite number, got 1" ++ "".pushn '0' 400
  | .ok _ => false

/-! A signature can mix scalar types. `mixedSignature` holds a float32 weight, the int64
`num_batches_tracked` of a batch norm and a Boolean mask, which `torchlean.state.document` writes
into one document, `mixedDocument`. `PyTorch.readState` reads every entry's `words` back as
written, and `PyTorch.writeState` writes the same document. The writers reject a signature or a
list of names that repeats a name, and `PyTorch.stateDict` rejects a list of names shorter than the
state (it used to write only the first entries). -/

/-- A float32 weight of shape `[2]`, an int64 counter and a Boolean mask of shape `[2]`. -/
def mixedSignature : List PyTorch.StateEntry :=
  [⟨"fc.weight", [2], Float32⟩,
    { name := "bn.num_batches_tracked", shape := [], scalar := BitVec 64,
      encoding := .integer true 64 },
    ⟨"mask", [2], Bool⟩]

/-- The document `torchlean.state.document` writes for the binary32 weights `1.0` and `-0.0`, the
counter `-1` and the mask `true, false`. -/
def mixedDocument : String :=
  "{\"format\": \"torchlean.state\", \"entries\": {" ++
    "\"fc.weight\": {\"dtype\": \"float32\", \"shape\": [2], " ++
    "\"words\": [1065353216, 2147483648]}, " ++
    "\"bn.num_batches_tracked\": {\"dtype\": \"int64\", \"shape\": [], " ++
    "\"words\": [18446744073709551615]}, " ++
    "\"mask\": {\"dtype\": \"bool\", \"shape\": [2], \"words\": [1, 0]}}}"

/-- The weight words, the counter and the mask read from `mixedDocument`, and whether
`PyTorch.writeState` writes that document back. -/
def mixedRead : Except String (Array UInt32 × Int × Array Bool × Bool) := do
  let json ← Json.parse mixedDocument
  let state ← PyTorch.readState mixedSignature json
  let (weight, counter, mask, _) := state
  let written ← PyTorch.writeState mixedSignature state
  pure ((Tensor.to weight (Array Float32)).map Float32.toBits,
    (Tensor.getFlat counter ⟨0, by decide⟩).toInt, Tensor.to mask (Array Bool),
    written.compress == json.compress)

/-- `mixedSignature` with an unsigned counter, which the int64 entry does not fit. -/
def unsignedSignature : List PyTorch.StateEntry :=
  mixedSignature.set 1
    { name := "bn.num_batches_tracked", shape := [], scalar := BitVec 64,
      encoding := .integer false 64 }

/-- Two entries named `w`. -/
def repeatedSignature : List PyTorch.StateEntry :=
  [⟨"w", [1], Float32⟩, ⟨"w", [1], Float32⟩]

/-- The binary32 values `1.0` and `2.0` as a pack of two tensors of shape `[1]`. -/
def twoTensors : TensorPack Float32 [[1], [1]] :=
  .cons [1.0] (.cons [2.0] .nil)

/-- Fail with `message` unless `result` is the error `expected`. -/
def expectError {β : Type} (message : String) (result : Except String β) (expected : String) :
    IO Unit :=
  match result with
  | .error e => unless e == expected do throw <| IO.userError s!"{message}: the error {e}"
  | .ok _ => throw <| IO.userError s!"{message}: no error"

/-- The reads and writes of `mixedSignature`, the int64 word read at the uint64 signature, the
rejections of repeated and missing names, and the round trip of `twoTensors`. -/
def checkStates : IO Unit := do
  match mixedRead with
  | .ok result =>
    unless result == (#[1065353216, 2147483648], -1, #[true, false], true) do
      throw <| IO.userError s!"pytorch_state: the mixed document reads as {repr result}"
  | .error e => throw <| IO.userError s!"pytorch_state: the mixed document: {e}"
  expectError "pytorch_state: uint64 counter"
    (Json.parse mixedDocument >>= PyTorch.readState unsignedSignature)
    ("PyTorch state: dtype mismatch for bn.num_batches_tracked: copying a " ++
      "param with dtype int64 from checkpoint, the dtype in current model is uint64.")
  expectError "pytorch_state: repeated signature"
    (PyTorch.writeState repeatedSignature
      ((([1.0] : Tensor Float32 [1]), ([2.0] : Tensor Float32 [1]), PUnit.unit) :
        PyTorch.State repeatedSignature))
    "PyTorch state: Repeated key(s) for state_dict: \"w\"."
  expectError "pytorch_state: one name for two tensors" (PyTorch.stateDict ["w"] twoTensors)
    "PyTorch state: 1 name(s) for 2 tensor(s)."
  expectError "pytorch_state: repeated names" (PyTorch.stateDict ["w", "w"] twoTensors)
    "PyTorch state: Repeated key(s) for state_dict: \"w\"."
  match PyTorch.stateDict ["w", "b"] twoTensors >>=
      PyTorch.loadStateDict (α := Float32) [[1], [1]] ["w", "b"] with
  | .ok pack =>
    unless (Tensor.to (pack.get ⟨1, by decide⟩) (Array Float32)).map Float32.toBits ==
        #[0x40000000] do
      throw <| IO.userError "pytorch_state: the second tensor of twoTensors changed"
  | .error e => throw <| IO.userError s!"pytorch_state: twoTensors: {e}"
  IO.println "pytorch_state: mixed dtypes read and written back, repeated and missing names refused"

/-- Compare `leanMLP`, `leanCNN` and `leanTransformer` with `pytorchOutputs` within `2e-5` per
entry, and run `checkStates`. -/
def run : IO Unit := do
  checkStates
  for ((label, expected), lean) in pytorchOutputs.zip [leanMLP, leanCNN, leanTransformer] do
    let got ← lean
    unless got.size == expected.size do
      throw <| IO.userError
        s!"pytorch_roundtrip: {label} has {got.size} outputs, not {expected.size}"
    for (x, y) in got.zip expected do
      Harness.assertApprox s!"pytorch_roundtrip: {label}" x y 2e-5
  IO.println "pytorch_roundtrip: the three state dicts give PyTorch's recorded outputs"

end Interop.PyTorchRoundtrip
end TorchLeanTest
