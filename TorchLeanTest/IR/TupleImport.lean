/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Loaded
public import TorchLean.Tensor.Sort
public import TorchLean.Verify.Capture
public import TorchLeanTest.Harness

/-!
# Tuple-valued operators through TorchLean IR

Two recorded capture documents, each holding its input and the framework's outputs as bit
patterns:

* `top_k.json`: `jax.lax.top_k(x, 2)` of a binary32 matrix of shape `[2, 5]` whose second row
  holds `6` twice, captured by `torchlean`'s JAX import under JAX 0.11.1;
* `tuple_ops.json`: a module returning both results of `torch.topk(x, 2)`,
  `torch.sort(x, dim=1, stable=True)`, `torch.cummax(x, 1)` and `torch.frexp(x)` of a binary32
  matrix of shape `[2, 5]`, captured with `torch.export` by `torchlean`'s PyTorch import under
  PyTorch 2.13.

* Each pair of outputs comes from a single step whose operator appears in no other step: the
  first is output 0 of that step, and the second is its output 1 or the `Op.encodeIndex` of it.
* Lean's reference execution of each artifact reproduces the framework's outputs bit for bit.
* JAX's top-k is `Tensor.topk` of the input along the last axis, the two `6`s in input order.
-/

@[expose] public section

namespace TorchLeanTest.IR.TupleImport
open TorchLean

open Lean TorchLean.Tensor

/-- The recorded JAX capture of `lax.top_k`. -/
def topKPath : System.FilePath := "TorchLeanTest/IR/top_k.json"

/-- The recorded `torch.export` capture of `topk`, `sort`, `cummax` and `frexp`. -/
def tupleOpsPath : System.FilePath := "TorchLeanTest/IR/tuple_ops.json"

/-- The bit patterns of each tensor of an array field. -/
def wordsOf (json : Json) (field : String) : Except String (Array (Array Nat)) := do
  (← (← json.getObjVal? field).getArr?).mapM fun tensor => do
    (← (← tensor.getObjVal? "bits").getArr?).mapM fun word => word.getNat?

/-- Whether `values` and `other` are the results of one operator step of `program` whose operator
appears in no other step: `values` is its output 0, and `other` its output 1 or an
`Op.encodeIndex` of that output. -/
def onePair (program : IR.Program) (values other : IR.Ref) : Bool :=
  match program.nodes[values.node]? with
  | some ⟨.node (.op operator _), _⟩ =>
      let second : IR.Ref := { node := values.node, out := 1 }
      let encoded := match program.nodes[other.node]? with
        | some ⟨.node (.op ⟨_, _, .encodeIndex ..⟩ inputs), _⟩ =>
            other.out == 0 && inputs == #[second]
        | _ => false
      let steps := program.nodes.filter fun
        | ⟨.node (.op step _), _⟩ => step == operator
        | _ => false
      values.out == 0 && (other == second || encoded) && steps.size == 1
  | _ => false

/-- Load the capture document at `path`, check that its outputs are pairs of results of one step
each (`onePair`) and that Lean's reference execution of its artifact on its arguments reproduces
the framework's outputs bit for bit, and return the bit patterns of the arguments and the outputs.
The outputs are compared twice: as results by `Capture.check`, and as the outputs its report
serializes, which that check does not read back. -/
def check (path : System.FilePath) : IO (Array (Array Nat) × Array (Array Nat)) := do
  let document ← Json.readFile path
  let (program, _) ← IO.ofExcept (IR.load document)
  let outputs := program.outputs
  let pairs := (List.range (outputs.size / 2)).map fun i => (outputs[2 * i]?, outputs[2 * i + 1]?)
  unless outputs.size % 2 == 0 && pairs.all fun
      | (some values, some other) => onePair program values other
      | _ => false do
    throw <| IO.userError s!"{path}: the outputs {repr outputs} are not pairs of one step's results"
  let report := Capture.check document #["types", "execute", "compare"] (bitwise := true)
  unless report.getObjValAs? Bool "ok" == .ok true do
    throw <| IO.userError s!"{path}: the checks failed: {report.compress}"
  let lean ← IO.ofExcept (wordsOf report "outputs")
  let reference ← IO.ofExcept (wordsOf document "reference_outputs")
  unless lean == reference do
    throw <| IO.userError s!"{path}: Lean's outputs {lean} are not the capture's {reference}"
  pure (← IO.ofExcept (wordsOf document "arguments"), lean)

/-- Check both capture documents, and that JAX's top-k is `Tensor.topk` of its input. -/
def run : IO Unit := do
  let (arguments, jax) ← check topKPath
  discard <| check tupleOpsPath
  let some input := arguments[0]? | throw <| IO.userError s!"{topKPath}: no argument"
  let x : Tensor Float32 [2, 5] := Tensor.ofFlatFn fun ⟨index, _⟩ =>
    Float32.ofBits input[index]!.toUInt32
  let (values, positions) := Tensor.topk x 2 (1 : Fin 2) (by decide)
  let expected := #[values.toArray.map fun v : Float32 => v.toBits.toNat,
    positions.toArray.map Fin.val]
  unless jax == expected do
    throw <| IO.userError s!"{topKPath}: JAX's outputs {jax} are not Tensor.topk's {expected}"

end TorchLeanTest.IR.TupleImport
