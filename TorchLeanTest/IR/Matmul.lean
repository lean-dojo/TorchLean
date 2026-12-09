/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Artifact
public import TorchLean.NN.IR.OpContracts
public import TorchLean.NN.Subprocess
public import TorchLeanTest.IR.Capture

/-!
# Matrix products of the captures

The captures and the ONNX bridge read the record of `Op.matmul` off the operand shapes and the
result shape that the framework computed (`_matmul` in `python/torchlean/_artifact.py`). Lean's
rule for that shape is `IR.inferMatmulOutShape`. `run` lowers one capture node per case, a product
of two inputs, and checks that Lean loads the artifact with the operand ports and the result port
of the rule: matrices over equal, broadcast and empty batches, a vector on either side and on
both, and empty matrix and inner axes. The lowering must reject a scalar operand, unequal inner
extents and a result batch other than the broadcast of operand batches that broadcast, which Lean's
decoder accepts where it is larger, and Lean must reject a result whose batch the operand batches
do not broadcast to.
-/

@[expose] public section

namespace TorchLeanTest.IR.Matmul
open TorchLean

open Lean

/-- The directory of the op table that the lowering reads. -/
def workDir : System.FilePath := Subprocess.directory "matmul_capture_check"

/-- For each case `[a, b, out]` of the JSON list in the first argument, lower a capture node of
shape `out` that multiplies inputs of shapes `a` and `b`, and print one line: the artifact, or the
lowering's rejection. -/
def lowerScript : String := r#"import json, sys
sys.dont_write_bytecode = True
from torchlean._artifact import lower
from torchlean._table import op_table
for a, b, out in json.loads(sys.argv[1]):
    nodes = [{'id': 0, 'kind': 'input', 'shape': a, 'dtype': 'float32'},
             {'id': 1, 'kind': 'input', 'shape': b, 'dtype': 'float32'},
             {'id': 2, 'kind': 'matmul', 'shape': out, 'dtype': 'float32', 'parents': [0, 1]}]
    try:
        print(json.dumps({'artifact': lower(nodes, [0, 1], [2], op_table())[0]}))
    except NotImplementedError as error:
        print(json.dumps({'refused': str(error)}))
"#

/-- Products that `IR.inferMatmulOutShape` accepts: equal, broadcast and empty batches, a vector
on either side and on both, and empty matrix and inner axes. -/
def accepted : List (Shape × Shape) :=
  [([2, 3, 4, 5], [2, 3, 5, 6]), ([1, 4, 5], [2, 5, 6]), ([3, 1, 4, 5], [2, 5, 6]),
   ([4, 5], [5, 6]), ([5], [2, 5, 6]), ([2, 4, 5], [5]), ([5], [5]), ([0, 2, 3], [3, 4]),
   ([1, 2, 3], [0, 3, 4]), ([2, 0], [0, 3]), ([0, 3], [3, 0]), ([0], [0, 2])]

/-- Products the lowering rejects, with their result shapes: a scalar operand, unequal inner
extents of matrices and of vectors, and result batches larger than the broadcast of the operand
batches, `[3]` of two empty batches and `[2]` of two batches `[1]`. -/
def refused : List (Shape × Shape × Shape) :=
  [([], [3], [3]), ([2, 3], [4, 5], [2, 5]), ([3], [4], []), ([1, 1], [1, 1], [3, 1, 1]),
   ([1, 4, 5], [1, 5, 6], [2, 4, 6])]

/-- A product whose result batch `[2]` the batch `[3]` of the right operand does not broadcast to,
which the lowering writes and Lean rejects. -/
def unbroadcast : Shape × Shape × Shape := ([2, 3, 4], [3, 4, 5], [2, 3, 5])

/-- The operand and result ports of the operator step of a lowered product, once Lean decodes
and loads its artifact. -/
def ports (artifact : Json) : Except String (List Port × List Port) := do
  let lowered ← IR.Artifact.ofJson artifact
  discard <| lowered.load .reference ⟨fun _ => none, fun _ => none⟩
  match (lowered.program.nodes[2]? : Option IR.Program.Typed) with
  | some ⟨.node (.op ⟨ins, outs, _⟩ _), _⟩ => pure (ins, outs)
  | _ => throw "step 2 is not an operator"

/-- Lower the products of `accepted`, `refused` and `unbroadcast` and check them as the module
documentation states. -/
def run : IO Unit := do
  IO.FS.createDirAll workDir
  let table := workDir / "op_table.json"
  IR.Capture.writeOpTable table
  let products ← accepted.mapM fun (a, b) => do
    let .ok out := IR.inferMatmulOutShape a b
      | throw <| IO.userError s!"matmul: Lean's rule refuses {a} and {b}"
    pure (a, b, out)
  let cases := products ++ refused ++ [unbroadcast]
  let out ← IR.Capture.runPython "matmul lowering"
    #["-c", lowerScript, (toJson (cases.map fun (a, b, c) => [a, b, c])).compress] table
  let lines := (out.splitOn "\n").filter (!·.isEmpty)
  unless lines.length == cases.length do
    throw <| IO.userError s!"matmul: {lines.length} lowerings for {cases.length} cases"
  for ((a, b, c), line) in cases.zip lines do
    let fail := fun (message : String) => IO.userError s!"matmul {a} by {b} to {c}: {message}"
    let json ← IO.ofExcept (Json.parse line)
    match (json.getObjVal? "artifact").toOption with
    | none =>
        unless refused.contains (a, b, c) &&
            (json.getObjValAs? String "refused").toOption.any (·.startsWith "matmul: ") do
          throw (fail s!"the lowering refuses it: {json}")
    | some artifact =>
        if refused.contains (a, b, c) then throw (fail "the lowering accepts it")
        match ports artifact, (a, b, c) == unbroadcast with
        | .ok (ins, outs), false =>
            unless ins == [.value a, .value b] && outs == [.value c] do
              throw (fail s!"Lean loads it with the ports {repr ins} and {repr outs}")
        | .ok _, true => throw (fail "Lean loads it")
        | .error message, false => throw (fail s!"Lean refuses it: {message}")
        | .error _, true => pure ()
  IO.println s!"matmul lowering: {products.length} products as Lean's rule gives them, \
    {refused.length + 1} refused"

end TorchLeanTest.IR.Matmul
