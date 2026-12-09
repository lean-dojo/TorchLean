/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Subprocess
public import TorchLeanTest.Harness.Process

/-!
# Exported capture modules compile

`torchlean.verify(..., export=path)` writes its capture document as a Lean `module` that embeds the
document and proves by kernel reduction that its artifact decodes and that the program of the
artifact, or of each block of a flow, passes `Program.check .reference`. The kernel unfolds the
importer and the checker there, so every definition they reach must have its body in what the
module imports. `run` exports three recorded capture documents with the package's `_export` and
compiles each module with `lean`:

* `tuple_ops.json`, a `torch.export` program;
* `platform.json`, a JAX flow;
* `moe.json`, a mixture of experts, large enough that compiling its literal needs more than Lean's
  default recursion depth.
-/

@[expose] public section

namespace TorchLeanTest.IR.Export
open TorchLean

/-- The recorded capture documents, each with the name of the module it is exported to. -/
def run.documents : List (System.FilePath × String) :=
  [("TorchLeanTest/IR/tuple_ops.json", "TupleOps"), ("TorchLeanTest/IR/platform.json", "Platform"),
    ("TorchLeanTest/IR/moe.json", "Moe")]

/-- The Python program that exports the capture document at its first argument as the module at
its second, with the package of the repository's `python` directory. -/
def run.exportProgram : String :=
  "import sys; from pathlib import Path; sys.path.insert(0, 'python'); import torchlean; \
  torchlean._export(Path(sys.argv[1]).read_text(), Path(sys.argv[2]))"

/-- Export each of `run.documents` into `Subprocess.directory "export"` and compile the module with
`$LEAN` against the built library on `LEAN_PATH`, both of which `lake test` sets. Skipped, saying
so, without `LEAN_PATH`. -/
def run : IO Unit := do
  if (← IO.getEnv "LEAN_PATH").isNone then
    IO.println "  export checks skipped: they need LEAN_PATH, which `lake test` and `lake env` set"
    return
  let lean ← Subprocess.command "LEAN" "lean"
  let directory := Subprocess.directory "export"
  IO.FS.createDirAll directory
  for (document, name) in run.documents do
    let module := directory / s!"{name}.lean"
    if ← module.pathExists then IO.FS.removeFile module
    discard <| Harness.Process.runChecked s!"export of {document}" "python3"
      #["-B", "-c", run.exportProgram, document.toString, module.toString]
    discard <| Harness.Process.runChecked s!"the export of {document}" lean #[module.toString]
    IO.println s!"  {document}: its exported module {module} compiles"

end TorchLeanTest.IR.Export
