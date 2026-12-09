/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Certificate.AbCROWNLeaf

/-!
# The α,β-CROWN exporter at the leaf checker

`scripts/verification/abcrown/export_leaf_artifact.py` converts a raw leaf dump into the artifact
that `Certificate.AbCROWNLeaf.check` reads. The checker compares the exact rational values of the
decimals, so the exporter must pass every number through unchanged. `run` exports each dump of
`cases` with `python3` and checks the checker's verdict on the exported artifact:

- a leaf ending at `1.0000000000000001` in the root `[0, 1]`, and one ending at `2 ^ 53 + 1` in
  the root `[0, 2 ^ 53]`, escape the root, although both endpoints round to the root's in binary64;
- `lb = [10 ^ 308, 2]` clears `threshold = [-10 ^ 308, 1]`, although the binary64 difference at
  the first coordinate overflows;
- a single leaf `[0, 1]` that records the root `[0, 2]` leaves `(1, 2]` uncovered, as the same
  leaf in a list does, and a single leaf takes the dump's `default_threshold`;
- dumps whose bounds are booleans or numeric strings are rejected by the exporter.
-/

@[expose] public section

namespace TorchLeanTest.Verification.AbCROWNExport


/-- A case: its name, the raw dump, and the text the checker's report on the export must contain,
or `none` when the exporter must reject the dump. -/
abbrev Case := String × String × Option String

/-- The rejection of a leaf that escapes the root. -/
def escapes : Option String := some "box escapes the root region"

/-- The rejection of leaves that do not cover the root. -/
def uncovered : Option String := some "the leaf boxes do not cover the root box"

/-- The acceptance line. -/
def consistent : Option String := some "[artifact] consistent: the leaves cover the root"

/-- The dumps and their expected verdicts. -/
def cases : List Case :=
  [ ("escaping decimal", r#"{"root": {"lo": [0], "hi": [1]}, "leaves": [
      {"lo": [0], "hi": [1.0000000000000001], "lb": [1], "threshold": [0]}]}"#, escapes)
  , ("escaping integer", r#"{"root": {"lo": [0], "hi": [9007199254740992]}, "leaves": [
      {"lo": [0], "hi": [9007199254740993], "lb": [1], "threshold": [0]}]}"#, escapes)
  , ("overflowing margin", r#"{"root": {"lo": [0], "hi": [1]}, "leaves": [
      {"lo": [0], "hi": [1], "lb": [1e308, 2], "threshold": [-1e308, 1]}]}"#, consistent)
  , ("single leaf in a larger root", r#"{"root": {"lo": [0], "hi": [2]},
      "lo": [0], "hi": [1], "lb": [1], "threshold": [0]}"#, uncovered)
  , ("listed leaf in a larger root", r#"{"root": {"lo": [0], "hi": [2]}, "leaves": [
      {"lo": [0], "hi": [1], "lb": [1], "threshold": [0]}]}"#, uncovered)
  , ("single leaf with a default threshold", r#"{"root": {"lo": [0], "hi": [1]},
      "default_threshold": [0], "x_L": [0], "x_U": [1], "lb": [1]}"#, consistent)
  , ("boolean bound", r#"{"root": {"lo": [0], "hi": [1]}, "leaves": [
      {"lo": [0], "hi": [true], "lb": [1], "threshold": [0]}]}"#, none)
  , ("numeric string bound", r#"{"root": {"lo": [0], "hi": [1]}, "leaves": [
      {"lo": [0], "hi": [1], "lb": ["2"], "threshold": [0]}]}"#, none) ]

/-- Export every dump of `cases` and require its verdict. -/
def run : IO Unit := IO.FS.withTempDir fun directory => do
  for (name, dump, expected) in cases do
    let input := directory / "raw.json"
    let output := directory / "artifact.json"
    if ← output.pathExists then IO.FS.removeFile output
    IO.FS.writeFile input dump
    let exported ← IO.Process.output
      { cmd := "python3", cwd := some "."
        args := #["-B", "scripts/verification/abcrown/export_leaf_artifact.py",
          "--input", input.toString, "--out", output.toString] }
    match expected with
    | none =>
      unless exported.exitCode == 2 && exported.stderr.contains "expected number" do
        throw <| IO.userError s!"{name}: the exporter did not refuse the dump\n{exported.stderr}"
    | some line =>
      unless exported.exitCode == 0 do
        throw <| IO.userError s!"{name}: the exporter failed\n{exported.stderr}"
      let report ← TorchLean.Certificate.AbCROWNLeaf.check output.toString
      let text := "\n".intercalate (report.lines.toList ++ report.rejection.toList)
      unless text.contains line do
        throw <| IO.userError s!"{name}: the report does not say \"{line}\"\n{text}"
  IO.println s!"  α,β-CROWN exporter: {cases.length} dumps give the checker's verdicts"

end TorchLeanTest.Verification.AbCROWNExport
