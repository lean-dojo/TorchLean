/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Lean.Data.Json.FromToJson.Basic
public import TorchLean.NN.Subprocess
public import TorchLean.NN.Trainer.StepLog
public import TorchLean.NN.Data.Loader
public import TorchLeanTest.Harness

/-!
# The per-update log against CPython's JSON reader

`Trainer.StepLog` writes an update line, an evaluation line and `result.json` for binary64 values
that Lean's `toString` would cut to six places after the point (small, large, subnormal and
negative values, and values with seventeen significant digits). CPython's `json` module, whose
float reader rounds correctly, reads both files back, and every number must have the bits of the
value written, the update line's `loss_bits` included. A NaN and an infinity must come back as the
strings `"NaN"` and `"inf"`. An evaluation without fields is the line `{"step": n}`, and an update
time recorded by the caller (`StepLog.record`) is an `update_ms` line. `result.json` counts the
timed updates, and a run within its warm-up writes `null` for the median. `Data.readBatchOrder`
with `rows?` refuses an index past the data's samples.
-/

@[expose] public section

open Lean

namespace TorchLeanTest
open TorchLean

namespace Interop.StepLog

/-- The scratch directory of the check. -/
def workDir : System.FilePath :=
  Subprocess.directory "step_log_parity"

/-- The finite values written. -/
def values : Array Float :=
  #[0.000467123456789, 1.1763999862134729e-6, 91.38, 0.1, 2.302485, -0.0, 0.0, 1e20,
    5e-324, 1.7976931348623157e308, -3.25, 0.0004672, 2.2250738585072014e-308, 1.0 / 3.0]

/-- The Python program: it prints, for every number of the evaluation line and of `result.json`,
the bits of the binary64 value CPython reads, and the update line's loss bits and loss. -/
def script : String := r#"
import json, struct, sys
d = sys.argv[1]
lines = [json.loads(l) for l in open(d + "/log.jsonl")]
bits = lambda x: struct.unpack("<Q", struct.pack("<d", x))[0]
update, evaluation = lines[0], lines[1]
result = json.load(open(d + "/result.json"))
n = len([k for k in evaluation if k.startswith("v")])
print(json.dumps({
    "eval": [bits(evaluation["v%d" % i]) for i in range(n)],
    "result": [bits(result["v%d" % i]) for i in range(n)],
    "loss": bits(update["loss"]), "loss_bits": update["loss_bits"],
    "nan": evaluation["nan"], "inf": evaluation["inf"],
    "empty": lines[2] == {"step": 2}, "record": lines[3] == {"step": 3, "update_ms": 2.5},
    "timed": result["timed_updates"], "warm": json.load(open(d + "/warm/result.json"))}))
"#

/-- Run the check. -/
def run : IO Unit := do
  IO.FS.createDirAll workDir
  let log ← Trainer.StepLog.open (workDir / "metrics") (warmup := 0)
  let loss := values[0]!
  let _ ← log.update 0 (pure loss)
  let fields := values.toList.zipIdx.map fun (x, i) => (s!"v{i}", x)
  log.eval 1 (fields ++ [("nan", 0.0 / 0.0), ("inf", 1.0 / 0.0)])
  log.eval 2 []
  log.record 2 2.5
  log.finish "step_log_parity" 1 fields
  -- A run within its warm-up has no timed update and no median.
  let warm ← Trainer.StepLog.open (workDir / "metrics" / "warm") (warmup := 5)
  let _ ← warm.update 0 (pure loss)
  warm.finish "step_log_parity" 1 []
  IO.FS.writeFile (workDir / "step_log.py") script
  let json ← Subprocess.runJson (ctx := "step_log_parity") (cmd := "python3")
    (args := #[(workDir / "step_log.py").toString, (workDir / "metrics").toString])
  let expected := values.map (·.toBits.toNat)
  let eval ← IO.ofExcept (json.getObjValAs? (Array Nat) "eval")
  let result ← IO.ofExcept (json.getObjValAs? (Array Nat) "result")
  Harness.expect "StepLog: CPython reads the evaluation line's bits" (eval == expected)
  Harness.expect "StepLog: CPython reads result.json's bits" (result == expected)
  Harness.expect "StepLog: the update line's loss and loss_bits"
    ((json.getObjValAs? Nat "loss").toOption == some loss.toBits.toNat &&
      (json.getObjValAs? Nat "loss_bits").toOption == some loss.toBits.toNat)
  Harness.expect "StepLog: non-finite values as strings"
    ((json.getObjValAs? String "nan").toOption == some "NaN" &&
      (json.getObjValAs? String "inf").toOption == some "inf")
  Harness.expect "StepLog: an evaluation without fields and a recorded update time"
    ((json.getObjValAs? Bool "empty").toOption == some true &&
      (json.getObjValAs? Bool "record").toOption == some true)
  let warmResult ← IO.ofExcept (json.getObjVal? "warm")
  Harness.expect s!"StepLog: two timed updates, and none within the warm-up: {warmResult.compress}"
    ((json.getObjValAs? Nat "timed").toOption == some 2 &&
      (warmResult.getObjValAs? Nat "timed_updates").toOption == some 0 &&
      (match warmResult.getObjVal? "step_ms_median" with | .ok .null => true | _ => false))
  -- Two minibatches of two indices, `0 1 2 3`, as little-endian `uint32` words.
  let order := workDir / "order.u32"
  IO.FS.writeBinFile order ⟨#[0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]⟩
  let batches ← Data.readBatchOrder order 2 (rows? := some 4)
  Harness.expect "readBatchOrder: two minibatches" (batches == #[#[0, 1], #[2, 3]])
  Harness.refuses "readBatchOrder: an index past the data" "past the 3 samples"
    (Data.readBatchOrder order 2 (rows? := some 3))
  IO.println s!"StepLog.run: CPython reads the bits of all {values.size} values in the log and \
    result.json"

end Interop.StepLog

end TorchLeanTest
