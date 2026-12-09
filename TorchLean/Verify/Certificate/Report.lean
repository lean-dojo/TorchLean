/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

/-!
# Report

The value a certificate checker returns: whether it accepted the artifact, which guarantee
acceptance carries, and the lines that report the check. The checkers do not print. A command-line
entry prints the lines and fails with the reason. A file the checker cannot read raises an error
instead of returning a report.

- `Claim`: the guarantee of an acceptance: the producer's consistency, a reference replay or
  exact-real safety. Only the last is backed by a soundness theorem about the real graph.
- `Report`: `accepted claim lines` or `rejected reason lines`.
- `Report.isAccepted`: whether the checker accepted the artifact (`Report.isAccepted_iff`).
-/

@[expose] public section

namespace TorchLean.Certificate

/-- The guarantee that a checker's acceptance of an artifact carries. -/
inductive Claim where
  /-- The producer's bounds and witnesses agree with each other and cover the region; no bound is
  recomputed (`AbCROWNLeaf.check`). -/
  | producerConsistency
  /-- The serialized bounds contain Lean's recomputation at the checker's scalar, host `Float` or
  binary32 (`IBP.check`, `IBPNode.check`); no theorem relates it to the real graph. -/
  | referenceReplay
  /-- For every real input in the box, the exact-real graph meets every requested inequality. The
  checker is `CROWNNode.verdict`, and the soundness theorem is
  `FiniteArtifact.isAccepted_graph_sound`. -/
  | exactRealSafety
  deriving DecidableEq, Repr

/-- A claim prints as its description. -/
instance : ToString Claim where
  toString
    | .producerConsistency => "producer consistency"
    | .referenceReplay => "reference replay"
    | .exactRealSafety => "exact-real safety"

/-- The result of a certificate check, with its report lines in the order the checker produced
them. -/
inductive Report where
  /-- The checker accepted the artifact, which establishes `claim`. -/
  | accepted (claim : Claim) (lines : Array String)
  /-- The checker rejected the artifact for `reason`. -/
  | rejected (reason : String) (lines : Array String)

namespace Report

/-- The lines that report the check, one entry per finding. -/
def lines : Report → Array String
  | .accepted _ lines | .rejected _ lines => lines

/-- The guarantee of an accepted artifact, `none` when the checker rejected it. -/
def claim? : Report → Option Claim
  | .accepted claim _ => some claim
  | .rejected .. => none

/-- The reason for rejecting the artifact, `none` when the checker accepted it. -/
def rejection : Report → Option String
  | .accepted .. => none
  | .rejected reason _ => some reason

/-- Whether the checker accepted the artifact. -/
def isAccepted (report : Report) : Bool :=
  report.claim?.isSome

/-- A report accepts exactly when it is an acceptance. -/
theorem isAccepted_iff {report : Report} :
    report.isAccepted = true ↔ ∃ claim lines, report = .accepted claim lines
    := by
  cases report <;> simp [isAccepted, claim?]

end Report

end TorchLean.Certificate
