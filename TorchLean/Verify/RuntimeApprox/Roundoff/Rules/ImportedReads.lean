/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.RuntimeApprox.Roundoff

/-!
# Imported reads of a producer stuck on a length for `roundoff`

`roundoff` reads an entry of a tensor whose producer is a pattern match stuck on its outer extent
`k` at `k - 1 + 1`, where the read coordinate shows `0 < k` (`TorchLean.Roundoff.splitRead?`).
The extension of this module does so as well for a read imported into another carrier first, such
as the native read `ofFloat32 (t c)` of the log-softmax tangent `LogSoftmax.innermostJVP`, where
the producer of `t` does not unfold. The restatement holds at every shape, scalar and import. Each
`roundoff` session tries it at every such read, and for the native tangent of a multi-head
attention the analysis of the restated read exceeds the heartbeat budget, so only the coverage
modules of the softmax tensor composites and of the softmax layers import it.
-/

public meta section

namespace TorchLean.Roundoff

open FloatLib.Floats.Formats.BinaryInterchange.Roundoff (Extension)

/-- The restatement of `splitRead?` through the imports of a read as well. -/
def importedReads : Extension where
  restate := #[splitRead? true]

attribute [roundoff_extension] importedReads

end TorchLean.Roundoff
