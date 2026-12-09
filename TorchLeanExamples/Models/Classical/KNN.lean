/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.KNN
public import TorchLean.Tensor.Literal

/-!
# k nearest neighbors

The classifier of the guide's API chapter: four labelled points in the plane, two blue ones at
`(0, 0)` and `(0, 1)` and two orange ones at `(3, 3)` and `(3, 4)`, classified by the vote of three
neighbors. The guide prints `apiKnn` and evaluates it, and `TorchLeanTest.Models.KNN` checks the
same labels and the vote share.
-/

@[expose] public section

namespace TorchLeanExamples.Models.Classical.KNN
open TorchLean

/-- The point `(x, y)` of the plane. -/
def apiPoint (x y : Float) : Tensor Float [2] := [x, y]

/-- Four labelled points, classified by three neighbors. -/
def apiKnn : KNN Float String 2 :=
  { k := 3
    dataset := #[
      (apiPoint 0.0 0.0, "blue"),
      (apiPoint 0.0 1.0, "blue"),
      (apiPoint 3.0 3.0, "orange"),
      (apiPoint 3.0 4.0, "orange")] }

end TorchLeanExamples.Models.Classical.KNN
