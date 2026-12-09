/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Camera
public import TorchLean.Verify.JSON

/-!
# Camera box certificates from JSON

Cube R-CNN, SAM 3D and similar systems are treated here as untrusted producers of tensors. One
exported artifact carries a camera projection matrix, a configurable number of 3D points (eight,
the corners of a cuboid, by default), the image dimensions, a tolerance and a claimed 2D enclosing
box. This module reads it into a `TorchLean.Camera.BoxCameraCert Float` and checks it with
`TorchLean.Camera.checkCert`, the decision of `BoxCameraCert.Valid`, in host `Float` arithmetic.

The JSON parser rejects an artifact with no points, since the pointwise conditions would then hold
vacuously. The workflow checks host `Float` projections of one artifact. It does not produce
interval enclosures, and no theorem here connects its `Float` arithmetic to the ordered-field
theorems of `TorchLean.Camera`.
-/

@[expose] public section

namespace TorchLeanExamples.Verification.Geometry3D.Box3D
open TorchLean TorchLean.Camera

/--
Schema string for camera-box artifacts. An artifact declares `point_count` (`8` for a cuboid),
which must be positive and match the number of triples in `corners3d`.
-/
def certFormat : String := "torchlean.camera.box3d.v2"

/--
Parse a certificate, rejecting a wrong `format`, malformed tensor dimensions and non-finite values.

The artifact must declare a positive `point_count` with `corners3d.size = 3 * point_count`. An
artifact with no points is rejected, since every pointwise condition would hold vacuously.
-/
def parseJsonCert (j : Lean.Json) : IO (BoxCameraCert Float) := do
  let o ← IO.ofExcept <| Json.object "top-level" j
  let format ← IO.ofExcept <|
    Json.field "top-level" "format" o >>= Json.string "top-level.format"
  IO.ofExcept <| Json.expectFormat format certFormat
  let pointCount ← match o.get? "point_count" with
    | some count =>
        IO.ofExcept <|
          Json.nat "top-level.point_count" count { decimalPlaces := false, digitString := true }
    | none => throw <| IO.userError s!"top-level.point_count: required by `{certFormat}`"
  if pointCount = 0 then
    throw <| IO.userError "top-level.point_count: a certificate must carry at least one point"
  let width ← IO.ofExcept <|
    Json.field "top-level" "image_width" o >>=
      Json.finiteFloat "top-level.image_width"
  let height ← IO.ofExcept <|
    Json.field "top-level" "image_height" o >>=
      Json.finiteFloat "top-level.image_height"
  let tol ← IO.ofExcept <|
    Json.field "top-level" "tol" o >>= Json.finiteFloat "top-level.tol"
  let cameraFlat ← IO.ofExcept <|
    Json.field "top-level" "camera_P" o >>=
      Json.finiteFloats "top-level.camera_P"
  let cornersFlat ← IO.ofExcept <|
    Json.field "top-level" "corners3d" o >>=
      Json.finiteFloats "top-level.corners3d"
  let bboxFlat ← IO.ofExcept <|
    Json.field "top-level" "bbox2d" o >>=
      Json.finiteFloats "top-level.bbox2d"
  let camera : CameraMatrix Float ← Tensor.requireArray
    "top-level.camera_P" [3, 4] cameraFlat
  let corners : Tensor Float [pointCount, 3] ←
    Tensor.requireArray
      "top-level.corners3d" [pointCount, 3] cornersFlat
  let bbox : Box2D Float ← Tensor.requireArray
    "top-level.bbox2d" [4] bboxFlat
  pure {
    pointCount := pointCount
    width := width
    height := height
    tol := tol
    camera := camera
    corners := corners
    bbox := bbox
  }

/--
Load and check a JSON 3D-box/camera certificate, such as one built from Cube R-CNN or SAM 3D
outputs. The JSON is untrusted: Lean recomputes the projection in `Float`, prints the verdict and
returns `true` only if every projected depth is finite and `checkCert` accepts.
-/
def checkFile (path : String) : IO Bool := do
  let cert ← parseJsonCert (← Json.readFile path)
  let finiteDepths := (List.finRange cert.pointCount).all fun i =>
    (projectZ cert.camera (corner cert.corners i)).isFinite
  let ok := finiteDepths && checkCert (α := Float) cert
  if ok then
    IO.println s!"3D camera-box certificate accepted by the host-Float check: {path}"
  else
    IO.println s!"3D camera-box certificate rejected: {path}"
  pure ok

/-- Check a camera-box certificate and raise a readable CLI error if it is rejected. -/
def checkOrThrow (path : String) : IO Unit := do
  let ok ← checkFile path
  if !ok then
    throw <| IO.userError s!"camera-box3d certificate check failed: {path}"

end TorchLeanExamples.Verification.Geometry3D.Box3D
