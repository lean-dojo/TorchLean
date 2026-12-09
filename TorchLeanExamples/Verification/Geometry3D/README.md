# Camera-box certificates

A camera-box certificate claims that 3D points, projected through a 3×4 camera matrix, land in the
image and inside a stated 2D bounding box. Lean recomputes each projection and compares it with the
claim. The exporters here build such certificates from real images with learned detectors and
depth models, and the checker trusts none of them.

## An example

From the repository root:

```bash
scripts/lake.sh exe verify -- camera-box3d-cert
```

```text
3D camera-box certificate accepted by the host-Float check: TorchLeanExamples/Verification/Geometry3D/check_box3d_camera_cert.json
```

The bundled `check_box3d_camera_cert.json` has eight cuboid corners at `x, y = ±1` and depths 10
and 12, seen by a camera with focal length 100 and principal point (320, 240) in a 640×480 image.
They project into [310, 330] × [230, 250], and the claimed box is [309, 229, 331, 251] with `tol`
0. `camera-box3d-cert` also takes a certificate path, or `--cert=PATH`.

## Building and using it

- `Box3D.lean`: `parseJsonCert`, which reads the format `torchlean.camera.box3d.v2` into a
  `BoxCameraCert Float`, and `checkFile`, which accepts a certificate file when every projected
  depth is finite and `checkCert` accepts. The certificate `BoxCameraCert`, its property
  `BoxCameraCert.Valid`, the checker `checkCert` and the theorems below are in `TorchLean.Camera`
  (`TorchLean/Verify/Camera.lean`).
- `CLI.lean`: the `camera-box3d-cert` command.
- `export_hf_depth_box3d_cert.py`: DETR (`facebook/detr-resnet-50`) finds an object, Depth
  Anything V2 (`depth-anything/Depth-Anything-V2-Small-hf`) estimates depth, and the script lifts
  the 2D box into a 3D frustum. Its default image is COCO val2017 image 39769, with `--tol 2.0`.
- `export_omni3d_box3d_cert.py`: converts a Cube R-CNN or Omni3D prediction JSON
  (`--prediction-json PATH`).
- `export_wilddet3d_box3d_cert.py`: runs the WildDet3D monocular detector on a text prompt
  (`--text-prompt`, default `cat`, with `--tol 4.0`).
- `render_box3d_cert_overlay.py`: draws certificates over their images or as interval plots.
- `camera_projection.py`: `project_corners`, the projection of the WildDet3D exporter and the
  overlay, which raises at an undefined projection or, for the overlay, reports it, and raises at
  a coordinate list that is not whole triples.
- `safe_image_io.py`: local and HTTPS image loading for the scripts, with a 20 s timeout and a
  64 MiB cap on downloads.
- `realworld_manifest.json`: three COCO val2017 images for the DETR exporter's `--batch-manifest`.
- `requirements-realworld.txt`, `requirements-wilddet3d.txt`: the Python packages of the exporters.

```bash
python3 TorchLeanExamples/Verification/Geometry3D/export_hf_depth_box3d_cert.py --verify
```

This downloads the image and both models, writes `_external/geometry3d/hf_depth_box3d_cert.json`,
and with `--verify` runs `camera-box3d-cert` on it. All three exporters take `--out PATH` and
`--verify`. The renderer writes PNG overlays under `_external/geometry3d/overlays` by default and
runs `camera-box3d-cert` on each certificate unless `--no-verify` is given. It reads the
`point_count` points of `corners3d`, draws each projected point and draws cuboid edges when there
are eight. With `--view intervals --cert PATH --out PATH` it plots the model, projected and
exported boxes from a WildDet3D certificate's metadata, without running the checker.

## What acceptance means

`checkCert_sound` proves that an artifact the checker accepts satisfies `BoxCameraCert.Valid`:
the image size is positive, `tol` is nonnegative, and the box is ordered and inside the image. Every
point has positive depth and projects into the image, and every projection lies in the box widened
by `tol`. These are conditions on each supplied point. `point_count` must be positive and match the
number of triples in `corners3d` (8 for a cuboid), but acceptance doesn't establish that the points
form a cuboid or belong to an object in the image.

In the command, `checkCert` runs on `BoxCameraCert Float`: the projection and every comparison use
host binary64 with round-to-nearest. Because the soundness theorems are generic in the scalar type,
for `Float` they say that the accepted Boolean tests held for the rounded values. Nothing is proved
about the exact real projection, and the artifact's `tol` is its sole slack for rounding.

`ofHomogeneous_inside_bbox` works in an ordered field. Given nonnegative intervals for the two
projection numerators and a depth interval with a positive lower end, whose quotient intervals lie
in the box, every projection drawn from those intervals lies in the box.
`pinholeInterval_inside_bbox` does the same for nonnegative intervals on the focal lengths and
normalized coordinates, plus any interval on the principal point. Both take their intervals from
the caller, and neither says anything about a `Float` run.

## Documentation

The module docstrings of `Box3D.lean` and `TorchLean/Verify/Camera.lean` give the format and the
theorems. [`docs/VERIFY.md`](../../../docs/VERIFY.md#safety-verdicts) places `camera-box3d-cert`
among the other verdicts, and [`../README.md`](../README.md) lists the other verification examples.
