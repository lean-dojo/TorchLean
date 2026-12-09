---
title: 3D Vision Projection Certificates
---

A 3D detector reports both a set of 3D points, such as the eight corners of a cuboid, and a 2D box
in the image. The two claims should be consistent: under the camera model, every point should lie
in front of the camera and project inside the box. This example exports the camera matrix, the
points, the image dimensions and the box to JSON, and checks that geometry in Lean.

The checker projects the points and tests whether the box encloses them, up to a stated
nonnegative tolerance. A cuboid has eight corners, and the certificate also supports other point
counts.

<figure class="media-slab">
  <img src="{{ '/assets/media/examples/showcase/projection-certificate-workflow.png' | relative_url }}" alt="Export a projection matrix, 3D points and image box, then check projected depth and enclosure"/>
  <figcaption>Figure 1. The workflow: export the projection matrix, the 3D points and the image box,
  then check the projected depth and the enclosure in Lean.</figcaption>
</figure>

The check covers projection and enclosure for the supplied points. It says nothing about the pose,
dimensions or perpendicular edges of a detected cuboid.

## Camera Geometry

The certificate holds three tensors:

- `camera_P` is a $3 \times 4$ projection matrix $P$.
- `corners3d` is a $\mathtt{pointCount} \times 3$ matrix of supplied points.
- `bbox2d` stores $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$.

A point $X = (x, y, z)$ maps to homogeneous camera coordinates and then to a pixel by the pinhole
projection:

$$
  \begin{pmatrix} \tilde u \\ \tilde v \\ \tilde z \end{pmatrix}
    = P \begin{pmatrix} x \\ y \\ z \\ 1 \end{pmatrix},
  \qquad
  u = \frac{\tilde u}{\tilde z},
  \qquad
  v = \frac{\tilde v}{\tilde z}.
$$

The depth $\tilde z$ must be positive: a point behind the camera also has a quotient
$(\tilde u/\tilde z, \tilde v/\tilde z)$, but it is not an image point, so the checker rejects it
before the divided coordinates are compared with anything.

For an image of width $W$ and height $H$ and the tolerance $\tau$ stored in `tol`, the certificate
is valid when

- $W > 0$ and $H > 0$,
- $\tau \ge 0$,
- the box is ordered and inside the image: $0 \le x_{\min} \le x_{\max} \le W$ and
  $0 \le y_{\min} \le y_{\max} \le H$,
- every point has $\tilde z > 0$,
- every projected point is inside the image: $0 \le u \le W$ and $0 \le v \le H$,
- every projected point is inside the box expanded by $\tau$:
  $x_{\min} - \tau \le u \le x_{\max} + \tau$ and $y_{\min} - \tau \le v \le y_{\max} + \tau$.

The tolerance doesn't relax the positive-depth or image-bound conditions. These conditions don't
establish that the points form a cuboid or that a detector found the right object. An empty point
set is allowed by the Lean structure (the pointwise conditions are then vacuous), but the JSON
importer requires at least one point.

## The Certificate in Lean

The certificate and its checker live in the library module
[`TorchLean/Verify/Camera.lean`](https://github.com/lean-dojo/TorchLean/tree/main/TorchLean/Verify/Camera.lean),
and the [3D geometry verification
source](https://github.com/lean-dojo/TorchLean/tree/main/TorchLeanExamples/Verification/Geometry3D)
reads certificates from JSON into it. In the excerpts that follow, we work in the
`TorchLean.Camera` namespace and omit the surrounding scalar-instance parameters:

```lean
structure BoxCameraCert (α : Type) [Storage α] where
  pointCount : Nat := 8
  width : α
  height : α
  tol : α
  camera : CameraMatrix α
  corners : Tensor α [pointCount, 3]
  bbox : Box2D α
```

`BoxCameraCert.Valid` is the conjunction of the conditions above, and each of them is decidable
when the scalar's comparisons are, so the executable checker is a Boolean function that decides it:

```lean
def BoxCameraCert.Valid (cert : BoxCameraCert α) : Prop :=
  PositiveImageSize cert ∧
    BBoxOrdered cert ∧
    BBoxInsideImage cert ∧
    PositiveDepths cert ∧
    ProjectedInImage cert ∧
    Encloses cert

def checkCert (cert : BoxCameraCert α) : Bool :=
  decide cert.Valid
```

When the checker returns `true`, this theorem gives `cert.Valid`. The standard arithmetic and
typeclass parameters are left out here, and the full theorem is in `TorchLean/Verify/Camera.lean`:

```lean
theorem checkCert_sound
    {cert : BoxCameraCert α} (h : checkCert cert = true) :
    cert.Valid
```

The theorem holds for every scalar type with decidable comparisons. The JSON workflow reads the
certificate into `BoxCameraCert Float` and recomputes the projections in host floating-point
arithmetic, so `cert.Valid` there is a statement about those `Float` projections. No theorem
connects them to the exact real projections, and the workflow produces no interval enclosures.

## Running a Detector

To try this with a detector, we download and run WildDet3D from Hugging Face. This optional
step requires the detector's dependencies as well as TorchLean:

```bash
python3 -m pip install -r TorchLeanExamples/Verification/Geometry3D/requirements-wilddet3d.txt
python3 -m pip install --no-deps utils3d
python3 TorchLeanExamples/Verification/Geometry3D/export_wilddet3d_box3d_cert.py \
  --text-prompt cat \
  --out _external/geometry3d/wilddet3d/wilddet3d_cat_box3d_cert.json \
  --verify --overlay
```

That command exports the certificate, then checks it with:

```bash
scripts/lake.sh exe verify -- camera-box3d-cert \
  _external/geometry3d/wilddet3d/wilddet3d_cat_box3d_cert.json
```

It also renders PNG overlays under:

```text
_external/geometry3d/wilddet3d/
```

For the accepted overlay, the claimed box is the projected 3D footprint, while the strict
diagnostic overlay uses WildDet3D's own 2D detection box. On the default example image, Lean
rejects the strict claim because projected 3D corners fall outside that box.

WildDet3D downloads its Hugging Face Space source and checkpoint, including the SAM and
LingBot-depth dependencies. `utils3d` is installed separately with `--no-deps` because its full
dependency chain includes Open3D/GLTF visualization packages that the exporter does not use.
The exporter rejects detections below `--min-score`.

The claimed box is chosen with `--bbox-source`:

- `auto` (the default) uses the model's 2D box when it encloses the projected corners, and
  otherwise records the mismatch in metadata and exports the projected footprint.
- `model2d` keeps the model's box, so the checker can reject an inconsistent prediction.
- `projected-envelope` always uses the image-clipped projected footprint with the requested
  padding.

<figure class="media-slab">
  <img src="{{ '/assets/media/examples/bug-zoo/geometry3d-wilddet3d-bbox-diagnostic.png' | relative_url }}" alt="WildDet3D model 2D box compared with projected 3D footprint"/>
  <figcaption>Figure 2. One WildDet3D detection in a 640 by 480 image, its x intervals above and y
  below. The model's 2D box is red (x 339.7 to 640.0, y 26.3 to 377.8), the projected 3D corners are
  blue (x 311.8 to 622.6, y 74.5 to 364.5), and the exported certificate's box is green, the same as
  the blue one. The model's box doesn't enclose the projected corners, so <code>auto</code> exported
  the projected footprint.</figcaption>
</figure>

### Combining a Detector with Depth

A second producer combines `facebook/detr-resnet-50` detections with
`depth-anything/Depth-Anything-V2-Small-hf` depth estimates. For each selected image box, it
backprojects the box and its depth crop into eight camera-frame corners. Lean checks the exported
projection contract, but it doesn't establish that the label or estimated depth matches the scene.

```bash
python3 -m pip install -r TorchLeanExamples/Verification/Geometry3D/requirements-realworld.txt
python3 TorchLeanExamples/Verification/Geometry3D/export_hf_depth_box3d_cert.py \
  --batch-manifest TorchLeanExamples/Verification/Geometry3D/realworld_manifest.json \
  --batch-out-dir _external/geometry3d/realworld --verify
python3 TorchLeanExamples/Verification/Geometry3D/render_box3d_cert_overlay.py \
  --glob '_external/geometry3d/realworld/*.json' \
  --out-dir _external/geometry3d/overlays/realworld --contact-sheet
```

JSON artifacts go under `_external/geometry3d/realworld/`, while the overlays and
`geometry3d_contact_sheet.png` go under `_external/geometry3d/overlays/realworld/`.

## The JSON Format

The checker reads JSON whose `format` field is `torchlean.camera.box3d.v2`. The same format works
for WildDet3D, Omni3D or any other detector that exports the camera and box fields. The artifact
must declare a positive `point_count` that matches the number of triples in `corners3d` (a cuboid
has eight).

```json
{
  "format": "torchlean.camera.box3d.v2",
  "image_width": 640.0,
  "image_height": 480.0,
  "tol": 1.0,
  "point_count": 8,
  "camera_P": [1.0, 0.0, 320.0, 0.0, 0.0, 1.0, 240.0, 0.0, 0.0, 0.0, 1.0, 0.0],
  "corners3d": [0.0, 0.0, 8.0, 1.0, 0.0, 8.0, 1.0, 1.0, 8.0, 0.0, 1.0, 8.0,
                0.0, 0.0, 10.0, 1.0, 0.0, 10.0, 1.0, 1.0, 10.0, 0.0, 1.0, 10.0],
  "bbox2d": [319.0, 239.0, 321.0, 241.0]
}
```

Here $P$ has unit focal lengths and principal point $(320, 240)$, so a point $(x, y, z)$ with
$z > 0$ projects to $(320 + x/z,\ 240 + y/z)$. The corner $(1, 1, 8)$ goes to
$(320.125, 240.125)$, and all eight corners land in $[320, 320.125] \times [240, 240.125]$, inside
the claimed box $[319, 321] \times [239, 241]$ even before the tolerance.

For Cube R-CNN, Omni3D or another detector, the export path is the same: export $K$ or $P$, the
image size, the corners and a claimed box, then run the Lean checker,
`scripts/lake.sh exe verify -- camera-box3d-cert`. For Omni3D predictions, the exporter writes the
file, and with `--verify` it checks it right away:

```bash
python3 TorchLeanExamples/Verification/Geometry3D/export_omni3d_box3d_cert.py \
  --prediction-json output/evaluation/predictions.json \
  --out _external/geometry3d/omni3d_box3d_cert.json \
  --verify
```

## Rejected Certificates

A certificate built from the detector's own 2D box, instead of one constructed from the projected
points, can fail:

```bash
python3 TorchLeanExamples/Verification/Geometry3D/export_wilddet3d_box3d_cert.py \
  --text-prompt cat --bbox-source model2d \
  --out _external/geometry3d/wilddet3d/wilddet3d_cat_model2d_strict_box3d_cert.json \
  --overlay
```

To compare the claimed box with the projected corners:

```bash
python3 TorchLeanExamples/Verification/Geometry3D/render_box3d_cert_overlay.py --view intervals \
  --cert _external/geometry3d/wilddet3d/wilddet3d_cat_box3d_cert.json \
  --out _external/geometry3d/wilddet3d/wilddet3d_bbox_diagnostic.png
```

By default the overlay script runs the Lean checker and marks accepted and rejected artifacts, but
the interval view above only compares the exported metadata (it doesn't run the checker). A
model-box mismatch stays visible in this diagnostic, and changing the claimed box doesn't repair
it.

## Uncertain Projections

The certificate describes the projection at one numeric point. Two theorems in
`TorchLean/Verify/Camera.lean`, stated over ordered fields, cover uncertainty around it. The first
starts from intervals for the homogeneous coordinates $(\tilde u, \tilde v, \tilde z)$. If both
numerator intervals are nonnegative, the depth interval lies above zero, and the quotient intervals
$[\tilde u_{\mathrm{lo}}/\tilde z_{\mathrm{hi}}, \tilde u_{\mathrm{hi}}/\tilde z_{\mathrm{lo}}]$
and $[\tilde v_{\mathrm{lo}}/\tilde z_{\mathrm{hi}}, \tilde v_{\mathrm{hi}}/\tilde z_{\mathrm{lo}}]$
are inside the box, then every projection with values in those intervals is inside the box. This
covers every camera choice represented by the intervals. The statement below shows its conclusion,
and the full theorem includes the interval hypotheses.

```lean
theorem ofHomogeneous_inside_bbox :
    xmin cert ≤ uNum / z ∧
      uNum / z ≤ xmax cert ∧
      ymin cert ≤ vNum / z ∧
      vNum / z ≤ ymax cert
```

The second, `enclosesPerturbed_of_margin`, starts from the nominal projections. If every projected
corner has at least `margin` pixels of slack inside the box, then every perturbed projection within
$\varepsilon \le \mathrm{margin}$ pixels of the nominal one is still inside the box. The
perturbation can come from rounding, a renderer approximation, a model uncertainty interval or an
external exporter.

The [Bug Zoo walkthrough]({{ '/examples/bug-zoo/' | relative_url }}) places this case study among
the other failure classes, and the
[Verification Bounds walkthrough]({{ '/examples/verification/' | relative_url }}) covers IBP and
CROWN-style graph verification.
