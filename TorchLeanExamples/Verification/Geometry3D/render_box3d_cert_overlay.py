#!/usr/bin/env python3
"""Render overlays and interval comparisons for TorchLean 3D camera-box certificates.

The script is a human-facing companion to the Lean checker and takes no part in checking. It can

1. load one or more exported camera-box JSON artifacts,
2. run `scripts/lake.sh exe verify -- camera-box3d-cert <cert>` unless `--no-verify` is given,
3. reproject the exported 3D points for display, and
4. save PNG overlays showing the claimed 2D box, every projected point, the cuboid edges of an
   eight-point certificate and the checker status.

`--view intervals` compares the model, projected and exported bounding boxes from the metadata,
without running the checker or loading the source image.

Why this exists:

The Lean checker gives the accept/reject result for the exported geometry contract, and a picture
makes a failure easier to understand. When a certificate has swapped pixel axes, a wrong principal
point, non-positive depth or a bad bbox enclosure, the overlay shows the failing part of the
trust-boundary contract at a glance.
"""

from __future__ import annotations

import argparse
import glob as globlib
import json
import math
import re
import subprocess
import textwrap
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageDraw, ImageFont

from camera_projection import project_corners
from safe_image_io import load_local_rgb_image, load_remote_rgb_image


DEFAULT_CERT = Path("TorchLeanExamples/Verification/Geometry3D/check_box3d_camera_cert.json")
DEFAULT_OUT_DIR = Path("_external/geometry3d/overlays")
REPO_ROOT = Path(__file__).resolve().parents[3]


EDGE_INDEX_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 3), (3, 2), (2, 0),
    (4, 5), (5, 7), (7, 6), (6, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
PERIMETER_EDGE_INDEX_PAIRS = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def edge_index_pairs(cert: dict[str, Any]) -> tuple[tuple[int, int], ...]:
    """Pick the cuboid edges for the certificate's corner order.

    A `perimeter` corner order, or a WildDet3D artifact without `metadata.corner_order`, gets the
    perimeter edges, and every other certificate the default `EDGE_INDEX_PAIRS`.
    """
    metadata = cert.get("metadata", {})
    if not isinstance(metadata, dict):
        return EDGE_INDEX_PAIRS
    order = metadata.get("corner_order")
    if order == "perimeter" or (
        order is None and str(metadata.get("producer", "")).endswith("export_wilddet3d_box3d_cert.py")
    ):
        return PERIMETER_EDGE_INDEX_PAIRS
    return EDGE_INDEX_PAIRS


class SpelledFloat(float):
    """A JSON number with a fraction or an exponent, read as a `float` that keeps its spelling for
    `point_count_from_cert`."""

    spelling: str

    def __new__(cls, spelling: str) -> SpelledFloat:
        number = super().__new__(cls, spelling)
        number.spelling = spelling
        return number


def load_json(path: Path) -> dict[str, Any]:
    """Load a certificate JSON file as a dictionary."""
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh, parse_float=SpelledFloat)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected JSON object")
    return data


def image_source(cert: dict[str, Any]) -> str | None:
    """Return the optional source image path/URL stored by real-model exporters."""
    metadata = cert.get("metadata")
    if isinstance(metadata, dict):
        image = metadata.get("image")
        if isinstance(image, str) and image:
            return image
    return None


def load_background(cert: dict[str, Any]) -> Image.Image:
    """Load the source image when available, or else a blank canvas of the certificate's size.

    Synthetic fixtures and malformed bad-cert cases often have no original image. A blank canvas
    keeps the exported `image_width`/`image_height` coordinate system.
    """
    width = int(round(float(cert.get("image_width", 640.0))))
    height = int(round(float(cert.get("image_height", 480.0))))
    source = image_source(cert)
    if source:
        try:
            if source.startswith(("http://", "https://")):
                image = load_remote_rgb_image(source)
            else:
                image = load_local_rgb_image(Path(source))
            if image.size != (width, height):
                image = image.resize((width, height), Image.Resampling.BILINEAR)
            return image
        except Exception:
            # A background image that fails to load falls back to a blank canvas, so the overlay
            # of the certificate is still drawn.
            pass
    return Image.new("RGB", (max(width, 1), max(height, 1)), (252, 252, 248))


def verify_cert(path: Path) -> tuple[bool, str]:
    """Ask Lean whether the certificate is accepted."""
    proc = subprocess.run(
        [str(REPO_ROOT / "scripts/lake.sh"), "exe", "verify", "--",
         "camera-box3d-cert", str(path.resolve())],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    output = proc.stdout.strip()
    last_line = output.splitlines()[-1] if output else ""
    return proc.returncode == 0, last_line


def validate_flat_numbers(name: str, value: Any, expected: int) -> list[float]:
    """Validate a flat numeric list from the certificate and return floats."""
    if not isinstance(value, list):
        raise ValueError(f"{name}: expected list")
    if len(value) != expected:
        raise ValueError(f"{name}: expected {expected} floats, got {len(value)}")
    try:
        return [float(x) for x in value]
    except Exception as exc:
        raise ValueError(f"{name}: expected numeric entries") from exc


JSON_NUMBER_RE = re.compile(r"(-?)(\d+)(?:\.(\d+))?(?:[eE]([+-]?)(\d+))?")


def natural_of_spelling(spelling: str) -> int | None:
    """The natural number denoted by the JSON number `spelling`, or `None` unless it has no decimal
    places, as Lean's JSON parser and `Json.nat` with `decimalPlaces := false` read it. A positive
    exponent must absorb the digits of the fraction, so `1e0` and `1.5e1` read as 1 and 15, while
    `1.0` and `10e-1` read as `None`. Lean's parser rejects an exponent above 100000."""
    m = JSON_NUMBER_RE.fullmatch(spelling)
    if m is None:
        return None
    sign, whole, fraction, exponent_sign, exponent = m.groups()
    fraction, shift = fraction or "", int(exponent or "0")
    if exponent_sign == "-":
        places = len(fraction) + shift
    elif shift > 100_000:
        return None
    else:
        places = max(0, len(fraction) - shift)
    mantissa = int(whole + fraction)
    if places != 0 or (sign and mantissa != 0):
        return None
    return mantissa * 10 ** max(0, shift - len(fraction))


def point_count_from_cert(cert: dict[str, Any]) -> int:
    """Read the positive `point_count` as the checker does: a JSON number with no decimal places
    once its exponent is applied (`3`, `3e0`, `0.3e1`, not `3.0`), or a string of decimal digits
    that single underscores may separate (`"3"`, `"1_000"`)."""
    value = count = cert.get("point_count")
    if isinstance(count, SpelledFloat):
        count = natural_of_spelling(count.spelling)
    elif isinstance(count, str) and count.isascii() and re.fullmatch(r"\d+(?:_\d+)*", count):
        count = int(count)
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        shown = value.spelling if isinstance(value, SpelledFloat) else repr(value)
        raise ValueError(f"point_count: expected a positive integer, got {shown}")
    return count


def bbox_from_cert(cert: dict[str, Any]) -> tuple[float, float, float, float]:
    """Extract the claimed `[xmin, ymin, xmax, ymax]` bbox."""
    bbox = validate_flat_numbers("bbox2d", cert.get("bbox2d"), 4)
    if not all(math.isfinite(x) for x in bbox) or bbox[0] > bbox[2] or bbox[1] > bbox[3]:
        raise ValueError("bbox2d: expected finite ordered bbox")
    return bbox[0], bbox[1], bbox[2], bbox[3]


def point_inside_bbox(point: tuple[float, float, float], bbox: tuple[float, float, float, float]) -> bool:
    """Check whether one projected point is finite, positive-depth, and inside the claimed bbox."""
    u, v, z = point
    xmin, ymin, xmax, ymax = bbox
    return math.isfinite(u) and math.isfinite(v) and z > 0 and xmin <= u <= xmax and ymin <= v <= ymax


def draw_text_panel(draw: ImageDraw.ImageDraw, lines: Iterable[str], image_width: int) -> None:
    """Draw up to ten wrapped lines of white text on an opaque black band at the image top."""
    font = ImageFont.load_default()
    wrapped: list[str] = []
    max_chars = max(44, image_width // 8)
    for line in lines:
        wrapped.extend(textwrap.wrap(line, width=max_chars) or [""])
    panel_height = min(18 + 14 * len(wrapped), 150)
    draw.rectangle((0, 0, image_width, panel_height), fill=(0, 0, 0))
    y = 6
    for line in wrapped[:10]:
        draw.text((8, y), line, fill=(255, 255, 255), font=font)
        y += 14


def draw_overlay(path: Path, out_path: Path, run_verify: bool) -> Path:
    """Render one certificate overlay PNG."""
    cert = load_json(path)
    image = load_background(cert)
    draw = ImageDraw.Draw(image)
    status_ok: bool | None = None
    status_line = "checker not run"
    if run_verify:
        status_ok, status_line = verify_cert(path)

    errors: list[str] = []
    projected: list[tuple[float, float, float]] = []
    bbox: tuple[float, float, float, float] | None = None
    try:
        bbox = bbox_from_cert(cert)
        point_count = point_count_from_cert(cert)
        projected, warnings = project_corners(
            validate_flat_numbers("camera_P", cert.get("camera_P"), 12),
            validate_flat_numbers("corners3d", cert.get("corners3d"), 3 * point_count),
            strict=False,
        )
        errors.extend(warnings)
    except Exception as exc:
        errors.append(str(exc))

    accepted_color = (16, 145, 80)
    rejected_color = (218, 65, 50)
    bbox_color = accepted_color if status_ok else rejected_color
    edge_color = (24, 110, 220)
    point_ok = (21, 170, 95)
    point_bad = (235, 73, 60)

    if bbox is not None:
        xmin, ymin, xmax, ymax = bbox
        draw.rectangle((xmin, ymin, xmax, ymax), outline=bbox_color, width=4)
        draw.text((xmin + 4, max(0, ymin - 16)), "claimed bbox", fill=bbox_color)

    if len(projected) == 8:
        for a, b in edge_index_pairs(cert):
            pa = projected[a]
            pb = projected[b]
            if math.isfinite(pa[0]) and math.isfinite(pa[1]) and math.isfinite(pb[0]) and math.isfinite(pb[1]):
                draw.line((pa[0], pa[1], pb[0], pb[1]), fill=edge_color, width=2)
    for i, point in enumerate(projected):
        u, v, _ = point
        if not math.isfinite(u) or not math.isfinite(v):
            continue
        good = bbox is not None and point_inside_bbox(point, bbox)
        color = point_ok if good else point_bad
        r = 5
        draw.ellipse((u - r, v - r, u + r, v + r), fill=color, outline=(0, 0, 0), width=1)
        draw.text((u + 7, v + 3), str(i), fill=color)

    status_label = "ACCEPTED by Lean" if status_ok else "REJECTED by Lean" if status_ok is False else "VISUAL ONLY"
    source = str(cert.get("source", path.name))
    visible_errors = errors[:3]
    panel_lines = [
        f"{status_label}: {path.name}",
        source,
        status_line,
        *visible_errors,
    ]
    draw_text_panel(draw, panel_lines, image.width)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)
    return out_path


def _bbox_from_metadata(metadata: dict[str, Any], key: str) -> list[float]:
    """Extract a four-float bbox from certificate metadata."""
    bbox = validate_flat_numbers(f"metadata.{key}", metadata.get(key), 4)
    if not all(math.isfinite(x) for x in bbox) or bbox[0] > bbox[2] or bbox[1] > bbox[3]:
        raise ValueError(f"metadata.{key}: expected finite ordered bbox")
    return bbox


def _draw_interval(
    draw: ImageDraw.ImageDraw,
    *,
    label: str,
    lo: float,
    hi: float,
    domain_hi: float,
    y: int,
    color: tuple[int, int, int],
    width: int,
) -> None:
    """Draw one interval on a shared `[0, domain_hi]` axis."""
    axis_x0 = 180
    axis_x1 = width - 60
    axis_y = y + 16
    scale = (axis_x1 - axis_x0) / max(domain_hi, 1.0)
    x0 = axis_x0 + lo * scale
    x1 = axis_x0 + hi * scale
    font = ImageFont.load_default()
    draw.text((24, y + 4), label, fill=(35, 35, 35), font=font)
    draw.line((axis_x0, axis_y, axis_x1, axis_y), fill=(190, 190, 190), width=2)
    draw.rectangle((x0, axis_y - 8, x1, axis_y + 8), fill=color, outline=(30, 30, 30), width=1)
    draw.text((axis_x0, axis_y + 14), "0", fill=(90, 90, 90), font=font)
    draw.text((axis_x1 - 36, axis_y + 14), f"{domain_hi:.0f}", fill=(90, 90, 90), font=font)
    draw.text((x0, axis_y - 25), f"{lo:.1f}", fill=color, font=font)
    draw.text((x1 - 36, axis_y - 25), f"{hi:.1f}", fill=color, font=font)


def draw_intervals(cert_path: Path, out_path: Path) -> Path:
    """Render the diagnostic plot and return the output path."""
    cert = load_json(cert_path)
    metadata = cert.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"{cert_path}: missing metadata object")

    model = _bbox_from_metadata(metadata, "model_bbox2d")
    projected = _bbox_from_metadata(metadata, "projected_envelope_bbox2d")
    exported = _bbox_from_metadata(metadata, "exported_bbox2d")
    image_w = float(cert["image_width"])
    image_h = float(cert["image_height"])
    if not all(math.isfinite(x) and x > 0 for x in (image_w, image_h)):
        raise ValueError("image dimensions must be finite and positive")
    encloses = metadata.get("model_bbox_encloses_projected_corners")
    if not isinstance(encloses, bool):
        raise ValueError("metadata.model_bbox_encloses_projected_corners: expected boolean")

    width, height = 960, 520
    image = Image.new("RGB", (width, height), (250, 249, 245))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    title = "WildDet3D 2D Box vs Projected 3D Footprint"
    draw.text((24, 24), title, fill=(0, 0, 0), font=font)
    status = (
        "model 2D bbox encloses projected 3D corners"
        if encloses
        else "model 2D bbox does NOT enclose projected 3D corners"
    )
    status_color = (18, 135, 80) if encloses else (205, 55, 45)
    draw.text((24, 52), status, fill=status_color, font=font)

    model_color = (235, 82, 62)
    projected_color = (37, 126, 213)
    exported_color = (20, 150, 95)

    boxes = (("model bbox", model, model_color),
             ("projected", projected, projected_color),
             ("exported cert", exported, exported_color))
    for axis, domain, title_y, start_y in ((0, image_w, 92, 125), (1, image_h, 305, 338)):
        name = "xy"[axis]
        draw.text((24, title_y), f"{name.upper()} interval in pixels", fill=(0, 0, 0), font=font)
        for row, (label, bbox, color) in enumerate(boxes):
            _draw_interval(draw, label=f"{label} {name}", lo=bbox[axis], hi=bbox[axis + 2],
                           domain_hi=domain, y=start_y + 55 * row, color=color, width=width)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)
    return out_path


def collect_paths(args: argparse.Namespace) -> list[Path]:
    """Collect the named, globbed and default certificate paths that exist.

    Each path appears once, in a stable order.
    """
    paths: list[Path] = [Path(p) for p in args.cert]
    for pattern in args.glob:
        paths.extend(Path(p) for p in sorted(globlib.glob(pattern)))
    if args.include_default:
        paths.insert(0, DEFAULT_CERT)
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in paths:
        if path not in seen and path.exists():
            seen.add(path)
            unique.append(path)
    return unique


def make_contact_sheet(images: list[Path], out_path: Path) -> None:
    """Create a compact contact sheet for README/paper screenshots."""
    if not images:
        return
    thumbs: list[Image.Image] = []
    for path in images:
        img = load_local_rgb_image(path)
        img.thumbnail((360, 260), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (380, 300), (245, 245, 242))
        canvas.paste(img, ((380 - img.width) // 2, 10))
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 274), path.name[:54], fill=(30, 30, 30), font=ImageFont.load_default())
        thumbs.append(canvas)

    cols = min(3, len(thumbs))
    rows = math.ceil(len(thumbs) / cols)
    sheet = Image.new("RGB", (cols * 380, rows * 300), (235, 235, 232))
    for i, thumb in enumerate(thumbs):
        x = (i % cols) * 380
        y = (i // cols) * 300
        sheet.paste(thumb, (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main() -> None:
    """Command-line entrypoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cert", action="append", default=[], help="certificate JSON path")
    parser.add_argument("--glob", action="append", default=[], help="glob of certificate JSON paths")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--view", choices=("overlay", "intervals"), default="overlay",
                        help="image overlay or bbox interval comparison (visual only)")
    parser.add_argument("--out", type=Path, help="output PNG path for a single certificate")
    parser.add_argument("--include-default", action="store_true", help="include bundled synthetic good fixture")
    parser.add_argument("--no-verify", action="store_true", help="do not call the Lean checker")
    parser.add_argument("--contact-sheet", action="store_true", help="also write geometry3d_contact_sheet.png")
    args = parser.parse_args()

    paths = collect_paths(args)
    if not paths:
        raise SystemExit("no certificate paths found")
    if args.out is not None and len(paths) != 1:
        parser.error("--out requires exactly one certificate")

    outputs: list[Path] = []
    for path in paths:
        out = args.out or args.out_dir / f"{path.stem}.png"
        if args.view == "intervals":
            outputs.append(draw_intervals(path, out))
        else:
            outputs.append(draw_overlay(path, out, run_verify=not args.no_verify))
        print(f"wrote {out}", flush=True)

    if args.contact_sheet:
        sheet = args.out_dir / "geometry3d_contact_sheet.png"
        make_contact_sheet(outputs, sheet)
        print(f"wrote {sheet}", flush=True)


if __name__ == "__main__":
    main()
