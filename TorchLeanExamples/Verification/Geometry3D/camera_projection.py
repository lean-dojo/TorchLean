"""The camera projection of the Geometry3D certificate scripts.

The Lean checker recomputes every projection from the exported certificate, so its accept/reject
result never relies on this helper. The exporters use it for metadata and projected-footprint
boxes, and the overlay for display.
"""

from __future__ import annotations

import math


def project_corners(
    camera_p: list[float],
    corners3d: list[float],
    strict: bool,
) -> tuple[list[tuple[float, float, float]], list[str]]:
    """Project flat camera-frame corners, three coordinates each, through the row-major `3 x 4`
    camera matrix `camera_p`.

    Returns `(points, diagnostics)`, every point `(u, v, depth)`. A corner whose depth is zero or
    not finite gets NaN coordinates. The diagnostics name each such corner, each corner with a
    non-finite coordinate and each corner of negative depth. With `strict`, a corner whose
    projection is undefined (zero or non-finite depth, or a non-finite coordinate) raises
    `ValueError`; a negative depth is only a diagnostic in both modes, as Lean rejects it. A
    coordinate count that is not a multiple of three raises `ValueError` in both modes.
    """
    if len(corners3d) % 3 != 0:
        raise ValueError(f"corners3d: {len(corners3d)} coordinates are not whole triples")
    points: list[tuple[float, float, float]] = []
    diagnostics: list[str] = []
    for i in range(len(corners3d) // 3):
        x, y, z = corners3d[3 * i : 3 * i + 3]
        u_num = camera_p[0] * x + camera_p[1] * y + camera_p[2] * z + camera_p[3]
        v_num = camera_p[4] * x + camera_p[5] * y + camera_p[6] * z + camera_p[7]
        depth = camera_p[8] * x + camera_p[9] * y + camera_p[10] * z + camera_p[11]
        if not math.isfinite(depth) or depth == 0.0:
            problem = f"corner {i}: zero/non-finite depth {depth:g}"
            if strict:
                raise ValueError(problem)
            points.append((math.nan, math.nan, float(depth)))
            diagnostics.append(problem)
            continue
        u, v = float(u_num / depth), float(v_num / depth)
        points.append((u, v, float(depth)))
        if not math.isfinite(u) or not math.isfinite(v):
            problem = f"corner {i}: non-finite projected coordinate"
            if strict:
                raise ValueError(problem)
            diagnostics.append(problem)
        if depth < 0.0:
            diagnostics.append(f"corner {i}: non-positive depth {depth:g}")
    return points, diagnostics
