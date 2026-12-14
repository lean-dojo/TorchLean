"""The geometry of ONNX's ``Resize`` and ``Upsample`` for ``torchlean.onnx``: the output extent of
each resized axis, and the input positions (taps) and weights that each output position reads.
Everything here is computed at import, in Python and NumPy, from the node's attributes and the
known scales or sizes; ``torchlean.onnx`` turns the taps into gathers and weighted sums of the
program (``_resized``).

* Extents (``scaled_extents``, ``extent``). From scales, the three rules that the producers and
  runtimes of ONNX files use, onnxruntime's, ``onnx.reference``'s and PyTorch's; a declared output
  extent is taken where one of them gives it, an undeclared one is onnxruntime's.
* Coordinates and weights (``source``, ``coefficients``, ``taps``). The schema's source
  coordinate of every ``coordinate_transformation_mode`` in binary64, and the weights of
  ``nearest`` (every ``nearest_mode``), ``linear`` and ``cubic``, with or without ``antialias``,
  as ``onnx.reference`` computes them (``_nearest_coeffs``, ``_linear_coeffs``,
  ``_cubic_coeffs``).

``call`` is the node being translated (``torchlean.onnx._Call``): its attributes (``attr``), its
first operand (``value``), its outputs' declared shapes (``declared``) and its refusal
(``fail``)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


def cubic(ratio: float, a: float) -> list[float]:
    """The weights of the four taps around a source coordinate at ``ratio`` past its floor, of
    the cubic convolution kernel with coefficient ``a`` (``cubic_coeff_a``), as ``onnx.reference``'s
    ``_cubic_coeffs`` computes them."""
    return [((a * (ratio + 1) - 5 * a) * (ratio + 1) + 8 * a) * (ratio + 1) - 4 * a,
            ((a + 2) * ratio - (a + 3)) * ratio * ratio + 1,
            ((a + 2) * (1 - ratio) - (a + 3)) * (1 - ratio) * (1 - ratio) + 1,
            ((a * ((1 - ratio) + 1) - 5 * a) * ((1 - ratio) + 1) + 8 * a) * ((1 - ratio) + 1)
            - 4 * a]


def coefficients(call: Any, mode: str, ratio: float, scale: float) -> list[float]:
    """The weights of the taps of one output position at ``ratio`` in (0, 1] (onnx.reference's
    ``_nearest_coeffs``, ``_linear_coeffs``, ``_cubic_coeffs`` and their antialiased forms)."""
    antialias = bool(call.attr("antialias", 0))
    if mode == "nearest":
        if float(ratio).is_integer():
            return [0.0, 1.0]
        rule = call.attr("nearest_mode", "round_prefer_floor")
        if rule == "simple":
            # Resize-10 and Upsample (onnxruntime's rule): floor upsampling, ceil downsampling.
            return [0.0, 1.0] if scale < 1 else [1.0, 0.0]
        choices = {"round_prefer_floor": ratio > 0.5, "round_prefer_ceil": ratio >= 0.5,
                   "floor": False, "ceil": True}
        if rule not in choices:
            raise call.fail(f"nearest_mode={rule!r} is not a mode of the schema")
        return [0.0, 1.0] if choices[rule] else [1.0, 0.0]
    if mode == "linear":
        if not antialias:
            return [1 - ratio, ratio]
        scale = min(scale, 1.0)
        start = int(math.floor(-1 / scale) + 1)
        weights = [min(max(1 - abs((i - ratio) * scale), 0.0), 1.0)
                   for i in range(start, start + 2 - 2 * start)]
        return [w / sum(weights) for w in weights]
    a = float(call.attr("cubic_coeff_a", -0.75))
    if not antialias:
        return cubic(ratio, a)
    scale = min(scale, 1.0)

    def f(x: float) -> float:
        x = abs(x)
        if x <= 1:
            return (a + 2) * x ** 3 - (a + 3) * x ** 2 + 1
        return a * x ** 3 - 5 * a * x ** 2 + 8 * a * x - 4 * a if x < 2 else 0.0
    start = int(math.floor(-2 / scale) + 1)
    weights = [f(scale * (i - ratio)) for i in range(start, 2 - start)]
    return [w / sum(weights) for w in weights]


def source(call: Any, transform: str, n: int, out: int, scale: float,
            roi: tuple[float, float] | None) -> np.ndarray:
    """The schema's source coordinate of each output position of an axis of ``n`` entries
    resized to ``out`` at ``scale``."""
    y = np.arange(out, dtype=np.float64)
    if transform == "align_corners":
        return np.zeros(out) if out == 1 else y * (n - 1) / (out - 1)
    if transform == "asymmetric":
        return y / scale
    if transform == "pytorch_half_pixel":
        # The schema (and onnxruntime) take 0 at an output of one entry; onnx.reference -0.5.
        return np.zeros(out) if out == 1 else (y + 0.5) / scale - 0.5
    if transform == "half_pixel":
        return (y + 0.5) / scale - 0.5
    if transform == "half_pixel_symmetric":
        offset = n / 2 * (1 - out / (scale * n))
        return offset + (y + 0.5) / scale - 0.5
    if transform == "tf_half_pixel_for_nn":
        return (y + 0.5) / scale
    if transform == "tf_crop_and_resize":
        start, end = roi
        if out == 1:
            return np.full(out, 0.5 * (start + end) * (n - 1))
        return start * (n - 1) + y * (end - start) * (n - 1) / (out - 1)
    raise call.fail(f"coordinate_transformation_mode={transform!r} is not a mode of the schema")


def taps(call: Any, mode: str, transform: str, n: int, out: int, scale: float,
          roi: tuple[float, float] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """The input position (clamped to the axis, as edge padding reads it) and the weight of each
    tap of each output position, ``[out, taps]``, and where tf_crop_and_resize extrapolates."""
    x = source(call, transform, n, out, scale, roi)
    outside = (x < 0) | (x > n - 1) if transform == "tf_crop_and_resize" else None
    floor = np.floor(x).astype(np.int64)
    ratios = np.where(x == floor, 1.0, x - floor)
    weights = np.array([coefficients(call, mode, float(r), scale) for r in ratios],
                       dtype=np.float64).reshape(out, -1)
    taps = weights.shape[1]
    # The taps nearest x, ties to the smaller index: onnx.reference's neighbors in edge-padded
    # coordinates (`_interpolate_1d_along_axis`).
    pad = -(-taps // 2)
    padded = x + pad
    base = np.floor(padded).astype(np.int64)
    fraction = padded - base
    if taps % 2 == 0:
        offset = np.where(fraction == 0, -(taps // 2), -(taps // 2) + 1)
    else:
        offset = np.where(fraction <= 0.5, -((taps - 1) // 2), -((taps - 1) // 2) + 1)
    positions = (base + offset)[:, None] + np.arange(taps)[None, :] - pad
    if call.attr("exclude_outside", 0):
        weights = np.where((positions < 0) | (positions >= n), 0.0, weights)
        totals = weights.sum(axis=1, keepdims=True)
        weights = weights / np.where(totals == 0, 1.0, totals)
    return np.clip(positions, 0, n - 1), weights, outside


def binary32_preimage(scale: float) -> tuple[float, float]:
    """The least and the greatest binary64 value whose binary32 rounding (to nearest, ties to
    even) is the binary32 value ``scale``: the midpoints with its binary32 neighbours, which
    binary64 holds exactly, or the binary64 value next to one that rounds away."""
    f = np.float32(scale)
    below, above = (float(np.nextafter(f, np.float32(t))) for t in (-np.inf, np.inf))
    low, high = (below + float(f)) / 2, (float(f) + above) / 2
    if np.float32(low) != f:
        low = float(np.nextafter(low, np.inf))
    if np.float32(high) != f:
        high = float(np.nextafter(high, -np.inf))
    return low, high


def scaled_extents(call: Any, n: int, scale: float) -> list[tuple[str, range, float]]:
    """The extent rules for an axis of ``n`` entries resized by the binary32 ``scale``, each with
    the extents it gives and the scale its coordinates divide by (the node's, in all three):

    * onnxruntime's (``UpsampleBase``, ``static_cast<int64_t>(scales[i] * input_dims[i])``): ``n``
      converted to binary32 times the scale, rounded once in binary32, truncated;
    * ``onnx.reference``'s (and ONNX shape inference's): the product in binary64, truncated;
    * PyTorch's (``F.interpolate``, ATen's ``compute_output_size``, which torch.onnx's dynamo
      exporter declares): ``n`` times the binary64 scale factor in binary64, truncated, for every
      binary64 factor whose binary32 rounding is ``scale``, since the file holds that rounding.

    Where the product lies within rounding of an integer they differ by one: ``15 * 4.2`` is
    ``62`` in onnxruntime and ``onnx.reference`` and ``63`` in PyTorch, ``5 * 1.4f`` is ``7`` in
    onnxruntime and PyTorch and ``6`` in ``onnx.reference``."""
    f = np.float32(scale)
    runtime = np.float32(np.float32(n) * f)
    low, high = binary32_preimage(f)
    if not np.isfinite(runtime) or max(float(runtime), n * high) >= 2.0 ** 63:
        raise call.fail(f"an axis of {n} entries scaled by {scale} has no int64 extent")
    reference = int(n * float(f))
    return [("onnxruntime", range(int(runtime), int(runtime) + 1), float(f)),
            ("onnx.reference", range(reference, reference + 1), float(f)),
            ("PyTorch", range(int(n * low), int(n * high) + 1), float(f))]


def extent(call: Any, axis: int, n: int, rules: Sequence[tuple[str, range, float]]
            ) -> tuple[int, float]:
    """The extent and the coordinate scale of the resized ``axis`` of ``n`` entries, from the
    extent ``rules`` (``scaled_extents`` and the ``keep_aspect_ratio_policy`` rules): where the
    node's output declares its extent along ``axis``, the first rule that gives it, and a
    declared extent that no rule gives is refused; where it does not, the first rule's,
    onnxruntime's."""
    declared = call.declared(0)
    if declared is not None and len(declared) == len(np.shape(call.value(0))) and \
            declared[axis] is not None:
        for _, extents, scale in rules:
            if declared[axis] in extents:
                return declared[axis], scale
        given = ", ".join(f"{name} {' or '.join(str(e) for e in extents)}"
                          for name, extents, _ in rules)
        raise call.fail(f"output {call.node.output[0]!r} is declared with {declared[axis]} "
                        f"entries along axis {axis}, which no extent rule gives for {n} "
                        f"entries ({given})")
    _, extents, scale = rules[0]
    return extents[0], scale
