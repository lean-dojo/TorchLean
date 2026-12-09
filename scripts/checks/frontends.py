"""The releases of the Python frontends that TorchLean's live interop checks are run with.

A frontend counts as installed when its module imports and the `__version__` of that module is
its release in `RELEASES` or a later version in Python's version order (PEP 440): for 2.13.0,
`2.13.0+cpu`, `2.13.0.post1` and `2.13.1rc1` count, `2.13.0rc1` and `2.13.0.dev1` do not.
`scripts/checks/test_python_boundary.py` imports this module, and the PyTorch parity check of
emitted modules (`TorchLeanTest/Interop/IRPyTorch.lean`) runs
`python3 -B scripts/checks/frontends.py torch`, which prints the requirement, such as
`PyTorch 2.13.0 or later`, and exits with status 0 exactly when it is met.
"""

from __future__ import annotations

import importlib
import re
import sys

#: The name and release of each frontend. The recorded StableHLO modules use operations, such as
#: `stablehlo.fma`, that the parser of a JAX before 0.12.1 does not read.
RELEASES = {"torch": ("PyTorch", "2.13.0"), "jax": ("JAX", "0.12.1")}

# A PEP 440 version: an epoch, the release, a pre-release, a post-release, a development release
# and a local label, in that order, each but the release optional.
_VERSION = re.compile(
    r"v?(?:(?P<epoch>[0-9]+)!)?(?P<release>[0-9]+(?:\.[0-9]+)*)"
    r"(?P<pre>[-_.]?(?:alpha|beta|preview|pre|rc|a|b|c)[-_.]?[0-9]*)?"
    r"(?P<post>-[0-9]+|[-_.]?(?:post|rev|r)[-_.]?[0-9]*)?"
    r"(?P<dev>[-_.]?dev[-_.]?[0-9]*)?"
    r"(?:\+[a-z0-9]+(?:[-_.][a-z0-9]+)*)?", re.IGNORECASE)


def meets(version: str, release: str) -> bool:
    """Whether `version` is the final release `release` or a later version; a version that is not
    one of PEP 440 does not count."""
    match = _VERSION.fullmatch(version.strip())
    if match is None:
        return False
    if int(match["epoch"] or 0):
        return True
    have = [int(part) for part in match["release"].split(".")]
    want = [int(part) for part in release.split(".")]
    width = max(len(have), len(want))
    have, want = have + [0] * (width - len(have)), want + [0] * (width - len(want))
    if have != want:
        return have > want
    # The same release: its pre-releases and development releases come before it, its
    # post-releases, and their development releases, after it.
    return match["pre"] is None and (match["dev"] is None or match["post"] is not None)


def requirement(package: str) -> str:
    """The requirement on `package`, such as `PyTorch 2.13.0 or later`."""
    name, release = RELEASES[package]
    return f"{name} {release} or later"


def installed(package: str) -> bool:
    """Whether `package` imports and its `__version__` meets its release in `RELEASES`."""
    try:
        version = str(importlib.import_module(package).__version__)
    except Exception:
        return False
    return meets(version, RELEASES[package][1])


if __name__ == "__main__":
    print(requirement(sys.argv[1]))
    sys.exit(0 if installed(sys.argv[1]) else 1)
