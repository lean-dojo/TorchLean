"""Call the same Lean checker through an optional extension or an executable."""

from __future__ import annotations

import importlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
import subprocess


#: The status of the finding of each check when that check passed. Every other status, and every
#: status of a check not named here, is a failure.
PASSED = {"types": "checked", "execute": "executed", "compare": "compared"}

#: The statuses a finding may have.
STATUSES = frozenset(PASSED.values()) | {"failed", "unsupported"}


def passed(finding: dict) -> bool:
    """Whether the finding `finding` of a validated report records a passed check."""
    return finding["status"] == PASSED.get(finding["name"])


class Checker:
    """Resolve the checker once.

    The executable is ``checker`` if given, else ``TORCHLEAN_VERIFY`` if set. Without either,
    the native ``_torchlean`` extension is used when installed, and the built
    ``.lake/build/bin/verify`` otherwise.
    """

    def __init__(self, checker: str | Path | Sequence[str] | None):
        self._native = None
        self._command: list[str] = []
        configured = os.environ.get("TORCHLEAN_VERIFY")
        if checker is None and not configured:
            try:
                self._native = importlib.import_module("_torchlean")
            except ModuleNotFoundError as error:
                if error.name != "_torchlean":
                    raise
            if self._native is not None:
                if not all(callable(getattr(self._native, name, None))
                           for name in ("check", "op_table")):
                    raise RuntimeError("the installed _torchlean extension has an incompatible API")
                return
        if isinstance(checker, (str, Path)):
            self._command = [str(checker), "ir"]
        elif checker is not None:
            if (not isinstance(checker, Sequence) or not checker
                    or not all(isinstance(argument, str) for argument in checker)):
                raise TypeError("checker must be a path or a nonempty sequence of command arguments")
            self._command = list(checker)
        elif configured:
            self._command = [configured, "ir"]
        else:
            executable = Path(__file__).resolve().parents[2] / ".lake/build/bin/verify"
            if not executable.is_file():
                raise FileNotFoundError(
                    "Install the optional TorchLean Python binding or build the `verify` "
                    "executable with scripts/lake.sh build verify. You can also supply checker= "
                    "with a command ending in `verify ir`. Verification never starts a build.")
            self._command = [str(executable), "ir"]

    def _run(self, arguments: Sequence[str], *, report: bool = False
             ) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(self._command + list(arguments), capture_output=True,
                                text=True, check=False)
        if result.returncode not in ((0, 1) if report else (0,)):
            raise RuntimeError(
                f"TorchLean checker exited with {result.returncode}: {result.stderr.strip()}")
        return result

    def op_table(self, names: Sequence[str], directory: Path) -> str:
        """Return the JSON text of Lean's op table for the dtypes `names`."""
        if self._native is not None:
            return self._native.op_table(json.dumps(list(names)))
        path = directory / "op-table.json"
        self._run(["--op-table", str(path), *names])
        return path.read_text(encoding="utf-8")

    def check(self, source: str, requests: Sequence[str], directory: Path, *,
              bitwise: bool = False) -> dict:
        """Run the checks `requests` and validate the report the same way for native and
        subprocess calls. With `bitwise` set, `compare` also compares the bit patterns of NaNs.

        The report must name the requested checks in order, give each finding a known status and a
        message, and give the verdict `ok` exactly when every finding has its check's passing
        status, and a subprocess must exit with 0 exactly then.
        """
        status = None
        stderr = ""
        if self._native is None:
            path = directory / "artifact.json"
            path.write_text(source, encoding="utf-8")
            flags = ["--bitwise"] if bitwise else []
            result = self._run([*flags, str(path), *requests], report=True)
            output, stderr, status = result.stdout, result.stderr, result.returncode
        else:
            output = self._native.check(
                source, json.dumps({"checks": list(requests), "bitwise": bitwise}))
        try:
            report = json.loads(output)
        except (json.JSONDecodeError, TypeError) as error:
            raise RuntimeError(f"checker did not produce a JSON report: {stderr.strip()}") from error
        if not isinstance(report, dict) or report.get("format") != "torchlean.verification":
            raise RuntimeError("checker returned an unknown verification report format")
        findings = report.get("checks")
        if (not isinstance(findings, list) or not all(isinstance(item, dict) for item in findings)
                or [item.get("name") for item in findings] != list(requests)
                or type(report.get("ok")) is not bool):
            raise RuntimeError("checker report does not cover the requested checks")
        if not all(item.get("status") in STATUSES and isinstance(item.get("message"), str)
                   for item in findings):
            raise RuntimeError("checker report has a finding without a known status and message")
        if report["ok"] != all(passed(item) for item in findings):
            raise RuntimeError("checker verdict conflicts with the statuses of its checks")
        if status is not None and (status == 0) != report["ok"]:
            raise RuntimeError("checker exit status conflicts with its verification report")
        return report
