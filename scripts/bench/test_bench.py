#!/usr/bin/env python3
"""Check that `bench.py`'s source digest covers every input of the build: the build scripts that
`lakefile.lean` names, in this checkout, and a change to any input of a small tree."""
import importlib.util
import os
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SPEC = importlib.util.spec_from_file_location("bench", os.path.join(HERE, "bench.py"))
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)

LAKEFILE = '''target t pkg : FilePath := do
  let scriptJob ← inputFile (pkg.dir / "scripts/build.py") false
lean_exe lint where
  srcDir := "tools"
'''


def write(tree, rel, text):
    path = os.path.join(tree, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


class SourceDigest(unittest.TestCase):
    def test_checkout(self):
        inputs = set(bench.build_inputs(ROOT))
        for rel in ["lakefile.lean", "scripts/lean_allocator.py", "scripts/libtorch_build.py",
                    "scripts/checks/repo_lint.py", "csrc/runtime/allocator.cpp"]:
            self.assertIn(rel, inputs)

    def test_every_input_changes_it(self):
        with tempfile.TemporaryDirectory() as tree:
            write(tree, "lakefile.lean", LAKEFILE)
            for rel in ["scripts/build.py", "tools/Main.lean", "csrc/a.c", "TorchLean/A.lean"]:
                write(tree, rel, "a")
            write(tree, "scripts/other.py", "a")
            digest, count = bench.source_digest(tree)
            self.assertEqual(count, 5)
            for rel in ["scripts/build.py", "tools/Main.lean", "csrc/a.c", "TorchLean/A.lean"]:
                write(tree, rel, "b")
                changed, _ = bench.source_digest(tree)
                self.assertNotEqual(changed, digest, rel)
                digest = changed
            write(tree, "scripts/other.py", "b")
            self.assertEqual(bench.source_digest(tree)[0], digest)


if __name__ == "__main__":
    unittest.main()
