#!/usr/bin/env bash
# Pack this checkout for a GPU node that runs `scripts/amd/lease.sh` and clones nothing: the tree as
# it is (tracked and untracked files that git does not ignore), each package of lake-manifest.json
# with its git repository and without its build, and FloatLib's build of the modules the GPU checks
# import (`TorchLeanTest.GPU.Main`), which Lake reuses on a host with the same toolchain because
# FloatLib's traces hash contents, not paths or hosts. Mathlib's build comes from its cache on
# the node (`lake exe cache get`). TorchLean's own build is not packed: every module's trace
# includes the hash of the CPU tensor library, which the node's C compiler builds, so all of it
# would rebuild.
#
# Usage: scripts/amd/pack.sh <output.tar.gz>, with the output outside the checkout and its packages,
# each after resolving its links.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: scripts/amd/pack.sh <output.tar.gz>" >&2
  exit 2
fi
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
output="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$1")"
if command -v pigz >/dev/null 2>&1; then compress=(pigz -6); else compress=(gzip -6); fi

start=$(date +%s)
python3 - "$repo" "$output" "${compress[@]}" <<'PY'
import atexit
import datetime
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

repo = Path(sys.argv[1])
output, compress = sys.argv[2], sys.argv[3:]
sys.dont_write_bytecode = True
sys.path.insert(0, str(repo / "scripts" / "checks"))
from dependency_audit import header_imports, mask_comments_and_strings
prefix = "torchlean"
counts = {}


def add(path: Path, name: str, group: str) -> None:
    archive.add(path, arcname=f"{prefix}/{name}", recursive=False)
    counts[group] = counts.get(group, 0) + 1


def git(*args: str, cwd: Path = repo) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout


# The packages of the manifest, each at its pinned revision. The pack carries a package's
# repository as the files under its `.git`, so `pinned_packages` refuses one that lies in part
# elsewhere, which the pack would leave out.
sys.path.insert(0, str(repo / "scripts" / "amd"))
from packages import pinned_packages
try:
    packages = pinned_packages(repo)
except ValueError as problem:
    sys.exit(f"pack.sh: {problem}")
floatlib = packages["floatlib"]
build = floatlib / ".lake" / "build"

# The tarball and its partial file, which is in the tarball's directory, must not be packed:
# refuse a destination in the tree, in a package or in FloatLib's build, each after resolving its
# links, before the partial file opens.
for source in (repo, *packages.values(), build):
    source = os.path.realpath(source)
    if os.path.commonpath([output, source]) == source:
        print(f"pack.sh: the output {output} is inside {source}, which the pack reads",
              file=sys.stderr)
        sys.exit(2)
# The partial file is a new file that no other name links to (`mkstemp` creates it exclusively),
# so writing it changes no other file; it replaces the output only once the pack has succeeded,
# and a pack that stops before then removes it.
descriptor, partial = tempfile.mkstemp(dir=os.path.dirname(output),
                                       prefix=os.path.basename(output) + ".", suffix=".partial")
umask = os.umask(0)
os.umask(umask)
os.fchmod(descriptor, 0o666 & ~umask)
sink = os.fdopen(descriptor, "wb")


@atexit.register
def discard_partial() -> None:
    if os.path.exists(partial):
        os.unlink(partial)


compressor = subprocess.Popen(compress, stdin=subprocess.PIPE, stdout=sink)
archive = tarfile.open(fileobj=compressor.stdin, mode="w|")

# The tree: what `git status` sees, without deleted files.
files = git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0")
for name in sorted(set(f for f in files if f)):
    path = repo / name
    if path.is_symlink() or path.is_file():
        add(path, name, "tree")

# The packages, with their repositories, so that Lake finds each at its manifest revision.
for name, directory in packages.items():
    for root, dirs, names in os.walk(directory):
        here = Path(root)
        dirs[:] = [d for d in dirs if d != ".lake"]
        # Directories too, so that the repositories keep their empty ones.
        for entry in [*dirs, *names]:
            path = here / entry
            add(path, f".lake/packages/{name}/{path.relative_to(directory)}", "packages")

# FloatLib's build of the modules the GPU checks import, found through the import headers of the
# tree's and FloatLib's sources, read as the dependency checks read them. A header that reader
# cannot read stops the pack, in FloatLib's sources too: an import it cannot follow would leave a
# module out of the pack, and Lean refuses an `import` after the header.
seen, floatlib_modules, stack = set(), [], ["TorchLeanTest.GPU.Main"]
while stack:
    module = stack.pop()
    if module in seen:
        continue
    seen.add(module)
    relative = module.replace(".", "/") + ".lean"
    for source_root in (repo, floatlib):
        if (source_root / relative).is_file():
            if source_root == floatlib:
                floatlib_modules.append(module)
            edges, problems = header_imports(
                module, relative, mask_comments_and_strings((source_root / relative).read_text()))
            if problems:
                sys.exit(f"pack.sh: {source_root / relative}:{problems[0][0]}: {problems[0][1]}")
            stack.extend(edge.dst for edge in edges)
            break
for module in sorted(floatlib_modules):
    stem = module.replace(".", "/")
    for kind in ("lib/lean", "ir"):
        directory = build / kind / os.path.dirname(stem)
        base = os.path.basename(stem) + "."
        if not directory.is_dir():
            continue
        for entry in sorted(os.listdir(directory)):
            path = directory / entry
            if entry.startswith(base) and path.is_file():
                relative = path.relative_to(build / kind)
                add(path, f".lake/packages/floatlib/.lake/build/{kind}/{relative}",
                    "floatlib build")

status = git("status", "--short")
note = (f"commit {git('rev-parse', 'HEAD').strip()}\n"
        f"packed {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ}\n"
        f"floatlib modules {len(floatlib_modules)}\n"
        f"files {json.dumps(counts)}\n"
        f"git status --short:\n{status}")
info = tarfile.TarInfo(f"{prefix}/PACKED.txt")
data = note.encode()
info.size = len(data)
info.mtime = int(os.path.getmtime(repo / "lake-manifest.json"))
archive.addfile(info, io.BytesIO(data))
archive.close()
compressor.stdin.close()
if compressor.wait() != 0:
    sys.exit(f"pack.sh: {' '.join(compress)} failed")
sink.close()
os.replace(partial, output)
print(note, file=sys.stderr)
PY
echo "pack.sh: $output, $(du -h "$output" | cut -f1), $(( $(date +%s) - start )) s" >&2
