"""The packages of a checkout's lake-manifest.json, each with its git repository at the revision the
manifest pins, and that repository wholly the files under the package's `.git`. `pack.sh` packs a
package's repository as those files, so it reads the packages through `pinned_packages` before it
writes anything; `lease.sh` checks the unpacked tree the same way, with the copy of this file
beside it, so that a repository the pack left out is not read from wherever it is on the node.

Usage: python3 packages.py <tree>, which exits 1 at the first package that fails.
"""
import json
import os
import subprocess
import sys
from pathlib import Path


# The environment of every git command here: the process's, without the variables that point git
# at another repository, at objects elsewhere or at other settings (`GIT_OBJECT_DIRECTORY`,
# `GIT_ALTERNATE_OBJECT_DIRECTORIES`, `GIT_DIR` and the others of `git rev-parse --local-env-vars`,
# which git clears when it runs a command in a submodule), so that a command reads the `.git` it
# is given alone, in the environment of the pack as in that of the node.
local = subprocess.run(["git", "rev-parse", "--local-env-vars"], capture_output=True, text=True,
                       check=True).stdout.split()
ENVIRONMENT = {name: value for name, value in os.environ.items() if name not in local}


def git(git_dir: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "--git-dir", str(git_dir), *args], capture_output=True,
                          text=True, env=ENVIRONMENT)


def outside(directory: Path) -> str | None:
    """How the repository of the package at `directory` lies in part outside its `.git`, as a
    phrase that follows the package's name, or `None` if it does not. A `.git` file (a linked
    worktree or a submodule) or link names a repository elsewhere. In a `.git` directory, a link
    that is absolute or leads out of it (an `objects` directory kept elsewhere, say) leaves its
    target out; a common directory other than `.git` itself, which a `commondir` file names, holds
    the objects and the refs; and an `objects/info/alternates` file lends the objects of another
    repository."""
    git_dir = directory / ".git"
    if git_dir.is_symlink() or not git_dir.is_dir():
        return "has a .git file or link, not its own repository"
    own = os.path.realpath(git_dir)
    for root, dirs, names in os.walk(git_dir):
        for entry in (*dirs, *names):
            path = os.path.join(root, entry)
            if os.path.islink(path):
                target = os.readlink(path)
                resolved = os.path.realpath(path)
                if os.path.isabs(target) or os.path.commonpath([resolved, own]) != own:
                    return f"has the link {path} to {target}, out of its .git"
    common = git(git_dir, "rev-parse", "--path-format=absolute", "--git-common-dir")
    if common.returncode != 0:
        return f"has a .git that git cannot read: {common.stderr.strip()}"
    if os.path.realpath(common.stdout.strip()) != own:
        return f"keeps its objects and refs in {common.stdout.strip()}, out of its .git"
    alternates = git_dir / "objects" / "info" / "alternates"
    if alternates.is_file() and alternates.read_text().strip():
        return f"reads objects of another repository ({alternates})"
    return None


def pinned_packages(tree: Path) -> dict[str, Path]:
    """The directory of each package of the manifest of `tree`, after resolving its links, by the
    package's name. Raises `ValueError` at the first package whose repository lies in part
    outside its `.git` or whose `HEAD` is not the revision the manifest pins."""
    packages = {}
    for package in json.loads((tree / "lake-manifest.json").read_text())["packages"]:
        # Lake's directory drops the guillemets of a name such as «doc-gen4».
        name = package["name"].removeprefix("«").removesuffix("»")
        directory = (tree / ".lake" / "packages" / name).resolve()
        if not (directory / ".git").exists():
            raise ValueError(f"package {name} has no git repository at {directory}")
        problem = outside(directory)
        if problem:
            raise ValueError(f"package {name} at {directory} {problem}")
        head = git(directory / ".git", "rev-parse", "--verify", "--quiet", "HEAD^{commit}")
        if head.returncode != 0 or head.stdout.strip() != package["rev"]:
            raise ValueError(f"package {name} at {directory} is at "
                             f"{head.stdout.strip() or 'no commit'}, the manifest pins "
                             f"{package['rev']}")
        packages[name] = directory
    return packages


if __name__ == "__main__":
    try:
        pinned_packages(Path(sys.argv[1]))
    except ValueError as problem:
        sys.exit(f"packages.py: {problem}")
