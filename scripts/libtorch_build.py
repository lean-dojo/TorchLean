#!/usr/bin/env python3
"""Build the LibTorch C ABI library through the selected SDK's CMake package.

Lake calls this helper even on cache hits, so a change to the SDK, toolchain, flags or source
contents never reuses an incompatible backend. Compilation needs a Linux host with a full LibTorch
SDK, while --resolve-home only checks the SDK layout and prints its path.

After a build, and again whenever the checker or docs/TRUST_BOUNDARIES.md changes, the helper runs
scripts/checks/libtorch_abi.py on the library: the operators it names and the torch symbols it
imports must be the TRUST lists, the SDK's generated operator headers must declare each listed
schema, and the SDK must define each torch symbol the library imports. A failed check fails the
build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile


SOURCES = (
    "buffer.cpp", "controls.cpp", "kernels.cpp", "torchlean.cpp", "matmul.cpp", "exact.cpp",
    "losses.cpp", "mx.cpp", "conv_pool.cpp", "tree.cpp", "replay.cpp",
    "replay_capture.cpp", "replay_launch.cpp", "unstable.cpp", "nvrtc.cpp", "hiprtc.cpp",
    "torchlean_libtorch.h", "replay.h", "replay_log.h", "abi.h", "operations.h", "binary.h",
    "stable.h", "schemas.h", "unstable.h", "gpu.h", "compiler.h", "exact.h",
    "CMakeLists.txt",
)
# `PATH` is among them: CMake selects tools through it, `nvcc` for the CUDA toolkit among them, and
# searches the prefixes above its directories for packages.
BUILD_ENV = (
    "PATH", "CXX", "CC", "CXXFLAGS", "CFLAGS", "CPPFLAGS", "LDFLAGS",
    "CPATH", "CPLUS_INCLUDE_PATH", "LIBRARY_PATH", "LD_LIBRARY_PATH",
    "CMAKE_PREFIX_PATH", "CMAKE_TOOLCHAIN_FILE", "CMAKE_GENERATOR",
    "CUDACXX", "CUDAHOSTCXX", "CUDA_HOME", "CUDA_PATH", "CUDAToolkit_ROOT",
    "CUDA_TOOLKIT_ROOT_DIR", "TORCH_CUDA_ARCH_LIST", "CMAKE_CUDA_ARCHITECTURES",
    "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "NVCC_CCBIN",
    "TORCHLEAN_CMAKE", "TORCHLEAN_CXX", "TORCHLEAN_LIBTORCH_CMAKE_ARGS",
    "CMAKE_ARGS", "CMAKE_CXX_COMPILER_LAUNCHER", "CMAKE_CUDA_COMPILER_LAUNCHER",
    # A ROCm torch's CMake configuration reads these (`-K rocm=true`).
    "ROCM_PATH", "HIP_PATH", "HIP_CLANG_PATH", "HIP_PLATFORM", "PYTORCH_ROCM_ARCH",
)


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def file_record(path: Path, *, contents: bool = True) -> dict:
    resolved = path.resolve(strict=True)
    stat = resolved.stat()
    record = {
        "path": str(path), "resolved": str(resolved), "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns,
    }
    if contents:
        record["sha256"] = file_hash(resolved)
    return record


def tree_records(root: Path, *, contents: bool = True) -> list[dict]:
    # Callers pass only the selected SDK and header directories, never the package's build cache.
    return [file_record(path, contents=contents) for path in sorted(root.rglob("*"))
            if path.is_file()]


def resolve_home(package: Path, configured: str | None) -> Path:
    value = (configured or "").strip()
    if not value:
        value = (os.environ.get("TORCHLEAN_LIBTORCH_HOME") or "libtorch").strip()
    if not value or value.startswith("-"):
        raise ValueError("libtorch_home must be a directory path, not an option")
    home = (package / value).resolve()
    for relative in ("include", "lib", "share/cmake/Torch/TorchConfig.cmake"):
        path = home / relative
        if not (path.is_file() if relative.endswith(".cmake") else path.is_dir()):
            raise ValueError(
                f"cuda=true or rocm=true requires a LibTorch SDK; missing {home / relative}. "
                "Pass -Klibtorch_home=/path/to/libtorch or set TORCHLEAN_LIBTORCH_HOME."
            )
    return home


def executable(name: str) -> Path:
    found = shutil.which(name)
    if not found:
        raise ValueError(f"required build tool not found: {name}")
    # Preserve the invocation name (clang++ can be a symlink to clang).
    return Path(os.path.abspath(found))


def tool_record(path: Path) -> dict:
    result = file_record(path)
    result["version"] = subprocess.check_output(
        [str(path), "--version"], text=True, stderr=subprocess.STDOUT
    )
    return result


def cmake_cache(path: Path) -> dict[str, str]:
    values = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line and not line.startswith(("#", "//")) and "=" in line:
                key, value = line.split("=", 1)
                values[key.split(":", 1)[0]] = value
    return values


def discovered_inputs(directory: Path) -> list[dict]:
    """Record the tools, libraries and CUDA toolkit files that the SDK's `CMakeCache.txt` names."""
    records = {}
    cache = cmake_cache(directory / "CMakeCache.txt")
    for key, value in cache.items():
        if key.endswith(("_COMPILER", "_LINKER", "_AR", "_RANLIB", "_MAKE_PROGRAM")):
            path = Path(value)
            if path.is_file():
                records[str(path)] = file_record(path)
        elif any(word in key.upper() for word in ("LIBRARY", "INCLUDE", "TOOLKIT")):
            for part in value.split(";"):
                path = Path(part)
                if path.is_absolute() and path.is_file():
                    records[str(path)] = file_record(path, contents=False)
    for key in ("CUDAToolkit_ROOT", "CUDA_TOOLKIT_ROOT_DIR", "CUDAToolkit_BIN_DIR"):
        root = Path(cache.get(key, ""))
        if not root.is_absolute():
            continue
        if key.endswith("BIN_DIR"):
            root = root.parent
        for relative in ("bin/nvcc", "bin/ptxas", "nvvm/bin/cicc", "bin/nvcc.profile",
                         "version.json", "version.txt"):
            path = root / relative
            if path.is_file():
                records[str(path)] = file_record(path)
    # CMake's file API lists all files read during configure, including toolkit modules.
    reply = directory / ".cmake/api/v1/reply"
    for file in sorted(reply.glob("cmakeFiles-v1-*.json")):
        for item in json.loads(file.read_text()).get("inputs", []):
            path = Path(item["path"])
            if path.is_absolute() and path.is_file() and not item.get("isGenerated"):
                records[str(path)] = file_record(path)
    # The C++ dependency files include CUDA and system headers outside the LibTorch prefix.
    # Hash the actual dependencies, without recursively walking a system/toolkit installation.
    for depfile in sorted((directory / "CMakeFiles/torchlean_libtorch.dir").glob("*.cpp.o.d")):
        text = depfile.read_text().replace("\\\n", "")
        for name in shlex.split(text.partition(":")[2]):
            path = Path(name)
            if not path.is_absolute():
                path = directory / path
            if str(path) not in records and path.is_file():
                records[str(path)] = file_record(path)
    return [records[key] for key in sorted(records)]


def write_json(path: Path, value: object) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")
        temporary = stream.name
    os.replace(temporary, path)


def run(command: list[str], *, env: dict[str, str]) -> None:
    # stdout is reserved for the fingerprint returned to Lake.
    print("+ " + " ".join(command), file=sys.stderr, flush=True)
    subprocess.run(command, check=True, env=env, stdout=sys.stderr)


def check_abi(package: Path, home: Path, output: Path, build: str, rocm: bool,
              env: dict[str, str]) -> None:
    """Run the ABI check on `output`, the library of the build with digest `build`, for a ROCm build
    if `rocm`, unless it passed with the same checker and TRUST file. The record is kept outside
    build.json, so a TRUST edit reruns the check without changing the fingerprint Lake sees."""
    checker = package / "scripts/checks/libtorch_abi.py"
    record_file = output.parent / "abi_check.json"
    record = {"build": build, "checker": file_record(checker),
              "trust": file_record(package / "docs/TRUST_BOUNDARIES.md")}
    try:
        if json.loads(record_file.read_text()) == record:
            return
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    record_file.unlink(missing_ok=True)
    run([sys.executable, "-I", str(checker), "--torch", str(home), "--library", str(output)] +
        (["--rocm"] if rocm else []), env=env)
    write_json(record_file, record)


# ELF section types, and the dynamic tags whose value is a string.
SHT_DYNAMIC, SHT_DYNSYM, SHT_GNU_VERDEF, SHT_GNU_VERNEED = 6, 11, 0x6FFFFFFD, 0x6FFFFFFE
DT_NEEDED = 1
DT_STRINGS = {DT_NEEDED, 14, 15, 29, 0x6FFFFEFA, 0x6FFFFEFB, 0x6FFFFEFC, 0x7FFFFFFD, 0x7FFFFFFF}


def name_wheel_files(library: Path, links: Path) -> None:
    """Rename each dependency of `library` that a link in `links` names (a soname of a ROCm wheel's
    library, csrc/libtorch/CMakeLists.txt) to the name of the file the link reaches, in its
    dependencies and in its version requirements. Each file name is its soname without the version,
    so it is written over the soname in the string table. A linker stores equal strings once and may
    store a string as the tail of a longer one, so the rename is refused when it would change a
    string that another entry reads, such as a version name equal to the soname, a symbol name, the
    runpath, or another dependency that begins within the soname or ends with it."""
    data = bytearray(library.read_bytes())
    if data[:6] != b"\x7fELF\x02\x01":
        raise ValueError(f"{library} is not a 64-bit little-endian ELF file")
    (section_offset,) = struct.unpack_from("<Q", data, 0x28)
    entry_size, count = struct.unpack_from("<HH", data, 0x3A)
    # (type, offset, size, link, info) of each section.
    sections = [struct.unpack_from("<4xI16xQQII", data, section_offset + index * entry_size)
                for index in range(count)]
    dynamic = next(section for section in sections if section[0] == SHT_DYNAMIC)
    strings = sections[dynamic[3]][1]
    # Dependencies, which the rename may write, and the other strings, which keep their bytes, each
    # with what reads it.
    names: set[int] = set()
    kept: dict[int, str] = {}
    for index in range(dynamic[2] // 16):
        tag, value = struct.unpack_from("<qQ", data, dynamic[1] + 16 * index)
        if tag == DT_NEEDED:
            names.add(value)
        elif tag in DT_STRINGS:
            kept.setdefault(value, "the dynamic entry")
    for kind, offset, size, _, info in sections:
        if kind == SHT_DYNSYM:
            for index in range(size // 24):
                (name,) = struct.unpack_from("<I", data, offset + 24 * index)
                kept.setdefault(name, "the symbol")
        elif kind == SHT_GNU_VERNEED:
            for _ in range(info):
                _, auxiliaries, file, auxiliary, following = struct.unpack_from(
                    "<HHIII", data, offset)
                names.add(file)
                entry = offset + auxiliary
                for _ in range(auxiliaries):
                    _, _, _, version, step = struct.unpack_from("<IHHII", data, entry)
                    kept.setdefault(version, "the version")
                    entry += step
                offset += following
        elif kind == SHT_GNU_VERDEF:
            raise ValueError(f"{library} defines symbol versions, which the rename does not read")
    # The end of each string an entry reads, relative to the string table.
    ends = {offset: data.index(0, strings + offset) - strings for offset in names | kept.keys()}
    renamed = False
    for offset in sorted(names):
        start, end = strings + offset, strings + ends[offset]
        soname = data[start:end].decode()
        link = links / soname
        if not link.is_symlink():
            continue
        file = link.resolve().name
        if len(file.encode()) > end - start:
            raise ValueError(f"{library}: cannot rename its dependency {soname} to {file}, "
                             "a longer name")
        readers = {**kept, **{other: "the dependency" for other in names - {offset}}}
        shared = sorted(other for other in readers
                        if other < ends[offset] and ends[other] > offset)
        if shared:
            other = data[strings + shared[0]:strings + ends[shared[0]]].decode()
            raise ValueError(f"{library}: cannot rename its dependency {soname} to {file}: "
                             f"{readers[shared[0]]} {other!r} shares its bytes")
        data[start:end] = file.encode().ljust(end - start, b"\0")
        renamed = True
    if renamed:
        temporary = library.with_name(library.name + ".renaming")
        temporary.write_bytes(data)
        temporary.chmod(library.stat().st_mode)
        os.replace(temporary, library)


def build(args: argparse.Namespace, package: Path, home: Path) -> str:
    if sys.platform != "linux":
        raise ValueError("cuda=true or rocm=true requires a Linux LibTorch SDK")
    if not args.build_dir or not args.lean_include:
        raise ValueError("building requires --build-dir and --lean-include")
    source = package / "csrc/libtorch"
    lean_include = Path(args.lean_include).resolve(strict=True)
    if not (lean_include / "lean/lean.h").is_file():
        raise ValueError(f"Lean headers not found in {lean_include}")
    for name in SOURCES:
        if not (source / name).is_file():
            raise ValueError(f"LibTorch backend source is missing: {source / name}")
    cmake = executable(os.environ.get("TORCHLEAN_CMAKE", "cmake"))
    compiler = executable(os.environ.get("TORCHLEAN_CXX") or os.environ.get("CXX") or "c++")
    extra = json.loads(os.environ.get("TORCHLEAN_LIBTORCH_CMAKE_ARGS", "[]"))
    if not isinstance(extra, list) or not all(isinstance(item, str) for item in extra):
        raise ValueError("TORCHLEAN_LIBTORCH_CMAKE_ARGS must be a JSON array of CMake -D options")
    for option in extra:
        if not option.startswith("-D") or "=" not in option:
            raise ValueError("extra CMake arguments must be individual -Dkey=value options")
        key = option[2:].split("=", 1)[0].split(":", 1)[0]
        if (key.startswith("TORCHLEAN_") or key in {
            "Torch_DIR", "Caffe2_DIR", "CMAKE_CXX_COMPILER", "CMAKE_BUILD_TYPE",
            "CMAKE_LIBRARY_OUTPUT_DIRECTORY", "CMAKE_SKIP_RPATH", "CMAKE_SKIP_INSTALL_RPATH",
            "CMAKE_INSTALL_RPATH", "CMAKE_INSTALL_RPATH_USE_LINK_PATH",
        }):
            raise ValueError(f"reserved build setting: {key}")

    configuration = {
        "format": 1, "package": str(package), "home": str(home),
        "cmake": tool_record(cmake), "compiler": tool_record(compiler),
        "python": file_record(Path(sys.executable)),
        "helper": file_record(Path(__file__).resolve()),
        "cmakelists": file_record(source / "CMakeLists.txt"),
        "environment": {name: os.environ.get(name) for name in BUILD_ENV},
        "cuda_home": args.cuda_home, "rocm": args.rocm, "extra": extra,
        "sdk_cmake": tree_records(home / "share/cmake"),
        "sdk_metadata": [
            file_record(home / name) for name in ("version.py", "build-version", "build-hash")
            if (home / name).is_file()
        ],
        # Header metadata detects an SDK swap. Hashing ~10k headers would slow every call.
        "sdk_headers": tree_records(home / "include", contents=False),
        # SDK DSOs can be several GB each. Replacement metadata, including ctime and
        # resolved symlinks, is tracked without rereading every DSO on every Lake call.
        "sdk_libraries": tree_records(home / "lib", contents=False),
        "lean_headers": tree_records(lean_include),
    }
    inputs = {
        "configuration": configuration,
        "sources": [file_record(path) for path in sorted(source.iterdir())
                    if path.suffix in (".cpp", ".h", ".hpp")],
    }
    build_root = Path(args.build_dir).resolve() / "libtorch"
    build_root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    # TorchConfig.cmake also reads this variable. Pinning it keeps a second SDK from winning
    # discovery.
    env["TORCH_INSTALL_PREFIX"] = str(home)
    # Lock here as well: direct Lake or helper invocations skip the wrapper's checkout lock.
    import fcntl
    with (build_root / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        directory = build_root / "cmake"
        # CMake links into `staging`, and the library replaces `output` once complete, so a process
        # that loads `output` during a rebuild finds the previous library.
        staging = directory / "output"
        output = build_root / "libtorchlean_libtorch.so"
        state_file = build_root / "build.json"
        try:
            previous = json.loads(state_file.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            previous = {}
        signature = digest(inputs)
        discovered = discovered_inputs(directory)
        if (previous.get("signature") == signature
                and previous.get("discovered") == discovered
                and output.is_file()
                and previous.get("output_sha256") == file_hash(output)):
            check_abi(package, home, output, digest(previous), args.rocm, env)
            return digest(previous)

        # A changed compiler, SDK, header or flag must not survive CMake's own timestamp cache,
        # so a miss reconfigures from scratch. An unchanged build returns above without CMake.
        if directory.exists():
            shutil.rmtree(directory)
        query = directory / ".cmake/api/v1/query"
        query.mkdir(parents=True)
        (query / "cmakeFiles-v1").touch()
        command = [
            str(cmake), "-S", str(source), "-B", str(directory), "-G", "Unix Makefiles",
            "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CXX_COMPILER={compiler}",
            f"-DTORCHLEAN_LIBTORCH_HOME={home}", f"-DTORCHLEAN_LEAN_INCLUDE={lean_include}",
            f"-DTORCHLEAN_OUTPUT_DIR={staging}",
        ]
        if args.cuda_home:
            if args.cuda_home.startswith("-"):
                raise ValueError("cuda_home must be a directory path, not an option")
            toolkit = str((package / args.cuda_home).resolve())
            command.extend([f"-DCUDAToolkit_ROOT={toolkit}", f"-DCUDA_TOOLKIT_ROOT_DIR={toolkit}"])
        if args.rocm:
            command.append("-DTORCHLEAN_ROCM=ON")
        command.extend(extra)
        run(command, env=env)
        jobs = os.environ.get("TORCHLEAN_LIBTORCH_JOBS", "2")
        if not jobs.isdigit() or int(jobs) < 1:
            raise ValueError("TORCHLEAN_LIBTORCH_JOBS must be a positive integer")
        run([str(cmake), "--build", str(directory), "--target", "torchlean_libtorch",
             "--parallel", jobs], env=env)
        built = staging / output.name
        if not built.is_file():
            raise ValueError(f"CMake did not produce the LibTorch backend: {built}")
        if args.rocm and (staging / "rocm-sonames").is_dir():
            name_wheel_files(built, staging / "rocm-sonames")
        os.replace(built, output)
        state = {
            "signature": signature, "inputs": inputs,
            "discovered": discovered_inputs(directory),
            "sdk": (directory / "sdk.txt").read_text(),
            "output": str(output), "output_sha256": file_hash(output),
        }
        write_json(state_file, state)
        check_abi(package, home, output, digest(state), args.rocm, env)
        return digest(state)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--libtorch-home")
    parser.add_argument("--build-dir")
    parser.add_argument("--lean-include")
    parser.add_argument("--cuda-home", default="")
    parser.add_argument("--rocm", action="store_true",
                        help="build for a ROCm torch, with the HIP runtime and hipRTC")
    parser.add_argument("--resolve-home", action="store_true")
    args = parser.parse_args()
    try:
        package = Path(args.package_dir).resolve(strict=True)
        home = resolve_home(package, args.libtorch_home)
        print(home if args.resolve_home else build(args, package, home))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"error: LibTorch build: {error}", file=sys.stderr)
        if args.rocm:
            print("rocm=true requires a compatible ROCm LibTorch SDK, and its CMake discovery "
                  "a ROCm installation (ROCM_PATH) and PYTORCH_ROCM_ARCH.", file=sys.stderr)
        else:
            print("cuda=true requires a compatible LibTorch CUDA SDK. "
                  "SDK CMake discovery may require a matching CUDA development toolkit.",
                  file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
