"""Explicitly build optional plain-C kernels with a local C compiler.

No packages are downloaded or installed. For example, pass --compiler to an
existing TCC on Windows, or use the default cc/clang/gcc discovery on POSIX.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", help="Existing TCC, GCC or Clang executable")
    parser.add_argument("--native-cpu", action="store_true", help="Optimize for this host CPU; do not copy that binary to other hosts")
    args = parser.parse_args(argv)
    compiler = args.compiler or next((shutil.which(name) for name in
        ("cc", "clang", "gcc", "tcc") if shutil.which(name)), None)
    if compiler is None:
        parser.error("No local C compiler found; specify --compiler. No environment changes were made.")
    compiler = str(Path(compiler).resolve())
    # A source checkout can use the deployable core layout or an immutable
    # historical snapshot. Always build beside the source actually selected.
    source = next((path for path in (ROOT / "extras/white_line/_native_lsd.c",
                                    ROOT / "core/white_line/_native_lsd.c",
                                    ROOT / "white_line/_native_lsd.c") if path.is_file()), None)
    if source is None:
        parser.error("Native source missing from the optional extensions or historical checkout")
    directory = source.parent / "_native_bin"
    directory.mkdir(exist_ok=True)
    suffix = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    binary = directory / ("lsd_native" + suffix)
    temporary = directory / ("lsd_native.building" + suffix)
    is_tcc = Path(compiler).stem.lower() == "tcc"
    is_zig = Path(compiler).stem.lower() == "zig"
    flags = ["-shared"] if is_tcc else ["-shared", "-O3", "-fno-fast-math", "-ffp-contract=off"]
    if args.native_cpu:
        if is_tcc:
            parser.error("--native-cpu requires an optimizing GCC/Clang-compatible compiler")
        flags.append("-march=native")
    if sys.platform != "win32":
        flags += ["-fPIC"]
    command = [compiler, *(["cc"] if is_zig else []), *flags, str(source), "-o", str(temporary)]
    build_environment = None
    if is_zig:
        if sys.platform == "win32" and platform.machine().lower() in ("amd64", "x86_64"):
            command[2:2] = ["-target", "x86_64-windows-gnu"]
        cache = ROOT / "outputs/toolchains/zig-cache"
        build_environment = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(cache / "global"),
            ZIG_LOCAL_CACHE_DIR=str(cache / "local"))
    if sys.platform != "win32":
        command.append("-lm")
    subprocess.run(command, check=True, cwd=ROOT, env=build_environment)
    # Replace only after the compiler succeeds; running processes must release
    # their existing DLL before explicitly rebuilding it on Windows.
    temporary.replace(binary)
    version = subprocess.run([compiler, "version" if is_zig else "-v"], text=True, capture_output=True, check=False)
    manifest = dict(schema="white-line-native-lsd-v1", abi=1,
        created_utc=datetime.now(timezone.utc).isoformat(), platform=sys.platform,
        machine=platform.machine(), compiler=dict(path=compiler,
            version=(version.stdout + version.stderr).strip()), command=command,
        native_cpu=bool(args.native_cpu),
        source_sha256=sha256(source), binary=binary.name, binary_sha256=sha256(binary))
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    main()
