"""Shared execution-source fingerprints for CPU replay and renderer comparisons."""
from hashlib import sha256


PACKAGE_DIRS = ("white_line", "core/white_line", "extras/white_line")
NATIVE_SUFFIXES = {".c", ".h", ".cpp", ".hpp", ".cu", ".cuh"}


def source_hashes(root, *, excluded=()):
    paths = set(root.glob("*.py"))
    for folder in PACKAGE_DIRS:
        paths.update(p for p in (root / folder).rglob("*")
                     if p.is_file() and (p.suffix == ".py" or p.suffix in NATIVE_SUFFIXES))
    for folder in ("experiments", "examples", "scripts"):
        paths.update((root / folder).rglob("*.py"))
    for folder in ("white_line/baselines", "configs"):
        paths.update((root / folder).rglob("*.json"))
    for name in ("pyproject.toml", "core/pyproject.toml", "extras/pyproject.toml",
                 "requirements.txt", "requirements-baseline.txt"):
        if (root / name).is_file():
            paths.add(root / name)
    return {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sorted(paths)
            if p.relative_to(root).as_posix() not in excluded}
