"""Record the small published result set without copying or staging artifacts.

Start with README.md and docs/**/*.md, then follow local Markdown links and
HTML href/src attributes. Only reached files under outputs/ enter the manifest.
JSON-internal cache paths are deliberately not traversed. Explicit final audit
records and the small performance reference are added below. No remote URL is
opened. Both generated files are deterministic and use repository-relative paths.
"""
from __future__ import annotations

import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = Path("docs/repository_artifacts.json")
PATHSPEC_PATH = Path("outputs/repository_publish_paths.txt")
MAX_FILE_BYTES = 100_000_000
EXTRA_FILES = (
    "outputs/visibility_weak_v3_release/artifact_checks.json",
    "outputs/visibility_weak_1080p_v3_release/artifact_checks.json",
    "outputs/visibility_weak_stress_v3_release/artifact_checks.json",
    "outputs/visibility_weak_v3_release/release_exactness.json",
    "outputs/visibility_weak_v3_release/release_brief.json",
    "outputs/visibility_weak_tests_final.txt",
)
REFERENCE_DIRECTORY = Path("outputs/perf_reference")
REFERENCE_SUFFIXES = {".py", ".json", ".txt", ".md"}


class LocalLinks(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links: list[str] = []

    def handle_starttag(self, tag, attrs):
        # HTML base would change resolution semantics; current reports have none.
        if tag.lower() == "base":
            raise ValueError("HTML base elements are unsupported in local reports")
        for name, value in attrs:
            if name.lower() in {"href", "src"} and value is not None:
                self.links.append(value)


def document_links(path: Path) -> list[str]:
    if path.suffix.lower() not in {".md", ".html", ".htm"}:
        return []
    content = path.read_text(encoding="utf-8-sig")
    parser = LocalLinks()
    if path.suffix.lower() in {".html", ".htm"}:
        parser.feed(content)
        return parser.links
    # Ignore fenced code, then support current inline links/images and optional
    # Markdown reference definitions. HTML links embedded in Markdown also count.
    content = re.sub(r"(?ms)^\s*(```|~~~)[^\n]*\n.*?^\s*\1[^\n]*$", "", content)
    links = []
    for match in re.finditer(r"\]\(\s*(?:<([^>]+)>|([^\s)]+))(?:\s+[^)]*)?\)", content):
        links.append(match.group(1) or match.group(2))
    for match in re.finditer(r"(?m)^\s*\[[^\]]+\]:\s*(?:<([^>]+)>|(\S+))", content):
        links.append(match.group(1) or match.group(2))
    parser.feed(content)
    links.extend(parser.links)
    return links


def local_target(root: Path, document: Path, link: str) -> Path | None:
    parsed = urlsplit(link.strip())
    if parsed.scheme or parsed.netloc or not parsed.path:
        return None
    decoded = unquote(parsed.path, encoding="utf-8", errors="strict")
    if any(character in decoded for character in ("\x00", "\r", "\n")):
        raise ValueError(f"Invalid local link in {document.relative_to(root)}")
    # Backslashes are accepted for Windows-authored relative links, but every
    # resolved target still has to stay within this repository, including symlinks.
    target = (document.parent / decoded.replace("\\", "/")).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Link escapes repository: {document.relative_to(root)} -> {link}")
    return target


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect(root: Path) -> dict:
    root = root.resolve()
    outputs = (root / "outputs").resolve()
    if not outputs.is_relative_to(root):
        raise ValueError("outputs directory escapes repository")
    entrypoints = [root / "README.md", *sorted((root / "docs").rglob("*.md"))]
    explicit = [root / relative for relative in EXTRA_FILES]
    reference = root / REFERENCE_DIRECTORY
    explicit.extend(
        path for path in sorted(reference.rglob("*"))
        if path.is_file() and path.suffix.lower() in REFERENCE_SUFFIXES
        and "__pycache__" not in path.parts
    )
    if not reference.is_dir():
        raise FileNotFoundError(f"Missing performance reference: {reference}")
    excluded = {(root / MANIFEST_PATH).resolve(), (root / PATHSPEC_PATH).resolve()}
    queue = entrypoints + explicit
    visited: set[Path] = set()
    selected: set[Path] = set()
    while queue:
        path = queue.pop().resolve()
        if path in visited or path in excluded:
            continue
        if not path.is_relative_to(root):
            raise ValueError(f"Artifact escapes repository: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing linked file: {path.relative_to(root)}")
        visited.add(path)
        if path.is_relative_to(outputs):
            selected.add(path)
        for link in document_links(path):
            target = local_target(root, path, link)
            if target is not None:
                queue.append(target)

    records = []
    for path in sorted(selected, key=lambda item: item.relative_to(root).as_posix()):
        size = path.stat().st_size
        relative = path.relative_to(root).as_posix()
        if size >= MAX_FILE_BYTES:
            raise ValueError(f"Artifact exceeds strict 100 MB limit: {relative} ({size} bytes)")
        if any(character in relative for character in ("\r", "\n", "\x00")):
            raise ValueError("Artifact cannot be represented in a line-based pathspec")
        records.append({"path": relative, "size_bytes": size, "sha256": sha256(path)})
    return {
        "schema_version": 1,
        "purpose": "Selected published result artifacts; source code is tracked separately.",
        "selection": {
            "entrypoints": [path.relative_to(root).as_posix() for path in entrypoints],
            "explicit_files": sorted(path.relative_to(root).as_posix() for path in explicit),
            "follow": "Local Markdown links and HTML href/src, recursively; no downloads.",
            "cache_boundary": "JSON-internal frame/cache paths are not traversed. This is not a complete experiment cache.",
            "excluded_generated_files": [MANIFEST_PATH.as_posix(), PATHSPEC_PATH.as_posix()],
        },
        "file_count": len(records),
        "total_bytes": sum(record["size_bytes"] for record in records),
        "largest_file_bytes": max((record["size_bytes"] for record in records), default=0),
        "strict_max_file_bytes": MAX_FILE_BYTES,
        "files": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify both generated files without rewriting them")
    args = parser.parse_args()
    manifest = collect(PROJECT_ROOT)
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    pathspec_text = "".join(record["path"] + "\n" for record in manifest["files"])
    for relative, text in ((MANIFEST_PATH, manifest_text), (PATHSPEC_PATH, pathspec_text)):
        destination = (PROJECT_ROOT / relative).resolve()
        if not destination.is_relative_to(PROJECT_ROOT):
            raise ValueError(f"Output escapes repository: {relative}")
        if args.check:
            if destination.read_text(encoding="utf-8") != text:
                raise ValueError(f"Generated artifact list is stale: {relative}")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(text, encoding="utf-8", newline="\n")
    print(json.dumps({key: manifest[key] for key in ("file_count", "total_bytes", "largest_file_bytes")}, indent=2))


if __name__ == "__main__":
    main()
