"""Download and verify public benchmark datasets.

Downloaded archives are untrusted data.  This script only writes and extracts
them into isolated directories; it never imports or executes their contents.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path


SOURCES = {
    "flusight": {
        "url": "https://zenodo.org/records/12686773/files/cdcepi/Flusight-forecast-data-manuscript.zip?download=1",
        "filename": "flusight-manuscript.zip",
        "doi": "10.5281/zenodo.12686773",
        "license": "CC BY 4.0",
    },
    "amm": {
        "url": "https://codeload.github.com/NSSAC/AMMFluForecasting/zip/refs/heads/main",
        "filename": "AMMFluForecasting-main.zip",
        "doi": "10.5281/zenodo.4313087",
        "license": "MIT",
    },
    "dante": {
        "url": "https://codeload.github.com/lanl/Dante/zip/refs/heads/main",
        "filename": "Dante-main.zip",
        "doi": None,
        "license": "BSD-3-Clause",
    },
    "owid": {
        "url": "https://catalog.ourworldindata.org/garden/covid/latest/compact/compact.csv",
        "filename": "owid-covid-compact.csv",
        "doi": None,
        "license": "CC BY 4.0 (check dataset metadata and upstream terms)",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            target = (destination / member.filename).resolve()
            if destination.resolve() not in target.parents and target != destination.resolve():
                raise ValueError(f"Unsafe archive path: {member.filename}")
        handle.extractall(destination)


def download_source(name: str, root: Path, force: bool = False) -> dict:
    if name not in SOURCES:
        raise ValueError(f"Unknown source: {name}")
    source = SOURCES[name]
    source_dir = root / name
    source_dir.mkdir(parents=True, exist_ok=True)
    archive = source_dir / source["filename"]
    if force or not archive.exists():
        request = urllib.request.Request(source["url"], headers={"User-Agent": "EpiMech-Benchmark/0.2"})
        with urllib.request.urlopen(request, timeout=180) as response, archive.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
    manifest = {
        "source": name,
        "url": source["url"],
        "doi": source["doi"],
        "license": source["license"],
        "filename": source["filename"],
        "bytes": archive.stat().st_size,
        "sha256": sha256_file(archive),
    }
    if archive.suffix == ".zip":
        extracted = source_dir / "extracted"
        if force or not extracted.exists() or not any(extracted.iterdir()):
            safe_extract(archive, extracted)
        manifest["extracted_dir"] = str(extracted)
    (source_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--source", choices=[*SOURCES, "all"], default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    names = list(SOURCES) if args.source == "all" else [args.source]
    for name in names:
        manifest = download_source(name, Path(args.root), force=args.force)
        print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
