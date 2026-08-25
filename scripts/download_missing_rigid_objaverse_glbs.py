#!/usr/bin/env python3
"""Download authoritative Objaverse GLBs missing from the render-asset bundle.

The dataset UIDs are Objaverse 1.0 UIDs.  This utility fetches only rigid
validation/test UIDs referenced by the selected multiboundary manifest and
records a source URL, SHA-256, and size beside every downloaded ``asset.glb``.
Install the optional dependency first: ``python -m pip install objaverse``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data/manifests/rigid_multiboundary_v2.json"
DEFAULT_OUTPUT = ROOT / "new_datasets/backupsoft/v4_resimulation_bundle_150/objects"


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    value.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    value.add_argument("--splits", nargs="+", choices=("validation", "test"), default=("validation", "test"))
    value.add_argument("--processes", type=int, default=4)
    value.add_argument("--overwrite", action="store_true")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    args = parser().parse_args()
    if args.processes <= 0:
        raise ValueError("--processes must be positive")
    try:
        import objaverse
    except ImportError as error:
        raise SystemExit("Missing optional dependency: python -m pip install objaverse") from error
    manifest = json.loads(args.manifest.resolve().read_text())
    uids = sorted({
        row["uid"]
        for split in args.splits
        for row in manifest["splits"][split]
        if row["cohort"] not in {"soft_inclusive", "pure_soft"}
    })
    output_root = args.output_root.resolve()
    wanted = [uid for uid in uids if args.overwrite or not (output_root / uid / "asset.glb").is_file()]
    if wanted:
        downloaded = objaverse.load_objects(uids=wanted, download_processes=args.processes)
    else:
        downloaded = {}
    results, missing = [], []
    for uid in uids:
        destination = output_root / uid / "asset.glb"
        source = downloaded.get(uid)
        if source is not None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        if not destination.is_file():
            missing.append(uid)
            continue
        record = {
            "uid": uid,
            "dataset": "Objaverse 1.0",
            "source": str(source) if source is not None else "existing local asset",
            "sha256": sha256(destination),
            "bytes": destination.stat().st_size,
        }
        destination.with_suffix(".provenance.json").write_text(json.dumps(record, indent=2) + "\n")
        results.append(record)
    report = {"requested": len(uids), "available": len(results), "missing": missing, "assets": results}
    output_root.parent.joinpath("rigid_glb_download_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"requested": len(uids), "available": len(results), "missing": missing}, indent=2))
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
