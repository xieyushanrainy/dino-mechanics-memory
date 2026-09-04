#!/usr/bin/env python3
"""Download authoritative Objaverse GLBs missing from the render-asset bundle.

The dataset UIDs are Objaverse 1.0 UIDs.  This utility fetches UIDs referenced
by the selected multiboundary manifest and records a source URL, SHA-256, and
size beside every downloaded ``asset.glb``.  Install the optional dependency
first: ``python -m pip install objaverse``.

By default it fetches the rigid validation and test assets.  Pass ``--splits``
and ``--cohorts`` to widen it, for example to give the training split the
textured meshes that mesh-mode and ground-truth rendering need:

  python scripts/download_missing_rigid_objaverse_glbs.py --splits train --cohorts rigid

``--limit`` takes the lowest UIDs, matching the deterministic selection in
``batch_render_material_routed_v4.py``, so only the objects that will actually
be rendered are downloaded.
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
    value.add_argument(
        "--splits", nargs="+", choices=("train", "validation", "test"),
        default=("validation", "test"),
    )
    value.add_argument(
        "--cohorts", nargs="+", choices=("rigid", "soft"), default=("rigid",),
        help="Manifest cohorts to fetch; soft objects usually ship in the bundle already",
    )
    value.add_argument(
        "--limit", type=int,
        help="Fetch only the lowest N missing UIDs per split and cohort",
    )
    value.add_argument("--processes", type=int, default=4)
    value.add_argument("--overwrite", action="store_true")
    return value


def cohort_of(row: dict) -> str:
    return "soft" if row["cohort"] in {"soft_inclusive", "pure_soft"} else "rigid"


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
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    manifest = json.loads(args.manifest.resolve().read_text())
    output_root = args.output_root.resolve()
    cohorts = set(args.cohorts)
    uids: list[str] = []
    for split in args.splits:
        for cohort in sorted(cohorts):
            # Match the renderer's own eligibility so --limit selects exactly the
            # objects batch_render_material_routed_v4.py will go on to choose.
            candidates = sorted(
                row["uid"] for row in manifest["splits"][split]
                if cohort_of(row) == cohort and all(
                    name in row.get("environments", {})
                    and set(range(4)) <= set(row["environments"][name]["retained_rollouts"])
                    for name in ("floor", "box")
                )
            )
            uids.extend(candidates[:args.limit] if args.limit is not None else candidates)
    uids = sorted(set(uids))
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
