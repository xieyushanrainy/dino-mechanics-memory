#!/usr/bin/env python3
"""Build rigid_multiboundary_v3: the v2 manifest with every eligible rigid object.

WHY V2 IS SMALLER THAN IT NEEDED TO BE
v2's selection policy carries `global_family_sampling: 1:1 rigid:soft-inclusive`. That
capped rigid at 124 objects purely so each paired with one soft object, which the
deformation study needed. The rigid path does not: it trains with families=("rigid",)
and the soft half is filtered out before it ever reaches the model. So 160 audited,
eligible rigid objects sit unused while the rigid trunk trains on 99.

WHY THIS IS ADD-ONLY, AND WHY THAT MATTERS MORE THAN THE EXTRA DATA
Validation and test are copied across byte-identical. Only train grows. Three
consequences, and they are the reason for building it this way rather than reshuffling:

  * the sealed test stays exactly what it was -- same 12 rigid uids, so it remains
    sealed in fact and not just in name;
  * every historical validation number stays comparable. 44.6, 50.91, the E15
    dose-response curve and the E33 readout table were all measured on these 13
    objects, so a v3-trained trunk can be set against them directly;
  * no object can leak between splits, because the added uids are disjoint from all
    three splits by construction -- asserted below, not assumed.

The soft cohort is carried through untouched. It costs nothing (the rigid loaders
filter it) and keeps v3 a superset of v2, so a deformation run can still use it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def digest(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path,
                        default=Path("data/manifests/rigid_multiboundary_v2.json"))
    parser.add_argument("--catalog", type=Path,
                        default=Path("data/audits/rigid_multiboundary_v2/eligible_catalog.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/manifests/rigid_multiboundary_v3.json"))
    args = parser.parse_args()

    base = json.loads(args.base.read_text())
    catalog = json.loads(args.catalog.read_text())
    rows = (catalog if isinstance(catalog, list)
            else catalog.get("rows") or catalog.get("entries")
            or next(v for v in catalog.values() if isinstance(v, list)))

    splits = {name: list(entries) for name, entries in base["splits"].items()}
    taken = {entry["uid"] for entries in splits.values() for entry in entries}

    # Honour v2's own manual exclusions rather than silently re-admitting them.
    excluded = set(base["selection_policy"].get("manual_visual_exclusions", []))

    additions = [
        row for row in rows
        if row["uid"] not in taken
        and row["uid"] not in excluded
        and row.get("cohort") == "rigid_only"
    ]
    additions.sort(key=lambda row: row["uid"])        # deterministic
    splits["train"].extend(additions)

    # --- invariants, asserted rather than trusted ------------------------------
    for name in ("validation", "test"):
        before = [e["uid"] for e in base["splits"][name]]
        after = [e["uid"] for e in splits[name]]
        assert before == after, f"{name} split changed -- it must not"
    seen: dict[str, str] = {}
    for name, entries in splits.items():
        for entry in entries:
            uid = entry["uid"]
            assert uid not in seen, f"{uid} appears in both {seen[uid]} and {name}"
            seen[uid] = name

    counts = {
        name: {
            "uids": len(entries),
            "by_cohort": dict(Counter(e.get("cohort", "?") for e in entries)),
        }
        for name, entries in splits.items()
    }
    manifest = {
        **base,
        "name": "dmm_rigid_multiboundary_v3",
        "purpose": (
            "v2 plus every eligible unused rigid object, added to TRAIN only. "
            "Validation and test are byte-identical to v2 so the sealed test stays "
            "sealed and every historical number stays comparable."
        ),
        "derived_from": {
            "manifest": str(args.base),
            "manifest_content_sha256": base.get("manifest_content_sha256"),
        },
        "selection_policy": {
            **base["selection_policy"],
            "global_family_sampling": (
                "v2's 1:1 rigid:soft-inclusive pairing is NOT applied to the added "
                "objects; it existed for the deformation study and the rigid path "
                "filters the soft cohort out before training"
            ),
            "v3_addition_rule": "all eligible cohort=rigid_only uids absent from v2",
            "v3_added_to": "train only",
            "test_split_is_sealed": True,
        },
        "splits": splits,
        "counts": {**base.get("counts", {}), "v3": counts,
                   "v3_added_rigid_uids": len(additions)},
    }
    manifest.pop("manifest_content_sha256", None)
    manifest["manifest_content_sha256"] = digest(manifest)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"  added {len(additions)} rigid objects to train")
    for name in ("train", "validation", "test"):
        row = counts[name]
        print(f"    {name:<11} {row['uids']:>4} uids  {row['by_cohort']}")
    print(f"  wrote {args.output}")


if __name__ == "__main__":
    main()
