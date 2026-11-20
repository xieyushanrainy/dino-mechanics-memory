#!/usr/bin/env python3
"""Summarise the E16 2x2 pose-head/contact-token factorial."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def metric(root: Path, head: str, contact: str) -> float:
    path = root / f"{head}_contact_{contact}" / "results.json"
    payload = json.loads(path.read_text())
    rows = [row for row in payload.get("results", []) if "error" not in row]
    if len(rows) != 1:
        raise SystemExit(f"expected one completed result in {path}, found {len(rows)}")
    return float(rows[0]["validation_error_degrees"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    values = {
        (head, contact): metric(args.run_directory, head, contact)
        for head in ("kabsch", "direct9d") for contact in ("off", "on")
    }
    k0, k1 = values["kabsch", "off"], values["kabsch", "on"]
    d0, d1 = values["direct9d", "off"], values["direct9d", "on"]
    print("E16 pose-head x torque-contact factorial (validation degrees; lower is better)")
    print(f"  {'':12} {'contact off':>12} {'contact on':>12} {'contact gain':>14}")
    print(f"  {'kabsch':12} {k0:12.3f} {k1:12.3f} {k0-k1:14.3f}")
    print(f"  {'direct9d':12} {d0:12.3f} {d1:12.3f} {d0-d1:14.3f}")
    print(f"  direct9d gain without contact: {k0-d0:+.3f}")
    print(f"  direct9d gain with contact:    {k1-d1:+.3f}")
    print(f"  interaction (difference of contact gains): {(d0-d1)-(k0-k1):+.3f}")
    print("Interpret only after checking comparable steps/passes and stop reasons in each JSON.")


if __name__ == "__main__":
    main()
