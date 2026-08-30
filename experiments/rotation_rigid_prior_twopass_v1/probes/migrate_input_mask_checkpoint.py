#!/usr/bin/env python3
"""Migrate a pre-2633b68 two-pass checkpoint (22-d nodes) to HEAD (20-d nodes).

Commit 2633b68 removed the two duplicated ``input_mask`` columns from the
initial node feature vector. On active points those columns are constant 1, so
their contribution ``w15 + w16`` is exactly an extra bias; on inactive points
the layer output is multiplied by ``point_mask`` and discarded either way.
Folding them into the bias is therefore bitwise-faithful, which lets the frozen
209-epoch baseline be compared against post-2633b68 experiment arms.
"""
from __future__ import annotations

import argparse
import copy
import torch

MASK_COLUMNS = (15, 16)


def migrate(state_dict: dict, key: str = "initial_node.0.weight") -> dict:
    bias_key = key.replace("weight", "bias")
    weight = state_dict[key]
    if weight.shape[1] == 20:
        return state_dict
    if weight.shape[1] != 22:
        raise ValueError(f"unexpected {key} shape {tuple(weight.shape)}")
    keep = [i for i in range(22) if i not in MASK_COLUMNS]
    migrated = dict(state_dict)
    migrated[key] = weight[:, keep].contiguous()
    migrated[bias_key] = (
        state_dict[bias_key] + weight[:, MASK_COLUMNS[0]] + weight[:, MASK_COLUMNS[1]]
    ).contiguous()
    return migrated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    original = copy.deepcopy(state["model"])
    state["model"] = migrate(state["model"])
    state.setdefault("migrations", []).append(
        "input_mask_22_to_20_folded_into_bias"
    )

    # Equivalence check on random active/inactive points.
    torch.manual_seed(0)
    points = torch.randn(4, 32, 20, dtype=original["initial_node.0.weight"].dtype)
    mask = torch.randint(0, 2, (4, 32)).bool()
    old_nodes = torch.cat((points[..., :15],
                           mask[..., None].to(points.dtype),
                           mask[..., None].to(points.dtype),
                           points[..., 15:]), -1)
    old = (old_nodes @ original["initial_node.0.weight"].T
           + original["initial_node.0.bias"]) * mask[..., None]
    new = (points @ state["model"]["initial_node.0.weight"].T
           + state["model"]["initial_node.0.bias"]) * mask[..., None]
    gap = (old - new).abs().max()
    print(f"max |old - new| on masked output = {gap:.3e}")
    if gap > 1e-5:
        raise SystemExit("migration is not equivalent; refusing to write")

    torch.save(state, args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
