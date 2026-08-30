#!/usr/bin/env python3
"""Build the 2x2 donor-material appearance-transfer grid figure for the
thesis: rows compare soft appearance transferred to a rigid target and rigid
appearance transferred to a soft target; columns compare a case where the
transfer changed the material route against one where it did not. Reads
directly from outputs/donor_material_transplant (renders + statistics.json),
already produced and validated by the donor-material-transplant experiment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUTPUT_ROOT = Path(__file__).resolve().parent / "outputs" / "donor_material_transplant"

THUMB = 340
GUTTER = 14
ROW_HEADER_W = 160
COL_HEADER_H = 34
TITLE_H = 54
SUBLABEL_H = 22
BACKGROUND = (24, 24, 24)
FOREGROUND = (235, 235, 235)
ACCENT = (255, 205, 32)


def load_stats() -> dict:
    return json.loads((OUTPUT_ROOT / "statistics.json").read_text())


def row_for_uid(stats: dict, uid: str) -> dict:
    for row in stats["rows"]:
        if row["uid"] == uid:
            return row
    raise KeyError(uid)


def render_path(row: dict, condition: str) -> Path:
    return OUTPUT_ROOT / row["family"] / row["uid"] / "renders" / condition / "views" / "front.webp"


def build_panel(row: dict) -> Image.Image:
    font_title = ImageFont.load_default(size=15)
    font_sub = ImageFont.load_default(size=13)

    width = THUMB * 2 + GUTTER
    height = TITLE_H + THUMB + SUBLABEL_H
    panel = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(panel)

    delta = row["donor_material_p_soft"] - row["original_p_soft"]
    lines = [
        f"target {row['uid'][:8]}  donor {row['donor_uid'][:8]}   ({row['route_transition']})",
        f"p_soft: {row['original_p_soft']:.3f} -> {row['donor_material_p_soft']:.3f}  (delta {delta:+.3f})",
        f"trajectory change (mean / max): {row['mean_trajectory_change_over_radius']:.3f}r / "
        f"{row['max_trajectory_change_over_radius']:.3f}r",
    ]
    for index, line in enumerate(lines):
        draw.text((6, 4 + 15 * index), line, fill=FOREGROUND, font=font_title)

    for column, condition in enumerate(("original", "donor_material")):
        with Image.open(render_path(row, condition)) as opened:
            thumb = opened.convert("RGB").resize((THUMB, THUMB))
        x = column * (THUMB + GUTTER)
        panel.paste(thumb, (x, TITLE_H))
        label = "original material" if condition == "original" else "donor material"
        draw.text((x + 6, TITLE_H + THUMB + 4), label, fill=FOREGROUND, font=font_sub)
    return panel


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--changed-rigid-target", required=True,
                         help="uid of a rigid target whose route changed under soft donor appearance")
    parser.add_argument("--unchanged-rigid-target", required=True,
                         help="uid of a rigid target whose route held under soft donor appearance")
    parser.add_argument("--changed-soft-target", required=True,
                         help="uid of a soft target whose route changed under rigid donor appearance")
    parser.add_argument("--unchanged-soft-target", required=True,
                         help="uid of a soft target whose route held under rigid donor appearance")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    stats = load_stats()
    grid_uids = [
        [args.changed_rigid_target, args.unchanged_rigid_target],
        [args.changed_soft_target, args.unchanged_soft_target],
    ]
    row_labels = [["Soft appearance", "-> rigid target"], ["Rigid appearance", "-> soft target"]]
    col_labels = ["Route changed", "Route unchanged"]

    panels = [[build_panel(row_for_uid(stats, uid)) for uid in row] for row in grid_uids]
    panel_w, panel_h = panels[0][0].size

    total_w = ROW_HEADER_W + panel_w * 2 + GUTTER
    total_h = COL_HEADER_H + panel_h * 2 + GUTTER + 8
    sheet = Image.new("RGB", (total_w, total_h), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    font_header = ImageFont.load_default(size=17)

    for column, label in enumerate(col_labels):
        x = ROW_HEADER_W + column * (panel_w + GUTTER)
        draw.text((x + panel_w // 2 - 60, 8), label, fill=ACCENT, font=font_header)

    for row_index, label_lines in enumerate(row_labels):
        y = COL_HEADER_H + row_index * (panel_h + GUTTER)
        for line_index, line in enumerate(label_lines):
            draw.text((6, y + panel_h // 2 - 16 + 18 * line_index), line, fill=ACCENT, font=font_header)
        for column in range(2):
            x = ROW_HEADER_W + column * (panel_w + GUTTER)
            sheet.paste(panels[row_index][column], (x, y))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
