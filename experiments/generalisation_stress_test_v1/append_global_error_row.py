#!/usr/bin/env python3
"""Append a correspondence-aware point-error row to a rendered GT/prediction strip."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont

import common
from plot_global_trajectory_error import equal_limits, load_case


BACKGROUND = (24, 24, 24)
FOREGROUND = (240, 240, 240)
GROUND_TRUTH = "#c8c8c8"
THUMB_SIZE = 256
LABEL_HEIGHT = 18
TICK_HEIGHT = 28
LEGEND_HEIGHT = 44


def render_error_thumbnail(
    ground_truth: np.ndarray,
    predicted: np.ndarray,
    error: np.ndarray,
    colour_max: float,
) -> Image.Image:
    centre, half_extent = equal_limits(ground_truth, predicted)
    figure = plt.figure(figsize=(2.56, 2.56), dpi=100, facecolor=np.array(BACKGROUND) / 255.0)
    axis = figure.add_subplot(111, projection="3d", facecolor=np.array(BACKGROUND) / 255.0)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    axis.scatter(
        ground_truth[:, 0], ground_truth[:, 1], ground_truth[:, 2],
        c=GROUND_TRUTH, s=1.25, linewidths=0, alpha=0.40,
        depthshade=False, rasterized=True,
    )
    axis.scatter(
        predicted[:, 0], predicted[:, 1], predicted[:, 2],
        c=error, cmap="magma", vmin=0, vmax=colour_max,
        s=1.8, linewidths=0, depthshade=False, rasterized=True,
    )
    axis.view_init(elev=22, azim=-58)
    axis.set_xlim(centre[0] - half_extent, centre[0] + half_extent)
    axis.set_ylim(centre[1] - half_extent, centre[1] + half_extent)
    axis.set_zlim(centre[2] - half_extent, centre[2] + half_extent)
    axis.set_box_aspect((1, 1, 1))
    axis.set_axis_off()

    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=100, facecolor=figure.get_facecolor())
    plt.close(figure)
    buffer.seek(0)
    with Image.open(buffer) as rendered:
        return rendered.convert("RGB").resize((THUMB_SIZE, THUMB_SIZE))


def append_row(base_strip: Path, output: Path, case: dict, frames: tuple[int, ...]) -> None:
    with Image.open(base_strip) as opened:
        base = opened.convert("RGB")
    expected_width = THUMB_SIZE * len(frames)
    if base.width != expected_width:
        raise ValueError(f"expected base width {expected_width}, found {base.width}")

    errors = []
    frame_data = []
    for frame in frames:
        valid = case["reference_mask"] & case["gt_active"][frame] & case["pred_active"][frame]
        ground_truth = case["ground_truth"][frame, valid]
        predicted = case["predicted"][frame, valid]
        error = np.linalg.norm(predicted - ground_truth, axis=1) / case["radius"]
        errors.append(error)
        frame_data.append((ground_truth, predicted))
    colour_max = max(float(error.max()) for error in errors)

    added_height = LABEL_HEIGHT + THUMB_SIZE + TICK_HEIGHT + LEGEND_HEIGHT
    sheet = Image.new("RGB", (base.width, base.height + added_height), BACKGROUND)
    sheet.paste(base, (0, 0))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    row_y = base.height
    draw.text(
        (4, row_y + 2),
        "pointwise prediction error (prediction in colour; ground truth in grey)",
        fill=(190, 215, 255), font=font,
    )
    thumb_y = row_y + LABEL_HEIGHT

    for column, (frame, error, (ground_truth, predicted)) in enumerate(zip(frames, errors, frame_data)):
        thumbnail = render_error_thumbnail(ground_truth, predicted, error, colour_max)
        x = column * THUMB_SIZE
        sheet.paste(thumbnail, (x, thumb_y))
        rms = float(np.sqrt(np.mean(error ** 2)))
        draw.text((x + 4, thumb_y + THUMB_SIZE + 2), f"t={frame}  RMS E/r={rms:.3f}", fill=FOREGROUND, font=font)

    legend_y = thumb_y + THUMB_SIZE + TICK_HEIGHT + 5
    bar_width = 620
    bar_height = 12
    bar_x = (sheet.width - bar_width) // 2
    colours = (colormaps["magma"](np.linspace(0, 1, bar_width))[:, :3] * 255).astype(np.uint8)
    gradient = np.repeat(colours[None, :, :], bar_height, axis=0)
    sheet.paste(Image.fromarray(gradient, mode="RGB"), (bar_x, legend_y))
    draw.rectangle((bar_x, legend_y, bar_x + bar_width - 1, legend_y + bar_height - 1), outline=FOREGROUND)
    draw.text((bar_x - 4, legend_y + bar_height + 3), "0", anchor="ra", fill=FOREGROUND, font=font)
    draw.text(
        (bar_x + bar_width + 4, legend_y + bar_height + 3), f"{colour_max:.2f}r",
        anchor="la", fill=FOREGROUND, font=font,
    )
    label = "pointwise Euclidean error / object radius"
    label_box = draw.textbbox((0, 0), label, font=font)
    label_width = label_box[2] - label_box[0]
    draw.text(((sheet.width - label_width) // 2, legend_y + bar_height + 3), label, fill=FOREGROUND, font=font)

    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-strip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", choices=("rigid", "soft"), default="rigid")
    parser.add_argument("--uid", default="2517de834ad7418ea367ecdacd13524c")
    parser.add_argument("--environment", choices=("floor", "box"), default="floor")
    parser.add_argument("--rollout", type=int, default=0)
    parser.add_argument("--frames", type=int, nargs="+", default=list(common.KEYFRAMES))
    args = parser.parse_args()

    case = load_case(args.family, args.uid, args.environment, args.rollout)
    append_row(args.base_strip, args.output, case, tuple(args.frames))
    print(args.output)


if __name__ == "__main__":
    main()
