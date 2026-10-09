#!/usr/bin/env python3
"""Render a representative cached diffusion inference as a four-panel MP4."""
from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

from dino_mechanics_memory.canonical_geometry import rotation_geodesic

from .core import TemporalDenoiser, decode_increments, sample_ddpm
from .train_kubric import stack


DEG = 180.0 / math.pi


def body_points(radius: float) -> np.ndarray:
    """Asymmetric rigid glyph: box corners plus a long local +x nose."""
    corners = np.array([[x, y, z] for x in (-.45, .45) for y in (-.3, .3)
                        for z in (-.22, .22)], dtype=np.float32)
    nose = np.array([[.65, 0, 0], [.45, .18, 0], [.45, -.18, 0]], dtype=np.float32)
    return np.concatenate((corners, nose), 0) * radius


def infer(payload: dict, checkpoint: dict, arm: str, row_index: int,
          samples: int, device: torch.device):
    data = stack(payload["validation"], arm == "se3")
    channels = data["token"].shape[-1]
    condition_dim = data["condition"].shape[-1]
    state = checkpoint["model"]
    width = state["frame"].shape[1]
    blocks = len({key.split(".")[1] for key in state if key.startswith("blocks.")})
    model = TemporalDenoiser(channels, condition_dim, data["token"].shape[1],
                             width, blocks).to(device)
    model.load_state_dict(state)
    model.eval()
    row = {key: value[row_index:row_index + 1].to(device) for key, value in data.items()}
    condition = (row["condition"] - checkpoint["condition_mean"].to(device)) / checkpoint[
        "condition_scale"].to(device)
    repeated = condition.expand(samples, -1)
    generator = torch.Generator(device=device).manual_seed(1042)
    normalized = sample_ddpm(model, repeated, (samples, model.frames, channels),
                             checkpoint["report"]["diffusion_steps"], generator)
    token = normalized * checkpoint["token_scale"].to(device) + checkpoint[
        "token_mean"].to(device) + row["prior_token"].expand(samples, -1, -1)
    com, rotation = decode_increments(
        token, row["observed_rotation"].expand(samples, -1, -1),
        row["observed_com"].expand(samples, -1), row["radius"].expand(samples),
        arm == "se3",
    )
    if arm == "rotation":
        com = torch.stack([payload["validation"][row_index]["prior_com"]] * samples).to(device)
    truth_r = row["rotation"].expand(samples, -1, -1, -1)
    valid = row["valid"].expand(samples, -1)
    error = (rotation_geodesic(rotation, truth_r) * DEG * valid).sum(-1) / valid.sum(-1)
    return row, com, rotation, error


def transformed(glyph: np.ndarray, com: torch.Tensor, rotation: torch.Tensor) -> np.ndarray:
    return glyph @ rotation.detach().cpu().numpy() + com.detach().cpu().numpy()


def project(points: np.ndarray) -> np.ndarray:
    """Fixed oblique camera, retaining visible cues from all three axes."""
    return np.stack((points[..., 0] + .38 * points[..., 1],
                     points[..., 2] + .22 * points[..., 1]), -1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--arm", choices=("rotation", "se3"), required=True)
    parser.add_argument("--dataset-label", required=True)
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if args.row < 0:
        prior = torch.stack([item["prior_rotation"] for item in payload["validation"]])
        truth = torch.stack([item["rotation"] for item in payload["validation"]])
        valid = torch.stack([item["valid"] for item in payload["validation"]])
        difficulty = (rotation_geodesic(prior, truth) * DEG * valid).sum(-1) / valid.sum(-1)
        order = difficulty.argsort()
        args.row = int(order[len(order) // 2])
        print(f"selected row {args.row}: median trunk rotation error {float(difficulty[args.row]):.2f}°")
    row, sample_c, sample_r, error = infer(payload, checkpoint, args.arm, args.row,
                                           args.samples, device)
    best = int(error.argmin())
    source = payload["validation"][args.row]
    truth_c, truth_r = source["com"], source["rotation"]
    prior_c, prior_r = source["prior_com"], source["prior_rotation"]
    observed_c, observed_r = source["observed_com"], source["observed_rotation"]
    radius = float(source["radius"])
    glyph = body_points(radius)
    all_com = torch.cat((truth_c, prior_c, sample_c.cpu().reshape(-1, 3), observed_c[None]), 0)
    projected_com = project(all_com.numpy())
    centre = projected_com.mean(0)
    span = max(float(np.ptp(projected_com, axis=0).max()), radius * 3, 1e-3) * 1.35
    panels = (
        ("ground truth", truth_c, truth_r),
        ("deterministic trunk", prior_c, prior_r),
        (f"sample 1 | {float(error[0]):.1f} deg", sample_c[0].cpu(), sample_r[0].cpu()),
        (f"oracle best of {args.samples} | {float(error[best]):.1f} deg",
         sample_c[best].cpu(), sample_r[best].cpu()),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.stem + ".mpeg4.tmp.mp4")
    width, height = 1280, 800
    writer = cv2.VideoWriter(str(staging), cv2.VideoWriter_fourcc(*"mp4v"), 4, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer for {staging}")
    colours = [(50, 180, 250), (80, 220, 130), (230, 150, 50), (190, 80, 220),
               (40, 220, 220), (220, 100, 100), (110, 220, 80), (220, 220, 80),
               (120, 120, 240), (240, 120, 180), (180, 220, 220)]
    for frame in range(len(truth_c) + 1 + 5):
        actual = min(frame, len(truth_c))
        canvas = np.full((height, width, 3), 247, dtype=np.uint8)
        heading = f"{args.dataset_label} | {args.arm} diffusion | validation row {args.row} | frame {actual}/{len(truth_c)}"
        cv2.putText(canvas, heading, (28, 35), cv2.FONT_HERSHEY_SIMPLEX, .72, (25, 35, 32), 2)
        for position, (title, com, rotation) in enumerate(panels):
            left = 25 + (position % 2) * 625
            top = 58 + (position // 2) * 360
            panel_w, panel_h = 600, 330
            cv2.rectangle(canvas, (left, top), (left + panel_w, top + panel_h), (180, 185, 180), 1)
            cv2.putText(canvas, title, (left + 14, top + 27), cv2.FONT_HERSHEY_SIMPLEX,
                        .56, (35, 45, 40), 1, cv2.LINE_AA)
            if actual == 0:
                points = transformed(glyph, observed_c, observed_r)
                trail = observed_c[None].numpy()
            else:
                points = transformed(glyph, com[actual - 1], rotation[actual - 1])
                trail = torch.cat((observed_c[None], com[:actual]), 0).numpy()
            def screen(values):
                uv = project(values)
                uv = (uv - centre) / span
                return np.stack((left + panel_w / 2 + uv[:, 0] * panel_w * .78,
                                 top + panel_h / 2 - uv[:, 1] * panel_h * .78), -1).astype(np.int32)
            trail_uv, point_uv = screen(trail), screen(points)
            if len(trail_uv) > 1:
                cv2.polylines(canvas, [trail_uv], False, (70, 70, 220), 3, cv2.LINE_AA)
            start_uv = screen(observed_c[None].numpy())[0]
            cv2.drawMarker(canvas, tuple(start_uv), (25, 25, 25), cv2.MARKER_TILTED_CROSS, 14, 2)
            edges = ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6),
                     (3, 7), (4, 5), (4, 6), (5, 7), (6, 7), (8, 9), (8, 10))
            for first, second in edges:
                cv2.line(canvas, tuple(point_uv[first]), tuple(point_uv[second]),
                         (120, 125, 120), 2, cv2.LINE_AA)
            for index, uv in enumerate(point_uv):
                cv2.circle(canvas, tuple(uv), 6, colours[index % len(colours)], -1, cv2.LINE_AA)
            cv2.putText(canvas, "red: COM trace   x: last observation", (left + 14, top + panel_h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, .39, (80, 80, 80), 1, cv2.LINE_AA)
        writer.write(canvas)
    writer.release()
    # OpenCV's portable fallback is MPEG-4 Part 2 (mp4v), which some browser
    # decoders display as corrupt/noisy frames. Deliver H.264 High/yuv420p with
    # the metadata moved to the front of the file for reliable inline playback.
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(staging), "-c:v", "libx264",
        "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-an", str(output),
    ], check=True)
    staging.unlink()
    print(f"wrote {output}; sample errors: {[round(float(x), 2) for x in error]}")


if __name__ == "__main__":
    main()
