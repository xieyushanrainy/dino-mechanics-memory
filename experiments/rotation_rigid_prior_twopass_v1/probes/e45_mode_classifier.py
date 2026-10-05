"""E45 (plan V2, the main experiment): choose WHICH stable face, then correct tilt.

The chain this rests on, all measured this session:

  e39  the model turns only 46.9% as far as the truth -- conditional-mean
       shrinkage, so a large part of the 40 deg error is systematic
  e40  averaging costs 13.85 deg of turn (0.615x) but does NOT cause the
       impossible poses; the modes themselves are 79.3% unstable
  e41  a seated-height percentile is the wrong candidate set: the global height
       minimum sits 130 deg away while the truth rests 56 deg from observed
  e44  the exact hull support faces ARE the right candidate set

So: enumerate the statically stable faces, learn to pick one, and apply the
MINIMAL world rotation that moves the model's own pose onto that face. Heading
is inherited from the trunk rather than predicted, because T8 closed on heading
being the hard half -- this corrects tilt only, and says so.

Readout is an argmax over a physically guaranteed set. Plausible by
construction, committed rather than averaged, so no turn magnitude is lost to
hedging.

Baselines it must beat, none of which learn anything:
  nearest basin   the face closest to the observed orientation
  flattest face   the face with the largest support margin
  model           arm A's own resting pose
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dino_mechanics_memory.training import seed_all
from .e44_stable_modes import stable_support_faces, angle_between
from experiments.angular_contact_expert_v1.support_polygon import frame_margin
from .so3_density import geodesic_degrees

MAX_MODES = 256   # e44 showed objects with up to 256 stable faces; truncating
                  # lower silently drops true faces and depresses the oracle


def align(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Minimal rotation matrix taking unit vector `source` to `target`."""
    axis = np.cross(source, target)
    sine = np.linalg.norm(axis)
    cosine = float(np.clip(source @ target, -1.0, 1.0))
    if sine < 1e-9:
        if cosine > 0:
            return np.eye(3)
        helper = np.array([1.0, 0.0, 0.0])
        if abs(source @ helper) > 0.9:
            helper = np.array([0.0, 1.0, 0.0])
        axis = np.cross(source, helper)
        axis /= np.linalg.norm(axis)
        cross = np.array([[0, -axis[2], axis[1]],
                          [axis[2], 0, -axis[0]],
                          [-axis[1], axis[0], 0]])
        return np.eye(3) + 2 * cross @ cross
    axis = axis / sine
    cross = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
    angle = np.arctan2(sine, cosine)
    return (np.eye(3) + np.sin(angle) * cross
            + (1 - np.cos(angle)) * cross @ cross)


def face_area(cloud, face_normal):
    """Area of the support polygon for a face, in cloud units squared."""
    from scipy.spatial import ConvexHull, QhullError
    helper = np.array([1.0, 0.0, 0.0])
    if abs(float(helper @ face_normal)) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    axis1 = np.cross(face_normal, helper)
    axis1 /= max(np.linalg.norm(axis1), 1e-12)
    axis2 = np.cross(face_normal, axis1)
    projected = cloud @ np.stack((axis1, axis2), -1)
    offset = cloud @ face_normal
    touching = projected[offset >= offset.max() - 0.02 * max(abs(offset).max(), 1e-9)]
    if touching.shape[0] < 3:
        return 0.0
    try:
        return float(ConvexHull(touching).volume)
    except (QhullError, ValueError):
        return 0.0


def build_modes(records, normal_tolerance, label):
    """Per episode: the stable faces, their features, and the best-face target."""
    out = []
    started = time.time()
    for index, record in enumerate(records):
        cloud = record["cloud"].double().numpy()
        normal = record["normal"].double().numpy()
        faces, margins = stable_support_faces(cloud, normal_tolerance)
        if faces.shape[0] == 0:
            continue
        faces, margins = faces[:MAX_MODES], margins[:MAX_MODES]
        up_faces = -faces
        truth = record["truth"].double().numpy()
        model = record["model"].double().numpy()
        up_truth, up_model = truth @ normal, model @ normal
        # Per-candidate physics features. "from observed" and "from model" let
        # the learner reach the no-learning baselines before improving on them.
        scale = max(np.abs(cloud).max(), 1e-9)
        heights = np.array([
            -(cloud @ (align(normal, -face) @ normal)).min() for face in faces])
        areas = np.array([face_area(cloud, face) for face in faces])
        # Inertia and the observed-motion moment give body-frame axes; how a
        # face sits against them is what says "spinning this way lands there".
        points = cloud / scale
        inertia = points.T @ points / max(points.shape[0], 1)
        _, axes = np.linalg.eigh(inertia)
        dynamics = []
        if "up_onset" in record:
            up_onset = record["up_onset"].double().numpy()
            up_back = record["up_back"].double().numpy()
            spin = record["spin_axis"].double().numpy()
            sweep = up_onset - up_back            # where the up-vector is heading
            norm = max(np.linalg.norm(sweep), 1e-9)
            dynamics = [
                (up_faces @ up_onset)[:, None],             # cos tilt from onset pose
                (up_faces @ spin)[:, None],                 # alignment with spin axis
                (up_faces @ (sweep / norm))[:, None],       # does the sweep point here
                np.full((up_faces.shape[0], 1), record["spin_angle"]),
                # extrapolating the sweep: closer means the topple is heading there
                np.linalg.norm(up_faces - (up_onset + sweep)[None], axis=-1)[:, None],
            ]
        candidate = np.concatenate((
            up_faces,                                       # face normal, body frame
            (up_faces @ normal)[:, None],                   # cos tilt from observed
            (up_faces @ up_model)[:, None],                 # cos tilt from the trunk
            up_faces @ axes,                                # alignment with inertia axes
            margins[:, None],
            (heights / scale)[:, None],
            (areas / max(areas.max(), 1e-9))[:, None],      # big faces catch objects
            np.log(areas / max(areas.sum(), 1e-9) + 1e-9)[:, None],
        ) + tuple(dynamics), -1)
        true_margin = np.array([
            frame_margin(
                (record["com"].double().numpy()[None]
                 + cloud @ corrected_rotation(
                     record["model"].double(), record["normal"].double(),
                     torch.tensor(up, dtype=torch.float64)).numpy()),
                record["com"].double().numpy(),
                np.ones(cloud.shape[0], dtype=bool), normal, record["radius"],
            )[0] for up in up_faces])
        out.append({
            "true_margin": torch.tensor(true_margin, dtype=torch.float64),
            "feature": record["feature"],
            "candidate": torch.tensor(candidate, dtype=torch.float32),
            "up_faces": torch.tensor(up_faces, dtype=torch.float64),
            "target": int(angle_between(up_faces, up_truth).argmin()),
            "tilt_to_truth": torch.tensor(
                angle_between(up_faces, up_truth), dtype=torch.float64),
            "truth": record["truth"].double(),
            "model": record["model"].double(),
            "normal": torch.tensor(normal),
            "nearest": int(angle_between(up_faces, normal).argmin()),
            "snap": int(angle_between(up_faces, up_model).argmin()),
            "flattest": int(np.argmin(margins)),
        })
        if (index + 1) % 250 == 0:
            print(f"    {label}: {index+1}/{len(records)} "
                  f"({(time.time()-started)/60:.1f}m)", flush=True)
    return out


class ModeScorer(nn.Module):
    def __init__(self, feature_dim, candidate_dim=12, hidden=256, dropout=0.0):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(feature_dim + candidate_dim, hidden), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, feature, candidate, mask):
        spread = feature[:, None].expand(-1, candidate.shape[1], -1)
        logits = self.body(torch.cat((spread, candidate), -1)).squeeze(-1)
        return logits.masked_fill(~mask, -1e9)


def collate(batch):
    width = max(item["candidate"].shape[0] for item in batch)
    features = torch.stack([item["feature"] for item in batch])
    candidates = torch.zeros(len(batch), width, batch[0]["candidate"].shape[1])
    mask = torch.zeros(len(batch), width, dtype=torch.bool)
    tilts = torch.full((len(batch), width), 180.0)
    targets = torch.tensor([item["target"] for item in batch])
    for row, item in enumerate(batch):
        count = item["candidate"].shape[0]
        candidates[row, :count] = item["candidate"]
        mask[row, :count] = True
        tilts[row, :count] = item["tilt_to_truth"].float()
    return features, candidates, mask, targets, tilts


def corrected_rotation(model_rotation, normal, up_chosen):
    """Minimal world rotation putting the model's pose on the chosen face."""
    target = model_rotation.transpose(-1, -2) @ up_chosen
    turn = torch.tensor(align(normal.numpy(), target.numpy()),
                        dtype=torch.float64)
    return model_rotation @ turn


def evaluate(scorer, data, threshold, gate=0.0, cap=180.0,
             require_stable=False):
    """`gate`: keep the trunk's pose unless the selector's softmax exceeds it.

    `cap`: also keep it when the chosen face would move the pose by more than
    `cap` degrees. E44 measured the truth resting only 33.27 deg of tilt from the
    observed pose, so a large correction is almost certainly a wrong face, and
    capping bounds the damage a misclassification can do.
    """
    identity = torch.eye(3, dtype=torch.float64)[None]
    picks = {"learned": [], "nearest": [], "snap": [], "flattest": [], "oracle": []}
    rows = {key: {"tilt": [], "error": [], "turn": []} for key in picks}
    truth_turn = []
    with torch.no_grad():
        if scorer is not None:
            scorer.eval()
        for item in data:
            choice = {"nearest": item["nearest"], "snap": item["snap"],
                      "flattest": item["flattest"],
                      "oracle": int(item["tilt_to_truth"].argmin())}
            confidence = 1.0
            if scorer is not None:
                features, candidates, mask, _, _ = collate([item])
                logits = scorer(features, candidates, mask)[0]
                if require_stable:
                    allowed = item["true_margin"] <= 0
                    if bool(allowed.any()):
                        logits = logits.masked_fill(~allowed, -1e9)
                probabilities = torch.softmax(logits, -1)
                choice["learned"] = int(probabilities.argmax())
                confidence = float(probabilities.max())
            else:
                choice["learned"] = item["nearest"]
            truth_turn.append(float(geodesic_degrees(item["truth"][None], identity)))
            for key, index in choice.items():
                move = float(angle_between(
                    (item["model"].numpy() @ item["normal"].numpy())[None],
                    item["up_faces"][index].numpy())[0]) if key == "learned" else 0.0
                if key == "learned" and (confidence < gate or move > cap):
                    rotation = item["model"]          # abstain, keep the trunk
                    tilt = float(angle_between(
                        (item["model"].numpy() @ item["normal"].numpy())[None],
                        item["truth"].numpy() @ item["normal"].numpy())[0])
                    rows[key]["tilt"].append(tilt)
                    rows[key]["error"].append(float(geodesic_degrees(
                        rotation[None], item["truth"][None])))
                    rows[key]["turn"].append(float(geodesic_degrees(
                        rotation[None], identity)))
                    picks[key].append(-1)
                    continue
                rotation = corrected_rotation(item["model"], item["normal"],
                                              item["up_faces"][index])
                rows[key].setdefault("unstable", []).append(
                    float(item["true_margin"][index]) > 0)
                rows[key]["tilt"].append(float(item["tilt_to_truth"][index]))
                rows[key]["error"].append(
                    float(geodesic_degrees(rotation[None], item["truth"][None])))
                rows[key]["turn"].append(
                    float(geodesic_degrees(rotation[None], identity)))
                picks[key].append(index)
        if scorer is not None:
            scorer.train()
    summary = {}
    reference = float(np.mean(truth_turn))
    abstained = float(np.mean([p == -1 for p in picks["learned"]]))
    for key, value in rows.items():
        tilt = np.array(value["tilt"]); error = np.array(value["error"])
        turn = np.array(value["turn"])
        summary[key] = {
            "unstable": float(np.mean(value.get("unstable", [0.0]))),
            "tilt": float(tilt.mean()), "tilt_median": float(np.median(tilt)),
            "error": float(error.mean()), "error_median": float(np.median(error)),
            "acc": float((error <= threshold).mean()),
            "turn_ratio": float(turn.mean() / reference),
            "top1": float(np.mean([p == int(i["target"])
                                   for p, i in zip(picks[key], data)])),
            "abstained": abstained if key == "learned" else 0.0,
        }
    return summary, reference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="runs/plan_v2/cache_train.pt")
    parser.add_argument("--validation", default="runs/plan_v2/cache_validation.pt")
    parser.add_argument("--normal-tolerance", type=float, default=10.0)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--require-stable", action="store_true",
                        help="restrict the argmax to candidates that measure "
                        "stable under frame_margin itself, so plausibility is "
                        "guaranteed under the reported metric rather than under "
                        "a more permissive hull test")
    parser.add_argument("--limit-train", type=int, default=0,
                        help="for the data-scaling curve")
    parser.add_argument("--loss", choices=("ce", "expected", "soft"), default="ce")
    parser.add_argument("--tau", type=float, default=10.0,
                        help="degrees, softness of the soft-target loss")
    parser.add_argument("--threshold", type=float, default=30.0)
    parser.add_argument("--no-trunk", action="store_true",
                        help="ablation: drop the 128-d trunk feature, keep only "
                             "the equivariant summaries and the plane normal")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="runs/plan_v2/e45_mode_classifier.json")
    args = parser.parse_args()

    seed_all(args.seed)
    train_blob = torch.load(args.train, map_location="cpu", weights_only=False)
    validation_blob = torch.load(args.validation, map_location="cpu", weights_only=False)
    print(f"  cached: train {len(train_blob['records'])}  "
          f"validation {len(validation_blob['records'])}", flush=True)
    print("  enumerating stable faces", flush=True)
    train_records = train_blob["records"]
    if args.limit_train:
        train_records = train_records[:args.limit_train]
    train = build_modes(train_records, args.normal_tolerance, "train")
    validation = build_modes(validation_blob["records"], args.normal_tolerance, "val")
    if args.no_trunk:
        for item in train + validation:
            item["feature"] = item["feature"][128:]
    feature_dim = int(train[0]["feature"].shape[0])
    modes = np.array([item["candidate"].shape[0] for item in train])
    print(f"\n  train {len(train)}  validation {len(validation)}  "
          f"feature dim {feature_dim}")
    print(f"  stable modes per object: mean {modes.mean():.1f} median "
          f"{np.median(modes):.0f} max {modes.max()}\n", flush=True)

    base, reference = evaluate(None, validation, args.threshold)
    print(f"  GT mean turn {reference:.2f} deg")
    header = (f"  {'':<24}{'tilt':>7}{'tiltMed':>8}{'error':>8}{'errMed':>8}"
              f"{f'acc@{args.threshold:.0f}':>8}{'turn/GT':>9}{'top1':>7}")
    print(header)
    for key, label in (("nearest", "nearest to observed"),
                       ("snap", "SNAP trunk to nearest"),
                       ("flattest", "flattest face"),
                       ("oracle", "ORACLE best face")):
        row = base[key]
        print(f"  {label:<24}{row['tilt']:7.2f}{row['tilt_median']:8.2f}"
              f"{row['error']:8.2f}{row['error_median']:8.2f}{row['acc']:8.0%}"
              f"{row['turn_ratio']:9.3f}{row['top1']:7.0%}"
              f"{row['unstable']:8.0%}")
    identity = torch.eye(3, dtype=torch.float64)[None]
    model_error = np.array([float(geodesic_degrees(i["model"][None], i["truth"][None]))
                            for i in validation])
    model_turn = np.array([float(geodesic_degrees(i["model"][None], identity))
                           for i in validation])
    model_tilt = np.array([
        float(angle_between((i["model"].numpy() @ i["normal"].numpy())[None],
                            i["truth"].numpy() @ i["normal"].numpy())[0])
        for i in validation])
    print(f"  {'model (arm A, uncorrected)':<24}{model_tilt.mean():7.2f}"
          f"{np.median(model_tilt):8.2f}{model_error.mean():8.2f}"
          f"{np.median(model_error):8.2f}{(model_error<=args.threshold).mean():8.0%}"
          f"{model_turn.mean()/reference:9.3f}{'-':>7}", flush=True)

    scorer = ModeScorer(feature_dim, train[0]["candidate"].shape[1],
                        args.hidden, args.dropout)
    optimiser = torch.optim.AdamW(scorer.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(args.seed)
    print(f"\n  training {args.steps} steps", flush=True)
    history = []
    best = {"step": 0, "error": float("inf")}
    best_state = None
    started = time.time()
    for step in range(1, args.steps + 1):
        picks = torch.randint(0, len(train), (args.batch,), generator=generator)
        features, candidates, mask, targets, tilts = collate(
            [train[int(i)] for i in picks])
        logits = scorer(features, candidates, mask)
        if args.loss == "ce":
            loss = nn.functional.cross_entropy(logits, targets)
        elif args.loss == "expected":
            # E_p[tilt error]: differentiable in the probabilities, and it does
            # not care which of several tied faces is called "the" target.
            loss = (torch.softmax(logits, -1) * tilts).sum(-1).mean()
        else:
            soft = torch.softmax(-tilts / args.tau, -1).masked_fill(~mask, 0.0)
            soft = soft / soft.sum(-1, keepdim=True).clamp_min(1e-9)
            loss = -(soft * torch.log_softmax(logits, -1)).sum(-1).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if step % args.eval_every == 0 or step == args.steps:
            summary, _ = evaluate(scorer, validation, args.threshold,
                                  require_stable=args.require_stable)
            row = summary["learned"]
            history.append({"step": step, "loss": float(loss), **row})
            if row["error"] < best["error"]:
                best = {"step": step, **row}
                best_state = {k: v.clone() for k, v in scorer.state_dict().items()}
            print(f"    step {step:>5} loss {float(loss):6.3f}  "
                  f"tilt {row['tilt']:6.2f}  error {row['error']:6.2f} "
                  f"(med {row['error_median']:6.2f})  acc {row['acc']:.0%}  "
                  f"turn/GT {row['turn_ratio']:.3f}  top1 {row['top1']:.0%}  "
                  f"({(time.time()-started)/60:.1f}m)", flush=True)

    if best_state is not None:
        scorer.load_state_dict(best_state)
        print(f"\n  restored the best-validation head: step {best['step']}, "
              f"error {best['error']:.2f}")

    print(f"\n  READOUT SWEEP (abstain -> keep the trunk's own pose)")
    print(f"  {'gate':<6}{'cap':>6}{'error':>8}{'errMed':>8}{'acc@30':>8}"
          f"{'turn/GT':>9}{'abstain':>9}")
    gates = {}
    for gate in (0.0, 0.3, 0.5):
        for cap in (180.0, 90.0, 60.0, 45.0, 30.0):
            row = evaluate(scorer, validation, args.threshold, gate, cap)[0]["learned"]
            gates[f"g{gate}_c{cap}"] = row
            print(f"  {gate:<6}{cap:>6.0f}{row['error']:8.2f}{row['error_median']:8.2f}"
                  f"{row['acc']:8.0%}{row['turn_ratio']:9.3f}{row['abstained']:9.0%}",
                  flush=True)

    final, _ = evaluate(scorer, validation, args.threshold,
                        require_stable=args.require_stable)
    print(f"\n  FINAL")
    for key in ("learned", "snap", "nearest", "flattest", "oracle"):
        row = final[key]
        print(f"  {key:<24}{row['tilt']:7.2f}{row['tilt_median']:8.2f}"
              f"{row['error']:8.2f}{row['error_median']:8.2f}{row['acc']:8.0%}"
              f"{row['turn_ratio']:9.3f}{row['top1']:7.0%}"
              f"{row['unstable']:8.0%}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "args": vars(args), "feature_dim": feature_dim,
        "model_baseline": {"tilt": float(model_tilt.mean()),
                           "error": float(model_error.mean()),
                           "error_median": float(np.median(model_error)),
                           "acc": float((model_error <= args.threshold).mean()),
                           "turn_ratio": float(model_turn.mean() / reference)},
        "gt_turn": reference, "history": history, "final": final, "best": best,
        "gate_sweep": gates,
    }, indent=2))
    checkpoint = Path(args.out).with_suffix(".pt")
    torch.save({"model": scorer.state_dict(), "args": vars(args),
                "feature_dim": feature_dim,
                "candidate_dim": int(train[0]["candidate"].shape[1]),
                "hidden": args.hidden, "best": best}, checkpoint)
    print(f"\n  wrote {args.out}")
    print(f"  wrote {checkpoint}")


if __name__ == "__main__":
    main()
