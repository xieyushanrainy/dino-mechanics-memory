"""E56: the distribution behind E55's mean gain. The gain does not survive it.

The stable-face readout gained +1.93 deg on the MEAN while LOSING 0.42 deg on the
median, with 54% of rollouts made worse: the mean was carried by a few large fixes
to badly wrong poses, and below an 8-deg floor the correction could only push a
good pose away. That is PLAN_V2_RESULTS_STABLE_FACE_READOUT.md section 9, and it
is why that work is shelved. Every correction in this project has to be checked
the same way before it is called a gain.

The magnitude scale correction fails it, from a different mechanism and more
sharply. Over 150 validation episodes:

  correction            mean    median   worse   worse by >1 deg
  best global scale    +1.18    +0.21     49%        31%
  knn40 on features    +1.98    +0.32     47%        31%
  per-episode oracle   +8.73    +3.32      0%         0%

and split by how well the trunk already did:

  trunk within 15 deg (50 episodes)   mean -2.11   median -0.86   78% WORSE
  the rest (100 episodes)             mean +4.02   median +2.76   31% worse

So the correction systematically damages the episodes that were already right.
The mechanism is immediate once stated: scaling an angle that is already correct
can only move it away, and nothing in the feature set identifies which episodes
those are -- that is the same information E53 measured the trunk as not having
(+0.178 correlation with its own error ratio).

It also explains the training failure in reverse. The magnitude LOSS TERM pushed
every episode to turn further, including the ones already correct, which is why
it cost 1.24 deg against its control rather than gaining.

Reads E55's cached curves and features, so it costs nothing and any variant
(different gating, different model) can be tried here without re-running forwards.
"""
import json
import numpy as np
from pathlib import Path

d = json.loads(Path("runs/plan_v3/e55_scale_regression.json").read_text())
curves = [np.array(c) for c in d["eval_scale_curves"]]      # (151, 2): error, scale
X = np.array(d["eval_features"]); y = np.array(d["eval_oracle_scale"])
Xf = np.array(d["fit_features"]); yf = np.array(d["fit_oracle_scale"])
names = d["feature_names"]
k = d["k_chosen"]

# per-episode frame counts: the cached curve sums are over frames, so recover
# the per-frame error by dividing by the frames the probe used
frames = np.array([d["frames"]], dtype=float)   # total only; use sums consistently

def at(scale_per_episode):
    """Per-episode total error at the given scale, from the cached grid."""
    out = []
    for curve, s in zip(curves, np.atleast_1d(scale_per_episode) * np.ones(len(curves))):
        out.append(float(curve[np.argmin(np.abs(curve[:, 1] - s)), 0]))
    return np.array(out)

# rebuild the two predictors exactly as e55 did
mean, sd = Xf.mean(0), Xf.std(0); sd[sd < 1e-12] = 1.0
Z, Ze = (Xf - mean) / sd, (X - mean) / sd
knn = np.array([yf[np.argsort(((Z - r) ** 2).sum(1))[:k]].mean() for r in Ze])
knn = np.clip(knn, 0.4, 3.4)

base = at(1.0)
glob = at(d["global_scale"])
pred = at(knn)
orac = np.array([float(c[:, 0].min()) for c in curves])

# per-episode MEAN error in degrees: each curve sums over that episode's frames,
# and every episode here has the same frame count, so divide by it
per_frames = d["frames"] / len(curves)
rows = [("best global scale", glob), (f"knn{k} on features", pred),
        ("per-episode oracle", orac)]
print(f"  {len(curves)} eval episodes, {per_frames:.0f} frames each\n")
print(f"  trunk mean error {base.sum() / d['frames']:.2f} deg, "
      f"per-episode median {np.median(base / per_frames):.2f} deg\n")
print(f"  {'correction':<22}{'mean gain':>11}{'MEDIAN gain':>13}{'improved':>10}{'worse':>8}{'worse by >1':>13}")
for name, series in rows:
    gain = (base - series) / per_frames
    print(f"  {name:<22}{(base.sum() - series.sum()) / d['frames']:+11.2f}"
          f"{np.median(gain):+13.2f}{float((gain > 0).mean()):10.0%}"
          f"{float((gain < 0).mean()):8.0%}{float((gain < -1).mean()):13.0%}")

print(f"\n  the knn correction's per-episode gain distribution (deg):")
gain = (base - pred) / per_frames
for q in (5, 25, 50, 75, 95):
    print(f"    {q:>2}th percentile  {np.percentile(gain, q):+7.2f}")
print(f"    worst episode    {gain.min():+7.2f}")
print(f"    best episode     {gain.max():+7.2f}")

# does it damage episodes that were already good? the stable-face 8-deg floor
low = base / per_frames < 15
print(f"\n  episodes the trunk already got within 15 deg ({int(low.sum())} of {len(curves)}):")
print(f"    mean gain {gain[low].mean():+.2f} deg, median {np.median(gain[low]):+.2f}, "
      f"worsened {float((gain[low] < 0).mean()):.0%}")
high = ~low
print(f"  the rest ({int(high.sum())}):")
print(f"    mean gain {gain[high].mean():+.2f} deg, median {np.median(gain[high]):+.2f}, "
      f"worsened {float((gain[high] < 0).mean()):.0%}")
