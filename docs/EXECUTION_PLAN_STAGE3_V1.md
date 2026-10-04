# Stage 3 — a resting object has one pose

> **STATUS: closed by its own step-0 gate, 2026-10-04. Do not run section 6.**
> The oracle ceiling is −0.04° against a gate of 0.3°, and it is bounded at ~0.1° by
> the jitter it removes. Results and the window bug the probe found:
> `STAGE3_PROBE_RESULTS_V1.md`.

Execution plan. Written 2026-10-04, after stage 1 (−10.55°, closed) and stage 2
(null, mechanism measured in `STAGE2_SETTLED_LOSS_RESULTS_V1.md`).

This is the only genuine trunk-structure change in the rigid-v3 plan. Everything
else so far has been data (stage 1), an added loss term (stage 2), or an
inference-time post-process (stage D / seated descent).

---

## 0. Why this stage, and why now

Stage 2 asked the trunk to learn plausibility through a **loss term** and returned a
null. The mechanism is measured, not guessed: the settled term's gradient has no
cross-episode consensus — pairwise cosine between per-episode settled gradients is
−0.015 (49% of pairs positive, a coin flip) against the main loss's +0.215 (67%).
Which way to correct a pose depends on the object's current basin and its own shape,
so no single shared-weight update lowers the term for all episodes.

Stage 3 does **not** have that failure mode available to it, because it is not a
penalty. It removes a degree of freedom. A structural constraint needs no gradient
consensus to take effect — the frames cannot disagree because they are the same
tensor.

That is the argument for spending the remaining budget here rather than on a weight
sweep of stage 2.

---

## 1. The defect

`src/dino_mechanics_memory/rotation_kabsch.py:55-71`. The rotation head consumes
`physical_hidden[:, t]` and produces, per frame and independently, an offset field and
a confidence, then runs one Kabsch per frame:

```python
hidden     = self.body(features)                              # [B, T, N, H]
offset     = self.max_offset * torch.tanh(self.motion(hidden))
confidence = torch.sigmoid(self.confidence(hidden).squeeze(-1))
rotation   = weighted_kabsch(source, source + offset, confidence)
```

There is no temporal coupling anywhere in the head. 59 frames are 59 independent
poses. A resting object's pose is constant, and nothing in the architecture knows it.

Measured frame-to-frame rotation change in the resting window:

| | mean | max |
|---|---|---|
| raw prediction | 0.23–1.66° | 0.30–9.34° |
| after per-frame settling | 0.80–5.29° | **49.24°** |
| after settle-once (current patch) | **0.08°** | — |

A settled object should read **0.00°**. The raw model is already wrong; per-frame
settling made it far worse because adjacent frames fell into different basins.

---

## 2. The change

**Do not average rotations.** SO(3) has no linear mean, so pooling `rotation` across
frames is the wrong operation. This head happens to offer a better place: the rotation
is *computed* from `offset` and `confidence`. Make those identical across post-onset
frames and the resulting rotations are bit-identical, not approximately equal.

```python
# 1. rest-onset head: a per-frame logit, made monotone so rest is absorbing
onset_logit = self.onset(masked_mean(hidden, mask, dim=2))        # [B, T, 1]
gate        = torch.sigmoid(onset_logit / tau).cummax(dim=1).values

# 2. one resting pose: gate-weighted pool over post-onset frames
w = gate * frame_mask
w = w / w.sum(1, keepdim=True).clamp_min(1e-6)
offset_rest     = (w[..., None, None] * offset).sum(1, keepdim=True)
confidence_rest = (w[..., None]       * confidence).sum(1, keepdim=True)

# 3. blend BEFORE Kabsch
offset     = (1 - gate)[..., None] * offset     + gate[..., None] * offset_rest
confidence = (1 - gate)            * confidence + gate            * confidence_rest
rotation   = weighted_kabsch(source, source + offset, confidence)
```

Properties, by construction rather than by measurement:

- `gate → 1` ⇒ identical offsets ⇒ **jitter exactly 0**. No ramp, no post-process.
- `cummax` ⇒ the gate is monotone ⇒ an object that has come to rest cannot start
  moving again.
- Parameter cost ≈ **1%** (one small head). Compute cost ≈ 0 — no inner unroll, unlike
  stage 2's 120 steps, which cost 14% per step.

`tau` is annealed from soft to hard so the gate is a usable gradient path early and a
genuine constraint late.

---

## 3. Why this is not stage C

Stage C interpolated the **whole trajectory** toward a predicted endpoint and cost
2.57°, because it distorted the bounce. Stage 3 touches **only post-onset frames**.
The bounce phase keeps exactly the structure it has in stage 1.

Stage C also supplies the reason to bother: its oracle endpoint was worth **23.7°**
over the whole trajectory. The resting pose is where the headroom is.

---

## 4. The gap that must be closed before training

**There is no ground-truth rest onset in the dataset.** `StageMetadata`
(`event_stages.py:54`) carries `contact_onset`, `peak_start`, `peak_end`,
`recovery_end` — no rest onset. The current post-process does not detect one either;
it hardcodes an assumption (`export_best_pipeline.py:251`):

```python
window[max(frames - args.rest_window, 0):] = True   # "the last 10 frames are rest"
```

That has never been checked. If it is wrong in either direction, two things follow:
the stage-D numbers were measured over a window that included moving frames, and a
learned onset head has no target to fit.

So step 0 is a probe, not a training run.

---

## 5. Step 0 — the probe (no training, < 1 h)

`experiments/rotation_rigid_prior_twopass_v1/probes/e37_rest_onset.py`

1. **Derive GT onset.** The smallest `t` such that for every `t' ≥ t`,
   `geodesic(R_t', R_T) ≤ θ` and `‖com_t' − com_T‖ ≤ 0.01·radius`. Report at
   θ ∈ {0.5°, 1°, 2°} so the answer is not an artifact of one threshold. Flag
   episodes that never come to rest.
2. **Audit the hardcoded window.** What fraction of episodes have onset ≤ T−10 (the
   window sits inside rest) versus onset > T−10 (the window contains moving frames)?
3. **Oracle ceiling.** Take arm A (40.36°), replace every frame at or after the GT
   onset with the chordal mean of its own post-onset predictions, and re-measure.
   Report overall, pre-onset, and post-onset separately. This is what stage 3 buys
   with a perfect onset head and no other change.
4. **Onset sensitivity.** Repeat (3) using the hardcoded T−10 onset instead of the GT
   onset. The gap is the cost of getting onset wrong, and it prices the acceptance
   criterion directly.
5. **Jitter removed.** Raw frame-to-frame change inside the GT-onset window.

### Gate on the probe

| probe says | then |
|---|---|
| oracle ceiling ≥ ~1° and onset sensitivity small | train stage 3 — one arm |
| oracle ceiling < ~0.3° | the value is structural cleanliness only, not error. Report it and **do not** spend 10 h; say so before training |
| onset sensitivity large (wrong onset costs more than the ceiling gains) | the onset head is the real problem; solve onset first or drop the stage |
| many episodes never reach rest | the constraint applies to a minority; re-scope before training |

I will report these numbers before starting any training run.

---

## 6. Step 1 — the training run

| | |
|---|---|
| arms | **one**. Compare against the existing arm A (40.36°); no baseline re-run needed |
| time | **~10.1 h** on MPS — measured, 1.46 s/step × 24,822 steps from stage 1 |
| checkpointing | `--save-every 250`, resume verified; the run must survive interruption |
| onset source | whichever the probe selects (learned head, or GT onset if the probe shows onset error dominates) |

One arm is at the ~10 h training budget cap, so **oracle-onset and learned-onset are
not both run**. The probe decides which.

---

## 7. Acceptance

| | |
|---|---|
| resting-window jitter = 0 | structural, verified by construction not by hoping |
| bounce-phase error unchanged vs stage 1 | confirms this is not stage C in disguise |
| overall validation vs arm A's 40.36° | the headline |
| impossible resting poses vs arm A's 59% | measured on the shared `e29` metric |
| seated descent still reaches 0% on top | the post-process must remain compatible |

## 8. What would make me stop

- The probe's oracle ceiling is negligible → report, do not train.
- Bounce-phase error degrades → it has become stage C; revert.
- The onset gate collapses to all-zeros or all-ones → the constraint never fires, or
  fires from frame 0; check before reading any error number, the way `mode_spread`
  gates the mixture results.

---

## 9. Standing constraints this plan respects

- The sealed test split is untouched. Everything here is train/validation.
- One arm, ~10 h, inside the training budget.
- Probe before training: the expensive step is gated on a free measurement.
