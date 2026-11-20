#!/usr/bin/env python3
# Archived standalone experiment; E15d is the supported mixed diffusion path.
"""E11a: rank coupled path/contact/deformation samples with local DINO evidence."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dino_mechanics_memory.training import seed_all
from experiments.diffusion_rigid_trace_v1.core import cosine_schedule
from experiments.kubric_clearance_diffusion_v1.train_shared_support import null_plan_like

from .contact_model import (
    ContactDeformationAutoencoder,
    ContactLatentDenoiser,
    ContactPatchPredictor,
    contact_features_from_prediction,
)
from .coupled_ranker import CoupledCandidateRanker, feature_slice
from .evaluate_joint import repeat
from .graph_model import ContactGraphRefiner, multiscale_knn
from .model import ProtectedDinoPathDenoiser, load_c1
from .train_contact_latent_diffusion import decode_pose, geometry_contact
from .train_joint import prepare_joint
from .train_path import condition, normalized_dino


def reverse(model, value, abar, predict):
    for index in range(len(abar) - 1, -1, -1):
        step = torch.full((len(value),), index, device=value.device, dtype=torch.long)
        clean = predict(model, value, step).clamp(-6, 6)
        if index:
            a = abar[index]
            epsilon = (value - torch.sqrt(a) * clean) / torch.sqrt(1 - a).clamp_min(1e-6)
            value = torch.sqrt(abar[index - 1]) * clean + torch.sqrt(1 - abar[index - 1]) * epsilon
        else:
            value = clean
    return value


def load_generator(args, data, device):
    state = torch.load(args.c1, map_location=device, weights_only=False)
    path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    frames = data["token"].shape[1]
    condition_dim = data["condition"].shape[-1] + 5
    base = load_c1(state, condition_dim, frames, device)
    path = ProtectedDinoPathDenoiser(
        base, 6, condition_dim, data["dino_global"].shape[-1], frames,
    ).to(device)
    path.load_state_dict(path_state["model"]); path.eval()

    ae_state = torch.load(args.autoencoder, map_location="cpu", weights_only=False)
    autoencoder = ContactDeformationAutoencoder(ae_state["latent_dim"])
    autoencoder.load_state_dict(ae_state["model"])
    graph = ContactGraphRefiner(autoencoder).to(device)
    graph.load_state_dict(torch.load(args.graph, map_location="cpu", weights_only=False)["model"])
    graph.eval()
    predictor = ContactPatchPredictor().to(device)
    predictor.load_state_dict(torch.load(args.contact, map_location="cpu", weights_only=False)["model"])
    predictor.eval()
    diffusion_state = torch.load(args.diffusion, map_location="cpu", weights_only=False)
    denoiser = ContactLatentDenoiser(
        diffusion_state["latent_dim"], condition_dim + 32, frames,
    ).to(device)
    denoiser.load_state_dict(diffusion_state["model"]); denoiser.eval()
    return state, path_state, ae_state, diffusion_state, path, predictor, graph, denoiser


@torch.no_grad()
def generate_candidates(args, raw, samples, split, device):
    data = prepare_joint(raw)
    path_state = torch.load(args.path, map_location="cpu", weights_only=False)
    data = normalized_dino(data, path_state["dino_mean"], path_state["dino_scale"])
    short, long = multiscale_knn(data["point_reference"], data["point_valid"])
    data["graph_short"], data["graph_long"] = short, long
    state, _, ae_state, diffusion_state, path, predictor, graph, denoiser = load_generator(
        args, data, device,
    )
    _, abar = cosine_schedule(30, device)
    generator = torch.Generator(device=device).manual_seed(args.seed + (0 if split == "train" else 10000))
    collected: dict[str, list[torch.Tensor]] = {
        key: [] for key in (
            "candidate", "global_visual", "local_visual", "direction", "rmse",
            "amplitude", "target_amplitude", "utility", "valid", "is_soft",
        )
    }
    started = time.time()
    for start in range(0, len(data["token"]), args.generation_batch):
        source = {
            key: value[start:start + args.generation_batch].to(device)
            for key, value in data.items()
        }
        size = len(source["token"])
        batch = {key: repeat(value, samples) for key, value in source.items()}
        plan = null_plan_like(batch["support_condition"])
        cond = condition(batch, state, device, plan)
        frames = batch["token"].shape[1]
        path_noise = torch.randn((size * samples, frames, 6), device=device, generator=generator)
        path_token = reverse(
            path, path_noise, abar,
            lambda model, value, step: model(
                value, step, cond, batch["plane_features"],
                batch["physics_boundary_mask"], batch["dino_global"],
            ),
        )
        dropped = torch.ones(size * samples, device=device, dtype=torch.bool)
        contact, weight, active, generated_com, generated_rotation = geometry_contact(
            path_token, batch, state, dropped,
        )
        global_visual = predictor.global_dino(batch["dino_global"])
        latent_noise = torch.randn(
            (size * samples, frames, diffusion_state["latent_dim"]),
            device=device, generator=generator,
        )
        global_condition = torch.cat((cond, global_visual), -1)
        latent = reverse(
            denoiser, latent_noise, abar,
            lambda model, value, step: model(
                value, path_token, contact, step, global_condition,
            ),
        )
        feature, profile, normal = contact_features_from_prediction(
            batch["point_reference"], generated_rotation, weight, active,
        )
        deformation = graph.decode(
            latent * diffusion_state["latent_scale"].to(device)
            + diffusion_state["latent_mean"].to(device),
            path_token, batch["point_reference"], batch["point_dino"],
            batch["point_valid"], feature, profile, normal,
            batch["graph_short"], batch["graph_long"],
        ) * ae_state["deformation_scale"].to(device)

        point_mask = batch["target_point_valid"] & batch["point_valid"][:, None]
        mask = point_mask[..., None].to(deformation.dtype)
        target = batch["deformation"]
        rmse = torch.sqrt(
            ((deformation - target).square() * mask).sum((2, 3))
            / (mask.sum((2, 3)).clamp_min(1) * 3)
        ).mean(-1)
        dot = (deformation * target * mask).sum((1, 2, 3))
        norm = torch.sqrt(
            (deformation.square() * mask).sum((1, 2, 3))
            * (target.square() * mask).sum((1, 2, 3))
        ).clamp_min(1e-8)
        direction = dot / norm
        amplitude = torch.sqrt(
            (deformation.square() * mask).sum((2, 3))
            / (mask.sum((2, 3)).clamp_min(1) * 3)
        ).mean(-1)
        target_amplitude = torch.sqrt(
            (target.square() * mask).sum((2, 3))
            / (mask.sum((2, 3)).clamp_min(1) * 3)
        ).mean(-1)
        relative_amplitude = (amplitude - target_amplitude).abs() / target_amplitude.clamp_min(0.005)
        soft_utility = direction - 4 * rmse - 0.1 * relative_amplitude
        rigid_utility = -50 * rmse - 5 * amplitude
        utility = torch.where(batch["is_soft"], soft_utility, rigid_utility)

        visual_point = predictor.point_dino(batch["point_dino"].float())
        local_visual = torch.einsum("btn,bnd->btd", weight, visual_point)
        normal_compression = ((deformation * normal).sum(-1) * weight).sum(-1)
        tangential = deformation - (deformation * normal).sum(-1, keepdim=True) * normal
        tangential_amplitude = torch.sqrt(
            (tangential.square() * mask).sum((2, 3))
            / (mask.sum((2, 3)).clamp_min(1) * 3)
        )
        frame_amplitude = torch.sqrt(
            (deformation.square() * mask).sum((2, 3))
            / (mask.sum((2, 3)).clamp_min(1) * 3)
        )
        maximum = torch.linalg.vector_norm(deformation, dim=-1).masked_fill(
            ~point_mask, 0,
        ).amax(-1)
        deformation_summary = torch.stack((
            frame_amplitude, normal_compression, tangential_amplitude, maximum,
        ), -1)
        candidate = torch.cat((path_token, contact, latent, deformation_summary), -1)

        def grouped(value):
            return value.reshape(size, samples, *value.shape[1:]).cpu().half()

        collected["candidate"].append(grouped(candidate))
        collected["global_visual"].append(grouped(global_visual)[:, 0])
        collected["local_visual"].append(grouped(local_visual))
        for name, value in (
            ("direction", direction), ("rmse", rmse), ("amplitude", amplitude),
            ("target_amplitude", target_amplitude), ("utility", utility),
        ):
            collected[name].append(grouped(value).float())
        collected["valid"].append(source["valid"].cpu())
        collected["is_soft"].append(source["is_soft"].cpu())
        print(json.dumps({
            "split": split, "episodes": min(start + size, len(data["token"])),
            "total": len(data["token"]), "elapsed_minutes": (time.time() - started) / 60,
        }), flush=True)
    result = {key: torch.cat(value) for key, value in collected.items()}
    result.update({
        "samples": samples, "seed": args.seed, "split": split,
        "candidate_inputs_use_future": False,
        "quality_targets_use_future_for_training_or_audit": True,
        "sealed_test_used": False,
    })
    return result


def selected(values, index):
    return values.gather(1, index[:, None]).squeeze(1)


@torch.no_grad()
def metrics(model, features, cache, device):
    model.eval()
    score = []
    for start in range(0, len(features), 32):
        score.append(model(
            features[start:start + 32].to(device).float(),
            cache["valid"][start:start + 32].to(device),
        ).cpu())
    score = torch.cat(score)
    index = score.argmax(-1)
    soft = cache["is_soft"]
    rigid = ~soft
    direction, rmse, amplitude = cache["direction"], cache["rmse"], cache["amplitude"]
    utility = cache["utility"]
    result = {}
    if soft.any():
        result.update({
            "soft_first_direction": float(direction[soft, 0].mean()),
            "soft_selected_direction": float(selected(direction[soft], index[soft]).mean()),
            "soft_oracle_best_direction": float(direction[soft].amax(-1).mean()),
            "soft_first_rmse": float(rmse[soft, 0].mean()),
            "soft_selected_rmse": float(selected(rmse[soft], index[soft]).mean()),
            "soft_oracle_best_rmse": float(rmse[soft].amin(-1).mean()),
            "soft_first_amplitude": float(amplitude[soft, 0].mean()),
            "soft_selected_amplitude": float(selected(amplitude[soft], index[soft]).mean()),
            "soft_target_amplitude": float(cache["target_amplitude"][soft, 0].mean()),
            "soft_selected_utility": float(selected(utility[soft], index[soft]).mean()),
            "soft_oracle_utility": float(utility[soft].amax(-1).mean()),
        })
    if rigid.any():
        result.update({
            "rigid_first_false_deformation": float(amplitude[rigid, 0].mean()),
            "rigid_selected_false_deformation": float(selected(amplitude[rigid], index[rigid]).mean()),
        })
    rank = utility.argsort(-1).argsort(-1)
    result["mean_selected_utility_percentile"] = float(
        (rank.gather(1, index[:, None]).squeeze(1) / max(utility.shape[1] - 1, 1)).mean()
    )
    return result


def train_ranker(args, mode, train_cache, validation_cache, device):
    train_feature = feature_slice(train_cache, mode)
    validation_feature = feature_slice(validation_cache, mode)
    model = CoupledCandidateRanker(train_feature.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(args.seed + 20000)
    curve, best = [], -torch.inf
    best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    for step in range(1, args.steps + 1):
        index = torch.randint(len(train_feature), (args.batch,), generator=generator)
        feature = train_feature[index].to(device).float()
        valid = train_cache["valid"][index].to(device)
        target = train_cache["utility"][index].to(device)
        score = model(feature, valid)
        target_probability = torch.softmax(target / args.target_temperature, -1)
        listwise = -(target_probability * torch.log_softmax(score, -1)).sum(-1).mean()
        centred_score = score - score.mean(-1, keepdim=True)
        centred_target = target - target.mean(-1, keepdim=True)
        regression = F.smooth_l1_loss(centred_score, centred_target)
        loss = listwise + args.regression_weight * regression
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        if step % args.check_every:
            continue
        result = metrics(model, validation_feature, validation_cache, device)
        result.update({"step": step, "loss": float(loss.detach()), "mode": mode})
        objective = result.get("soft_selected_direction", 0.0) - 2 * result.get(
            "rigid_selected_false_deformation", 0.0,
        )
        result["selection_objective"] = objective
        curve.append(result); print(json.dumps(result), flush=True)
        if objective > best:
            best = objective
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    result = metrics(model, validation_feature, validation_cache, device)
    checkpoint = {
        "model": best_state, "feature_dim": train_feature.shape[-1], "mode": mode,
        "curve": curve, "metrics": result, "samples": validation_cache["samples"],
        "architecture": "observation_aligned_coupled_candidate_ranker_v1",
        "oracle_inputs_at_inference": False, "sealed_test_used": False,
    }
    output = Path(args.output)
    torch.save(checkpoint, output.with_name(f"{output.stem}_{mode}_best.pt"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/dino_soft_diffusion_v1/mixed_floor_cache.pt")
    parser.add_argument("--candidate-cache", default="runs/dino_soft_diffusion_v1/E11a_candidates.pt")
    parser.add_argument("--candidate-generator-label", default="E1b path + E10e self-contact latent + E10a2 graph decoder")
    parser.add_argument("--experiment-label", default="E11a_observation_aligned_coupled_candidate_ranking")
    parser.add_argument("--c1", default="runs/realistic_box_support_diffusion_v1/B4_rest_motion_step500.pt")
    parser.add_argument("--path", default="runs/dino_soft_diffusion_v1/E1b_distilled_path_best.pt")
    parser.add_argument("--autoencoder", default="runs/dino_soft_diffusion_v1/E8a_contact_autoencoder_best.pt")
    parser.add_argument("--contact", default="runs/dino_soft_diffusion_v1/E8b_observed_mask_contact_predictor_best.pt")
    parser.add_argument("--graph", default="runs/dino_soft_diffusion_v1/E10a2_graph_refiner_best.pt")
    parser.add_argument("--diffusion", default="runs/dino_soft_diffusion_v1/E10e_self_contact_graph_diffusion_best.pt")
    parser.add_argument("--output", default="runs/dino_soft_diffusion_v1/E11a_coupled_ranker.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--train-samples", type=int, default=8)
    parser.add_argument("--validation-samples", type=int, default=16)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--validation-limit", type=int, default=0)
    parser.add_argument("--generation-batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--check-every", type=int, default=250)
    parser.add_argument("--target-temperature", type=float, default=0.05)
    parser.add_argument("--regression-weight", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=1101)
    parser.add_argument("--rebuild-candidates", action="store_true")
    args = parser.parse_args(); seed_all(args.seed); device = torch.device(args.device)
    candidate_path = Path(args.candidate_cache)
    if args.rebuild_candidates or not candidate_path.exists():
        payload = torch.load(args.cache, map_location="cpu", weights_only=False)
        train_rows = payload["train"][:args.train_limit or None]
        validation_rows = payload["validation"][:args.validation_limit or None]
        candidates = {
            "train": generate_candidates(args, train_rows, args.train_samples, "train", device),
            "validation": generate_candidates(
                args, validation_rows, args.validation_samples, "validation", device,
            ),
        }
        candidate_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(candidates, candidate_path)
    else:
        candidates = torch.load(candidate_path, map_location="cpu", weights_only=False)
    results = {
        mode: train_ranker(args, mode, candidates["train"], candidates["validation"], device)
        for mode in ("candidate", "global", "local")
    }
    report = {
        "experiment": args.experiment_label,
        "candidate_generator": args.candidate_generator_label,
        "train_samples": args.train_samples, "validation_samples": args.validation_samples,
        "results": results, "oracle_inputs_at_inference": False,
        "training_labels_use_recorded_future": True, "sealed_test_used": False,
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
