"""Contract tests for the top-k and DINO retrieval ablation.

These cover top-1/top-3 retrieval, the deterministic interventions, same-UID
exclusion, unchanged default top-3 behaviour, and the protected upstream
artifacts. They never touch the sealed test split.
"""

import inspect
import json
from pathlib import Path

import pytest
import torch

from dino_mechanics_memory.config import MemoryConfig, V5Config
from dino_mechanics_memory.memory import (
    SourcePhase, V5MemoryBank, V5MemoryFirstModule,
)
from dino_mechanics_memory import topk_dino_ablation
from dino_mechanics_memory.topk_dino_ablation import (
    BUDGETS,
    DEFAULT_BUDGET,
    INTERVENTIONS,
    REPORTED_METRICS,
    SelectedInputs,
    arm_config,
    build_source_map,
    deterministic_derangement,
    evaluate_condition,
    fixed_map_selector,
    stable_seed,
)
from dino_mechanics_memory import training
from dino_mechanics_memory.training import leave_one_uid_out_selector


ROOT = Path(__file__).resolve().parents[1]
UIDS = [f"uid{index:02d}" for index in range(12)]


def source(uid, phase, descriptor):
    points = 8
    return SourcePhase(
        uid=uid, split="train", phase=phase,
        coordinates=torch.randn(points, 3),
        deformation=torch.randn(points, 3) * 0.01,
        contact=torch.linspace(0, 1, points),
        point_valid=torch.ones(points, dtype=torch.bool),
        dino=descriptor[None].expand(points, -1).clone(),
        dino_valid=torch.ones(points, dtype=torch.bool),
    )


def bank():
    entries = []
    for index, uid in enumerate(UIDS):
        # A one-dimensional sweep, so the distance ranking is unambiguous.
        angle = torch.tensor(index * 0.13)
        descriptor = torch.stack((
            torch.cos(angle), torch.sin(angle), torch.zeros(()), torch.zeros(()),
        ))
        entries.extend(source(uid, phase, descriptor) for phase in (2, 3, 4))
    return V5MemoryBank(entries, UIDS)


def descriptors(memory):
    return {uid: memory.descriptor(uid) for uid in UIDS}


# --------------------------------------------------------------------------
# Retrieval: top-1, top-3, defaults and same-UID exclusion
# --------------------------------------------------------------------------

def test_default_retrieval_is_unchanged_top3_and_excludes_the_query_uid():
    memory = bank()
    query = memory.descriptor("uid05")
    selected = memory.retrieve_uids(
        "uid05", query[None], torch.ones(1, dtype=torch.bool), "train",
    )
    assert len(selected) == 3
    assert "uid05" not in selected
    ranked = [uid for _, uid in memory.rank_candidates("uid05", query)]
    assert selected == ranked[:3]
    assert "uid05" not in ranked


def test_variable_top_k_requires_the_named_experimental_path():
    memory = bank()
    query = memory.descriptor("uid05")[None]
    valid = torch.ones(1, dtype=torch.bool)
    for k in (1, 2, 5):
        with pytest.raises(ValueError, match="fixed to top-3"):
            memory.retrieve_uids("uid05", query, valid, "train", k)
    top1 = memory.retrieve_uids(
        "uid05", query, valid, "train", 1, experimental_variable_top_k=True,
    )
    top3 = memory.retrieve_uids(
        "uid05", query, valid, "train", 3, experimental_variable_top_k=True,
    )
    assert len(top1) == 1 and len(top3) == 3
    # Top-1 is the head of top-3: only the source count differs.
    assert top3[:1] == top1
    assert "uid05" not in top1 and "uid05" not in top3
    with pytest.raises(ValueError, match="positive"):
        memory.retrieve_uids(
            "uid05", query, valid, "train", 0, experimental_variable_top_k=True,
        )


def test_memory_config_keeps_top3_as_the_production_default():
    V5Config().validate()
    with pytest.raises(ValueError, match="fixed to top-3"):
        MemoryConfig(top_k=1).validate()
    MemoryConfig(top_k=1, experimental_variable_top_k=True).validate()
    with pytest.raises(ValueError, match="positive"):
        MemoryConfig(top_k=0, experimental_variable_top_k=True).validate()


def test_default_config_serialization_does_not_gain_a_new_key():
    emitted = V5Config().to_dict()
    assert "experimental_variable_top_k" not in emitted["memory"]
    assert emitted["memory"]["top_k"] == 3
    experimental = arm_config(V5Config(), 1).to_dict()
    assert experimental["memory"] == {
        **emitted["memory"], "top_k": 1, "experimental_variable_top_k": True,
    }
    # Round-tripping a historical config without the switch stays valid.
    assert V5Config.from_dict(emitted).to_dict() == emitted


def test_arm_config_leaves_the_production_arm_untouched():
    base = V5Config()
    assert arm_config(base, 3) is base
    assert arm_config(base, 3).to_dict() == base.to_dict()


# --------------------------------------------------------------------------
# The reader accepts a variable source count without changing parameter shapes
# --------------------------------------------------------------------------

def test_memory_reader_handles_one_or_three_sources_with_identical_parameters():
    memory = bank()
    torch.manual_seed(0)
    module = V5MemoryFirstModule(query_dim=8, hidden_dim=16, heads=4).eval()
    shapes = {name: tuple(value.shape) for name, value in module.state_dict().items()}
    query = torch.randn(2, 5, 6, 8)
    event_time = torch.linspace(-1, 1, 5)[None].expand(2, -1)
    point_mask = torch.ones(2, 6, dtype=torch.bool)
    radius = torch.ones(2)
    outputs = {}
    for k in (1, 3):
        selected = [
            memory.retrieve_uids(
                uid, memory.descriptor(uid)[None],
                torch.ones(1, dtype=torch.bool), "train", k,
                experimental_variable_top_k=True,
            )
            for uid in ("uid01", "uid07")
        ]
        assert all(len(row) == k for row in selected)
        with torch.no_grad():
            outputs[k] = module(
                query, event_time, point_mask, radius, memory, selected,
            )
        assert outputs[k].shape == (2, 5, 6, 3)
        assert torch.isfinite(outputs[k]).all()
    after = {name: tuple(value.shape) for name, value in module.state_dict().items()}
    assert after == shapes
    # A different number of sources must actually change the prediction.
    assert not torch.allclose(outputs[1], outputs[3])


# --------------------------------------------------------------------------
# Deterministic interventions
# --------------------------------------------------------------------------

def test_stable_seed_is_process_independent():
    assert stable_seed(42, "random", "uid00") == stable_seed(42, "random", "uid00")
    assert stable_seed(42, "random", "uid00") != stable_seed(42, "random", "uid01")
    assert stable_seed(42, "random", "uid00") == 15948583817786917517


def test_derangement_is_deterministic_and_has_no_fixed_point():
    first = deterministic_derangement(UIDS, 7)
    assert first == deterministic_derangement(list(reversed(UIDS)), 7)
    assert set(first) == set(UIDS) and set(first.values()) == set(UIDS)
    assert all(key != value for key, value in first.items())
    assert first != deterministic_derangement(UIDS, 8)
    with pytest.raises(ValueError, match="at least two"):
        deterministic_derangement(["only"], 7)


@pytest.mark.parametrize("mode", INTERVENTIONS)
def test_every_intervention_is_deterministic_and_uid_scoped(mode):
    memory = bank()
    queries = {uid: memory.descriptor(uid) for uid in UIDS[:6]}
    first = build_source_map(memory, queries, mode, 3, 42)
    assert first == build_source_map(memory, queries, mode, 3, 42)
    assert set(first) == set(queries)
    for uid, sources in first.items():
        assert len(sources) == 3, "every intervention retains three sources"
        assert len(set(sources)) == 3
        assert uid not in sources, "same-UID exclusion survives the intervention"
        assert set(sources) <= memory.permitted_uids, "sources stay in the bank"
    # A different seed must move the seeded interventions and leave the two
    # deterministic DINO orderings alone.
    other = build_source_map(memory, queries, mode, 3, 99)
    if mode in ("random", "permuted_query_descriptor"):
        assert other != first
    else:
        assert other == first


def test_interventions_differ_from_nearest_retrieval():
    memory = bank()
    queries = {uid: memory.descriptor(uid) for uid in UIDS[:6]}
    maps = {
        mode: build_source_map(memory, queries, mode, 3, 42)
        for mode in INTERVENTIONS
    }
    nearest = maps["nearest"]
    for uid, sources in nearest.items():
        ranked = [name for _, name in memory.rank_candidates(uid, queries[uid])]
        assert sources == ranked[:3]
        assert maps["farthest"][uid] == list(reversed(ranked))[:3]
    for mode in ("random", "farthest", "permuted_query_descriptor"):
        assert maps[mode] != nearest, f"{mode} must perturb retrieval"


def test_fixed_map_selector_gives_every_rollout_the_same_sources():
    source_map = {"uid00": ["uid01", "uid02", "uid03"]}
    select = fixed_map_selector(source_map)
    first = select({"uid": ["uid00"]})
    second = select({"uid": ["uid00"]})
    assert first == second == [["uid01", "uid02", "uid03"]]
    # The selector hands out copies, so a caller cannot corrupt the map.
    first[0].append("uid04")
    assert source_map["uid00"] == ["uid01", "uid02", "uid03"]


def test_unknown_intervention_is_rejected():
    memory = bank()
    with pytest.raises(ValueError, match="unknown retrieval intervention"):
        build_source_map(memory, descriptors(memory), "nearest_ish", 3, 42)


def test_leave_one_uid_out_selector_follows_the_configured_top_k():
    memory = bank()
    batch = {
        "uid": ["uid03"],
        "dino": memory.descriptor("uid03")[None, None],
        "dino_valid": torch.ones(1, 1, dtype=torch.bool),
        "input_mask": torch.ones(1, 1, dtype=torch.bool),
    }
    production = leave_one_uid_out_selector(memory, V5Config())(batch)
    assert production == [memory.retrieve_uids(
        "uid03", batch["dino"][0], torch.ones(1, dtype=torch.bool), "train",
    )]
    assert len(production[0]) == 3 and "uid03" not in production[0]
    experimental = leave_one_uid_out_selector(memory, arm_config(V5Config(), 1))(batch)
    assert len(experimental[0]) == 1
    assert experimental[0] == production[0][:1]


class _Routed:
    radius = torch.ones(1)


def _stub_step(batch, routed_path, interaction, memory, bank, config, selector):
    selected = selector(batch)
    metrics = {
        name: torch.tensor(0.1)
        for name in REPORTED_METRICS if name != "objective"
    }
    return (
        torch.tensor(0.5), metrics, torch.zeros(1, 2, 3, 3), _Routed(), selected,
    )


class _Stage:
    def eval(self):
        return self


def _two_rollouts_of_one_uid():
    return [
        {
            "uid": ["uid00"], "episode_id": [f"uid00__{index}"],
            "input_mask": torch.ones(1, 3, dtype=torch.bool),
        }
        for index in range(2)
    ]


def test_evaluate_condition_enforces_one_fixed_source_set_per_uid(monkeypatch):
    monkeypatch.setattr(
        topk_dino_ablation, "material_routed_deformation_step", _stub_step,
    )
    calls = {"count": 0}

    def drifting(batch):
        calls["count"] += 1
        return [[f"uid{calls['count']:02d}"]]

    arguments = (_Stage(), None, None, None, None, None)
    with pytest.raises(RuntimeError, match="not fixed across its rollouts"):
        evaluate_condition(
            *arguments, _two_rollouts_of_one_uid(), drifting,
            require_fixed_sources=True,
        )
    # Arm evaluation scores per-rollout retrieval, so it records drift instead.
    calls["count"] = 0
    tolerated = evaluate_condition(
        *arguments, _two_rollouts_of_one_uid(), drifting,
    )
    assert tolerated["retrieval_fixed_per_uid"] is False
    assert tolerated["uids_with_varying_sources"] == ["uid00"]
    fixed = evaluate_condition(
        *arguments, _two_rollouts_of_one_uid(),
        fixed_map_selector({"uid00": ["uid01", "uid02", "uid03"]}),
        require_fixed_sources=True,
    )
    assert fixed["retrieval_fixed_per_uid"] is True
    assert fixed["rollouts"] == 2 and fixed["uids"] == 1
    assert fixed["sources_per_query"] == [3]


# --------------------------------------------------------------------------
# Protected upstream artifacts
# --------------------------------------------------------------------------

# The recorded hashes live in data/, next to the manifests, so the record
# survives a checkout in which the gitignored runs/ artifacts are absent.
PROTECTED_RECORD = ROOT / "data" / "topk_dino_retrieval_ablation_protected_inputs.json"


@pytest.mark.skipif(
    not (ROOT / SelectedInputs().selected_checkpoint).is_file(),
    reason="selected run artifacts are not present in this checkout",
)
def test_protected_upstream_artifacts_match_their_recorded_hashes():
    inputs = SelectedInputs()
    recorded = json.loads(PROTECTED_RECORD.read_text())
    actual = inputs.hashes()
    assert actual == recorded["protected_input_sha256"], (
        "an upstream artifact the ablation depends on has changed"
    )


@pytest.mark.skipif(
    not (ROOT / SelectedInputs().bank).is_file(),
    reason="selected run artifacts are not present in this checkout",
)
def test_the_selected_checkpoint_and_bank_are_never_written_by_the_ablation():
    """The ablation writes only under its own output directory."""
    source = (ROOT / "scripts" / "run_topk_dino_retrieval_ablation_v1.py").read_text()
    assert "torch.save" not in source
    assert 'output / "summary.json"' in source
    module = (ROOT / "src" / "dino_mechanics_memory" / "topk_dino_ablation.py").read_text()
    assert "torch.save" not in module
    assert ".save(" not in module


def test_the_ablation_never_opens_the_sealed_test_split():
    module = (ROOT / "src" / "dino_mechanics_memory" / "topk_dino_ablation.py").read_text()
    driver = (ROOT / "scripts" / "run_topk_dino_retrieval_ablation_v1.py").read_text()
    for source_text in (module, driver):
        assert "allow_sealed_test" not in source_text
        assert '"test"' not in source_text
        assert "'test'" not in source_text
    assert 'dataset(root, manifest, "validation"' in module
    assert 'dataset(root, manifest, "train"' in module


def test_every_reported_metric_is_produced_by_the_shared_objective(monkeypatch):
    """A missing term must fail loudly rather than silently drop from a report."""
    monkeypatch.setattr(
        topk_dino_ablation, "material_routed_deformation_step",
        lambda *args: (
            torch.tensor(0.5), {"causal_envelope": torch.tensor(0.1)},
            torch.zeros(1, 2, 3, 3), _Routed(), [["uid01", "uid02", "uid03"]],
        ),
    )
    with pytest.raises(RuntimeError, match="did not report"):
        evaluate_condition(
            _Stage(), None, None, None, None, None,
            _two_rollouts_of_one_uid(),
            fixed_map_selector({"uid00": ["uid01", "uid02", "uid03"]}),
        )


# --------------------------------------------------------------------------
# Training budgets
# --------------------------------------------------------------------------

PRODUCTION_LAUNCHER = (
    ROOT / "scripts" / "train_material_routed_deformation_multibounce_v4.csh"
)


def _launcher_flags(path):
    """The schedule flags the production launcher passes to the trainer."""
    words = path.read_text().split()
    return {
        word.lstrip("-"): words[index + 1]
        for index, word in enumerate(words[:-1]) if word.startswith("--")
    }


def test_light_is_the_default_and_is_materially_cheaper_than_full():
    assert DEFAULT_BUDGET == "light"
    light, full = BUDGETS["light"], BUDGETS["full"]
    light_draws = light.epochs * light.draws_per_epoch
    full_draws = full.epochs * full.draws_per_epoch
    assert light_draws <= full_draws / 2, "the light budget must be a real saving"
    assert light.patience < full.patience


def test_full_budget_still_reproduces_the_production_recipe():
    flags = _launcher_flags(PRODUCTION_LAUNCHER)
    full = BUDGETS["full"]
    assert int(flags["epochs"]) == full.epochs
    assert int(flags["draws"]) == full.draws_per_epoch
    assert float(flags["lr"]) == full.learning_rate
    assert int(flags["patience"]) == full.patience
    assert int(flags["accumulation"]) == full.accumulation
    assert int(flags["lr-plateau-patience"]) == full.lr_plateau_patience
    assert float(flags["lr-plateau-factor"]) == full.lr_plateau_factor
    assert float(flags["min-lr"]) == full.min_learning_rate


@pytest.mark.parametrize("name", sorted(BUDGETS))
def test_no_budget_smuggles_in_a_stage1_only_objective(name):
    """Both arms share one budget, so only schedule length may differ."""
    options = BUDGETS[name]
    assert options.max_batches is None
    assert options.soft_amplitude_weight == 0.0
    assert options.soft_direction_weight == 0.0
    assert options.checkpoint_min_soft_amplitude_fraction is None
    assert options.checkpoint_min_soft_direction_cosine is None
    assert options.global_com_weight == 1.0 and options.global_rotation_weight == 2.0


def test_the_launcher_offers_both_budgets_and_defaults_to_light():
    launcher = (ROOT / "scripts" / "run_topk_dino_retrieval_ablation_v1.csh").read_text()
    assert 'set BUDGET = "light"' in launcher
    assert 'budget must be light or full' in launcher
    driver = (ROOT / "scripts" / "run_topk_dino_retrieval_ablation_v1.py").read_text()
    assert 'choices=sorted(BUDGETS), default=DEFAULT_BUDGET' in driver


# --------------------------------------------------------------------------
# Backward compatibility with code and checkpoints written before this change
# --------------------------------------------------------------------------

def test_legacy_retrieve_uids_call_forms_are_unchanged():
    """Every caller outside this experiment passes four positional arguments."""
    memory = bank()
    query = memory.descriptor("uid04")[None]
    valid = torch.ones(1, dtype=torch.bool)
    four_positional = memory.retrieve_uids("uid04", query, valid, "train")
    five_positional = memory.retrieve_uids("uid04", query, valid, "train", 3)
    by_keyword = memory.retrieve_uids(
        query_uid="uid04", query_dino=query, query_valid=valid, query_split="train",
    )
    assert four_positional == five_positional == by_keyword
    assert len(four_positional) == 3
    # The experimental switch must be keyword-only, so it can never be captured
    # by a caller that passes positional arguments.
    parameters = inspect.signature(V5MemoryBank.retrieve_uids).parameters
    legacy = ["self", "query_uid", "query_dino", "query_valid", "query_split", "k"]
    assert list(parameters)[:len(legacy)] == legacy
    assert all(
        parameters[name].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        for name in legacy
    )
    switch = parameters["experimental_variable_top_k"]
    assert switch.kind is inspect.Parameter.KEYWORD_ONLY
    assert switch.default is False


def test_material_routed_trainer_keeps_its_legacy_signature():
    """The initialization observer is optional and appended, never inserted."""
    parameters = list(
        inspect.signature(training.train_material_routed_deformation).parameters.values()
    )
    legacy = [
        "root", "manifest", "output", "seed", "global_checkpoint",
        "rigid_checkpoint", "gate_checkpoint", "rigid_threshold",
        "soft_threshold", "bank_path", "config", "options", "device",
    ]
    assert [p.name for p in parameters[:len(legacy)]] == legacy
    assert [p.name for p in parameters[len(legacy):]] == ["on_modules_initialized"]
    assert parameters[-1].default is None


def test_default_config_serialization_shape_is_pinned():
    """Checkpoints store this dict, and _fit resumes by comparing it verbatim."""
    emitted = V5Config().to_dict()
    assert sorted(emitted) == ["memory", "model", "schema_version", "training"]
    assert sorted(emitted["memory"]) == [
        "enabled", "permitted_uids", "phases", "tokens_per_source", "top_k",
    ]
    assert sorted(emitted["model"]) == [
        "blocks", "boundary_message_dim", "boundary_top_k", "dropout", "frames",
        "heads", "hidden_dim", "interaction_dim",
    ]
    assert sorted(emitted["training"]) == [
        "allow_v4_weights", "base_qualification", "final_target", "seeds",
        "split_content_sha256",
    ]


@pytest.mark.skipif(
    not (ROOT / SelectedInputs().selected_checkpoint).is_file(),
    reason="selected run artifacts are not present in this checkout",
)
def test_existing_checkpoint_configs_still_satisfy_the_resume_guard():
    """_fit rejects a resume when the stored config differs from a fresh one."""
    import torch as _torch
    for name in ("selected_checkpoint", "global_checkpoint", "gate_checkpoint"):
        path = ROOT / getattr(SelectedInputs(), name)
        state = _torch.load(path, map_location="cpu", weights_only=False)
        stored = state.get("config")
        if stored is None:
            continue
        assert V5Config.from_dict(stored).to_dict() == stored, (
            f"{name} would no longer resume"
        )


# --------------------------------------------------------------------------
# The report generator
# --------------------------------------------------------------------------

def _load_analyser():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "analyze_topk_ablation",
        ROOT / "scripts" / "analyze_topk_dino_retrieval_ablation_v1.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_run(root: Path, analyser) -> Path:
    """A minimal but complete ablation run, so this test needs no real artifacts."""
    import random
    generator = random.Random(0)
    uids = [f"uid{index:02d}" for index in range(8)]
    metrics = sorted(set(analyser.DIRECTION) | set(analyser.WEIGHTS))

    def sample(offset: float) -> dict:
        row = {}
        for name in metrics:
            if name == "envelope_correlation":
                row[name] = 0.95 + generator.random() * 0.02
            elif name == "peak_deformation_fraction":
                row[name] = 0.045 + generator.random() * 0.012
            elif name == "contact_energy_fraction":
                row[name] = 0.3 + generator.random() * 0.1
            else:
                row[name] = abs(generator.gauss(0.004 + offset, 0.001))
        return row

    arms = {arm: {u: sample(0.0 if arm == "top1" else 0.0003) for u in uids}
            for arm in ("top1", "top3")}
    modes = list(analyser_modes := ("nearest", "random", "farthest",
                                    "permuted_query_descriptor"))
    interventions = {m: {u: sample(0.0 if m == "nearest" else 0.0002) for u in uids}
                     for m in modes}
    retrieved = {
        m: {u: [f"src{generator.randrange(50):02d}" for _ in range(3)] for u in uids}
        for m in modes
    }
    conditions = {
        m: {
            "metrics": {"objective": sum(interventions[m][u]["objective"]
                                         for u in uids) / len(uids)},
            "relative_rms_change": 0.05,
        }
        for m in modes
    }
    run = root / "synthetic_run"
    (run / "arms" / "light" / "top1").mkdir(parents=True)
    (run / "arms" / "light" / "top3").mkdir(parents=True)
    for arm in ("top1", "top3"):
        (run / "arms" / "light" / arm / "history.json").write_text(json.dumps([
            {"epoch": e, "validation": 0.01 - e * 0.0001 + generator.random() * 0.0005}
            for e in range(1, 16)
        ]))
    (run / "summary.json").write_text(json.dumps({
        "sealed_test_used": False, "budget": "light",
        "training_comparison": {
            "initialization_matched": True,
            "budget_options": {"draws_per_epoch": 320, "epochs": 40, "patience": 12},
        },
        "dino_attribution": {"conditions": conditions},
        "protected_input_sha256": {"bank": "0" * 64},
    }))
    (run / "per_uid_results.json").write_text(json.dumps({
        "arms": arms, "interventions": interventions, "retrieved_uids": retrieved,
    }))
    return run


def test_report_generator_builds_a_complete_report(tmp_path):
    analyser = _load_analyser()
    run = _synthetic_run(tmp_path, analyser)
    report = analyser.build_report(run)
    for section in (
        "## Findings",
        "## A. Matched training comparison",
        "### A.1 The scalar objective",
        "### A.2 Where the arms actually differ",
        "### A.3 Why the objective does not see it",
        "## B. Fixed-checkpoint DINO attribution",
        "### B.1 The aggregate penalty is a threshold artefact",
        "## What this establishes",
        "## What this does not establish",
        "## Protected inputs",
    ):
        assert section in report, f"missing section: {section}"
    # The single-seed limitation must never be dropped from the report.
    assert "Seed robustness" in report
    assert "one seed" in report.lower()
    assert "sealed test split was not opened" in report


def test_report_generator_writes_and_validates_its_target(tmp_path):
    analyser = _load_analyser()
    run = _synthetic_run(tmp_path, analyser)
    assert analyser.main([str(run)]) == 0
    written = (run / "RESULTS.md").read_text()
    assert written == analyser.build_report(run)
    with pytest.raises(SystemExit):
        analyser.main([str(tmp_path / "not_a_run")])


def test_report_metric_polarity_is_handled_per_metric():
    """Higher-is-better and closer-to-target metrics must not be scored as losses."""
    analyser = _load_analyser()
    assert analyser.score(0.96, "higher", None) < analyser.score(0.95, "higher", None)
    assert analyser.score(0.050, "target", 0.05) < analyser.score(0.044, "target", 0.05)
    assert analyser.score(0.001, "lower", None) < analyser.score(0.002, "lower", None)
    for metric in analyser.WEIGHTS:
        assert metric in analyser.DIRECTION, f"{metric} has a weight but no polarity"
        assert metric in analyser.LABEL, f"{metric} has a weight but no label"
