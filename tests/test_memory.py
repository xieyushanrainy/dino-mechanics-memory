import pytest
import torch

from dino_mechanics_memory.memory import (
    CompactSourceEncoder, FiLMGatedMemoryReader, MemoryFirstReader, SourcePhase,
    V5MemoryBank, V5MemoryFirstModule, interpolate_phase_tokens,
)


UIDS = [f"uid{i:02d}" for i in range(20)]


def source(uid, phase, descriptor=None, split="train"):
    n = 8
    if descriptor is None:
        descriptor = torch.tensor([1., 0., 0., 0.])
    return SourcePhase(
        uid=uid,
        split=split,
        phase=phase,
        coordinates=torch.randn(n, 3),
        deformation=torch.randn(n, 3) * .01,
        contact=torch.linspace(0, 1, n),
        point_valid=torch.ones(n, dtype=torch.bool),
        dino=descriptor[None].expand(n, -1).clone(),
        dino_valid=torch.ones(n, dtype=torch.bool),
    )


def bank():
    entries = []
    for index, uid in enumerate(UIDS):
        descriptor = torch.tensor([1., float(index) / 20, 0., 0.])
        entries.extend(source(uid, phase, descriptor) for phase in (2, 3, 4))
    return V5MemoryBank(entries, UIDS)


def test_bank_scope_and_leave_one_uid_out_top3(tmp_path):
    memory = bank()
    selected = memory.retrieve_uids(
        "uid00", torch.tensor([[1., 0., 0., 0.]]), torch.tensor([True]), "train",
    )
    assert len(selected) == 3 and "uid00" not in selected
    farthest = memory.retrieve_farthest_uids(
        "uid00", torch.tensor([[1., 0., 0., 0.]]), torch.tensor([True]), "train",
    )
    assert len(farthest) == 3 and not set(selected) & set(farthest)
    path = tmp_path / "bank.pt"
    memory.save(path)
    loaded = V5MemoryBank.load(path, UIDS)
    assert loaded.content_sha256 == memory.content_sha256
    json_path = path.with_suffix(".pt.manifest.json")
    assert json_path.exists()
    bad = [source(uid, phase) for uid in UIDS for phase in (2, 3, 4)]
    bad[0] = source(UIDS[0], 2, split="validation")
    with pytest.raises(ValueError, match="train"):
        V5MemoryBank(bad, UIDS)


def test_external_descriptor_can_survive_an_empty_phase():
    entry = source("external", 2)
    entry = SourcePhase(
        uid=entry.uid, split=entry.split, phase=entry.phase,
        coordinates=entry.coordinates, deformation=entry.deformation,
        contact=entry.contact,
        point_valid=torch.zeros_like(entry.point_valid),
        dino=entry.dino, dino_valid=entry.dino_valid,
        descriptor_uses_point_valid=False,
    )
    assert torch.isfinite(entry.object_descriptor()).all()


def test_compact_encoder_returns_32_tokens_without_dino():
    encoder = CompactSourceEncoder(hidden_dim=16, heads=4)
    entry = source("uid00", 2)
    tokens = encoder(
        entry.coordinates[None], entry.deformation[None], entry.contact[None],
        entry.point_valid[None],
    )
    assert tokens.shape == (1, 32, 16)
    empty = encoder(
        entry.coordinates[None], entry.deformation[None], entry.contact[None],
        torch.zeros_like(entry.point_valid)[None],
    )
    assert torch.isfinite(empty).all()


def test_phase_interpolation_is_linear_and_clamped():
    tokens = torch.tensor([0., 1., 2.]).reshape(1, 1, 3, 1, 1)
    time = torch.tensor([[-2., -0.5, 0., 0.5, 2.]])
    result = interpolate_phase_tokens(tokens, time).flatten()
    assert torch.allclose(result, torch.tensor([0., .5, 1., 1.5, 2.]))


def test_memory_first_reader_requires_memory_content_and_is_zero_mean():
    reader = MemoryFirstReader(12, hidden_dim=16, heads=4)
    query = torch.randn(1, 3, 6, 12)
    mask = torch.ones(1, 6, dtype=torch.bool)
    radius = torch.tensor([.2])
    assert torch.count_nonzero(reader(query, None, mask, radius)) == 0
    zero_memory = torch.zeros(1, 3, 3, 32, 16)
    assert torch.count_nonzero(reader(query, zero_memory, mask, radius)) == 0
    memory = torch.randn_like(zero_memory)
    output = reader(query, memory, mask, radius)
    assert output.shape == (1, 3, 6, 3)
    assert torch.allclose(output.mean(2), torch.zeros(1, 3, 3), atol=1e-7)
    assert output.abs().max() <= .2 + 1e-6


def test_film_gated_reader_is_zero_safe_and_source_sensitive():
    torch.manual_seed(4)
    reader = FiLMGatedMemoryReader(12, hidden_dim=16)
    query = torch.randn(1, 3, 6, 12)
    mask = torch.ones(1, 6, dtype=torch.bool)
    radius = torch.tensor([.2])
    zero = torch.zeros(1, 3, 3, 32, 16)
    assert torch.count_nonzero(reader(query, None, mask, radius)) == 0
    assert torch.count_nonzero(reader(query, zero, mask, radius)) == 0
    first = reader(query, torch.randn_like(zero), mask, radius)
    second = reader(query, torch.randn_like(zero), mask, radius)
    assert first.shape == (1, 3, 6, 3)
    assert not torch.allclose(first, second)
    assert torch.allclose(first.mean(2), torch.zeros(1, 3, 3), atol=1e-7)


def test_end_to_end_film_gated_module_uses_three_distinct_sources():
    memory_bank = bank()
    module = V5MemoryFirstModule(
        12, hidden_dim=16, heads=4, reader_variant="film_gated",
    )
    query = torch.randn(1, 3, 6, 12)
    event_time = torch.tensor([[-1., 0., 1.]])
    mask = torch.ones(1, 6, dtype=torch.bool)
    first = module(
        query, event_time, mask, torch.tensor([.2]), memory_bank,
        [["uid00", "uid01", "uid02"]],
    )
    second = module(
        query, event_time, mask, torch.tensor([.2]), memory_bank,
        [["uid10", "uid11", "uid12"]],
    )
    assert not torch.allclose(first, second)


def test_end_to_end_memory_first_module_encodes_top3_and_interpolates():
    memory_bank = bank()
    module = V5MemoryFirstModule(12, hidden_dim=16, heads=4)
    query = torch.randn(1, 3, 6, 12)
    event_time = torch.tensor([[-1., 0., 1.]])
    mask = torch.ones(1, 6, dtype=torch.bool)
    output = module(
        query, event_time, mask, torch.tensor([.2]), memory_bank,
        [["uid00", "uid01", "uid02"]],
    )
    assert output.shape == (1, 3, 6, 3)
    assert torch.isfinite(output).all()


def test_multi_mean_bank_retains_rollouts_and_encodes_them_together():
    entries = []
    for uid in UIDS:
        for phase in (2, 3, 4):
            entries.append(source(uid, phase))
            entries.append(SourcePhase(
                **{**source(uid, phase).__dict__, "rollout": 1},
            ))
    memory_bank = V5MemoryBank(entries, UIDS, variant="multi_mean")
    assert len(memory_bank.by_key[("uid00", 2)]) == 2
    module = V5MemoryFirstModule(12, hidden_dim=16, heads=4)
    encoded = module.encode_sources(memory_bank, [["uid00", "uid01", "uid02"]], torch.device("cpu"))
    assert encoded.shape == (1, 3, 3, 32, 16)
