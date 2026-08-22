from collections import Counter

import pytest

from dino_mechanics_memory.training import (
    CohortUIDBalancedSampler, HardQuartileUIDSampler,
)


class FakeSource:
    def __init__(self):
        self.uids = [f"uid{i}" for i in range(8)]
        self.by_uid = {
            uid: [2 * index, 2 * index + 1]
            for index, uid in enumerate(self.uids)
        }


def sampled_uids(source, indices):
    owner = {
        episode: uid
        for uid, episodes in source.by_uid.items()
        for episode in episodes
    }
    return [owner[index] for index in indices]


def test_hard_sampler_preserves_uniform_base_and_adds_twenty_percent_mixture():
    source = FakeSource()
    sampler = HardQuartileUIDSampler(
        source, draws=40, seed=42, hard_uids=["uid0", "uid1"],
        hard_fraction=0.2,
    )
    counts = Counter(sampled_uids(source, list(sampler)))

    assert sum(counts.values()) == 40
    assert all(counts[uid] >= 4 for uid in source.uids)
    assert counts["uid0"] == 8
    assert counts["uid1"] == 8


def test_hard_sampler_epoch_is_deterministic_for_resume():
    source = FakeSource()
    first = HardQuartileUIDSampler(source, 40, 42, ["uid0", "uid1"], 0.2)
    resumed = HardQuartileUIDSampler(source, 40, 42, ["uid0", "uid1"], 0.2)
    first.set_epoch(7); resumed.set_epoch(7)
    assert list(first) == list(resumed)


def test_hard_sampler_rejects_uid_outside_training_set():
    with pytest.raises(ValueError, match="outside the training dataset"):
        HardQuartileUIDSampler(FakeSource(), 40, 42, ["unknown"], 0.2)


class MixedFakeSource(FakeSource):
    def __init__(self):
        super().__init__()
        self.rows = [
            {"family": "rigid" if index < 8 else "soft_body"}
            for index in range(16)
        ]


def test_cohort_sampler_is_equal_uniform_and_resume_deterministic():
    source = MixedFakeSource()
    first = CohortUIDBalancedSampler(source, 32, 42)
    resumed = CohortUIDBalancedSampler(source, 32, 42)
    first.set_epoch(3); resumed.set_epoch(3)
    first_indices, resumed_indices = list(first), list(resumed)
    assert first_indices == resumed_indices
    counts = Counter(sampled_uids(source, first_indices))
    assert set(counts.values()) == {4}
