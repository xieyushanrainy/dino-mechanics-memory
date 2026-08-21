from types import SimpleNamespace

import pytest

import dino_mechanics_memory.training as training


UIDS = ["good", "middle", "probe", "other"]


class FakeDataset:
    def __init__(self):
        self.by_uid = {uid: [index] for index, uid in enumerate(UIDS)}
        self.rows = [{"rollout": 0} for _ in UIDS]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return index


def test_micro_overfit_can_restrict_queries_while_retaining_four_uid_bank(monkeypatch):
    monkeypatch.setattr(training, "dataset", lambda *args, **kwargs: FakeDataset())
    options = SimpleNamespace(draws_per_epoch=7)

    train, validation = training.micro_overfit_loaders(
        "unused", {}, 42, UIDS, options, ["probe"],
    )

    assert train.sampler.indices == [2]
    assert len(train.sampler) == 7
    assert validation.dataset.indices == [2]


def test_micro_overfit_rejects_query_outside_bank(monkeypatch):
    monkeypatch.setattr(training, "dataset", lambda *args, **kwargs: FakeDataset())
    options = SimpleNamespace(draws_per_epoch=7)

    with pytest.raises(ValueError, match="not in the four-object bank"):
        training.micro_overfit_loaders(
            "unused", {}, 42, UIDS, options, ["unknown"],
        )
