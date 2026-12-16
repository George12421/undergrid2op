from pathlib import Path

from causal36.chronics_split import make_month_stratified_split, load_chronics_split


def test_month_stratified_split_576(tmp_path: Path):
    chronics = tmp_path / "chronics"
    chronics.mkdir()
    months = [
        "april", "august", "december", "february", "january", "july",
        "june", "march", "may", "november", "october", "september",
    ]
    for month in months:
        for i in range(48):
            (chronics / f"Scenario_{month}_{i:03d}").mkdir()

    out = tmp_path / "chronics_split.json"
    payload = make_month_stratified_split(
        tmp_path, out, chronics_dir=chronics, seed=2026, test_per_group=10
    )
    assert payload["n_total"] == 576
    assert payload["n_train"] == 456
    assert payload["n_test"] == 120
    assert all(v["train"] == 38 and v["test"] == 10 for v in payload["group_counts"].values())

    train, _ = load_chronics_split(out, "train")
    test, _ = load_chronics_split(out, "test")
    assert len(train) == 456
    assert len(test) == 120
    assert not (set(train) & set(test))


def test_split_is_reproducible(tmp_path: Path):
    chronics = tmp_path / "chronics"
    chronics.mkdir()
    for month in ("april", "may"):
        for i in range(12):
            (chronics / f"Scenario_{month}_{i:03d}").mkdir()
    a = make_month_stratified_split(
        tmp_path, tmp_path / "a.json", chronics_dir=chronics,
        seed=7, test_per_group=3,
    )
    b = make_month_stratified_split(
        tmp_path, tmp_path / "b.json", chronics_dir=chronics,
        seed=7, test_per_group=3,
    )
    assert a["train_ids"] == b["train_ids"]
    assert a["test_ids"] == b["test_ids"]


def test_exact_chronics_filter_uses_membership():
    from types import SimpleNamespace
    from causal36.gnn_data_v2 import _set_chronics_filter

    class FakeRealData:
        def __init__(self):
            self.filter_fn = None
            self.was_reset = False

        def set_filter(self, fn):
            self.filter_fn = fn

        def reset(self):
            self.was_reset = True

    real_data = FakeRealData()
    env = SimpleNamespace(chronics_handler=SimpleNamespace(real_data=real_data))
    _set_chronics_filter(env, chronics_ids=["Scenario_april_001", "Scenario_may_002"])
    assert real_data.filter_fn("Scenario_april_001") is True
    assert real_data.filter_fn("Scenario_april_002") is False
    assert real_data.filter_fn("Scenario_may_002") is True
    assert real_data.was_reset is True
