import json
from pathlib import Path

import numpy as np
import torch

from causal36 import gnn_data_v2
from causal36.chronics_split import expand_month_stratified_test_split
from causal36.gnn_train_v2 import _censored_regression_loss


def test_candidate_would_island_counts_terminal_line_as_exact(monkeypatch):
    monkeypatch.setattr(
        gnn_data_v2,
        "build_tree",
        lambda *args, **kwargs: ([{
            "failures": [3],
            "termination": "candidate_would_island",
            "terminal_candidate_line": 12,
        }], False),
    )
    label = gnn_data_v2._cascade_label(
        object(), object(), 3, max_depth=8, max_leaves=100, overload_threshold=1.0
    )
    assert label["y_failures_pre_terminal"] == 0
    assert label["y_failures"] == 1
    assert label["y_reg_valid"] == 1
    assert label["y_reg_censored"] == 0
    assert label["terminal_trigger_lines"] == [12]
    assert label["y_class"] == 2


def test_next_nonconvergence_counts_attempted_trip(monkeypatch):
    monkeypatch.setattr(
        gnn_data_v2,
        "build_tree",
        lambda *args, **kwargs: ([{
            "failures": [3, 14],
            "termination": "next_AC_nonconvergence",
            "terminal_candidate_line": 23,
        }], False),
    )
    label = gnn_data_v2._cascade_label(
        object(), object(), 3, max_depth=8, max_leaves=100, overload_threshold=1.0
    )
    assert label["y_failures_pre_terminal"] == 1
    assert label["y_failures"] == 2
    assert label["y_reg_valid"] == 1
    assert label["terminal_trigger_lines"] == [23]


def test_max_depth_remains_right_censored(monkeypatch):
    monkeypatch.setattr(
        gnn_data_v2,
        "build_tree",
        lambda *args, **kwargs: ([{
            "failures": [3, 14, 23],
            "termination": "max_depth",
            "terminal_candidate_line": None,
        }], False),
    )
    label = gnn_data_v2._cascade_label(
        object(), object(), 3, max_depth=3, max_leaves=100, overload_threshold=1.0
    )
    assert label["y_failures"] == 2
    assert label["y_reg_valid"] == 0
    assert label["y_reg_censored"] == 1


def test_right_censored_regression_loss_is_one_sided():
    target = torch.tensor([1.0, 1.0])
    exact = torch.tensor([True, False])
    censored = torch.tensor([False, True])

    # Exact row is penalized; censored row predicted above its lower bound is not.
    loss_above, n_exact, n_censored = _censored_regression_loss(
        torch.tensor([0.5, 2.0], requires_grad=True), target, exact, censored
    )
    assert n_exact == 1 and n_censored == 1
    assert torch.isclose(loss_above, torch.tensor(0.0625))

    # A prediction below the censored lower bound receives an additional penalty.
    loss_below, _, _ = _censored_regression_loss(
        torch.tensor([0.5, 0.5], requires_grad=True), target, exact, censored
    )
    assert loss_below > loss_above


def test_expand_split_preserves_old_test_ids_and_disjointness(tmp_path: Path):
    source = tmp_path / "chronics_split.json"
    payload = {
        "schema_version": 1,
        "strategy": "month_stratified_random_by_chronics_id",
        "seed": 2026,
        "train_ids": [
            "Scenario_january_000", "Scenario_january_001", "Scenario_january_002",
            "Scenario_january_003", "Scenario_february_000", "Scenario_february_001",
            "Scenario_february_002", "Scenario_february_003",
        ],
        "test_ids": ["Scenario_january_004", "Scenario_february_004"],
    }
    source.write_text(json.dumps(payload), encoding="utf-8")
    out = tmp_path / "expanded.json"
    expanded = expand_month_stratified_test_split(
        source, out, additional_test_per_group=1, seed=2027
    )
    assert set(payload["test_ids"]).issubset(set(expanded["test_ids"]))
    assert not (set(expanded["train_ids"]) & set(expanded["test_ids"]))
    assert expanded["n_train"] == 6
    assert expanded["n_test"] == 4
    assert expanded["n_test_added"] == 2
    assert out.is_file()
