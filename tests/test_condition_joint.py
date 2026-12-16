from __future__ import annotations

import json
from pathlib import Path

from causal36.conditions_v3 import summarize_joint_feasibility
from causal36.gnn_data_v3 import _read_condition_matrix


def test_joint_feasibility_selects_paired_subset(tmp_path: Path):
    load_factors = [0.8, 1.0, 1.2]
    renewable_shares = [0.10, 0.15, 0.20]
    conditions = [(lf, rs) for lf in load_factors for rs in renewable_shares]
    records = []
    for index in range(4):
        status = {pair: True for pair in conditions}
        if index >= 1:
            status[(1.2, 0.20)] = False
        if index == 3:
            status[(1.0, 0.20)] = False
        records.append({"chronics_id": f"c{index}", "feasible": status})

    result = summarize_joint_feasibility(
        conditions, records, load_factors, renewable_shares, 0.70
    )
    assert result["all_requested_conditions"]["feasible"] == 1
    assert result["all_requested_conditions"]["ratio"] == 0.25
    assert result["recommended_paired_renewable_shares"] == [0.10, 0.15]
    assert len(result["recommended_paired_condition_matrix"]) == 6

    report = {
        "common_feasible_renewable_shares": [0.10, 0.15, 0.20],
        "joint_feasibility": result,
    }
    path = tmp_path / "condition_feasibility_v3.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    selected, _ = _read_condition_matrix(path, load_factors, renewable_shares)
    assert len(selected) == 6
    assert {row[2] for row in selected} == {0.10, 0.15}


def test_joint_feasibility_does_not_fall_back_to_marginal_cells(tmp_path: Path):
    report = {
        "common_feasible_renewable_shares": [0.10, 0.15, 0.20],
        "joint_feasibility": {"recommended_paired_renewable_shares": []},
    }
    path = tmp_path / "condition_feasibility_v3.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    try:
        _read_condition_matrix(path, [0.8, 1.0, 1.2], [0.10, 0.15, 0.20])
    except ValueError as exc:
        assert "joint feasibility" in str(exc)
    else:
        raise AssertionError("Expected a hard failure when no joint matrix passes")
