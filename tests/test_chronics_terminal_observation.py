from __future__ import annotations

from unittest.mock import patch

import numpy as np

from causal36 import gnn_data_v3


class FakeObs:
    def __init__(self, line_status, step):
        self.line_status = np.asarray(line_status, dtype=bool)
        self.current_step = int(step)


class FakeBranch:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def step(self, action):
        result = self.responses[self.calls]
        self.calls += 1
        return result

    def action_space(self):
        return object()

    def close(self):
        pass


class FakeEnv:
    def __init__(self, branch):
        self.branch = branch

    def copy(self):
        return self.branch


def _risk_result():
    return {
        "cfcrs_score": 0.0,
        "total_load_loss_fraction": 0.0,
        "critical_load_loss_fraction": 0.0,
        "total_load_loss_mw": 0.0,
        "critical_load_loss_mw": 0.0,
        "n_islands": 1,
        "indicator_classes": np.asarray([0, 0, 0], dtype=np.int8),
        "indicator_class_valid": np.asarray([1, 1, 1], dtype=np.uint8),
        "critical_load_details": [],
    }


def _patch_helpers(captured):
    def fake_risk(env, terminal_obs, reference_obs, failed_ids, trip_events,
                  critical_weights, *, termination, total_load_emergency_threshold):
        captured["terminal_obs"] = terminal_obs
        captured["failed_ids"] = sorted(int(x) for x in failed_ids)
        captured["trip_events"] = int(trip_events)
        return _risk_result()

    return (
        patch.object(gnn_data_v3, "action_disconnect", return_value=object()),
        patch.object(gnn_data_v3, "_max_episode_duration", return_value=100),
        patch.object(gnn_data_v3, "_is_early_terminal", side_effect=lambda done, step, duration: bool(done and step < duration - 1)),
        patch.object(gnn_data_v3, "evaluate_risk_path", side_effect=fake_risk),
    )


def test_initial_game_over_does_not_count_terminal_all_false_as_58_trips():
    n = 59
    reference = FakeObs(np.ones(n, dtype=bool), step=0)
    terminal_dummy = FakeObs(np.zeros(n, dtype=bool), step=1)
    branch = FakeBranch([(terminal_dummy, 0.0, True, {})])
    captured = {}
    patches = _patch_helpers(captured)
    with patches[0], patches[1], patches[2], patches[3]:
        result = gnn_data_v3._chronics_v3_label(
            FakeEnv(branch), reference, 7, {0: 1.0}, horizon=10
        )

    assert result["chronics_early_game_over"] == 1
    assert result["chronics_censored"] == 1
    assert result["chronics_steps_observed"] == 0
    assert result["chronics_trip_events"] == 0
    assert result["y_targets"][0] == 0
    assert captured["terminal_obs"] is reference
    assert captured["failed_ids"] == [7]


def test_game_over_during_horizon_keeps_last_valid_observation_and_lower_bound():
    n = 59
    reference = FakeObs(np.ones(n, dtype=bool), step=0)
    after_initial_fault = np.ones(n, dtype=bool)
    after_initial_fault[7] = False
    initial_obs = FakeObs(after_initial_fault, step=1)
    valid_after_first_step = FakeObs(after_initial_fault, step=2)
    terminal_dummy = FakeObs(np.zeros(n, dtype=bool), step=3)
    branch = FakeBranch([
        (initial_obs, 0.0, False, {}),
        (valid_after_first_step, 0.0, False, {}),
        (terminal_dummy, 0.0, True, {}),
    ])
    captured = {}
    patches = _patch_helpers(captured)
    with patches[0], patches[1], patches[2], patches[3]:
        result = gnn_data_v3._chronics_v3_label(
            FakeEnv(branch), reference, 7, {0: 1.0}, horizon=10
        )

    assert result["chronics_early_game_over"] == 1
    assert result["chronics_censored"] == 1
    assert result["chronics_steps_observed"] == 1
    assert result["chronics_trip_events"] == 0
    assert result["y_targets"][0] == 0
    assert captured["terminal_obs"] is valid_after_first_step
    assert captured["failed_ids"] == [7]


def test_valid_observed_trip_is_counted():
    n = 59
    reference = FakeObs(np.ones(n, dtype=bool), step=0)
    after_initial_fault = np.ones(n, dtype=bool)
    after_initial_fault[7] = False
    initial_obs = FakeObs(after_initial_fault, step=1)
    after_real_trip = after_initial_fault.copy()
    after_real_trip[12] = False
    next_obs = FakeObs(after_real_trip, step=2)
    branch = FakeBranch([
        (initial_obs, 0.0, False, {}),
        (next_obs, 0.0, False, {}),
    ])
    captured = {}
    patches = _patch_helpers(captured)
    with patches[0], patches[1], patches[2], patches[3]:
        result = gnn_data_v3._chronics_v3_label(
            FakeEnv(branch), reference, 7, {0: 1.0}, horizon=1
        )

    assert result["chronics_horizon_complete"] == 1
    assert result["chronics_trip_events"] == 1
    assert result["y_targets"][0] == 1
    assert captured["terminal_obs"] is next_obs
    assert captured["failed_ids"] == [7, 12]
