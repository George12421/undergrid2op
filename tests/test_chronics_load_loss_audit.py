from __future__ import annotations

import numpy as np

from tools.audit_chronics_load_loss_v3 import paired_load_loss


class FakeObs:
    def __init__(self, load_p, load_bus):
        self.load_p = np.asarray(load_p, dtype=float)
        self.load_bus = np.asarray(load_bus, dtype=int)


def test_disconnected_load_uses_paired_control_demand_not_terminal_zero():
    control = FakeObs([110.0, 210.0, -5.0], [1, 1, 1])
    fault = FakeObs([0.0, 180.0, -5.0], [-1, 1, 1])
    result = paired_load_loss(control, fault, {0: 1.0})

    assert result["paired_disconnected_load_count"] == 1
    assert np.isclose(result["paired_total_load_loss_mw"], 140.0)
    assert np.isclose(result["paired_total_load_loss_fraction"], 140.0 / 320.0)
    assert np.isclose(result["paired_critical_load_loss_mw"], 110.0)
    assert np.isclose(result["paired_critical_load_loss_fraction"], 1.0)


def test_load_disconnected_in_both_branches_is_not_attributed_to_fault():
    control = FakeObs([0.0, 100.0], [-1, 1])
    fault = FakeObs([0.0, 100.0], [-1, 1])
    result = paired_load_loss(control, fault, {0: 1.0})
    assert result["paired_disconnected_load_count"] == 0
    assert np.isclose(result["paired_total_load_loss_mw"], 0.0)


def test_connected_load_power_reduction_is_detected():
    control = FakeObs([100.0, 200.0], [1, 1])
    fault = FakeObs([90.0, 150.0], [1, 1])
    result = paired_load_loss(control, fault, {1: 2.0})
    assert result["paired_disconnected_load_count"] == 0
    assert np.isclose(result["paired_total_load_loss_mw"], 60.0)
    assert np.isclose(result["paired_critical_load_loss_fraction"], 100.0 / 400.0)
