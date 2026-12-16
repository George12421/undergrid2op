import numpy as np

from causal36.critical_loads_v3 import compute_bus_load_ranking


def test_compute_bus_load_ranking_aggregates_positive_load_by_substation():
    # Loads 0 and 1 share substation 0; load 2 is at substation 1;
    # load 3 is a negative external injection and must not reduce demand.
    load_to_subid = np.asarray([0, 0, 1, 2])
    load_p_samples = np.asarray([
        [30.0, 20.0, 40.0, -10.0],
        [20.0, 30.0, 50.0, -10.0],
    ])
    ranking = compute_bus_load_ranking(
        load_to_subid, load_p_samples, 3, ["A", "B", "C"]
    )
    assert ranking[0]["substation_id_zero_based"] == 0
    assert np.isclose(ranking[0]["mean_share_of_total_load_pct"], (50 / 90 + 50 / 100) / 2 * 100)
    assert ranking[1]["substation_id_zero_based"] == 1
    assert np.isclose(ranking[1]["mean_share_of_total_load_pct"], (40 / 90 + 50 / 100) / 2 * 100)
    assert ranking[2]["mean_share_of_total_load_pct"] == 0.0
    assert ranking[0]["load_ids"] == [0, 1]


def test_compute_bus_load_ranking_rejects_bad_shape():
    try:
        compute_bus_load_ranking(np.asarray([0, 1]), np.ones((3, 3)), 2)
    except ValueError as exc:
        assert "shape" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_cascade_features_use_condition_specific_baseline_observation():
    from causal36.gnn_data_v3 import _feature_observation_for_condition

    raw = object()
    controlled_obs = object()
    baseline = type("Baseline", (), {"current_obs": controlled_obs})()
    assert _feature_observation_for_condition("cascade", raw, {2: baseline}, 2) is controlled_obs
    assert _feature_observation_for_condition("chronics", raw, {}, -1) is raw
