import numpy as np
import pytest

import conditional_gittins as policy


def test_bucket_boundaries():
    assert policy.pilot_prior(0.199) == (0.2, 0.01)
    assert policy.pilot_prior(0.20) == (0.4, 0.02)
    assert policy.pilot_prior(0.50) == (0.6, 0.02)
    assert policy.pilot_prior(0.675) == (0.75, 0.01)


def test_dp_surcharge_break_even_and_floor():
    gain = 0.15 / np.sqrt(2 * np.pi)  # sqrt(0.02 + 0.25 / 100) = 0.15
    delta = policy._dp_surcharge(100, 0.02, 1)
    assert (1e-4 + delta) * 100 == pytest.approx(gain)
    assert policy._dp_surcharge(1000, 0.02, 1) == 0.0


def test_zero_shift_keeps_raw_roots_without_empirical_scaling():
    prices = np.array([300., 200., 200.])
    original, ids, scale = policy._index_table(6, 0.01, prices, "conditional")
    shifted, new_ids, new_scale = policy._index_table(6, 0.01, prices, "dp_shift")
    np.testing.assert_array_equal(new_ids, ids)
    np.testing.assert_array_equal(shifted, original)
    assert scale < 1.0 and new_scale == 1.0


def test_unknown_index_rule():
    with pytest.raises(ValueError, match="index_rule"):
        policy.conditional_trace([[0]], [1], pilot_batch=1, budget=1, index_rule="typo")


@pytest.mark.parametrize("index_rule", ["conditional", "dp_shift"])
@pytest.mark.parametrize("value,size", [(0, 1), (0.25, 4)])
def test_first_batch_and_price_limit(monkeypatch, value, size, index_rule):
    def roots(**kwargs):
        if index_rule == "dp_shift":
            variance = 0.01 if value == 0 else 0.02
            # The mean price is over all 17 arms, including the unseen arm.
            shift = np.sqrt((variance + 0.25 / 6) / (2 * np.pi)) / 6 - 1e-4 * 18 / 17
            expected = (np.array([1, 2]) * 1e-4 + shift).astype(np.float32)
            np.testing.assert_array_equal(kwargs["costs_per_arm"], expected)
            assert kwargs["cost_scaling_factor"] == 1.0
        else:
            np.testing.assert_array_equal(kwargs["costs_per_arm"], [1, 2])
            assert kwargs["cost_scaling_factor"] == 1e-4
        assert kwargs["batch_size"] == 1
        table = np.zeros((2, 7))
        table[:, 0] = -5
        return table

    monkeypatch.setattr(policy, "compute_finite_population_batch_roots_lookup_table", roots)
    data = np.zeros((17, 6))
    data[:16] = value
    prices = np.ones(17)
    prices[-1] = 2
    args = dict(pilot_batch=2, pilot_arms=np.arange(16), index_rule=index_rule)
    trace = policy.conditional_trace(data, prices, budget=32 + 2 * size, **args)
    assert len(trace) == 17
    assert trace[15].cost == 32
    assert trace[16].cost == 32 + 2 * size
    assert all(step.recommendation is None for step in trace[:15])
    assert trace[16].arm == 16 and len(trace[16].columns) == size
    assert policy.conditional_trace(data, prices, budget=31 + 2 * size, **args) == trace[:16]
    with pytest.raises(ValueError, match="pilot"):
        policy.conditional_trace(data, prices, budget=31, **args)


@pytest.mark.parametrize("index_rule", ["conditional", "dp_shift"])
def test_complete_rows_and_replay(index_rule):
    data = np.array([[0, 0, 1], [1, 1, 1], [0, 1, 1]])
    args = dict(pilot_batch=1, budget=12, seed=17)
    trace = policy.conditional_trace(data, [1, 2, 1], index_rule=index_rule, **args)
    if index_rule == "conditional":
        assert trace == policy.conditional_trace(data, [1, 2, 1], **args)
    assert trace == policy.conditional_trace(data, [1, 2, 1], index_rule=index_rule, **args)
    assert trace[-1].cost == 12
    assert trace[-1].recommendation == 1
    for i in range(3):
        assert sorted(q for step in trace if step.arm == i for q in step.columns) == [0, 1, 2]


def test_unseen_values_do_not_change_pilot_recommendation():
    data = np.array([[0, np.nan], [1, np.nan]])
    trace = policy.conditional_trace(data, [1, 1], pilot_batch=1, budget=2,
                                     item_order=[[0, 1], [0, 1]])
    assert trace[-1].recommendation == 1
