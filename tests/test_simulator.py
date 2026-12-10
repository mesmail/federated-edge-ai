import numpy as np

from fedge.data.simulator import CHANNELS, sample_profile, simulate_building


def test_deterministic_given_seed():
    a = simulate_building(0, 3, 10, 1.0, np.random.default_rng(7), [((200, 400), 2.0)])
    b = simulate_building(0, 3, 10, 1.0, np.random.default_rng(7), [((200, 400), 2.0)])
    np.testing.assert_array_equal(np.nan_to_num(a.values), np.nan_to_num(b.values))
    assert [e.start for e in a.events] == [e.start for e in b.events]


def test_shapes_and_physical_ranges():
    s = simulate_building(1, 5, 10, 1.0, np.random.default_rng(0), [], missing_rate=0.0)
    assert s.values.shape == (5 * 144, len(CHANNELS)) and s.synthetic
    temp, hum, co2, power, occ = s.values.T
    assert 10 < np.median(temp) < 40
    assert np.all((hum >= 10) & (hum <= 105))
    assert co2.min() > 350
    assert power.min() >= 0 and occ.min() >= 0
    assert s.labels.sum() == 0  # no anomaly segments requested


def test_anomalies_only_in_requested_segment():
    s = simulate_building(2, 10, 10, 1.0, np.random.default_rng(3), [((1000, 1440), 3.0)])
    assert s.events, "expected some events at 3/day"
    for e in s.events:
        assert 1000 <= e.start and e.end <= 1440
    assert s.labels[:1000].sum() == 0


def test_missing_rate_applied_to_sensor_channels_only():
    s = simulate_building(0, 5, 10, 1.0, np.random.default_rng(1), [], missing_rate=0.05)
    rate = np.isnan(s.values[:, :4]).mean()
    assert 0.03 < rate < 0.07
    assert not np.isnan(s.values[:, 4]).any()


def test_heterogeneity_zero_gives_identical_profiles():
    p = [sample_profile(k, 0.0, np.random.default_rng(k)) for k in range(4)]
    assert len({(x.building_type, x.capacity, x.setpoint_c) for x in p}) == 1
    q = [sample_profile(k, 1.0, np.random.default_rng(k)) for k in range(4)]
    assert len({x.building_type for x in q}) == 4


def test_ventilation_failure_raises_co2():
    rng_args = dict(days=4, step_minutes=10, heterogeneity=0.0, missing_rate=0.0)
    # find a seed whose plan contains a ventilation failure
    for seed in range(50):
        s = simulate_building(0, rng=np.random.default_rng(seed), anomaly_segments=[((0, 576), 4.0)], **rng_args)
        ev = [e for e in s.events if e.kind == "ventilation_failure"]
        if ev:
            base = simulate_building(0, rng=np.random.default_rng(seed), anomaly_segments=[], **rng_args)
            e = ev[0]
            # Different RNG consumption -> compare against occupancy-matched expectation loosely:
            assert np.nanmax(s.values[e.start:e.end, 2]) > np.nanpercentile(base.values[:, 2], 90)
            return
    raise AssertionError("no ventilation failure sampled")
