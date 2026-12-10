import numpy as np

from fedge.config import DataConfig
from fedge.data.dataset import build_federated_data, impute_ffill, make_windows


def test_impute_ffill():
    x = np.array([[np.nan, 1], [2, np.nan], [np.nan, np.nan], [4, 5]], np.float32)
    y = impute_ffill(x)
    np.testing.assert_array_equal(y, [[2, 1], [2, 1], [2, 1], [4, 5]])


def test_make_windows_bounds_and_labels():
    v = np.arange(20, dtype=np.float32).reshape(10, 2)
    lab = np.zeros(10, np.int8)
    lab[6] = 1
    X, y, end = make_windows(v, lab, 2, 9, window=3, stride=1)
    assert X.shape == (5, 3, 2) and end.tolist() == [4, 5, 6, 7, 8]
    assert y.tolist() == [0, 0, 1, 1, 1]
    np.testing.assert_array_equal(X[0, :, 0], [4, 6, 8])


def test_splits_are_chronological_and_disjoint(small_data):
    a, b, T = small_data.boundaries
    w = small_data.window
    for c in small_data.clients:
        assert c.train.end_idx.max() < a
        assert c.val.end_idx.min() >= a + w - 1 and c.val.end_idx.max() < b
        assert c.test.end_idx.min() >= b + w - 1


def test_anomalies_only_in_test_by_default(small_data):
    for c in small_data.clients:
        assert c.train.y.sum() == 0 and c.val.y.sum() == 0
    assert sum(c.test.y.sum() for c in small_data.clients) > 0


def test_per_client_standardisation_uses_own_train_stats(small_data):
    for c in small_data.clients:
        X = c.train.X.reshape(len(c.train.X), small_data.window, -1).reshape(-1, small_data.n_channels)
        np.testing.assert_allclose(X.mean(0), 0, atol=1e-3)
    means = np.stack([c.mean for c in small_data.clients])
    assert np.ptp(means[:, 3]) > 0  # buildings differ in power (non-IID)


def test_iid_partition_mixes_buildings():
    d = build_federated_data(DataConfig(n_clients=3, days_per_client=7, partition="iid"), seed=0)
    for c in d.clients:
        assert len(np.unique(c.train.building)) == 3
    sizes = [c.n_train for c in d.clients]
    assert max(sizes) - min(sizes) <= 1


def test_same_seed_same_data():
    cfg = DataConfig(n_clients=2, days_per_client=4)
    a, b = build_federated_data(cfg, 5), build_federated_data(cfg, 5)
    np.testing.assert_array_equal(a.clients[1].test.X, b.clients[1].test.X)
    c = build_federated_data(cfg, 6)
    assert not np.array_equal(a.clients[1].test.X, c.clients[1].test.X)


def test_iid_building_scaling_standardises_each_building():
    d = build_federated_data(DataConfig(n_clients=3, days_per_client=7, partition="iid"), seed=0)
    X = np.concatenate([c.train.X for c in d.clients]).reshape(-1, d.window, d.n_channels)
    b = np.concatenate([c.train.building for c in d.clients])
    for k in range(3):
        m = X[b == k].reshape(-1, d.n_channels).mean(0)
        np.testing.assert_allclose(m, 0, atol=0.05)  # each building ~zero-mean (window overlap -> approx)
    assert np.all(d.clients[0].std == 1)
