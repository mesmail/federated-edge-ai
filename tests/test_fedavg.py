import numpy as np
import pytest

from fedge.fl.fedavg import (FedAvgClient, deserialize_weights, fedavg, load_checkpoint, parse_update,
                             run_fedavg, serialize_weights)
from fedge.models.autoencoder import AETrainer, count_params, reconstruction_error


def test_fedavg_weighted_mean():
    a = [np.ones((2, 2)), np.zeros(2)]
    b = [3 * np.ones((2, 2)), np.ones(2)]
    out = fedavg([(a, 1), (b, 3)])
    np.testing.assert_allclose(out[0], 2.5)
    np.testing.assert_allclose(out[1], 0.75)


def test_fedavg_rejects_empty_and_zero_weights():
    with pytest.raises(ValueError):
        fedavg([])
    with pytest.raises(ValueError):
        fedavg([([np.zeros(1)], 0)])


def test_wire_roundtrip_and_size():
    w = [np.random.rand(3, 4).astype(np.float32), np.random.rand(4).astype(np.float32)]
    buf = serialize_weights(w)
    assert len(buf) == 4 * 16
    for x, y in zip(w, deserialize_weights(buf, w)):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError):
        deserialize_weights(buf[:-4], w)


@pytest.fixture(scope="module")
def trainer(small_data):
    return AETrainer(small_data.input_dim, 16, 4, 1e-3, 64, seed=0)


def test_optimizer_reset_keeps_learning_rate_and_training_reduces_loss(trainer, small_data):
    X = small_data.clients[0].train.X
    w, _ = trainer.train(trainer.initial_weights, X, 3)
    assert reconstruction_error(w, X).mean() < reconstruction_error(trainer.initial_weights, X).mean()
    lr = [v for v in trainer.model.optimizer.variables if "learning_rate" in v.name][0]
    assert float(lr.numpy()) == pytest.approx(1e-3)


def test_client_update_payload(trainer, small_data):
    c = FedAvgClient(small_data.clients[0], trainer)
    init = trainer.initial_weights
    payload = c.fit(serialize_weights(init), init, 1)
    assert len(payload) == 4 * count_params(init) + 8
    w, n, loss = parse_update(payload, init)
    assert n == small_data.clients[0].n_train and np.isfinite(loss)


def test_run_fedavg_comm_accounting_and_checkpoints(trainer, small_data, tmp_path):
    clients = [FedAvgClient(c, trainer) for c in small_data.clients]
    init = trainer.initial_weights
    res = run_fedavg(clients, init, rounds=3, local_epochs=1, client_fraction=2 / 3,
                     rng=np.random.default_rng(0), checkpoint_dir=tmp_path, checkpoint_every=2)
    P = 4 * count_params(init)
    assert all(len(h.participants) == 2 for h in res.history)
    assert res.downlink_bytes == 3 * 2 * P
    assert res.uplink_bytes == 3 * 2 * (P + 8)
    assert (tmp_path / "global_round_002.npz").exists() and (tmp_path / "global_round_003.npz").exists()
    w, r = load_checkpoint(tmp_path / "global_round_003.npz")
    assert r == 3
    for a, b in zip(w, res.weights):
        np.testing.assert_array_equal(a, b)


def test_client_never_exposes_raw_data_in_payload(trainer, small_data):
    """The uplink payload length is fixed by the model size, independent of local data volume."""
    init = trainer.initial_weights
    p0 = FedAvgClient(small_data.clients[0], trainer).fit(serialize_weights(init), init, 1)
    p1 = FedAvgClient(small_data.clients[1], trainer).fit(serialize_weights(init), init, 1)
    assert len(p0) == len(p1)
