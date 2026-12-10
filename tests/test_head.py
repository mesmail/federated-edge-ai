import numpy as np

from fedge.models.autoencoder import AETrainer, reconstruction_error
from fedge.models.head import finetune_head, frozen_features, head_param_count


def test_head_finetune_changes_only_last_layer_and_reduces_error(small_data):
    tr = AETrainer(small_data.input_dim, 16, 4, 1e-3, 64, seed=0)
    w0 = tr.initial_weights
    X = small_data.clients[1].train.X
    w1 = finetune_head(w0, X, epochs=3, lr=1e-2, seed=0)
    for a, b in zip(w0[:-2], w1[:-2]):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(w0[-2], w1[-2])
    assert reconstruction_error(w1, X).mean() < reconstruction_error(w0, X).mean()
    assert head_param_count(w0) == 16 * small_data.input_dim + small_data.input_dim


def test_frozen_features_shape(small_data):
    tr = AETrainer(small_data.input_dim, 16, 4, 1e-3, 64, seed=0)
    H = frozen_features(tr.initial_weights, small_data.clients[0].val.X[:5])
    assert H.shape == (5, 16) and (H >= 0).all()


def test_head_finetune_deterministic(small_data):
    tr = AETrainer(small_data.input_dim, 16, 4, 1e-3, 64, seed=0)
    X = small_data.clients[0].train.X
    a = finetune_head(tr.initial_weights, X, 2, seed=3)
    b = finetune_head(tr.initial_weights, X, 2, seed=3)
    np.testing.assert_array_equal(a[-2], b[-2])
