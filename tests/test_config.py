import pytest

from fedge.config import ExperimentConfig, from_dict, load_config


def test_defaults_valid():
    cfg = ExperimentConfig()
    assert cfg.data.window == 12 and cfg.federated.rounds > 0


def test_unknown_keys_rejected():
    with pytest.raises(ValueError):
        from_dict({"data": {"n_client": 3}})
    with pytest.raises(ValueError):
        from_dict({"bogus": 1})


@pytest.mark.parametrize("bad", [{"data": {"split": [0.5, 0.5, 0.5]}}, {"data": {"partition": "x"}},
                                 {"federated": {"client_fraction": 0}}, {"methods": ["svm"]}])
def test_invalid_values_rejected(bad):
    with pytest.raises(ValueError):
        from_dict(bad)


def test_replace_and_roundtrip():
    cfg = ExperimentConfig().replace(data={"n_clients": 5}, name="x")
    assert cfg.data.n_clients == 5 and cfg.name == "x"
    assert from_dict(cfg.to_dict()) == cfg


def test_repo_configs_load():
    import glob
    paths = glob.glob("configs/*.yaml")
    assert paths
    for p in paths:
        load_config(p)
