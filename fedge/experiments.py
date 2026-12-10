"""Experiment runner: local vs. centralized vs. FedAvg autoencoder vs. Isolation Forest.

Usage::

    python -m fedge.experiments --config configs/e1_main.yaml
    python -m fedge.experiments --config configs/e1_main.yaml --seeds 0 1 --name smoke

Every run writes ``runs.csv`` (one row per seed x method), ``summary.csv`` /
``summary.md`` (mean and std across seeds), the resolved ``config.yaml`` and
``environment.json`` (software versions) to ``<output_dir>/<name>/``.

Fairness rules applied to all autoencoder methods within a seed:
identical data, identical initial weights, identical architecture and
optimizer, and the same number of passes over each client's data
(``rounds * local_epochs`` epochs for local and centralized training).
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

from fedge.config import ExperimentConfig, load_config
from fedge.data.dataset import ClientData, FederatedData, build_federated_data
from fedge.eval.metrics import binary_metrics, event_detection, safe_auc, threshold_from_validation
from fedge.fl.fedavg import FedAvgClient, run_fedavg, serialize_weights
from fedge.logging_utils import get_logger, log_event, setup_logging
from fedge.models.autoencoder import AETrainer, Weights, count_params, reconstruction_error
from fedge.models.head import finetune_head, head_param_count
from fedge.models.iforest import (BYTES_PER_NODE_ESTIMATE, fit_iforest, iforest_node_count,
                                  iforest_score)

log = get_logger(__name__)
ScoreFn = Callable[[ClientData, np.ndarray], np.ndarray]


def evaluate(data: FederatedData, cfg: ExperimentConfig, score: ScoreFn) -> dict[str, float]:
    """Calibrate a local threshold per client on validation data and evaluate on test data."""
    ys, preds, blds, ends, aucs, f1s = [], [], [], [], [], []
    for c in data.clients:
        thr = threshold_from_validation(score(c, c.val.X), cfg.eval.threshold_quantile)
        s_test = score(c, c.test.X)
        p = s_test > thr
        ys.append(c.test.y)
        preds.append(p)
        blds.append(c.test.building)
        ends.append(c.test.end_idx)
        aucs.append(safe_auc(c.test.y, s_test))
        f1s.append(binary_metrics(c.test.y, p)["f1"])
    y, pred = np.concatenate(ys), np.concatenate(preds)
    out = binary_metrics(y, pred)
    out["auc_macro"] = float(np.nanmean(aucs)) if not np.all(np.isnan(aucs)) else float("nan")
    out["f1_macro"] = float(np.mean(f1s))
    out.update(event_detection(data.buildings, np.concatenate(blds), np.concatenate(ends), pred,
                               data.window, cfg.data.step_minutes, test_start=data.boundaries[1]))
    return out


def _host_latency_ms(fn: Callable[[np.ndarray], object], x: np.ndarray, reps: int = 300) -> float:
    """Median single-window scoring time on the HOST CPU (not an MCU measurement)."""
    for _ in range(10):
        fn(x)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(x)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1e3)


def _ae_model_fields(w: Weights) -> dict[str, float]:
    n = count_params(w)
    return {"model_params": n, "model_bytes_fp32": 4 * n}


def run_seed(cfg: ExperimentConfig, seed: int, run_dir: Path) -> list[dict]:
    data = build_federated_data(cfg.data, seed)
    m = cfg.model
    trainer = AETrainer(data.input_dim, m.hidden, m.latent, m.learning_rate, m.batch_size, seed)
    init = trainer.initial_weights
    total_epochs = cfg.federated.rounds * cfg.federated.local_epochs
    x1 = data.clients[0].test.X[:1]
    rows = []

    def record(method: str, metrics: dict, **extra) -> None:
        row = {"seed": seed, "method": method, **metrics, **extra}
        rows.append(row)
        log_event(log, "method_done", seed=seed, method=method, f1=round(row["f1"], 4),
                  auc=round(row["auc_macro"], 4), train_time_s=round(row["train_time_s"], 1))

    for method in cfg.methods:
        t0 = time.perf_counter()
        if method == "local":
            local_w = {}
            for c in data.clients:
                local_w[c.client_id], _ = trainer.train(init, c.train.X, total_epochs)
            tt = time.perf_counter() - t0
            met = evaluate(data, cfg, lambda c, X: reconstruction_error(local_w[c.client_id], X))
            record(method, met, train_time_s=tt, comm_total_bytes=0, comm_uplink_bytes=0,
                   comm_downlink_bytes=0, host_infer_ms=_host_latency_ms(
                       lambda x: reconstruction_error(init, x), x1), **_ae_model_fields(init))

        elif method == "centralized":
            X = np.concatenate([c.train.X for c in data.clients])
            w, _ = trainer.train(init, X, total_epochs)
            tt = time.perf_counter() - t0
            met = evaluate(data, cfg, lambda c, X_: reconstruction_error(w, X_))
            # One-time upload of each client's raw training stream (FP32), an estimate.
            raw = sum((c.n_train + data.window - 1) * data.n_channels * 4 for c in data.clients)
            record(method, met, train_time_s=tt, comm_total_bytes=raw, comm_uplink_bytes=raw,
                   comm_downlink_bytes=0, host_infer_ms=_host_latency_ms(
                       lambda x: reconstruction_error(w, x), x1), **_ae_model_fields(w))

        elif method == "fedavg":
            clients = [FedAvgClient(c, trainer) for c in data.clients]
            ckpt = run_dir / "checkpoints" / f"seed{seed}"
            res = run_fedavg(clients, init, cfg.federated.rounds, cfg.federated.local_epochs,
                             cfg.federated.client_fraction, np.random.default_rng(seed + 10_000),
                             checkpoint_dir=ckpt, checkpoint_every=cfg.federated.checkpoint_every)
            tt = time.perf_counter() - t0
            met = evaluate(data, cfg, lambda c, X: reconstruction_error(res.weights, X))
            hist = [{"round": h.round, "mean_client_loss": h.mean_client_loss,
                     "cum_bytes": sum(x.downlink_bytes + x.uplink_bytes for x in res.history[:i + 1])}
                    for i, h in enumerate(res.history)]
            (run_dir / f"fedavg_history_seed{seed}.json").write_text(json.dumps(hist, indent=1))
            record(method, met, train_time_s=tt, comm_total_bytes=res.total_bytes,
                   comm_uplink_bytes=res.uplink_bytes, comm_downlink_bytes=res.downlink_bytes,
                   payload_bytes_per_model=len(serialize_weights(res.weights)),
                   host_infer_ms=_host_latency_ms(lambda x: reconstruction_error(res.weights, x), x1),
                   **_ae_model_fields(res.weights))

        elif method == "fedavg_head_ft":
            # FedAvg global model, then each node fine-tunes ONLY its output layer locally.
            # The personalised head is not uploaded: communication equals plain FedAvg.
            clients = [FedAvgClient(c, trainer) for c in data.clients]
            res = run_fedavg(clients, init, cfg.federated.rounds, cfg.federated.local_epochs,
                             cfg.federated.client_fraction, np.random.default_rng(seed + 10_000))
            t1 = time.perf_counter()
            pers = {c.client_id: finetune_head(res.weights, c.train.X, cfg.federated.head_ft_epochs,
                                               m.learning_rate, m.batch_size, seed + c.client_id)
                    for c in data.clients}
            ft_time = time.perf_counter() - t1
            tt = time.perf_counter() - t0
            met = evaluate(data, cfg, lambda c, X: reconstruction_error(pers[c.client_id], X))
            record(method, met, train_time_s=tt, head_ft_time_s=ft_time,
                   head_params=head_param_count(res.weights), comm_total_bytes=res.total_bytes,
                   comm_uplink_bytes=res.uplink_bytes, comm_downlink_bytes=res.downlink_bytes,
                   host_infer_ms=_host_latency_ms(lambda x: reconstruction_error(res.weights, x), x1),
                   **_ae_model_fields(res.weights))

        elif method == "iforest_local":
            models = {c.client_id: fit_iforest(c.train.X, cfg.eval.if_n_estimators, seed)
                      for c in data.clients}
            tt = time.perf_counter() - t0
            met = evaluate(data, cfg, lambda c, X: iforest_score(models[c.client_id], X))
            nodes = float(np.mean([iforest_node_count(mo) for mo in models.values()]))
            record(method, met, train_time_s=tt, comm_total_bytes=0, comm_uplink_bytes=0,
                   comm_downlink_bytes=0, model_params=nodes,
                   model_bytes_fp32=nodes * BYTES_PER_NODE_ESTIMATE,
                   host_infer_ms=_host_latency_ms(lambda x: iforest_score(models[0], x), x1, reps=50))

        elif method == "iforest_central":
            X = np.concatenate([c.train.X for c in data.clients])
            mo = fit_iforest(X, cfg.eval.if_n_estimators, seed)
            tt = time.perf_counter() - t0
            met = evaluate(data, cfg, lambda c, X_: iforest_score(mo, X_))
            raw = sum((c.n_train + data.window - 1) * data.n_channels * 4 for c in data.clients)
            nodes = iforest_node_count(mo)
            record(method, met, train_time_s=tt, comm_total_bytes=raw, comm_uplink_bytes=raw,
                   comm_downlink_bytes=0, model_params=nodes,
                   model_bytes_fp32=nodes * BYTES_PER_NODE_ESTIMATE,
                   host_infer_ms=_host_latency_ms(lambda x: iforest_score(mo, x), x1, reps=50))

    for r in rows:
        r.update(n_clients=cfg.data.n_clients, partition=cfg.data.partition,
                 heterogeneity=cfg.data.heterogeneity,
                 n_test_windows=int(sum(len(c.test.y) for c in data.clients)),
                 test_anomaly_rate=float(np.mean(np.concatenate([c.test.y for c in data.clients]))))
    return rows


def environment_info() -> dict:
    import sklearn
    import tensorflow as tf

    return {"python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "tensorflow": tf.__version__, "processor": platform.processor() or platform.machine()}


def summarise(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    num = [c for c in df.columns if c not in by + ["seed", "partition"] and pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(by, sort=False)[num]
    mean, std = g.mean(), g.std(ddof=1)
    out = mean.join(std, lsuffix="_mean", rsuffix="_std")
    out.insert(0, "n_seeds", df.groupby(by, sort=False)["seed"].nunique())
    return out.reset_index()


def to_markdown(summary: pd.DataFrame, by: list[str]) -> str:
    cols = ["precision", "recall", "f1", "fpr", "auc_macro", "event_recall", "latency_min_mean",
            "train_time_s", "comm_total_bytes"]
    head = by + ["n_seeds"] + cols
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in summary.iterrows():
        cells = [str(r[b]) for b in by] + [str(int(r["n_seeds"]))]
        for c in cols:
            mu, sd = r.get(f"{c}_mean"), r.get(f"{c}_std")
            if c == "comm_total_bytes":
                cells.append(f"{mu / 1e6:.3f} MB")
            elif c in ("latency_min_mean", "train_time_s"):
                cells.append(f"{mu:.1f} ± {sd:.1f}")
            else:
                cells.append(f"{mu:.3f} ± {sd:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def run_experiment(cfg: ExperimentConfig, resume: bool = True) -> pd.DataFrame:
    """Run all seeds; with ``resume`` skip seeds already complete in runs.csv."""
    run_dir = Path(cfg.output_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    (run_dir / "environment.json").write_text(json.dumps(environment_info(), indent=1))
    rows: list[dict] = []
    done: set[int] = set()
    prev = run_dir / "runs.csv"
    if resume and prev.exists():
        old = pd.read_csv(prev)
        old = old[old["seed"].isin(cfg.seeds)]
        complete = old.groupby("seed")["method"].apply(set)
        done = {int(s) for s, ms in complete.items() if set(cfg.methods) <= ms}
        rows = old[old["seed"].isin(done)].to_dict("records")
    for seed in cfg.seeds:
        if seed in done:
            log_event(log, "seed_skipped_resume", experiment=cfg.name, seed=seed)
            continue
        log_event(log, "seed_start", experiment=cfg.name, seed=seed)
        rows += run_seed(cfg, seed, run_dir)
        pd.DataFrame(rows).to_csv(run_dir / "runs.csv", index=False)  # incremental save
    df = pd.DataFrame(rows).sort_values(["seed"], kind="stable")
    summ = summarise(df, ["method"])
    summ.to_csv(run_dir / "summary.csv", index=False)
    (run_dir / "summary.md").write_text(
        f"# {cfg.name}\n\nSYNTHETIC DATA. Mean ± sample std over seeds {cfg.seeds}.\n\n"
        + to_markdown(summ, ["method"]))
    return df


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--name")
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--no-resume", action="store_true", help="recompute seeds already in runs.csv")
    args = ap.parse_args(argv)
    setup_logging(args.log_level)
    cfg = load_config(args.config)
    if args.seeds:
        cfg.seeds = args.seeds
    if args.name:
        cfg.name = args.name
    run_experiment(cfg, resume=not args.no_resume)


if __name__ == "__main__":
    main()
