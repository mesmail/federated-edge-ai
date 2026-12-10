# e3_clients_20

SYNTHETIC DATA. Mean ± sample std over seeds [0, 1, 2].

| method | n_seeds | precision | recall | f1 | fpr | auc_macro | event_recall | latency_min_mean | train_time_s | comm_total_bytes |
|---|---|---|---|---|---|---|---|---|---|---|
| centralized | 3 | 0.930 ± 0.007 | 0.487 ± 0.048 | 0.638 ± 0.043 | 0.020 ± 0.001 | 0.811 ± 0.023 | 0.767 ± 0.028 | 61.0 ± 6.0 | 49.2 ± 1.3 | 0.968 MB |
| fedavg | 3 | 0.927 ± 0.003 | 0.533 ± 0.028 | 0.677 ± 0.022 | 0.023 ± 0.003 | 0.836 ± 0.014 | 0.753 ± 0.013 | 66.6 ± 6.6 | 96.7 ± 4.2 | 14.352 MB |
