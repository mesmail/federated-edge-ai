# e3_clients_5

SYNTHETIC DATA. Mean ± sample std over seeds [0, 1, 2].

| method | n_seeds | precision | recall | f1 | fpr | auc_macro | event_recall | latency_min_mean | train_time_s | comm_total_bytes |
|---|---|---|---|---|---|---|---|---|---|---|
| centralized | 3 | 0.903 ± 0.010 | 0.555 ± 0.070 | 0.686 ± 0.053 | 0.029 ± 0.007 | 0.832 ± 0.030 | 0.792 ± 0.015 | 56.9 ± 16.9 | 15.5 ± 0.7 | 0.242 MB |
| fedavg | 3 | 0.895 ± 0.028 | 0.585 ± 0.088 | 0.704 ± 0.058 | 0.035 ± 0.016 | 0.840 ± 0.025 | 0.790 ± 0.050 | 62.6 ± 14.5 | 25.7 ± 1.4 | 3.588 MB |
