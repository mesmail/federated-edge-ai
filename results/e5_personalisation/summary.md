# e5_personalisation

SYNTHETIC DATA. Mean ± sample std over seeds [0, 1, 2, 3, 4].

| method | n_seeds | precision | recall | f1 | fpr | auc_macro | event_recall | latency_min_mean | train_time_s | comm_total_bytes |
|---|---|---|---|---|---|---|---|---|---|---|
| fedavg | 5 | 0.908 ± 0.014 | 0.548 ± 0.030 | 0.683 ± 0.025 | 0.028 ± 0.005 | 0.829 ± 0.015 | 0.753 ± 0.033 | 62.7 ± 5.5 | 50.8 ± 2.2 | 7.176 MB |
| fedavg_head_ft | 5 | 0.918 ± 0.010 | 0.620 ± 0.027 | 0.740 ± 0.021 | 0.028 ± 0.005 | 0.838 ± 0.016 | 0.785 ± 0.034 | 51.9 ± 9.9 | 51.4 ± 0.9 | 7.176 MB |
