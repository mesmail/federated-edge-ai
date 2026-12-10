# e2_iid_clientscaling (renamed from e2_iid; iid_scaling=client)

SYNTHETIC DATA. Mean ± sample std over seeds [0, 1, 2, 3, 4].

| method | n_seeds | precision | recall | f1 | fpr | auc_macro | event_recall | latency_min_mean | train_time_s | comm_total_bytes |
|---|---|---|---|---|---|---|---|---|---|---|
| local | 5 | 0.873 ± 0.021 | 0.263 ± 0.018 | 0.405 ± 0.022 | 0.019 ± 0.005 | 0.731 ± 0.024 | 0.559 ± 0.094 | 92.9 ± 14.3 | 49.0 ± 2.4 | 0.000 MB |
| centralized | 5 | 0.879 ± 0.018 | 0.317 ± 0.046 | 0.464 ± 0.052 | 0.022 ± 0.006 | 0.713 ± 0.013 | 0.601 ± 0.078 | 93.1 ± 18.0 | 31.1 ± 3.1 | 0.484 MB |
| fedavg | 5 | 0.875 ± 0.031 | 0.287 ± 0.013 | 0.432 ± 0.015 | 0.021 ± 0.006 | 0.737 ± 0.029 | 0.570 ± 0.082 | 92.9 ± 14.7 | 56.3 ± 3.0 | 7.176 MB |
