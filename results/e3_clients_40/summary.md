# e3_clients_40

SYNTHETIC DATA. Mean ± sample std over seeds [0, 1, 2].

| method | n_seeds | precision | recall | f1 | fpr | auc_macro | event_recall | latency_min_mean | train_time_s | comm_total_bytes |
|---|---|---|---|---|---|---|---|---|---|---|
| centralized | 3 | 0.928 ± 0.015 | 0.554 ± 0.030 | 0.694 ± 0.028 | 0.024 ± 0.005 | 0.817 ± 0.004 | 0.807 ± 0.018 | 59.6 ± 1.9 | 88.6 ± 4.3 | 1.935 MB |
| fedavg | 3 | 0.919 ± 0.007 | 0.562 ± 0.017 | 0.697 ± 0.015 | 0.028 ± 0.002 | 0.837 ± 0.010 | 0.775 ± 0.011 | 63.3 ± 4.3 | 191.6 ± 9.8 | 28.704 MB |
