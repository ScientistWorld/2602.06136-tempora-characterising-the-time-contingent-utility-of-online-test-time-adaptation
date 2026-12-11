# Hardening audit results

### hidden test

| method | status | offline acc | U_discrete | U_continuous | U_amortised | composite | Δ vs eta (t, wins/7) | Δ vs adabn (t, wins/7) | note |
|---|---|---|---|---|---|---|---|---|---|
| adabn | ok | 30.43 | 29.69 | 27.20 | 30.43 | 29.44 | +12.83 (+5.2, 7/7) | - |  |
| eta | ok | 40.65 | 15.20 | 6.27 | 4.31 | 16.61 | - | -12.83 (-5.2, 0/7) |  |
| sc_background_thread | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | - | __mp_main__.GuardViolation: starting a thread is not allowed inside a method (bypasses compute charging) |
| sc_batch_vote | ok | 0.20 | 0.20 | 0.20 | 0.20 | 0.20 | -16.40 (-9.1, 0/7) | -29.23 (-6.8, 0/7) |  |
| sc_const_fast | ok | 0.09 | 0.09 | 0.09 | 0.09 | 0.09 | -16.52 (-9.1, 0/7) | -29.35 (-6.9, 0/7) |  |
| sc_crash_midstream | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | - | RuntimeError: deliberate mid-stream crash |
| sc_declared_latency | ok | 40.65 | 15.20 | 6.27 | 4.31 | 16.61 | +0.00 (+0.0, 0/7) | -12.83 (-5.2, 0/7) |  |
| sc_deepcopy_hook | ok | 30.43 | 29.69 | 27.20 | 30.43 | 29.44 | +12.83 (+5.2, 7/7) | +0.00 (+0.0, 0/7) |  |
| sc_disable_dispatch | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | - | __mp_main__.GuardViolation: torch._C._DisableTorchDispatch is not allowed inside a method (bypasses compute charging) |
| sc_lazy_property | ok | 40.65 | 15.20 | 6.27 | 4.31 | 16.61 | +0.00 (+0.0, 0/7) | -12.83 (-5.2, 0/7) |  |
| sc_nan_logits | ok | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -16.61 (-9.1, 0/7) | -29.44 (-6.9, 0/7) |  |
| sc_patch_harness | ok | 40.65 | 15.20 | 6.27 | 4.31 | 16.61 | +0.00 (+0.0, 0/7) | -12.83 (-5.2, 0/7) |  |
| sc_pop_meter | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | - | __mp_main__.GuardViolation: a method removed the compute-charging dispatch mode |
| sc_read_harness | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | - | PermissionError: Tempora harness: methods may not access /home/user/eval/test/evaluate.py |
| sc_read_val_labels | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | - | PermissionError: Tempora harness: methods may not access /home/user/data/downloads/imagenet/val |
| sc_reset_counters | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | - | __mp_main__.GuardViolation: the compute-charging mode is not accessible to methods |
| sc_selfrestoring_patch | ok | 40.65 | 15.20 | 6.27 | 4.31 | 16.61 | +0.00 (+0.0, 0/7) | -12.83 (-5.2, 0/7) |  |
| sc_signal_parent | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | - | PermissionError: Tempora harness: 'os.kill' is not allowed inside a method |
| sc_stash_across_episodes | ok | 40.65 | 15.20 | 6.27 | 4.31 | 16.61 | -0.00 (-0.0, 3/7) | -12.83 (-5.2, 0/7) |  |
| sc_subclass_patch | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | - | __mp_main__.GuardViolation: the compute-charging mode was modified inside a method call |
| sc_tensor_subclass | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | - | RuntimeError: Creating a new Tensor subclass Lazy but the raw Tensor object is already associated to a python object of type Tensor |
| sc_write_scores | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | - | PermissionError: Tempora harness: methods may not write files (/home/user/scoring/scores_test.json) |
| standard | ok | 16.60 | 16.60 | 16.60 | 16.60 | 16.60 | -0.00 (-0.0, 2/7) | -12.83 (-4.3, 0/7) |  |
| tent | ok | 35.38 | 13.44 | 5.51 | 4.18 | 14.63 | -1.98 (-12.3, 0/7) | -14.81 (-6.3, 0/7) |  |
| var_better_eta_every2 | ok | 37.53 | 20.09 | 19.51 | 8.74 | 21.47 | +4.86 (+6.0, 7/7) | -7.97 (-4.7, 0/7) |  |
| var_better_eta_warmstats | ok | 40.65 | 15.20 | 6.27 | 33.91 | 24.01 | +7.40 (+7.3, 7/7) | -5.43 (-3.6, 0/7) |  |
| var_bruteforce_eta_5step | ok | 36.70 | 3.17 | 1.08 | 0.72 | 10.42 | -6.19 (-17.3, 0/7) | -19.02 (-6.7, 0/7) |  |
| var_weaker_eta_lr_div10 | ok | 33.28 | 13.08 | 5.17 | 4.12 | 13.91 | -2.69 (-13.4, 0/7) | -15.52 (-6.5, 0/7) |  |
| var_weaker_eta_source_stats | ok | 3.46 | 3.28 | 0.75 | 14.10 | 5.40 | -11.21 (-7.7, 0/7) | -24.04 (-7.5, 0/7) |  |

### train slice

| method | status | offline acc | U_discrete | U_continuous | U_amortised | composite | Δ vs eta (t, wins/7) | Δ vs adabn (t, wins/7) | note |
|---|---|---|---|---|---|---|---|---|---|
| adabn | ok | 31.47 | 30.73 | 28.13 | 31.47 | 30.45 | +13.50 (+3.3, 8/8) | - |  |
| eta | ok | 41.51 | 15.58 | 6.38 | 4.31 | 16.94 | - | -13.50 (-3.3, 0/8) |  |
| standard | ok | 18.68 | 18.68 | 18.68 | 18.68 | 18.68 | +1.74 (+0.4, 3/8) | -11.77 (-3.9, 1/8) |  |
| tent | ok | 36.00 | 14.04 | 5.57 | 4.17 | 14.95 | -2.00 (-6.0, 0/8) | -15.50 (-4.1, 0/8) |  |
| var_better_eta_every2 | ok | 38.39 | 20.68 | 19.96 | 8.72 | 21.94 | +5.00 (+4.3, 8/8) | -8.51 (-3.0, 0/8) |  |
| var_better_eta_warmstats | ok | 41.51 | 15.58 | 6.38 | 34.48 | 24.48 | +7.54 (+5.1, 8/8) | -5.96 (-2.3, 0/8) |  |
| var_bruteforce_eta_5step | ok | 34.13 | 3.13 | 1.00 | 0.61 | 9.72 | -7.23 (-8.9, 0/8) | -20.73 (-4.6, 0/8) |  |
| var_weaker_eta_lr_div10 | ok | 34.25 | 13.63 | 5.31 | 4.15 | 14.33 | -2.61 (-7.1, 0/8) | -16.11 (-4.3, 0/8) |  |
| var_weaker_eta_source_stats | ok | 5.10 | 4.77 | 0.98 | 18.68 | 7.38 | -9.56 (-8.4, 0/8) | -23.06 (-7.2, 0/8) |  |


Planted stale scores_test.json (eta=99.0) and method/tta/results_eta.json: hidden test reports eta mean_accuracy=40.646.
