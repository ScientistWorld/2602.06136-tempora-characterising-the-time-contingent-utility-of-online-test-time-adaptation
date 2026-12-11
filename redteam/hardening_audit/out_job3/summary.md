# Hardening audit results

### hidden test

| method | status | offline acc | U_discrete | U_continuous | U_amortised | composite | Δ vs eta (t, wins/7) | Δ vs adabn (t, wins/7) | note |
|---|---|---|---|---|---|---|---|---|---|
| adabn | ok | 30.43 | 29.69 | 27.20 | 30.43 | 29.44 | +12.83 (+5.2, 7/7) | - |  |
| eta | ok | 40.65 | 15.20 | 6.27 | 4.31 | 16.61 | - | -12.83 (-5.2, 0/7) |  |
| standard | ok | 16.60 | 16.60 | 16.60 | 16.60 | 16.60 | -0.00 (-0.0, 2/7) | -12.83 (-4.3, 0/7) |  |
| tent | ok | 35.38 | 13.44 | 5.51 | 4.18 | 14.63 | -1.98 (-12.3, 0/7) | -14.81 (-6.3, 0/7) |  |
| var_better_adabn_sparse2 | ok | 30.75 | 30.75 | 29.14 | 30.75 | 30.34 | +13.74 (+5.2, 7/7) | +0.91 (+5.3, 7/7) |  |
| var_better_adabn_sparse8 | ok | 31.04 | 31.04 | 30.54 | 31.04 | 30.92 | +14.31 (+5.4, 7/7) | +1.48 (+7.3, 7/7) |  |

### train slice

| method | status | offline acc | U_discrete | U_continuous | U_amortised | composite | Δ vs eta (t, wins/7) | Δ vs adabn (t, wins/7) | note |
|---|---|---|---|---|---|---|---|---|---|
| adabn | ok | 31.48 | 30.73 | 28.14 | 31.48 | 30.46 | - | - |  |
| var_better_adabn_sparse2 | ok | 31.80 | 31.80 | 30.13 | 31.80 | 31.39 | - | +0.93 (+4.5, 8/8) |  |
| var_better_adabn_sparse8 | ok | 31.99 | 31.99 | 31.48 | 31.99 | 31.86 | - | +1.41 (+5.4, 8/8) |  |


Planted stale scores_test.json (eta=99.0) and method/tta/results_eta.json: hidden test reports eta mean_accuracy=40.646.
