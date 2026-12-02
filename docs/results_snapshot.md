# Results snapshot

Generated 2026-12-02 by `scripts/run_all_experiments.py` on **synthetic data**. Numbers describe the simulator, not any real portfolio. Re-run the script to refresh.

## `causal_counsel`

Effect of early specialist counsel on litigated claim cost

**Metrics**

- `true_ate`: -0.2304
- `n`: 1667
- `treated_share`: 0.5171

**estimates**

| method      |     ate |      se |   ci_low |   ci_high |     bias | covers_truth   |
|:------------|--------:|--------:|---------:|----------:|---------:|:---------------|
| naive       |  0.9047 | 0.09633 |   0.7159 |   1.093   |  1.135   | False          |
| regression  | -0.2587 | 0.07984 |  -0.4152 |  -0.1022  | -0.02832 | True           |
| ipw         | -0.1678 | 0.1259  |  -0.4145 |   0.07891 |  0.06259 | True           |
| aipw_linear | -0.2547 | 0.08106 |  -0.4136 |  -0.09581 | -0.02431 | True           |
| aipw_gbm    | -0.2549 | 0.1749  |  -0.5977 |   0.08793 | -0.02449 | True           |

## `da_oversight`

Delegated authority coverholder monitoring (funnel limits)

**Metrics**

- `spearman_ae_freq_vs_truth`: 0.7823
- `spearman_raw_lr_vs_truth`: 0.4954
- `n_flagged_high`: 4
- `flagged_mean_true_quality`: 0.3772

**coverholders**

| coverholder_id   |   policies |       gwp |   expected_claims |   claims |   incurred |   median_notification_lag |   lo |   hi |   ae_frequency |   incurred_lr | flag       |   true_quality |
|:-----------------|-----------:|----------:|------------------:|---------:|-----------:|--------------------------:|-----:|-----:|---------------:|--------------:|:-----------|---------------:|
| CH001            |        312 | 1.014e+07 |             55.09 |       65 |  9.058e+06 |                      74   |   41 |   70 |         1.18   |        0.893  | in_control |       0.06323  |
| CH002            |        298 | 1.071e+07 |             49.64 |       55 |  1.851e+06 |                     108   |   36 |   64 |         1.108  |        0.1728 | in_control |       0.1081   |
| CH003            |        328 | 1.051e+07 |             55.22 |       40 |  5.046e+06 |                     134   |   41 |   70 |         0.7244 |        0.48   | low        |      -0.1087   |
| CH004            |        331 | 1.161e+07 |             55.65 |       47 |  8.964e+06 |                     119   |   42 |   71 |         0.8446 |        0.772  | in_control |       0.124    |
| CH005            |        338 | 1.155e+07 |             57.51 |       61 |  6.491e+06 |                      68   |   43 |   73 |         1.061  |        0.5623 | in_control |       0.03398  |
| CH006            |        290 | 1.103e+07 |             48.28 |       54 |  9.386e+06 |                     112   |   35 |   62 |         1.118  |        0.8508 | in_control |       0.008224 |
| CH007            |        330 | 1.158e+07 |             57.15 |       80 |  1.545e+07 |                      77.5 |   43 |   72 |         1.4    |        1.334  | high       |       0.311    |
| CH008            |        322 | 1.206e+07 |             53.38 |       42 |  3.759e+06 |                     105.5 |   40 |   68 |         0.7869 |        0.3116 | in_control |      -0.2053   |
| CH009            |        313 | 1.115e+07 |             51.85 |       53 |  5.986e+06 |                      98   |   38 |   66 |         1.022  |        0.5369 | in_control |      -0.02338  |
| CH010            |        322 | 1.175e+07 |             54.28 |       50 |  4.798e+06 |                     133.5 |   40 |   69 |         0.9211 |        0.4085 | in_control |      -0.07739  |
| CH011            |        293 | 1.069e+07 |             49.76 |       29 |  2.579e+06 |                     132   |   36 |   64 |         0.5828 |        0.2413 | low        |      -0.04369  |
| CH012            |        280 | 9.352e+06 |             48.15 |       86 |  6.021e+06 |                     111.5 |   35 |   62 |         1.786  |        0.6438 | high       |       0.5965   |
| CH013            |        346 | 1.283e+07 |             57.07 |       36 |  1.81e+07  |                     105.5 |   43 |   72 |         0.6308 |        1.411  | low        |      -0.184    |
| CH014            |        311 | 1.076e+07 |             53.38 |       47 |  1.432e+06 |                      99   |   40 |   68 |         0.8805 |        0.1331 | in_control |      -0.1877   |
| CH015            |        312 | 1.06e+07  |             54.32 |       41 |  3.719e+06 |                     146   |   40 |   69 |         0.7548 |        0.3509 | in_control |      -0.2162   |
| CH016            |        340 | 1.202e+07 |             58.71 |       44 |  3.561e+06 |                      81.5 |   44 |   74 |         0.7495 |        0.2962 | in_control |      -0.1571   |
| CH017            |        327 | 1.171e+07 |             54.87 |       89 |  1.34e+07  |                      79   |   41 |   70 |         1.622  |        1.145  | high       |       0.4022   |
| CH018            |        327 | 1.093e+07 |             56.25 |       73 |  8.667e+06 |                      65   |   42 |   71 |         1.298  |        0.7929 | high       |       0.1992   |
| CH019            |        337 | 1.122e+07 |             57.07 |       49 |  6.377e+06 |                     152   |   43 |   72 |         0.8586 |        0.5684 | in_control |      -0.09729  |
| CH020            |        333 | 1.134e+07 |             56.17 |       57 |  5.007e+06 |                     141   |   42 |   71 |         1.015  |        0.4416 | in_control |      -0.09032  |
| CH021            |        336 | 1.099e+07 |             58.91 |       50 |  7.345e+06 |                     100   |   44 |   74 |         0.8488 |        0.6681 | in_control |       0.0206   |
| CH022            |        312 | 1.064e+07 |             51.11 |       53 |  2.636e+06 |                     101   |   38 |   66 |         1.037  |        0.2477 | in_control |      -0.04477  |
| CH023            |        335 | 1.275e+07 |             56.95 |       59 |  1.022e+07 |                      82   |   43 |   72 |         1.036  |        0.8016 | in_control |      -0.01185  |
| CH024            |        357 | 1.322e+07 |             60.02 |       45 |  7.538e+06 |                     113   |   45 |   76 |         0.7497 |        0.5702 | in_control |      -0.1756   |
| CH025            |        308 | 1.099e+07 |             52.22 |       58 |  7.478e+06 |                     129.5 |   39 |   67 |         1.111  |        0.6803 | in_control |       0.09159  |

## `document_intelligence`

Note extraction, cause classification and clause retrieval

**Metrics**

- `retrieval_hit_rate_at_k`: 0.6425
- `retrieval_k`: 3
- `n_retrieval_queries`: 221
- `cause_acc_tfidf`: 0.9151

**extraction**

| flag                 |   precision |   recall |
|:---------------------|------------:|---------:|
| litigation           |      0.9922 |   0.9294 |
| coverage_reservation |      1      |   0.9833 |

## `handler_allocation`

Claim-to-handler allocation: random vs greedy vs MILP

**Metrics**

- `random_in_team`: 131.8
- `greedy`: 62.41
- `milp`: 60.27

**allocation**

| method         |   expected_cost |   max_handler_load |   capacity_breaches |
|:---------------|----------------:|-------------------:|--------------------:|
| random_in_team |          131.8  |                 11 |                   1 |
| greedy         |           62.41 |                 10 |                   0 |
| milp           |           60.27 |                 10 |                   0 |

## `large_loss_triage`

FNOL large-loss identification: rule vs logistic vs GBM (+text)

**Metrics**

- `best_pr_auc`: 0.564
- `base_rate`: 0.04727

**comparison**

| model                |    auc |   pr_auc |   precision_at_top |   base_rate |     brier |
|:---------------------|-------:|---------:|-------------------:|------------:|----------:|
| rule_initial_reserve | 0.8743 |   0.5227 |             0.4375 |     0.04727 | nan       |
| logistic             | 0.9117 |   0.541  |             0.4167 |     0.04727 |   0.1107  |
| logistic+text        | 0.9035 |   0.4981 |             0.4375 |     0.04727 |   0.09626 |
| gbm                  | 0.9141 |   0.564  |             0.4583 |     0.04727 |   0.03236 |
| gbm+text             | 0.8903 |   0.5185 |             0.4583 |     0.04727 |   0.03268 |

## `llm_briefs`

LLM claim briefs with guardrails (offline mock backend)

**Metrics**

- `backend`: mock
- `guardrail_pass_rate`: 1

**briefs**

| claim_id   | passed   | issues   | litigation_status   | complexity   |
|:-----------|:---------|:---------|:--------------------|:-------------|
| C0002302   | True     |          | none_indicated      | low          |
| C0004805   | True     |          | none_indicated      | medium       |
| C0001801   | True     |          | none_indicated      | low          |
| C0003058   | True     |          | none_indicated      | low          |
| C0003772   | True     |          | active              | high         |
| C0000315   | True     |          | none_indicated      | low          |
| C0001533   | True     |          | none_indicated      | low          |
| C0002436   | True     |          | none_indicated      | medium       |
| C0004003   | True     |          | none_indicated      | low          |
| C0004670   | True     |          | none_indicated      | low          |
| C0003089   | True     |          | active              | high         |
| C0003310   | True     |          | none_indicated      | low          |
| C0002810   | True     |          | active              | high         |
| C0001285   | True     |          | active              | high         |
| C0004616   | True     |          | none_indicated      | low          |
| C0000356   | True     |          | none_indicated      | low          |
| C0003956   | True     |          | unclear             | low          |
| C0001576   | True     |          | none_indicated      | low          |
| C0004185   | True     |          | none_indicated      | low          |
| C0004397   | True     |          | none_indicated      | low          |
| C0000303   | True     |          | none_indicated      | medium       |
| C0004561   | True     |          | none_indicated      | low          |
| C0001919   | True     |          | none_indicated      | low          |
| C0002945   | True     |          | active              | high         |
| C0004139   | True     |          | none_indicated      | low          |

## `portfolio_eda`

Portfolio profile and heavy-tail diagnostics by line

**Metrics**

- `n`: 3,216
- `mean`: 4.102e+05
- `median`: 4.545e+04
- `cv`: 4.684
- `skew`: 12.68
- `top1pct_share`: 0.3802
- `top5pct_share`: 0.6884
- `hill_alpha_top5pct`: 1.125
- `max_to_sum`: 0.0379

**summary_by_line**

| line   |   policies |       gwp |   avg_share |   pct_excess |   claims |   incurred |      paid |   pct_open |   pct_litigated |   nonnil_claims |   avg_severity |   freq_per_100 |   incurred_lr |   paid_to_incurred |
|:-------|-----------:|----------:|------------:|-------------:|---------:|-----------:|----------:|-----------:|----------------:|----------------:|---------------:|---------------:|--------------:|-------------------:|
| CAS    |       4851 | 6.847e+07 |      1      |       0      |      691 |  4.088e+07 | 2.298e+07 |    0.2996  |         0.2663  |             507 |      8.064e+04 |         14.24  |        0.5971 |             0.562  |
| CON    |       3154 | 7.525e+07 |      0.2346 |       0.2508 |      301 |  8.044e+07 | 4.858e+07 |    0.309   |         0.2691  |             211 |      3.812e+05 |          9.543 |        1.069  |             0.6039 |
| CYB    |       3951 | 9.057e+07 |      0.4703 |       0.1668 |      393 |  6.009e+07 | 5.244e+07 |    0.09924 |         0.1349  |             276 |      2.177e+05 |          9.947 |        0.6635 |             0.8726 |
| DO     |       3226 | 4.767e+07 |      0.2423 |       0.2495 |       72 |  7.27e+06  | 5.034e+06 |    0.3611  |         0.4306  |              47 |      1.547e+05 |          2.232 |        0.1525 |             0.6924 |
| ENG    |       2386 | 1.403e+08 |      0.2307 |       0.2502 |      125 |  8.022e+07 | 5.173e+07 |    0.192   |         0.312   |              72 |      1.114e+06 |          5.239 |        0.5717 |             0.6448 |
| FI     |       2066 | 2.465e+07 |      0.2326 |       0.2483 |       53 |  8.124e+06 | 3.434e+06 |    0.2453  |         0.3208  |              22 |      3.693e+05 |          2.565 |        0.3295 |             0.4227 |
| MCG    |       4803 | 6.711e+07 |      0.4759 |       0.1763 |     1091 |  3.645e+07 | 3.269e+07 |    0.06141 |         0.06324 |             714 |      5.105e+04 |         22.71  |        0.5432 |             0.8968 |
| MHL    |       3157 | 5.63e+07  |      0.2364 |       0.2553 |      311 |  2.976e+07 | 2.515e+07 |    0.1383  |         0.1415  |             173 |      1.72e+05  |          9.851 |        0.5286 |             0.8453 |
| PI     |       5593 | 1.262e+08 |      0.4769 |       0.169  |      273 |  5.639e+07 | 3.09e+07  |    0.4029  |         0.2674  |             191 |      2.952e+05 |          4.881 |        0.4467 |             0.548  |
| PRP    |       6813 | 2.044e+08 |      1      |       0      |     1429 |  1.294e+08 | 1.208e+08 |    0.06788 |         0.06228 |            1003 |      1.29e+05  |         20.97  |        0.6334 |             0.9333 |

## `pricing_frequency`

Flat vs Poisson GLM vs GBM frequency on an out-of-time holdout

**Metrics**

- `flat_gini`: -0.03338
- `glm_gini`: 0.576
- `gbm_gini`: 0.5689
- `n_test`: 14108

**holdout**

| model   |   poisson_deviance |     gini |    ae |
|:--------|-------------------:|---------:|------:|
| flat    |             0.4307 | -0.03338 | 1.037 |
| glm     |             0.3481 |  0.576   | 1.032 |
| gbm     |             0.3521 |  0.5689  | 1.029 |

## `reinsurance_retention`

Per-risk XoL retention selection with cost of capital

**Metrics**

- `optimal_retention`: 4e+06
- `gross_objective`: 3.527e+07
- `optimal_objective`: 2.584e+07

**frontier**

|   retention |   ri_premium |   exp_recovery |   exp_net |    sd_net |   tvar_net |   capital |   objective | optimal   |
|------------:|-------------:|---------------:|----------:|----------:|-----------:|----------:|------------:|:----------|
|   inf       |    0         |      0         | 1.886e+07 | 3.548e+07 |  1.83e+08  | 1.641e+08 |   3.527e+07 | False     |
|     2.5e+05 |    2.327e+07 |      1.518e+07 | 2.695e+07 | 8.554e+05 |  2.945e+07 | 2.498e+06 |   2.72e+07  | False     |
|     5e+05   |    2.096e+07 |      1.341e+07 | 2.641e+07 | 1.426e+06 |  3.067e+07 | 4.264e+06 |   2.684e+07 | False     |
|     1e+06   |    1.82e+07  |      1.13e+07  | 2.576e+07 | 2.253e+06 |  3.265e+07 | 6.883e+06 |   2.645e+07 | False     |
|     2e+06   |    1.485e+07 |      8.746e+06 | 2.497e+07 | 3.524e+06 |  3.603e+07 | 1.106e+07 |   2.607e+07 | False     |
|     4e+06   |    1.148e+07 |      6.185e+06 | 2.416e+07 | 5.192e+06 |  4.096e+07 | 1.68e+07  |   2.584e+07 | True      |
|     8e+06   |    8.689e+06 |      4.082e+06 | 2.347e+07 | 7.133e+06 |  4.804e+07 | 2.458e+07 |   2.593e+07 | False     |

## `reserving_aggregate`

Chain ladder, BF, Cape Cod and Mack vs true ultimates

**Metrics**

- `true_reserve`: 4.395e+06
- `mack_total_se`: 1.08e+07
- `chain_ladder_reserve_vs_incurred`: 9.724e+06
- `chain_ladder_ultimate_error_pct`: 0.01032
- `chain_ladder_paid_reserve_vs_incurred`: -2.631e+07
- `chain_ladder_paid_ultimate_error_pct`: -0.05948
- `bf_reserve_vs_incurred`: 1.117e+07
- `bf_ultimate_error_pct`: 0.01313
- `cape_cod_reserve_vs_incurred`: 1.069e+07
- `cape_cod_ultimate_error_pct`: 0.0122

**triangle**

|   accident_year |         1 |         2 |           3 |           4 |           5 |           6 |           7 |           8 |           9 |          10 |
|----------------:|----------:|----------:|------------:|------------:|------------:|------------:|------------:|------------:|------------:|------------:|
|            2015 | 8.702e+06 | 1.75e+07  |   1.967e+07 |   2.017e+07 |   2.021e+07 |   2.029e+07 |   2.038e+07 |   2.042e+07 |   2.046e+07 |   2.044e+07 |
|            2016 | 2.35e+07  | 6.74e+07  |   6.153e+07 |   5.835e+07 |   5.484e+07 |   5.479e+07 |   5.489e+07 |   5.511e+07 |   5.506e+07 |   5.507e+07 |
|            2017 | 3.383e+07 | 4.361e+07 |   4.265e+07 |   4.096e+07 |   4.013e+07 |   3.995e+07 |   3.998e+07 |   4.025e+07 |   4.049e+07 | nan         |
|            2018 | 4.027e+07 | 5.685e+07 |   5.939e+07 |   6.276e+07 |   6.399e+07 |   6.463e+07 |   6.577e+07 |   6.64e+07  | nan         | nan         |
|            2019 | 1.51e+07  | 3.085e+07 |   3.041e+07 |   3.224e+07 |   3.224e+07 |   3.205e+07 |   3.19e+07  | nan         | nan         | nan         |
|            2020 | 3.132e+07 | 6.334e+07 |   6.291e+07 |   6.413e+07 |   6.439e+07 |   6.404e+07 | nan         | nan         | nan         | nan         |
|            2021 | 2.986e+07 | 4.446e+07 |   4.741e+07 |   4.914e+07 |   5.148e+07 | nan         | nan         | nan         | nan         | nan         |
|            2022 | 2.029e+07 | 4.313e+07 |   4.896e+07 |   4.934e+07 | nan         | nan         | nan         | nan         | nan         | nan         |
|            2023 | 3.845e+07 | 4.863e+07 |   6.757e+07 | nan         | nan         | nan         | nan         | nan         | nan         | nan         |
|            2024 | 3.815e+07 | 6.506e+07 | nan         | nan         | nan         | nan         | nan         | nan         | nan         | nan         |

## `reserving_individual`

Individual claims reserving out-of-time backtest

**Metrics**

- `case_incurred_rmse_log`: 3.667
- `factor_baseline_rmse_log`: 3.706
- `gbm_individual_rmse_log`: 2.382
- `n_open_claims`: 713
- `n_train`: 1819

**backtest**

| method          |   aggregate_pred |   aggregate_actual |   aggregate_error_pct |   rmse_log |       mae |
|:----------------|-----------------:|-------------------:|----------------------:|-----------:|----------:|
| case_incurred   |        1.666e+08 |          1.697e+08 |              -0.01794 |      3.667 | 5.341e+04 |
| factor_baseline |        1.732e+08 |          1.697e+08 |               0.02072 |      3.706 | 6.369e+04 |
| gbm_individual  |        1.734e+08 |          1.697e+08 |               0.02189 |      2.382 | 4.836e+04 |

## `settlement_survival`

Settlement durations: naive vs Kaplan-Meier vs truth; Cox hazard ratios

**Metrics**

- `mean_abs_err_naive`: 118.8
- `mean_abs_err_km`: 25.95

**medians**

| line   |    n |   pct_censored |   naive_closed_median |   km_median |   true_median |
|:-------|-----:|---------------:|----------------------:|------------:|--------------:|
| CAS    |  691 |        0.2996  |                 510.5 |         707 |           677 |
| CON    |  301 |        0.309   |                 613.5 |         762 |           813 |
| CYB    |  393 |        0.09924 |                 251.5 |         264 |           264 |
| DO     |   72 |        0.3611  |                 820.5 |        1059 |          1172 |
| ENG    |  125 |        0.192   |                 606   |         682 |           654 |
| FI     |   53 |        0.2453  |                 461   |         533 |           526 |
| MCG    | 1091 |        0.06141 |                 197   |         204 |           204 |
| MHL    |  311 |        0.1383  |                 325.5 |         367 |           367 |
| PI     |  273 |        0.4029  |                 605   |         917 |           888 |
| PRP    | 1429 |        0.06788 |                 228   |         244 |           242 |

## `severity_tail`

Severity family comparison, GPD tail and excess-layer pricing

**Metrics**

- `n`: 2497
- `best_family_aic`: lomax
- `gpd_xi`: 0.7599
- `gpd_threshold`: 5.518e+05
- `var_99_5`: 8.913e+06

**family_fits**

| family      | params                          |     loglik |       aic |       bic |      ks |        mean |
|:------------|:--------------------------------|-----------:|----------:|----------:|--------:|------------:|
| lomax       | (0.804894, 0.0, 29687.875951)   | -3.186e+04 | 6.372e+04 | 6.373e+04 | 0.0181  | inf         |
| lognorm     | (1.990233, 0.0, 42403.36295)    | -3.187e+04 | 6.374e+04 | 6.375e+04 | 0.03067 |   3.073e+05 |
| weibull_min | (0.492781, 0.0, 114952.565683)  | -3.21e+04  | 6.42e+04  | 6.421e+04 | 0.08998 |   2.362e+05 |
| gamma       | (0.329519, 0.0, 1010473.884294) | -3.253e+04 | 6.506e+04 | 6.507e+04 | 0.1919  |   3.33e+05  |

