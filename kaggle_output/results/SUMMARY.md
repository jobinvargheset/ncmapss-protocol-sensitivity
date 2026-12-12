# PM-07 results summary (auto-generated)

Cells: 2268; complete protocol cells: 9072; sub-datasets: ['DS01', 'DS02', 'DS03', 'DS04', 'DS05', 'DS06', 'DS07', 'DS08a', 'DS08c']; seeds: 10; half-splits: 200.

## Primary (H1): excess ranking discordance per factor (row split_leaky = S4, outside the Holm family)
| factor      |   n_ds |   mean_excess_discord |   ci_lo |   ci_hi |   p_wilcoxon |   mean_raw_discord |   mean_noise_floor |   mean_excess_top1 |   top1_ci_lo |   top1_ci_hi |   p_wilcoxon_top1 |   p_wilcoxon_holm |   p_wilcoxon_top1_holm | ranking_relevant   |
|:------------|-------:|----------------------:|--------:|--------:|-------------:|-------------------:|-------------------:|-------------------:|-------------:|-------------:|------------------:|------------------:|-----------------------:|:-------------------|
| split       |      9 |               0.07035 | 0.04869 | 0.09178 |     0.001953 |             0.2805 |             0.2101 |            0.1727  |      0.09771 |      0.2728  |          0.001953 |           0.01172 |                0.01172 | True               |
| cap         |      9 |               0.02729 | 0.01896 | 0.03649 |     0.001953 |             0.1956 |             0.1683 |            0.06097 |      0.0442  |      0.07759 |          0.001953 |           0.01172 |                0.01172 | False              |
| L           |      9 |               0.0519  | 0.04533 | 0.05921 |     0.001953 |             0.219  |             0.1671 |            0.1136  |      0.08117 |      0.1465  |          0.001953 |           0.01172 |                0.01172 | True               |
| points      |      9 |               0.05624 | 0.03976 | 0.07228 |     0.001953 |             0.2243 |             0.1681 |            0.1341  |      0.09961 |      0.1691  |          0.001953 |           0.01172 |                0.01172 | True               |
| truth       |      9 |               0.02306 | 0.01409 | 0.03336 |     0.001953 |             0.1901 |             0.167  |            0.05369 |      0.03795 |      0.0698  |          0.001953 |           0.01172 |                0.01172 | False              |
| metric      |      9 |               0.04927 | 0.04159 | 0.05808 |     0.001953 |             0.2071 |             0.1579 |            0.09455 |      0.07694 |      0.1129  |          0.001953 |           0.01172 |                0.01172 | False              |
| split_leaky |      9 |               0.1305  | 0.1097  | 0.1515  |     0.001953 |             0.2936 |             0.1631 |            0.2637  |      0.1717  |      0.3643  |          0.001953 |         nan       |              nan       | False              |

## S1 Friedman/Nemenyi: R0 best = age, best group = age+cnn+etr+gru+lgbm, CD = 3.00
Protocols where the Friedman-best model differs from R0: 839 / 1008; where the best group differs: 783 / 1008.

## S2 RMSE ratio vs reference level (geometric mean over sub-datasets)
| factor   | level   | ref      |   gm_ratio |   ci_lo |   ci_hi |   n_ds |
|:---------|:--------|:---------|-----------:|--------:|--------:|-------:|
| split    | grouped | official |     0.9286 |  0.8088 |  1.037  |      9 |
| split    | leaky   | official |     0.5757 |  0.4773 |  0.674  |      9 |
| cap      | 50      | none     |     1.17   |  1.091  |  1.255  |      9 |
| cap      | 80      | none     |     0.9969 |  0.9937 |  0.9994 |      9 |
| cap      | knee    | none     |     1.167  |  1.121  |  1.212  |      9 |
| L        | 5       | 15       |     1.057  |  1.027  |  1.079  |      9 |
| L        | 30      | 15       |     0.9257 |  0.9041 |  0.946  |      9 |
| points   | late    | all      |     0.6831 |  0.623  |  0.761  |      9 |
| points   | trunc   | all      |     0.9184 |  0.8921 |  0.9436 |      9 |
| truth    | capped  | true     |     0.7687 |  0.7253 |  0.8152 |      9 |

## S3 ANOVA of log RMSE (partial eta^2)
| term              |   df |   partial_eta2 |
|:------------------|-----:|---------------:|
| C(ds)             |    8 |        0.2831  |
| C(model)          |    6 |        0.1344  |
| C(cap)            |    3 |        0.2295  |
| C(L)              |    2 |        0.04171 |
| C(split)          |    2 |        0.2943  |
| C(model):C(cap)   |   18 |        0.01756 |
| C(model):C(L)     |   12 |        0.02474 |
| C(model):C(split) |   12 |        0.08701 |
| C(ds):C(model)    |   48 |        0.1191  |

## S5 R0 winner vs runner-up under one-factor changes
| protocol            | winner   | runner_up   |   mean_rel_diff |   n |   p_winner_better |   p_rope |
|:--------------------|:---------|:------------|----------------:|----:|------------------:|---------:|
| R0                  | age      | gru         |         0.1723  |  90 |           1       |        0 |
| split=grouped       | age      | gru         |         0.02371 |  90 |           0.6195  |        0 |
| split=leaky         | age      | gru         |        -0.6509  |  90 |           0       |        0 |
| cap=80              | age      | gru         |         0.1625  |  90 |           1       |        0 |
| cap=50              | age      | gru         |         0.1175  |  90 |           1       |        0 |
| cap=knee            | age      | gru         |         0.1614  |  90 |           1       |        0 |
| L=5                 | age      | gru         |         0.2351  |  90 |           1       |        0 |
| L=30                | age      | gru         |         0.1301  |  90 |           0.9999  |        0 |
| points=trunc        | age      | gru         |         0.04761 |  90 |           0.8794  |        0 |
| points=late         | age      | gru         |        -0.1031  |  90 |           0.09616 |        0 |
| metric=mae          | age      | gru         |         0.1149  |  90 |           1       |        0 |
| metric=nasa         | age      | gru         |         0.345   |  90 |           1       |        0 |
| metric=phm21        | age      | gru         |         0.2314  |  90 |           1       |        0 |
| metric=alpha_lambda | age      | gru         |         0.00473 |  90 |           0.6571  |        0 |
| metric=ph           | age      | gru         |         1.262   |  90 |           1       |        0 |
| cap=50,truth=capped | age      | gru         |        -0.01475 |  90 |           0.4559  |        0 |

## Tuning (12 trials each at R0, seed 0)
| model   |   val_rmse |   tune_sec |
|:--------|-----------:|-----------:|
| cnn     |      6.329 |    15.01   |
| etr     |     10.01  |     9.713  |
| gru     |      7.879 |    38.6    |
| lgbm    |      9.115 |     5.882  |
| mlp     |     10.57  |     4.981  |
| ridge   |     11.08  |     0.2428 |
