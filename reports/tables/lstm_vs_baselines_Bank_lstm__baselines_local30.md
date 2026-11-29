# LSTM versus baselines da E4 — Bank (`lstm__baselines_local30`), diferenças pareadas

Diferença = LSTM menos rival, nas mesmas janelas de teste (detecção) ou nas mesmas falhas (localização); IC de 95% por bootstrap pareado (2000 reamostragens). Médias entre as 5 seeds; a contagem diz em quantas seeds o IC da diferença ficou inteiro acima de 0 (superior), contém 0 (empate) ou abaixo (inferior).

| Tarefa | Métrica | LSTM | Rival | Diferença média | IC médio | Superior / empate / inferior |
|---|---|---|---|---|---|---|
| detecção | auc_pr | lstm_forecast | zscore_local | +0.062 | [+0.012, +0.122] | 5 / 0 / 0 |
| detecção | auc_pr | lstm_forecast | lightgbm | +0.157 | [+0.063, +0.256] | 5 / 0 / 0 |
| detecção | auc_pr | lstm_classifier | zscore_local | -0.066 | [-0.143, +0.018] | 0 / 4 / 1 |
| detecção | auc_pr | lstm_classifier | lightgbm | +0.030 | [-0.045, +0.105] | 0 / 5 / 0 |
| localização | hr@1 | lstm_sum | zscore_global | +0.015 | [-0.093, +0.127] | 0 / 5 / 0 |
| localização | hr@3 | lstm_sum | zscore_global | +0.097 | [-0.012, +0.205] | 1 / 4 / 0 |
| localização | mrr | lstm_sum | zscore_global | +0.041 | [-0.040, +0.121] | 0 / 5 / 0 |
| localização | hr@1 | lstm_sum | zscore_local | +0.332 | [+0.248, +0.418] | 5 / 0 / 0 |
| localização | hr@3 | lstm_sum | zscore_local | +0.530 | [+0.432, +0.623] | 5 / 0 / 0 |
| localização | mrr | lstm_sum | zscore_local | +0.344 | [+0.283, +0.407] | 5 / 0 / 0 |
| localização | hr@1 | lstm_sum | prior | +0.223 | [+0.123, +0.325] | 5 / 0 / 0 |
| localização | hr@3 | lstm_sum | prior | +0.313 | [+0.193, +0.430] | 5 / 0 / 0 |
| localização | mrr | lstm_sum | prior | +0.254 | [+0.172, +0.335] | 5 / 0 / 0 |
| localização | hr@1 | lstm_top3 | zscore_global | +0.027 | [-0.080, +0.137] | 0 / 5 / 0 |
| localização | hr@3 | lstm_top3 | zscore_global | +0.090 | [-0.008, +0.190] | 1 / 4 / 0 |
| localização | mrr | lstm_top3 | zscore_global | +0.033 | [-0.046, +0.112] | 0 / 5 / 0 |
| localização | hr@1 | lstm_top3 | zscore_local | +0.343 | [+0.260, +0.427] | 5 / 0 / 0 |
| localização | hr@3 | lstm_top3 | zscore_local | +0.523 | [+0.430, +0.615] | 5 / 0 / 0 |
| localização | mrr | lstm_top3 | zscore_local | +0.337 | [+0.273, +0.402] | 5 / 0 / 0 |
| localização | hr@1 | lstm_top3 | prior | +0.235 | [+0.137, +0.335] | 5 / 0 / 0 |
| localização | hr@3 | lstm_top3 | prior | +0.307 | [+0.185, +0.423] | 5 / 0 / 0 |
| localização | mrr | lstm_top3 | prior | +0.246 | [+0.164, +0.328] | 5 / 0 / 0 |
