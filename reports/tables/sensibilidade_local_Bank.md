# Sensibilidade da referência do escore z local — Bank (ADR 0025, exploratório)

Só o escore z local muda; a LSTM (normalização local de 60 min) e as explicações da E6 são as mesmas. 60 min é o protocolo oficial. IC de 95% por bootstrap.

## Escore z local

| Janela | AUC-PR agrupada | AUC-PR média por dobra | Alarmes falsos/h | HR@1 | MRR |
|---|---|---|---|---|---|
| 30 min | 0.29 [0.22; 0.36] | 0.30 [0.26; 0.39] | 5.71 [4.67; 6.84] | 0.00 [0.00; 0.00] | 0.17 [0.15; 0.18] |
| 60 min | 0.33 [0.26; 0.41] | 0.35 [0.30; 0.45] | 4.77 [3.85; 5.79] | 0.11 [0.06; 0.17] | 0.34 [0.29; 0.39] |
| 120 min | 0.35 [0.28; 0.44] | 0.37 [0.32; 0.48] | 8.26 [6.90; 9.72] | 0.28 [0.19; 0.36] | 0.48 [0.41; 0.54] |

## Comparações pareadas contra o escore z local de cada janela

Detecção: LSTM previsora menos escore z local (AUC-PR), média das 5 seeds e contagem superior/empate/inferior. Localização: XAI da previsora (seed explicada) menos escore z local, nas mesmas falhas (janelas-oráculo).

| Janela | Detecção (AUC-PR) | SHAP HR@1 | SHAP MRR | LIME HR@1 | LIME MRR |
|---|---|---|---|---|---|
| 30 min | +0.06 [0.01; 0.12] (5/0/0) | +0.48 [0.39; 0.57] superior | +0.45 [0.38; 0.51] superior | +0.45 [0.36; 0.54] superior | +0.42 [0.35; 0.48] superior |
| 60 min | +0.02 [-0.02; 0.07] (0/5/0) | +0.38 [0.28; 0.47] superior | +0.27 [0.20; 0.34] superior | +0.34 [0.25; 0.43] superior | +0.24 [0.17; 0.32] superior |
| 120 min | -0.00 [-0.06; 0.06] (0/5/0) | +0.21 [0.10; 0.32] superior | +0.14 [0.06; 0.21] superior | +0.17 [0.07; 0.28] superior | +0.11 [0.03; 0.18] superior |
