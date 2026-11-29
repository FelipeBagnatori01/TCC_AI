# Sensibilidade da referência do escore z local — Telecom (ADR 0025, exploratório)

Só o escore z local muda; a LSTM (normalização local de 60 min) e as explicações da E6 são as mesmas. 60 min é o protocolo oficial. IC de 95% por bootstrap.

## Escore z local

| Janela | AUC-PR agrupada | AUC-PR média por dobra | Alarmes falsos/h | HR@1 | MRR |
|---|---|---|---|---|---|
| 30 min | 0.35 [0.24; 0.49] | 0.44 [0.38; 0.63] | 16.02 [11.20; 21.33] | 0.04 [0.00; 0.11] | 0.24 [0.18; 0.30] |
| 60 min | 0.39 [0.27; 0.54] | 0.49 [0.42; 0.69] | 9.30 [6.56; 12.35] | 0.09 [0.02; 0.18] | 0.33 [0.26; 0.41] |
| 120 min | 0.35 [0.23; 0.51] | 0.48 [0.42; 0.67] | 10.35 [6.82; 14.45] | 0.18 [0.07; 0.29] | 0.38 [0.29; 0.47] |

## Comparações pareadas contra o escore z local de cada janela

Detecção: LSTM previsora menos escore z local (AUC-PR), média das 5 seeds e contagem superior/empate/inferior. Localização: XAI da previsora (seed explicada) menos escore z local, nas mesmas falhas (janelas-oráculo).

| Janela | Detecção (AUC-PR) | SHAP HR@1 | SHAP MRR | LIME HR@1 | LIME MRR |
|---|---|---|---|---|---|
| 30 min | +0.16 [0.05; 0.27] (5/0/0) | +0.38 [0.22; 0.53] superior | +0.37 [0.25; 0.48] superior | +0.40 [0.24; 0.56] superior | +0.37 [0.24; 0.48] superior |
| 60 min | +0.13 [0.01; 0.23] (4/1/0) | +0.33 [0.18; 0.49] superior | +0.28 [0.16; 0.40] superior | +0.36 [0.20; 0.51] superior | +0.28 [0.15; 0.40] superior |
| 120 min | +0.17 [0.04; 0.28] (5/0/0) | +0.24 [0.04; 0.44] superior | +0.22 [0.09; 0.36] superior | +0.27 [0.09; 0.44] superior | +0.22 [0.09; 0.36] superior |
