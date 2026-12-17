# ADR 0026 — Diagnóstico do treinamento das LSTMs: acurácia por época e matriz de confusão

- **Status:** aceito (2026-12-17)
- **Data:** 2026-12-17
- **Etapa:** complemento da E5 (RQ1), pedido pela banca de avaliação da monografia

## Contexto

A banca pediu que a monografia mostrasse "a evolução do aprendizado (treinamento) dos modelos, principalmente das LSTMs", e o autor pediu gráficos de **acurácia por época** nos conjuntos de treino e validação e a **matriz de confusão** da LSTM previsora. A E5 (ADR 0015) gravou em `runs.json` só a perda de treino e de validação de cada época. Não gravou nenhuma métrica de classificação por época. A matriz de confusão pode ser montada a partir dos escores de teste já salvos (`test_window_scores.parquet`), mas nunca foi tabelada.

## Decisões

1. **Nada é selecionado aqui.** O diagnóstico descreve os modelos da E5 e não muda nenhuma escolha (configuração, época, limiar, evidências do agente).
2. **Retreino só da semente 0** de cada dobra, com a seleção, as sementes e os dados da E5 (`tcc-rca lstm-diagnostics`, mesma configuração `configs/experiment/lstm.yaml`). O treino é determinístico. As perdas retreinadas **têm de ser iguais** às do `runs.json` da E5 (tolerância 1e-6), e a execução falha se não forem. Assim as curvas descrevem os mesmos modelos que a E5 avaliou.
3. **Gancho por época** (`on_epoch`) em `train_forecaster` e `fit_window_classifier`. Ele recebe o modelo em modo de avaliação depois da perda de validação de cada época. Não treina e não sorteia números. Um teste verifica que o histórico é idêntico com e sem o gancho.
4. **Acurácia por época = acurácia no limiar do protocolo.** A cada época:
   - a previsora (com a escala de erro ajustada nas janelas normais de treino, como na E5) e a classificadora pontuam todas as janelas **rotuladas** de treino e de validação;
   - o limiar sai de `choose_threshold` no dia de validação: melhor F1 ou, sem falhas na validação, o quantil 0,99 das janelas normais. É a mesma regra da E5, aplicada como se o treino parasse naquela época.

   Para a previsora, as janelas de falha do treino nunca foram vistas no ajuste, que só usa janelas normais.
5. **Acurácia ao lado da referência "sempre normal"** (1 − taxa de positivos). Com classes desbalanceadas, a acurácia sozinha engana.
6. **Médias da figura.** A média por época considera só as dobras ainda em treino naquela época, porque a parada antecipada encerra dobras em épocas diferentes. A acurácia exclui as dobras cuja validação não tem falha (uma no Telecom, uma no Bank). Nelas o limiar é um quantil das janelas normais de validação, e a acurácia de validação fica fixa por construção. É o mesmo critério da busca de hiperparâmetros.
7. **Matriz de confusão** no teste: alarme × rótulo nas janelas rotuladas de todas as dobras, por semente, com o limiar da E5. A precisão e a revocação calculadas dela têm de ser iguais às da tabela da E5, e a execução falha se não forem. A monografia mostra a semente 0, e a tabela guarda as cinco.
8. **Saída:** `reports/tables/lstm_diagnostico_<sistema>_lstm.json`, que guarda as curvas, as matrizes, o número de séries mantidas e as janelas por dobra. Esse arquivo alimenta, por `thesis-assets`, as figuras `treino_lstm_*` e as tabelas `matriz_confusao` e `series`. Os itens novos ficam no fim das listas para não renumerar os já citados. O passo entra no nível `principal` do `reproduce`.

## Consequências

- A reexecução reproduziu exatamente as perdas da E5 nos dois sistemas (diferença máxima 0,0).
- A acurácia não muda nenhum resultado nem nenhuma conclusão. Ela só documenta o treinamento.
