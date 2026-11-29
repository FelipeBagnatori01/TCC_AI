# ADR 0025 — Sensibilidade da janela de referência do escore z local (exploratório)

- **Status:** aceito (2026-11-29), antes de qualquer execução com outra janela
- **Data:** 2026-11-29
- **Etapa:** complemento da E4/E5 (RQ1, RQ2), pedido na revisão da monografia

## Contexto

O escore z local (ADR 0013, ADR 0014) compara cada KPI com a mediana e o desvio dos **60 minutos anteriores do mesmo dia** (`tasks.precursor.local_window_minutes`). A mesma referência é usada:
- pelo baseline `zscore_local` de detecção e localização (E4);
- pela normalização `local` da LSTM (E5), que venceu a busca nos dois sistemas.

O tamanho de 60 min foi fixado quando o método entrou, depois de ver a saturação do escore global no Bank (ameaça nº 8), e nunca foi ajustado. Uma revisão da monografia (2026-11-29) pediu a justificativa. O autor decidiu medir a sensibilidade.

**A pergunta surgiu depois de ver os resultados do teste.** Por isso esta é uma **análise exploratória**: tudo abaixo foi fixado antes das execuções, e nada é ajustado depois.

## Decisões

1. **Janelas medidas:** 30 e 120 minutos (metade e o dobro), além dos 60 min oficiais, que continuam sendo o resultado principal.
2. **Só o baseline `zscore_local` é reexecutado.** A execução de baselines inteira roda com a janela trocada (`configs/experiment/baselines_local30.yaml` e `baselines_local120.yaml`), mas só o `zscore_local` (detecção) e a localização `localization_local` dependem da janela. Os demais métodos servem de verificação: devem sair idênticos à execução `baselines`.
3. **A LSTM não é retreinada.** A normalização `local` da LSTM continua com 60 min. Retreinar a LSTM com outra janela seria uma nova busca de hiperparâmetros feita depois do teste.
4. **Medidas:**
   - AUC-PR agrupada e média por dobra do `zscore_local`, com os IC 95%;
   - HR@1 e MRR da localização `zscore_local`;
   - comparação pareada da LSTM previsora (execução `lstm`, mesmas 5 seeds) contra o `zscore_local` de cada janela, pelo `compare-e5` com `lstm.compare_baselines_name` (campo novo; `null` mantém o pareamento pelo nome).
5. **Pergunta registrada:** o empate entre a LSTM previsora e o escore z local na detecção do Bank, e a vantagem da LSTM no Telecom e na localização, se mantêm com 30 e com 120 min? A resposta é relatada como está, nos dois sentidos.
6. **Nenhuma escolha principal muda**, seja qual for o resultado: a janela oficial, os pacotes de evidência, o agente e as tabelas principais ficam como estão. Escolher a janela pelo teste seria seleção no teste.

## Consequências

- Duas configurações novas, um campo de configuração (`lstm.compare_baselines_name`) e um teste.
- Quatro execuções de baselines (2 janelas × 2 sistemas), em CPU, e quatro comparações pareadas. Sem custo de API.
- O resultado é relatado na monografia como exploratório.

## Resultado

(preenchido após as execuções)
