# ADR 0025 — Sensibilidade da janela de referência do escore z local (exploratório)

- **Status:** aceito (2026-11-29), antes de qualquer execução com outra janela. Executado em 2026-11-29; resultado abaixo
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

## Adendo: localização da XAI contra o escore z local (2026-11-29, depois das execuções)

O plano previa só o `compare-e5`, que compara o escore z local com o ranqueamento **nativo** da LSTM. No Bank com 120 min, esse ranqueamento passou a empatar com o escore z local. Mas a afirmação da monografia é sobre a **XAI** da previsora (SHAP/LIME), que a E6 compara com o escore z local. Por isso foi acrescentado o comando `tcc-rca local-sensitivity` (`evaluation/sensitivity.py`). Ele faz o mesmo pareamento da E6, com as mesmas chaves, bootstrap e semente, contra o escore z local de cada janela. Com 60 min, precisa reproduzir exatamente a tabela da E6; caso contrário, a execução falha. A reprodução foi exata.

Esse pareamento foi decidido **depois** de ver o resultado do `compare-e5`. É relatado como complemento exploratório.

## Resultado

Tabelas: `reports/tables/sensibilidade_local_<sistema>.md|json`, `baselines_<sistema>_baselines_local{30,120}` e `lstm_vs_baselines_<sistema>_lstm__baselines_local{30,120}`. Nas execuções de 30 e 120 min, os outros métodos de detecção saíram idênticos aos da execução `baselines`; só mudaram o `zscore_local`, os seus limiares e a `localization_local`.

| Sistema | Janela | AUC-PR z local | HR@1 z local | LSTM − z local (detecção, 5 seeds) | SHAP − z local (HR@1) |
|---|---|---|---|---|---|
| Telecom | 30 | 0,35 | 0,04 | +0,16, superior em 5 | +0,38, superior |
| Telecom | **60** | 0,39 | 0,09 | +0,13, superior em 4 e empate em 1 | +0,33, superior |
| Telecom | 120 | 0,35 | 0,18 | +0,17, superior em 5 | +0,24, superior |
| Bank | 30 | 0,29 | 0,00 | +0,06, superior em 5 | +0,48, superior |
| Bank | **60** | 0,33 | 0,11 | +0,02, empate em 5 | +0,38, superior |
| Bank | 120 | 0,35 | 0,28 | −0,00, empate em 5 | +0,21, superior |

**Leitura:**
- **Detecção:** as conclusões não dependem da janela. No Telecom, a previsora supera o escore z local com 30, 60 e 120 min. No Bank, empata com 60 e com 120 min e supera com 30 min.
- **Localização:** a XAI da previsora (SHAP e LIME, HR@1 e MRR) supera o escore z local nas três janelas e nos dois sistemas. A vantagem diminui com 120 min, que é a melhor janela para o próprio escore z local (no Bank, HR@1 de 0,11 para 0,28).
- **Alarmes falsos:** com 120 min, a taxa de alarmes falsos do escore z local sobe no Bank (4,8 → 8,3 por hora). Com 30 min, sobe no Telecom (9,3 → 16,0 por hora).
- **Decisão 6:** nada mudou. Os 60 min continuam o protocolo oficial.
