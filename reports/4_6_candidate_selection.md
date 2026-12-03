# Fase 6 — Seleção limitada de candidatas neurais

O validador pode rejeitar ausência de âncora contextual (`context_input_mismatch`). A rota tenta no máximo oito sementes candidatas determinísticas, usando primeiro a seed solicitada, e encerra na primeira aceita. O contexto permanece fixo no pedido e vem apenas do split de treino. Nenhum campo é completado por código simbólico. Se todas falharem, a saída é marcada como inválida.

No smoke de **3 solicitações** com seeds novas foram geradas **3 candidatas**, todas aceitas na primeira tentativa (3/3). Latências observadas: média aproximada de **6.492 ms**, mínimo **5.255 ms**, máximo **7.612 ms**. Essa amostra pequena não mede qualidade geral.

Testes unitários cobrem rejeição seguida de aceitação, teto de oito tentativas e saída inválida após falha de todas as candidatas. Evidências: [`4_6_candidate_selection.json`](4_6_candidate_selection.json) e [`4_6_candidate_selection_runs.json`](4_6_candidate_selection_runs.json).
