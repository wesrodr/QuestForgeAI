# Fase 5 — Experimento curto opcional

O treinamento opcional não foi iniciado. `nvidia-smi` mostrou outro processo Python com contexto CUDA na GTX 1650; ele não foi interrompido para evitar disputa pela GPU. Nenhum checkpoint foi alterado ou promovido.

Consequentemente, não foram avaliados o conjunto Gold por deleção, as métricas do piloto ou critérios de avanço. A etapa está registrada como **não executada**, não como falha do modelo.

Evidência: [`4_5_experimento_curto.json`](4_5_experimento_curto.json).
