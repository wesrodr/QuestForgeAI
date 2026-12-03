# Fase 1 — Preservação e inventário Git

- Branch: `v5-development`; branch `main` preservada. Commit de base: `09f8135`.
- Antes da publicação, pause a sincronização do OneDrive. O working tree está dentro de `OneDrive/Desktop`; não foi observado erro de lock ou arquivo em uso nesta inspeção.
- `git status` continha alterações acumuladas das Etapas V5.8. Nenhum arquivo de ambiente virtual, cache, `.env`, credencial ou base local do MLflow apareceu no conjunto elegível para Git.
- Há 14 checkpoints V5, total de 1.263.345.058 bytes, e um checkpoint pequeno do Planner V2 (20.141 bytes) já versionado no Git. Os checkpoints V5 de missão têm aproximadamente 90.235.079 bytes cada (90,24 MB decimais), acima do limite aproximado de 90 MB; nenhum peso novo entra no Git.
- Os pesos, tokenizer e datasets protegidos estão em saídas/pointers DVC. O DVC 3.67.1 reportou `Cache and remote 'v5_local' are in sync`; remote é filesystem local irmão do projeto, não um serviço público. Seu conteúdo tem aproximadamente 1.426.717.832 bytes.
- SHA-256 de checkpoints, tokenizer, Bronze, Silver, Gold e procedência estão em [`hashes_4_1.json`](hashes_4_1.json). O Gold foi lido byte a byte somente para integridade; suas partições não foram desserializadas para este relatório.
- A revisão final do índice passou (`git diff --cached --check`; nenhum arquivo staged acima de 90 MB). Commit `934a5b29a2784cb701b1e5d167a9e0ae9361bd14`, tag `v5.8-4.1`; ambos enviados ao `origin/v5-development`. Não foi feito merge com `main`.
