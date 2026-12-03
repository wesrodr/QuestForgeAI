# Fase 4 — Testes, API real e artefatos

## Testes

A execução completa final executou **221 testes: 0 falhas, 0 erros e 56 skips**. Oito skips dependem de datasets/manifesto V4 arquivados, cuja recuperabilidade pelo backup foi verificada; os outros 48 são históricos ou aposentados e sinalizados.

## API local

Uvicorn em `http://127.0.0.1:8000`: health, model info, rota experimental, `/` e `/assets/app.js` retornaram HTTP 200. Run02 época 1 foi carregado (6.975.488 parâmetros; SHA-256 `6d8054f2cf90a933d7e657ce2c6af8b4f501ec6b6bda8aa5c763b439262879b1`). Mesmo pedido reproduziu texto, contexto e sementes candidatas; os tempos variam.

## Exemplo

Uma geração bruta real e não editada está em [`4_4_demonstracao.json`](4_4_demonstracao.json). Foi selecionada para demonstrar a API, não é amostra representativa nem revisão humana.

## DVC, Docker e interface

`dvc pull` foi testado em projeto temporário com cache independente. Recuperou 43 objetos (45 arquivos adicionados). SHA-256 do checkpoint recuperado conferiu: `6d8054f2cf90a933d7e657ce2c6af8b4f501ec6b6bda8aa5c763b439262879b1`. O remote continua local e não foi publicado externamente.

Docker não estava disponível: build, Compose e geração no container não foram executados. HTML e JS foram servidos; o helper visual do Windows não conseguiu acionar a geração. Portanto, API foi validada via HTTP, interação visual não.

Evidências: [`4_4_validacao_integracao.json`](4_4_validacao_integracao.json) e [`4_4_demonstracao.json`](4_4_demonstracao.json).
