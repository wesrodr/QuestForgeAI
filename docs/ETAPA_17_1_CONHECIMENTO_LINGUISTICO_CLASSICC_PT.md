# Etapa 17.1 — aquisição e preparação do ClassiCC-PT

**Data:** 29/11/2026  
**Estado:** aquisição parcial em quarentena; nenhum uso de treinamento autorizado.

## Fonte e decisão de uso

A página oficial do [ClassiCC-PT](https://huggingface.co/datasets/ClassiCC-Corpus/ClassiCC-PT) descreve um conjunto Parquet com 96.975.210 linhas e campos `text`, `id`, `url`, `edu_score`, `stem_score` e `toxic_score`. A página de arquivos informa aproximadamente 165 GB. Esses valores descrevem a fonte; não são dados baixados pelo QuestForge nesta etapa.

O cartão não apresenta campo nem seção de licença. A publicação associada ([artigo](https://doi.org/10.5753/jbcs.2025.5788), [preprint](https://arxiv.org/abs/2509.08824)) tem sua própria licença, que não estabelece por si só os direitos sobre os documentos coletados do Common Crawl. Foram adquiridos 76 candidatos, mas todos permanecem em `raw/` como quarentena; corpus definitivo, split de treino/validação e probe não foram criados. A opção `--license-review-reference` é uma declaração manual do operador, não uma validação legal automática; deve apontar para termos aplicáveis aos registros de origem, e não apenas para o artigo.

Há números divergentes na própria fonte: o Hub informa 96,98 milhões de linhas e cerca de 165 GB; o cartão menciona aproximadamente 120 bilhões de tokens no resumo e, em outra seção, cerca de 106 milhões de documentos/125 bilhões de tokens medidos com o tokenizer Llama 2. Foram mantidos como alegações distintas, sem reconciliação. Os scores são tratados como valores de regressão, não probabilidades; a prévia inclui valores fora de 0–5.

## Implementação

`experiments/classicc_pt_pipeline.py` oferece comandos de metadados, aquisição incremental, auditoria, preparação e probe. A aquisição seleciona shards distribuídos e lê Parquet por HTTP Range usando PyArrow; rejeita respostas que não respeitem `206 Partial Content` e valida `Content-Range`. O padrão é 1 milhão de tokens acumulados, 25.000 linhas por execução, 512 MiB transferidos por execução, 1 GiB cumulativo para o arquivo local de candidatos, 15 minutos por execução e reserva de 20 GiB livres. O cache foi ampliado de 2 para 16 blocos de 256 KiB por shard (até 32 MiB para oito shards) para evitar releituras de intervalos; a redução de tráfego precisa ser confirmada na próxima execução, pois a rede desta sessão permaneceu bloqueada. O estado registra revisão, seleção e cursores por shard. A retomada aborta se revisão ou seleção de shards mudar.

Os textos passam por NFC, extração HTML local, filtragem de tamanho/idioma heurístico, sinais de navegação/repetição, dados pessoais aparentes e vocabulário ofensivo. A deduplicação não rejeita mais apenas por `id`: URL canônica e hash normalizado identificam duplicatas exatas; linhas novas recebem chave `revisão:shard:índice`. IDs repetidos são contados e comparados por hash, preservando texto distinto. A comparação com os `.txt` locais é somente leitura. O detector antigo de telefone/CPF era amplo; agora CPF exige dígitos verificadores válidos e telefone exige uma sequência plausível associada a contexto explícito ou, sem contexto, prefixo internacional formatado. Email continua sinalizado. Os textos antigos rejeitados não existem para auditoria retrospectiva; no próximo replay o pipeline registra comparação antiga/nova sem persistir texto rejeitado. U+FFFD e NUL passam a ter contadores separados. Scores têm distribuição auditada antes de qualquer filtro por percentil; variante e estilo são heurísticas locais.

A contagem utiliza exclusivamente o byte-BPE próprio do QuestForge, versão `questforge-byte-bpe-v1`, vocabulário 4.096 em `artifacts/etapa_11_4_2026-11-26/tokenizer_bpe_4096.json`. O tokenizador é carregado apenas para contagem. A divisão determinística por grupo é 98% treino/2% validação, seed 1701; janelas não atravessam documentos e o padding é mascarado. O conjunto de teste de missões não é aberto.

`requirements-classicc.txt` fixa apenas `huggingface_hub==2.5.0` e `pyarrow==26.0.1`, as dependências opcionais da aquisição Parquet. Nenhuma dependência foi instalada nesta etapa.

## Aquisição 17.1 e diagnóstico 17.1.1

- Ambiente observado: Python 3.14.4; PyTorch 2.14.1+cu130; PyArrow 26.0.1; huggingface_hub 2.5.0; espaço livre informado: 172.315.844.608 bytes.
- Aquisição manual concluída antes desta auditoria: **25.000 examinados, 76 candidatos, 75.108 tokens**, 94.596.622 bytes transferidos, 304,26 s, 171.979.235.328 bytes livres no início. Aproveitamento 76/25.000 = **0,304%**. Licença `missing_or_unverified`, `training_permitted=false`, `quarantine_only=true`.
- O snapshot local fornece revisão `5d33e811a4ee51c9fb2385f85615db3bcb88eb79`, oito shards e 3.125 posições consumidas por shard. A soma bate exatamente com as 25.000 examinadas. O código anterior limitava `examined_total` ao padrão 25.000, impedindo que repetir o mesmo comando avançasse; corrigido para cota por execução. A revisão e os shards fixos são validados na retomada.
- O maior bloqueio de aceitação foi a rejeição rígida por `id`: 18.788 linhas. O cartão oficial mostra campo `id` de 52 caracteres e exemplo com prefixo de snapshot Common Crawl, mas não declara unicidade. A inspeção do código não encontrou erro evidente de iteração; foi criado teste offline com dois row groups e retomada em offset. Os 76 candidatos armazenados têm 76 IDs, URLs e hashes distintos. Como o conteúdo das linhas rejeitadas não foi retido, não é possível determinar quantos IDs repetidos eram textos diferentes. A migração preservou 76 candidatos, guardou backup e marcou as 25.000 posições para replay sem descarte por ID.
- Os detectores antigos marcaram 2.662 textos (10,648%) como possíveis dados pessoais, mas o contador não separava email, CPF e telefone. Padrões genéricos de telefone e CPF podem capturar sequências comuns. No subconjunto dos 76 candidatos preservados, detectores antigo/novo marcaram 0 e os 76 continuam válidos sob a limpeza atual; isso não estima falsos positivos entre os rejeitados. A próxima aquisição compara ambos os sinais em cada mesma linha, sem gravar seus textos rejeitados, e discrimina U+FFFD/NUL.
- Foram também registradas 1.081 rejeições combinadas por U+FFFD ou NUL; a métrica histórica não permite separá-los. U+FFFD não prova sozinho uma falha real de codificação; a nova métrica os distingue sem tratar texto rejeitado como prova de codificação inválida.
- Custo observado: 3.783,9 bytes transferidos por linha examinada e aproximadamente 82,2 linhas/s. O cache passou de 2 para 16 blocos por shard; espera-se reduzir releituras, mas não houve novo acesso à rede para medir. A amostragem mantém oito shards para diversidade; reduzir shards pode diminuir requisições de metadados, mas não se afirma economia de bytes sem medição.
- Os limites de tokens, transferência, tempo e armazenamento não foram atingidos; a execução parou no teto de linhas. Não há prova local, nesta sessão, de que retomadas já tenham atingido 1M tokens. Com a cota agora por execução, cursor retomável, replay e alvo absoluto acumulado, repetir o comando pode avançar até a meta, salvo esgotamento do corpus/limites ou bloqueio de rede.
- Os registros permanecem exclusivamente em quarentena. O tokenizador, pesos e checkpoint `questforge_pretraining_best_010000.pt`, corpus literário local e conjunto de teste reservado não foram modificados ou usados. Não houve treino com ClassiCC nem atualização de pesos do projeto, instalação, commit ou push. A suíte geral inclui testes sintéticos que executam alguns passos/backward em modelos temporários; nenhum desses estados é salvo em checkpoint do projeto.
- Backup anterior à migração: `dataset/external/classicc_pt/metadata/backups/17_1_1_prechange/`. SHA-256 do `candidates.jsonl` antes/depois: `5044b50059579a148fc25773d9294115d14e2efad7dfffb32f579c0aa72b3f59`.

## Testes e uso

Testes offline específicos: 16/16 passaram, incluindo CPF com checksum, falso positivo de telefone não contextual, retenção de conteúdo distinto com ID igual, offsets entre row groups e retomada integrada em duas execuções com cota por execução. A auditoria comparativa reproduzível está em `artifacts/etapa_17_1_2026-11-29/audit_comparison_17_1_1.json`.

Suíte completa após as correções: 130 descobertos, 129 aprovados e 1 ignorado (testes da API dependem das bibliotecas instaladas no Docker). Os testes de treino presentes na suíte usam fixtures sintéticas e diretórios temporários.

Na raiz do repositório, em ambiente que já disponha das dependências fixadas:

```powershell
python -B experiments/classicc_pt_pipeline.py metadata
python -B experiments/classicc_pt_pipeline.py acquire --target-tokens 1000000 --max-documents 25000 --max-transfer-bytes 536870912 --max-disk-bytes 1073741824 --max-seconds 900 --shards 8 --batch-size 64 --progress-every 500 --range-cache-blocks 16
python -B experiments/classicc_pt_pipeline.py audit
python -B experiments/classicc_pt_pipeline.py prepare --target-tokens 1000000 --seed 1701
```

Repetir a linha `acquire` retoma os offsets e examina até 25.000 linhas adicionais por execução; `[ClassiCC]` mostra progresso a cada 500. Os primeiros 25.000 offsets serão reavaliados na próxima execução para recuperar textos anteriormente descartados apenas por ID. O comando não instala pacotes. A preparação sem referência de licença permanece em quarentena; não execute probe/treino até resolver os termos aplicáveis aos registros.

## Arquivos

- Implementação: `experiments/classicc_pt_pipeline.py`
- Testes: `backend/tests/test_classicc_pt_pipeline.py`
- Proveniência e estado: `dataset/external/classicc_pt/README.md`, `manifest.json` e `metadata/source_status.json`
- Dependências opcionais: `requirements-classicc.txt`
- Resumo verificável sem dados: `artifacts/etapa_17_1_2026-11-29/acquisition_status.json`
