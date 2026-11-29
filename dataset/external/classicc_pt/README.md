# ClassiCC-PT — aquisição condicionada e quarentena

Fonte declarada: [ClassiCC-Corpus/ClassiCC-PT no Hugging Face](https://huggingface.co/datasets/ClassiCC-Corpus/ClassiCC-PT).

## Situação desta cópia

Aquisição parcial: 25.000 linhas examinadas em oito shards da revisão `5d33e811a4ee51c9fb2385f85615db3bcb88eb79`; 76 candidatos/75.108 tokens foram mantidos em `raw/` como quarentena. Foram transferidos 94.596.622 bytes em 304,26 segundos. O registro oficial descreve Parquet, 96.975.210 linhas e aproximadamente 165 GB. Os campos são `text`, `id`, `url`, `edu_score`, `stem_score` e `toxic_score`.

O cartão do dataset não apresenta metadado de licença. A licença CC BY 4.0 localizada na publicação científica se refere à publicação, não concede automaticamente direitos sobre os documentos de Common Crawl. Por isso, o pipeline grava futuras aquisições somente em raw/ como quarentena e produz futuras divisões em processed/quarantine/. Só cria processed/train.jsonl e processed/validation.jsonl quando a pessoa responsável fornecer referência de uma revisão de licença. Não executar o pré-treinamento sem autorização de uso confirmada.

Os scores não são tratados como probabilidades. A documentação do conjunto os associa a classificadores de regressão com rótulos de 0–5, mas a prévia do Hub mostra valores fora desse intervalo; a auditoria local deve preceder qualquer corte.

## Comandos

Na raiz do repositório, com huggingface_hub e pyarrow instalados no ambiente isolado:

    python -B experiments/classicc_pt_pipeline.py metadata
    python -B experiments/classicc_pt_pipeline.py acquire --target-tokens 1000000 --max-documents 25000 --max-transfer-bytes 536870912 --max-disk-bytes 1073741824 --max-seconds 900 --shards 8 --batch-size 64 --progress-every 500 --range-cache-blocks 16
    python -B experiments/classicc_pt_pipeline.py audit
    python -B experiments/classicc_pt_pipeline.py prepare --target-tokens 1000000 --seed 1701

prepare sem --license-review-reference mantém os arquivos em quarentena. Depois de documentar a licença e revisar a proveniência, a pessoa responsável pode fornecer uma referência verificável e preparar a divisão liberada:

    python -B experiments/classicc_pt_pipeline.py prepare --target-tokens 1000000 --seed 1701 --license-review-reference "URL ou identificador da autorização revisada"

`--max-documents` limita cada execução a 25.000 linhas, não o acumulado. Repetir o mesmo comando retoma os offsets por shard e mantém o alvo de tokens como total absoluto. A revisão e a lista de shards precisam permanecer iguais. A migração 17.1.1 preservou os candidatos, guardou backup do estado anterior e marcou os primeiros 25.000 offsets para reprocessamento sem a antiga deduplicação dura por ID. URLs canônicas e hashes de conteúdo determinam duplicatas; ID é proveniência e colisões são contabilizadas. Aumente o alvo absoluto para 5.000.000 e depois 10.000.000 apenas após alcançar a etapa anterior e revisar licença, transferência e espaço.

A sondagem de batch usa o checkpoint local de pré-treinamento em modo eval() e inference_mode(), sem optimizer, backward ou atualização de pesos:

    python -B experiments/classicc_pt_pipeline.py probe --split train --batch-size 4 --license-review-reference "URL ou identificador da autorização revisada"

## Preservação e proveniência

raw/, processed/, backups e caches são ignorados pelo Git. Os manifestos e `source_status.json` são versionáveis. Novos registros preservam ID, URL, revisão, shard, índice da linha, chave composta de origem, hash, scores e contagem de tokens. O byte-BPE QuestForge de 4.096 entradas é carregado só para contagem e não é modificado. A revisão e os 76 candidatos continuam em quarentena: `training_permitted=false`.

Comparação da migração: no lote antigo, 18.788 rejeições foram atribuídas à repetição de ID e 2.662 ao detector PII amplo. Os textos rejeitados não foram preservados, então não é possível medir retrospectivamente as colisões de ID nem decompor esses PII em email/CPF/telefone. Nos 76 candidatos aceitos, IDs/URLs/hashes são todos distintos e nenhum foi sinalizado pelos detectores PII antigo ou novo. A retomada agora compara ambos os detectores sem gravar textos rejeitados e separa U+FFFD de NUL. Métricas e limites da comparação estão em `artifacts/etapa_17_1_2026-11-29/audit_comparison_17_1_1.json`. Suíte completa local: 130 testes, 129 passaram e um foi ignorado.

Consulte docs/ETAPA_17_1_CONHECIMENTO_LINGUISTICO_CLASSICC_PT.md antes de qualquer treinamento.
