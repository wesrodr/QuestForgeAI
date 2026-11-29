# Etapa 17.5 — preparação integrada dos datasets V4

**Data:** 29/11/2026. **Status:** piloto local concluído; nenhum treinamento foi executado.

## Implementação

O pipeline reutilizável está em `experiments/prepare_v4_corpora.py`. Ele usa leitura Parquet em batches, leitura incremental do JSON array Historinhas, normalização NFC, limpeza local de HTML/entidades e controles, heurística local de português, filtros conservadores de PII, deduplicação SHA-256 do texto normalizado e, em Historinhas, SimHash LSH com distância de Hamming ≤3. Cada fonte tem limite de documentos e tokens e estado de retomada. Para retomar uma execução, informe seu diretório com `--output-dir`; `--new-run` cria uma pasta nova. Nenhuma dependência foi instalada.

A mistura de pré-treino é um índice por documento, não uma cópia concatenada do conteúdo. Cada referência identifica arquivo e linha, split, hash, licença e transformações que precisam ser aplicadas no carregamento. A função `iter_pretraining_corpus(split, run_dir)` resolve essas referências e valida os hashes. O corpus mistura Literatura, Wikipedia e Historinhas; não fixa proporções antes da disponibilidade ser revista. O Aya, Historinhas condicionadas e missões autorais ficam em três tarefas supervisionadas separadas.

O byte-BPE autoral `questforge-byte-bpe-v1`, vocabulário 4.096, foi carregado do snapshot existente `artifacts/etapa_11_4_2026-11-26/tokenizer_bpe_4096.json` (SHA-256 `70c1b9c2c6cc73205498b1e0479f963a23ec6bbebc227a329d4a0b1b7da8ae72`). Não foi alterado. A janela informada é 256 tokens; não há truncamento. Os manifestos marcam documentos/p pares que exigem janelamento. O futuro consumidor de treino precisa respeitar esse sinal; as saídas desta etapa não iniciam treino.

## Inventário, licenças e piloto

| Fonte | Registros brutos | Examinados | Aceitos | Rejeitados / duplicados | Tokens QuestForge | Bytes processados | Tempo | Licença declarada e uso nesta etapa |
|---|---:|---:|---:|---:|---:|---:|---|
| Literatura brasileira preparada | 162 TXT, 81 obras únicas | 81 obras | 69 treino + 12 validação | 81 cópias exatas já deduplicadas na etapa anterior; 0 rejeitadas agora | 6.766.512 | 23.327.000 corpus existente; índice V4 58.457 | incluída nos 48,69 s totais; sem cronômetro próprio | CC0/domínio público segundo o manifesto anterior; divisões por obra preservadas |
| Wikipedia-PT | 1.103.446 linhas em 6 Parquet | 15 | 14 (13 treino, 1 validação) | 1 curta; 0 duplicadas | 107.332 | 320.392 JSONL | 0,61 s | CC BY-SA 3.0/GFDL conforme README local; manter atribuição e obrigações share-alike |
| Historinhas | 1.255.240 objetos no JSON | 199 | 199 (173 treino, 26 validação) | 0 no piloto; SimHash LSH ativo | 100.118 | 450.955 JSONL | 5,03 s | Apache-2.0 declarado no README local |
| Aya Dataset PT | 8.997 treino + 250 teste | 8.997 treino | 7.790 (7.637 treino, 153 validação) | 1.052 pares inválidos/longos; 3 PII; 152 duplicações | 856.523 | 5.490.312 JSONL | 11,14 s | Apache-2.0 declarado; `user_id` não foi lido nem exportado; teste reservado |
| Missões QuestForge | 500 (400/50/50) | 450 treino/validação | 400 treino + 50 validação | 0; 50 teste reservadas | 67.623 | 367.312 JSONL | incluídas nos 48,69 s totais; sem cronômetro próprio | Conteúdo autoral interno; divisão/famílias oficiais preservadas |
| ClassiCC-PT | 1.671.987 linhas no Parquet local; 76 candidatos já existentes | 0 linhas de texto | 0 | não aplicável; estado original preservado | 0 | não copiado | 0 s de preparação; footer/hash somente na auditoria de integridade | Licença ausente/não verificada; quarentena, não elegível para treino |

As licenças acima são as declarações encontradas nos cartões/manifestos locais, não um parecer jurídico. A Wikipedia exige atenção especial à atribuição/share-alike na redistribuição. A atribuição do Aya à versão filtrada do dataset original deve permanecer no material derivado. ClassiCC continua totalmente excluído. O hash dos 76 candidatos ClassiCC permaneceu `5044b50059579a148fc25773d9294115d14e2efad7dfffb32f579c0aa72b3f59`.

O campo `language_code` real do Aya é `por` (não `pt`); o filtro foi corrigido para aceitar o código ISO observado e a descrição `Portuguese`, além de conferir conteúdo com heurística portuguesa local. Os 250 registros de teste não foram decodificados; seu checksum foi conferido em bytes usando metadados LFS locais. Nos pares aceitos, a coluna `user_id` foi excluída da leitura.

O corpus integrado de pré-treino tem **294 documentos únicos** e **6.973.962 tokens**: 6.174.418 treino e 799.544 validação. Os valores são disponibilidade do piloto, não proporções recomendadas. A mistura não replica os textos; usa índices de fontes. O piloto supervisionado possui 7.790 pares Aya, 199 histórias condicionadas (atributos existentes, sem preencher campos ausentes) e 450 missões autorais.

Para a literatura, foram redigidos 45 literais de e-mail residual na transformação declarada pelo índice; os TXT preexistentes não foram modificados nem copiados. **O consumidor deve aplicar `text_transformations` antes de usar o texto e validar o hash normalizado.** Os e-mails vinham de rodapés editoriais; não descartamos obras inteiras por esse motivo. Nenhum CPF/telefone de alta confiança permaneceu nos candidatos aceitos.

O tokenizador é byte-level e faz round-trip UTF-8 exato. O relatório registra incompatibilidade com a janela 256 sem truncar. Em particular, 542 pares Aya de treino e 10 de validação excedem a janela e precisam de suporte do treinador a janelas; o dado não deve ser truncado silenciosamente. O corpus autoral, nesta amostra, cabe na janela com o prompt de tarefa.

## Integridade, desempenho e limitações

Os seis Parquet Wikipedia, o texto alternativo Wikipedia (não usado para evitar uma cópia paralela), o JSON Historinhas e os dois Parquet Aya tiveram tamanho e SHA-256 iguais aos metadados LFS locais. As partições Parquet foram verificadas por esquema e footer. O Parquet ClassiCC tem 2.844.570.076 bytes e footer/schema legíveis, mas os metadados locais capturados não trazem hash LFS esperado; seu SHA-256 observado está em `download_integrity.json` e não é apresentado como verificação contra origem. O manifesto dos splits autorais bate com o SHA-256 do dataset.

A execução total levou **48,69 s**. Medições por fonte disponíveis: Wikipedia 0,61 s (15 registros), Historinhas 5,03 s (199 registros, incluindo a contagem de registros brutos), Aya 11,14 s (8.997 registros); literatura foi processada dentro do total e não foi cronometrada isoladamente. A barra de progresso do Aya reportou aproximadamente 807–930 linhas/s e espaço livre observado de aproximadamente 165,2 GB. Os limites de 100.000 tokens por fonte de texto são metas verificadas após documento inteiro: Wikipedia terminou em 107.332 e Historinhas em 100.118, sem truncar documentos.

A qualidade é auditável por motivos de rejeição, hashes, idioma heurístico, requisitos de janela e divisão. PII/idioma são filtros heurísticos locais, sem classificador externo. Não há avaliação semântica/gramatical humana neste trabalho. O SimHash foi aplicado somente dentro de Historinhas; encontrou zero semelhantes no trecho do piloto. Não reivindicamos deduplicação semântica ampla. A Wikipedia tem só 14 documentos no piloto e a validação ainda é pequena; expanda antes de estabelecer mistura ou treino. A licença de Historinhas depende da declaração local; confirme a procedência/versionamento antes de redistribuir.

## Verificações

- `py_compile` do pipeline: aprovado.
- `backend.tests.test_v4_corpus_preparation`: 9 testes aprovados (inclui retomada incremental e splits autorais em diretório temporário).
- `backend.tests.test_classicc_pt_pipeline`: 16 testes aprovados.
- Validação de artefatos: 13 JSONL válidos; zero sobreposição de hash entre treino/validação em Wikipedia e Historinhas; zero sobreposição de famílias autorais; 400/50 missões; zero linhas ClassiCC; round-trip BPE aprovado.
- Não foi executada a suíte integral do projeto: alguns testes fazem otimização/backprop em temporários, fora do escopo de uma etapa expressamente sem treinamento.
- Nenhum dataset bruto, tokenizador, checkpoint, modelo, serviço externo ou rede foi alterado/utilizado para classificar.

Relatórios, configuração, integridade e índices: `dataset/processed/v4/etapa_17_5_pilot_2026-11-29_20261129_124738/`. Os JSONL com conteúdo estão no `.gitignore`; manifeste e relatórios permanecem locais para revisão/versionamento seletivo.

## Retomada e expansão

No PowerShell, na raiz do projeto, expanda a execução existente (não recomeça o pré-processamento já registrado):

```powershell
python experiments/prepare_v4_corpora.py --output-dir dataset/processed/v4/etapa_17_5_pilot_2026-11-29_20261129_124738 --max-tokens-per-source 500000 --max-documents-per-source 20000 --max-aya-pairs 8997
```

Para um piloto isolado em nova pasta, use `--new-run` no lugar de `--output-dir`. Não há comando de treinamento nesta etapa.
