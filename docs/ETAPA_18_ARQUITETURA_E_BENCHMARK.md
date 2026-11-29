# Etapa 18 — arquitetura neural V4 e benchmark computacional

**Data:** 29/11/2026. **Status:** configurações implementadas e benchmark CUDA concluído; nenhum treinamento definitivo executado.

## Corpus, tokenizador e limites

O inventário foi lido do piloto `dataset/processed/v4/etapa_17_5_pilot_2026-11-29_20261129_124738/`; a preparação não foi refeita. A mistura de pré-treino tem 294 documentos e 6.973.962 tokens (6.174.418 treino, 799.544 validação). A disponibilidade de tokens é bastante desigual:

| Fonte de pré-treino | Documentos (treino/validação) | Tokens totais | Parcela dos tokens |
|---|---:|---:|---:|
| Literatura brasileira | 81 (69/12) | 6.766.512 | 97,03% |
| Wikipedia-PT | 14 (13/1) | 107.332 | 1,54% |
| Historinhas | 199 (173/26) | 100.118 | 1,44% |

O top 10% dos documentos concentra 23,61% dos tokens de literatura, 55,48% de Wikipedia (apenas 14 documentos) e 13,06% de Historinhas. A amostra de Wikipedia é pequena e concentrada. O número de documentos de literatura não representa seu peso: 81 obras longas contêm quase todo o texto.

| Tarefa supervisionada | Pares (treino/validação) | Tokens reportados | >256 tokens | >512 | >1024 | Comprimento máximo |
|---|---:|---:|---:|---:|---:|---:|
| Aya geral | 7.790 (7.637/153) | 856.523 | 552 | 85 | 2 | 1.276 |
| Historinhas condicionadas | 199 (173/26) | 120.145 | 199 | 177 | 0 | 890 |
| Missões QuestForge | 450 (400/50) | 67.623 | 0 | 0 | 0 | 236 |

Os comprimentos são os tokens registrados no manifesto/linha preparada, não uma estimativa por caracteres. Os comprimentos por documento de pré-treino são: literatura 81/81 acima de 1.024 (máx. 202.050); Wikipedia 12/14 acima de 256, 11 acima de 512 e 11 acima de 1.024 (máx. 32.432); Historinhas 199/199 acima de 256 e 83 acima de 512 (máx. 792). Logo, 256 cobre todas as missões autorais, mas não as histórias condicionadas; 512 cobre 98,9% dos exemplos Aya e todos os condicionados; 1.024 cobre todos os condicionados e 99,97% dos pares Aya. Nenhuma dessas janelas acomoda documentos de pré-treino inteiros: literatura e Wikipedia necessitam janelas deslizantes/chunks. Não se deve truncar silenciosamente uma resposta condicionada.

Os limites do script da Etapa 17.5 não significam número exato de saídas: `--max-tokens-per-source` é uma meta cumulativa de tokens aceitos para Wikipedia/Historinhas, conferida ao terminar cada documento, então pode ultrapassar o valor; `--max-documents-per-source` limita documentos aceitos cumulativos. `--output-dir` retoma os índices existentes e o maior limite continua de onde o contador `examined` parou, desde que o fingerprint da fonte não tenha mudado. `--new-run` cria outro diretório. `--max-aya-pairs` no código atual limita linhas brutas examinadas por chamada (não pares aceitos); o cursor de retomada Aya não está persistido, portanto aumentar um limite menor reexamina o início e não é expansão confiável. O piloto já varreu as 8.997 linhas de treino Aya; não foi refeito.

Fontes marcadas elegíveis pelos manifestos locais: literatura (CC0/domínio público declarado), Wikipedia (CC BY-SA 3.0/GFDL declaradas), Historinhas (Apache-2.0 declarado), Aya (Apache-2.0 declarado) e missões autorais internas. Isso não é revisão jurídica; respeitar atribuição/share-alike e procedência. ClassiCC-PT permanece excluído: 76 candidatos em quarentena, licença `missing_or_unverified`.

Foi carregado o snapshot existente `artifacts/etapa_11_4_2026-11-26/tokenizer_bpe_4096.json`: `questforge-byte-bpe-v1`, vocabulário 4.096 e IDs especiais `[TEMA]`–`[FIM]` em 256–264. O round-trip UTF-8 com acentos e tokens especiais passou; o estado do tokenizador do checkpoint V3 é idêntico ao snapshot. Os presets fixam 4.096 explicitamente porque o default legado de `MiniGPT` ainda aponta para o vocabulário de caracteres de 157 IDs.

## Arquiteturas e parâmetros

Foram adicionados presets parametrizáveis que constroem a classe `MiniGPT` existente; atenção causal, Pre-LN, resíduos e feed-forward 4x permanecem os componentes já implementados. V3/A/B compartilham embedding de entrada e projeção de saída (weight tying); o bias de saída é contado. Contagens obtidas tanto pela fórmula quanto por `sum(p.numel())`:

| Configuração | Camadas × dimensão × cabeças | Contexto | Vocabulário | Parâmetros reais |
|---|---|---:|---:|---:|
| Referência V3 | 6 × 256 × 8 | 256 | 4.096 | 5.857.280 |
| V4-A | 8 × 384 × 8 | 512 | 4.096 | 15.970.048 |
| V4-B | 8 × 512 × 8 | 512 | 4.096 | 27.583.488 |

O tamanho do embedding posicional faz os presets V4 terem 16.166.656 (A) e 27.845.632 (B) parâmetros quando construídos com contexto 1.024.

## Benchmark CUDA sintético

Executado em Python 3.14.4, PyTorch 2.14.1+cu130, CUDA 13.0, NVIDIA GTX 1650 de 4.294.639.616 bytes; duração 90,28 s. Cada caso teve um update de aquecimento e cinco updates medidos, com forward, cross-entropy, backward, clipping e AdamW; entradas e alvos aleatórios. As etapas forward/backward/AdamW também foram cronometradas separadamente em três amostras por arquitetura. Sem checkpoints/datasets carregados. O pico abaixo é `max_memory_allocated` medido pelo PyTorch, não a memória reservada pelo driver para desktop.

| Configuração | Parâmetros | Contexto | Batch | VRAM pico | Tokens/s | s/update | Situação | 1 passagem de 6,174M tokens* |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Referência V3 FP32 | 5.857.280 | 256 | 4 | 0,35 GiB | 12.307 | 0,0832 | estável | 8,4 min |
| V4-A FP32 | 15.970.048 | 512 | 4 | 1,29 GiB | 7.499 | 0,2731 | estável | 13,7 min |
| V4-B FP32 | 27.583.488 | 512 | 4 | 1,55 GiB | 5.479 | 0,3738 | estável | 18,8 min |

Batch 8 também completou em FP32: V3 0,62 GiB/16.736 tokens/s, V4-A 2,38 GiB/8.460 tokens/s e V4-B 2,76 GiB/6.139 tokens/s. É viável no ensaio isolado, mas V4-B deixa menos margem para processos gráficos e avaliação simultânea; batch 4 é o padrão operacional mais seguro.

| Precisão, batch 4 | V3: VRAM / tokens/s | V4-A: VRAM / tokens/s | V4-B: VRAM / tokens/s |
|---|---:|---:|---:|
| FP32 | 0,35 GiB / 12.307 | 1,29 GiB / 7.499 | 1,55 GiB / 5.479 |
| FP16 autocast + GradScaler | 0,29 GiB / 6.312 | 1,05 GiB / 2.765 | 1,27 GiB / 1.892 |

FP16 permaneceu finito nos casos medidos e reduziu VRAM, mas foi mais lento nessa GTX 1650/PyTorch; recomenda-se FP32, usando FP16 somente se a memória virar limitador. BF16 não foi presumido nem testado. Acumulação com microbatch 1 × 4 também permaneceu finita: V3 7.107, V4-A 6.883 e V4-B 5.290 tokens/s, versus batch 4 direto de 12.307, 7.499 e 5.479 tokens/s, respectivamente. Na prática, acumulação é uma alternativa de memória, não uma melhoria garantida de velocidade.

Probe batch 1/contexto 1.024 completou para A FP32 1,07 GiB/4.822 tokens/s e B FP32 1,25 GiB/3.882 tokens/s; FP16 usou 0,89/1,08 GiB e 2.040/1.526 tokens/s. Assim, contexto 1.024 é computacionalmente possível, mas os dados missionais já cabem em 512 quase integralmente e janelas longas custam velocidade. Todos os 31 casos registrados completaram sem OOM ou valores não finitos; 256/512/1024 foram testados nos regimes acima.

Perfil de etapas FP32, batch 4, média de três amostras (ms; backward estimado por diferença entre forward+backward e forward): V3 forward 16,40 / backward 28,11 / AdamW 11,72; V4-A 85,66 / 133,42 / 15,98; V4-B 112,18 / 189,37 / 25,19.

`*` Projeção de tempo puro de GPU para 6.174.418 tokens de treino a tokens/s sintéticos, sem carregamento de dados, validação, checkpoint, overhead do sistema ou repetição de épocas. Por milhão de tokens: V3 81 s, A 133 s, B 183 s. Três passagens estimadas: 25,1 / 41,1 / 56,4 min; orçamento real deve reservar margem para validação e janelas. Cinco updates por caso ainda constituem benchmark curto; não medem qualidade generativa nem sustentam promessa de duração exata.

## Checkpoints e decisão

O checkpoint V3 `checkpoints/etapa_11_4_2026-11-26/specialization_from_best_v3/questforge_specialization_from_best_v3_best_000600.pt` (72.053.253 bytes, passo 600) declara 6 camadas, dimensão 256, 8 cabeças, contexto 256, vocabulário 4.096 e embeddings amarrados. Seu estado carregou estritamente no preset V3; o tokenizador bate exatamente. Não é compatível estruturalmente com V4-A/B (camadas, dimensão e posições diferem). Não foi feito carregamento parcial, interpolação posicional ou sobrescrita. Checkpoints MiniGPT legados com vocabulário 157 e o planejador híbrido V2 de 3.850 parâmetros são modelos distintos, não se carregam nesses presets BPE.

**Recomendação operacional para a primeira V4: V4-A, FP32, batch 4, contexto 512, sem acumulação**. Ela suporta quase todos os exemplos supervisionados pertinentes, consome 1,29 GiB no ensaio e alcança 7.499 tokens/s. V4-B cabe em batch 4 e oferece mais capacidade, mas tem 73% mais parâmetros e menor throughput; com 294 documentos de pré-treino e só 400 missões de treino, não há evidência de que o aumento melhore a geração e o risco de ajuste excessivo cresce. O checkpoint V3 é a opção imediata de menor risco se for prioritário reaproveitar pesos e manter contexto 256; todos os exemplos autorais preparados cabem nele. Nenhum benchmark qualitativo comparou gerações das três arquiteturas.

Plano inicial para V4-A (ainda não executado): AdamW, LR 3e-4 no pré-treino, weight decay 0,01 e clipping 1,0; warmup de 3% dos updates e decaimento cosseno até 10% do LR inicial; batch 4/contexto 512; avaliar a cada 200 updates e salvar a cada 500 em diretório exclusivo, preservando o melhor checkpoint de validação. Pré-treino primeiro, depois instruction tuning Aya/Histórias, e por último especialização em missões, com validação por tarefa/família e parada antecipada. Não misturar o split de teste. Para pré-treino, amostrar por documento/janela embaralhada e limitar a repetição das fontes pequenas; disponibilidade bruta atual é 97,03/1,54/1,44%, e pesos fixos agressivos podem memorizar os 14 artigos Wikipedia. Um ponto de partida revisável é alvo 86/7/7% (literatura/Wikipedia/Histórias), com limite de cinco exposições por documento das fontes pequenas por época e monitoramento de loss separado por fonte. Não truncar respostas; exemplos longos devem ser divididos em janelas preservando a instrução e fronteira alvo.

## Arquivos e validação

- Presets: `backend/model/architecture_presets.py`; modelo/atenção/embeddings existentes não foram alterados.
- Benchmark reproduzível: `experiments/benchmark_v4_architectures.py`.
- Testes: `backend/tests/test_architecture_presets.py` (fórmula/contagem real, weight tying, formato e causalidade).
- Dados auditados, compatibilidade e medições: `artifacts/etapa_18_2026-11-29/corpus_audit.json`, `checkpoint_compatibility.json`, `benchmark_results.json`.
- `python -m unittest backend.tests.test_architecture_presets -v`: 2 testes aprovados. `py_compile` dos módulos novos aprovado.
- Checkpoints, datasets, tokenizador e arquitetura ativa neuro-simbólica foram preservados; não houve treino, commit ou push.

Comando PowerShell para repetir o benchmark sintético, limitado a 9 minutos:

```powershell
python experiments/benchmark_v4_architectures.py --seconds 540 --output-dir artifacts/etapa_18_2026-11-29
```
