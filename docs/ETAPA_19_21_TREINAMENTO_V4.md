# QuestForgeAI V4 — Etapas 19–21: preparação, pipeline e smoke test

Data: 29/11/2026

## Decisão e escopo executado

Foi implementado o pipeline sequencial retomável das etapas 19 (pré-treino), 20 (instruction tuning) e 21 (especialização em missões). O orçamento padrão está configurado em 20 milhões, 2 milhões e 600 mil tokens, respectivamente. Nesta etapa foi feito somente um smoke test curto da fase 19, com dados reais liberados, pesos V4-A aleatórios e quatro atualizações; nenhum treinamento longo ou checkpoint oficial foi iniciado ou alterado.

## Dados liberados e integridade dos splits

Os índices de pré-treino foram recontados por fonte e comparados com o manifesto após a expansão. A leitura de amostra por fonte/split também resolveu hashes e contagens do Byte-BPE sem divergência.

| Fonte | Treino: documentos / tokens QuestForge | Validação: documentos / tokens QuestForge |
|---|---:|---:|
| Literatura brasileira | 69 / 5.983.951 | 12 / 782.561 |
| Wikipedia PT | 1.492 / 4.449.321 | 190 / 550.809 |
| Historinhas | 9.440 / 4.463.138 | 1.142 / 536.988 |
| **Total** | **11.001 / 14.896.410** | **1.344 / 1.870.358** |

As coleções expandidas contêm 5.000.130 tokens em 1.682 documentos de Wikipedia e 5.000.126 tokens em 10.582 documentos de Historinhas. A meta é cumulativa e verificada após documento completo, por isso pode haver pequeno excedente. A fonte literária preexistente permanece referenciada, sem cópia. A proporção do pré-treino é 40/30/30 (literatura/Wikipedia/Historinhas); a disponibilidade efetiva está próxima de 40/30/30. Não há ClassiCC no índice utilizável: permanece em quarentena por licença não verificada.

Checagem de concentração: no treino, o maior documento representa 3,38% dos tokens literários, e os dez maiores 29,38%; na Wikipedia, 1,27% e 8,05%; em Historinhas, 0,02% e 0,19%. A literatura tem apenas 69 referências de treino e sua validação somente 12 documentos (os dez maiores equivalem a 94,99% desse pequeno split); por isso a loss de validação literária tem baixa diversidade documental e deve ser interpretada com cautela. Wikipedia tem 1.492/190 documentos em train/validation; Historinhas 9.440/1.142.

O manifesto marca Wikipedia e Historinhas como liberados para uso no treino; isso não substitui revisão de redistribuição. A Wikipedia registra CC-BY-SA-3.0/GFDL e exige revisão de atribuição/share-alike para distribuição do derivado. Historinhas declara Apache-2.0 no cartão local; os termos e atribuições da versão de origem devem ser confirmados antes de distribuir pesos/corpus.

Foi criada cópia de segurança dos índices de pré-treino anteriores à expansão em `dataset/processed/v4/etapa_17_5_pilot_2026-11-29_20261129_124738/reports/pre_expansion_pilot_pretraining/`. Os textos não foram duplicados. Os índices atualizados e o manifesto descrevem 16.766.768 tokens no conjunto train/validation agregado.

### Comprimentos supervisionados

Comprimentos abaixo são tokens Byte-BPE da instrução mais resposta antes da segmentação; `>N` é contagem estritamente maior que N. O pipeline mantém a resposta completa, segmenta em limites de frase/cláusula e rejeita explicitamente prompts ou unidades que não cabem; não trunca silenciosamente.

| Conjunto | Split | Registros | >256 | >512 | >1024 | Máximo |
|---|---|---:|---:|---:|---:|---:|
| Aya | treino | 7.637 | 542 | 83 | 2 | 1.276 |
| Aya | validação | 153 | 10 | 2 | 0 | 743 |
| Historinhas condicionadas | treino | 173 | 173 | 152 | 0 | 890 |
| Historinhas condicionadas | validação | 26 | 26 | 25 | 0 | 738 |
| Missões | treino | 400 | 0 | 0 | 0 | 236 |
| Missões | validação | 50 | 0 | 0 | 0 | 210 |

Na inspeção operacional com contexto 512: Aya treino aceitou 7.598/7.637 registros e produziu 7.679 segmentos; rejeitou 36 prompts longos e 3 unidades indivisíveis longas. Aya validação aceitou 152/153, rejeitando 1 prompt longo. Historinhas treino aceitou 173 e produziu 342 segmentos (166 respostas segmentadas); validação aceitou 26 e produziu 51 segmentos (25 segmentadas), sem rejeições. As 400 missões de treino e 50 de validação couberam. O split reservado de 50 missões de teste e o split de teste Aya não foram abertos.

### Compatibilidade do tokenizador e segmentação

O pipeline fixa o tokenizador autoral Byte-BPE v1, vocabulário 4096, SHA-256 `70c1b9c2c6cc73205498b1e0479f963a23ec6bbebc227a329d4a0b1b7da8ae72`; as contagens armazenadas são verificadas ao carregar cada documento. A janela selecionada é 512. Exemplos de narrativa e missões que excedem a janela são segmentados sem perda do texto-alvo. Em instruction tuning, a loss é aplicada somente aos tokens de resposta; prefixos de tarefa/instrução ficam mascarados. Replay de 5% de exemplos da etapa anterior está configurado nas fases supervisionadas.

## Arquitetura e compatibilidade

Foi preservado o MiniGPT existente e acrescentada parametrização V3/V4-A/V4-B em `backend/model/architecture_presets.py`. Contagens reais, incluindo embeddings posicionais, projeção e biases:

| Configuração | Camadas | Embedding | Contexto | Vocabulário | Parâmetros |
|---|---:|---:|---:|---:|---:|
| Referência V3 | 6 | 256 | 256 | 4096 | 5.857.280 |
| V4-A | 8 | 384 | 512 | 4096 | 15.970.048 |
| V4-B | 8 | 512 | 512 | 4096 | 27.583.488 |

V4 usa pesos de embedding/projeção amarrados e FFN 4x. A máscara causal, limites de contexto e igualdade entre fórmula de parâmetros e modelo instanciado têm testes. Checkpoints V3 não são carregados em V4: a forma dos tensores é incompatível; o pipeline sequencial começa com inicialização V4-A e somente propaga checkpoints entre fases cuja arquitetura e hash do tokenizador coincidam. O gerador neuro-simbólico de produção e seu checkpoint v2 não foram modificados.

## Benchmark e estimativa

Na GTX 1650, o benchmark sintético da Etapa 18 mediu V4-A FP32, batch 4, contexto 512 em 0,2731 s/update, 7.499 tokens/s e pico 1.387.726.848 bytes (~1,29 GiB). Extrapolação ideal de 20 milhões de tokens: ~44,5 minutos de computação. Isso não inclui leitura/tokenização, validações, salvamentos nem as etapas 20/21; o tempo real será maior e deve ser acompanhado. A capacidade observada deixa margem de VRAM para batch 4 FP32; recomendação inicial é V4-A, contexto 512, batch 4, acumulação 1, AdamW, LR 3e-4 no pré-treino, 1e-4 em instrução e 3e-5 em missões, warmup 3%, clip 1.0, scheduler warmup/cosseno, validação a cada 200 updates e checkpoint a cada 500.

Contexto 1024 não foi adotado: os dados de missão cabem em 512, enquanto 1024 aumenta custo quadrático de atenção e reduz throughput. A avaliação real 512 identificou os casos longos listados acima e os preserva por segmentação/rejeição explícita, sem truncar alvo. Se requisitos futuros demandarem respostas maiores sem segmentação, será necessário reavaliar a janela e a VRAM.

## Smoke test real

Executado em CUDA/FP32, batch 4, quatro updates, quatro documentos por fonte, usando dados reais de train e validation, sem tocar os testes. Resultado: 7.200 tokens-alvo contabilizados, loss global de validação inicial 8,3893; no subconjunto fixo usado nas avaliações periódicas, melhor loss observada 7,8119 no update 4. A métrica final 7,7824 usa uma seed/subamostra de auditoria diferente da usada para selecionar o melhor checkpoint, portanto não é diretamente comparável ao melhor valor periódico. Pico CUDA 1.385.963.520 bytes (~1,29 GiB); 4,31 s no loop de updates. Losses por fonte nessa avaliação final: literatura 7,7631 (4.088 tokens avaliados), Wikipedia 7,8670 (4.088), Historinhas 7,7236 (3.094). Os valores são de um smoke de quatro passos com pesos aleatórios e não indicam qualidade generativa nem justificam promoção. O relatório bruto está em `artifacts/etapa_19_21_smoke_2026-11-29/pipeline_report.json`; checkpoints e diretório estão excluídos pelo `.gitignore`.

## Pipeline, retomada e critérios de aprovação

`experiments/train_v4_sequential.py` implementa pré-treino com janelas no limite de cada documento, amostragem por fonte 40/30/30, validação separada por fonte, contagem de tokens, AdamW, warmup/cosseno e clipping. Checkpoints versionados incluem pesos, otimizador, scheduler, RNG Python, RNG do amostrador e RNG Torch CPU/CUDA, posição, contagem de tokens, fingerprint de dados e metadados do tokenizador. Escrita é atômica e não sobrescreve arquivo existente. `--resume` verifica arquitetura, tokenizer, dados e hiperparâmetros centrais antes de restaurar o estado.

O comando completo só prossegue para a fase seguinte com token budget concluído, loss finita e checkpoint best disponível. A especialização de missões também gera amostras brutas em validação e exige gate estrutural configurável; similaridade por trigramas é métrica automática e coerência semântica requer revisão manual. Se houver erro/OOM, o processo não avança à fase seguinte e os checkpoints já gravados permanecem disponíveis para retomada. Relatórios separam status de smoke e treinamento aprovado.

## Iniciar o treinamento longo manualmente

Este comando ainda não foi executado. Ele começa uma nova execução; use um nome de diretório novo. Se interrompido, repita o mesmo comando acrescentando `--resume` para continuar do checkpoint mais recente compatível.

```powershell
python experiments/train_v4_sequential.py --phase all --run-dir artifacts/etapa_19_21_run_2026-11-29 --pretrain-tokens 20000000 --instruction-tokens 2000000 --mission-tokens 600000 --batch-size 4 --block-size 512 --accumulation-steps 1 --learning-rate 0.0003 --instruction-learning-rate 0.0001 --mission-learning-rate 0.00003 --weight-decay 0.01 --grad-clip 1.0 --warmup-fraction 0.03 --eval-every 200 --checkpoint-every 500 --eval-batches 20 --patience-evals 8 --instruction-replay 0.05 --mission-replay 0.05 --mission-min-valid-rate 0.75 --max-seconds-per-phase 7200 --device cuda
```

O limite de 7.200 s por fase é um teto de tempo, não uma redução silenciosa do orçamento: se o token budget não for alcançado, a fase fica não aprovada e a sequência para. Para retomar, acrescente `--resume` ao comando. Antes de cada fase supervisionada, falha de aprovação interrompe a execução automaticamente.

## Limitações e recomendação

- O corpus total de treino disponível para pré-treino contém 14,896 milhões de tokens distintos por referência; a meta de 20 milhões implica aproximadamente 1,34 passagens equivalentes pela mistura, sem acrescentar textos.
- Wikipedia e Historinhas atingiram ~5 milhões cada, mas o corpus de avaliação não garante cobertura linguística ou narrativa ampla.
- Rejeições longas do Aya estão reportadas, não ocultadas; uma análise de sensibilidade a exemplos excluídos ainda será necessária.
- Não houve treinamento longo, instruction tuning ou especialização nesta etapa. Portanto, não há resultado válido sobre qualidade generativa da nova arquitetura nem prontidão para promoção.
- O smoke não altera os checkpoints oficiais e não mede qualidade de missão. Os arquivos do smoke são apenas experimentais.

Recomendação: V4-A FP32, batch 4/contexto 512 é a escolha viável para prosseguir no hardware disponível, condicionada à revisão dos manifests/licenças e monitoramento do primeiro ciclo. Não é possível afirmar que V4 melhora qualidade sem concluir e avaliar as fases sequenciais em validação apropriada. O checkpoint neuro-simbólico v2 permanece o gerador de produção enquanto isso.

## Etapa 19.3 — correção da retomada por tokens-alvo (29/11/2026)

### Causa e correção

O encerramento prematuro veio de `total_updates = ceil(token_budget / (batch_size * block_size * accumulation_steps))`. Isso supunha 2.048 alvos por update no batch 4/contexto 512, embora o contador real exclua padding/máscaras e janelas finais sejam menores. No checkpoint havia média efetiva de aproximadamente 1.796 tokens por update; o teto derivado de 9.766 updates parou em 17.550.743/20.000.000.

O critério de conclusão continua sendo `tokens_seen >= token_budget`, onde `tokens_seen` soma `y != -100` depois de cada microbatch, portanto não conta padding nem tokens de prompt mascarados. O estimador de updates agora usa margem configurável de 2x e há teto de segurança independente de 50.000 updates por fase. No estado atual, para os 2.449.257 tokens restantes, a margem estima teto absoluto 12.158 updates (2.392 updates adicionais); somente o contador real de tokens encerra a fase como completa. O usuário pode ajustar `--update-safety-factor` e `--hard-update-cap`; `--max-updates-per-phase` continua sendo um limite explícito opcional.

Na retomada, o código carrega o checkpoint em CPU para preservar o tensor RNG CPU, move os pesos/estados do otimizador para o dispositivo através de `load_state_dict`, restaura AdamW, scheduler, RNG Python/amostrador/Torch CPU/CUDA, contador de update, tokens, melhor loss e paciência. A continuação do scheduler começa exatamente na taxa restaurada (3e-5 no checkpoint) e decai por cosseno, sem repetir warmup e sem salto de volta à LR base. Se uma interrupção acontecer durante as fases seguintes, a mesma regra continua válida. Os critérios de loss finita, melhor checkpoint, validação e gate de saída da fase 21 não foram reduzidos.

### Integridade e ensaio isolado

O relatório anterior tinha 9.766 updates, 17.550.743 tokens e `not_approved`; o step e o best checkpoint abrem em CPU e concordam nesses contadores. Ambos têm arquitetura V4-A, tokenizer SHA-256 e fingerprint de train/validation esperados, estados de AdamW com 133 entradas, scheduler em epoch 9.766 e RNG presente. SHA-256 do step: `288e2b9c98fc75ac8a6f8ddd2892f7a95aa97f68d22a7a39d8df43ac826ebf2f`; best: `7b16cf99c8bbdef714e637cefbc7c3f3124f4266a4ed234d3bf17ae56b46b6a2`. O fingerprint atual dos dados e hash do tokenizer conferem. Os hashes foram verificados novamente após o ensaio e os arquivos oficiais permaneceram inalterados.

Antes de atualizar relatórios, os arquivos anteriores `pipeline_report.json`, `phase_report.json` e `pipeline_config.json` foram copiados para `artifacts/etapa_19_21_run_2026-11-29/reports/pre_19_3_backup_20261129/`.

Teste isolado CUDA carregou cópias dos dois checkpoints em `artifacts/etapa_19_3_resume_smoke_2026-11-29_retry1/`: continuou o step 9.766 para 9.767 e 17.550.743 para 17.550.803 tokens, concluiu um budget de teste (overshoot de 59 tokens pelo batch), restaurou LR 3e-5 sem warmup e criou checkpoint aprovado para transição. A fase 20 então carregou esse best e completou um update de 24 tokens sintéticos. Teste/validação desse ensaio usaram apenas amostras sintéticas, não o corpus nem os splits de teste. Relatório: `isolated_resume_report.json`. Um primeiro ensaio isolado falhou antes do backward por mapear RNG CPU para CUDA; corrigido o `map_location`, o ensaio seguinte passou. O diretório do primeiro ensaio contém apenas cópias temporárias, nunca o run oficial.

Foi adicionada retenção configurável `--keep-last-checkpoints N`, padrão 0 (sem retenção automática). Quando ativada, somente arquivos criados durante aquela invocação podem ser podados; checkpoints preexistentes no diretório de execução são protegidos. Nenhum checkpoint atual foi excluído ou movido.

### Comando de retomada validado

O comando abaixo foi validado quanto aos argumentos e pela continuação/avanço de fase em cópia isolada. Ele **não foi executado na execução oficial**. Ao rodá-lo, a fase 19 parte do step 9.766 e só então, aprovada ao completar os 20 milhões de tokens e seus critérios originais, segue para 20 e 21:

```powershell
python experiments/train_v4_sequential.py --phase all --run-dir artifacts/etapa_19_21_run_2026-11-29 --resume --pretrain-tokens 20000000 --instruction-tokens 2000000 --mission-tokens 600000 --batch-size 4 --block-size 512 --accumulation-steps 1 --learning-rate 0.0003 --instruction-learning-rate 0.0001 --mission-learning-rate 0.00003 --weight-decay 0.01 --grad-clip 1.0 --warmup-fraction 0.03 --eval-every 200 --checkpoint-every 500 --eval-batches 20 --patience-evals 8 --instruction-replay 0.05 --mission-replay 0.05 --mission-min-valid-rate 0.75 --max-seconds-per-phase 7200 --update-safety-factor 2.0 --hard-update-cap 50000 --keep-last-checkpoints 2 --device cuda
```

O limite de 7.200 s continua sendo teto por fase; se ele for atingido antes do token budget, a fase permanece não aprovada e a sequência para, podendo ser retomada com o mesmo comando. `--keep-last-checkpoints 2` não remove nenhum arquivo que já existia quando a fase iniciou.
