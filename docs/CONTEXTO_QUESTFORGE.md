# Contexto de continuidade — QuestForgeAI

## Objetivo e arquitetura
Projeto acadêmico em português para gerar missões com MiniGPT/Transformer decoder-only próprio em PyTorch. Backend em `backend/`: modelo, preparação/treino, checkpoint, avaliação e geração. Registros têm oito campos nomeados e terminam em `[FIM]`.

## Ambiente
- Python global 3.14.4; PyTorch 2.14.1+cu130; CUDA; NVIDIA GTX 1650 com 4 GB.
- O `.venv` existente aponta para Python 3.15.2 em caminho inacessível. Não foi recriado; nenhuma dependência foi instalada.
- Tokenizador `questforge-char-v1`: inventário fixo de 157 caracteres (IDs 0–156).
- Dez checkpoints em `checkpoints/`, iterações 50–500, usam vocabulário 64. São legados; preserve-os e não migre seus pesos.

## Concluído
Componentes Transformer/MiniGPT, tokenizador, preparação de dados, treino CPU/CUDA, geração, checkpoints/AdamW/RNG, compatibilidade legado e lotes 001–008. Etapa 10.5 consolida os 300 registros finais e congela os splits.

## Dataset
`dataset/quests.txt`: 500 registros, 500 títulos únicos, nenhuma duplicação exata; 100 por tema, 100 por tipo; dificuldade Fácil 178, Média 172, Difícil 150. São 195.398 caracteres nos registros (196.397 no arquivo com separadores), round-trip sem perda pelo tokenizador fixo. Backup local ignorado pelo Git em `dataset/local-backups/quests_pre_etapa_10_5.txt`; fontes/metadados continuam em `dataset/expansao/`. Não altere textos nem inventário.

## Manifesto e não vazamento
`dataset/splits_manifest.json` documenta Q001–Q500, família/categorias/split, seed-base 20261125, busca determinística de 3.000 ordenações e SHA-256. Famílias 001–150 usam F01–F40 do planejamento; as restantes vêm dos metadados com códigos qualificados por lote. Resultado 400 treino / 50 validação / 50 teste; nenhuma família/registro sobreposto. `prepare_data()` expõe apenas train e val. O teste é reservado para avaliação final; não o use para seleção.

## Treinamento realizado e avaliação generativa (Etapa 11.1)

O treinamento definitivo foi executado manualmente em 26/11/2026 e atingiu 2.500/2.500 iterações. Não repita o treinamento sem solicitação. Configuração recuperada do checkpoint: batch 4, contexto 384, LR 0,0003, avaliação a cada 100 por 25 batches, weight decay 0,01, grad clip 1,0, seed 42, dropout 0,1, dimensão 128, 4 cabeças, 4 camadas, vocab 157, FP32, AdamW, CUDA. Parâmetros: 882.845.

Histórico completo no checkpoint: 26 pontos, passos 0–2500. Loss inicial treino/validação 5,2167/5,2199; final 1,6246/1,6997. Melhor validation loss 1,6997 na iteração 2500. Arquivos: `checkpoints/questforge_iter_2500.pt` e `checkpoints/questforge_best_val_iter_2500.pt`; os pesos são idênticos. Ambos contêm estado AdamW e RNG; versão/mapas `questforge-char-v1` conferem exatamente com os 157 caracteres oficiais. Tempo total e histórico de memória não foram salvos no payload.

Os checkpoints legados de iterações 50–500 continuam iguais aos blobs do Git e usam vocab 64. Onde os nomes periódicos colidiram, os arquivos do novo treino foram criados com `_001` (iterações 100–500); a partir de 600 os nomes estavam livres. Nenhum legado foi sobrescrito.

Avaliação gerativa pareada: 15 prompts (3 por tema), cada um amostrado nas três configurações com a mesma seed por prompt; 45 saídas brutas, teto de 800 tokens/caracteres, encerramento por `[FIM]`. O teste reservado não foi usado. Resultados, configuração, histórico CSV, gráfico e amostras estão em `artifacts/evaluation_preliminar_2026-11-26/`.

Completude estrutural estrita corrigida na Etapa 11.2 (oito campos uma vez, em ordem, valores não vazios, nenhuma linha extra e `[FIM]` exato): top-k 10/temperatura 0,5 = 10/15 (66,67%); top-k 20/0,7 = 11/15 (73,33%); top-k 40/0,9 = 9/15 (60%). Apesar da estrutura, a leitura qualitativa encontrou texto amplamente ininteligível, objetivos não verificáveis, fragmentos de tags e baixa coerência nas três configurações. 0,7/top-k 20 foi a melhor apenas na forma; nenhuma configuração está pronta para interface. Similaridade lexical Dice de bigramas contra treino: médias 0,056/0,065/0,068, máximos 0,112/0,133/0,118. Não houve duplicações exatas nem títulos repetidos. Baixa sobreposição lexical não prova qualidade nem novidade semântica.

**Decisão:** não iniciar treinamento adicional automaticamente. Primeiro investigar a desconexão entre loss e qualidade gerada e melhorar a avaliação generativa; não usar o conjunto de teste nessa investigação. Não integrar o modelo atual à interface até que a geração produza missões legíveis e acionáveis.

## Comandos
```powershell
python backend/training/tokenizer.py
python backend/training/prepare_data.py
python backend/tests/test_prepare_data.py
python -m unittest discover -s backend/tests -v
```

## Próximas etapas e limites
Não migre checkpoints, não mude o corpus/tokenizador e não use o conjunto de teste na seleção. A triagem lexical não prova distinção semântica absoluta. Próximo: investigar a qualidade textual do modelo e corrigir a causa antes de decidir sobre novo treinamento; congelar uma versão legível e só então avaliar uma vez no teste.

## Etapa 11.2 — Diagnóstico (26/11/2026)

A auditoria confirmou corretos o deslocamento de entrada/target, atenção causal, cross-entropy, temperatura/top-k, modo `eval`, janela deslizante e compatibilidade dos mapas do checkpoint. O validador estrito corrigiu a completude estrutural da Etapa 11.1 para 10/15 (66,67%) em 0,5/top-k 10; 11/15 (73,33%) em 0,7/top-k 20; 9/15 (60%) em 0,9/top-k 40. O código e testes do validador estão em `backend/generation/validation.py` e `backend/tests/test_generated_validation.py`.

Foi encontrada uma falha fundamental na cobertura: `get_batch()` exclui missões menores que 385 caracteres para contexto 384. Isso remove 216/400 registros de treino (54%) e 25/50 de validação (50%). Logo, a loss de validação e a seleção do melhor checkpoint representam apenas metade dos registros reservados. A geração também demonstra aprendizado estrutural maior que o linguístico: loss teacher-forced de conteúdo narrativo ~2,14–2,44 em treino e ~2,17–2,37 em validação, contra ~0,42/~0,44 nas tags. As amostras continuam majoritariamente ininteligíveis.

Por essa falha, a autorização condicional para continuação não foi acionada: nenhum treinamento/backward adicional ocorreu. Antes de continuar, corrija o protocolo de amostragem para cobrir todas as missões e avalie validação em cobertura completa; depois compare a qualidade generativa sem abrir o split de teste. Os quatro prompts pareados e diagnósticos estão em `artifacts/diagnostico_geracao_2026-11-26/`. Modelo não pronto para interface. Métricas e saídas da etapa em `artifacts/evaluation_preliminar_2026-11-26/` e nesse diretório de diagnóstico.

## Etapa 11.3 - Amostragem corrigida e novo modelo (26/11/2026)

`get_batch()` agora amostra todas as missões com ao menos uma transição, preenche à direita com ID válido 0 e marca targets exclusivamente de padding como `-100`; `MiniGPT` ignora esses targets na cross-entropy. Missões continuam isoladas e as longas usam janelas aleatórias. A avaliação determinística contou exatamente 155.049 transições em treino (400/400 registros) e 20.037 em validação (50/50), com loss ponderada por target.

A suíte completa passou com 63 testes em Python 3.14.4/PyTorch CUDA. O checkpoint anterior, reavaliado no protocolo novo, teve train/validation loss 1,6473/1,6737. O novo modelo do zero concluiu 10.000 iterações: losses train/val em 0: 5,2165/5,2122; 2.500: 1,5497/1,6749; 5.000: 1,3589/1,6295; 7.500: 1,2152/1,6395; 10.000: 1,1004/1,6318. Melhor validação completa em 5.000; candidato `checkpoints/etapa_11_3_2026-11-26/questforge_best_val_iter_5000.pt`. Vinte e três checkpoints novos foram validados, com vocabulário 157 e estados AdamW/RNG.

Todos os 400 registros de treino foram amostrados em cada marco. Total: 40.000 sorteios de missão e 14.234.466 targets reais. Tempo de treino 342,54 s, média 0,0343 s/iteração; gerações 474,11 s adicionais; pico CUDA alocado 177,02 MiB. Gerações comparativas com os mesmos 15 prompts/seeds/samplers mostraram completude estrita 30/45 no modelo anterior e 41/45, 42/45, 44/45, 43/45 nos marcos 2.500/5.000/7.500/10.000. Apesar da melhora estrutural, as saídas ainda têm pseudopalavras, baixa coerência e poucos objetivos verificáveis. O modelo não está pronto para integração. O teste continua reservado.

Resultados, cobertura, comparações, saídas brutas, CSV e gráficos estão em `artifacts/etapa_11_3_2026-11-26/`. Nenhum commit ou push foi feito.
