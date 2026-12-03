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

## Etapa 11.4 — BPE literário e especialização narrativa (26/11/2026)

O corpus local foi processado sem alterar originais: 162 TXT, 81 hashes de obra únicos, 81 cópias exatas; 0 duplicatas adicionais por NFC/caixa/espaços. Encoding identificado: Windows-1252 em 81/81. Limpeza removeu 1.071 linhas editoriais e 3.370 linhas com apenas números de página; nenhum U+FFFD foi detectado. O corpus resultante contém 3.805.817 palavras, 22.767.038 caracteres e 23.327.000 bytes; distribuição de 69 obras de treino e 12 de validação, separadas integralmente por obra. O diretório original permanece em `dataset/external/`, ignorado pelo Git. A origem e licença declarada estão no [data card do Kaggle](https://www.kaggle.com/datasets/rtatman/brazilian-portuguese-literature-corpus).

O tokenizer `questforge-byte-bpe-v1` usa bytes UTF-8 com fallback e nove tokens estruturais atômicos; merges e mapa são serializados nos checkpoints. Foi treinado só com literatura de treino e as 400 missões de treino. Benchmark: vocab 2.048 = 6.817.964 tokens literários de treino; 4.096 = 5.972.354; 8.192 = 5.347.263. Selecionado 4.096 para equilibrar compressão e custo da camada de saída. O round-trip válido e reconstrução do snapshot foram testados.

Modelo: MiniGPT próprio, FP32/CUDA, 5.857.280 parâmetros com embeddings compartilhados, 6 camadas, dimensão 256, 8 cabeças, contexto 256, batch 4, AdamW LR 0,0003, dropout 0,1, weight decay 0,01, clipping 1,0, seed 42. Pré-treino até passo global 10.000; 10.240.000 slots-alvo nominais, loss de treino 4,3667 e melhor validação 4,5572 no passo 10.000. Replay exato do sampler: 4.869.289 de 5.972.285 transições únicas (81,53%); todas as 69 obras foram amostradas. O checkpoint do passo 120 não continha RNG do sampler; a retomada repetiu os primeiros 122.880 alvos nominais. Os estados posteriores conferem com replay. Ver `pretraining_sampling_coverage.json`.

Especialização final iniciada pelo checkpoint literário de melhor validação, sem reinicialização: 2.000 atualizações, LR 0,00003, loss do prefixo até `[TITULO]` mascarada. Foram amostradas 400/400 missões e cobertos 83,65% dos targets narrativos únicos. Loss de validação das missões 3,4302 no passo 2.000. A validação literária subiu de 4,5572 para 5,4489 (esquecimento parcial). Melhor checkpoint de missão por loss: `checkpoints/etapa_11_4_2026-11-26/specialization_from_best_v3/questforge_specialization_from_best_v3_best_002000.pt`. A primeira tentativa de especialização usou por engano o checkpoint literário do passo 60; ficou preservada em diretório separado e não representa o modelo final.

Benchmark curto na GTX 1650 (dados sintéticos): batch 2/4/8, FP32 e tied, alcançou 16.031/20.256/23.221 tokens/s e 232,6/375,9/662,6 MB. Batch 4 untied: 20.963 tokens/s e 6.905.856 parâmetros; tied: 5.857.280 parâmetros, com diferença de velocidade pequena neste benchmark curto. FP16 autocast: 8.062 tokens/s; manteve-se FP32. Os detalhes estão em `gpu_microbenchmark.json`.

Avaliação pareada final: 25 prompts compatíveis com o dataset (5 temas), 3 samplers, mesmas seeds entre BPE e checkpoint por caracteres; 150 saídas, limite 800 e parada em `[FIM]`. BPE: completude estrita 13/25 (0,5/k10), 12/25 (0,7/k20), 16/25 (0,9/k40); `[FIM]` 25/25 cada; categorias preservadas 25/25 pois são fornecidas no prompt. Modelo por caracteres: 21/25, 22/25, 19/25. BPE: títulos duplicados entre gerações 20/25, 19/25 e 17/25; nenhuma cópia exata de título/corpo das 400 missões de treino. Há pseudopalavras, títulos genéricos/desalinhados e baixa coerência entre objetivo, obstáculo e recompensa. O sampler 0,9/k40 foi o melhor apenas nos indicadores automatizados deste conjunto; nenhum está linguisticamente aprovado. O teste reservado não foi usado. Saídas e revisão em `artifacts/etapa_11_4_2026-11-26/`.

Inferência offline disponível em `backend/generation/bpe_cli.py`, com checkpoint e tokenizer serializados, modo `eval`, janela deslizante e parada `[FIM]`. Exemplo PowerShell:

```powershell
python -m backend.generation.bpe_cli --checkpoint checkpoints/etapa_11_4_2026-11-26/specialization_from_best_v3/questforge_specialization_from_best_v3_best_002000.pt --tema Fantasia --tipo Exploração --dificuldade Média --temperatura 0.9 --top-k 40 --max-new-tokens 800
```

A suíte completa passou com 69 testes. Não houve instalação, commit ou push. Parecer: **não integrar ainda**. Mais treinamento sem corrigir formato e coerência não é recomendado; primeiro é necessário ajustar o protocolo/objetivo de especialização e validar qualitativamente. Não abrir o teste até congelar um candidato legível.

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


## Etapa 12 — QuestForge V3 neuro-simbólico (27/11/2026)

Nova estratégia offline em `backend/hybrid/`: interpretador lexical extensível, base simbólica modular, MLP autoral de 3.850 parâmetros para intenção, máscaras de compatibilidade, plano narrativo compartilhado, realização procedural em português, validador, JSON e CLI. Não substitui os MiniGPT anteriores nem usa serviços, pesos, corpus externo ou o split test. A primeira versão vazava a classe ao incluir objetivo/obstáculo nas entradas; foi preservada como descartada. O v2 exclui esses campos e tem teste contra regressão.

Etapa 12.1 acrescenta `backend/hybrid/world_knowledge.json` e `world_knowledge.py`: 15 perfis relacionais autorais, 316 conceitos e 301 arestas em seis famílias. O interpretador encontra sinônimos sem bloquear temas livres; o planejador v2 continua selecionando a intenção e o grafo oferece entidades contextuais. Dados externos não entram na inferência. O relatório pareado de 200 solicitações fica em `artifacts/etapa_12_1_2026-11-27/`; a taxa estrutural foi 100% antes/depois, mas títulos distintos caíram de 174 para 166. Trata-se de melhoria de especificidade em domínios cobertos, não compreensão geral validada.

O planejador v2 foi treinado por 240 épocas, seed 20261128, CUDA, com 400 missões; 50 de validação selecionaram a época 8; 50 de teste ficaram reservadas. Loss train 2,2226→0,6108; melhor val 1,2507; val final 2,6423. Acurácia do rótulo fraco de intenção: 62%, contra 48% da classe majoritária e 0% de pesos aleatórios. Treino 2,668 s, pico CUDA 17.457.664 bytes. Checkpoint local: `checkpoints/hybrid/narrative_planner_best_v2.pt`; hash, configuração e métricas em `artifacts/etapa_12_2026-11-27/`.

Avaliação pareada: 300 pedidos por método (A=225, B=45, C=30), mesmos prompts/seeds para neural, pesos aleatórios e seleção uniforme: 900 gerações. Modo neural: 100% estrutura/restrições formais, 100% preservação dos parâmetros, 248 missões únicas/300, 52 duplicações exatas; sem correspondência literal com treino. Isso não mede coerência independente. O neural não superou baselines em diversidade; saídas seguem formulaicas e precisam de revisão humana antes do uso padrão. Trinta amostras estratificadas foram preservadas.

Duração e pico VRAM do treino não foram persistidos e não são recuperáveis sem repetir o treino, portanto não se inventaram valores. O teste reservado continua fechado. Nenhuma dependência foi instalada; sem commit/push. Suíte completa: 78 testes aprovados. Relatório: `docs/etapa_12_resultados.md`.


## Etapa 12.2

O contexto/realizador usam o plano causal validado; alvos contextuais derivam de pares evento-risco. A avaliacao de 100 pedidos cobriu festas, futebol, musica e um universo personalizado: 100 atendidos, 0 rejeitados, 100 validacoes estruturais e causais formais; 51 textos distintos, 44 titulos distintos. Esses validadores formais nao provam coerencia semantica universal. Checkpoint v2 preservado. Saidas brutas: `artifacts/etapa_12_2_2026-11-27/`.

## Etapa 12.3 - representação semântica e realização textual

A realização passou a construir alvos nominais concretos, objetivos e condições de sucesso por intenção, títulos curtos e recompensas concedidas somente após a conclusão. O plano causal agora registra estado da entidade, evento, local, causa, ação, alvo da ação, finalidade e condição que libera a recompensa. A seleção de intenção tem alternativas compatíveis para os tipos Proteção e Reparo; descrições personalizadas podem fornecer a entidade-alvo quando ela é identificável.

A comparação foi repetida com 100 solicitações e os mesmos prompts/seeds da Etapa 12.2, usando checkpoints/hybrid/narrative_planner_best_v2.pt. Resultado: 100 atendidas, 0 rejeitadas; 100/100 estruturalmente completas com [FIM]; 100/100 aceitas pelo validador causal; 74 missões distintas e 52 títulos distintos, acima das 51 e 44 anteriores. A heurística de frases regressivas sinalizou 0 saídas e os 100 textos preservaram caracteres acentuados.

A avaliação humana de dez exemplos foi separada das contagens automatizadas. Os exemplos agora vinculam melhor a ação ao problema, mas ainda apresentam fórmulas reutilizadas para obstáculos e recompensas, e alguns objetivos de localização podem ser redundantes quando a entidade já é conhecida. Ver artifacts/etapa_12_3_2026-11-27/.

A suíte completa passou: 91 testes. Os testes da suíte incluem rotinas pequenas de treino sintético em diretórios temporários; nenhum treinamento definitivo foi executado e nenhum checkpoint ou dataset original foi alterado. O conjunto de teste reservado não foi utilizado.

Nota de comparabilidade da Etapa 12.3: o arquivo bruto da Etapa 12.2 registra prompts e seeds, mas nao identifica o checkpoint; a comparacao de diversidade manteve os inputs pareados, embora a identidade exata do modelo anterior nao possa ser confirmada.

## Etapa 13 — Docker para inferência

O primeiro build falhou por faltar a cadeia de imports transitiva `backend.generation` → gerador legado → `backend.training`, `backend.model`. O Dockerfile agora copia somente os módulos dessa cadeia e os arquivos híbridos. `requirements.txt` fixa PyTorch 2.14.1 CPU e NumPy 2.2.6 (para suprimir o aviso de Torch no startup); sem imports diretos de NumPy no gerador. Compose validado e imagem reconstruída em 28/11/2026 com Docker Engine 29.7.2/Compose 5.3.1. Dentro do container: Python 3.12.12, CPU, `eval()`, 3.850 parâmetros; cinco gerações com rede desligada tiveram exit 0, campos estruturais, `[FIM]` e acentos. O checkpoint oficial permaneceu intacto (SHA-256 `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`). ID e saídas em `artifacts/etapa_13_1_2026-11-28/`. Limitações qualitativas permanecem; detalhes e comandos em `docs/ETAPA_13_DOCKER.md`.

## Etapa 14 — API local do QuestForgeAI (28/11/2026)

Foi criada uma API HTTP local em `backend/api/`, reutilizando o gerador híbrido v2 e o checkpoint oficial já empacotado. A aplicação carrega o checkpoint e a base simbólica no início do processo, usa CPU, mantém o planejador em `eval()` e executa inferência sob `torch.inference_mode()` com sincronização para chamadas concorrentes. Endpoints: `GET /health`, `GET /api/v1/model/info`, `POST /api/v1/missions/generate` e `GET /openapi.json`. O Swagger UI foi desativado para evitar dependência de CDN; o contrato OpenAPI permanece local.

O Compose mantém o serviço CLI no perfil `cli` com rede `none`, acrescenta `questforge-api` apenas na rede Docker interna e publica o gateway em `127.0.0.1:8000`. O gateway só pode abrir conexões de saída para o backend interno e roda como UID 10001 depois de configurar o firewall. Testes de conexão externa foram bloqueados no backend e no gateway. O JSON do gateway declara UTF-8 para evitar que clientes PowerShell legados interpretem acentos pela página de código do Windows.

Validação em Docker Desktop/WSL: imagem `questforgeai:etapa13`, ID `sha256:70a78b820eba7b5d47134c8fbf8424da6b7aadd2e73534a8c6c2b444f5e5229b`, 315.772.070 bytes. Runtime: Python 3.12.12, PyTorch 2.14.1+cpu, NumPy 2.2.6, FastAPI 0.165.0, Pydantic 2.14.4, Uvicorn 0.55.0; 3.850 parâmetros, checkpoint v2 em CPU. Foram atendidos cinco pedidos HTTP (Fantasia, Festas, Terror psicológico, Cyberpunk e universo submarino personalizado); todos retornaram oito campos e passaram a validação estrutural/causal declarada pela API. Suíte local: 92 testes executados, 91 passaram e um teste da API foi ignorado por depender das bibliotecas disponíveis somente na imagem. Dentro da imagem, os seis testes da API passaram. As cinco respostas HTTP brutas estão em `artifacts/etapa_14_2026-11-28/http_requests.json`.

Os testes confirmam integração, serialização e isolamento, mas não certificam qualidade semântica. A inspeção dos exemplos ainda mostra fórmulas repetidas e casos em que o tema pedido não se reflete claramente no evento ou alvo. A API é uma interface local experimental, e as missões precisam de revisão antes de uso como conteúdo final. Nenhum treinamento definitivo foi executado, e nenhum checkpoint/dataset foi alterado. A suíte geral inclui pequenos testes sintéticos de treino em diretórios temporários; não foram usados para atualizar pesos do modelo do projeto. Nenhum commit ou push foi realizado.

## Etapa 15 — Interface local do QuestForgeAI (28/11/2026)

Foi criada uma interface responsiva em HTML, CSS e JavaScript sem framework ou dependências de frontend. A escolha evita uma cadeia de instalação/build para uma aplicação pequena e mantém os arquivos servidos localmente, sem CDN, fontes remotas ou telemetria. O gateway da Etapa 14 entrega `/` e os três arquivos estáticos permitidos, além de encaminhar `/health`, `/api/v1/model/info`, `/api/v1/missions/generate` e `/openapi.json` ao backend. Navegador e API compartilham `http://localhost:8000`.

O frontend implementa gerador com campos livres e limites da API, descrição/universo/restrições, lote de até cinco, seed de 63 bits, estado real de saúde, informações do modelo, resultados, cópia, exportação TXT/JSON, repetição com seed e nova variação, além de histórico local limitado a 50 entradas com pesquisa, filtro, reabertura e exclusão. A CSP permite somente ativos e conexões da própria origem. A imagem `questforgeai:etapa15` tem 315.930.630 bytes e mantém o checkpoint v2 SHA-256 `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`.

Validação: build/Compose concluídos; sete solicitações HTTP reais (Fantasia medieval, Cyberpunk, Terror psicológico, Futebol, organização de festivais, civilização submarina e universo personalizado) foram atendidas e retornaram os oito campos. Lote de cinco retornou cinco seeds sequenciais; repetir prompt/seed reproduziu a resposta; entrada inválida retornou HTTP 422. Suíte do projeto: 92 testes executados, 91 aprovados e um teste da API ignorado no host; os seis testes da API passaram na imagem. CLI anterior executada com sucesso no perfil `cli` e rede `none`. Os testes de saída externa foram bloqueados no backend e no gateway. Saídas e metadados estão em `artifacts/etapa_15_2026-11-28/`.

Chrome confirmou visualmente o indicador real, formulário, geração de duas missões, histórico local, filtro, reabertura e página Sobre com 3.850 parâmetros e CPU. A inspeção também confirma que a narrativa continua experimental: os validadores formais não medem qualidade; exemplos podem conter alvos ou linguagem genéricos. Nenhum treinamento definitivo, alteração de checkpoint/dataset, commit ou push ocorreu. Os testes unitários gerais incluem pequenos treinos sintéticos em diretórios temporários.

## Etapa 15.1 — coerência contextual e diversidade (28/11/2026)

O código da Etapa 15.1 atualiza o planejador simbólico, o parser de descrições, a realização e a limpeza dos campos avançados automáticos da interface. O checkpoint neural v2 não foi alterado: SHA-256 a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8. A bateria pareada registrou melhora forte para Futebol, mas repetição maior na bateria geral porque pedidos com a mesma descrição ficam ancorados no mesmo acontecimento. Isso é uma pendência conhecida, não um resultado a omitir. A suíte ficou em 107 aprovados e 1 ignorado; a API/container estão saudáveis em CPU/offline. Browser UI visual não foi verificado porque o host CUA estava indisponível. Métricas, amostras e limitações estão em docs/ETAPA_15_1_COERENCIA_E_DIVERSIDADE.md e artifacts/etapa_15_1_2026-11-28/.
## Etapa 15.2 — estado da geração neural condicionada (28/11/2026)

O MiniGPT BPE autoral de 5.857.280 parâmetros e o tokenizer byte-BPE v1 foram carregados e ajustados em piloto isolado a partir do checkpoint de especialização v3. O ajuste usou pares derivados somente de 400 registros de treino e validou em 50; não usou os 50 registros reservados de teste. A melhor loss de validação no checkpoint experimental (passo 525) foi 3,4235; a avaliação estrutural pareada subiu de 0/12 para 3/12, mas as narrativas continuaram incoerentes e sem aderência consistente às descrições. O candidato não foi integrado. O planejador v2 de 3.850 parâmetros altera a intenção (diferiu de seleção uniforme em 7/12 casos comparáveis), mas os campos narrativos atuais ainda são realizados simbolicamente. Checkpoints oficiais, datasets, arquitetura de produção e Docker permanecem intactos. Evidências e recomendação estão em docs/ETAPA_15_2_GERACAO_NEURAL_CONDICIONADA.md e artifacts/etapa_15_2_2026-11-29/.

## Etapa 15.3 — ajuste supervisionado (28/11/2026)

O MiniGPT BPE recebeu ajuste experimental condicionado, iniciado no checkpoint da 15.2 selecionado no passo 525. A preparação derivou 800 pares (400 respostas únicas) de treino e 100 (50 respostas únicas) de validação; 307 e 43 famílias, respectivamente. As duas formas de pedido por missão são variação de instrução, não histórias novas. Só tema, tipo e dificuldade tinham fonte independente. Descrição, universo e restrições ficaram vazios para evitar vazamento. O split de teste não foi usado.

O ajuste corrigido executou 1.000 passos em CUDA/FP32, batch 4, bloco 256, LR 5e-6, seed 153015: loss de validação condicionada 3,4235 → 3,4043, 388.965 tokens supervisionados, 77,77 s, pico 422.842.880 bytes. Comparação dos inícios na validação corrigida: pré-treino 6,1693; especialização 3,6376; piloto 15.2 3,4235. Janela sem truncamento (máximo 251 tokens). A avaliação CPU pareada teve completude estrita 1/12 (8,3%) no novo candidato, 4/12 no piloto 15.2 nessa reprodução e 0/12 no MiniGPT de especialização sem ajuste de instruções. O candidato emitiu `[FIM]` em 12/12, mas houve campos ausentes, gramática ruim e baixa aderência. Mudanças de sete campos, sob o mesmo seed, alteraram as saídas em 7/7, o que demonstra sensibilidade lexical, não obediência semântica. O treino e o gráfico estão em `artifacts/etapa_15_3_2026-11-29/corrected/`; o primeiro ensaio, descartado ao detectar `[TITULO]` duplicado no alvo, está separado no diretório pai.

Suíte local: 111 testes descobertos, 110 aprovados e um teste da API ignorado por depender do container. O gerador 15.1 permanece como padrão. Nenhum dataset original, tokenizer, checkpoint oficial/15.2, interface, API ou Docker foi alterado. Não houve download, instalação, commit ou push. Relatório completo: `docs/ETAPA_15_3_TREINAMENTO_SUPERVISIONADO.md`.


## Etapa 15.4 — avaliação sequencial (29/11/2026)

O experimento usou apenas campos de 400 missões de treino e 50 de validação já existentes; a busca local não encontrou pares independentes de descrição e resposta. Dois ajustes de 500 passos reduziram a loss de validação para 3,6181 (campos) e 3,5631 (combinado), sem se converterem em missões utilizíveis: ambos obtiveram 0/12 de validade estrutural; ocorreram erros de janela em 6/12 e 10/12. A versão de produção continua sendo a Etapa 15.1. O conjunto de teste não foi lido. Ver [relatério da Etapa 15.4](ETAPA_15_4_GERACAO_NEURAL_SEQUENCIAL.md).

## Etapa 17.1 — aquisição e preparação do ClassiCC-PT (29/11/2026)

Implementado `experiments/classicc_pt_pipeline.py` para consulta de metadados, ingestão incremental Parquet por HTTP Range, retomada validada por revisão, limpeza, deduplicação exata/SimHash, auditoria, saída em quarentena, divisão determinística agrupada 98/2 e contagem pelo tokenizer byte-BPE QuestForge existente. Dependências opcionais fixadas em `requirements-classicc.txt` (huggingface_hub 2.5.0, pyarrow 26.0.1); não foram instaladas. Onze testes offline específicos passaram.

Aquisição parcial confirmada localmente: 25.000 linhas examinadas, 76 candidatos/75.108 tokens em quarentena e 94.596.622 bytes transferidos, na revisão `5d33e811a4ee51c9fb2385f85615db3bcb88eb79`. Licença `missing_or_unverified`; sem split final, probe ou treino. A auditoria 17.1.1 verificou que o padrão `--max-documents=25000` encerrava ao atingir o total acumulado; agora é por execução. A rejeição rígida de 18.930 IDs repetidos foi retirada. Os primeiros 25.000 offsets foram reiniciados para replay, com backup do estado e hash dos candidatos preservado; URL canônica/hash de conteúdo controlam duplicação e ID é diagnóstico/proveniência. CPF agora valida checksum; telefone exige contexto ou formatação com DDD/país. A página oficial apresenta ID de 52 caracteres, sem documentar unicidade. Como os rejeitados não foram persistidos, não é possível reconstruir seu texto e medir colisões distintas ou falsos positivos retrospectivos. Ver relatório e comparação em `docs/ETAPA_17_1_CONHECIMENTO_LINGUISTICO_CLASSICC_PT.md` e `artifacts/etapa_17_1_2026-11-29/audit_comparison_17_1_1.json`. O teste reservado permanece intacto.

Referência completa: `docs/ETAPA_17_1_CONHECIMENTO_LINGUISTICO_CLASSICC_PT.md`; proveniência: `dataset/external/classicc_pt/metadata/source_status.json`; estado resumido: `artifacts/etapa_17_1_2026-11-29/acquisition_status.json`. A etapa confirma aquisição limitada, não validação de qualidade suficiente nem autorização para treinamento adicional.

## Etapa 17.5 — piloto integrado de dados V4 (29/11/2026)

O pipeline offline `experiments/prepare_v4_corpora.py` prepara por fonte com PyArrow local e leitura incremental, deduplicação de conteúdo, controle local de idioma/PII e estado de retomada. O piloto oficial está em `dataset/processed/v4/etapa_17_5_pilot_2026-11-29_20261129_124738/`; relatórios de qualidade, licença, integridade, validação e configuração estão nessa pasta. Mistura de pré-treino por referência: 294 documentos, 6.973.962 tokens (6.174.418 treino / 799.544 validação), sem cópias textuais nem proporções de fonte fixadas. Pré-treino usa literatura, Wikipedia e Historinhas. Supervisionados separados: Aya (7.790 pares), Historinhas (199 pares com atributos existentes) e missões (400/50 oficiais). Os 50 exemplos autorais de teste e 250 Aya de teste não foram usados nos exemplos preparados; os arquivos só tiveram checksum verificado em bytes; ClassiCC preserva os 76 candidatos e continua em quarentena por licença não verificada.

O Aya usa o código de idioma `por`; uma tentativa inicial que esperava `pt` rejeitou todos os registros e foi corrigida antes do piloto oficial. A literatura não foi copiada nem alterada: o índice instrui o consumidor a redigir 45 e-mails editoriais residuais em leitura e valida o hash após transformação. O leitor `iter_pretraining_corpus` aplica a transformação. O índice registra incompatibilidades com a janela 256 e nenhum texto é truncado. A preparação total levou 48,69 s. O modelo não foi treinado, os checkpoints/tokenizador/dados brutos não foram alterados, nem houve instalação, download, commit ou push. Limitações e comando de expansão: `docs/ETAPA_17_5_PREPARACAO_DATASETS_V4.md`.

## Etapa 18 — arquitetura neural V4 e benchmark (29/11/2026)

Presets MiniGPT com Byte-BPE 4096 foram implementados sem alterar o gerador neuro-simbólico. Contagens exatas: V3 5.857.280, V4-A 15.970.048 e V4-B 27.583.488 parâmetros. Benchmark sintético na GTX 1650 (PyTorch 2.14.1+cu130) completou 31 casos em 90,28 s, cinco updates medidos por caso: FP32 batch 4/contexto nativo mediu 12.307/7.499/5.479 tokens/s e picos de VRAM 0,35/1,29/1,55 GiB; batch 8 também completou. FP16 foi finito, porém mais lento. Contexto 1024 batch 1 foi viável nos dois V4. O checkpoint V3 BPE corresponde estritamente à referência V3 e é estruturalmente incompatível com A/B. Recomendação risco-ajustada para iniciar V4: V4-A FP32, batch 4 e contexto 512; nenhum treino foi feito e não há comparação de qualidade generativa entre arquiteturas. Relatório detalhado e artefatos: `docs/ETAPA_18_ARQUITETURA_E_BENCHMARK.md` e `artifacts/etapa_18_2026-11-29/`.


## Etapas 19–21 — estado atual da V4 (29/11/2026)

A preparação integrada ampliou Wikipedia PT e Historinhas para aproximadamente 5 milhões de tokens QuestForge cada; o índice train/validation da mistura total contém 16.766.768 tokens por referência. Train: 14.896.410 tokens em 11.001 docs; validação: 1.870.358 tokens em 1.344 docs. As fontes são Literatura brasileira, Wikipedia PT e Historinhas, mistura 40/30/30; ClassiCC continua em quarentena e os splits reservados de teste não foram abertos. Foram implementados presets V3 (5.857.280 parâmetros), V4-A (15.970.048) e V4-B (27.583.488), sem alterar o modelo de produção/checkpoint neural v2. O pipeline retomável da V4 implementa 19 pré-treino, 20 instruction tuning e 21 especialização, com contexto 512 e proteção para não truncar alvos. Um smoke de quatro updates V4-A em CUDA com dados reais liberados foi concluído; não começou treinamento longo e o resultado não demonstra qualidade generativa. A configuração inicial recomendada para a GTX 1650 é V4-A, FP32, batch 4, AdamW, com LR por fase 3e-4/1e-4/3e-5. O treino completo exige comando explícito documentado em [ETAPA_19_21_TREINAMENTO_V4.md](ETAPA_19_21_TREINAMENTO_V4.md). Até avaliação e gate da fase 21, a aplicação continua usando o gerador neuro-simbólico atual.


### Etapa 19.3 — estado da retomada V4

A etapa 19 havia encerrado em 17.550.743/20.000.000 tokens por um teto inadequado calculado como batch × contexto, que não considerava a contagem efetiva após padding/máscaras. O código foi corrigido para parar por tokens-alvo processados, com margem de 2x e cap de segurança independente de 50 mil updates. Retomada preserva checkpoint/optimizer/scheduler/RNG e contadores; scheduler continua da LR persistida sem reiniciar warmup. Hashes/integridade dos checkpoints foram confirmados e relatórios anteriores foram respaldados. Um teste isolado em cópia avançou fase19 e transferiu checkpoint aprovado para a fase20. A execução oficial não foi retomada ainda; comando está no relatório [Etapas 19–21](ETAPA_19_21_TREINAMENTO_V4.md). Checkpoints já existentes são protegidos da política de retenção.
### Etapa 22 — avaliação generativa V4 (29/11/2026)

O treinamento das fases 19–21 totalizou 22.601.458 tokens. Nesta etapa houve apenas avaliação de inferência: sem treino, alteração dos checkpoints ou uso do teste reservado. V4-A melhor (update 1200) reproduziu 12/12 gerações originais, das quais 8/12 eram completas (66,67%, abaixo da meta de 75%). O checkpoint final também obteve 8/12 na reprodução pareada. As quatro falhas vieram de tags [CONTEXTO] duplicadas/ausentes e campos omitidos, não de limite de tokens ou janela.

Em oito pedidos inéditos com duas seeds, V4 melhor teve 2/16 estruturas completas, V4 final 0/16, V3 0/16 e neuro-simbólico v2 16/16, porém com cinco repetições e defeitos de aderência tipo/descrição. Temperatura 0,7/top-k 40 é só candidata de uma busca pequena e não generalizou. **Não integrar V4 à interface.** V2 é mais estável no formato, ainda sujeito à revisão semântica. Relatório, métricas e saídas em [Etapa 22](ETAPA_22_AVALIACAO_GENERATIVA_V4.md) e artifacts/etapa_22_2026-11-29/.

## Estado atual - entrega Etapas 23 e 24

O gerador de producao e o neuro-simbolico v2; o MLP de 3.850 parametros seleciona intencoes e os componentes simbolicos estruturam/realizam o texto. Frontend e API estao integrados. Quatro temas, cinco tipos e tres dificuldades formam 60 combinacoes; 180/180 sairam estruturalmente completas e aceitas pelos validadores automaticos. Esses indicadores nao substituem revisao humana: ainda ha texto formulaico, titulo truncado e casos de vinculacao narrativa fraca. A aplicacao foi construida e testada em Docker CPU, inclusive com geracao `--network none`. O relatorio com limitacoes e amostras reais esta em [Etapas 23 e 24](ETAPA_23_24_ENTREGA_FINAL.md). A etapa nao treinou nem alterou o checkpoint v2; V3/V4 seguem experimentais.

## Estado atual — Etapa 24.1

O parser semântico separa entidades, ações, estados e locais das descrições personalizadas; a frase inteira não é mais alvo/título. No checkpoint v2, 60/60 pedidos passaram nos validadores estruturais, causais e semânticos. A avaliação automática encontrou queda de diversidade e mais repetições; esses verificadores não substituem avaliação humana de qualidade. Testes focados finais: `test_semantic_context` 15/15, `test_realization_quality` 5/5 e 12 testes h?bridos selecionados passaram (sem o teste de treino sint?tico). Checkpoint preservado, sem novo treinamento. [Relatório](ETAPA_24_1_DESCRICOES_PERSONALIZADAS.md), artefatos em `artifacts/etapa_24_1_2026-11-29/`.

Implantação Etapa 24.1: `questforgeai:etapa24` foi reconstruída; API e gateway estão saudáveis. Teste HTTP do caso informado e geração com `--network none` foram confirmados no checkpoint v2 em CPU.

## Estado atual — Etapa 28 (30/11/2026)

A candidata combinatória segue experimental e **não foi promovida**. O modo oficial permanece padrão na API e na CLI; Aurora não integra a produção. Com seeds inéditas, 480/480 pedidos predefinidos e 60/60 pedidos sem contexto predefinido passaram nos validadores, mas a revisão de 60 exemplos revelou erros gramaticais, alvos desalinhados e recompensa/obstáculo genéricos. Em 33/40 comparações controladas, a dificuldade não alterou objetivo, obstáculo ou recompensa. A API/Docker não foram revalidados neste ambiente: FastAPI indisponível no Python acessível e Docker não acessível. O checkpoint oficial segue intacto. Ver [relatório consolidado da Etapa 28](ETAPA_28_VALIDACAO_PROMOCAO.md).

## Estado atual — Etapa 28.1 (30/11/2026)

A candidata foi corrigida sem promoção. Os validadores cobrem concordância nominal básica, artigos, redundância, objetivo ligado ao evento, interferência do obstáculo, recompensa e progressão operacional por dificuldade. Nos mesmos 640 pedidos da Etapa 27, obteve 611 textos distintos (95,47%) e 174 estruturas causais; em 480 seeds inéditas, 480 textos distintos e 458 estruturas causais. Em 120 comparações controladas, objetivo, obstáculo e plano operacional mudaram em 120/120. Os 32 contextos tiveram 15/15 pedidos distintos cada. Houve uma duplicação em 1/15 lotes consecutivos após o limite de quatro tentativas. O modo oficial segue como padrão; Aurora continua experimental e não foi usada. API/Docker não foram validados nesta etapa. Relatório: [Etapa 28.1](ETAPA_28_1_QUALIDADE_COMBINATORIA.md).

## Estado atual — V5.6 (01/12/2026)

O dataset de missões tem 298 registros declarados pelo autor como produção própria assistida por Gemini. O usuário declarou que o professor permite seu uso acadêmico; manifesto não aponta documento comprobatório. A Gold mantém 107 treino, 11 validação e 14 teste interno, particionados por famílias. Fine-tuning do MiniGPT V5 autoral selecionou Carolina final entre três checkpoints; 5 épocas terminaram em 56,1 s. Loss melhorou, mas 0/14 gerações do teste passaram validadores automáticos. A API e a interface têm caminho experimental neural sem fallback, enquanto o gerador anterior continua padrão. Não promover V5; usar os 14 casos apenas como resultado de avaliação já concluída, nunca para ajuste. Ver [relatório V5.6](V5.6_FINE_TUNING_MISSOES.md).

## V5.8 ? Etapa 2: dataset combinatório supervisionado (02/12/2026)

O usuário declarou autorização do professor para usar missões do motor combinatório próprio como supervisão; não foi fornecido documento comprobatório. Foram preparados 4.500 pares sintéticos por geração local, 4.396 planos, 1.955 assinaturas estruturais, no máximo duas realizações por plano. Partilhamento por contexto: 3.455/525/520 train/validation/test, 810.884 tokens alvo com o BPE V5 congelado. DVC atualizado e enviado ao remote local. Sem treino, alteração de checkpoint ou tokenizador. 219/480 condições não receberam amostra; validadores são heurísticos e existem padrões lexicais compartilhados entre splits. [Relatório](V5.8_ETAPA_2_DADOS_COMBINATORIAIS.md).

## V5.9 — integração experimental e encerramento (02/12/2026)

Run02, época 1, foi conectado à rota V5 experimental com decodificação livre e sem fallback textual. A seleção de contexto consulta exclusivamente exemplos de treino e a rota tenta no máximo oito candidatas neurais. O gerador oficial continua padrão. A suíte final passou com 221 testes, 0 falhas, 0 erros e 56 skips. API real e recuperação DVC isolada foram verificadas. Docker e geração interativa no browser não puderam ser executados. O treinamento opcional não foi iniciado para evitar disputa pelo contexto CUDA de outro processo; nenhum peso foi alterado. Consulte [V5.9_FINAL.md](V5.9_FINAL.md).
