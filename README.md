# QuestForge

## Estado de entrega - Etapas 23 e 24

A aplicacao final usa o gerador neuro-simbolico v2, com frontend e API locais. A matriz oficial passou em 180/180 validacoes automaticas; a revisao qualitativa ainda encontrou formulas repetidas e ligacoes narrativas fracas em alguns casos. A prontidao e de MVP offline com revisao humana, nao de publicacao automatica. A V4 permanece experimental. Relatorio, amostras, artefatos e comandos: [Etapas 23 e 24](docs/ETAPA_23_24_ENTREGA_FINAL.md).

Para executar: `docker compose up --build -d` e abra `http://localhost:8000`. Encerre com `docker compose down`.


## Descrição

QuestForge é um projeto acadêmico de Inteligência Artificial Generativa para criar missões de jogos com base nas escolhas fornecidas pelo usuário.

## Objetivo acadêmico

Organizar e desenvolver, de forma documentada, um sistema experimental que explore fundamentos de redes neurais e Transformers em uma tarefa de geração de texto para jogos.

## Ambiente observado

- Python 3.14.4
- PyTorch 2.14.1+cu130
- NVIDIA GeForce GTX 1650 com 4 GB de VRAM
- Arquitetura MiniGPT baseada em Transformers
- Flask para comunicação entre backend e frontend
- HTML, CSS e JavaScript no frontend

O Python global e CUDA foram verificados. O `.venv` existente aponta para Python 3.15.2 em um caminho inacessível; não foi recriado.

## Estrutura do projeto

```text
QuestForgeAI/
├── backend/
│   ├── model/
│   ├── training/
│   └── generation/
├── frontend/
│   ├── css/
│   ├── js/
│   └── assets/
├── dataset/
├── checkpoints/
├── docs/
│   ├── etapas/
│   ├── imagens/
│   ├── resultados/
│   ├── 01 - planejamento.md
│   ├── 02 - fundamentacao_teorica.md
│   ├── 03 - diario_de_desenvolvimento.md
│   ├── 04 - arquitetura_do_sistema.md
│   ├── 05 - testes_e_resultados.md
│   └── 06 - referencias.md
├── requirements.txt
└── README.md
```

## Situação atual

- **Dataset:** 500 missões em `dataset/quests.txt`, sem títulos repetidos, com distribuição equilibrada por tema/tipo e 157 caracteres compatíveis com o tokenizador.
- **Divisão:** manifesto agrupado por famílias em `dataset/splits_manifest.json` (400 treino, 50 validação, 50 teste). O carregador de treinamento não expõe o conjunto de teste.
- **Modelo:** treinamento novo do zero concluído em 10.000 iterações com cobertura corrigida; melhor checkpoint de validação completa em 5.000: `checkpoints/etapa_11_3_2026-11-26/questforge_best_val_iter_5000.pt`. Tokenizador permanece em 157 caracteres. Checkpoints antigos foram preservados.
- **Qualidade generativa:** completude estrutural melhorou, mas as saídas ainda contêm pseudopalavras e baixa coerência. O modelo não está pronto para a interface; a loss menor não comprova qualidade linguística.
- **Cobertura e avaliação:** treino cobre 400 missões e validação 50/50, sem usar o conjunto reservado de teste. Avaliação completa, gráficos e saídas brutas estão em `artifacts/etapa_11_3_2026-11-26/`.
- **Continuidade:** Consulte [`docs/CONTEXTO_QUESTFORGE.md`](docs/CONTEXTO_QUESTFORGE.md) para o estado técnico, resultados, configuração sugerida e comandos.
- **Testes:** `python backend/tests/test_prepare_data.py` e `python -m unittest discover -s backend/tests -v`.
- **Resultados e continuidade:** [`artifacts/evaluation_preliminar_2026-11-26/`](artifacts/evaluation_preliminar_2026-11-26/) reúne o primeiro histórico e amostras; [`artifacts/etapa_11_3_2026-11-26/`](artifacts/etapa_11_3_2026-11-26/) contém a avaliação corrigida, métricas, gráficos e novas gerações. O conjunto de teste permanece reservado.

## Etapa 11.4 — Modelo BPE experimental

Foi implementado um tokenizer byte-BPE de 4.096 tokens, MiniGPT autoral pré-treinado em literatura local e especializado nas 400 missões de treino. Checkpoints, configs, gráficos e avaliações estão em [`artifacts/etapa_11_4_2026-11-26/`](artifacts/etapa_11_4_2026-11-26/). O melhor checkpoint especializado está em `checkpoints/etapa_11_4_2026-11-26/specialization_from_best_v3/` (não versionado pelo Git).

A validação estrutural do BPE atingiu no máximo 16/25 no lote pareado; as amostras ainda têm pseudopalavras, títulos repetidos e narrativa incoerente. **O modelo não está pronto para integrar à interface.** As 50 missões do teste permanecem reservadas. Consulte [`docs/CONTEXTO_QUESTFORGE.md`](docs/CONTEXTO_QUESTFORGE.md) e [`docs/05 - testes_e_resultados.md`](docs/05%20-%20testes_e_resultados.md).

Exemplo de geração offline no PowerShell:

```powershell
python -m backend.generation.bpe_cli --checkpoint checkpoints/etapa_11_4_2026-11-26/specialization_from_best_v3/questforge_specialization_from_best_v3_best_002000.pt --tema Fantasia --tipo Exploração --dificuldade Média --temperatura 0.9 --top-k 40 --max-new-tokens 800
```


## QuestForgeAI V3 — Etapa 12

### Estado V4 — Etapa 22

A avaliação dos checkpoints V4-A está em [Etapa 22 — avaliação generativa](docs/ETAPA_22_AVALIACAO_GENERATIVA_V4.md). V4 ainda não está pronto para integração: a completude foi 8/12 na avaliação original e 2/16 (melhor checkpoint) em pedidos inéditos. A etapa foi somente inferência, sem alterar pesos; o conjunto de teste continua reservado.

Foi acrescentado um gerador neuro-simbólico offline; os MiniGPTs por caracteres e BPE permanecem como modos experimentais. A CLI aceita tema e tipo livres, dificuldade, descrição, universo, restrições, seed, quantidade e JSON. O planejador MLP usou 400 missões de treino e 50 de validação; o teste não foi acessado. A estrutura é válida, mas a narrativa ainda é formulaica. Use como integração experimental, não como gerador padrão sem revisão humana. Consulte [resultados completos](docs/etapa_12_resultados.md).

Com o checkpoint local, comando PowerShell testado na raiz:

```powershell
python -m backend.hybrid.cli --tema "Terror psicológico" --tipo "Investigação" --dificuldade "Difícil" --descricao "Um hospital abandonado onde os relógios param à meia-noite." --seed 314 --formato texto
```

O checkpoint ativo `checkpoints/hybrid/narrative_planner_best_v2.pt` é ignorado pelo Git, como os demais pesos. Outra cópia do repositório precisa receber esse arquivo.
# Knowledge expansion (Etapa 12.1)

The offline hybrid generator loads `backend/hybrid/world_knowledge.json` automatically alongside the v2 planner. Profiles are data-driven and may be extended without adding theme-specific generator functions. Run interactively with `python -m backend.hybrid.cli --interativo`; it asks for theme and difficulty. The 200-request paired evaluation is in `artifacts/etapa_12_1_2026-11-27/`.


## Etapa 12.2

O realizador usa evento e alvo do plano causal aprovado. Avaliacao de 100 pedidos e amostras UTF-8: `artifacts/etapa_12_2_2026-11-27/`. Comando: `python -m backend.hybrid.cli --tema "Festas" --tipo "Exploracao" --dificuldade "Media" --seed 99100 --quantidade 5`.

## Etapa 12.3 - representação semântica e realização textual

A realização passou a construir alvos nominais concretos, objetivos e condições de sucesso por intenção, títulos curtos e recompensas concedidas somente após a conclusão. O plano causal agora registra estado da entidade, evento, local, causa, ação, alvo da ação, finalidade e condição que libera a recompensa. A seleção de intenção tem alternativas compatíveis para os tipos Proteção e Reparo; descrições personalizadas podem fornecer a entidade-alvo quando ela é identificável.

A comparação foi repetida com 100 solicitações e os mesmos prompts/seeds da Etapa 12.2, usando checkpoints/hybrid/narrative_planner_best_v2.pt. Resultado: 100 atendidas, 0 rejeitadas; 100/100 estruturalmente completas com [FIM]; 100/100 aceitas pelo validador causal; 74 missões distintas e 52 títulos distintos, acima das 51 e 44 anteriores. A heurística de frases regressivas sinalizou 0 saídas e os 100 textos preservaram caracteres acentuados.

A avaliação humana de dez exemplos foi separada das contagens automatizadas. Os exemplos agora vinculam melhor a ação ao problema, mas ainda apresentam fórmulas reutilizadas para obstáculos e recompensas, e alguns objetivos de localização podem ser redundantes quando a entidade já é conhecida. Ver artifacts/etapa_12_3_2026-11-27/.

A suíte completa passou: 91 testes. Os testes da suíte incluem rotinas pequenas de treino sintético em diretórios temporários; nenhum treinamento definitivo foi executado e nenhum checkpoint ou dataset original foi alterado. O conjunto de teste reservado não foi utilizado.
# Etapa 13 — Docker para inferência

O gerador neuro-simbólico pode ser executado em container Linux com PyTorch CPU, sem API externa, datasets ou portas abertas. A imagem incorpora somente o checkpoint oficial v2 (SHA-256 `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`); como ele não é versionado, obtenha-o do responsável pelo projeto e coloque-o em `checkpoints/hybrid/narrative_planner_best_v2.pt` antes de construir.

```powershell
docker compose build
docker compose run --rm questforge-ai --tema "Fantasia" --tipo "Exploração" --dificuldade "Fácil" --seed 1301
docker compose run --rm questforge-ai --tema "Futebol" --tipo "Investigação" --dificuldade "Média" --seed 1306 --quantidade 5
docker compose logs -f questforge-ai
docker compose down
```

O runtime está configurado sem rede. Em 28/11/2026, a imagem foi construída e cinco gerações passaram no container Linux/CPU; a inspeção confirmou PyTorch 2.14.1+cpu e NumPy 2.2.6. As saídas brutas e limitações narrativas estão em [`artifacts/etapa_13_1_2026-11-28/`](artifacts/etapa_13_1_2026-11-28/). Consulte [`docs/ETAPA_13_DOCKER.md`](docs/ETAPA_13_DOCKER.md) para o build, hash e comandos.

## Etapa 14 — API local do QuestForgeAI (28/11/2026)

Foi criada uma API HTTP local em `backend/api/`, reutilizando o gerador híbrido v2 e o checkpoint oficial já empacotado. A aplicação carrega o checkpoint e a base simbólica no início do processo, usa CPU, mantém o planejador em `eval()` e executa inferência sob `torch.inference_mode()` com sincronização para chamadas concorrentes. Endpoints: `GET /health`, `GET /api/v1/model/info`, `POST /api/v1/missions/generate` e `GET /openapi.json`. O Swagger UI foi desativado para evitar dependência de CDN; o contrato OpenAPI permanece local.

O Compose mantém o serviço CLI no perfil `cli` com rede `none`, acrescenta `questforge-api` apenas na rede Docker interna e publica o gateway em `127.0.0.1:8000`. O gateway só pode abrir conexões de saída para o backend interno e roda como UID 10001 depois de configurar o firewall. Testes de conexão externa foram bloqueados no backend e no gateway. O JSON do gateway declara UTF-8 para evitar que clientes PowerShell legados interpretem acentos pela página de código do Windows.

Validação em Docker Desktop/WSL: imagem `questforgeai:etapa13`, ID `sha256:70a78b820eba7b5d47134c8fbf8424da6b7aadd2e73534a8c6c2b444f5e5229b`, 315.772.070 bytes. Runtime: Python 3.12.12, PyTorch 2.14.1+cpu, NumPy 2.2.6, FastAPI 0.165.0, Pydantic 2.14.4, Uvicorn 0.55.0; 3.850 parâmetros, checkpoint v2 em CPU. Foram atendidos cinco pedidos HTTP (Fantasia, Festas, Terror psicológico, Cyberpunk e universo submarino personalizado); todos retornaram oito campos e passaram a validação estrutural/causal declarada pela API. Suíte local: 92 testes executados, 91 passaram e um teste da API foi ignorado por depender das bibliotecas disponíveis somente na imagem. Dentro da imagem, os seis testes da API passaram. As cinco respostas HTTP brutas estão em `artifacts/etapa_14_2026-11-28/http_requests.json`.

Os testes confirmam integração, serialização e isolamento, mas não certificam qualidade semântica. A inspeção dos exemplos ainda mostra fórmulas repetidas e casos em que o tema pedido não se reflete claramente no evento ou alvo. A API é uma interface local experimental, e as missões precisam de revisão antes de uso como conteúdo final. Nenhum treinamento definitivo foi executado, e nenhum checkpoint/dataset foi alterado. A suíte geral inclui pequenos testes sintéticos de treino em diretórios temporários; não foram usados para atualizar pesos do modelo do projeto. Nenhum commit ou push foi realizado.

Consulte [Etapa 14 — API local](docs/ETAPA_14_API.md) para endpoints, contrato e detalhes de isolamento. Para iniciar e consultar a API pelo PowerShell:

```powershell
docker compose up -d questforge-api questforge-local-gateway
$body = @{ tema = 'Fantasia'; tipo = 'Exploração'; dificuldade = 'Fácil'; seed = 1401 } | ConvertTo-Json -Depth 8; Invoke-RestMethod http://localhost:8000/api/v1/missions/generate -Method Post -ContentType 'application/json; charset=utf-8' -Body $body | ConvertTo-Json -Depth 12
docker compose logs -f questforge-api questforge-local-gateway
docker compose down
```

## Etapa 15 — Interface local do QuestForgeAI (28/11/2026)

Foi criada uma interface responsiva em HTML, CSS e JavaScript sem framework ou dependências de frontend. A escolha evita uma cadeia de instalação/build para uma aplicação pequena e mantém os arquivos servidos localmente, sem CDN, fontes remotas ou telemetria. O gateway da Etapa 14 entrega `/` e os três arquivos estáticos permitidos, além de encaminhar `/health`, `/api/v1/model/info`, `/api/v1/missions/generate` e `/openapi.json` ao backend. Navegador e API compartilham `http://localhost:8000`.

O frontend implementa gerador com campos livres e limites da API, descrição/universo/restrições, lote de até cinco, seed de 63 bits, estado real de saúde, informações do modelo, resultados, cópia, exportação TXT/JSON, repetição com seed e nova variação, além de histórico local limitado a 50 entradas com pesquisa, filtro, reabertura e exclusão. A CSP permite somente ativos e conexões da própria origem. A imagem `questforgeai:etapa15` tem 315.930.630 bytes e mantém o checkpoint v2 SHA-256 `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`.

Validação: build/Compose concluídos; sete solicitações HTTP reais (Fantasia medieval, Cyberpunk, Terror psicológico, Futebol, organização de festivais, civilização submarina e universo personalizado) foram atendidas e retornaram os oito campos. Lote de cinco retornou cinco seeds sequenciais; repetir prompt/seed reproduziu a resposta; entrada inválida retornou HTTP 422. Suíte do projeto: 92 testes executados, 91 aprovados e um teste da API ignorado no host; os seis testes da API passaram na imagem. CLI anterior executada com sucesso no perfil `cli` e rede `none`. Os testes de saída externa foram bloqueados no backend e no gateway. Saídas e metadados estão em `artifacts/etapa_15_2026-11-28/`.

Chrome confirmou visualmente o indicador real, formulário, geração de duas missões, histórico local, filtro, reabertura e página Sobre com 3.850 parâmetros e CPU. A inspeção também confirma que a narrativa continua experimental: os validadores formais não medem qualidade; exemplos podem conter alvos ou linguagem genéricos. Nenhum treinamento definitivo, alteração de checkpoint/dataset, commit ou push ocorreu. Os testes unitários gerais incluem pequenos treinos sintéticos em diretórios temporários.

Para abrir o frontend local do QuestForgeAI, consulte [Etapa 15 — Frontend](docs/ETAPA_15_FRONTEND.md). A aplicação usa a mesma origem da API:

```powershell
$docker = 'C:\Users\wesle\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe'; & $docker compose up -d questforge-api questforge-local-gateway
Start-Process http://localhost:8000
```

## Etapa 15.1 — interpretação contextual, coerência e diversidade (28/11/2026)

O planejador simbólico agora ancora objetivos nas entidades e acontecimentos descritos, trata tipos como Sabotagem e mediação de modo mais fiel, reduz seleção de eventos esportivos repetitivos e impede que campos avançados automáticos de exemplo contaminem pedidos posteriores. A versão atual foi reconstruída na imagem Docker questforgeai:etapa15; 106 testes passaram (1 ignorado), mais seis testes da API dentro do container. As baterias pareadas usaram o mesmo checkpoint/seeds em 100 pedidos gerais e 100 de Futebol antes/depois. Em Futebol, alvos de equipamento caíram de 91 para 3 e esqueletos repetidos de 82% para 20%. Na bateria geral, âncoras em objetivos passaram de 1/90 para 90/90, porém a repetição medida piorou de 52% para 86%; por isso a diversidade geral continua pendente. A interface serviu HTML e ativos HTTP 200, mas o teste visual no navegador não foi possível nesta sessão. Confira o parecer, métricas, limitações e comandos em [Etapa 15.1](docs/ETAPA_15_1_COERENCIA_E_DIVERSIDADE.md); saídas brutas estão em [artifacts/etapa_15_1_2026-11-28](artifacts/etapa_15_1_2026-11-28/).
## Etapa 15.2 — avaliação de geração neural condicionada (28/11/2026)

Foi realizado um piloto offline de ajuste por instruções com o MiniGPT BPE autoral (5,86 milhões de parâmetros), preservando os pesos oficiais. Na comparação pareada de 12 pedidos inéditos, a completude estrutural subiu de 0/12 para 3/12, mas a coerência e o uso das descrições continuaram insuficientes; o piloto não foi integrado à API ou à interface. O gerador de produção segue sendo o neuro-simbólico da Etapa 15.1. Configuração, checkpoints experimentais, saídas brutas, loss, gráfico e limitações estão em [Etapa 15.2](docs/ETAPA_15_2_GERACAO_NEURAL_CONDICIONADA.md) e [artifacts/etapa_15_2_2026-11-29](artifacts/etapa_15_2_2026-11-29/).

## Etapa 15.3 — ajuste supervisionado condicionado (28/11/2026)

Foram derivados 800 pares de treino e 100 de validação a partir de 400/50 missões das divisões existentes (400/50 respostas únicas e 307/43 famílias). Duas formulações de instrução compartilham cada resposta; descrições, universos e restrições ficaram vazios porque a fonte não os fornece independentemente. Ajuste experimental de 1.000 passos no MiniGPT BPE, iniciado no piloto da 15.2: loss de validação 3,4235 → 3,4043, 388.965 tokens de resposta processados, 77,77 s e pico 422.842.880 bytes de VRAM. Na avaliação estrita, o candidato completou 1/12 saídas, contra 4/12 na reprodução corrente do piloto e 12/12 apenas em validação formal do gerador 15.1. O candidato não foi integrado; a aplicação continua usando a 15.1. Detalhes, dez saídas neurais sem edição e artefatos estão em [Etapa 15.3](docs/ETAPA_15_3_TREINAMENTO_SUPERVISIONADO.md) e [artifacts/etapa_15_3_2026-11-29/corrected](artifacts/etapa_15_3_2026-11-29/corrected/).


## Etapa 15.4 — avaliação de geração neural sequencial (29/11/2026)

Dois candidatos MiniGPT de 5.857.280 parâmetros foram ajustados por 500 passos, um para campos sequenciais e outro para campos combinados a missões completas. As losses de validação chegaram a 3,6181 e 3,5631, mas ambos obtiveram 0/12 missões estritamente válidas; os prompts sequenciais também excederam a janela de 256 tokens em campos posteriores. Não integrar: a aplicação permanece no gerador neuro-simbólico 15.1. O dataset não continha descrições independentes e nenhum alvo foi fabricado; nenhum split de teste foi lido. Relatério, dez saídas brutas, gráfico e métricas: [Etapa 15.4](docs/ETAPA_15_4_GERACAO_NEURAL_SEQUENCIAL.md) e [artefatos](artifacts/etapa_15_4_2026-11-29/).

## Etapa 17.1 — aquisição condicionada do ClassiCC-PT (29/11/2026)

Foi implementado um pipeline local de metadados, leitura Parquet por intervalos HTTP limitados, retomada por revisão/shard, limpeza, deduplicação, auditoria, divisão agrupada 98/2 e contagem pelo byte-BPE QuestForge. As saídas ficam em quarentena enquanto não forem esclarecidos os termos aplicáveis aos documentos de origem. Os 11 testes offline do pipeline passaram.

Aquisição parcial: 25.000 linhas examinadas, 76 candidatos e 75.108 tokens em quarentena; 94.596.622 bytes transferidos. A licença segue `missing_or_unverified`, sem split final ou treino. Na auditoria 17.1.1, a deduplicação por ID foi removida como regra dura; os mesmos 25.000 offsets serão reprocessados, preservando os 76 candidatos. A cota de 25.000 passou a valer por execução, permitindo retomadas com o mesmo comando; há progresso a cada 500 linhas. O cartão não declara licença e os textos anteriormente rejeitados não foram guardados, impedindo medir retrospectivamente IDs com conteúdos distintos e decompor falsos positivos do filtro PII. Detalhes e limitações: [relatório da Etapa 17.1](docs/ETAPA_17_1_CONHECIMENTO_LINGUISTICO_CLASSICC_PT.md), [comparação 17.1.1](artifacts/etapa_17_1_2026-11-29/audit_comparison_17_1_1.json) e [estado da aquisição](artifacts/etapa_17_1_2026-11-29/acquisition_status.json).

## Etapa 17.5 — preparação integrada piloto dos corpora V4 (29/11/2026)

O pipeline offline produziu um índice de pré-treino com 294 documentos e 6.973.962 tokens disponíveis, em referências às fontes para evitar duplicar a literatura existente. Corpora supervisionados separados incluem 7.790 pares Aya, 199 narrativas com atributos originais e 400/50 missões autorais oficiais. 50 missões e 250 registros Aya de teste não foram usados; ClassiCC segue fora por licença não verificada. O byte-BPE 4096 não foi alterado e nenhum treino foi iniciado. Artefatos e limitações: [relatório da Etapa 17.5](docs/ETAPA_17_5_PREPARACAO_DATASETS_V4.md) e [piloto local](dataset/processed/v4/etapa_17_5_pilot_2026-11-29_20261129_124738/).

## Etapa 18 — arquitetura neural V4 e benchmark (29/11/2026)

Foram adicionados presets configuráveis sobre o MiniGPT existente: V3 (5.857.280 parâmetros), V4-A (15.970.048) e V4-B (27.583.488), todos compatíveis com o Byte-BPE 4096. Na GTX 1650, os três completaram 31 casos sintéticos FP32/FP16, batch 1/2/4/8 e probes de contexto 1024 em 90,28 s, sem OOM/instabilidade; FP16 foi mais lento. Recomendação inicial: V4-A, FP32, batch 4, contexto 512, sem treino nesta etapa. O checkpoint V3 carrega estritamente apenas na referência V3; nenhum peso foi alterado. Inventário, limites de contexto, resultados e plano estão em [Etapa 18](docs/ETAPA_18_ARQUITETURA_E_BENCHMARK.md) e [artefatos](artifacts/etapa_18_2026-11-29/).


## QuestForgeAI V4 — Etapas 19–21

A preparação incremental e o pipeline de treino sequencial V4 estão implementados. O comando de treinamento longo ainda não foi iniciado; foi executado apenas um smoke test de quatro updates em CUDA com dados liberados. A V4-A (15.970.048 parâmetros, contexto 512) é a configuração recomendada para a GTX 1650. Consulte [o relatório das Etapas 19–21](docs/ETAPA_19_21_TREINAMENTO_V4.md) para os manifests, métricas, limitações, comando retomável e status dos dados reservados.

## Etapa 24.1 — descrições personalizadas

Correção, comparação pareada, amostras e limitações: [docs/ETAPA_24_1_DESCRICOES_PERSONALIZADAS.md](docs/ETAPA_24_1_DESCRICOES_PERSONALIZADAS.md). A avaliação passou de 58/60 para 60/60 nos validadores; a repetição subiu, então a diversidade permanece pendente.
