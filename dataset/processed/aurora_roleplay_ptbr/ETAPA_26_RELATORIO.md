# Etapa 26 — Validação e integração experimental do Aurora

## Resultado executivo

Foram revisadas todas as **160 sugestões**. 47 foram selecionadas como premissas ficcionais para o experimento, 60 rejeitadas e 53 mantidas pendentes de revisão humana. A candidata foi injetada somente por parâmetro opcional do motor durante avaliação local; a base oficial, serviço/API, frontend e checkpoint não foram promovidos nem substituídos.

O experimento elevou a diversidade textual e os esqueletos, mas **não atingiu a meta de 70% de textos distintos**. A taxa aumentou de 20,0% para 27,5%; a repetição exata caiu de 80,0% para 72,5%. Validadores estruturais, semânticos e causais automatizados passaram em ambas, mas a revisão de amostras revelou limites que impedem considerar isso uma validação de coerência semântica humana. Recomendação: manter em quarentena experimental.

## Revisão das sugestões e procedência

Cada uma das 160 linhas de `context_expansion_candidates.jsonl` tem uma decisão individual em `suggestion_decisions.jsonl`, com contexto, arquivo/linha, hash SHA-256 do setup, escores lexicais, classe de evento heurística, motivo e registro de que nenhuma fala de diálogo foi usada. Os status aceitos significam elegibilidade para este experimento, não confirmação factual do mundo ou aprovação acadêmica.

| Status | Quantidade | Uso |
| --- | ---: | --- |
| Aceita para experimento | 47 | Premissas do campo `system`, sob o filtro local |
| Rejeitada | 60 | Divergência de tema ou sem âncora específica do contexto |
| Revisão humana | 53 | Tema/associação ambígua ou evento insuficiente |

Decisões por motivo:

- 47: aceita para experimento: premissa explícita no campo system, tema concordante e ligação lexical forte; fala de personagem não utilizada
- 47: rejected: a premissa fonte não menciona entidade nem objeto distintivo do contexto-alvo
- 3: rejected: classificação local da premissa diverge do tema atribuído (Fantasia)
- 5: rejected: classificação local da premissa diverge do tema atribuído (Ficção científica)
- 1: rejected: classificação local da premissa diverge do tema atribuído (Futurista)
- 4: rejected: classificação local da premissa diverge do tema atribuído (Medieval)
- 28: revisão humana: ligação lexical fraca com o contexto oficial; associação temática incerta
- 4: revisão humana: não foi identificado acontecimento explícito com regra local conservadora
- 21: revisão humana: o tema da premissa é ambíguo pelo léxico local

A fonte local declara que o Aurora é sintético, produzido com Grok-beta (x.ai), e declara MIT no front matter do README. Não houve verificação independente da procedência/licença nem avaliação da autorização acadêmica. A quantidade de trechos anteriores (263.890) não é quantidade de conhecimentos validados. Nesta etapa: **fatos de falas validados = 0; relações causais novas validadas = 0**. Nenhuma alegação de personagem foi incorporada.

## Base candidata e cobertura

`candidate_runtime_knowledge.json` conserva os domínios oficiais e anexa 47 frames experimentais derivados exclusivamente de premissas do campo `system`. Cada frame mantém arquivo, linha, id e hash de origem. A entidade/alvo e o lugar vêm do contexto oficial; acontecimento e conflito são trechos-fonte completos (até 700 caracteres no total). Motivação, obstáculo, consequência e recompensa são scaffolding genérico autoral do QuestForgeAI, identificados como tal; não são conhecimento extraído do Aurora. A candidata não utiliza os trechos de diálogo. Frames experimentais ficam presos ao `predefined_context_id` revisado.

| Tema | Premissas experimentais |
| --- | ---: |
| Fantasia | 10 |
| Medieval | 11 |
| Ficção científica | 16 |
| Futurista | 10 |

Frames cobrem 20/32 contextos; os restantes não receberam candidato aceito. A lista exata por contexto está no `knowledge_validation_summary.json`.

## Avaliação pareada (640 pedidos por versão)

Mesmo tema, tipo `Exploração`, dificuldade `Médio`, 20 seeds (0–19) por cada contexto oficial, checkpoint `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`. A ordem e parâmetros foram iguais; o motor recebeu conhecimento oficial ou a candidata isolada.

| Métrica | Oficial | Candidata | Diferença |
| --- | ---: | ---: | ---: |
| Missões válidas | 640 | 640 | +0 |
| Textos distintos | 128 | 176 | +48 |
| Taxa de textos distintos | 20.0% | 27.5% | +7,5 p.p. |
| Repetições exatas | 512 | 464 | -48 |
| Títulos distintos | 59 | 86 | +27 |
| Objetivos distintos | 59 | 86 | +27 |
| Obstáculos distintos | 38 | 35 | -3 |
| Esqueletos distintos | 60 | 88 | +28 |
| Pares similares (Jaccard ≥ 0,80) | 2508 | 1687 | -821 |
| Aderência automatizada ao contexto | 640 | 640 | +0 |
| Validação causal automatizada | 640 | 640 | +0 |
| Validação semântica automatizada | 640 | 640 | +0 |
| Latência média (ms) | 4.994 | 5.520 | +0.526 |

A contagem semântica aproximada é o número de pares não idênticos cujo Jaccard de conjuntos de palavras de conteúdo em CONTEXTO/OBJETIVO/OBSTÁCULO/RECOMPENSA atinge 0,80. É um proxy lexical sensível a vocabulário compartilhado, não modelo semântico nem julgamento humano. Contradições não foram adjudicadas. Aderência permanece 640/640 porque cada saída conserva o acontecimento oficial do contexto; essa métrica, portanto, não comprova que cada premissa Aurora acrescentada seja coerente.

### Resultados por tema

| Tema | Textos distintos oficial → candidata | Esqueletos oficial → candidata | Válidas oficial/candidata |
| --- | ---: | ---: | ---: |
| Fantasia | 24 → 35 | 16 → 22 | 160/160 de 160 |
| Medieval | 28 → 42 | 13 → 22 | 160/160 de 160 |
| Ficção científica | 45 → 58 | 18 → 25 | 160/160 de 160 |
| Futurista | 31 → 41 | 13 → 19 | 160/160 de 160 |

### Resultados por contexto

Valores de textos e esqueletos são contagens distintas em 20 pedidos. `Frames usados` conta saídas cuja premissa veio de um frame Aurora; em contextos sem candidato, a execução candidata recai na base oficial.

| Contexto | Aceitos | Frames usados | Textos distintos O → C | Esqueletos O → C | Válidas C |
| --- | ---: | ---: | ---: | ---: | ---: |
| floresta-criaturas | 1 | 5 | 7 → 8 | 7 → 8 | 20/20 |
| reino-maldicao | 3 | 12 | 5 → 8 | 5 → 6 | 20/20 |
| ruinas-magicas | 3 | 14 | 2 → 6 | 2 → 4 | 20/20 |
| conflito-magos | 1 | 20 | 2 → 2 | 2 → 2 | 20/20 |
| montanhas-anoes | 0 | 0 | 2 → 2 | 2 → 2 | 20/20 |
| aldeia-dragoes | 0 | 0 | 2 → 2 | 2 → 2 | 20/20 |
| artefato-desaparecido | 2 | 14 | 2 → 5 | 2 → 4 | 20/20 |
| portal-dimensional | 0 | 0 | 2 → 2 | 2 → 2 | 20/20 |
| sucessao-trono | 3 | 12 | 6 → 9 | 6 → 6 | 20/20 |
| castelo-cercado | 1 | 10 | 2 → 4 | 2 → 4 | 20/20 |
| vilarejo-saqueadores | 0 | 0 | 2 → 2 | 2 → 2 | 20/20 |
| corte-desaparecimento | 0 | 0 | 4 → 4 | 4 → 4 | 20/20 |
| conflito-reinos | 2 | 8 | 6 → 9 | 6 → 8 | 20/20 |
| caravana-desaparecida | 3 | 14 | 2 → 6 | 2 → 4 | 20/20 |
| conspiracao-nobres | 1 | 8 | 4 → 6 | 4 → 6 | 20/20 |
| fortaleza-abandonada | 1 | 20 | 2 → 2 | 2 → 2 | 20/20 |
| planeta-desconhecido | 3 | 12 | 5 → 8 | 5 → 6 | 20/20 |
| estacao-abandonada | 4 | 8 | 9 → 11 | 9 → 9 | 20/20 |
| contato-alienigena | 4 | 12 | 8 → 11 | 8 → 7 | 20/20 |
| nave-desaparecida | 2 | 10 | 5 → 7 | 5 → 6 | 20/20 |
| anomalia-cosmica | 3 | 13 | 4 → 7 | 4 → 5 | 20/20 |
| experimento-descontrole | 0 | 0 | 7 → 7 | 7 → 7 | 20/20 |
| colonia-ameacada | 0 | 0 | 2 → 2 | 2 → 2 | 20/20 |
| lua-distante | 0 | 0 | 5 → 5 | 5 → 5 | 20/20 |
| rebeliao-robos | 0 | 0 | 2 → 2 | 2 → 2 | 20/20 |
| megacorporacao-corrupta | 2 | 10 | 4 → 6 | 4 → 5 | 20/20 |
| cidade-cyberpunk | 0 | 0 | 2 → 2 | 2 → 2 | 20/20 |
| ia-descontrolada | 0 | 0 | 6 → 6 | 6 → 6 | 20/20 |
| rede-comprometida | 4 | 14 | 4 → 8 | 4 → 5 | 20/20 |
| distrito-abandonado | 1 | 5 | 6 → 7 | 6 → 7 | 20/20 |
| humanos-androides | 0 | 0 | 2 → 2 | 2 → 2 | 20/20 |
| tecnologia-roubada | 3 | 12 | 5 → 8 | 5 → 6 | 20/20 |

## Amostras reais sem edição manual

As amostras abaixo são cópias diretas das saídas gravadas pelo avaliador; apenas o bloco de código as delimita. Cada par usa a mesma seed e parâmetros.

### `floresta-criaturas`, seed 7

**Oficial**

```text
[TEMA] Fantasia
[DIFICULDADE] Médio
[TIPO] Exploração
[TITULO] Localizar a trilha até a câmara das fontes
[CONTEXTO] A floresta encantada abriga criaturas míticas. Uma exploradora não retornou da câmara das fontes. Marcas recentes indicam que uma criatura fechou a passagem. A equipe perde contato com quem mapeia as ruinas.
[OBJETIVO] Localizar a trilha até a câmara das fontes e confirmar o local com as pessoas responsáveis. A missão termina quando a localização da trilha até a câmara das fontes for confirmada.
[OBSTACULO] As marcas da criatura mudam com a luz e a entrada exige uma rota alternativa. Uma informação precisa ser confirmada antes de agir.
[RECOMPENSA] Após a condição de sucesso ser confirmada, a confirmação sobre a trilha até a câmara das fontes é transmitida às pessoas que aguardavam a informação.
[FIM]
```

**Candidata**

```text
[TEMA] Fantasia
[DIFICULDADE] Médio
[TIPO] Exploração
[TITULO] Localizar a trilha até a câmara das fontes
[CONTEXTO] A floresta encantada abriga criaturas míticas. Uma exploradora não retornou da câmara das fontes. Marcas recentes indicam que uma criatura fechou a passagem. A equipe perde contato com quem mapeia as ruinas.
[OBJETIVO] Localizar a trilha até a câmara das fontes e confirmar o local com as pessoas responsáveis. A missão termina quando a localização da trilha até a câmara das fontes for confirmada.
[OBSTACULO] As marcas da criatura mudam com a luz e a entrada exige uma rota alternativa. Uma informação precisa ser confirmada antes de agir.
[RECOMPENSA] Após a condição de sucesso ser confirmada, a confirmação sobre a trilha até a câmara das fontes é transmitida às pessoas que aguardavam a informação.
[FIM]
```

### `ruinas-magicas`, seed 7

**Oficial**

```text
[TEMA] Fantasia
[DIFICULDADE] Médio
[TIPO] Exploração
[TITULO] Localizar a trilha até a câmara das fontes
[CONTEXTO] Exploradores encontraram ruínas antigas e localizaram inscrições arcanas. Uma exploradora não retornou da câmara das fontes. Marcas recentes indicam que uma criatura fechou a passagem. A equipe perde contato com quem mapeia as ruinas.
[OBJETIVO] Localizar a trilha até a câmara das fontes e confirmar o local com as pessoas responsáveis. A missão termina quando a localização da trilha até a câmara das fontes for confirmada.
[OBSTACULO] As marcas da criatura mudam com a luz e a entrada exige uma rota alternativa. Uma informação precisa ser confirmada antes de agir.
[RECOMPENSA] Após a condição de sucesso ser confirmada, a confirmação sobre a trilha até a câmara das fontes é transmitida às pessoas que aguardavam a informação.
[FIM]
```

**Candidata**

```text
[TEMA] Fantasia
[DIFICULDADE] Médio
[TIPO] Exploração
[TITULO] Localizar as inscrições arcanas
[CONTEXTO] Exploradores encontraram ruínas antigas e localizaram inscrições arcanas. Nas profundezas das Cavernas de Lyrnfall, sob o Reino de Aetherwynd, onde estalactites de cristal emitem um brilho espectral e o ar vibra com ressonâncias mágicas instáveis, dois exploradores confrontam um pedestal rachado. Sobre ele, um Coração de Obsidiana — um artefato vivo que pulsa como um coração, absorvendo a essência mágica ao redor e ameaçando drenar a vida de toda a região se não for contido. A situação descrita permanecer sem uma resposta verificada.
[OBJETIVO] Localizar as inscrições arcanas e confirmar o local com as pessoas responsáveis. A missão termina quando a localização das inscrições arcanas for confirmada.
[OBSTACULO] As condições descritas na premissa podem alterar o percurso; a equipe deve confirmar a rota antes de agir. Uma informação precisa ser confirmada antes de agir.
[RECOMPENSA] Após a condição de sucesso ser confirmada, a confirmação sobre as inscrições arcanas é transmitida às pessoas que aguardavam a informação.
[FIM]
```

### `sucessao-trono`, seed 7

**Oficial**

```text
[TEMA] Medieval
[DIFICULDADE] Médio
[TIPO] Exploração
[TITULO] Localizar a carta da corte autenticada
[CONTEXTO] Casas rivais disputam a sucessão do trono e reivindicam o direito à coroa. A troca da guarda coincide com a chegada de uma carta selada. A carta não possui o selo que confirma a ordem da corte. Uma patrulha pode abandonar a fronteira sem autorização.
[OBJETIVO] Localizar a carta da corte autenticada e confirmar o local com as pessoas responsáveis. A missão termina quando a localização da carta da corte autenticada for confirmada.
[OBSTACULO] Os mensageiros chegaram por estradas diferentes e os registros de passagem estão incompletos. Uma informação precisa ser confirmada antes de agir.
[RECOMPENSA] Após a condição de sucesso ser confirmada, a confirmação sobre a carta da corte autenticada é transmitida às pessoas que aguardavam a informação.
[FIM]
```

**Candidata**

```text
[TEMA] Medieval
[DIFICULDADE] Médio
[TIPO] Exploração
[TITULO] Localizar o direito de passagem na ponte
[CONTEXTO] Casas rivais disputam a sucessão do trono e reivindicam o direito à coroa. Dois condados cobram pedagio pela mesma ponte. Cada condado apresenta um mapa de limites diferente. O comercio entre as aldeias pode parar.
[OBJETIVO] Localizar o direito de passagem na ponte e confirmar o local com as pessoas responsáveis. A missão termina quando a localização do direito de passagem na ponte for confirmada.
[OBSTACULO] Os mapas foram copiados em escalas diferentes e nenhum deles marca o vau. Uma informação precisa ser confirmada antes de agir.
[RECOMPENSA] Após a condição de sucesso ser confirmada, a confirmação sobre o direito de passagem na ponte é transmitida às pessoas que aguardavam a informação.
[FIM]
```

## Diversidade e limites causais observados

O mecanismo anterior de `generate()` exclui `frame_id` já usado dentro de uma chamada em lote. O protocolo de 640 usa chamadas unitárias `generate_one()`, então essa prevenção não atua nele. Ela só evita reutilizar o mesmo frame numa sequência de lote; não evita textos iguais provenientes de frames distintos nem cobre gerações unitárias. A seed controla a intenção neural amostrada, escolha de frame e variação de realização, mas o espaço de frames/intenções e moldes de objetivo/obstáculo continua pequeno. A avaliação confirma esse limite: mesmo com 47 frames, só 176 textos/88 esqueletos distintos em 640 pedidos.

As amostras também expõem uma falha do gate automático: validadores passam com uma premissa acrescentada que pode ter conexão fraca ou indireta com o contexto, e a geração pode repetir a frase-base e usar scaffolding genérico para objetivo/obstáculo/recompensa. Por exemplo, no contexto de sucessão do trono, uma saída acrescenta uma premissa sobre pedágio entre condados. Isso é historicamente plausível, mas não tem relação causal demonstrada com a disputa sucessória. A candidata reduz algumas repetições por adicionar premissas textuais; não amplia com segurança toda a cadeia evento→objetivo→obstáculo→consequência.

## Arquivos e verificações

- Criado `experiments/validate_aurora_knowledge.py` para decisão rastreável por sugestão e geração da candidata runtime isolada.
- Criado `experiments/evaluate_aurora_paired.py` para as 1.280 execuções pareadas e métricas por tema/contexto.
- Criado `experiments/write_stage26_report.py` para reproduzir este relatório dos JSON de medição.
- `backend/hybrid/generator.py`: parâmetro opcional `knowledge`; o default continua carregando a base oficial.
- `backend/hybrid/semantic_planner.py`: frames experimentais com id de contexto são filtrados para não cruzar contextos.
- Saídas: `suggestion_decisions.jsonl`, `knowledge_validation_summary.json`, `candidate_runtime_knowledge.json`, `evaluation_official_640.jsonl`, `evaluation_candidate_640.jsonl`, `evaluation_paired_summary.json`.
- Checkpoint não alterado; nenhum treinamento, backward, API externa ou mudança de interface.
- Verificações: validador das 160 sugestões; avaliação pareada de 640+640; `python -m unittest backend.tests.test_semantic_context backend.tests.test_predefined_contexts backend.tests.test_generated_validation` — 27 testes aprovados, sem treinamento.

## Recomendação

Não promover a candidata. Apesar da melhora de 7,5 pontos na taxa de textos distintos, a taxa final é 27,5%, muito abaixo da meta de 70%; obstáculos distintos caíram de 38 para 35; 12 contextos não ganharam frames; 53 sugestões continuam pendentes; e 0 relações causais novas foram validadas. A validade automatizada 640/640 não substitui revisão humana de coerência e de procedência. Confirmar a licença declarada e autorização acadêmica, revisar manualmente as 53 pendências e as 47 premissas selecionadas e, então, redesenhar o compositor para vincular eventos a objetivos/obstáculos compatíveis antes de qualquer nova avaliação de promoção.
