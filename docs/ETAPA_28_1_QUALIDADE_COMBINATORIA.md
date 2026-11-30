# Etapa 28.1 — Correção da qualidade narrativa combinatória

**Data:** 30/11/2026  
**Decisão:** o candidato corrigido continua experimental e opt-in. O modo oficial continua sendo o padrão. Não houve promoção, commit ou push.

## Resultado

O candidato preservou a meta de pelo menos 70% de textos distintos no protocolo original: **611/640 (95,47%)**, com **174 estruturas causais** contra **64** na base oficial. A versão combinatória original, congelada a partir do código anterior, obteve 640/640 textos distintos e 188 estruturas causais. A correção reduziu um pouco esses dois indicadores para ganhar validações semânticas mais fortes e objetivos com progressão efetiva por dificuldade.

No protocolo de seeds inéditas, o candidato produziu **480/480 textos distintos e válidos**, com **458 estruturas causais** e **454 obstáculos distintos**. As 120 comparações controladas de dificuldade mudaram objetivo, obstáculo e plano operacional em **120/120** comparações. Esses números demonstram variação estrutural nos protocolos executados; não substituem revisão narrativa humana.

## Diagnóstico e mudanças

- As estruturas antigas reutilizavam o mesmo esqueleto e só variavam seleção lexical em vários contextos. A primeira versão combinatória ampliou as combinações, mas permitia alvo sem vínculo com o acontecimento, transporte de entidades inadequadas, sobreposição entre obstáculos e dificuldade quase apenas textual.
- O realizador agora seleciona estratégia e componentes com um fluxo determinístico derivado de seed, contexto, intenção e dificuldade. A seed também continua participando da inferência neural. A mesma solicitação, seed e base reproduzem a geração.
- Alvos são escolhidos a partir de entidades tipadas do contexto. Intenções de transporte usam o objeto desaparecido em eventos de ausência e, nos outros casos, exigem pessoa/grupo compatível ou são ajustadas para proteção.
- Obstáculos são filtrados por classes de problema para reduzir a repetição do mesmo impedimento em frases diferentes. Dependências de objetivo, obstáculo e recompensa são registradas no plano. O planejador causal exige superar os obstáculos antes da ação final.
- A dificuldade altera etapas, recursos, risco, restrições e consequência do fracasso; isso é realizado para as cinco categorias de missão. O objetivo informa as etapas e os recursos sem repetir uma terceira vez a condição de sucesso.
- O validador verifica alvo ligado às entidades/evento, interferência do obstáculo, relação da recompensa com o objetivo, artigos/preposições, concordância nominal básica, redundância e título incompleto. Ele é um filtro conservador, não uma compreensão completa do português.
- Nenhum texto de missão completo foi adicionado como template. O planejador neural permanece responsável por selecionar intenções. Aurora não foi carregada nem avaliada nesta etapa.

## Avaliação pareada

Os três modos usaram o checkpoint e a base oficial, as mesmas solicitações e seeds em cada comparação. A versão original foi carregada de [baseline da Etapa 27](../experiments/baselines/combinatorial_stage27.py). A métrica causal segue a definição da Etapa 27: contexto, intenção, tipo de acontecimento e rota causal, sem contar mera substituição lexical.

| Protocolo | Versão | Geradas/válidas | Textos distintos | Estruturas causais | Obstáculos distintos | Latência média |
|---|---|---:|---:|---:|---:|---:|
| Etapa 27, 640 | Oficial | 640/640 | 128 (20,00%) | 64 | 38 | 4,78 ms |
| Etapa 27, 640 | Combinatório original | 640/640 | 640 (100%) | 188 | 270 | 5,06 ms |
| Etapa 27, 640 | Combinatório corrigido | 640/640 | 611 (95,47%) | 174 | 171 | 5,16 ms |
| Seeds inéditas, 480 | Oficial | 480/480 | 480 (100%) | 241 | 163 | 4,67 ms |
| Seeds inéditas, 480 | Combinatório original | 480/480 | 480 (100%) | 346 | 379 | 5,04 ms |
| Seeds inéditas, 480 | Combinatório corrigido | 480/480 | 480 (100%) | 458 | 454 | 5,32 ms |
| Contexto aleatório, 60 | Oficial | 60/60 | 60 (100%) | 9 | 48 | 3,42 ms |
| Contexto aleatório, 60 | Combinatório original | 60/60 | 60 (100%) | 22 | 59 | 3,61 ms |
| Contexto aleatório, 60 | Combinatório corrigido | 60/60 | 60 (100%) | 43 | 60 | 5,76 ms |

### Cobertura por tema e contexto

Na matriz de seeds inéditas, cada tema teve 120/120 gerações válidas e distintas:

| Tema | Causais distintas | Obstáculos distintos |
|---|---:|---:|
| Fantasia | 112 | 114 |
| Medieval | 115 | 112 |
| Ficção científica | 115 | 115 |
| Futurista | 116 | 113 |

Os 32 contextos predefinidos tiveram 15/15 textos distintos cada. Cada contexto apresentou de 12 a 15 estruturas causais distintas. A matriz completa por contexto e as saídas estão em `dataset/processed/etapa_28_1_quality/`.

### Dificuldade, repetição e reprodutibilidade

O protocolo controlado usa 40 combinações de contexto/tipo, cada uma nas três dificuldades, totalizando 120 pares entre níveis. No candidato corrigido, **120/120** pares alteraram objetivo, obstáculo e plano operacional. Na versão combinatória original, só 8/120 pares alteraram objetivo e obstáculo, e nenhum alterou o plano operacional; na base oficial, 16/120 alteraram objetivo e nenhum alterou recursos/risco/etapas.

As 15/15 solicitações repetidas com seed manual reproduziram texto. Em 14/15 lotes consecutivos, as três saídas foram distintas; um lote manteve duplicação depois do limite de quatro tentativas. Não houve alteração silenciosa da seed. No protocolo de 640, as repetições consecutivas caíram de 256 na base oficial para 4 no candidato corrigido (29 repetições exatas no conjunto). A versão original não repetiu textos nesse protocolo.

## Amostras reais, sem edição

**Fantasia — Exploração — Fácil — contexto `floresta-criaturas`:**

> CONTEXTO: A floresta encantada abriga criaturas míticas. Se o retorno não puder ser confirmado, a exploração é interrompida com a posição registrada.  
> OBJETIVO: Mapear a floresta encantada por segmentos, registrar referências seguras e traçar uma rota de retorno. O plano prevê 2 etapas, com uma referência operacional e tempo para recuar; o risco é baixo e reversível até a verificação final.  
> OBSTÁCULO: O acesso à floresta encantada ainda não foi confirmado. A rota inicial está disponível; a equipe precisa verificar um ponto antes de avançar.  
> RECOMPENSA: Após a condição de sucesso ser confirmada, o mapa verificado da floresta encantada fica disponível às próximas equipes.

**Medieval — Diplomacia e intriga social — Médio — contexto `sucessao-trono`:**

> CONTEXTO: Casas rivais disputam a sucessão do trono e reivindicam o direito à coroa. Se as responsabilidades não forem aceitas, o impasse permanece aberto.  
> OBJETIVO: Negociar termos sobre o direito à coroa, ouvir as partes e registrar a aceitação dos representantes. O plano prevê 3 etapas, com referências independentes e uma rota de continuidade; o risco é moderado até a confirmação dos critérios.  
> OBSTÁCULO: As concessões relativas ao direito à coroa podem redistribuir responsabilidades. As partes discordam sobre prioridades e nenhuma aceita termos sem responsabilidades claras.  
> RECOMPENSA: Após a condição de sucesso ser confirmada, os termos aceitos sobre o direito à coroa ficam registrados pelas partes.

**Futurista — Investigação — Difícil — contexto `rebeliao-robos`:**

> CONTEXTO: Robôs se rebelaram contra seus criadores. Se a verificação falhar, a causa permanece incerta e as decisões baseadas nela podem ser adiadas.  
> OBJETIVO: Verificar relatos sobre os criadores, resolver divergências com dados disponíveis e registrar o que foi confirmado. O plano prevê 4 etapas, com um recurso de reserva, uma alternativa operacional e confirmação por etapas; o risco é elevado se o prazo ou a contingência forem perdidos.  
> OBSTÁCULO: Duas fontes sobre os criadores apresentam versões incompatíveis. Uma evidência pode ser alterada, o prazo é curto e a equipe precisa preservar cópia antes do confronto. A equipe dispõe de uma única contingência; usá-la antes de validar os criadores deixa a etapa final sem alternativa.  
> RECOMPENSA: Após a condição de sucesso ser confirmada, as evidências preservadas sobre os criadores podem orientar a decisão seguinte.

Os 60 exemplos completos cobrem 4 temas × 5 tipos × 3 dificuldades em `corrected_real_examples.jsonl`. Os verificadores automáticos passaram em todas as gerações válidas, mas ainda há linguagem formulaica e alguns vínculos entre um evento simples e uma tarefa complexa dependem da interpretação do contexto.

## Testes e limites

- **38 testes focados aprovados** em composição, causalidade, contexto semântico, realização e contextos predefinidos.
- Testes negativos verificam concordância (`o equipe`), redundância (`um plano para um plano`), objetivo fora do acontecimento, obstáculo irrelevante/sem interferência, recompensa desvinculada, contradição dos componentes e ausência de progressão por dificuldade.
- A validação automatizada não substitui revisão humana. A revisão qualitativa aqui cobre uma amostra estratificada de 60 textos, não as 480 saídas individualmente.
- API e Docker não foram exercitados nesta etapa; portanto não se declara validação desses serviços. O modo oficial continua padrão na API, CLI e integração atual.
- Não houve treinamento, backward, alteração de checkpoint, inclusão de dados, chamada de API externa, integração/promocão da base Aurora ou alteração automática do modo padrão.

## Reproduzir

Na raiz do repositório:

```powershell
python -m unittest backend.tests.test_combinatorial_planner backend.tests.test_causal_planner backend.tests.test_semantic_context backend.tests.test_realization_quality backend.tests.test_predefined_contexts -v
python experiments/evaluate_stage28_1_comparison.py
```

Resumo e linhas completas em `dataset/processed/etapa_28_1_quality/comparison_summary.json` e `*_all_rows.jsonl`. Esse diretório é artefato local ignorado pelo Git.
