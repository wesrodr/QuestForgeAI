# Etapa 27 — Planejamento narrativo combinatório e diversidade causal

## Escopo e protocolo

Comparação pareada de 640 solicitações por versão: 32 contextos × 4 temas × 20 seeds (0–19), tipo Exploração e dificuldade Média. Parâmetros e seeds foram idênticos entre a base oficial e a candidata combinatória. A candidata Aurora foi executada apenas como análise adicional, depois da melhoria com a base oficial. Nenhum checkpoint foi alterado; SHA-256: `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`. Não houve treinamento, download, serviço externo, commit ou push.

O protocolo contém um pedido por seed/contexto/tema; a tabela de geração em lote é uma análise suplementar separada. ‘Esqueleto’ é a assinatura normalizada de tipo, objetivo, obstáculo e recompensa. ‘Estrutura causal’ é uma assinatura de contexto, intenção, tipo de acontecimento e rota causal simbólica. Pares similares são uma aproximação lexical Jaccard ≥ 0,80, não uma avaliação humana de significado.

## Diagnóstico

A seleção neural já era reprodutível por seed, mas as escolhas disponíveis eram estreitas: duas intenções permitidas no protocolo, poucos frames por contexto, texto de objetivo/obstáculo/recompensa amplamente determinado por intenção e frame, grafo causal oficial de três ações fixas e apenas quatro variantes de título na realização tradicional. Assim, muitas seeds distintas caíam no mesmo plano; a diferença lexical no texto não implicava novo encadeamento causal.

A geração em lote também excluía frames sem uma estratégia alternativa para todo o plano. Quando a lista filtrada esvaziava, o planejador voltava a reutilizar frames excluídos. A deduplicação não acompanhava assinatura textual, plano completo ou rota causal. Esse fallback foi removido; agora há tentativas limitadas, exclusão local de alternativas repetidas e reporte explícito do esgotamento, preservando a seed solicitada.

## Implementação experimental

- Novo planejador combinatório opt-in, mantendo `composition_mode=official` como padrão e usando a base de conhecimento oficial nesta comparação.
- Seleção seedada de estratégia/rota, objetivo, obstáculo, consequência e recompensa condicionada à intenção e ao alvo do frame. Os templates são componentes, não missões completas armazenadas.
- Realização com seis padrões de título por intenção, frases de objetivo e sucesso vinculadas à estratégia, obstáculos relacionados ao alvo e recompensas ligadas à condição de sucesso. A seed determina várias escolhas; a solicitação e a versão da base mantêm reprodutibilidade.
- O plano causal agora carrega a rota selecionada e testa ordem e alcançabilidade. O validador experimental verifica parâmetros, conexão de objetivo/obstáculo/recompensa/consequência com o alvo, presença do acontecimento no contexto e metadados da condição da recompensa.
- Deduplicação limitada a quatro tentativas por pedido em lote. A seed não é incrementada nem substituída; as saídas informam tentativas e estado de esgotamento.
- Teste negativo: uma missão que passa a validação estrutural, mas tem objetivo, obstáculo e recompensa sem relação com o acontecimento/alvo, deve falhar a validação semântica experimental.

## Resultados pareados — 640 solicitações

| Métrica | Oficial | Combinatório (KB oficial) | Combinatório + Aurora |
|---|---:|---:|---:|
| Válidas | 640/640 | 640/640 | 640/640 |
| Textos exatos distintos | 128 (20.0%) | 640 (100.0%) | 640 (100.0%) |
| Repetições exatas | 512 | 0 | 0 |
| Repetições exatas consecutivas | 256 | 0 | 0 |
| Esqueletos narrativos | 60 | 550 | 551 |
| Estruturas causais | 64 | 188 | 190 |
| Títulos / objetivos / obstáculos distintos | 59 / 59 / 38 | 233 / 147 / 270 | 298 / 198 / 276 |
| Pares similares (Jaccard ≥ 0,80) | 2649 | 511 | 407 |
| Aderência / validação causal / semântica | 640/640/640 | 640/640/640 | 640/640/640 |
| Latência média por pedido | 4.66 ms | 5.01 ms | 5.68 ms |

O candidato oficial combinatório superou a referência de 70% de textos distintos e elevou as assinaturas causais de 64 para 188. O aumento de texto exato não significa que todos os 640 planos sejam semanticamente únicos: houve 550 esqueletos, e a assinatura causal é uma impressão digital simbólica, não julgamento humano. A contagem de pares lexicalmente similares caiu de 2.649 para 511.

## Resultados por tema

| Tema | Oficial: textos distintos / 160 | Combinatório: textos distintos / 160 | Causais oficial → combinatório | Obstáculos oficial → combinatório |
|---|---:|---:|---:|---:|
| Fantasia | 24 (15.0%) | 160 (100.0%) | 16 → 46 | 11 → 58 |
| Medieval | 28 (17.5%) | 160 (100.0%) | 16 → 47 | 9 → 62 |
| Ficção científica | 45 (28.1%) | 160 (100.0%) | 16 → 47 | 10 → 84 |
| Futurista | 31 (19.4%) | 160 (100.0%) | 16 → 48 | 8 → 66 |

## Resultados por contexto

Cada linha contém 20 seeds no tema Fantasia; as contagens abaixo são a amostra por contexto/tema, não todas as 20 amostras em quatro temas.

| Contexto | Textos distintos: oficial → combinatório | Estruturas causais: oficial → combinatório | Obstáculos: oficial → combinatório |
|---|---:|---:|---:|
| floresta-criaturas | 7/20 → 20/20 | 2 → 6 | 5 → 12 |
| reino-maldicao | 5/20 → 20/20 | 2 → 6 | 3 → 10 |
| ruinas-magicas | 2/20 → 20/20 | 2 → 6 | 1 → 6 |
| conflito-magos | 2/20 → 20/20 | 2 → 5 | 2 → 6 |
| montanhas-anoes | 2/20 → 20/20 | 2 → 5 | 2 → 6 |
| aldeia-dragoes | 2/20 → 20/20 | 2 → 6 | 1 → 6 |
| artefato-desaparecido | 2/20 → 20/20 | 2 → 6 | 1 → 6 |
| portal-dimensional | 2/20 → 20/20 | 2 → 6 | 1 → 6 |
| sucessao-trono | 6/20 → 20/20 | 2 → 6 | 3 → 11 |
| castelo-cercado | 2/20 → 20/20 | 2 → 6 | 1 → 6 |
| vilarejo-saqueadores | 2/20 → 20/20 | 2 → 6 | 2 → 6 |
| corte-desaparecimento | 4/20 → 20/20 | 2 → 6 | 2 → 8 |
| conflito-reinos | 6/20 → 20/20 | 2 → 6 | 4 → 11 |
| caravana-desaparecida | 2/20 → 20/20 | 2 → 6 | 1 → 6 |
| conspiracao-nobres | 4/20 → 20/20 | 2 → 6 | 2 → 8 |
| fortaleza-abandonada | 2/20 → 20/20 | 2 → 5 | 2 → 6 |
| planeta-desconhecido | 5/20 → 20/20 | 2 → 6 | 3 → 10 |
| estacao-abandonada | 9/20 → 20/20 | 2 → 6 | 7 → 15 |
| contato-alienigena | 8/20 → 20/20 | 2 → 6 | 5 → 13 |
| nave-desaparecida | 5/20 → 20/20 | 2 → 6 | 3 → 10 |
| anomalia-cosmica | 4/20 → 20/20 | 2 → 6 | 2 → 8 |
| experimento-descontrole | 7/20 → 20/20 | 2 → 6 | 5 → 12 |
| colonia-ameacada | 2/20 → 20/20 | 2 → 5 | 2 → 6 |
| lua-distante | 5/20 → 20/20 | 2 → 6 | 3 → 10 |
| rebeliao-robos | 2/20 → 20/20 | 2 → 6 | 2 → 6 |
| megacorporacao-corrupta | 4/20 → 20/20 | 2 → 6 | 2 → 8 |
| cidade-cyberpunk | 2/20 → 20/20 | 2 → 6 | 1 → 6 |
| ia-descontrolada | 6/20 → 20/20 | 2 → 6 | 4 → 11 |
| rede-comprometida | 4/20 → 20/20 | 2 → 6 | 2 → 8 |
| distrito-abandonado | 6/20 → 20/20 | 2 → 6 | 4 → 11 |
| humanos-androides | 2/20 → 20/20 | 2 → 6 | 1 → 6 |
| tecnologia-roubada | 5/20 → 20/20 | 2 → 6 | 3 → 10 |

## Espaço alcançável e deduplicação em lote

No protocolo de Exploração, a estimativa combinatória é até 2 intenções × 3 estratégias/rotas × 3 obstáculos × 3 recompensas × 3 consequências × 6 títulos = 972 combinações por frame compatível. A estimativa oficial usa frames × 2 intenções × 4 títulos. São limites superiores, não estados necessariamente compatíveis ou equiprováveis: há repetições entre frames, componentes condicionados, e a assinatura não conta toda semântica. Exemplo: floresta-criaturas tem 5 frames compatíveis, limite nominal 40 combinações oficiais e 4.860 candidatas combinatórias; as 20 seeds amostradas produziram 7 e 20 textos e 2 e 6 assinaturas causais, respectivamente.

Na chamada em lote suplementar, o oficial retornou 171 textos distintos e 343 repetições consecutivas; o candidato retornou 640 distintos e 0 repetições consecutivas. O campo de vagas esgotadas sinalizou 469 vagas oficiais e 266 combinatórias após o limite de busca. Como o gerador ainda devolve um texto válido ao esgotar tentativas, esses textos adicionais não provam que se encontrou um plano novo: consumidores devem respeitar o estado `space_exhausted`/assinaturas em lote. Seeds originais foram preservadas.

## Contribuição separada da Aurora

Com a mesma composição, a Aurora aumentou esqueletos de 550 para 551 e estruturas causais de 188 para 190 (+2). Textos distintos ficaram em 640 para ambas. Esse ganho marginal não valida novas relações causais; a Aurora permanece isolada e não foi promovida.

## Exemplos reais sem edição manual

### floresta-criaturas, seed 0
**Oficial.** Explorar a clareira dos antigos — Explorar a clareira dos antigos, mapear o percurso e registrar os pontos verificados. A missão termina quando a equipe tiver mapeado a clareira dos antigos e registrado os pontos de referência. Obstáculo: Criaturas evitam a clareira e os rastros terminam junto a um riacho subterraneo. Uma informação precisa ser confirmada antes de agir. Recompensa: Após a condição de sucesso ser confirmada, a equipe recebe crédito pela rota documentada até o artefato do ciclo sazonal e pode compartilhar a descoberta.

**Combinatório.** Percurso até a clareira dos antigos — Mapear a clareira dos antigos por segmentos, identificar referências seguras e registrar uma rota de retorno. A missão termina quando a equipe concluir o mapeamento da clareira dos antigos e registrar uma rota de retorno. Obstáculo: Uma rota até a clareira dos antigos pode ficar indisponível antes da equipe concluir o levantamento. A relação com floresta encantada precisa ser verificada antes da ação. Recompensa: Após a condição de sucesso ser confirmada, as referências e a rota de retorno da clareira dos antigos são registradas para futuras expedições.

### reino-maldicao, seed 7
**Oficial.** Localizar as ervas de cura identificadas — Localizar as ervas de cura identificadas e confirmar o local com as pessoas responsáveis. A missão termina quando a localização das ervas de cura identificadas for confirmada. Obstáculo: As anotações do herbário contradizem os sinais encontrados no bosque. Uma informação precisa ser confirmada antes de agir. Recompensa: Após a condição de sucesso ser confirmada, a confirmação sobre as ervas de cura identificadas é transmitida às pessoas que aguardavam a informação.

**Combinatório.** Localização das ervas de cura identificadas — Seguir o rastro das ervas de cura identificadas, verificar cada referência e comunicar sua localização confirmada. A missão termina quando a equipe confirmar a localização das ervas de cura identificadas e comunicar o resultado. Obstáculo: As pistas sobre as ervas de cura identificadas apontam para posições diferentes e precisam ser trianguladas. A relação com reino precisa ser verificada antes da ação. Recompensa: Após a condição de sucesso ser confirmada, a posição confirmada das ervas de cura identificadas é comunicada às pessoas responsáveis.

## Testes e limites

- 160/160 combinações de 32 contextos × 5 tipos passaram no smoke test, preservando contexto e tipo.
- 35 testes focados passaram: planejador combinatório, causal, contexto semântico, contextos predefinidos e validação de geração.
- Checkpoint e padrão oficial de produção preservados; modo combinatório continua opt-in.
- A cobertura de coerência é baseada em relações explícitas e templates. Não há auditoria humana de qualidade, e a validação não detecta toda contradição ou inadequação pragmática. Limite da diversidade causal: as novas rotas representam estratégias procedurais simbólicas; ainda não são regras causais aprendidas nem relações novas validadas na KB.
- A avaliação mede tipo Exploração e dificuldade Média no conjunto pareado; outros tipos/dificuldades tiveram apenas cobertura smoke, sem comparação de diversidade com 640 pedidos.
- A expressão do contexto preserva o acontecimento selecionado, mas pode associar uma consequência operacional genérica; relações causais reais de domínio continuam limitadas pelo conhecimento armazenado.

## Recomendação

Manter a versão combinatória como candidata experimental opt-in para validação qualitativa e posterior avaliação ampliada por tipo/dificuldade. Não trocar o padrão oficial ainda: apesar da melhora objetiva de diversidade e da validação automática, faltam julgamento humano de coerência em amostra ampla e prova de utilidade narrativa. Manter a Aurora não promovida.
