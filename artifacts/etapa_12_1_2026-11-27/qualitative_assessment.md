# Etapa 12.1 — avaliação preliminar

## Escopo e proveniência

Foram executadas 200 solicitações pareadas com as mesmas seeds na referência Etapa 12 e na Etapa 12.1 (400 gerações totais). O checkpoint v2 foi somente carregado em `eval()`; nenhum treinamento ocorreu e o split test não foi consultado. As saídas completas e sem correção ficam em `paired_generations_200.jsonl`.

A base local contém 15 perfis temáticos originais, 316 conceitos (inclui os 15 domínios e entidades de papéis, locais, objetos, eventos e riscos), 301 arestas tipadas em seis relações. “Festas e celebrações” inclui anfitrião, artistas, salão, palco, convites, iluminação, apresentações e imprevistos. Os dados são autorais, não foram extraídos de datasets.

## Resultados automatizados

| Métrica | Etapa 12 | Etapa 12.1 |
|---|---:|---:|
| Solicitações / taxa estrutural válida | 200 / 100% | 200 / 100% |
| Missões distintas | 200 | 200 |
| Títulos distintos | 174 | 166 |
| Tempo médio por missão | 0,74 ms | 2,93 ms |
| Solicitações com perfil temático correspondente | 0 | 190 |

A métrica de correspondência indica apenas que um perfil de conhecimento foi ativado. Não prova coerência nem cobertura universal. A queda de oito títulos únicos é um sinal de que a novidade semântica não elevou a diversidade de títulos nesse lote.

## Avaliação qualitativa preliminar

No smoke test literal “Festas”, a saída mencionou falha na iluminação e figurino de artista, mas esses detalhes não ficaram ligados causalmente: o obstáculo ainda era um molde genérico de acesso restrito. Assim, o perfil torna a saída mais temática, mas a coerência entre risco, alvo e obstáculo não está resolvida. Em universos compostos reconhecidos, perfis são combinados pela interpretação. Universos completamente desconhecidos continuam dependentes do texto fornecido e podem gerar planos genéricos. Não houve avaliador humano independente. Os cinco casos compostos/personalizados do benchmark não formam um holdout cego; não se conclui generalização a temas inéditos nem melhoria narrativa ampla.

## Fontes externas inspecionadas, não incorporadas

- O corpus Kaggle de literatura brasileira já presente no projeto tem licença CC0 declarada e permanece intocado. É prosa de 1840–1908, não missões estruturadas; não foi ligado à inferência.
- Wikidata estruturado é CC0, mas o dump completo é enorme. Nenhum subconjunto foi baixado ou incorporado nesta implementação.
- `svartinen/gpt2-quest-descriptions` inclui material de jogos comerciais e não declara licença clara para o conjunto de textos; não incorporado.
- `hmi-utwente/video-game-text-corpora` declara que os textos dos jogos permanecem copyright dos publicadores/desenvolvedores; não incorporado.
- Redações narrativas Kaggle podem ajudar a avaliar escrita, mas não ensinam estrutura de missão; a licença específica dos dados não foi confirmada, então não incorporadas.

Limite: a expansão atual é uma base simbólica autoral, pequena e curada. O planejador neural permanece compatível e escolhe a intenção; o grafo contextualiza a realização. Não é um modelo de linguagem aberto nem uma promessa de compreender qualquer assunto.
