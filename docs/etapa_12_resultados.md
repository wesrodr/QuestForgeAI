# QuestForgeAI V3 — Etapa 12

Data: 27/11/2026. A etapa introduz uma rota neuro-simbólica offline sem substituir os MiniGPT por caracteres ou BPE. Nenhum serviço externo, peso externo, corpus literário ou conjunto de teste foi usado na inferência.

## Arquitetura

- `backend/hybrid/context_interpreter.py` normaliza entradas preservando os textos originais, identifica sete eixos semânticos combináveis e marca tema/tipo não reconhecidos. O léxico é extensível; não é uma lista permitida de universos.
- `backend/hybrid/knowledge_base.py` contém a base versionada `questforge-narrative-kb-1.0`: 10 conceitos abstratos, 5 relações, 10 esquemas de intenção, 10 quadros de obstáculo e 10 de recompensa, além de 7 eixos semânticos. Os quadros são componentes reutilizáveis, não missões armazenadas. Sua origem está marcada como conhecimento simbólico autoral. Os 400 exemplos de treino contribuem apenas para rótulos supervisionados do planejador.
- `backend/hybrid/neural_model.py` implementa uma MLP autoral com entrada de 20 características, duas camadas ocultas de 48 unidades `Tanh` e 10 classes de intenção. Total: 3.850 parâmetros. A rede estima a intenção a partir de tema, tipo, dificuldade e atributos; máscaras simbólicas restringem candidatos compatíveis com o tipo. Em tipos compostos, a rede escolhe duas ações distintas.
- `backend/hybrid/constraints.py` valida campos do plano, intenção suportada, alvo, conflito, obstáculo, sucesso, recompensa e objetivos secundários.
- `backend/hybrid/realization.py` transforma o mesmo plano em título e campos com construções parametrizadas em português. A dificuldade altera as condições e as dependências. Esta é a parte simbólica/procedural da fluência; a rede não escreve o texto livre.
- `backend/hybrid/generator.py` expõe `MissionRequest` e `QuestForgeHybrid`; `backend/hybrid/cli.py` oferece CLI local. O JSON contém missão, plano, atributos interpretados, probabilidades neurais e resultado da validação.

O léxico de sete características usado no checkpoint foi congelado em `TRAINING_FEATURE_LEXICON`; um léxico mais amplo é usado na inferência para adaptar universos novos. A métrica de validação foi recalculada com o mapa original de treino. Características adicionadas depois do treino ajudam a composição contextual, mas não foram aprendidas pelos pesos.

**Correção de integridade do experimento:** o primeiro planejador (v1) recebia `[OBJETIVO]` e `[OBSTACULO]` como entrada, embora a classe fosse derivada do verbo inicial de `[OBJETIVO]`. Isso vazava o rótulo. O v1 e suas métricas/saídas foram preservados, mas não são usados pela CLI nem contam como evidência válida. O v2 abaixo foi treinado apenas com tema, tipo, dificuldade e contexto; objetivo/obstáculo foram excluídos. Um teste automatizado protege essa separação.

## Treinamento e checkpoint

O treinamento curto foi executado uma vez, sem repetir pré-treino literário ou MiniGPT. Usou os 400 registros `train`; os 50 registros `validation` selecionaram o checkpoint; os 50 registros `test` não foram utilizados. Os rótulos são fracos: regras agrupam o primeiro verbo de `[OBJETIVO]` em uma das dez intenções.

| Métrica | Resultado |
|---|---:|
| Épocas executadas | 240 |
| Seed | 20261128 |
| Dispositivo | CUDA |
| Parâmetros | 3.850 |
| Cross-entropy de treino, época 1 → 240 | 2,2226 → 0,6108 |
| Melhor cross-entropy de validação | 1,2507 na época 8 |
| Acurácia de treino no checkpoint selecionado | 59% (236/400) |
| Acurácia de intenção na validação | 62% (31/50) |
| Classe majoritária na validação | 48% (24/50) |
| Baseline de pesos aleatórios, validação | 0% (0/50) |
| Cross-entropy de validação na época 240 | 2,6423 |

A diferença treino/validação no fim indica sobreajuste; a seleção pelo menor loss de validação reteve a época 8. A acurácia de 62% supera modestamente a classe majoritária, em uma tarefa de rótulo fraco. Isso comprova contribuição neural na escolha da intenção, mas não aprendizagem de prosa ou coerência narrativa ampla.

Checkpoint selecionado e usado pela CLI: `checkpoints/hybrid/narrative_planner_best_v2.pt` (20.141 bytes; SHA-256 `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`). Foi carregado com sucesso em modo `eval()`. O v1 continua separado em `checkpoints/hybrid/narrative_planner_best.pt`. Os dois arquivos são ignorados pelo Git; outra cópia local precisa receber o v2. Nenhum checkpoint MiniGPT anterior foi escrito ou substituído.

O treino v2 levou 2,668 s em CUDA, com pico alocado de 17.457.664 bytes (16,65 MiB). O tempo médio medido de geração neural em CPU foi de aproximadamente 0,43 ms por missão. A inferência não necessita do dataset, corpus ou rede.

## Avaliação pareada

Foram geradas 300 solicitações para cada estratégia, total de 900 saídas. Cada solicitação e seed foi idêntica nos três modos: planejador treinado, planejador com pesos aleatórios fixos e escolha uniforme entre candidatos válidos.

- **A — categorias conhecidas:** 75 combinações (5 temas × 5 tipos × 3 dificuldades), três seeds cada: 225 por estratégia.
- **B — temas adicionais:** 15 temas inéditos para o projeto, associados a 15 tipos adicionais, três seeds cada: 45 por estratégia.
- **C — universos personalizados:** seis cenários compostos com descrição livre, cinco seeds cada: 30 por estratégia.

| Verificação automatizada — modo neural | Resultado |
|---|---:|
| Solicitações atendidas | 300/300 |
| Estrutura dos oito campos e `[FIM]` | 300/300 (100%) |
| Restrições formais do plano | 300/300 (100%) |
| Tema, tipo e dificuldade preservados | 300/300 cada |
| Objetivo com condição de conclusão verificável (heurística) | 300/300 |
| Efeito formal da dificuldade (heurística) | 300/300 |
| Temas inéditos no grupo B | 15; todos preservados |
| Combinações personalizadas no grupo C | 6; todas preservadas |
| Missões distintas / repetidas exatamente | 248 / 52 de 300 |
| Títulos distintos / repetidos | 180 / 120 de 300 |
| Cópia literal de missão ou título de treino | 0 |
| Jaccard médio do maior bigrama compartilhado com treino | 0,061; máximo 0,109 |
| Reprodutibilidade em 12 prompts repetidos | aprovada |

Os 100% são auto-verificações de formato e das relações codificadas; não são uma medida independente de coerência semântica. A similaridade por bigramas é lexical e não elimina toda semelhança de ideia.

O planejador treinado concordou com os pesos aleatórios em 224/300 intenções primárias (74,7%) e com o baseline uniforme em 148/300 (49,3%). As saídas tiveram estrutura idêntica por compartilharem o realizador e as restrições. Em diversidade, o neural produziu 248 missões distintas, abaixo de pesos aleatórios (265) e uniforme (260); portanto, não demonstrou vantagem de diversidade ou de qualidade textual sobre os baselines.

## Revisão qualitativa e limites

Foram selecionadas 30 amostras brutas estratificadas: 10 de A, 14 de B e uma para cada universo de C. O agente examinou amostras representativas dos três grupos; não houve avaliador humano externo. As 30 amostras estão intactas em `artifacts/etapa_12_2026-11-27/qualitative_review_samples.jsonl`.

As construções examinadas são gramaticalmente legíveis e ligam objetivo, obstáculo, condição de sucesso e recompensa pelo mesmo esquema. Temas novos acionam atributos lexicais simples; detalhes fornecidos na descrição aparecem no contexto e são retomados pelo objetivo. Entradas cujo vocabulário não foi reconhecido são preservadas e sinalizadas no JSON/CLI.

Limitações observadas: o texto é formulaico; títulos, conflitos e recompensas repetem moldes; a adaptação ao universo usa poucos atributos gerais, sem criar personagens, facções ou fatos específicos de forma confiável. A missão pode ser formalmente válida e ainda parecer genérica ou pouco imaginativa. Em objetivos compostos, frases extensas podem ficar pesadas. Entradas desconhecidas não são semanticamente compreendidas: a CLI avisa e usa apenas o texto fornecido e as relações disponíveis. A avaliação não prova compreensão de qualquer universo nem adequação de toda entrada livre.

## Arquivos de resultados

Todos os artefatos desta execução estão em `artifacts/etapa_12_2026-11-27/`:

- `training_config.json`, `training_metrics_v2.json`, `training_history.csv` e `training_and_evaluation.png`.
- `summary_metrics.json`, `knowledge_base.json` e `paired_generations.jsonl` (900 saídas brutas).
- `qualitative_review_samples.jsonl` e `superseded_prototype_generations_*.jsonl` (amostras anteriores preservadas, inclusive inadequadas).
- O teste reservado permaneceu fechado. Nenhuma dependência foi instalada; nenhum commit ou push foi feito.
- `superseded_label_leak_*_v1.*` e saídas `superseded_prototype_generations_*.jsonl` são experimentos descartados mantidos apenas no arquivo local; foram desversionados do snapshot final do projeto. Somente o v2 é candidato ativo.
- Suíte completa: 79 testes aprovados. A revisão qualitativa representativa está em `qualitative_assessment.md`.

## Uso

Com o checkpoint presente, no PowerShell e na raiz do projeto:

```powershell
python -m backend.hybrid.cli --tema "Terror psicológico" --tipo "Investigação" --dificuldade "Difícil" --descricao "Um hospital abandonado onde os relógios param à meia-noite." --seed 314 --formato texto
```

Para resposta serializada, use `--formato json`; para várias missões, `--quantidade N`; campos opcionais incluem `--universo` e `--restricoes`. Tema e tipo são texto livre. A CLI limita `--quantidade` a 100.

## Parecer

A Etapa 12 entrega uma rota autoral, offline e executável, adequada a demonstração e integração experimental com a interface atrás de um modo claramente identificado. Não recomendo substituir o gerador padrão nem alegar prontidão narrativa de produção até haver revisão humana das amostras e melhora de variedade/contextualização. O próximo passo não é repetir o treino: é validar as missões com usuários, ajustar os esquemas de conteúdo com base em defeitos observados e só então decidir se um treino adicional tem justificativa.
