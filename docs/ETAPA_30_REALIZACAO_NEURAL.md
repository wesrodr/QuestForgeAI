# Etapa 30 — Realização textual neural V4-A

**Data:** 30/11/2026  
**Decisão:** protótipo concluído; não promover. O modo oficial e o modo combinatório corrigido permanecem simbólicos e sem alteração de padrão. Nenhum checkpoint foi modificado; não houve treinamento, integração do Aurora, commit ou push.

## Resumo

Os checkpoints V4-A são compatíveis com a arquitetura MiniGPT original e com o snapshot autoral Byte-BPE de 4096 tokens. Eles carregam estritamente, sem mudança de pesos. Foram avaliados quatro estágios/checkpoints em duas formas de realização integral e na realização campo a campo. A estrutura foi ocasionalmente produzida quando as tags eram forçadas, mas nenhuma das 96 tentativas neurais passou pelo conjunto de validações estruturais, de aderência e de relações causais. Todas as saídas finais usaram fallback simbólico, contabilizado separadamente.

O problema não é falta de variedade superficial: o texto bruto tem alta variação. O problema observado é que a amostragem não converte o plano condicionado em prosa que preserve o tema, tipo, dificuldade, entidades, acontecimento, objetivo, obstáculo e recompensa. Em alguns prompts por campo, o condicionamento também não cabe na janela 512; esses casos são rejeitados sem truncamento.

## Inventário e integridade

| Estágio avaliado | Checkpoint representativo | Tokens registrados no checkpoint | SHA-256 depois do ensaio | Inalterado |
|---|---|---:|---|---|
| Pré-treino | `19_pretraining_best_00011126.pt` | 20.000.388 | `3aeeb376080a3cf754be8a315a1eeaa31e6e1dc4e74f1bfc202d4ecb319c98d3` | Sim |
| Instruções | `20_instruction_best_00002800.pt` | 1.958.526 | `3b2cca03a1ee7c0a8992fc42d0a711e46b7e83578a057f22320cf72a9894d2b` | Sim |
| Missões, melhor validação | `21_missions_best_00001200.pt` | 568.271 | `876cbd65191b7cdb473e090e4e98158c1033427925fdd9bc91c8f3568970846e` | Sim |
| Missões, final | `21_missions_step_00001269.pt` | 600.391 | `735f286c3abb797b40ae6bebb4a2507bd1e84b2dfd49d2953ae159107b9a324a` | Sim |

Todos estão em `artifacts/etapa_19_21_run_2026-11-29/`. O relatório da Etapa 22 registra 22.601.458 tokens acumulados nas três fases. Os quatro estados têm arquitetura V4-A (`8` camadas, dimensão `384`, `8` cabeças, vocabulário `4096`, janela `512`) e carregaram com `strict=True`. A contagem da arquitetura é 15.970.048 parâmetros únicos; a soma ingênua dos tensores do state dict conta duas vezes os embeddings amarrados. O snapshot do tokenizer é `artifacts/etapa_11_4_2026-11-26/tokenizer_bpe_4096.json`, SHA-256 `70c1b9c2c6cc73205498b1e0479f963a23ec6bbebc227a329d4a0b1b7da8ae72`; o hash e o estado embutido nos checkpoints conferem.

O planejador de intenções usado para os dois motores simbólicos foi o checkpoint oficial V2 `checkpoints/hybrid/narrative_planner_best_v2.pt`, SHA-256 `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`. O Transformer só realiza a representação; não escolhe a missão nem substitui o planejador neural pequeno, o planejador combinatório ou o causal.

## Protótipo

Implementado em [etapa30_neural_realizer.py](../experiments/etapa30_neural_realizer.py), sem ligação com API, CLI ou frontend:

- O planejador oficial e o combinatório produzem a solicitação, a intenção/alvo, o plano narrativo e o plano causal; esses dados são entregues como condicionamento compacto.
- **Integral livre:** solicita os oito campos em uma geração.
- **Integral com restrição estrutural:** força somente as tags e os separadores. Não insere prosa nem garante semântica.
- **Por campo:** mantém tema/tipo/dificuldade do pedido e gera título, contexto, objetivo, obstáculo e recompensa em sequência, fornecendo os campos anteriores como contexto.
- Decodificação: temperatura `0,7`, top-k `40`, top-p desativado e penalidade de repetição `1,0`. O gerador amostral usa `torch.Generator` sem estado global, inicializado pela seed manual.
- Não há truncamento silencioso da solicitação. O número de tokens gerados é limitado ao espaço restante na janela de 512; prompts por campo acima do limite são rejeitados e caem no modo simbólico.
- A aceitação requer o esquema, os rótulos solicitados, o alvo planejado e os validadores semântico e combinatório existentes. As regras são filtros conservadores, não prova automática de qualidade literária.
- `raw_neural` guarda a saída bruta; `final_fields` e `source` indicam se a saída veio de `transformer_v4a` ou de `symbolic_fallback`. Nenhum fallback é contado como texto neural aceito.

## Avaliação pareada

Foram usados oito pedidos com seeds `4200–4207`, iguais entre mecanismos e checkpoints, cobrindo quatro temas, oito contextos predefinidos, tipos de Exploração, Combate, Investigação, Sobrevivência e Diplomacia e os três níveis de dificuldade. O protocolo é uma sondagem pareada inédita e pequena, não a repetição do lote de 640 da Etapa 27. Cada checkpoint recebeu os mesmos oito pedidos nas três estratégias, totalizando 96 tentativas neurais.

### Resultado por estágio

| Checkpoint | Integral livre: aceita / schema | Integral com tags forçadas: aceita / schema | Campo a campo: aceita / fallback | Latência média (livre / restrita / campos) |
|---|---:|---:|---:|---:|
| Pré-treino | 0/8 / 0/8 | 0/8 / 0/8 | 0/8 / 8/8 | 2,01 / 1,23 / 5,57 s |
| Instruções | 0/8 / 0/8 | 0/8 / 4/8 | 0/8 / 8/8 | 2,57 / 1,29 / 5,25 s |
| Missões, melhor | 0/8 / 0/8 | 0/8 / 4/8 | 0/8 / 8/8 | 2,35 / 1,59 / 5,57 s |
| Missões, final | 0/8 / 0/8 | 0/8 / 5/8 | 0/8 / 8/8 | 2,40 / 1,65 / 5,47 s |

“Schema” mede somente a validação de tags/campos. O resultado de 5/8 da geração restrita no checkpoint final é decorrente das tags forçadas e ainda falha na preservação do plano. Nenhuma saída, inclusive essas, foi aprovada para uso. O total foi **0/96 realizações neurais aceitas** e **96/96 fallbacks simbólicos**. Entre os motivos registrados estão tags/rótulos incorretos, campos vazios, títulos incompletos, caracteres inválidos, alvos ausentes e falhas de relação entre evento, objetivo, obstáculo e recompensa. `planned_target_absent` e cada uma das falhas centrais de vínculo causal ocorreram em 96/96 registros.

Nos 96 registros, os validadores também anotaram 54 saídas com campos vazios/ordem incompleta, 67 mismatches de cada rótulo (tema, tipo e dificuldade), 17 títulos incompletos, 13 sinais de concordância/interpolação, 4 caracteres de substituição UTF-8, 3 contrações ausentes, 2 repetições de palavra e 15 sequências longas de caracteres repetidos. São contagens de ocorrências de regras e podem se sobrepor; não são uma nota humana de gramática.

Na amostra pareada, o motor oficial produziu 8/8 textos distintos e o combinatório corrigido 8/8; ambos completaram os oito pedidos. No combinatório, foram observadas 8 estruturas causais e 8 obstáculos distintos. A realização neural aceita produziu zero textos, portanto não há diversidade neural aprovada para comparar.

| Contexto | Tema / tipo / dificuldade | Seed | Oficial | Combinatório | Neural aceito |
|---|---|---:|---:|---:|---:|
| `floresta-criaturas` | Fantasia / Exploração / Fácil | 4200 | 1/1 | 1/1 | 0/12 |
| `sucessao-trono` | Medieval / Combate / Médio | 4201 | 1/1 | 1/1 | 0/12 |
| `planeta-desconhecido` | Ficção científica / Investigação / Difícil | 4202 | 1/1 | 1/1 | 0/12 |
| `rebeliao-robos` | Futurista / Sobrevivência / Fácil | 4203 | 1/1 | 1/1 | 0/12 |
| `reino-maldicao` | Fantasia / Diplomacia / Médio | 4204 | 1/1 | 1/1 | 0/12 |
| `castelo-cercado` | Medieval / Exploração / Difícil | 4205 | 1/1 | 1/1 | 0/12 |
| `estacao-abandonada` | Ficção científica / Combate / Fácil | 4206 | 1/1 | 1/1 | 0/12 |
| `megacorporacao-corrupta` | Futurista / Investigação / Médio | 4207 | 1/1 | 1/1 | 0/12 |

“Neural aceito” conta as quatro versões/checkpoints em três estratégias para cada contexto. Os 12 casos foram rejeitados e retornaram fallback simbólico.

Como referência mais ampla, a Etapa 28.1 registrou, no protocolo legado de 640 solicitações, 128 textos distintos e 64 estruturas causais na base oficial, contra 611 textos distintos (95,47%) e 174 estruturas causais no combinatório corrigido. A avaliação generativa V4 anterior marcou 2/16 saídas estruturalmente válidas para o melhor checkpoint em prompts inéditos e 0/16 para o final. Esses resultados são de outras avaliações e não devem ser misturados aos oito pedidos desta etapa. Consulte [Etapa 28.1](ETAPA_28_1_QUALIDADE_COMBINATORIA.md) e o [relatório da Etapa 22](ETAPA_22_AVALIACAO_GENERATIVA_V4.md).

### Latência e tokens

Valores medidos na NVIDIA GeForce GTX 1650. As latências acima são médias de inferência por solicitação. A mediana de posições de token processadas pelo modelo, incluindo o contexto reprocessado a cada passo autoregressivo, foi:

| Checkpoint | Integral livre | Integral com tags forçadas | Campo a campo |
|---|---:|---:|---:|
| Pré-treino | 45.528 | 28.463 | 113.833 |
| Instruções | 45.528 | 22.153 | 79.710 |
| Missões, melhor | 45.528 | 32.609 | 89.052 |
| Missões, final | 45.528 | 32.718 | 87.445 |

As posições processadas não são o mesmo que tokens novos: cada passo causal reavalia uma sequência de contexto. A mediana de prompt mais tokens novos foi 512 na integral livre, aproximadamente 499–509 na geração integral restrita e 2.005–2.130 somados nas cinco chamadas por campo. Duas solicitações de campo excederam 512 tokens antes da inferência e foram rejeitadas; nenhuma chamada efetiva usou janela deslizante ou truncou o plano. A latência de campo a campo foi cerca de 2,0–2,8 vezes a integral.

Pico de memória alocada pelo PyTorch na GPU: **260.828.672 bytes** (~249 MiB). Pico de working set do processo: **1.705.996.288 bytes** (~1,59 GiB); inclui a leitura dos checkpoints completos com estados de otimizador para conferir seus metadados. O pico de RAM não representa apenas a memória necessária para inferência. O experimento terminou com uso de CPU/GPU local, sem API externa.

### Seed e variação

No mesmo pedido, contexto `floresta-criaturas`, tema Fantasia, tipo Exploração e dificuldade Média, seeds `9100–9104` produziram cinco textos distintos. Entre eles, duas intenções, quatro rotas causais, quatro objetivos, dois obstáculos e quatro recompensas distintas; o alvo permaneceu estável porque o contexto e o tipo foram mantidos. Repetir a seed `9100` reproduziu exatamente o texto. A inferência do V4-A com o mesmo checkpoint e seed também reproduziu o mesmo texto bruto em uma repetição controlada.

Esses resultados demonstram influência reproduzível da seed nos planejadores simbólico/neural de intenção, não qualidade do Transformer. Os pesos V4-A não variaram a seed de modo a recuperar a semântica do plano.

## Exemplos reais, sem edição

Saída integral livre do checkpoint de missões, seed `4200`; o validador rejeitou e o produto final usou fallback:

```text
Asalda que o pisodite de cobremer o pis (IDESTTMUAFASUA)
O) (Esformaz e (mmm), (Esistros discordaplos de um sinal de controlar e uma feira em frente e o b).
"Os�rio de serem os dias e comunos.
"ONHAsist (1, (A) (PV
```

Saída integral com tags forçadas que passou somente pelo verificador de esquema, não pelos validadores narrativos:

```text
[TEMA] (1150010-140
[DIFICULDADE] -7-052-10-00
[TIPO] -19.
[TITULO] -6005 -0)
[CONTEXTO] -0,
[OBJETIVO] -12 -11 -0 -
[OBSTACULO] - Cadantes cadadas
[RECOMPENSA] - Futuras de um cante para a seda para
[FIM]
```

Saída por campos do checkpoint de missões, seed `4200`, também rejeitada:

```text
TITULO: A colheita de transformadas em um grupo de plantas querilação, mas a coação sempre pode ser criada pela bondade e a diferença, mas também há uma qualdapestade de cada zum é essencial para si mesmo que tentar um tégio não…
OBJETIVO: OA cacOPAÉTAADADASTAADAAOAAAAL
OBSTACULO: AATAAÉAAELAAALAAAAAAAAAAAAAAA…
RECOMPENSA: AAAEAAAAAAAANAAOAAAAAA
```

Missão simbólica retornada no fallback para o mesmo pedido/contexto e seed `4200`:

```text
[TEMA] Fantasia
[DIFICULDADE] Fácil
[TIPO] Exploração
[TITULO] Percurso pela floresta encantada
[CONTEXTO] A floresta encantada abriga criaturas míticas. Se o retorno não puder ser confirmado, a exploração é interrompida com a posição registrada.
[OBJETIVO] Avançar pela floresta encantada em etapas reversíveis, documentar mudanças e manter uma rota segura de retorno. O plano prevê 2 etapas, com uma referência operacional e tempo para recuar; o risco é baixo e reversível até a verificação final.
[OBSTACULO] O acesso à floresta encantada ainda não foi confirmado. A rota inicial está disponível; a equipe precisa verificar um ponto antes de avançar.
[RECOMPENSA] Após a condição de sucesso ser confirmada, a rota confirmada pela floresta encantada permite planejar a próxima etapa.
[FIM]
```

Os registros brutos completos preservam os textos originais, requests, seeds, hashes, resultados de validação, tokens e latências em [neural_realizer_raw.jsonl](../artifacts/etapa_30_neural_realizer/neural_realizer_raw.jsonl). O resumo agregado está em [summary.json](../artifacts/etapa_30_neural_realizer/summary.json), e as gerações de controle de seed estão em [seed_sensitivity.json](../artifacts/etapa_30_neural_realizer/seed_sensitivity.json).

## Testes executados

- `python -m unittest backend.tests.test_etapa30_neural_realizer -v`: **3 passaram** (rejeição acima de 512 tokens sem truncamento; rótulos/alvo ausentes; caractere de substituição, repetição e texto insuficiente).
- `python -m unittest backend.tests.test_combinatorial_planner -v`: **7 passaram**, incluindo seed reprodutível, dificuldade e validações negativas causais/gramaticais.
- Quatro checkpoints carregados com compatibilidade estrita; tokenizer e arquitetura conferidos; hashes antes/depois idênticos.
- Avaliação local CUDA: 96 tentativas pareadas, quatro checkpoints e três estratégias.
- Não houve validação de API ou Docker: o protótipo não está conectado a esses serviços e esta etapa não os integrou.

## Recomendação e limitações

**Não promover o V4-A como realizador textual do MVP.** O modo integral não preservou o esquema de forma livre; a restrição estrutural aumentou apenas a conclusão das tags; a estratégia por campos continuou desconectada do plano e foi mais lenta. Uma taxa de aceitação de 0/96 elimina qualquer benefício de diversidade textual como saída de produto, pois todas as respostas finais vieram do fallback.

O próximo experimento de treinamento, se autorizado em outra etapa, deveria supervisionar pares alinhados `plano estruturado → realização PT-BR` com validação humana independente e múltiplas referências por plano. Os exemplos precisam cobrir tema, tipo, dificuldade, eventos, entidades, causas, obstáculos, consequências, recompensas, descrições e restrições, com separação de validação por contexto/estrutura causal. A realização simbólica pode servir como fonte auxiliar, mas não como única referência. O conjunto reservado deve conter planos e relações causais não vistos no treino. Antes de qualquer treinamento, revisar os registros de missão dos dados atuais e medir se eles realmente ensinam a transformação condicionada; esta etapa não iniciou treinamento nem propõe quantidade de exemplos sem auditoria do corpus.

Limitações deste resultado: somente oito solicitações pareadas e oito dos 32 contextos predefinidos; nenhuma revisão cega de avaliadores humanos; sem avaliação API/Docker; sem grade extensa de temperatura/top-k/top-p. A baixa qualidade nos checkpoints de instrução e missão concorda com o parecer da Etapa 22, que já encontrou baixa validade estrutural e aderência em pedidos inéditos. O Aurora permaneceu fora do ensaio.
