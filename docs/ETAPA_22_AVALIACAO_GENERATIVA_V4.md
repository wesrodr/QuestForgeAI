# Etapa 22 — avaliação generativa V4 (29/11/2026)

## Escopo e integridade

Avaliação offline, sem treino, alteração de pesos, APIs externas ou acesso ao conjunto de teste reservado. Os artefatos detalhados e saídas brutas estão em [artifacts/etapa_22_2026-11-29/](../artifacts/etapa_22_2026-11-29/); o avaliador está em [experiments/evaluate_v4_generation.py](../experiments/evaluate_v4_generation.py).

SHA-256:

| Checkpoint | SHA-256 |
|---|---|
| V4-A melhor, update 1200 | 876cbd65191b7cdb473e090e4e98158c1033427925fdd9bc91c8f3568970846e |
| V4-A final, update 1269 | 735f286c3abb797b40ae6bebb4a2507bd1e84b2dfd49d2953ae159107b9a324a |
| V3 BPE, iteration 600 | e380fc80d9a7bf3bd1ad0bfdaf4b87573b9e417452cb03b083da6faab91d231a |
| Neuro-simbólico v2 | a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8 |

## Diagnóstico das quatro falhas originais

| Registro/seed | Falha observada | Interpretação |
|---|---|---|
| Q114 / 2107 | [CONTEXTO] duplicado; 10 linhas em vez de 9 | Duplicação desloca os campos e o fim. |
| Q127 / 2108 | [CONTEXTO] duplicado; 10 linhas em vez de 9 | Mesmo defeito de serialização. |
| Q149 / 2109 | Três [CONTEXTO]; faltam [OBJETIVO] e [OBSTACULO] | O modelo prolongou o contexto no lugar dos campos seguintes. |
| Q156 / 2110 | [CONTEXTO] ausente; [OBJETIVO] vem após [TITULO] | O esquema foi encerrado sem completar os campos. |

Todos os 12 registros tinham [FIM], nenhum atingiu o limite original de 256 tokens e nenhum foi cortado pela janela deslizante. Não havia campos vazios nas quatro falhas. Portanto, limite e janela não explicam os erros. O validador rejeitou corretamente a estrutura; quando há duplicação ele aponta linhas inesperadas, sem nomear cada campo faltante.

Os invólucros de treino e inferência são compatíveis (tarefa, instrução, resposta), mas os exemplos supervisionados usam pedidos curtos apenas com tema, tipo e dificuldade. Descrição, universo e restrições aparecem nos pedidos inéditos, sem representação equivalente nos pedidos de treino. A deficiência de condicionamento também aparece nos prompts curtos.

## Checkpoints e busca de inferência

Contexto do treino concluído: 22.601.458 tokens nas três fases; a fase 21 foi reprovada somente no generation gate. O melhor validation loss foi 2,8322405 no update 1200; o update final foi 1269, com validation loss 2,8447774. Na avaliação original do melhor checkpoint: estrutura 8/12 (66,67%), tema 12/12, tipo 11/12, dificuldade 12/12, saídas distintas 12/12 e similaridade máxima média por Jaccard de trigramas 0,0778245.

Com prompts, seeds e configurações originais (temperatura 0,8, top-k 40, máximo 256), V4 melhor reproduziu exatamente 12/12 textos brutos. V4 final coincidiu em 0/12, como esperado para pesos em updates diferentes. Ambos tiveram 8/12 estruturas válidas (66,67%), abaixo do critério de aprovação de 75%, e [FIM] em 12/12.

A busca pareada percorreu quatro prompts de validação por 12 combinações: temperaturas 0,3/0,5/0,7/0,9 e top-k 10/20/40, em ambos os checkpoints. n=4 por célula é pequeno e não constitui evidência robusta. A regra de seleção priorizou estrutura, tags literais, similaridade de trigramas com treino e latência. A candidata foi V4 melhor com temperatura 0,7, top-k 40, top-p desativado e penalidade de repetição 1,0: 4/4 estruturas, 4/4 tags e Jaccard máximo médio de trigramas 0,0707. Outras combinações também obtiveram 4/4.

Top-p 0,9 não trouxe ganho consistente. Penalidade 1,1 sem top-p caiu a 1/4 estruturas no melhor checkpoint. A recomendação é somente uma configuração para experimentação posterior, não uma correção de qualidade.

Sondagem pareada de máximo 128 versus 256 tokens em oito pedidos inéditos: com 128, melhor 2/16 estruturas e final 0/16; com 256, melhor 1/8 e final 0/8. Nenhuma das saídas do lote de 256 atingiu o limite. Não houve trims de contexto.

## Generalização e comparação de mecanismos

Foram usados oito pedidos inéditos com duas seeds cada: Matemática, Futebol, Terror psicológico, Corrida, Investigação policial, Exploração espacial, Mistério escolar e Cozinha submarina personalizada. Avaliação automatizada mede estrutura, marcador, tags exatas, unicidade bruta, Jaccard de trigramas e latência. Essas métricas não substituem revisão qualitativa.

| Mecanismo | Estrutura | [FIM] | Tema/tipo/dificuldade exatos | Distintas | Jaccard médio máximo | Latência |
|---|---:|---:|---:|---:|---:|---:|
| V3 neural, contexto 256 | 0/16 | 16/16 | 0% / 0% / 0% | 16/16 | 0,0053 | 0,315 s |
| V4-A melhor, contexto 512 | 2/16 (12,5%) | 14/16 | 0% / 0% / 18,75% | 16/16 | 0,0427 | 1,178 s |
| V4-A final, contexto 512 | 0/16 | 15/16 | 0% / 0% / 25% | 16/16 | 0,0434 | 1,014 s |
| Neuro-simbólico v2 | 16/16 | 16/16 | 100% / 100% / 100% | 11/16 | 0,0178* | 0,0053 s |

* Jaccard não é comparável como medida de memorização entre a realização simbólica e modelos neurais. No V2 houve cinco repetições em 16 saídas (31,25%). Tags literais não provam aderência semântica.

V4 não teve cortes de contexto. Em pedidos inéditos, tema e tipo exatos foram 0% para ambos checkpoints; dificuldade exata foi 18,75% para o melhor e 25% para o final. Zero descrições tiveram ocorrências lexicais detectadas nos textos V4. A métrica lexical é uma proxy fraca, mas a revisão encontrou conteúdo sem ligação com a descrição, pseudopalavras e campos semanticamente trocados.

V3 frequentemente gerou fragmentos, por exemplo: “Findulga e uma saída é o senhor.” V4 melhor no pedido Futebol/Sabotagem, seed 4202, produziu tags trocadas e duplicou [OBSTACULO]. No V2, a missão de Futebol/Sabotagem relacionou o objetivo à lista de jogadores, porém permaneceu genérica. Outros exemplos V2 transformaram Corrida/Competição em localização de equipe, Mistério escolar/Resgate em localização de tempestade e Cozinha submarina/Construção em negociação. V2 é mais estável em formato, mas não prova aderência narrativa plena.

### Decodificação estrutural opcional

Em um modo experimental separado, foram forçados apenas as tags ordenadas, quebras de linha e [FIM], sem inserir prosa. Ambos os checkpoints obtiveram 8/8 estruturas em oito pedidos, mas 0/8 correspondências exatas de tema, tipo e dificuldade. A estrutura perfeita é consequência dos delimitadores forçados e não representa qualidade aprendida; não foi integrada ao gerador de produção.

## Exemplos reais sem edição

As saídas abaixo foram copiadas dos registros brutos.

**V4 melhor, Q013/seed 2100 (estrutura válida, narrativa incoerente):**

    [TEMA] Fantasia
    [DIFICULDADE] Fácil
    [TIPO] Combate
    [TITULO] O arquivo de energia
    [CONTEXTO] Uma tempestade de móveis quer ser feito pela estação.
    [OBJETIVO] Conduzir a rota de rota e manual para fora do laboratório.
    [OBSTACULO] A roda retira as árvores e os laboratos separam a água alimentam os dias.
    [RECOMPENSA] Litricidade
    [FIM]

**V4 melhor, Futebol/Sabotagem, seed 4202:**

    [TEMA] Futuristais
    [DIFICULDADE] Diplomacia e registrar o nível do sistema de cada dia.
    [OBSTACULO] Dividir o grupo por uma proposta do clube da área de setoria.
    [OBSTACULO] Os minerais se aceitam por meio do laboratório e os móveis.
    [RECOMPENSA] Troa de módulo de energia.
    [FIM]

**V3 neural, mesmo pedido e seed:**

    “Findulga e uma saída é o senhor.
    [FIM]

**Decodificação estrutural V4 melhor, Futebol/Sabotagem, seed 5201:**

    [TEMA] usa seguir os dois módulos de m
    [DIFICULDADE] - Futurista
    [TIPO] - Futurista
    [TITULO] - Futurista
    [CONTEXTO] - Futurista
    [OBJETIVO] - Futurista
    [OBSTACULO] - Futurista
    [RECOMPENSA] - Futurista
    [FIM]

**Neuro-simbólico v2, Futebol/Sabotagem, seed 4202:**

    [TEMA] Futebol
    [DIFICULDADE] Difícil
    [TIPO] Sabotagem
    [TITULO] Sabotar plano do grupo adversário relacionado à lista de jogadores
    [CONTEXTO] Alguém adulterou a lista de jogadores antes da final; descubra quem e impeça nova interferência. Cenário informado: Campeonato municipal
    [OBJETIVO] Sabotar plano do grupo adversário relacionado à lista de jogadores ao comprometer uma etapa decisiva e registrar o efeito da ação. A missão termina quando uma etapa decisiva de plano do grupo adversário relacionado à lista de jogadores for comprometida e o efeito da sabotagem puder ser verificado.
    [OBSTACULO] O plano adversário tem etapas redundantes e sua sequência ainda não foi confirmada. O prazo exige concluir uma etapa intermediária antes da ação final. Restrições: Não transformar a missão em proteção genérica.
    [RECOMPENSA] Após a condição de sucesso ser confirmada, a equipe recebe uma vantagem estratégica registrada para a próxima etapa.
    [FIM]

## Parecer

**V4 não está pronto para integração com a interface e não deve substituir o gerador de produção.** O melhor checkpoint fica abaixo dos 75% estruturais no conjunto original e cai a 2/16 em pedidos inéditos. V4 final não completou nenhuma saída inédita. V2 tem estrutura e latência mais consistentes, mas ainda precisa de trabalho em repetição e aderência ao tipo e à descrição, com revisão humana.

Antes de qualquer treinamento adicional, alinhar melhor os pares de instrução/resposta e incluir solicitações com descrição, universo e restrições; revisar a qualidade narrativa em validação independente. Esta etapa não treinou nem recomenda retreino automático.

## Arquivos de avaliação

- summary.json: hashes, configurações, métricas e estado da avaliação.
- original_12_reproduced.jsonl: reprodução pareada.
- validation_grid_raw.jsonl: grade temperatura/top-k.
- heldout_generalization_raw.jsonl: pedidos inéditos, seeds e mecanismos.
- heldout_constrained_raw.jsonl: decodificação estrutural separada.
- heldout_256_raw.jsonl: comparação do limite de tokens.
- optional_decoder_grid_raw.jsonl: sondagens de top-p e penalidade.
