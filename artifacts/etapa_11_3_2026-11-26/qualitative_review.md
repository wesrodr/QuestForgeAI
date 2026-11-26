# Etapa 11.3 ? avaliacao qualitativa e comparacao

## Protocolo

Foi avaliado o checkpoint antigo de 2500 e os checkpoints novos 2500, 5000, 7500 e 10000. Em cada checkpoint novo foram usados os mesmos 15 prompts e seeds da Etapa 11.1, com tres samplers (0.5/top-k10, 0.7/top-k20, 0.9/top-k40): 45 saidas brutas por marco. O checkpoint permaneceu em eval, com janela deslizante, limite de 800 caracteres novos e parada em [FIM]. Foram usados somente dados de treino/validacao; nenhum registro do teste foi lido. Completude usa o validador estrito.

## Avaliacao automatizada

| Checkpoint | 0,5/k10 | 0,7/k20 | 0,9/k40 | Total estrito |
|---:|---:|---:|---:|---:|
| Anterior 2500 | 10/15 | 11/15 | 9/15 | 30/45 (66.7%) |
| Novo 2500 | 14/15 | 15/15 | 12/15 | 41/45 (91.1%) |
| Novo 5000 | 14/15 | 13/15 | 15/15 | 42/45 (93.3%) |
| Novo 7500 | 15/15 | 14/15 | 15/15 | 44/45 (97.8%) |
| Novo 10000 | 13/15 | 15/15 | 15/15 | 43/45 (95.6%) |

Todas as 15 saidas de cada sampler nos checkpoints novos terminaram em [FIM]. Nao houve saidas identicas nem titulos duplicados dentro de cada sampler. Esses indicadores descrevem forma e repeticao literal; nao medem gramatica ou coerencia.

Dice de bigramas de palavras foi recalculado pelo mesmo algoritmo sobre a missao gerada e os 400 registros de treino, para comparacao interna. A media por sampler (0.5/k10, 0.7/k20, 0.9/k40) foi: modelo antigo 0.108/0.129/0.131; novo 2500 0.160/0.173/0.172; novo 5000 0.174/0.170/0.179; novo 7500 0.199/0.195/0.182; novo 10000 0.254/0.221/0.212. O aumento indica maior sobreposicao lexical com treino, nao prova copia; os outputs exatos continuam sem duplicacoes. Essa metrica e uma triagem, nao uma avaliacao semantica.

## Revisao qualitativa

A estrutura melhorou nitidamente. As taxas estritas por marco ficaram entre 91,1% e 97,8%, contra 66,7% no checkpoint anterior. O modelo aprendeu tags, ordem dos campos e o encerramento [FIM].

A qualidade linguistica continua insuficiente em todos os marcos. Aparecem muitas pseudopalavras, palavras interrompidas, repeticoes e frases que nao expressam acontecimentos compreensiveis. Existem fragmentos ocasionais legiveis, sobretudo em titulos, mas contexto, objetivo, obstaculo e recompensa raramente formam uma cadeia causal consistente. Objetivos verificaveis sao raros; a dificuldade e o tipo aparecem no cabecalho fornecido pelo prompt, portanto sua presenca nao demonstra que a narrativa os respeita. As amostras nao estao aptas a serem apresentadas como missoes finais na interface.

### Saida bruta ? novo checkpoint 5000, prompt P01, 0.7/top-k20

```text
[TEMA] Fantasia
[DIFICULDADE] Fácil
[TIPO] Exploração
[TITULO] Pertado Cerdem de Narteia
[CONTEXTO] Uma bresteiros car ento amaurte to sta perrtana se ascobartans.
[OBJETIVO] Pristr a apadar o atir a sesastradas a anão fer cutenta.
[OBSTACULO] O co isam ca ons colhe orvou eim cortr.
[RECOMPENSA] po de de de de pide ho
[FIM]
```

### Saida bruta ? novo checkpoint 10000, prompt P05, 0.7/top-k20

```text
[TEMA] Ficção Científica
[DIFICULDADE] Média
[TIPO] Combate
[TITULO] Ronte Invesstestestação
[CONTEXTO] Um chem crruze conte sulo pra numa ficalho nolográficado.
[OBJETIVO] Conduzar marcas nse inder e obrios moltados.
[OBSTACULO] A comuda rebilicados caim ada caoro pos predor portetor.
[RECOMPENSA] chave de de orrresquisa
[FIM]
```

## Selecao

O melhor checkpoint candidato e `questforge_best_val_iter_5000.pt`, pois teve a menor loss de validacao completa (1.6295). A loss final 10000 foi 1.6318 e a de 7500 foi 1.6395. A completude 10000 foi alta (43/45), mas nao supera a de 7500 (44/45), e as narrativas continuam sem legibilidade suficiente. Escolha de checkpoint nao equivale a aprovacao para producao.

## Conclusao

O novo protocolo resolveu a exclusao de missoes curtas: todos os 400 registros foram elegiveis e observados durante o treinamento; a avaliacao deterministica cobriu 400/400 missoes de treino e 50/50 de validacao, contando 155049 e 20037 transicoes respectivamente, sem duplicacao de targets. A melhoria estrutural e a reducao da loss validacao sao reais sob o mesmo protocolo entre novos marcos e a referencia antiga reavaliada. A loss de validacao atingiu o melhor valor em 5000 e os resultados posteriores nao melhoraram. O modelo ainda nao deve ser integrado como gerador autonomo de missoes. Preserve teste reservado para uma futura avaliacao final.
