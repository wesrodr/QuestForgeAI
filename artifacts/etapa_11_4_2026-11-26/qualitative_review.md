# Revisão qualitativa — Etapa 11.4

## Método e limites

Leitura manual das gerações brutas pareadas, com foco nos 25 prompts, nos três samplers e nos dois checkpoints comparados. As métricas estruturais/lexicais estão em `paired_generation_metrics_specialization_from_best_v3_step_002000.json`; as 150 saídas estão em `paired_generations_raw_specialization_from_best_v3_step_002000.jsonl`. A análise de similaridade usa apenas as 400 missões de treino. O split de teste não foi usado.

## Evidências observadas no BPE especializado

- Os campos `[TEMA]`, `[DIFICULDADE]` e `[TIPO]` repetem corretamente os valores do prompt porque são fornecidos como prefixo. Isso não demonstra que o texto narrativo respeite essas categorias.
- O marcador `[FIM]` apareceu em 25/25 saídas para cada sampler, mas a completude estrita variou entre 13/25 (52%) em 0,5/top-k 10, 12/25 (48%) em 0,7/top-k 20 e 16/25 (64%) em 0,9/top-k 40.
- Há campos `[CONTEXTO]` ou `[RECOMPENSA]` repetidos e campos narrativos ausentes. Mesmo quando a estrutura passa, aparecem palavras deformadas ou combinações sem sentido.
- A pontuação e algumas palavras são reconhecíveis, mas a gramática, a coerência narrativa e a relação entre objetivo, obstáculo e recompensa são insuficientes para uma missão utilizável.
- Títulos duplicados entre as 25 amostras: 20/25, 19/25 e 17/25 nos três samplers, respectivamente. A taxa automatizada de repetição de 4-gramas dentro de cada saída ficou em zero; ela não capta títulos repetidos entre amostras.
- Nenhum título ou corpo narrativo gerado foi uma cópia exata das 400 missões de treino. A similaridade Dice média do maior pareamento de bigramas foi 0,087, 0,066 e 0,058. Similaridade lexical baixa não prova novidade semântica.
- O marcador U+FFFD para sequência de bytes inválida não apareceu nas 75 saídas finais BPE; uma execução parcial anterior encontrou essa falha e foi preservada em `paired_generations_raw_incomplete_utf8_failure.jsonl`.

## Exemplos brutos

Exemplo com `[FIM]` mas rejeitado pelo validador, no sampler 0,5/top-k 10 (P01):

```text
[TEMA] Fantasia
[DIFICULDADE] Fácil
[TIPO] Exploração
[TITULO] - Fantasia
[CONTEXTO] Uma rota de água muda do outro lado
[CONTEXTO] Um grupo de rede de água cobre o feira.
[OBJETIVO] Registrar a ação e a mesma alderia.
[OBSTACULO] A rota de coleira
[RECOMPENSA] mapa de coleta
[FIM]
```

Apesar de conter `[FIM]`, esse exemplo não é completo estruturalmente: duplica contexto e não contém objetivo narrativo coerente com o obstáculo e a recompensa. O validador o rejeita.

Exemplo do sampler 0,9/top-k 40 (P01), preservado sem correção:

```text
[TEMA] Fantasia
[DIFICULDADE] Fácil
[TIPO] Exploração
[TITULO] - Fantasia
[CONTEXTO] Uma rota muda de manternas e peças perdem por caixas.
[OBJETIVO] Alcobrir uma chamada e manter uma estação.
[OBSTACULO] Um grupo com água nas mãos que manter um mono de gádulo de pedra.
[RECOMPENSA] Cergro
[FIM]
```

As categorias do prefixo estão certas; título, contexto, objetivo e recompensa não formam uma missão legível.

Referência do modelo anterior de caracteres, sampler 0,7/top-k 20 (P01):

```text
[TEMA] Fantasia
[DIFICULDADE] Fácil
[TIPO] Exploração
[TITULO] Polta Dis das de Arven - Medieval
[CONTEXTO] Um anho a cente fifico a de sumo prtesto da de de Lorto.
[OBJETIVO] Londe quiar esesta tager ses abrrrir ores desegura.
[OBSTACULO] O chua e tesam to muza e módra antres.
[RECOMPENSA] chacóga de de de de dilve alosesos.
[FIM]
```

O modelo por caracteres também produz pseudopalavras e baixa coerência, embora tenha completude estrutural maior neste conjunto pareado.

## Parecer

O sampler 0,9/top-k 40 foi o mais promissor apenas para completude estrita e diversidade lexical neste lote pareado. Nenhum sampler produziu qualidade linguística e narrativa suficiente. O BPE especializado não está pronto para integração; a queda de loss não deve ser confundida com competência para escrever missões.
