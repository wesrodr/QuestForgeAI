# Avaliação qualitativa preliminar

## Protocolo

Foram usados 15 prompts, três por tema, com tipos e dificuldades distribuídos. Cada prompt foi repetido nas três configurações com a mesma seed: 45 gerações pareadas. Cada execução permitiu até 800 novos tokens/caracteres e interrompeu ao gerar o marcador exato `[FIM]`. Nenhum resultado foi corrigido. A comparação lexical consultou somente as 400 missões de treino; o conjunto de teste não participou.

## Métricas automatizadas

Completude estrita exige cada um dos oito campos exatamente uma vez e na ordem do dataset, valor não vazio e final `[FIM]`.

| Temperatura / top-k | Completas | Todos os campos e FIM presentes | FIM | Tags malformadas em amostras | Duplicações exatas / títulos repetidos |
|---|---:|---:|---:|---:|---:|
| 0,5 / 10 | 10/15 (66,67%) | 14/15 | 15/15 | 3/15 | 0 / 0 |
| 0,7 / 20 | 11/15 (73,33%) | 15/15 | 15/15 | 3/15 | 0 / 0 |
| 0,9 / 40 | 9/15 (60%) | 13/15 | 15/15 | 5/15 | 0 / 0 |

Dice médio de bigramas em relação à missão de treino mais próxima: 0,056; 0,065; 0,068. Máximos: 0,112; 0,133; 0,118. Essa triagem lexical não substitui avaliação semântica. A razão de palavras distintas foi maior nas temperaturas mais altas, mas isso também não indica melhor texto.

## Leitura qualitativa

Nas três configurações, o texto gerado é majoritariamente ininteligível como português. Aparecem pseudopalavras, repetições de fragmentos, palavras interrompidas, tags quebradas e conteúdo sem relação verificável com o objetivo solicitado. Mesmo quando a estrutura de oito campos está completa, contexto, objetivo, obstáculo e recompensa não formam uma missão legível. Os objetivos não são consistentemente verificáveis e as dificuldades não se refletem em decisões compreensíveis. O tema/tipo/dificuldade dos cabeçalhos são fornecidos pelo prompt e, por isso, sua presença não comprova que o conteúdo corresponda a eles.

### Saídas brutas de exemplo — prompt P01, sem edição

**Temperatura 0,5 / top-k 10**

```text
[TEMA] Fantasia
[DIFICULDADE] Fácil
[TIPO] Exploração
[TITULO] O de de matos dos
[CONTEXTO] Umalis a reintes da e ca de alire curia to res pem pantro mas deis a po dorerar mas dasoranta prarara der a pr astrar pla antro pe cores a dores.
[OBJETIVO] Ler dis o som e e orendo e re o e se dore a eme co co eco core pe core de pare do a deme.
[OBSTACULO] O polo o as coca des a coris ca enco des as da e do de a calortuada co de a do e as as.
[RECOMPENSA] Córte do de cora parore pe cas de corade para arerares dere o do pa.
[FIM]
```

**Temperatura 0,7 / top-k 20**

```text
[TEMA] Fantasia
[DIFICULDADE] Fácil
[TIPO] Exploração
[TITULO] O de de matos dis
[CONTEXTO] Umalis as talis retum uma se lo a suria tom fa pemalantro. ascora ua povima rde mas dasorate a daiaparesas m ns moradito.
[OBJETIVO] Cocouir pralhos m quas po a dis o som e e orvadointre o e.
[OBSTACULO] A censesco coregreda ho icapam a comobrmes magustentritras.
[RECOMPENSA] Ca ca atrapa are r destarilia co aderto.
[FIMPararco de ACrice COM] a Cade po dudaradate do do cor de pore om cas dilanarde pas.
[RENSA] Creria Pração de dis co o nturarterarudo s a pe cipo.
[FIM]
```

**Temperatura 0,9 / top-k 40**

```text
[TEMA] Fantasia
[DIFICULDADE] Fácil
[TIPO] Exploração
[TITULO] O de ditro de Fisto
[CONTEXTO] Um sras talisãostuato ante lo amaurialto, fa pemalantro. ascoba uantávima rdentas.
[OBJETIVO] Emapar cara s sastr dito graltofl.
[OBSTACULO] O cosem qu co e a dim oisom e e oivadoigrade o es podeso femirto co eco coregrida ho icadaro do a brme.
[RECOMPENSA] Ploluco dolo pa gra ha atrapa.
[FIM]
```

Os três exemplos são cópias literais das entradas correspondentes em `generation_raw.jsonl`. As 45 saídas completas estão nesse arquivo.

## Parecer

0,7/top-k 20 é a configuração mais promissora somente em completude formal. A legibilidade é inadequada em todas. O modelo não está pronto para integração com a interface. Não recomendo iniciar outro treinamento antes de investigar a discrepância entre a loss e a geração e rever a avaliação qualitativa, sem usar o split de teste.

