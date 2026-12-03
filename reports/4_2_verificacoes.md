# Fase 2 — Verificações pontuais

## Escopo

Foram lidas as linhas de treino e validação da Gold e as 256 gerações existentes da Etapa 4.1. Linhas `test` foram filtradas antes de `json.loads`; nenhum registro desse split foi desserializado. As 256 saídas não foram recriadas.

## Contextos e combinações

- Exemplos: **3.455 treino** e **525 validação**.
- `CONTEXTO_IN`: **24 contextos de treino**, **4 de validação**, sem interseção textual exata.
- Combinações contexto × tipo × dificuldade: **195 treino** e **33 validação**.

## Campos nas saídas antigas

Dos **1.274 campos parseáveis** (1.280 esperados), 518 (40,66%) tinham início classificado pela heurística como fragmentário, 483 (37,91%) começavam em minúscula e 400 (31,40%) tinham dois ou mais espaços iniciais. As categorias se sobrepõem; fragmento é estimativa automática, não revisão humana.

## Aprovação e âncora

No conjunto existente de 256 saídas: **36/256 (14,06%)** aprovadas automaticamente; **40/256 (15,63%)** com sobreposição lexical da âncora contextual. As 36 aprovadas estavam no grupo com âncora. Modo livre: 31/128; modo estrutural: 5/128. Run02: 17/128; Run03: 19/128. Sobreposição lexical não comprova aderência semântica.

## Tokenização

Codificar `[TITULO]` e o texto seguinte em fronteiras separadas diferia de codificar o texto integral. Injetar somente a tag, sem espaço final, reproduziu os IDs esperados. O teste de regressão passou. A verificação original teve 18 testes focados; o runtime ampliado passou depois em 22 testes.

## Checkpoint

Na coleta inicial não havia processo escutando na porta 8000. O checkpoint congelado V5.6 então configurado tinha SHA-256 `afdf4be49c3a41ab9778a451daa4a2184a436f484b7b937f8020f63c09074f64`. A integração posterior usa Run02; ver Fase 3.

Detalhes: [`4_2_verificacoes.json`](4_2_verificacoes.json).
