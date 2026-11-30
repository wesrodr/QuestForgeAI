# Etapa 32 ? Relat?rio consolidado

## Decis?o

**N?o promover o realizador neural.** O modo de produ??o e a API n?o foram alterados. O candidato gera sequ?ncias variadas e reproduz?veis, por?m a diversidade textual n?o veio acompanhada de ader?ncia ao plano ou coer?ncia narrativa.

## Resultados observados

- Em 45 pedidos sint?ticos estratificados (3 contextos reservados ? 5 tipos ? 3 dificuldades), o motor oficial e o combinat?rio passaram os validadores existentes em 45/45 e 45/45. Ambos tiveram 45 textos distintos.
- A realiza??o integral neural produziu 45 conjuntos distintos; 41/45 passaram apenas o lint de formato/gram?tica pr?vio. Nenhum dos 45 passou as tr?s ?ncoras lexicais conservadoras do plano.
- A realiza??o por campo produziu 45 conjuntos distintos; 44/45 passaram apenas o lint pr?vio e 5/45 passaram as tr?s ?ncoras. Revis?o manual mostrou valores como ?- Fantasia? em campos narrativos.
- Em 20 miss?es autorais de valida??o, o candidato polido passou o lint superficial em 18/20 integral e 20/20 campo a campo, mas **0/20** passaram as tr?s ?ncoras em ambas as estrat?gias.
- Nenhuma sa?da neural usou fallback simb?lico. Sa?das inv?lidas permaneceram identificadas como `source="transformer"` e foram rejeitadas pelo prot?tipo.
- A mesma solicita??o, seed `991173`, checkpoint e dispositivo produziu os mesmos tokens/campos em duas execu??es.

## Fine-tuning e recursos

- Volume: 300 atualiza??es; perda de valida??o 3.7414 ? 2.0318; dura??o 133.2 s.
- Polimento autoral: 200 atualiza??es; perda de valida??o 3.8852 ? 3.4144; dura??o 57.3 s.
- Pico de mem?ria de treinamento: 502,592,512 bytes na NVIDIA GeForce GTX 1650; tokenizer preservado (SHA-256 `70c1b9c2c6cc73205498b1e0479f963a23ec6bbebc227a329d4a0b1b7da8ae72`). Checkpoints pais inalterados.
- A queda da loss n?o se traduziu em textos coerentes. O run de volume cobriu cerca de 0,24 passagem equivalente pelas linhas de treino, portanto foi um piloto curto.

## Exemplos reais sem edi??o manual

Excertos copiados diretamente dos JSONs de avalia??o. A grafia, inclusive os erros, foi preservada.

### Exemplo 1 ? synthetic held-out prompt, raw integral output

Pedido: `{"theme": "Fantasia", "mission_type": "Exploração", "difficulty": "Fácil"}`

- **TEMA:** Fantasia
- **DIFICULDADE:** Fácil
- **TIPO:** Exploração
- **TITULO:** A origem das margens
- **CONTEXTO:** Uma estação espacial apresenta um laboratório de sementes.
- **OBJETIVO:** Recuperar a rota de retirada e manter uma saída.
- **OBSTACULO:** O terreno cobre a ponte com três pontos vulneráveis.
- **RECOMPENSA:** Auta de coletar

### Exemplo 2 ? synthetic held-out prompt, raw integral output

Pedido: `{"theme": "Ficção científica", "mission_type": "Exploração", "difficulty": "Fácil"}`

- **TEMA:** Ficção científica
- **DIFICULDADE:** Fácil
- **TIPO:** Exploração
- **TITULO:** O grupo decisões públicas
- **CONTEXTO:** Uma nave espacial desapareceu durante a viagem.
- **OBJETIVO:** Reconstruir a rota e registrar o ponto do direito à rota.
- **OBSTACULO:** O plano prevê 3 etapas, com referências e uma roda segura por causa.
- **RECOMPENSA:** kit de sucesso de coleta

### Exemplo 3 ? synthetic held-out prompt, raw integral output

Pedido: `{"theme": "Futurista", "mission_type": "Exploração", "difficulty": "Fácil"}`

- **TEMA:** Futurista
- **DIFICULDADE:** Fácil
- **TIPO:** Exploração
- **TITULO:** A praça decisão
- **CONTEXTO:** Uma redenativa passagem alternativa no alto de uma região.
- **OBJETIVO:** Descobrir que a cobertura principal está incompleto e manter o direito à gruta.
- **OBSTACULO:** A rota principal está dispo e a retornativa precisa acionar a retorno.
- **RECOMPENSA:** Calenso de robótico

### Exemplo 4 ? authored validation prompt, raw fieldwise output

Pedido: `{"theme": "Fantasia", "mission_type": "Combate", "difficulty": "Fácil"}`

- **TEMA:** Fantasia
- **DIFICULDADE:** Fácil
- **TIPO:** Combate
- **TITULO:** - Fantasia
- **CONTEXTO:** - Fantasia
- **OBJETIVO:** - Fantasia
- **OBSTACULO:** - Futurista
- **RECOMPENSA:** - Futurista

### Exemplo 5 ? authored validation prompt, raw fieldwise output

Pedido: `{"theme": "Fantasia", "mission_type": "Investigação", "difficulty": "Difícil"}`

- **TEMA:** Fantasia
- **DIFICULDADE:** Difícil
- **TIPO:** Investigação
- **TITULO:** - Futurista
- **CONTEXTO:** - Futurista
- **OBJETIVO:** - Fantasia
- **OBSTACULO:** - Futurista encantada
- **RECOMPENSA:** kit de três saqueiros

## Dados, testes e preserva??o

- 400 miss?es autorais no treino; 50 na valida??o; teste autoral reservado de 50 n?o aberto.
- 5.000 pares sint?ticos do motor local: {"train": 4059, "validation": 476, "test": 465}; nenhum ? tratado como refer?ncia humana independente.
- Zero sobreposi??o de fam?lias e assinaturas de plano nos splits sint?ticos; houve compartilhamento elevado de 8-gramas por causa de f?rmulas recorrentes.
- T1?T7 de integridade passaram conforme relat?rio da Fase 1. Nesta continua??o passaram 9 testes `unittest` (2 novos de ?ncora e 7 de integridade). `pytest` n?o est? dispon?vel no Python selecionado; o `.venv` referencia um execut?vel Python 3.15 inacess?vel.
- API e Docker n?o foram alterados/reconstru?dos, ent?o n?o h? valida??o dessas partes.
- Checkpoints experimentais est?o em `checkpoints/etapa32/` e dados/sa?das em `artifacts/etapa32/`; n?o foram adicionados aos commits. Checkpoints oficiais preservados.

## Arquivos e Git

- Branch: `etapa32-integridade-transformer`.
- Commits locais: `14eed21`, `d7a44b5`, `5de7344` (Fases 0, 1 e 2). Nenhum push foi executado.
- Arquivos de fase 3/4 e relat?rios finais permanecem sem commit para revis?o; as altera??es anteriores leg?timas do usu?rio seguem no workspace.

## Recomenda??o

Manter o V4-A como base de pesquisa, sem integra??o de gera??o na API. N?o abrir o teste autoral reservado nem promover este candidato. Para nova tentativa, a prioridade ? supervisionamento humano diverso com planos realmente condicionais, valida??o humana cega e uma realiza??o campo a campo treinada no mesmo formato usado na infer?ncia. Nenhum novo treinamento foi iniciado al?m dos dois pilotos descritos.

Relat?rios num?ricos completos: `reports/00_inspecao.*`, `reports/01_integridade.*`, `reports/02_dados.*`, `reports/03_treinamento.*`, `reports/04_evaluation_polished.json`, `reports/04_authored_polish.json` e este JSON.
