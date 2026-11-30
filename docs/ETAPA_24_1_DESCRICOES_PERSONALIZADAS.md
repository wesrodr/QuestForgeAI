# Etapa 24.1 — Interpretação de descrições personalizadas

Data: 29/11/2026

## Causa e correção

A reprodução original usou Fantasia / Diplomacia e intriga social / Médio, descrição “Os mágicos são bravos”, seed 1938090099059097787. Antes, a frase inteira virava alvo e era copiada para o título e o objetivo. A extração não separava estado copular, entidade e ação; ainda havia deslocamento de índices ao comparar texto sem acentos.

O parser agora separa sujeito, ação, paciente, estado e localização, preserva os acentos e desenvolve o contexto a partir dos fatos. Descrições não são usadas como substantivos de missão. Eventos de combate, isolamento, falha, descoberta, desaparecimento, disputa e sabotagem orientam alvos e obstáculos. Temas e tipos permanecem abertos.

## Comparação pareada

O avaliador usa 20 combinações tema/tipo, três seeds cada (60 pedidos), o mesmo checkpoint v2 e as oito descrições solicitadas, além de frases curtas/longas e sondagens inéditas. Foram usados Fantasia, Medieval, Ficção científica e Futurista; nenhum teste reservado foi acessado.

| Métrica automatizada | Antes | Depois |
|---|---:|---:|
| Atendidos | 58/60 | 60/60 |
| Estruturais / causais / semânticos válidos | 58/60 | 60/60 |
| Descrição completa como alvo | 3 | 0 |
| Descrição completa no título | 3 | 0 |
| Textos / títulos / esqueletos distintos (proxy) | 29 / 18 / 29 | 24 / 24 / 24 |
| Repetições exatas | 29 | 36 |
| Latência média | 4,28 ms | 3,67 ms |

Os validadores são métricas automatizadas, não avaliação humana de fluência. A diversidade regrediu: há menos textos/esqueletos únicos e mais repetições. O defeito literal foi corrigido, mas repetição continua pendente.

## Exemplo real pareado

Antes, mesma entrada e seed:

```text
[TITULO] Um acordo sobre um plano de resposta para Os mágicos são bravos
[CONTEXTO] Os mágicos são bravos
[OBJETIVO] Organizar um acordo sobre um plano de resposta para Os mágicos são bravos, obter a aceitação das partes e registrar os termos.
```

Depois, mesma entrada e seed, saída bruta:

```text
[TEMA] Fantasia
[DIFICULDADE] Médio
[TIPO] Diplomacia e intriga social
[TITULO] Acordo mediado pelos mágicos
[CONTEXTO] Os mágicos são bravos. A informação de que os mágicos são bravos influencia a confiança entre as pessoas envolvidas; elas aceitam dialogar, mas ainda precisam definir responsabilidades e critérios verificáveis.
[OBJETIVO] Negociar a mediação dos mágicos entre os representantes, registrar os termos e obter a aceitação das partes. A missão termina quando as partes aceitarem e registrarem a mediação dos mágicos entre os representantes.
[OBSTACULO] As partes divergem sobre o papel dos mágicos na mediação e ainda não aceitaram critérios comuns. Uma informação precisa ser confirmada antes de agir.
[RECOMPENSA] Após a condição de sucesso ser confirmada, os representantes reconhecem a mediação concluída e registram os termos acordados com os mágicos.
[FIM]
```

## Testes e integridade

- `backend.tests.test_semantic_context`: 15/15 após corrigir pessoa desaparecida e sabotagem.
- Testes h?bridos selecionados: 12 aprovados; abrangem os casos integrados pertinentes e gera??o sem descri??o. O teste que executa treinamento sint?tico tempor?rio foi exclu?do por restri??o desta etapa.
- Avaliação pareada final: 60/60 válidos estrutural, causal e semanticamente; zero descrições completas como alvo/título.
- Checkpoint v2 SHA-256 `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`, preservado; modelo em avaliação, 3.850 parâmetros.
- Sem teste reservado, novo treinamento definitivo, API externa ou alteração do checkpoint/tokenizador.

A suíte geral foi executada antes das últimas correções focadas e não foi repetida integralmente; não se declara aprovação total. Ela inclui testes sintéticos de treino em temporários, sem alteração do checkpoint oficial.

Artefatos: `artifacts/etapa_24_1_2026-11-29/{before,after}_raw.jsonl` e `*_summary.json`. Reproduzir: `python experiments/evaluate_stage24_1.py --phase after`.

## Docker e serviço atualizado

`docker compose config -q` passou. A imagem `questforgeai:etapa24` foi reconstruída (ID `sha256:819d45708bcf31a412fd8383d4845b4b8b5a0c29b42b90855e27f6fec76ec9e9`, 315.921.907 bytes) e API/gateway foram recriados; ambos ficaram saudáveis. A chamada HTTP com a entrada/semente original carregou checkpoint/base de conhecimento em CPU e retornou os mesmos campos mostrados acima, com validações estrutural, causal e semântica verdadeiras. A geração direta na imagem com `docker run --network none` também retornou o mesmo título e objetivo, sem conexão de rede.
