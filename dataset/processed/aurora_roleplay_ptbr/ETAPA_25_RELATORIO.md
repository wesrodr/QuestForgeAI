# Etapa 25 — Aurora Roleplay PT-BR

## Escopo e preservação

O pipeline local está em `experiments/aurora_roleplay_pipeline.py`. Ele lê os JSONL em fluxo, mostra progresso e permite selecionar fontes com `--source`; a execução atual processa incrementalmente registro a registro. A execução não é retomável após interrupção: ao repetir, reconstrói os artefatos selecionados. Normaliza Unicode NFC e espaços, remove mensagens de sistema do diálogo limpo, filtra sinais de dados pessoais, conteúdo sexual explícito e instruções/meta, deduplica e atribui temas com léxico local explicável. Nenhuma rede, API de IA, LLM, classificador pré-treinado, treinamento ou checkpoint foi usado ou alterado. Os arquivos brutos foram preservados.

Os outputs são artefatos de pesquisa/revisão. `candidate_knowledge.json` conserva a base oficial e anexa sugestões isoladas, com aviso explícito; o gerador de produção não carrega esse arquivo.

## Inventário local

- Encontrados 3 JSONL ShareGPT e 2 documentos Markdown legíveis, mais `.gitattributes` e `.gitignore`; total legível: 61.022.619 bytes. Há também um diretório `.cache` sem permissão de leitura nesta execução, portanto seu conteúdo não entrou no inventário nem nos hashes.
- Os JSONL têm 7.332 linhas no total: tradicional 1.969, misto 3.666, agêntico 1.697. Todos os JSONL decodificaram como UTF-8 e todas as 7.332 linhas eram JSON válido com campo `conversations` bem formado. Mensagens têm `from` e `value`; papéis observados: `system`, `human`, `gpt` (e não há outros papéis nas linhas válidas). Campo adicional: `source`.
- Os diálogos são majoritariamente PT-BR conforme README/metadados e inspeção do conteúdo. A duração varia; o modo agêntico tende a 18 mensagens, com alguns registros curtos.
- O README declara licença MIT no front matter e cita Wilson Souza, Hugging Face, 2025. Não foi encontrada licença separada no inventário visível; a declaração local não substitui a confirmação no registro oficial nem resolve a política acadêmica do projeto.
- O README descreve dados sintéticos gerados com Grok-beta (x.ai), por pipeline tradicional e fluxo multiagente. Isso é procedência declarada pelo publicador, não verificação independente. O README também indica conteúdo NSFW minoritário.
- SHA-256 dos três JSONL está no `manifest.json`; não havia checksum publicado localmente para comparação, então foi possível documentar hashes, mas não provar integridade em relação à origem remota.

## Tratamento e classificação

| Resultado | Registros |
| --- | ---: |
| Linhas/objetos válidos lidos | 7.332 |
| Aceitos após filtragem e deduplicação exata | 3.574 |
| Duplicatas exatas removidas | 3.574 |
| Quase duplicatas detectadas pelo limiar .94 | 0 |
| Rejeitados por diálogo sem troca narrativa suficiente | 132 |
| Rejeitados por sinais de conteúdo inadequado | 18 |
| Rejeitados por sinal de dado pessoal (email/telefone) | 34 |
| JSON, esquema ou mensagem corrompidos | 0 |
| Aceitos, mas tema ambíguo e enviados a revisão | 901 |

Os motivos de rejeição são disjuntos; “tema ambíguo” é subconjunto dos aceitos, não rejeição. Os filtros são heurísticos e não substituem moderação/revisão humana. A deduplicação aproximada usa assinatura SimHash para selecionar candidatos e razão de sequência ≥ .94 para decisão; zero pares passaram esse limiar.

| Tema atribuído (somente registros não ambíguos) | Registros |
| --- | ---: |
| Fantasia | 1.329 |
| Medieval | 683 |
| Ficção científica | 98 |
| Futurista | 563 |

Os registros sem vitória lexical clara ficaram em `review.jsonl`; nenhum tema foi forçado. A separação entre Ficção científica e Futurista é particularmente conservadora e deve ser revisada.

## Extração e candidata

Foram segmentados 263.890 trechos de fala em `narrative_candidates.jsonl`. Cada trecho guarda falante, turno, arquivo e linha de origem e recebe o estado `unverified_dialogue_claim`. Isso preserva a atribuição: não declara como fato o que uma personagem disse. O pipeline não validou automaticamente personagens, organizações, objetos ou eventos em ontologia; logo, entidades tipadas validadas = 0. Foram contadas 4.404 ocorrências de conectores causais, mas relações causais verificadas = 0.

`context_expansion_candidates.jsonl` e `candidate_knowledge.json` contêm 160 associações de material fonte para revisão, cinco sugestões no máximo para cada um dos 32 contextos oficiais. São alegações e contextos sintéticos não aprovados, não frames prontos nem missões completas. Não foram adicionados como opções ativas do planejador. Consequentemente, o número de novas possibilidades narrativas validadas por contexto é 0/32.

## Avaliação de geração

Executado `experiments/evaluate_aurora_candidate.py`: 20 seeds por contexto, tipo Exploração, dificuldade Médio, para os 32 contextos (640 pedidos). A versão oficial concluiu e passou validação estrutural, causal e semântica em 640/640. Checkpoint preservado: SHA-256 `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`.

| Métrica da base oficial | Resultado |
| --- | ---: |
| Missões concluídas / válidas | 640 / 640 |
| Textos distintos / repetições exatas | 128 / 512 |
| Títulos distintos | 59 |
| Objetivos distintos | 59 |
| Obstáculos distintos | 38 |
| Esqueletos distintos (tipo + objetivo + obstáculo + recompensa) | 60 |
| Aderência ao contexto / validação causal | 640 / 640 |
| Latência média | 6,77 ms por pedido |

A medição semântica aqui usa normalização para igualdade textual em textos/títulos/objetivos/obstáculos e quatro campos para o esqueleto; ela não representa avaliação humana de similaridade. Contradições semânticas não foram avaliadas. O relatório contém amostras sem edição manual em `evaluation_summary.json`, e todos os 640 resultados brutos estão em `evaluation_official_640.jsonl`.

A comparação “antes/depois” e as 640 solicitações da candidata não foram executadas: a candidata ainda é apenas material-fonte em revisão, não uma base de geração que possa ser ativada sem tratar falas sintéticas como fatos. O resumo registra `not_evaluated` para evitar métricas inventadas. Assim, não há evidência de que o Aurora aumente a diversidade narrativa. A linha de base já tem repetição exata em 80% dos pedidos neste cenário.

## Recomendação

Não integrar definitivamente nem usar para treinamento/produção nesta etapa. Confirmar a licença e a compatibilidade da origem sintética com as regras acadêmicas; revisar dados pessoais/moderação; validar manualmente as sugestões e sua causalidade, por contexto; só então formar uma versão executável da candidata e repetir a comparação pareada com os mesmos seeds. Nenhum treinamento complementar é indicado antes dessa validação; se a candidata for incorporada como conhecimento simbólico composicional, essa etapa não exigirá treinamento. Os resultados atuais não dão base para recomendar novo treinamento.

## Arquivos

- Criados: `experiments/aurora_roleplay_pipeline.py`, `experiments/evaluate_aurora_candidate.py` e `dataset/processed/aurora_roleplay_ptbr/` (`cleaned.jsonl`, `classified.jsonl`, `narrative_candidates.jsonl`, `rejected.jsonl`, `review.jsonl`, `context_expansion_candidates.jsonl`, `candidate_knowledge.json`, `theme_index.json`, `manifest.json`, `evaluation_official_640.jsonl`, `evaluation_summary.json`, este relatório).
- Nenhum arquivo de produção, frontend, checkpoint ou fonte bruta foi alterado nesta etapa. As alterações que já existiam no workspace foram preservadas.
