# Auditoria técnica completa — QuestForgeAI

**Data da auditoria:** 30/11/2026  
**Snapshot local analisado:** branch `main`, commit `8d8b8db` (`Merge pull request #1 from wesrodr/etapa32-integridade-transformer`). A referência local `origin/main` está em `7e901de`, um commit à frente; a única diferença observada é uma alteração de uma linha no README. A auditoria descreve o checkout local, sem sincronizar branches.  
**Árvore de trabalho:** limpa no início e após as verificações.  
**Escopo:** diagnóstico somente. Não houve alteração de código/dados, instalação, treino, commit, push ou troca de branch. O único artefato criado nesta ação é este relatório.

> A nota apresentada é uma estimativa técnica fundamentada na rubrica fornecida, não uma nota oficial. Não foi atribuída nota definitiva à apresentação, que ainda não aconteceu.

## 1. Sumário executivo

QuestForgeAI contém dois componentes neurais próprios relevantes: um classificador MLP `NarrativePlanner` de 3.850 parâmetros que seleciona uma intenção narrativa, e um Transformer decoder-only MiniGPT V4-A de 15.970.048 parâmetros, treinado e avaliado em experimentos. O componente usado pela API e pelo Docker, porém, **não é o Transformer V4-A como realizador textual**. A API carrega o planejador neural V2, conhecimento e planejadores simbólicos, e entrega os campos por `realization.py`. O próprio endpoint de informação declara essa origem em `backend/api/service.py:103–110`; a construção do serviço instancia `QuestForgeHybrid(self.planner)` sem habilitar `composition_mode="combinatorial"` (`backend/api/service.py:35–53`; o padrão do construtor é `official`, `backend/hybrid/generator.py:61–70`).

O projeto demonstra trabalho próprio de modelagem, treinamento, dados, API, interface e container. Há código real de `forward`, loss, backward, otimizador, checkpoints e inferência. Isso não resolve a deficiência principal: os experimentos V4-A produziram texto frequentemente incoerente, e os protocolos de diversidade contam textos/schema, não qualidade narrativa. A Etapa 33 registrou 18/20 saídas com schema, porém 0/20 aceitas pelo guard de aderência; a Etapa 34 registrou 20/20 com schema, também 0/20 aceitas. O piloto da Etapa 32 teve resultados lexicais melhores em alguns modos, mas a inspeção de exemplos revelou frases sem sentido e o conjunto foi dominado por planos sintéticos gerados pelo próprio sistema. Nenhum checkpoint Transformer é recomendado para produção.

O motor oficial é reproduzível com seed, mas apresenta repetição elevada. O relatório da Etapa 35 registra uma execução direta com 20 seeds distintas no mesmo contexto: 2 textos distintos e 18 repetições. A avaliação de Etapas 23–24 também mediu 140 textos distintos em 180 pedidos com checkpoint treinado, contra 144 com pesos aleatórios e 120 com seleção uniforme; os validadores passaram em todos esses casos, sem medir qualidade de forma humana.

O repositório possui estrutura de dados extensa: **507 arquivos locais em `dataset/`, aproximadamente 6,62 GB**, dos quais 6,30 GB estão sob `dataset/external/`. Esse volume local não equivale ao volume efetivamente processado: no piloto V4 final, apenas 15 registros de um snapshot de mais de 1,1 milhão da Wikipedia foram examinados e 199 de mais de 1,25 milhão de Historinhas. Parte expressiva dos dados está em quarentena por licença não confirmada. Não há MLflow nem DVC configurados. O fluxo é batch, em scripts locais.

**Estimativa técnica:** **4,20/7,00**. A apresentação está razoavelmente documentada, mas ainda precisa demonstrar os limites da geração real, explicar a ausência de MLflow/DVC e evitar declarar o V4-A como motor de produção. Sem nota definitiva para os 3,00 pontos de apresentação.

## 2. Visão geral do projeto

### Problema, público e proposta de valor

O sistema ajuda mestres e jogadores de RPG a criar uma missão estruturada a partir de tema, tipo de missão, dificuldade e seed. A API aceita também quantidade e, internamente, identificador de contexto; a interface fornece tema, tipo, dificuldade, quantidade e seed. Na interface, o contexto é escolhido automaticamente. A solicitação pública **não aceita descrição livre**: `MissionGenerateRequest` define apenas tema, tipo, dificuldade, contexto, seed, quantidade e filtros de repetição (`backend/api/schemas.py:24–70`).

A saída é uma ficha com tema, dificuldade, tipo, título, contexto, objetivo, obstáculo e recompensa, mais seed, contexto, estratégia, avisos, validação e metadados (`backend/api/schemas.py:78–94`; `backend/api/service.py:172–201`). A proposta de “geração textual por Transformer” não corresponde ao motor de produção atual; o texto é produzido pelo realizador simbólico.

### Maturidade

**Protótipo acadêmico funcional com API/interface configuradas e evidências de treino, mas qualidade narrativa ainda experimental.** A camada de produto está mais madura que a qualidade generativa. Os validadores verificam formato e várias relações programáticas, mas a avaliação real encontrou incoerência e repetição. A ausência de prova de integração HTTP/Docker do snapshot desta auditoria também limita a alegação de funcionamento atual.

## 3. Metodologia e escopo

Foram inspecionados estrutura, arquivos centrais, dependências, Docker, rotas, fluxo frontend/API, arquitetura, scripts de dados/treino/inferência, manifests, relatórios de experimentos, histórico Git e testes. Foram executados testes unitários sem instalar dependências e `node --check`. Também foram consultados os manifests e os splits já disponíveis para avaliar qualidade e contaminação. Nenhum treinamento ou inferência de Transformer foi iniciado nesta auditoria.

Classificação usada:

- **Verificada:** execução atual ou teste reproduzível realizado nesta sessão.
- **Implementada, não verificada nesta sessão:** código existe, mas dependência/serviço indisponível.
- **Parcial:** implementação existe, mas cobre só parte do requisito.
- **Documentada/experimental:** há relatório/protótipo, mas não integra o runtime padrão.
- **Ausente:** não foram encontrados código/configuração/artefatos que comprovem a funcionalidade.

## 4. Estrutura relevante do repositório

| Caminho | Responsabilidade observada |
|---|---|
| `backend/api/` | FastAPI, schemas, serviço, endpoints e gateway offline. |
| `backend/hybrid/` | Motor oficial: planejador neural V2, contexto, conhecimento, planos semântico/causal, realização, validação e alternativa combinatória. |
| `backend/model/` | MiniGPT e presets V3/V4 usados pelos pipelines/experimentos Transformer. |
| `backend/training/` | Tokenizadores, preparação de dados, configuração, checkpoint e treino sequencial. |
| `backend/generation/` | Geração/validação de LM e métricas para experimentos anteriores; não é o realizador da API. |
| `backend/neural_generate.py` | Protótipo experimental para realizar um plano com V4-A sem fallback simbólico. Não há rota API que o invoque. |
| `frontend/` | Interface HTML/CSS/JS, histórico local e exportação. |
| `dataset/` | Dados autorais, splits, cópias processadas, dados externos e experimentos Aurora. |
| `experiments/`, `scripts/` | Pipelines de treino, avaliação, ingestão e diagnósticos; vários scripts são experimentais e não fazem parte do runtime. |
| `reports/`, `artifacts/` | Relatórios, métricas, saídas brutas e histórico de execuções. |
| `checkpoints/hybrid/` | Checkpoint pequeno necessário ao motor e à imagem Docker. |
| `docs/` | Histórico de etapas, arquitetura e instruções. |

O Git local lista **534 arquivos versionados**, incluindo aproximadamente 250 em `artifacts/` e 81 em `dataset/`. O `.gitignore` exclui boa parte dos dados e saídas locais atuais, mas regras de ignore não removem arquivos que já estão versionados. O `.dockerignore` exclui `artifacts/` e `dataset/`, adequado ao runtime. O checkpoint oficial V2 é uma exceção explícita ao ignore e é copiado pelo Dockerfile.

### Uso por caminho de execução

- **Usado pelo serviço/API:** `backend/api/main.py`, `routes/*`, `schemas.py`, `service.py`; `backend/hybrid/generator.py`, `neural_model.py`, `semantic_planner.py`, `causal_planner.py`, `realization.py`, `world_knowledge.json`; assets frontend; checkpoint `checkpoints/hybrid/narrative_planner_best_v2.pt`.
- **Usado no build/runtime CLI:** arquivos copiados pelo `Dockerfile`, incluindo `backend/hybrid/cli.py` e checkpoint V2.
- **Experimental/offline:** `backend/neural_generate.py`, `experiments/etapa30_*`, `etapa31_*`, `etapa32_*`, scripts de fine-tuning e evaluators, checkpoints V4-A candidatos.
- **Legado/uso delimitado:** `backend/training/prepare_data.py` e tokenizador por caracteres pertencem ao pipeline anterior; o V4-A usa Byte-BPE. `backend/generation/generator.py` suporta experimentos legados e não é chamado pela rota de missões.
- **Dados arquivados:** arquivos sob `artifacts/` documentam execuções, mas não são dependências de produção.

## 5. Tecnologias e dependências

- Python, PyTorch, NumPy, FastAPI, Pydantic, Uvicorn, HTTPX; JavaScript/HTML/CSS.
- Docker Compose executa CLI, API e gateway local.
- `requirements.txt` fixa versões e instala PyTorch CPU na imagem. O ambiente desta auditoria tinha Python 3.14.4 e PyTorch 2.14.1+cu130, mas **não** tinha FastAPI, Pydantic ou pytest; `requirements.txt` da imagem usa Python 3.12.
- `requirements-classicc.txt` é dependência opcional de aquisição/Parquet; ClassiCC permanece em quarentena e não deve ser tratado como dado treinado.
- Não foram encontradas integrações de serviço externo de IA nem modelo pré-treinado de terceiros.

## 6. Arquitetura atualmente implementada

```mermaid
flowchart LR
  U[Usuário] --> UI[Frontend estático<br/>tema, tipo, dificuldade, seed]
  UI -->|POST JSON| GW[Gateway local<br/>porta 8000]
  GW -->|rede interna| API[FastAPI]
  API --> S[QuestForgeService]
  S --> N[Planner neural V2<br/>3.850 parâmetros<br/>seleciona intenção]
  S --> K[Conhecimento e contextos<br/>regras semânticas]
  N --> P[Plano semântico/causal]
  K --> P
  P --> V[Validadores estruturais,<br/>semânticos e causais]
  P --> R[Realizador simbólico]
  R --> V
  V -->|campos + seed + metadados| API
  API --> UI
  V4[Transformer V4-A<br/>15.970.048 parâmetros] -. experimentos offline .-> X[neural_generate.py]
```

O ramo V4-A do diagrama é experimental e não conectado à API. O componente neural em produção escolhe uma classe de intenção; não escreve título, contexto, objetivo, obstáculo ou recompensa token a token.

## 7. Big Data: os cinco Vs

| V | Evidência | Avaliação |
|---|---|---|
| **Volume** | 507 arquivos locais em `dataset/`, 6.619.458.876 bytes. `dataset/external/` tem 317 arquivos e cerca de 6,30 GB; `dataset/processed/` tem 160 arquivos e cerca de 312 MB. O índice V4 final registra 14.896.410 tokens únicos de pré-treino em treino e 1.870.358 em validação; o histórico de treinamento V4 informa 22.601.458 tokens processados acumulados. | Volume em disco relevante para um projeto estudantil, mas o volume bruto não representa dados realmente ingeridos/treinados. A etapa final da preparação examinou pequenas amostras de fontes muito maiores. Não é evidência de Big Data distribuído. |
| **Variedade** | TXT estruturado, JSON/JSONL, Parquet e corpus literário; missão autoral, Wikipedia, Historinhas, Aya, literatura brasileira, candidato Aurora e ClassiCC. | Variedade de formato e origem, mas apenas 500 missões autorais no conjunto oficial. Prosa geral não supervisiona diretamente causalidade de missão. |
| **Velocidade** | Scripts batch locais, geração/treino offline e ingestão resumível. | Não há streaming, ingestão contínua ou fila. Batch é adequado ao caso acadêmico, mas não satisfaz um argumento de velocidade/tempo real de dados. |
| **Veracidade** | Manifestos, hashes, deduplicação exata/SimHash, validações de formato e heurísticas PII/licença. | Há controles; persistem origem não documentada dos candidatos, amostragem parcial, alertas gramaticais sem revisão humana e licença não resolvida de ClassiCC. |
| **Valor** | Missões para RPG; API e UI permitem prototipar uma missão. | Valor de produto plausível, mas avaliação não mede utilidade por mestres/jogadores, taxa de edição, satisfação ou jogabilidade. |

Conclusão: o projeto trabalha com volume local expressivo e engenharia textual, mas não implementa arquitetura Big Data distribuída ou contínua. É mais preciso apresentá-lo como experimento de processamento local de corpora de grande tamanho e amostragem batch do que como solução Big Data escalável.

## 8. Engenharia de dados

### Fluxo observado

1. Fontes em `dataset/external/*/raw/` e missões em `dataset/quests.txt`.
2. Ingestão/limpeza em `experiments/classicc_pt_pipeline.py`, `experiments/prepare_v4_corpora.py`, `scripts/build_plan_pairs.py` e `scripts/prepare_candidate_1000.py`.
3. Saídas por etapa em `dataset/processed/v4/...`, índices JSONL de documentos/tokenização e pares supervisionados.
4. Treinamento por `backend/training/run_bpe_pipeline.py` e scripts experimentais específicos.
5. Métricas/checkpoints em `artifacts/` e `checkpoints/`.

Existem noções de RAW e PROCESSED, manifests, splits, validação, remoção de PII de alta confiança e deduplicação. Não há uma camada CURATED padronizada e estável, catálogo central, orquestração, data lineage executável entre versões ou política de promoção automatizada. Os nomes de execução datados e múltiplas cópias locais dificultam saber qual versão é canônica sem ler os manifests.

O pipeline V4 registra hashes, origem, split e tokenizador; o índice de pré-treino aponta para textos em vez de duplicá-los. A seleção de fontes e pesos da mistura, porém, depende de decisão manual, e alguns manifestos registram “weights: null”. Isso não constitui pipeline operacional reproduzível de ponta a ponta por comando único.

## 9. Auditoria dos datasets

| Conjunto | Quantidade/splits registrados | Origem e uso | Achados |
|---|---:|---|---|
| `dataset/quests.txt` | 500; 400 treino, 50 validação, 50 teste no `dataset/splits_manifest.json` | Missões do projeto; base do planner V2 e corpus de missão V4. | O manifesto separa 307 famílias em treino, 43 em validação, 40 em teste, com interseção zero. Porém contém 78 registros de tema `Contemporâneo` no treino, fora dos quatro temas oficiais atuais, e usa rótulo `Média`, enquanto a API usa `Médio`. Tipos/tópicos também são produto de período anterior. |
| `dataset_candidato_1000_missoes.txt` | 1.000; 800/100/100 | Arquivo fornecido pelo usuário; procedência/autoria não documentada no repo. | 228 alertas heurísticos de concordância. Divisão por famílias evita assinatura de plano/família cruzada, mas validação tem somente uma família de prefixo de título (`ecos`) e teste uma (`travessia`), tornando cobertura frágil. 0/20 aceita pelo guard de âncoras no experimento. |
| `dataset2.txt` | 298; 238/30/30 | Arquivo fornecido pelo usuário; procedência/autoria não documentada. | 12 tipos, dos quais 10 fora do escopo oficial; 73 alertas heurísticos. O split estratifica por tema, mas famílias de prefixo de título reaparecem entre splits: risco de vazamento de molde, embora as assinaturas de plano registradas não cruzem. 0/20 aceita pelo guard de aderência. |
| Corpora V4 (Etapa 17.5) | Índice de 11.001 documentos treino e 1.344 validação para pré-treino; Aya e missões supervisionadas separados. | Literatura brasileira, amostras de Wikipedia, Historinhas, Aya e missões oficiais. | Manifesto registra 81 obras literárias únicas; 14 páginas Wikipedia aceitas após examinar 15; 199 textos Historinhas aceitos após examinar 199; 7.790 pares Aya aceitos, com rejeições por tamanho/formato e 3 possíveis PII. |
| ClassiCC-PT | 76 candidatos retidos em quarentena; 25.000 documentos examinados no status de aquisição. | Snapshot local de origem identificada, licença ausente no cartão. | Não autorizado para treino; correto mantê-lo excluído. O tamanho do corpus declarado pelo Hub não é volume QuestForge processado. |
| Aurora Roleplay PT-BR | Candidato local e índice de conhecimento experimental. | Dataset externo com relatórios de ingestão. | Relações causais adicionais validadas: zero na avaliação anterior; não integra produção nem checkpoints oficiais. |

Os datasets candidatos não devem ser apresentados como autoria humana ou academicamente licenciada sem documentação de procedência. Os flags gramaticais são heurísticas, não anotação gold. Na Etapa 35, a varredura UTF-8/NFC foi feita sobre arquivos-fonte completos, incluindo linhas atribuídas a splits de teste; isso não foi avaliação semântica nem uso para seleção, mas impede afirmar cegueira técnica absoluta desses testes. A cópia de `dataset/corrected_etapa35/` contém apenas treino/validação e não corrigiu texto porque as fontes já estavam em NFC.

## 10. Qualidade, splits e data leakage

### Pontos positivos

- O split original foi feito por família e registra hash/seed; as 3 partições têm zero famílias cruzadas.
- O pipeline V4 declara hash normalizado para deduplicação de texto e preserva validação/teste originais de missões/Aya.
- `scripts/build_plan_pairs.py` contém verificações para não colocar a resposta literal no prompt e usa família/split em pares de treino.
- Os treinos Etapa 33 e 34 carregam somente `train.jsonl` e calculam loss em `validation.jsonl`; os relatórios deixam registrado que teste não foi usado em geração ou seleção de checkpoint.

### Riscos

- O split `dataset2.txt` é estratificado por tema, não por família/título; os moldes se repetem entre treino e validação/teste. As métricas de generalização podem refletir recombinação do mesmo template.
- No dataset de 1.000, validação/teste são representados por um prefixo familiar cada, logo a validação não caracteriza a distribuição total.
- O corpus plano→missão da Etapa 32 é majoritariamente sintético, gerado pelo motor que se pretende melhorar. Isso cria circularidade: o modelo aprende a imitar os vieses/erros do realizador simbólico, e validação oriunda do mesmo mecanismo não é ground truth independente.
- O planner V2 deriva rótulo de intenção do objetivo por regra e usa apenas tema, tipo, dificuldade e features contextuais como entrada; alta acurácia pode significar aprender correlações/rótulos heurísticos, não planejamento narrativo geral.
- O split de teste de 50 missões do conjunto original não foi usado para uma avaliação final do motor Transformer selecionado (nenhum candidato foi selecionado). A leitura técnica posterior das fontes para UTF-8/NFC também foi registrada no relatório da Etapa 35.

**Conclusão:** há controles reais contra duplicação/família no dataset original e contra exposição direta do alvo em algumas etapas, mas não há prova suficiente de ausência de leakage semântico, de template ou de circularidade em todos os pilotos.

## 11. Inteligência artificial e arquitetura

### Planner V2 em produção

`NarrativePlanner` é um MLP de duas camadas ocultas de 48 unidades e 10 classes de intenção (`backend/hybrid/neural_model.py:16–21,54–60`). A entrada é vetor de indicadores: temas/tipos/dificuldades conhecidos e sete features semânticas, não uma sequência textual (`encode_request`, linhas 37–51). `infer_intent` mascara intenções incompatíveis e amostra logits com temperatura/top-k (`linhas 96–125`). O serviço carrega o checkpoint V2 e o usa em inferência.

Esse é um componente neural próprio real, mas sua responsabilidade em runtime é restrita. Ele não produz a língua portuguesa da resposta.

### Planejadores semântico, causal e realizador

- `semantic_planner.py:35–117,229–478` extrai alguns papéis/fatos por regras e seleciona domínios/fatos a partir da base estruturada. `build_semantic_plan` (linha 479) e `validate_semantic_realization` (642) são predominantemente simbólicos e baseados em regras/âncoras.
- `causal_planner.py:40–73` constrói ações, pré-condições, efeitos, objetivos e condições de recompensa; `validate_causal_plan` (74–105) verifica alcançabilidade no grafo de estados interno. Isso valida o plano formal que o próprio sistema construiu, não a verdade semântica do texto em linguagem natural.
- `realization.py:21–138` escolhe estruturas/frases por intenção e plano. É determinístico em grande parte e, por isso, contribui para repetição.
- `world_knowledge.json` tem 19 domínios com papéis, lugares, objetos, eventos, riscos e frames narrativos; é conhecimento tabular/template local, não uma rede neural ou grafo de conhecimento com inferência geral.

### Transformer V4-A

O preset V4-A tem 8 camadas, dimensão 384, 8 cabeças, contexto de 512 tokens, feed-forward 4× e vocabulário Byte-BPE 4.096 (`backend/model/architecture_presets.py:13–65`). O parâmetro calculado é 15.970.048. O código MiniGPT possui masked self-attention e geração autorregressiva. O treinamento V4 foi de fato implementado e executado, mas seu texto não foi aceito para produção por problemas de qualidade.

### Participação real no runtime

`backend/api/service.py:48–53,125–149` carrega o planner e constrói `QuestForgeHybrid(self.planner)`; o construtor usa `composition_mode="official"` por padrão. `backend/neural_generate.py:72–139` contém realização V4-A experimental sem fallback; o endpoint `missions.py` não a importa nem expõe um modo Transformer. Portanto, resposta à pergunta “a API usa o Transformer V4-A?”: **não**.

## 12. Tokenizador

O V4 usa tokenizador Byte-BPE autoral, com tamanho 4.096, tokens estruturais e round-trip UTF-8; a versão é identificada por hash SHA-256 `70c1b9c2c6cc73205498b1e0479f963a23ec6bbebc227a329d4a0b1b7da8ae72`. Há testes de Unicode, fallback por bytes e reprodução de merges. Treinamento/inferência V4 exigem o tokenizador correspondente e janela 512. O checkpoint carrega snapshot/hash para rejeitar incompatibilidade.

O Byte-BPE resolve caracteres fora do vocabulário sem `<UNK>`, mas não é, por si, evidência de boa segmentação linguística ou qualidade de geração. A versão antiga por caracteres e tamanho de vocabulário 157 permanece no pipeline legado e não deve ser confundida com o V4.

## 13. Treinamento

### Evidência do mecanismo de treino

`backend/training/run_bpe_pipeline.py:146–223` executa batches autorregressivos, cross-entropy com máscara `ignore_index=-100`, AdamW, `loss.backward()`, clipping de gradiente, `optimizer.step()`, avaliação periódica e salvamento do melhor checkpoint. O pipeline registra estado RNG/configuração/tokenizador para retomada (`backend/training/checkpoint.py`). O MLP V2 tem treino supervisionado separado em `neural_model.py:148–190`, com cross-entropy e Adam.

Há, portanto, prova técnica de treinamento com atualização de pesos — não apenas inferência com pesos aleatórios. A queda de loss em vários treinos prova ajuste ao objetivo de treino/validação, não que o gerador produza missões boas.

### Pilotos V4-A e limitações

| Etapa | Treino/validação | Tokens supervisionados | Updates | Loss de validação | Resultado generativo |
|---|---:|---:|---:|---:|---|
| Etapa 32 plano→missão | 4.954/526 | 1.122.677 | 300 | 3,7414→2,0318 | Predominância de pares sintéticos; aceitação heurística não se traduziu em coerência. |
| Etapa 32 polimento autoral | 400/50 | 39.255 | 200 | 3,8852→3,4144 | 18/20 integral e 20/20 campo a campo no lint, mas 0/20 ancoradas e exemplos incoerentes. |
| Etapa 33 candidato 1.000 | 800/100 | 176.842 | 300 | 4,1789→1,9410 | 18/20 schema válido e 0/20 aceitas por aderência ao plano. |
| Etapa 34 dataset2 | 238/30 | 41.431 | 300 | 4,3146→3,3094 | 20/20 schema válido e 0/20 aceitas por aderência. |

As losses não são comparáveis diretamente porque os conjuntos/objetivos diferem. Os logs registram norms finitas e nenhum overflow GradScaler nos pontos amostrados, mas não há curva suficiente para concluir ausência de overfitting. O número de exemplos de missão é baixo para especializar 15,97M parâmetros, e os candidatos 33/34 têm autoria não documentada e alertas de qualidade. Nenhum novo treino é recomendável antes de criar referências independentes, revisar os dados e definir métrica humana.

## 14. Baseline

Existem comparações de produção entre checkpoint Planner V2, mesma arquitetura com pesos aleatórios e seleção uniforme. Na Etapa 23–24, em 180 pedidos, o modelo treinado produziu 140 textos distintos/40 repetições; pesos aleatórios, 144/36; uniforme, 120/60. Os três tiveram 180/180 estruturas e validações automáticas. O resultado mostra que a rede influencia a amostragem, mas não demonstra que o treinado supera o baseline aleatório em qualidade narrativa. Também mostra que o validador aceita repetição.

A comparação de Etapa 32 é útil como baseline interno, mas mistura validadores próprios e prompts sintéticos. Não foi encontrado benchmark cego, pareado e independente que prove superioridade do V4-A em qualidade de missão.

## 15. Experimentos e comparação

- **Etapas 23–24:** matriz de 180 combinações com checkpoint V2, pesos aleatórios e uniforme; avaliação estrutural/causal/semântica automática e revisão qualitativa parcial.
- **Etapas 27–28.1:** modo combinatório aumentou diversidade textual, porém falhou em coerência gramatical/causal e diferenciação por dificuldade; permaneceu opt-in.
- **Etapa 30:** avaliou V4-A base e geração integral/campo a campo. Formato restrito não garantiu semântica.
- **Etapa 31/32:** fine-tuning experimental no mesmo V4-A. Houve saídas diversas e seed reprodutível, mas a maioria não respeitou o plano/português.
- **Etapas 33/34:** dois datasets candidatos em treinamentos isolados; losses baixaram e schema melhorou, mas aderência ao plano continuou zero em 20 casos de cada candidato.
- **Etapa 35:** não houve novo treino; documentou decisão de não promover e repetição direta 2/20 para 20 seeds.

Os protocolos não formam uma comparação única em mesmas solicitações/seeds para todos os checkpoints: os pares de avaliação usam validações e formatos de condicionamento distintos. As métricas devem ficar separadas por etapa. Não se deve somar os números ou declarar um vencedor universal.

## 16. Métricas e avaliação de qualidade

Métricas usadas: validade de schema, campos distintos, repetição, aceitação por guards lexicais, validade das transições formais do plano, loss, latência, tokens e memória em alguns experimentos. São úteis para depuração, mas insuficientes para qualidade narrativa:

- “20 textos distintos” pode significar troca superficial de alvo/local.
- Interseção de palavras entre evento, objetivo e obstáculo é proxy lexical, não inferência semântica.
- `validate_generated_quest` valida tags/campos/`[FIM]`, não português ou causalidade.
- A validação causal prova alcançabilidade no estado simbólico construído, não que a recompensa pareça merecida ao leitor.
- Não há avaliação humana cega com rubric, concordância entre avaliadores, adequação de dificuldade medida ou avaliação de mestre/jogador.
- Ausência de métricas de diversidade semântica independentes impede interpretar unique-text como melhoria de utilidade.

## 17. Geração de missões: amostras e diagnóstico

### Saída real do motor oficial

O relatório Etapa 35 registra a mesma saída para as duas primeiras seeds distintas, no contexto Fantasia/Exploração/Médio:

> Título: Localizar a trilha até a câmara das fontes. Contexto: Exploradores encontraram ruínas antigas e localizaram inscrições arcanas. Uma exploradora não retornou da câmara das fontes. Marcas recentes indicam que uma criatura fechou a passagem. A equipe perde contato com quem mapeia as ruinas. Objetivo: Localizar a trilha até a câmara das fontes e confirmar o local com as pessoas responsáveis. A missão termina quando a localização da trilha até a câmara das fontes for confirmada. Obstáculo: As marcas da criatura mudam com a luz e a entrada exige uma rota alternativa. Uma informação precisa ser confirmada antes de agir. Recompensa: Após a condição de sucesso ser confirmada, a confirmação sobre a trilha até a câmara das fontes é transmitida às pessoas que aguardavam a informação.

Problemas observáveis: objetivo repete “localizar/confirmar” e repete o alvo; “ruinas” sem acento; obstáculo acrescenta condição genérica; recompensa formulaica. Os validadores a consideraram estruturalmente válida. Esse exemplo demonstra fluência razoável, porém repetição e conteúdo pouco específico.

### Saída real do V4-A experimental

Relatórios da Etapa 31 registram exemplos aceitos por lint como contexto “Uma nave espacial se esconde ao final”, objetivo “Seguir os sinais e evidências querem perdidos”, obstáculo “O grupo inimigo foi roubada e a cidade pode mudar quando o fino pode ser aberto” e recompensa “Calenso.”. O formato pode estar completo e a geração ser irreprodutível de modo algum? Ela é reprodutível por seed, mas o conteúdo é ruim. Por isso os saídos não foram integrados e o sistema não recorre a fallback simbólico disfarçado.

## 18. Inferência

- API: CPU e `torch.inference_mode()`, planner V2 carregado uma vez; lock `RLock` serializa gerações. Seed automática usa `secrets.randbelow`; seed manual é validada como inteiro até 63 bits.
- V4 experimental: amostragem token a token, temperatura/top-k/top-p/repetition penalty e teto de contexto 512 em `backend/neural_generate.py:51–139`; origem e rejeição explícitas; sem fallback.
- Reprodutibilidade é condicionada a mesmos parâmetros, seed, pesos, tokenizer, dispositivo e versão. Saída deterministicamente repetida na mesma seed é comportamento esperado.
- A API permite filtros de assinatura/intenção. Em tentativas externas da API, seeds subsequentes são escolhidas de forma pseudoaleatória se uma missão colidir; a seed devolvida é a seed efetiva. Consumidores não devem supor que uma seed manual será preservada se também pedirem filtros de repetição.
- Limitação principal: seeds distintas atualmente exploram poucos quadros/intensões em certos contextos; retries são limitados e detectam/excluem duplicações, mas não criam variedade causal.

## 19. MLOps

| Prática | Estado comprovado |
|---|---|
| Git | Sim: histórico, branches, commits e README. Ainda há muitos artefatos de experimentos versionados; verifique `git ls-files artifacts/ dataset/`. Snapshot local `main` ficou um commit atrás de `origin/main`, somente README. |
| Dependências fixadas | Sim, em `requirements.txt`; build Docker exige obter pacotes. |
| Manifestos/hash/checkpoint | Parcial: manifests e hashes de tokenizer/checkpoints em reports; não há registry de modelo central. |
| MLflow | Ausente: sem dependência, tracking URI, runs ou artifacts MLflow. |
| DVC | Ausente: sem `dvc.yaml`, `.dvc` ou remote. Git não versiona/recupera de forma especializada os dados grandes. |
| CI/CD | Não encontrado workflow `.github` executável para testes/build. |
| Monitoramento | Health check Docker e logs locais; sem telemetria de qualidade, drift, latência ou feedback do usuário. |
| Promoção de modelo | Decisão manual documentada; sem registry/canary/rollback automático. |

Os reports JSON cumprem parte da rastreabilidade, mas dependem de convenções de pasta e não substituem MLflow. DVC é relevante para versionar datasets/corpora grandes sem despejá-los todos no GitHub.

## 20. Backend e API

`backend/api/main.py:41–73` monta `/health`, `/api/v1/model/info`, `/api/v1/model/contexts`, `/api/v1/missions/generate` e frontend estático; documentação Swagger/Redoc é desabilitada, OpenAPI permanece em `/openapi.json`. `MissionGenerateRequest` usa Pydantic estrito, tema/tipo/dificuldade oficiais, quantidade 1–5, seed `0..2^63−1` e valida contexto (`schemas.py:24–70`).

O serviço informa motor, origem, checkpoint e modo; a rota de missão devolve seed e metadados (`service.py:103–118,172–201`). Erros de request recebem 422; geração sem alternativa válida retorna estado/motivo de rejeição. Não existe autenticação, rate limit ou proteção de uso multiusuário; o compose publica apenas em loopback local, limitando o cenário de uso.

**Status:** contrato/código implementados e testes de integração escritos. A API HTTP não pôde ser executada nesta sessão: FastAPI/Pydantic ausentes e nenhum serviço local ativo. O teste `test_api.py` é explicitamente ignorado nessa condição. Não se deve afirmar que o snapshot atual foi validado por HTTP.

## 21. Frontend e integração

`frontend/index.html` fornece formulário oficial; o seletor de contexto é informativo/desabilitado para escolha e o sistema seleciona automaticamente. `frontend/assets/app.js` serializa seeds grandes sem perda de precisão, usa `crypto.getRandomValues` para seed automática, mantém até 50 entradas no `localStorage`, tenta evitar assinaturas/intenção recentes e faz retries limitados. Histórico/exportação são locais no browser, sem banco.

O resultado mostra seed, campos e motor informado pela API. A interface não expõe modo V4-A experimental, coerente com a decisão de não vender saída reprovada como geração aprovada. `node --check` passou; não houve teste de interação visual/browser nesta sessão.

## 22. Testes e qualidade de software

Execução nesta auditoria: `PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s backend/tests -p 'test_*.py' -v` — **180 testes executados, 179 aprovados, 1 ignorado, 0 falhas**. O ignorado é a suíte HTTP, que requer dependências do container. `node --check frontend/assets/app.js` passou. `python -m pytest --version` falhou porque pytest não está instalado. Nenhuma dependência foi instalada.

Testes cobrem arquitetura, Byte-BPE, checkpoints, treino curto, causalidade, semântica, combinatório, geração, frontend/contratos via API quando instalada e pipeline de dados. Os 180 testes não significam 180 avaliações de qualidade humana; muitos são unitários/mocks. Docker não estava disponível e não foi reconstruído.

## 23. Segurança, ética e limitações

- **Licenças:** ClassiCC não possui licença válida no cartão local e está em quarentena, corretamente excluído. Wikipedia traz CC BY-SA/GFDL; Historinhas e Aya têm licença declarada localmente, mas termos/atribuições da versão ainda precisam ser verificados antes de redistribuir derivados. Literatura brasileira é declarada domínio público/CC0 no manifesto; preserve atribuição e fonte. Candidatos 1.000/298 sem procedência e licença documentadas.
- **PII:** pipeline marcou e rejeitou itens de alta confiança Aya; literatura registrou redação de emails. Heurísticas não garantem ausência completa de PII.
- **Dados externos:** snapshots e caches ocupam vários GB. `.gitignore`/`.dockerignore` evitam boa parte no Git/imagem; arquivos previamente versionados continuam no histórico Git.
- **Execução local:** gateway usa firewall de saída e reduz privilégios; containers são read-only, API não-root, rede interna, gateway em loopback. É um desenho com bons controles de isolamento, mas Docker não foi testado no snapshot auditado.
- **API local:** sem autenticação/rate-limit; não exponha a porta diretamente à internet.
- **Qualidade:** repetições, fórmulas e causalidade superficial; há risco de texto inadequado apesar de `validacao.valid=true`.
- **Privacidade:** histórico no localStorage permanece no navegador do usuário; não há política formal de retenção/consentimento descrita.
- **Pesquisa:** nenhuma avaliação cega, teste final de missão ou uso com participantes foi documentado.

## 24. Matriz de conformidade acadêmica e estimativa técnica

Subpontuações usam exatamente os pesos fornecidos e somam 7,00.

| Critério | Máx. | Estimativa | Evidência/justificativa |
|---|---:|---:|---|
| Origem dos dados e 5 Vs | 0,40 | 0,24 | Manifests e fontes; cinco Vs não sustentados por processamento distribuído, candidatas sem procedência e licenças incompletas. |
| Pipeline/camadas | 0,60 | 0,35 | Raw/processed e scripts/manifests existem; ausência de camada curated estável, orquestração e lineage end-to-end. |
| Qualidade, splits, leakage | 0,55 | 0,40 | Split autoral por família sem overlap; riscos de templates em dataset2, validação enviesada no 1000, sintético circular e teste final ausente. |
| Formatos/processamento | 0,35 | 0,27 | TXT, JSONL, Parquet, hashes, PII/dedup e Byte-BPE; pipeline local/manual. |
| **Big Data/Engenharia de Dados** | **1,90** | **1,26** | |
| Baseline | 0,45 | 0,24 | Comparações treinado/pesos aleatórios/uniforme e simbólico; não há evidência pareada humana de superioridade. |
| Arquitetura e treino próprios | 0,90 | 0,70 | Planner e V4-A autorais, código de treino real; V4-A não está no caminho de produção e dados de missão são pequenos. |
| Treinamento e validação | 0,70 | 0,44 | Backprop, loss, checkpoints e manifestos; runs curtos, dados sintéticos/candidatos e sem avaliação final independente. |
| Experimentos/teste final | 0,65 | 0,31 | Muitas etapas e métricas, mas protocolos incompatíveis; nenhum teste final independente atesta qualidade do candidato. |
| Checkpoint/inferência | 0,40 | 0,28 | Checkpoint V2 usado; checkpoints V4 preservados e protótipo neural, sem integração de V4 em produção. |
| **IA própria** | **3,10** | **1,97** | |
| Git/README/ambiente | 0,40 | 0,28 | Histórico, requirements e README; muitos artefatos versionados, branch defasada no snapshot e dependência de checkpoint local. |
| MLflow | 0,40 | 0,00 | Não encontrado. |
| DVC | 0,30 | 0,00 | Não encontrado. |
| API/interface | 0,35 | 0,29 | Rotas e UI integradas em código, seed/contexto/metadados; API/browser não verificados nesta sessão. |
| Testes/saúde | 0,30 | 0,23 | 179 testes passam e health route existe; integração API ignorada e métricas automáticas não medem qualidade humana. |
| Docker | 0,25 | 0,17 | Compose, healthcheck, isolamento e Dockerfile definidos; não executável/validado nesta sessão. |
| **MLOps/Produto** | **2,00** | **0,97** | |
| **Total técnico** | **7,00** | **4,20** | **Estimativa: 60% dos pontos técnicos; faixa razoável ±0,5 conforme rigor do avaliador.** |

Para apresentação (3,00 pontos), não atribuo nota. Preparação: **parcial**. Há documentação e exemplos, mas faltam demonstração verificada da versão corrente, avaliação humana cega, análise robusta de qualidade, MLflow/DVC e resposta explícita sobre o Transformer não integrado.

## 25. Diagnóstico consolidado

| Problema | Evidência | Impacto |
|---|---|---|
| Transformer apresentado como possível motor principal, mas API usa texto simbólico | API instancia V2 e `realization.py`; endpoint informa origem | Risco acadêmico de alegação incompatível com implementação. |
| Saídas V4-A incoerentes | 0/20 aderentes nas Etapas 33/34 e exemplos literais sem sentido na Etapa 31 | Não promove nem apresenta como missão aprovada. |
| Repetição por seeds distintas | 2 textos únicos em 20 no teste direto Etapa 35; 40/180 repetições Etapa 23–24 | Baixa utilidade/diversidade e demonstração repetitiva. |
| Validadores superestimados | Schema/causal/âncoras aceitam erros semânticos/gramaticais | Métrica de aprovação não é proxy suficiente para qualidade. |
| Poucos dados autorais para geração de linguagem | 400 exemplos de treino oficial; candidato sem procedência | Sobreajuste, fórmulas e baixa generalização. |
| Dados sintéticos para treinar o realizador | 4.954 pares plano→missão, maioria gerada pelo motor | Circularidade e qualidade limitada do alvo. |
| MLOps incompleto | Sem DVC/MLflow/CI | Difícil reconstituir datasets, execuções e promover modelo. |
| Dados locais muito grandes e Git histórico com artefatos | 6,62 GB dataset local; 250 artefatos e 81 arquivos dataset versionados | Repositório pesado e proveniência/licenças difíceis de auditar. |
| Teste final não conclusivo | Sem execução final cega do V4-A; análise técnica anterior leu fontes integralmente para encoding | Generalização final não comprovada. |

## 26. Plano priorizado de melhorias

1. **Corrigir a apresentação acadêmica:** declarar exatamente: “Planner neural V2 seleciona intenção; conteúdo textual é realizado simbolicamente; V4-A foi treinado, avaliado e não promovido”. Isso é obrigatório para não induzir a banca a erro.
2. **Revisar qualidade com avaliadores independentes:** fixar rubric de gramática, causalidade, aderência, dificuldade e jogabilidade; avaliar amostra cega com pelo menos dois leitores e reportar acordo.
3. **Criar corpus de referência com procedência:** missões autorais revisadas, licença explícita, schema canônico, anotação independente do plano e categorias alinhadas ao produto. Remover/quarentenar candidatos não documentados.
4. **Fechar protocolo de avaliação antes de treinar:** treino/validação/teste por família/narrador/template; não abrir teste para escolhas; seeds/prompts congelados; comparar V2, uniform/random e V4-A.
5. **Resolver diversidade com estrutura semântica:** ampliar eventos/causas/obstáculos/estratégias em grafo de relações e validar consequência; evitar medir só lexical uniqueness.
6. **Adotar MLOps mínimo:** registrar runs/config/checkpoint/hash/metrics no MLflow; versionar corpora grandes por DVC ou manifest+storage dedicado; automatizar CI de testes/schemas/build.
7. **Só então integrar V4-A:** expor modo experimental separado com origem, checkpoint, raw output, validators e taxa de rejeição; nunca esconder fallback. Promover apenas após aceitação qualitativa e teste cego.
8. **Revalidar container/instalação limpa:** garantir checkpoint oficial acompanha release, build, health, geração e frontend no Docker Desktop offline runtime.

## 27. Arquitetura recomendada (não implementada)

```mermaid
flowchart LR
  A[Fontes com licença/proveniência] --> B[RAW imutável + manifest]
  B --> C[PROCESSSED: limpeza, PII, dedup, split por família]
  C --> D[CURATED: missões revisadas + planos anotados]
  D --> E[Baseline e experimento versionado<br/>MLflow + DVC]
  E --> F[Transformer V4-A condicionado por plano]
  F --> G[Validação estrutural + causal + avaliadores]
  G -->|rejeitado| H[registro de rejeição; sem fallback oculto]
  G -->|aprovado| I[API experimental versionada]
  I --> J[canary humano e avaliação final]
  J -->|aprovação| K[produção com rollback]
```

Essa arquitetura é recomendação. No sistema atual, as camadas `CURATED`, MLflow/DVC, avaliação humana formal, canary e promoção automatizada não existem.

## 28. Roteiro de apresentação (sem alegar resultados inexistentes)

| Tela | Objetivo e evidência | Fala sugerida / pendência |
|---|---|---|
| 1. Problema e usuário | RPG, entradas e ficha de saída; API schema. | Mostrar que o contexto é automático e que a UI não recebe descrição livre. |
| 2. Dados e cinco Vs | 500 missões, fontes V4 e tamanho local. | Diferenciar 6,62 GB bruto de dados efetivamente usados; mostrar licenças e amostragem. |
| 3. Pipeline | `dataset/external`, `dataset/processed`, scripts e manifests. | Admitir que não há curated/orquestração formal. |
| 4. Qualidade e splits | `splits_manifest.json`, split por família, problemas dos candidatos. | Explicar famílias, templates cruzados e histórico de teste. |
| 5. Baseline e arquitetura | Diagrama atual; MLP 3.850 e V4-A 15,97M. | Dizer que API usa MLP + simbolismo, não Transformer para texto. |
| 6. Treinamento real | `run_bpe_pipeline.py`, cross-entropy/backward/AdamW, relatório de run. | Mostrar checkpoint e loss; deixar claro que loss não garante coerência. |
| 7. Experimentos | Tabela Etapas 23–24, 28.1, 32–34. | Apresentar candidatas que falharam e critérios de não promoção. |
| 8. Produto/MLOps | Docker Compose, API, UI, testes. | Informar que MLflow/DVC não foram implementados e que Docker atual precisa ser executado antes da defesa. |
| 9. Demonstração | Health, model-info, POST `/generate`, seed manual. | Fazer live demo só depois de validar Docker; mostrar motor/origem no JSON. |
| 10. Limites/conclusão | 2/20 seeds distintas, V4 reprovado, próximos passos. | Não chamar saída simbólica de geração pelo Transformer; sem resultado final reservado para declarar. |

## 29. Perguntas do professor e respostas fundamentadas

1. **O que são os cinco Vs aqui?** Volume/variedade/veracidade/valor são descritos na seção 7; velocidade é batch local, sem streaming.
2. **Por que batch e não streaming?** Fontes são corpora estáticos e treinamento offline; não há eventos em tempo real nem necessidade de atualizar a cada registro.
3. **Quais transformações ocorrem entre RAW e CURATED?** RAW é salvo localmente; scripts normalizam, filtram, removem PII de alta confiança, deduplicam, criam splits e índices Byte-BPE. Uma camada CURATED formal ainda falta.
4. **Como o teste foi impedido de contaminar treino?** O manifesto original separa famílias sem interseção e scripts de treino V4 usam train/validation. Candidatas têm políticas próprias; dataset2 não separa moldes de título. A varredura de codificação da Etapa 35 leu arquivos brutos completos, sem avaliar semanticamente as linhas de teste.
5. **Qual baseline foi superado?** Não há prova sólida de superioridade qualitativa. Em unique texts, Planner treinado 140/180, random weights 144/180, uniforme 120/180; os validadores passaram todos e não mediram qualidade humana.
6. **Onde estão forward, loss, backward e `optimizer.step()`?** `backend/training/run_bpe_pipeline.py:198–203` e o treino do Planner em `backend/hybrid/neural_model.py:148–180`.
7. **Que evidência comprova aprendizado?** Loss de treino/validação cai e parâmetros são salvos; isso comprova otimização do objetivo, não generalização/qualidade narrativa.
8. **Qual resultado no teste reservado?** Não existe resultado final do teste autoral de 50 missões para um V4-A aprovado. Os pilotos ficaram em validation/synthetic holdout; a aprovação do teste final não deve ser alegada.
9. **O que MLflow registrou nas três execuções?** Nada encontrado: MLflow não está instalado/configurado. Os reports JSON guardam algumas métricas, mas não são runs MLflow.
10. **Diferença Git/DVC?** Git versiona código/documentação; DVC deveria versionar ponteiros/hashes/dados grandes e reproduzir datasets. DVC não existe no projeto atualmente.
11. **Como executar em outro computador?** Docker Compose com Docker Desktop e checkpoint V2; instalar dependências no build. O comando está no README, mas instalação limpa e Docker precisam ser validados antes da defesa.
12. **A API usa pesos treinados ou resposta fixa?** Usa checkpoint treinado do Planner V2 para selecionar intenção; texto é montado pelo realizador simbólico. Não é uma resposta fixa única, nem texto produzido pelo V4-A.
13. **Qual experimento falhou?** V4-A de realização de plano: saída schema-válida porém incoerente; Etapas 33/34 tiveram 0/20 aprovações do guard de aderência.
14. **Limites e riscos?** Baixo número de missões autorais, templates, repetição, correção lexical limitada, candidatos sem procedência/licença, falta de teste final e ausência de human eval.
15. **Qual parte cada integrante fez?** O Git mostra commits/autor, mas não prova divisão individual completa; o grupo deve declarar responsabilidades reais e revisar `git log`.
16. **O que mudaria com mais tempo?** Curadoria/anotação de corpus causal independente, avaliação humana cega, baseline e MLOps (DVC/MLflow/CI) antes de novo fine-tuning.

### 20 perguntas adicionais específicas

1. **O Planner V2 gera frases?** Não. É um MLP que estima logits sobre 10 intenções.
2. **O que alimenta o Planner?** Indicadores de tema, tipo, dificuldade e features contextuais; não recebe embeddings de texto na API.
3. **O V4-A é treinado do zero?** O pipeline tem pré-treino e especialização do modelo autoral; depois os pilotos finetunaram checkpoints isolados. Não houve uso de API/modelo externo.
4. **Qual tamanho do V4-A?** 8 camadas, 384 dimensões, 8 cabeças, janela 512, vocab 4096 e 15.970.048 parâmetros.
5. **Para que serve o Byte-BPE?** Segmenta UTF-8 em subpalavras/bytes e oferece round-trip sem OOV, com tokens estruturais.
6. **Por que a mesma seed repete?** A seed inicializa seleção/amostragem; determinismo é requisito de reprodutibilidade.
7. **Por que seeds distintas repetem também?** O conjunto de intenções, eventos, frames, estruturas e frases é estreito; a amostragem troca elementos de uma biblioteca limitada.
8. **O que o validador causal garante?** Pré-condições e efeitos tornam estado-meta alcançável no plano simbólico; não garante que leitor aceite a relação causal em prosa.
9. **Como escolhe dificuldade?** Campo recebido condiciona planner e regras; a validação Etapa 28.1 mostrou diferenciação narrativa insuficiente em 33/40 comparações no candidato original daquela etapa.
10. **Como evitam repetição?** Assinaturas textuais/planos/causais, exclusão de frames/intenção e tentativas limitadas; espaço esgotado é explicitado no motor.
11. **A UI deixa escolher contexto?** Não; o seletor é informativo/desabilitado e o contexto é automático para reduzir conflito.
12. **A UI aceita descrição de missão?** Não no contrato público atual; API schema não tem campo de descrição.
13. **Há feedback do usuário para treino?** Não; histórico é localStorage e não é ingerido no pipeline.
14. **O teste da API passou?** Não nesta auditoria; foi ignorado por FastAPI/Pydantic ausentes. Código e testes existem, mas não foram verificados por HTTP.
15. **O Docker foi validado agora?** Não; Docker/Compose não estavam disponíveis nesta sessão. Há evidência histórica de builds anteriores, mas não prova o snapshot atual.
16. **Qual licença tem ClassiCC?** Não resolvida no cartão, então os 76 candidatos estão quarantinados e não podem entrar no treino.
17. **O que os 228/73 flags indicam?** Alarmes de heurística de concordância, não 228/73 erros certos; exigem revisão humana.
18. **Por que as losses de Etapas 33 e 34 não escolhem candidato?** Dataset e splits diferem, e menor loss não mede coerência/aderência.
19. **Há modelo ativo no frontend diferente da API?** Não há código neural browser-side; a interface chama a API e exibe o motor que a API declara.
20. **O sistema é Big Data?** Tem cerca de 6,62 GB local e pipelines de texto, mas sem processamento distribuído/streaming e com amostras pequenas de algumas fontes; chamar de Big Data exige qualificação.

## 30. Checklist de conformidade

| Requisito | Estado | Evidência ou ação pendente |
|---|---|---|
| Problema, usuário, entradas, saída, métrica | Parcial | Problema/saída claros; qualidade narrativa não tem rubric humana nem métrica-alvo formal. |
| Cinco Vs | Parcial | Ver seção 7; separar volume bruto de efetivamente processado. |
| Batch/streaming justificado | Sim | Pipeline batch local para corpus estático; documentar explicitamente. |
| Origem dos dados | Parcial | Manifestos disponíveis; candidatos e alguns termos ainda sem procedência verificável. |
| Licenças | Parcial | ClassiCC não utilizado; revisar licença/atribuição dos demais derivados. |
| Pipeline/camadas RAW/PROCESSED/CURATED | Parcial | RAW/processed existem; CURATED formal e orquestração faltam. |
| Manifesto do dataset | Sim/Parcial | Manifesto original e vários manifests experimentais; não unificados em registry. |
| Validação de dados | Sim/Parcial | Schema, PII e dedup; sem revisão humana de todos os exemplos. |
| Treino/validação/teste separados | Parcial | Original split por família; pilotos separados; dataset2 template leakage e teste final ausente. |
| Prevenção de leakage | Parcial | Hash/família/answer-leak guard; circularidade sintética e overlap de moldes ainda são riscos. |
| Modelo próprio | Sim | MLP e Transformer autorais documentados. |
| Baseline | Parcial | Random/Uniform/oficial comparados; faltam baseline qualitativo pareado. |
| Arquitetura documentada | Sim | Presets e arquitetura V4 documentados. |
| Treino de pesos | Sim | Código/backprop/optimizer/relatórios e checkpoints. |
| Forward/loss/backward/optimizer demonstráveis | Sim | Citações em seção 13. |
| Curvas train/validation | Parcial | Históricos existem, mas não há curvas comparáveis com critério de qualidade. |
| Três experimentos comparáveis | Parcial | Muitos runs, protocolos heterogêneos e validation não idênticas. |
| Métricas adequadas | Parcial | Formato/diversidade e loss; faltam avaliação humana e causal independente. |
| Teste reservado realizado | Não comprovado | Não há avaliação final do V4-A escolhido; não reivindicar resultado. |
| Análise de erros | Sim/Parcial | Erros qualitativos reais registrados; nenhuma revisão cega padronizada. |
| Checkpoint disponível | Sim | Checkpoint V2 versionado; pesos V4 experimentais locais. |
| Inferência real | Sim/Parcial | API ativa em código é inferência real de Planner V2; API indisponível nesta execução. |
| MLflow | Não | Configurar tracking e registrar 3 runs antes de declarar. |
| DVC | Não | Versionar datasets/artefatos com remote e manifests. |
| Git organizado | Parcial | Histórico existe; muitos artefatos e dados foram versionados; revisar antes de release. |
| README | Sim/Parcial | README atualizado e etapas resumidas; sincronizar branch e validar clean clone. |
| Dependências documentadas | Sim | `requirements.txt`, mas teste local está sem API deps. |
| Backend/API funcionando | Implementado, não verificado | Instalar dependências e rodar TestClient/HTTP no Docker. |
| Frontend integrado | Implementado, não verificado visualmente | Chama API; fazer browser QA da versão atual. |
| Testes automatizados | Sim/Parcial | 179 passaram; suíte API ignorada. |
| Health check | Implementado, não verificado agora | Rota e checks compose existem. |
| Docker | Configurado, não verificado agora | Build/health/generate/offline precisam ser executados. |
| Limitações/risco documentados | Sim | Relatórios Etapas 28–35. |
| Apresentação preparada | Parcial | Roteiro sugerido na seção 28; falta demo validada atual. |
| Integrantes preparados | Não verificável | Requer confirmação individual e ensaio de defesa. |

## 31. Conclusão técnica — 20 respostas obrigatórias

1. **O QuestForgeAI possui IA própria?** Sim: MLP e Transformer MiniGPT autorais, com código e treino próprios; o motor textual de produção é majoritariamente simbólico.
2. **A arquitetura é adequada?** O MLP é adequado para selecionar intenção; V4-A é uma arquitetura plausível para texto, mas dados e qualidade atuais não sustentam seu uso como realizador principal.
3. **Os datasets têm qualidade suficiente?** O conjunto original dá suporte ao MVP de regras/intent, mas é pequeno e não cobre perfeitamente o escopo. Candidatos sem procedência e com flags não são corpus aprovado para produção.
4. **Treinamento é tecnicamente correto?** O pipeline implementa mecanismos corretos de treino/validação/checkpoint; isso não significa que a avaliação/seleção dos candidatos seja suficiente.
5. **Há evidência de aprendizado?** Sim, redução de loss, atualização de pesos, checkpoints e mudanças de saída. Não há evidência equivalente de qualidade/generalização do V4-A.
6. **Gera missões coerentes e inéditas?** O motor oficial às vezes gera missões utilizáveis, mas repete e usa fórmulas; o Transformer experimental não atingiu coerência consistentemente.
7. **Resultados confiáveis?** Resultados de execução e schema são reproduzíveis quando protocolo/seed estão definidos; métricas de qualidade narrativa e comparações entre protocolos não bastam para conclusões gerais.
8. **Há risco de memorização/leakage?** Sim, especialmente templates de dataset2, validação de uma família no 1000 e pares sintéticos do próprio gerador. O split original por família é um controle positivo.
9. **Atende Big Data?** Parcialmente em volume local/variedade, não em processamento distribuído, streaming ou escala operacional; qualifier a afirmação.
10. **Atende Engenharia de Dados?** Parcialmente: há ingestão, limpeza, validação, manifests, tokens e splits; falta curated, orquestração e versionamento especializado.
11. **Atende MLOps?** Parcialmente: Git, Docker e testes existem; MLflow e DVC estão ausentes, CI/monitoramento não comprovados.
12. **A aplicação utiliza modelo treinado?** Sim, usa Planner V2 treinado para intenção. O texto não vem do Transformer V4-A.
13. **Pontos fortes?** Código próprio, documentação de etapas, arquitetura modular, split familiar original, treino/checkpoints, modo offline, validação em camadas e transparência de não promoção.
14. **Pontos fracos?** Repetição, texto formulaico, qualidade V4-A reprovada, dados candidatos sem procedência, métricas lexicais, ausência de human eval, DVC/MLflow e validação da API/Docker atual.
15. **O que pode perder nota?** Alegar Big Data sem qualificar; afirmar que Transformer gera produção; usar teste como se validado; alegar MLflow/DVC; confundir loss com qualidade; não explicar origem/licenças.
16. **Nota técnica estimada?** 4,20/7,00 (faixa aproximada ±0,5); não é nota oficial.
17. **Está pronto para apresentação?** Parcialmente; documentação ajuda, mas a demonstração do snapshot e limites precisa ser preparada e validada no computador da banca.
18. **O que precisa corrigir obrigatoriamente?** Transparência sobre motor textual, licença/procedência dos dados, roteiro demonstrável e respostas precisas sobre teste, MLflow/DVC e qualidade.
19. **Ordem de implementação?** (1) transparência/escopo; (2) corpus revisado e licenciado; (3) teste cego/rubric humana; (4) baselines pareados; (5) MLOps; (6) só depois decidir integração V4-A.
20. **O que falta para nota máxima?** Provar cinco Vs e pipeline com evidências; dados licenciados/revisados; baseline superior; Transformer de qualidade com teste cego; MLflow/DVC; API/Docker/instalação limpa demonstrados; análise de erros e defesa individual preparada.

## 32. Verificações executadas e comandos para a próxima auditoria

| Verificação | Resultado |
|---|---|
| `python -m unittest discover -s backend/tests -p 'test_*.py' -v` | 180 executados; 179 aprovados; 1 ignorado (API por FastAPI/Pydantic ausentes); 0 falhas. |
| `node --check frontend/assets/app.js` | Exit code 0. |
| `python -m pytest --version` | Não executável: pytest ausente. |
| API HTTP local | Não executada; Python não possui FastAPI/Pydantic e porta local não confirmou serviço nesta sessão. |
| Docker Compose | Não executado; CLI Docker indisponível nesta sessão. |
| Repositório | `git status` limpo; branch local `main` um commit atrás de `origin/main`; diferença remota observada somente uma linha no README. |

Para reproduzir em ambiente com Docker Desktop, a partir da raiz do repositório:

```powershell
docker compose up --build -d
docker compose ps
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/api/v1/model/info
docker compose down
```

Para validar API em ambiente com dependências instaladas:

```powershell
python -m pip install -r requirements.txt
python -m unittest backend.tests.test_api -v
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

## 33. Parecer final

QuestForgeAI **tem IA própria** e demonstra partes importantes do ciclo de desenvolvimento. O sistema em produção, entretanto, é um híbrido cujo texto é composto simbolicamente; os Transformer V4-A treinados falharam nas avaliações de coerência e não foram integrados. A documentação deve preservar essa distinção, pois ela é central para a defesa acadêmica.

O melhor resultado técnico não é a maior contagem de textos distintos, mas a transparência em manter candidatos reprovados fora da produção. Antes de afirmar qualidade de geração, o projeto precisa de referência autoral licenciada, avaliação humana cega e teste independente. Para a apresentação atual, descreva-o como um MVP neuro-simbólico offline, com Transformer autoral experimental e não aprovado como realizador textual. Não declare MLflow, DVC, teste final, API atual ou Docker atual como validados sem executar as verificações pendentes.
