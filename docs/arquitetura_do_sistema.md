# Arquitetura do sistema - QuestForge

## Estado integrado após a Etapa 35

A API/Docker continuam usando o `QuestForgeHybrid` no modo oficial: planejador neural V2 (3.850 parâmetros) para intenção, conhecimento e causalidade simbólicos, e realizador textual simbólico. O Transformer V4-A (15.970.048 parâmetros) permanece em experimentos offline, pois os checkpoints avaliados não satisfizeram coerência e aderência. A API não carrega o V4-A. O modo combinatório permanece experimental. Detalhes e limites de validação: [relatório da Etapa 35](ETAPA_35_CONSOLIDACAO_FINAL.md).

## Atualização V5.6 (01/12/2026)

O gerador anterior segue sendo o padrão. O MiniGPT V5 (6.975.488 parâmetros, tokenizer BPE autoral congelado de 8.192 IDs) agora pode realizar texto de missão somente pelo endpoint experimental `/api/v1/missions/generate/transformer-v5-experimental` e pela opção explícita no frontend. O serviço carrega o checkpoint supervisionado congelado, decodifica os campos e retorna erros de validação sem substituir a saída por prosa simbólica. A verificação de reprodutibilidade com seed manual passou. Como 0/14 saídas do teste interno passaram os verificadores automáticos e a amostra apresentou texto incoerente, o V5 não foi promovido. Evidências e limites: [relatório V5.6](V5.6_FINE_TUNING_MISSOES.md).

## Organização das pastas

| Caminho | Responsabilidade planejada / atual |
|---|---|
| `backend/model/` | Componentes relacionados à definição da arquitetura Transformer / MiniGPT. |
| `backend/training/` | Componentes de tokenização (`tokenizer.py`, `test_tokenizer.py`) e rotinas de treino. |
| `backend/generation/` | Componentes relacionados à geração de missões com o modelo e decodificação. |
| `frontend/css/` | Folhas de estilo da interface web. |
| `frontend/js/` | Lógica de interação no navegador e comunicação com o backend. |
| `frontend/assets/` | Recursos estáticos da interface, como imagens. |
| `dataset/` | Armazena o corpus de missões (`dataset/quests.txt` com 150 missões e 47.311 caracteres). |
| `checkpoints/` | Local reservado para pesos salvos e checkpoints durante o treinamento. |
| `docs/etapas/` | Materiais de apoio organizados por etapa. |
| `docs/imagens/` | Capturas de tela e imagens da documentação. |
| `docs/resultados/` | Materiais e saídas de resultados documentados. |

## Responsabilidade dos módulos

Os diretórios do backend separam modelo, treinamento e geração. O módulo `backend/training/tokenizer.py` fornece as abstrações necessárias para transformar texto em representações numéricas discretas e vice-versa. O frontend concentra a apresentação e a interação com o usuário. O Flask será a camada para receber solicitações do frontend e encaminhá-las à lógica de geração.

## O papel do tokenizador no fluxo do MiniGPT

O modelo MiniGPT é uma rede neural autorregressiva profunda baseada na arquitetura Transformer (Decoder-only). Redes neurais operam exclusivamente sobre tensores numéricos contínuos (operações matriciais e produtos escalares em ponto flutuante), sendo incapazes de processar cadeias de texto em sua forma pura de caracteres legíveis.

O tokenizador atua como a interface essencial de tradução bidirecional entre o texto legível por humanos e o espaço numérico discreto do modelo.

### 1. Nível de tokenização adotado: Caracteres (Character-level)

Diferente de modelos de linguagem de fronteira que utilizam tokenização por subpalavras (como BPE, WordPiece ou SentencePiece com dezenas de milhares de tokens), o QuestForge implementa um **tokenizador por caracteres construído do zero**, seguindo a metodologia clássica de construção de modelos autorregressivos (MiniGPT):
- **Tamanho compacto do vocabulário:** Apenas 64 tokens únicos (`vocab_size = 64`), cobrindo o alfabeto latino, números, caracteres de controle do formato de prompt (`[`, `]`), formatação (`
`, espaços, pontuação) e acentuação gráfica da língua portuguesa (`à`, `á`, `â`, `ã`, `ç`, `é`, `ê`, `í`, `ó`, `ô`, `õ`, `ú`).
- **Livre de OOV (Out-Of-Vocabulary):** Qualquer sequência construída com os caracteres presentes no vocabulário pode ser codificada e decodificada com precisão exata, sem risco de tokens desconhecidos (`<UNK>`).
- **Eficiência didática e de hardware:** O vocabulário de 64 tokens reduz substancialmente o tamanho das matrizes de projeção linear de saída e a memória de cálculo do Softmax, garantindo total adequação à VRAM disponível na GPU (NVIDIA GeForce GTX 1650 de 4 GB).

### 2. Fluxo bidirecional de dados no sistema

```mermaid
flowchart LR
    subgraph Entrada ["Fluxo de Entrada (Encode)"]
        A["Texto Bruto (Prompt / Dataset)"] --> B["Tokenizador por Caracteres"]
        B --> C["Tabela stoi (char -> int)"]
        C --> D["Sequência de IDs Numéricos"]
        D --> E["Tensor PyTorch (torch.long)"]
    end
    
    subgraph MiniGPT ["MiniGPT (Transformer Decoder)"]
        E --> F["Token & Positional Embeddings"]
        F --> G["Blocos Transformer (Masked Self-Attention)"]
        G --> H["Camada Linear (Logits: 64 classes)"]
        H --> I["Softmax / Amostragem de Token"]
    end

    subgraph Saida ["Fluxo de Saída (Decode)"]
        I --> J["Novo ID Numérico Previsto"]
        J --> K["Tabela itos (int -> char)"]
        K --> L["Função decode()"]
        L --> M["Texto Reconstruído da Missão"]
    end
```

### 3. Detalhamento operacional das etapas

1. **Codificação na Entrada (`encode`):**
   - O texto de entrada (durante o treino ou a partir do prompt de entrada: ex. `[TEMA] Fantasia
[DIFICULDADE] Facil...`) é decomposto caractere por caractere.
   - Cada caractere $c$ é consultado no dicionário `stoi` (*string to integer*), obtendo seu respectivo índice inteiro $i \in [0, 63]$.
   - A lista de índices é convertida em tensores do PyTorch (`torch.tensor(..., dtype=torch.long)`).
   - O MiniGPT utiliza esses índices para consultar a tabela de `Token Embedding` (`nn.Embedding(vocab_size, n_embd)`), somando as informações de posição (`Positional Embedding`).

2. **Processamento Autorregressivo no Transformer:**
   - As camadas de autoatenção mascarada (*Masked Multi-Head Self-Attention*) calculam dependências contextuais entre os caracteres precedentes sem permitir visualização de posições futuras.
   - A projeção linear de saída mapeia o estado oculto final para 64 logits, correspondentes às probabilidades de cada um dos 64 caracteres do vocabulário ser o próximo elemento da sequência.

3. **Decodificação na Saída (`decode`):**
   - A cada iteração autorregressiva, o índice inteiro gerado (via amostragem com temperatura ou escolha gulosa) é mapeado de volta ao seu caractere correspondente por meio da tabela `itos` (*integer to string*).
   - A função `decode()` concatena os caracteres recebidos para reconstruir a missão textual gerada, que é então repassada pelo backend Flask para a interface visual do usuário.

## Comunicação entre backend e frontend

O navegador envia as preferências selecionadas pelo usuário (Tema, Dificuldade, Tipo) ao backend por requisições HTTP servidas pelo Flask. O backend formata o prompt de entrada estruturado, executa o `encode()` para transformá-lo em tensores, invoca o MiniGPT, decodifica a resposta com `decode()` e retorna a missão textual formatada para exibição no frontend.

## Tokenização byte-BPE e checkpoints da Etapa 11.4

A interface antiga por caracteres continua disponível para checkpoints legados. A versão nova usa `questforge-byte-bpe-v1`, bytes UTF-8 como fallback, IDs estáveis para os nove marcadores estruturais e merges serializados dentro do checkpoint. `load_generator()` detecta a versão, reconstrói o tokenizador e chama `model.eval()`; a inferência não carrega o corpus de literatura nem o dataset. Bytes inválidos amostrados são exibidos como U+FFFD para deixar a falha visível. A janela de contexto limita cada forward à cauda de até 256 tokens, e `[FIM]` interrompe a geração.

O MiniGPT BPE usa 6 camadas, dimensão256, 8 cabeças, contexto256, vocabulário4096 e embeddings tied. Pré-treinamento e especialização têm diretórios de checkpoint separados; o fluxo de especialização inicializa pelos pesos literários e mascara a loss do prefixo fornecido até `[TITULO]`. Confira as limitações linguísticas no contexto e na revisão qualitativa antes de usar na interface.


## V3 neuro-simbólico — etapa experimental

`backend/hybrid/` é uma rota paralela aos dois MiniGPTs. O interpretador identifica eixos lexicais (tecnologia, urbano, histórico, sobrenatural, isolamento, conflito social e risco ambiental), preserva rótulos livres e sinaliza vocabulário desconhecido. Um MLP autoral classifica intenção entre dez famílias; máscaras pelo tipo restringem candidatos e tipos compostos recebem duas ações. Regras simbólicas vinculam intenção, obstáculo, condição de sucesso e recompensa; um realizador parametrizado em português usa o mesmo plano.

A rede escolhe intenção condicionada. Quadros linguísticos, máscaras, compatibilidade formal e estrutura vêm das regras. Não há geração neural de prosa. A base declara sua versão e origem em `backend/hybrid/knowledge_base.py` e é exportada nos artifacts. Inferência offline sem carregar dataset/corpus. Limites e prontidão estão em `docs/etapa_12_resultados.md`.
# Conhecimento relacional da Etapa 12.1

`backend/hybrid/world_knowledge.json` é uma fonte de dados local separada do código. Cada perfil agrega aliases a entidades por papel (personagens), lugar, objeto, evento e risco. `world_knowledge.py` normaliza texto, combina perfis e expõe candidatos contextuais; `context_interpreter.py` acrescenta domínios/conceitos detectados; `generator.py` usa entidades relacionadas para determinar alvo e conflito. O checkpoint v2 seleciona intenção como antes. Adicionar um perfil não requer mudar o fluxo principal. Perfis e conceitos são autorais; fontes externas não estão misturadas com eles.


Etapa 12.2: `world_knowledge.contextual_plan_values` seleciona uma linha evento-risco e deriva o alvo do risco. `generator` cria e valida `CausalPlan`; `realization.realize` recebe esse plano e nao escolhe novos fatos. Validacao semantica permanece formal/parcial; a taxa de duplicacao observada requer trabalho.

## Etapa 12.3 - representação semântica e realização textual

A realização passou a construir alvos nominais concretos, objetivos e condições de sucesso por intenção, títulos curtos e recompensas concedidas somente após a conclusão. O plano causal agora registra estado da entidade, evento, local, causa, ação, alvo da ação, finalidade e condição que libera a recompensa. A seleção de intenção tem alternativas compatíveis para os tipos Proteção e Reparo; descrições personalizadas podem fornecer a entidade-alvo quando ela é identificável.

A comparação foi repetida com 100 solicitações e os mesmos prompts/seeds da Etapa 12.2, usando checkpoints/hybrid/narrative_planner_best_v2.pt. Resultado: 100 atendidas, 0 rejeitadas; 100/100 estruturalmente completas com [FIM]; 100/100 aceitas pelo validador causal; 74 missões distintas e 52 títulos distintos, acima das 51 e 44 anteriores. A heurística de frases regressivas sinalizou 0 saídas e os 100 textos preservaram caracteres acentuados.

A avaliação humana de dez exemplos foi separada das contagens automatizadas. Os exemplos agora vinculam melhor a ação ao problema, mas ainda apresentam fórmulas reutilizadas para obstáculos e recompensas, e alguns objetivos de localização podem ser redundantes quando a entidade já é conhecida. Ver artifacts/etapa_12_3_2026-11-27/.

A suíte completa passou: 91 testes. Os testes da suíte incluem rotinas pequenas de treino sintético em diretórios temporários; nenhum treinamento definitivo foi executado e nenhum checkpoint ou dataset original foi alterado. O conjunto de teste reservado não foi utilizado.

## Etapa 14 — API local do QuestForgeAI (28/11/2026)

Foi criada uma API HTTP local em `backend/api/`, reutilizando o gerador híbrido v2 e o checkpoint oficial já empacotado. A aplicação carrega o checkpoint e a base simbólica no início do processo, usa CPU, mantém o planejador em `eval()` e executa inferência sob `torch.inference_mode()` com sincronização para chamadas concorrentes. Endpoints: `GET /health`, `GET /api/v1/model/info`, `POST /api/v1/missions/generate` e `GET /openapi.json`. O Swagger UI foi desativado para evitar dependência de CDN; o contrato OpenAPI permanece local.

O Compose mantém o serviço CLI no perfil `cli` com rede `none`, acrescenta `questforge-api` apenas na rede Docker interna e publica o gateway em `127.0.0.1:8000`. O gateway só pode abrir conexões de saída para o backend interno e roda como UID 10001 depois de configurar o firewall. Testes de conexão externa foram bloqueados no backend e no gateway. O JSON do gateway declara UTF-8 para evitar que clientes PowerShell legados interpretem acentos pela página de código do Windows.

Validação em Docker Desktop/WSL: imagem `questforgeai:etapa13`, ID `sha256:70a78b820eba7b5d47134c8fbf8424da6b7aadd2e73534a8c6c2b444f5e5229b`, 315.772.070 bytes. Runtime: Python 3.12.12, PyTorch 2.14.1+cpu, NumPy 2.2.6, FastAPI 0.165.0, Pydantic 2.14.4, Uvicorn 0.55.0; 3.850 parâmetros, checkpoint v2 em CPU. Foram atendidos cinco pedidos HTTP (Fantasia, Festas, Terror psicológico, Cyberpunk e universo submarino personalizado); todos retornaram oito campos e passaram a validação estrutural/causal declarada pela API. Suíte local: 92 testes executados, 91 passaram e um teste da API foi ignorado por depender das bibliotecas disponíveis somente na imagem. Dentro da imagem, os seis testes da API passaram. As cinco respostas HTTP brutas estão em `artifacts/etapa_14_2026-11-28/http_requests.json`.

Os testes confirmam integração, serialização e isolamento, mas não certificam qualidade semântica. A inspeção dos exemplos ainda mostra fórmulas repetidas e casos em que o tema pedido não se reflete claramente no evento ou alvo. A API é uma interface local experimental, e as missões precisam de revisão antes de uso como conteúdo final. Nenhum treinamento definitivo foi executado, e nenhum checkpoint/dataset foi alterado. A suíte geral inclui pequenos testes sintéticos de treino em diretórios temporários; não foram usados para atualizar pesos do modelo do projeto. Nenhum commit ou push foi realizado.

## Etapa 15 — Interface local do QuestForgeAI (28/11/2026)

Foi criada uma interface responsiva em HTML, CSS e JavaScript sem framework ou dependências de frontend. A escolha evita uma cadeia de instalação/build para uma aplicação pequena e mantém os arquivos servidos localmente, sem CDN, fontes remotas ou telemetria. O gateway da Etapa 14 entrega `/` e os três arquivos estáticos permitidos, além de encaminhar `/health`, `/api/v1/model/info`, `/api/v1/missions/generate` e `/openapi.json` ao backend. Navegador e API compartilham `http://localhost:8000`.

O frontend implementa gerador com campos livres e limites da API, descrição/universo/restrições, lote de até cinco, seed de 63 bits, estado real de saúde, informações do modelo, resultados, cópia, exportação TXT/JSON, repetição com seed e nova variação, além de histórico local limitado a 50 entradas com pesquisa, filtro, reabertura e exclusão. A CSP permite somente ativos e conexões da própria origem. A imagem `questforgeai:etapa15` tem 315.788.630 bytes e mantém o checkpoint v2 SHA-256 `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`.

Validação: build/Compose concluídos; sete solicitações HTTP reais (Fantasia medieval, Cyberpunk, Terror psicológico, Futebol, organização de festivais, civilização submarina e universo personalizado) foram atendidas e retornaram os oito campos. Lote de cinco retornou cinco seeds sequenciais; repetir prompt/seed reproduziu a resposta; entrada inválida retornou HTTP 422. Suíte do projeto: 92 testes executados, 91 aprovados e um teste da API ignorado no host; os seis testes da API passaram na imagem. CLI anterior executada com sucesso no perfil `cli` e rede `none`. Os testes de saída externa foram bloqueados no backend e no gateway. Saídas e metadados estão em `artifacts/etapa_15_2026-11-28/`.

Chrome confirmou visualmente o indicador real, formulário, geração de duas missões, histórico local, filtro, reabertura e página Sobre com 3.850 parâmetros e CPU. A inspeção também confirma que a narrativa continua experimental: os validadores formais não medem qualidade; exemplos podem conter alvos ou linguagem genéricos. Nenhum treinamento definitivo, alteração de checkpoint/dataset, commit ou push ocorreu. Os testes unitários gerais incluem pequenos treinos sintéticos em diretórios temporários.

## Etapa 15.1 — fluxo semântico contextual

A geração v2 continua neuro-simbólica e offline. O request preserva os valores atuais do formulário; o interpretador seleciona perfil a partir do universo explícito ou tema, e o parser da descrição fornece âncoras para evento/alvo. Um plano semântico associa intenção, contexto, objetivo, obstáculo, sucesso e recompensa; o realizador textual não escolhe novas entidades. A validação semântica local complementa (não substitui) validação estrutural e causal. O RNG é local por chamada, e lotes excluem quadros já usados enquanto existem alternativas. O checkpoint v2 permanece imutável. Dados, métricas e limitações da comparação estão em docs/ETAPA_15_1_COERENCIA_E_DIVERSIDADE.md.

## Arquitetura de inferencia final (Etapas 23 e 24)

Em producao, o checkpoint v2 e um planejador MLP de 3.850 parametros que seleciona probabilisticamente uma intencao entre as permitidas pelo tipo. Interpretador e base de conhecimento local fornecem conceitos; planejador semantico/causal combina fatos; validadores verificam formato e vinculos; realizador simbolico escreve os campos. Nao e um gerador neural de prosa. MiniGPT V3/V4 e Byte-BPE sao componentes experimentais e nao participam da inferencia v2. A API FastAPI e frontend estatico local compartilham o gerador, sem chamadas externas. Detalhes, limites e resultados: [Etapas 23 e 24](ETAPA_23_24_ENTREGA_FINAL.md).

## Decisão de produção — Etapa 28

O planejador combinatório não passou no gate qualitativo e não é o modo padrão. API e CLI seguem instanciando `QuestForgeHybrid` com `composition_mode="official"`; o modo combinatório permanece disponível apenas como candidato experimental no gerador Python. O frontend e o contrato HTTP não mudaram. A revisão encontrou erros de concordância, conexão causal insuficiente com o evento e uso inconsistente da dificuldade, embora os validadores automáticos aprovassem as respostas. O checkpoint v2 permanece a referência oficial e a Aurora continua fora da produção. Evidências: [Etapa 28](ETAPA_28_VALIDACAO_PROMOCAO.md).

## Planejamento combinatório experimental — Etapa 28.1

`QuestForgeHybrid` continua com `composition_mode="official"` por padrão. O modo `combinatorial` é opt-in e usa o mesmo planejador neural para inferir intenção; um fluxo determinístico derivado de seed/contexto/intenção/dificuldade escolhe estratégias, requisitos operacionais e alternativas de obstáculos/recompensas. A camada simbólica verifica compatibilidade tipada, entidades-fonte, interferência e dependências da rota causal. O realizador imprime etapas, recursos e risco do nível selecionado. O snapshot da Etapa 27 e o avaliador pareado estão em `experiments/baselines/` e `experiments/evaluate_stage28_1_comparison.py`. O candidato não é padrão em API, CLI ou interface e não incorpora Aurora. Relatório: [Etapa 28.1](ETAPA_28_1_QUALIDADE_COMBINATORIA.md).
