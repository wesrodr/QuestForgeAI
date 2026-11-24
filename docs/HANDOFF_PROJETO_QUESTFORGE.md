# QuestForge — Documento de Transição e Guia de Continuidade (Handoff)

> **Documento de Continuidade Operacional e Arquitetura**  
> **Data de Emissão:** 24/11/2026  
> **Projeto:** QuestForgeAI (IA Generativa de Missões para Jogos de RPG)  
> **Finalidade:** Servir de ponto único de verdade para que o usuário e a nova instância do Antigravity retomem o desenvolvimento imediatamente, sem perda de contexto técnico, histórico ou de diretrizes.

---

## 1. Visão Geral do Projeto e Contexto Acadêmico

* **Nome do Projeto:** QuestForge (QuestForgeAI)
* **Objetivo Acadêmico:** Desenvolver, documentar e validar uma Inteligência Artificial Generativa baseada na arquitetura **MiniGPT** (Transformer *Decoder-only* implementado do zero em PyTorch), especializada na geração procedural de missões completas para jogos digitais e RPGs.
* **Paradigma de Modelagem:** Modelo de linguagem autorregressivo em nível de caracteres (*character-level language model*), condicionado por tags estruturadas de entrada.
* **Prazo Final da Entrega:** **04/12/2026**
* **Ambiente Computacional e Hardware:**
  * **Sistema Operacional:** Windows
  * **Python:** 3.15.2 (executado via ambiente virtual `.venv`)
  * **PyTorch:** 2.14.1 com suporte a **CUDA 13.0**
  * **GPU Dedicada:** NVIDIA GeForce GTX 1650 (4 GB de VRAM)
  * **Restrições de Memória:** O tamanho do modelo (camadas, cabeças de atenção e dimensão de embedding) e o batch size devem ser estritamente dimensionados para caber nos 4 GB de VRAM sem transbordamento.

---

## 2. Estrutura Atual de Pastas e Arquivos

O projeto está organizado na seguinte estrutura limpa e versionada em Git:

```text
QuestForgeAI/
├── backend/
│   ├── __init__.py                     # Inicializador do pacote backend
│   ├── model/                          # [A IMPLEMENTAR] Definição da arquitetura Transformer / MiniGPT
│   ├── training/
│   │   ├── __init__.py                 # Inicializador do submódulo de treino
│   │   ├── tokenizer.py                # Tokenizador por caracteres (stoi, itos, encode, decode, vocab_size=64)
│   │   └── test_tokenizer.py           # Bateria de 9 testes unitários do tokenizador
│   └── generation/                     # [A IMPLEMENTAR] Lógica de amostragem (temperature, top-k) e geração
├── frontend/                           # [A IMPLEMENTAR] Interface web para o jogador
│   ├── css/
│   ├── js/
│   └── assets/
├── dataset/
│   └── quests.txt                      # Corpus canônico: 150 missões estruturadas em UTF-8 (47.311 caracteres)
├── checkpoints/                        # Diretório reservado para pesos salvos do modelo (.pt / .pth)
├── docs/
│   ├── 01 - planejamento.md            # Escopo original e cronograma macro
│   ├── 02 - fundamentacao_teorica.md   # Fundamentação teórica de Redes Neurais e Transformers
│   ├── 03 - diario_de_desenvolvimento.md # Diário de bordo detalhado com o histórico das etapas
│   ├── 04 - arquitetura_do_sistema.md  # Arquitetura e papel do tokenizador no fluxo do MiniGPT
│   ├── 05 - testes_e_resultados.md     # Registro oficial dos testes de software executados
│   ├── 06 - referencias.md             # Referências bibliográficas acadêmicas
│   ├── diario_de_desenvolvimento.md    # Cópia de conveniência sincronizada
│   ├── arquitetura_do_sistema.md       # Cópia de conveniência sincronizada
│   └── HANDOFF_PROJETO_QUESTFORGE.md   # [ESTE ARQUIVO] Guia mestre de continuidade
├── .gitignore                          # Configurado para ignorar .venv/, __pycache__/, checkpoints pesados
├── requirements.txt                    # Dependências do projeto
└── README.md                           # Visão geral pública do repositório
```

---

## 3. Tudo o que Foi Criado e Validado até o Momento

### 3.1 O Dataset Canônico (`dataset/quests.txt`)
* **Volume:** 150 missões originais em Língua Portuguesa (47.311 caracteres, 6.777 palavras).
* **Consistência:** 100% dos blocos seguem rigorosamente o formato de 9 linhas estruturadas finalizadas por `[FIM]`, sem nenhuma missão incompleta ou corrompida.
* **Formato Canônico:**
  ```text
  [TEMA] <Fantasia | Ficção Científica | Medieval | Futurista>
  [DIFICULDADE] <Facil | Media | Dificil>
  [TIPO] <Combate | Exploracao | Investigacao | Sobrevivencia>
  [TITULO] <Título da Missão>
  [CONTEXTO] <Parágrafo narrativo de ambientação>
  [OBJETIVO] <Meta direta a ser alcançada>
  [OBSTACULO] <Desafio, perigo, inimigo ou complicação>
  [RECOMPENSA] <Item, recurso ou benefício obtido>
  [FIM]
  ```
* **Distribuição Estatística Perfeita:**
  * **Temas:** Fantasia (40), Ficção Científica (40), Medieval (35), Futurista (35).
  * **Dificuldades:** Fácil (52), Média (50), Difícil (48).
  * **Tipos:** Exploração (38), Combate (38), Investigação (38), Sobrevivência (36).

### 3.2 O Tokenizador por Caracteres (`backend/training/tokenizer.py`)
Implementado do zero seguindo a metodologia clássica de construção de MiniGPTs (Andrej Karpathy / literatura acadêmica da disciplina), **sem qualquer biblioteca externa** (como HuggingFace, BPE ou SentencePiece):
* **Vocabulário:** 64 caracteres únicos ordenados lexicograficamente (`vocab_size = 64`):
  `\n '-.ABCDEFGHIJLMNOPRSTUVX[]abcdefghijklmnopqrstuvxzàáâãçéêíóôõú`
* **Mapeamentos Bidirecionais:**
  * `stoi` (*string to integer*): Dicionário de busca $O(1)$ que mapeia caractere para inteiro $[0..63]$.
  * `itos` (*integer to string*): Dicionário inverso de busca $O(1)$ que mapeia inteiro para caractere.
* **Funções Centrais:**
  * `encode(text)`: Converte string em `List[int]`.
  * `decode(ids)`: Converte `List[int]` em string reconstruída.

### 3.3 Validação e Testes Unitários (`backend/training/test_tokenizer.py`)
Bateria de 9 testes unitários executada com 100% de aprovação:
1. Carregamento do dataset;
2. Contagem do total de caracteres (47.311);
3. Contagem de caracteres únicos (64);
4. Tamanho do vocabulário (`vocab_size = 64`);
5. Bijeção perfeita 1:1 entre `stoi` e `itos`;
6. Funcionamento de `encode()`;
7. Funcionamento de `decode()`;
8. Reversibilidade exata: `decode(encode(text)) == text` validado em amostras;
9. **Reversibilidade exata no corpus integral:** `decode(encode(dataset_completo)) == dataset_completo` para todos os 47.311 caracteres.

---

## 4. Auditoria de Dados Externos Realizada (Diagnóstico e Resultados)

Realizamos um diagnóstico profundo do dataset atual e uma auditoria de licenciamento das principais fontes abertas do mercado:

### 4.1 Diagnóstico do Dataset Atual
* **Pontos Fortes:** Sintaxe perfeita, formatação 100% homogênea, equilíbrio matemático de tags.
* **Gargalos Identificados:**
  * Baseado em **40 esqueletos frasais replicados** entre temas (mudando apenas termos pontuais de localidade).
  * Apenas **40 objetivos únicos**, **54 obstáculos únicos** e **38 recompensas únicas** para 150 missões.
  * **Ausência total de objetivos secundários** (0%).
  * **Quase ausência de personagens/NPCs com falas diretas** (apenas 12 menções indiretas a "guarda", "morador", sem diálogos).
  * Vocabulário léxico restrito a **649 palavras lematizadas**.

### 4.2 Status Legal e Técnico das Fontes Auditadas
1. **LIGHT-Quests / Meta AI (`facebookresearch/LIGHT`):**
   * **Conteúdo:** 7.486 missões anotadas em fantasia medieval com motivações em 3 níveis (*short, mid, long*) e 2.111 demonstrações humanas no conjunto WILD.
   * **Situação Legal:** Código sob MIT License. Dados criados por crowdworkers sob termos de pesquisa acadêmica da Meta. Aprovado para uso interno na disciplina sob finalidade educacional.
2. **Värtinen et al. — RPG Quest Dataset (`svartinen/gpt2-quest-descriptions`):**
   * **Conteúdo Real (Tabela I oficial):** 978 missões no total (Baldur's Gate: 100, BG II: 94, Oblivion: 215, Skyrim: 389, Torchlight II: 80, Minecraft: 100).
   * **Situação Legal:** 878 missões comerciais pertencem a estúdios comerciais (Bethesda, BioWare, Runic Games) e estão **DESCARTADAS por violação de copyright**. O subconjunto de **100 missões autorais de Minecraft** escritas pelos autores está **PENDENTE** (o paper cita CC BY 4.0, mas o repositório GitHub não possui arquivo `LICENSE`).
3. **Torchlight II (HMI Twente):** **DESCARTADO** (Copyright da Runic Games / Perfect World).
4. **World of Warcraft Quests (Kaggle):** **DESCARTADO** (Propriedade intelectual da Blizzard Entertainment extraída sem licença).

---

## 5. Como Vamos Trabalhar: Diretrizes e Regras Inegociáveis

Ao abrir a nova conta do Antigravity, as seguintes regras devem ser rigorosamente preservadas:

1. **Prioridade Absoluta ao Usuário:** Respeitar o direcionamento de cada comando sem antecipar implementações não solicitadas.
2. **Integridade do Código Existente:**
   * **NÃO altere `dataset/quests.txt`** sem solicitação explícita.
   * **NÃO quebre o tokenizador** (`backend/training/tokenizer.py`).
   * **NÃO instale pacotes aleatórios** no ambiente virtual sem validação de compatibilidade com PyTorch 2.14.1 e CUDA 13.0.
3. **Validação Antes de Concluir:**
   * Sempre execute a verificação unitária após qualquer edição em treinamento:
     ```powershell
     .venv\Scripts\python.exe backend/training/test_tokenizer.py
     ```
4. **Didática e Clareza Acadêmica:**
   * O usuário precisará apresentar e defender o código perante o professor da disciplina. Todo código novo deve ser implementado de forma limpa, comentado em português e acompanhado de explicações conceituais claras.
5. **Atualização da Documentação:**
   * A cada nova etapa concluída, atualizar formalmente os arquivos de documentação em `docs/` (`03 - diario_de_desenvolvimento.md`, `04 - arquitetura_do_sistema.md`, `05 - testes_e_resultados.md`).

---

## 6. Roteiro dos Próximos Passos (Roadmap de Execução)

```mermaid
flowchart TD
    A["Etapa Atual Concluída: Tokenização & Preparação dos Dados"] --> B["Etapa 4: Decisão sobre Expansão de Dados"]
    B --> C["Etapa 5: Arquitetura do MiniGPT (Transformer Decoder)"]
    C --> D["Etapa 6: Loop de Treinamento e Otimização"]
    D --> E["Etapa 7: Mecanismo de Geração e Amostragem"]
    E --> F["Etapa 8: Integração Backend (Flask) e Frontend Web"]
    F --> G["Etapa 9: Testes Finais, Métricas e Apresentação (Até 04/12)"]
```

### Detalhamento das Próximas Etapas:

### Etapa 4: Decisão e Ingestão de Dados (Se aplicável)
* Decidir se o modelo baseline será treinado inicialmente com as 150 missões puras do dataset próprio para validar a convergência da rede, ou se integraremos previamente uma amostra curada de 100 a 150 missões do LIGHT traduzidas para português.

### Etapa 5: Implementação da Arquitetura MiniGPT (`backend/model/`)
Construir em PyTorch puro (sem HuggingFace Transformers) os blocos constitutivos da rede:
1. `TokenEmbedding(vocab_size, n_embd)`: Mapeamento de IDs inteiros para vetores densos.
2. `PositionalEmbedding(block_size, n_embd)`: Codificação posicional aprendida.
3. `MultiHeadAttention(n_embd, n_head, block_size, dropout)`:
   * Projeção linear de Query, Key e Value ($Q, K, V$).
   * Atenção de produto escalar escalonado com **máscara causal autorregressiva** (triangular inferior, impedindo o modelo de "olhar para o futuro").
   * Softmax e projeção de saída.
4. `FeedForward(n_embd, dropout)`: Perceptron multicamadas com ativação GeLU ou ReLU.
5. `TransformerBlock(n_embd, n_head)`: Bloco com conexões residuais (*skip connections*) e normalização de camada (*LayerNorm* pré ou pós-atenção).
6. `MiniGPT(vocab_size, block_size, n_embd, n_layer, n_head)`: Classe do modelo integrando os blocos e projetando para o classificador linear final com 64 logits.

### Etapa 6: Pipeline de Treinamento (`backend/training/train.py`)
1. Implementação do `DataLoader` de caracteres com geração de lotes (`get_batch` com pares $x$ e $y$ deslocados por 1 posição).
2. Divisão de treino e validação (90% treino / 10% validação).
3. Função de perda `nn.CrossEntropyLoss()` e otimizador `torch.optim.AdamW`.
4. Monitoramento da curva de perda (*loss*) e medição de uso de memória na GPU GTX 1650.
5. Salvamento de checkpoints periódicos em `checkpoints/`.

### Etapa 7: Geração de Missões (`backend/generation/generator.py`)
1. Implementação da rotina autorregressiva `generate(prompt_tokens, max_new_tokens, temperature, top_k)`.
2. Condicionamento da IA através de prompts estruturados (ex: `[TEMA] Fantasia\n[DIFICULDADE] Facil\n[TIPO] Combate\n`).
3. Decodificação caractere a caractere até encontrar o token `[FIM]`.

### Etapa 8: Backend Flask e Frontend Visual
1. Servidor Flask com rotas HTTP (ex.: `POST /api/generate-quest`).
2. Interface web (HTML/CSS/JavaScript) com caixas de seleção interativas para Tema, Dificuldade e Tipo.
3. Exibição formatada e estilizada da missão gerada.

---

## 7. Instrução de Prompt para a Nova Conta do Antigravity

Quando você abrir o projeto QuestForgeAI na sua nova conta do Antigravity, **basta colar o comando abaixo** para que o assistente retome o trabalho instantaneamente e com precisão total:

```text
Olá! Estou continuando o desenvolvimento do projeto QuestForgeAI.
Por favor, leia atentamente o arquivo de transição em "docs/HANDOFF_PROJETO_QUESTFORGE.md".
Ele contém todo o histórico do projeto, a estrutura de pastas, o que foi implementado (dataset de 150 missões e tokenizador de 64 caracteres validado) e as regras que devemos seguir.
Confirme que compreendeu o contexto e me informe em qual etapa estamos prontos para trabalhar agora.
```

---
*Fim do Documento de Handoff — QuestForgeAI (2026)*
