# Arquitetura do sistema - QuestForge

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
