# 03 — Diário de desenvolvimento

Este documento acompanhará o projeto. Preencher cada seção somente quando houver atividades executadas e registrar resultados observados, sem antecipar conclusões.

## Etapa 1 — Organização inicial e planejamento

- **Data:**
- **Objetivo:**
- **O que foi realizado:**
- **Comandos utilizados:**
- **Arquivos criados ou modificados:**
- **Explicação técnica:**
- **Problemas encontrados:**
- **Soluções aplicadas:**
- **Resultados obtidos:**
- **Capturas de tela relacionadas:**

## Etapa 2 — Preparação e verificação do ambiente

- **Data:**
- **Objetivo:**
- **O que foi realizado:**
- **Comandos utilizados:**
- **Arquivos criados ou modificados:**
- **Explicação técnica:**
- **Problemas encontrados:**
- **Soluções aplicadas:**
- **Resultados obtidos:**
- **Capturas de tela relacionadas:**

## Etapa 3 — Tokenização e preparação dos dados

- **Data:** 20/11/2026.
- **Objetivo:** Implementar e validar a tokenização em nível de caracteres para o dataset `dataset/quests.txt`, estabelecendo o vocabulário, os dicionários de mapeamento bidirecional (`stoi` e `itos`) e as funções de codificação (`encode`) e decodificação (`decode`) necessárias para o modelo MiniGPT, sem recorrer a bibliotecas externas.
- **Conceito de tokenização por caracteres:** A tokenização por caracteres fragmenta o fluxo textual em seus elementos atômicos mínimos (caracteres individuais), em oposição a métodos de subpalavras (BPE, SentencePiece, WordPiece) ou palavras completas. Cada caractere distinto do corpus torna-se um token único no vocabulário discreto. Essa abordagem é ideal para o aprendizado didático da arquitetura MiniGPT porque elimina o problema de tokens fora do vocabulário (Out-Of-Vocabulary / OOV) no domínio coberto, reduz o tamanho do vocabulário a poucas dezenas de classes, simplifica a camada de embedding e o cálculo de probabilidades na saída (softmax), além de permitir a implementação em Python puro sem dependências externas.
- **Construção do vocabulário:**
  - O arquivo `dataset/quests.txt` é lido com codificação UTF-8.
  - O conjunto de caracteres únicos é extraído via `sorted(list(set(raw_text)))`.
  - A ordenação lexicográfica garante determinismo reprodutível nos índices de cada caractere.
  - O tamanho do vocabulário resultante é `vocab_size = 64`.
  - O vocabulário cobre caracteres de formatação (`\n`, espaço), pontuação (`'`, `-`, `.`), marcadores de controle (`[`, `]`), letras maiúsculas e minúsculas (`A-Z`, `a-z`) e caracteres com acentuação gráfica da língua portuguesa (`à`, `á`, `â`, `ã`, `ç`, `é`, `ê`, `í`, `ó`, `ô`, `õ`, `ú`).
- **Funcionamento de stoi e itos:**
  - `stoi` (*string to integer*): Dicionário de mapeamento direto que associa cada caractere a um número inteiro no intervalo $[0, 63]$. Exemplo: `stoi['\n'] = 0`, `stoi[' '] = 1`, `stoi['A'] = 5`, `stoi['['] = 26`, `stoi['ã'] = 55`.
  - `itos` (*integer to string*): Dicionário inverso que associa o índice numérico ao respectivo caractere. Exemplo: `itos[0] = '\n'`, `itos[1] = ' '`, `itos[5] = 'A'`, `itos[26] = '['`.
  - Os dicionários formam uma bijeção estrita: para qualquer caractere $c$ do vocabulário, $itos[stoi[c]] = c$ e para qualquer índice $i$, $stoi[itos[i]] = i$.
- **Funcionamento de encode e decode:**
  - `encode(text)`: Recebe uma string e aplica uma list comprehension consultando `stoi`, retornando uma lista de inteiros (`List[int]`). Caso encontre algum caractere não mapeado, lança um erro explicativo `KeyError`.
  - `decode(ids)`: Recebe uma lista de inteiros (`List[int]`) e utiliza `itos` para recuperar cada caractere, unindo-os em uma string via `''.join(...)`.
  - Propriedade fundamental de reversibilidade perfeita satisfeita: `decode(encode(text)) == text`.
- **Arquivos criados ou modificados:**
  - `backend/__init__.py`: Inicializador do pacote backend.
  - `backend/training/__init__.py`: Inicializador do pacote de treinamento.
  - `backend/training/tokenizer.py`: Módulo contendo a classe `CharacterTokenizer`, funções `load_dataset`, `encode`, `decode`, variáveis `chars`, `vocab_size`, `stoi`, `itos`.
  - `backend/training/test_tokenizer.py`: Bateria de testes unitários com 9 verificações e exibição das estatísticas e amostras.
  - `docs/03 - diario_de_desenvolvimento.md` e `docs/diario_de_desenvolvimento.md`: Registro da etapa.
  - `docs/04 - arquitetura_do_sistema.md` e `docs/arquitetura_do_sistema.md`: Atualização da arquitetura com o papel do tokenizador no fluxo do MiniGPT.
- **Comandos utilizados:**
  - `.venv\Scripts\python.exe backend/training/test_tokenizer.py`
  - `.venv\Scripts\python.exe backend/training/tokenizer.py`
- **Explicação técnica:** A tokenização atua como a interface de tradução bidirecional entre o texto legível por humanos e o espaço numérico discreto do MiniGPT. Os índices inteiros gerados por `encode()` alimentam as camadas de Embedding (Embedding de Tokens e Embedding Posicional) do Transformer. No processo de inferência ou geração, a rede produz previsões na forma de distribuição de probabilidades (logits) sobre as 64 classes de tokens do vocabulário; a amostragem ou seleção gulosa (argmax) escolhe o próximo índice inteiro, que é decodificado por `decode()` para reconstituir o texto gerado da missão.
- **Problemas encontrados:** Nenhum erro de execução. O vocabulário cobriu 100% dos 47.311 caracteres do dataset sem necessidade de substituição ou fallback.
- **Soluções aplicadas:** Validação exaustiva no teste unitário garantindo a codificação e decodificação do dataset inteiro com correspondência exata.
- **Resultados obtidos:**
  - Total de caracteres do dataset: 47.311.
  - Total de caracteres únicos: 64.
  - Tamanho do vocabulário (`vocab_size`): 64.
  - Reconstrução exata `decode(encode(text)) == text`: 100% verificada em amostras unitárias e no corpus completo.
  - Todos os 9 testes em `test_tokenizer.py` foram executados e aprovados com sucesso.
- **Capturas de tela relacionadas:** Nenhuma captura foi anexada nesta etapa.

## Etapa 4 — Planejamento do dataset

- **Data:** 20/11/2026.
- **Objetivo:** Preparar e validar o arquivo de missões para uso futuro no treinamento do MiniGPT baseado em caracteres.
- **O que foi realizado:** Criado o arquivo `dataset/quests.txt` com 150 missões originais nos universos e formatos solicitados.
- **Comandos utilizados:** Scripts Python executados via entrada padrão no PowerShell para gerar e validar o arquivo; comandos PowerShell para inspecionar os arquivos. Não foi criado script persistente.
- **Arquivos criados ou modificados:** Criado `dataset/quests.txt`.
- **Explicação técnica:** Os registros foram salvos em UTF-8, com nove linhas de campos em ordem fixa e uma linha em branco entre missões. A validação conferiu quantidade de registros, estrutura dos campos, títulos únicos, distribuição por universo e presença dos tipos e dificuldades definidos.
- **Problemas encontrados:** Durante um ajuste de formatação, as quebras de linha foram interpretadas incorretamente pelo PowerShell.
- **Soluções aplicadas:** O arquivo foi reconstruído com separadores uniformes e submetido novamente à validação estrutural.
- **Resultados obtidos:** 150 registros; 40 de Fantasia, 40 de Ficção Científica, 35 Medievais e 35 Futuristas. Foram usados os tipos Exploração, Combate, Investigação e Sobrevivência, e as dificuldades Fácil, Média e Difícil. O arquivo contém 47.311 caracteres. A validação final não encontrou registros incompletos ou inconsistentes; os títulos são únicos.
- **Capturas de tela relacionadas:** Nenhuma captura foi registrada.

## Etapa 4.1 — Preparação e validação da coleta LIGHT (Planejamento)

- **Data:** 24/11/2026.
- **Objetivo:** Elaborar o plano técnico de coleta, amostragem e tradução para eventual integração de dados do LIGHT-Quests (Meta AI / ParlAI), sem modificar o dataset original, o tokenizador ou o ambiente virtual.
- **O que foi realizado:**
  - Inspeção das dependências atuais no ambiente `.venv` (`pip list`: apenas PyTorch 2.14.1+cu130 e dependências básicas estão instalados; `parlai` não está instalado).
  - Levantamento oficial do mecanismo de obtenção via ParlAI (`parlai/tasks/light_dialog` para `-t light_dialog` e `-t light_dialog_wild`, além do repositório `facebookresearch/LIGHT` e página `parl.ai/projects/light/`).
  - Definição dos critérios de amostragem controlada para até 150 quests (priorizando motivações completas, contextos detalhados, objetivos identificáveis, diversidade de personagens/cenários e vínculo comprovado com demonstrações bem-sucedidas no conjunto WILD).
  - Avaliação de alternativas locais e gratuitas de tradução inglês-português (`Argos Translate` offline via CTranslate2 e `Helsinki-NLP/opus-mt-tc-big-en-pt` via Transformers).
- **Comandos utilizados:** `.venv\Scripts\python.exe -m pip list` (somente leitura do ambiente).
- **Arquivos criados ou modificados:** Atualizado `docs/diario_de_desenvolvimento.md` e `docs/03 - diario_de_desenvolvimento.md` com o registro de planejamento da Etapa 4.1.
- **Questões técnicas e jurídicas pendentes:**
  - **Autorização para coleta e dependências:** A instalação do `parlai` (ou download direto dos arquivos) e a extração de amostra local aguardam autorização explícita do usuário.
  - **Licenciamento específico dos arquivos de dados:** O código do LIGHT está sob licença MIT, mas os arquivos de dados (quests e WILD) permanecem com status **pendente** quanto a uma licença aberta explícita para redistribuição externa.
  - **Compatibilidade com o vocabulário atual:** O texto traduzido para português tende a introduzir caracteres ausentes no vocabulário atual de 64 caracteres (como vírgula, dois-pontos, exclamação, interrogação e dígitos), exigindo decisão futura entre higienização estrita ou ampliação controlada do tokenizador.
- **Resultados obtidos:** Planejamento técnico concluído; nenhuma coleta, tradução ou alteração no dataset/tokenizador foi executada nesta etapa.
- **Capturas de tela relacionadas:** Nenhuma captura foi registrada.

## Etapa 5.2 — Preparação dos dados para o MiniGPT

- **Data:** 24/11/2026.
- **Objetivo:** Implementar o módulo `backend/training/prepare_data.py` e sua bateria de testes (`backend/tests/test_prepare_data.py`) para preparar as 150 missões próprias para o treinamento do MiniGPT em PyTorch, reutilizando o tokenizador existente e preservando as fronteiras entre missões.
- **O que foi realizado:**
  - Implementado `backend/training/prepare_data.py` com parâmetros configuráveis (`BLOCK_SIZE = 64`, `BATCH_SIZE = 32`, `TRAIN_SPLIT = 0.9`, `SEED = 42`, `DEFAULT_DEVICE = "cuda"` quando disponível).
  - Implementada a bateria de 10 testes unitários em `backend/tests/test_prepare_data.py` (mais `backend/tests/__init__.py`).
- **Explicação de cada função implementada (`prepare_data.py`):**
  - `load_quests(file_path)`: Reutiliza `load_dataset()` de `tokenizer.py` e separa os blocos por linha em branco (`\n\n`), retornando as 150 missões completas.
  - `split_quests(quests, train_split, seed)`: Embaralha os índices das missões com `random.Random(seed)` e separa 90% (`135`) para treino e 10% (`15`) para validação por missão completa, evitando vazamento entre divisões.
  - `encode_quests(quests)`: Codifica cada missão individualmente via `encode()` do tokenizador e converte para um tensor 1D `torch.long`, preservando os limites de cada registro em uma lista de tensores.
  - `prepare_data(file_path, train_split, seed)`: Orquestra carregamento, divisão e codificação, retornando `{"train": ..., "val": ...}`.
  - `get_batch(split, datasets, batch_size, block_size, device, generator)`: Sorteia `batch_size` missões válidas do split escolhido e, dentro de cada missão individual, seleciona uma janela contígua de `block_size` caracteres (`x`) e seu alvo deslocado em 1 caractere (`y`), empilhando em tensores `(batch_size, block_size)` no dispositivo de destino.
- **Funcionamento da divisão treino/validação:** A divisão ocorre no nível de missão inteira (135 missões no conjunto `train` e 15 no conjunto `val`), garantindo que nenhuma frase ou trecho de uma mesma missão apareça simultaneamente no treino e na validação.
- **Funcionamento do deslocamento x/y:** Para uma posição inicial `start` dentro de uma missão, `x = q[start : start + block_size]` e `y = q[start + 1 : start + block_size + 1]`. Assim, para cada posição $t$, `y[:, t]` representa o caractere imediatamente seguinte a `x[:, t]`, satisfazendo `y[:, :-1] == x[:, 1:]`.
- **Comandos utilizados:**
  - `.venv\Scripts\python.exe backend/training/prepare_data.py`
  - `.venv\Scripts\python.exe backend/tests/test_prepare_data.py`
- **Arquivos criados ou modificados:**
  - Criado `backend/training/prepare_data.py`
  - Criado `backend/tests/__init__.py`
  - Criado `backend/tests/test_prepare_data.py`
  - Atualizados `docs/diario_de_desenvolvimento.md`, `docs/03 - diario_de_desenvolvimento.md` e `docs/05 - testes_e_resultados.md`.
- **Resultados reais obtidos:**
  - Carregadas 150 missões completas; divisão reprodutível em 135 treino / 15 validação sem sobreposição.
  - Todos os 10 testes em `test_prepare_data.py` passaram com sucesso: tipos `torch.int64`, shapes `(32, 64)` e `(16, 128)`, deslocamento `x/y` exato, respeito integral às fronteiras entre missões, ausência de `NaN`/`Inf`, índices válidos em `[0, 63]` e execução validada tanto em CPU quanto em CUDA (`NVIDIA GeForce GTX 1650`).
- **Limitações encontradas:**
  - O conjunto de validação possui apenas 15 missões (por representar 10% das 150 missões originais), o que exige cuidado com sobreajuste durante o treinamento futuro.
  - O ambiente `.venv` não possui `numpy` instalado (exibe `UserWarning` inofensivo ao importar `torch`), sem impacto no funcionamento dos tensores nativos do PyTorch.
- **Capturas de tela relacionadas:** Nenhuma captura foi registrada.

## Etapa 5.3 — Implementação dos componentes fundamentais do Transformer

- **Data:** 24/11/2026.
- **Objetivo:** Implementar e validar isoladamente os quatro blocos fundamentais da arquitetura Transformer Decoder-only em PyTorch (`TokenEmbedding`, `PositionalEmbedding`, `MultiHeadAttention` causal e `FeedForward`), mantendo intactos os módulos de tokenização e preparação de dados.
- **O que foi realizado:**
  - Criado `backend/model/__init__.py` exportando os componentes fundamentais.
  - Criado `backend/model/embeddings.py` com `TokenEmbedding(vocab_size=64, n_embd=128)` e `PositionalEmbedding(block_size=64, n_embd=128)`.
  - Criado `backend/model/attention.py` com `MultiHeadAttention(n_embd=128, n_head=4, block_size=64, dropout=0.1)`.
  - Criado `backend/model/feedforward.py` com `FeedForward(n_embd=128, dropout=0.1)`.
  - Criado `backend/tests/test_components.py` com testes unitários em CPU e CUDA.
- **Explicação técnica e funcionamento da atenção causal:**
  - `TokenEmbedding` e `PositionalEmbedding` convertem índices `(B, T)` em vetores `(B, T, 128)` somáveis por broadcast, validando índices do vocabulário e limite `block_size`.
  - `MultiHeadAttention` projeta a entrada em Query ($Q$), Key ($K$) e Value ($V$), divide em 4 cabeças (`head_size=32`), calcula $QK^T / \sqrt{32}$ e aplica a máscara causal triangular inferior (`register_buffer("tril", ...)`), preenchendo posições futuras ($j > i$) com $-\infty$ antes do `softmax` para impedir vazamento de tokens futuros.
  - `FeedForward` aplica expansão linear $128 \to 512$, ativação `GELU`, projeção $512 \to 128$ e `Dropout(0.1)`.
- **Comandos utilizados:** `.venv\Scripts\python.exe backend/tests/test_components.py`
- **Arquivos criados ou modificados:** `backend/model/__init__.py`, `backend/model/embeddings.py`, `backend/model/attention.py`, `backend/model/feedforward.py`, `backend/tests/test_components.py`, `docs/diario_de_desenvolvimento.md`, `docs/03 - diario_de_desenvolvimento.md`, `docs/05 - testes_e_resultados.md`.
- **Problemas encontrados e soluções aplicadas:**
  - Na primeira execução em CUDA, a asserção `t_out.device == device` falhou porque `torch.device("cuda")` (sem índice) difere de `torch.device("cuda:0")`. A comparação foi corrigida para `t_out.device.type == device.type`.
  - Após todas as asserções passarem em CPU e CUDA, observou-se que o processo Python encerra com código `-1073741819` (`0xC0000005`) durante o descarregamento do contexto CUDA ao finalizar o script no ambiente Python 3.15.2 + PyTorch 2.14.1+cu130.
- **Resultados reais obtidos:** Todos os 8 blocos de testes (4 em CPU e 4 em CUDA na `NVIDIA GeForce GTX 1650`) executaram todas as asserções com sucesso até a mensagem final de aprovação, confirmando shapes `(B, T, 128)`, rejeição de entradas inválidas, causalidade estrita (`torch.allclose` em posições anteriores após perturbar tokens futuros) e gradientes finitos sem `NaN`/`Inf` no `backward()` (com a ressalva do código de saída `-1073741819` no encerramento pós-CUDA).
- **Capturas de tela relacionadas:** Nenhuma captura foi registrada.

## Etapa 5 — Projeto e implementação do modelo

- **Data:**
- **Objetivo:**
- **O que foi realizado:**
- **Comandos utilizados:**
- **Arquivos criados ou modificados:**
- **Explicação técnica:**
- **Problemas encontrados:**
- **Soluções aplicadas:**
- **Resultados obtidos:**
- **Capturas de tela relacionadas:**

## Etapa 6 — Treinamento

- **Data:**
- **Objetivo:**
- **O que foi realizado:**
- **Comandos utilizados:**
- **Arquivos criados ou modificados:**
- **Explicação técnica:**
- **Problemas encontrados:**
- **Soluções aplicadas:**
- **Resultados obtidos:**
- **Capturas de tela relacionadas:**

## Etapa 7 — Geração de missões

- **Data:**
- **Objetivo:**
- **O que foi realizado:**
- **Comandos utilizados:**
- **Arquivos criados ou modificados:**
- **Explicação técnica:**
- **Problemas encontrados:**
- **Soluções aplicadas:**
- **Resultados obtidos:**
- **Capturas de tela relacionadas:**

## Etapa 8 — Interface e integração

- **Data:**
- **Objetivo:**
- **O que foi realizado:**
- **Comandos utilizados:**
- **Arquivos criados ou modificados:**
- **Explicação técnica:**
- **Problemas encontrados:**
- **Soluções aplicadas:**
- **Resultados obtidos:**
- **Capturas de tela relacionadas:**

## Etapa 9 — Testes, análise e entrega

- **Data:**
- **Objetivo:**
- **O que foi realizado:**
- **Comandos utilizados:**
- **Arquivos criados ou modificados:**
- **Explicação técnica:**
- **Problemas encontrados:**
- **Soluções aplicadas:**
- **Resultados obtidos:**
- **Capturas de tela relacionadas:**

## Etapa 5.4 — TransformerBlock e arquitetura MiniGPT

- **Data:** 24/11/2026.
- **Objetivo:** Completar a primeira arquitetura MiniGPT para prever o próximo token, sem implementar treinamento nem geração.
- **Implementação:** Criados `backend/model/transformer_block.py`, `backend/model/minigpt.py` e `backend/tests/test_minigpt.py`; `backend/model/__init__.py` agora exporta `TransformerBlock` e `MiniGPT` junto dos componentes existentes.
- **TransformerBlock:** Usa Pre-LN: normaliza a entrada antes da atenção causal, soma a saída à entrada por conexão residual e repete o padrão com LayerNorm e FeedForward. As residuais mantêm o fluxo da representação e fornecem caminhos diretos para gradientes; LayerNorm estabiliza a escala das ativações. Atenção e FeedForward foram reutilizados sem duplicação. A expansão existente é 4x (128 → 512 → 128).
- **MiniGPT e forward:** Embeddings de token `(B,T)` e posição `(T,C)` são somados e passam por dropout; quatro blocos Transformer processam a sequência, seguidos por LayerNorm final e LM Head linear `n_embd → vocab_size`. O resultado é `logits` `(B,T,64)`. Com `targets` `(B,T)`, CrossEntropy usa logits achatados em `(B*T, vocab_size)` e alvos em `(B*T)`; o deslocamento já feito pelo `prepare_data.py` não é repetido. O método sempre retorna `(logits, loss)`, com `loss=None` sem alvos.
- **Configuração padrão:** `vocab_size=64`, `block_size=64`, `n_embd=128`, `n_head=4`, `n_layer=4`, `dropout=0.1`; FeedForward interno = 512. Os parâmetros do modelo são configuráveis e configurações inválidas, índices fora do vocabulário e contexto excessivo são rejeitados.
- **Testes observados:** `test_minigpt.py`: 7/7 testes aprovados, 0 reprovados, código de saída 0. Cobriu dimensões e gradientes do bloco; forward com/sem alvos, perda e backward; validações; causalidade do modelo completo; integração com lote real do `prepare_data.py`. CPU e CUDA foram exercitadas nas verificações com dispositivo; CUDA disponível: NVIDIA GeForce GTX 1650. A integração com lote real foi executada em CPU.
- **Validação legada:** `test_components.py` imprimiu 8/8 blocos aprovados (4 CPU e 4 CUDA), mas o processo encerrou com `-1073741819` (`0xC0000005`) após a mensagem final; o código do processo foi anormal. `test_prepare_data.py`: 10/10 testes, código 0; `test_tokenizer.py`: 9/9 testes, código 0. Os testes de preparação também validaram CUDA.
- **Problemas e observações:** O launcher da `.venv` não executou no sandbox inicial porque o Python base em `AppData\Local\Programs\Python\Python315` retornou “Acesso negado”; com execução autorizada do interpretador, os testes rodaram. PyTorch emitiu aviso de NumPy ausente, sem falhas nos testes. O encerramento anormal pós-CUDA em `test_components.py` persiste.
- **Escopo:** Não foram implementados loop de treinamento, otimizador, scheduler, checkpoints ou geração de texto.
## Etapa 6.1 — Configuração central do treinamento

- **Data:** 24/11/2026.
- **Objetivo:** Centralizar os hiperparâmetros que serão consumidos em etapas futuras, sem iniciar treinamento.
- **Implementação:** Criados `backend/training/config.py` com a dataclass imutável `TrainingConfig` e `DEFAULT_CONFIG`, e `backend/tests/test_training_config.py`. Nenhum código ou teste de etapas anteriores foi alterado nesta etapa; somente estes documentos foram atualizados.
- **Estrutura e validações:** A dataclass mantém configurações independentes por instância, seleciona `cuda` se `torch.cuda.is_available()` e `cpu` caso contrário, fixa precisão em `torch.float32` e registra o otimizador planejado como `AdamW`. Valida parâmetros positivos, seed não negativo, valores finitos, weight decay não negativo, dropout em `[0,1)`, divisibilidade `n_embd/n_head` e disponibilidade de CUDA quando solicitada.
- **Valores padrão:** `batch_size=16`, `block_size=64`, `learning_rate=0.0003`, `max_iters=500`, `eval_interval=50`, `eval_iters=20`, `weight_decay=0.01`, `grad_clip=1.0`, `seed=42`, `dropout=0.1`, `n_embd=128`, `n_head=4`, `n_layer=4`, `vocab_size=64`; `optimizer_name='AdamW'`, `dtype=torch.float32`, dispositivo detectado automaticamente. Testada a compatibilidade com os parâmetros do MiniGPT existente.
- **Iterações e épocas:** Uma iteração representa uma atualização do modelo com um batch. Uma época representa uma passagem por todos os exemplos do conjunto; como os lotes desta preparação são amostrados aleatoriamente, `max_iters` controla o número de atualizações, sem exigir uma época como unidade de controle.
- **Resultados dos processos:** `test_training_config.py`: 5/5 testes aprovados, código nativo 0. `test_tokenizer.py`: 9 testes aprovados, código 0. `test_prepare_data.py`: 10 testes aprovados, incluindo CUDA, código 0. `test_components.py`: 8 blocos imprimiram aprovação em CPU/CUDA, mas código nativo `-1073741819` (`0xC0000005`). `test_minigpt.py`: 7 testes imprimiram aprovação, incluindo verificações em CPU/CUDA e causalidade; código nativo `-1073741819` (`0xC0000005`). Os dois últimos encerramentos anormais ocorreram após a saída de sucesso dos testes.
- **Problemas observados:** O crash de encerramento pós-CUDA repetiu-se no teste legado e também ocorreu no teste MiniGPT preservado da etapa anterior. PyTorch reportou NumPy ausente; não foram instalados pacotes nem alterada a versão do PyTorch. A `.venv` exige o Python base fora do workspace; os comandos foram executados com autorização do ambiente.
- **Limites:** Não foram criados `train.py` ou `evaluate.py`; nenhum loop, otimizador em execução, scheduler, checkpoint ou geração foi implementado. Nenhum treinamento foi iniciado.
## Etapa 6.2 — Treinamento e avaliação do MiniGPT

- **Data:** 24/11/2026.
- **Objetivo:** Implementar o ciclo FP32 de treinamento e a avaliação das perdas, sem executar as 500 iterações padrão.
- **Arquivos criados:** `backend/training/train.py`, `backend/training/evaluate.py`, `backend/tests/test_training.py` e `backend/tests/test_evaluate.py`. Os componentes, MiniGPT, configuração e testes anteriores foram preservados.
- **Treinamento:** `train_model()` recebe `TrainingConfig`, dados opcionais, modelo opcional e funções injetáveis para batches/avaliação. Semeia Python e PyTorch, cria MiniGPT compatível, instancia AdamW com learning rate e weight decay configurados, obtém `(x, targets)` de `get_batch`, executa forward, `loss.backward()`, clipping com `grad_clip` e `optimizer.step()` após zerar gradientes. Registra avaliações iniciais, periódicas e finais em histórico em memória e apresenta perdas no terminal. Uma config personalizada permite executar poucos passos sem alterar `DEFAULT_CONFIG`.
- **Avaliação:** `evaluate_model()` mede as médias das losses de `train` e `val` por `eval_iters`, usando `torch.no_grad()` e o mesmo `get_batch`. Muda o modelo para `eval()` temporariamente, restaura o estado de treino anterior em `finally` e não altera pesos.
- **Comandos e ambiente:** Novos testes e regressões executados com `C:\Users\wesle\AppData\Local\QuestForgeAI\venvs\py314-torch2141-cu130\Scripts\python.exe -X faulthandler -u <arquivo>`. Ambiente: Python 3.14.4, PyTorch 2.14.1+cu130, CUDA 13.0, NVIDIA GeForce GTX 1650.
- **Resultados reais:** `test_evaluate.py`: 1 teste aprovado; código nativo 0. `test_training.py`: 2 testes aprovados; código 0; treinamento limitado a 2 iterações em CPU e 2 em CUDA, com atualização de pesos e losses finitas. Regressões: tokenizer 9 testes, código 0; preparação de dados 10, código 0; componentes 8 blocos (CPU/CUDA), código 0; MiniGPT 7 testes (CPU/CUDA), código 0; configuração 5 testes, código 0. O backward CPU/CUDA dos novos testes concluiu normalmente. PyTorch emitiu aviso de NumPy ausente, sem falhas; nenhuma dependência foi instalada nesta etapa.
- **Limites:** O ciclo padrão de 500 iterações não foi iniciado. Sem checkpoint, carregamento de checkpoint, scheduler, precisão mista ou geração de texto.
## Etapa 6.3 — Sistema de checkpoints

- **Data:** 24/11/2026.
- **Objetivo:** Salvar e restaurar de forma segura os pesos do MiniGPT, o estado opcional do AdamW, iteração, configuração, perdas e vocabulário para permitir retomada do treinamento.
- **Arquivos criados:** `backend/training/checkpoint.py` e `backend/tests/test_checkpoint.py`. `backend/training/train.py` foi ajustado para que `TrainingResult` exponha também `optimizer`, `iteration` e `config`, e para aceitar estado do otimizador, iteração inicial e histórico ao retomar. Os campos existentes `model` e `history` foram preservados.
- **Formato do checkpoint:** O formato versionado `questforge_minigpt_checkpoint` (versão 1) contém `model_state_dict`, estado do otimizador (se fornecido), iteração, configuração serializada em tipos simples, histórico combinado e listas de losses de treino/validação, snapshot do tokenizador (`chars`, `vocab_size`, `stoi`, `itos`) e versão do PyTorch como string.
- **Salvamento e carregamento:** `save_checkpoint()` escreve em arquivo temporário no mesmo diretório, descarrega e sincroniza o arquivo e o publica por hard link atômico sem sobrescrever caminho existente por padrão. `overwrite=True` permite substituição atômica explícita via `os.replace`. `load_checkpoint()` verifica existência, formato, versão e estrutura, usa `torch.load(..., weights_only=True)`, reconstrói MiniGPT ou carrega em um modelo fornecido e permite `map_location`. `restore_optimizer=True` restaura o otimizador fornecido ou cria AdamW compatível; o state dict também fica disponível para uso customizado.
- **Retomada:** Testada execução curta de 1 iteração, salvamento com estado AdamW, carregamento e continuação até a iteração 2 passando modelo, optimizer state, iteração e histórico ao `train_model()`.
- **Testes reais:** `backend/tests/test_checkpoint.py`: 4 testes aprovados, código nativo 0; verificou CPU e CUDA, igualdade exata dos parâmetros e do estado AdamW, iteração/configuração/históricos/tokenizador, map_location CPU, erros de arquivo inexistente/arquivo inválido/versão incompatível, proteção contra sobrescrita e ausência de estado do otimizador. `backend/tests/test_evaluate.py`: 1 teste aprovado, código 0. `backend/tests/test_training.py`: 2 testes aprovados, código 0; treinamento de 2 iterações em CPU e CUDA.
- **Problema encontrado e solução:** A primeira execução do teste encontrou que `torch.__version__` é `TorchVersion`, tipo não permitido pelo carregador seguro `weights_only=True`. O campo passou a ser salvo como string primitiva; os testes então passaram sem enfraquecer a proteção de carregamento.
- **Ambiente:** Python 3.14.4, PyTorch 2.14.1+cu130, CUDA 13.0, NVIDIA GTX 1650. PyTorch exibiu aviso de NumPy ausente; não houve impacto observado e nenhuma dependência foi instalada nesta etapa.
- **Integridade e limites:** Testes salvaram somente em diretórios temporários; a pasta permanente `checkpoints/` permaneceu vazia. Nenhum treinamento completo de 500 iterações foi iniciado. Não foram implementadas geração ou estratégias de sampling.
## Auditoria técnica pré-treinamento

- **Objetivo:** Registrar a auditoria manual de ambiente, dados, tokenizador, configuração, MiniGPT, execução integrada curta e ciclo de checkpoint antes do primeiro treinamento completo.
- **Ambiente utilizado:** Ambiente isolado com Python 3.14.4, PyTorch 2.14.1+cu130 e CUDA 13.0; GPU NVIDIA GeForce GTX 1650 com aproximadamente 4 GB de VRAM. O ambiente isolado foi utilizado com sucesso.
- **Dataset:** 150 missões, divididas em 135 para treinamento e 15 para validação. A auditoria não encontrou missões vazias ou duplicadas. Comprimentos observados: mínimo de 283 e máximo de 356 caracteres.
- **Tokenizador:** Tokenização por caracteres com vocabulário de 64 caracteres, IDs contíguos e nenhum caractere ausente. As 150 missões foram verificadas por reconstrução; foram observadas zero falhas de encode/decode.
- **Configuração auditada:** `batch_size=16`, `block_size=64`, `learning_rate=0.0003`, `max_iters=500`, `eval_interval=50`, `eval_iters=20`, `weight_decay=0.01`, `grad_clip=1.0`, `seed=42`, `dropout=0.1`, `n_embd=128`, `n_head=4`, `n_layer=4`, `vocab_size=64`, otimizador AdamW, precisão `float32` e dispositivo CUDA.
- **MiniGPT:** Construção aprovada, com 817.984 parâmetros, todos treináveis. Forward na GPU produziu logits `(2, 32, 64)` e valores finitos.
- **Treinamento integrado curto:** Executadas 2 iterações em CUDA, com avaliação inicial e final registradas. Perda de treino: 4.2980 inicial e 4.0904 final. Perda de validação: 4.2911 inicial e 4.0937 final. O ciclo terminou na iteração esperada.
- **Checkpoint:** Salvamento e recuperação aprovados em diretório temporário. Foram recuperados MiniGPT e otimizador, iteração 2, histórico e modelo alocado em CUDA. Nenhum checkpoint definitivo foi alterado.
- **Pendência do ambiente:** NumPy não está instalado no ambiente isolado; a importação do PyTorch pode emitir o aviso correspondente. Essa ausência não impediu os procedimentos desta auditoria. Não foi instalado NumPy.
- **Limite desta auditoria:** O teste integrado de 2 iterações foi curto e não representa o treinamento completo configurado para 500 iterações. O treinamento completo ainda não foi realizado.
## Preparação do treinamento completo — checkpoints automáticos, RNG e memória

- **Data:** 24/11/2026.
- **Alterações:** Atualizados `backend/training/train.py` e `backend/training/checkpoint.py`; ampliados `backend/tests/test_training.py` e `backend/tests/test_checkpoint.py`.
- **Checkpoints automáticos:** `train_model()` salva por padrão a cada `checkpoint_interval=50` e ao concluir a última iteração. `checkpoint_dir` configura o destino (padrão `checkpoints`). O nome identifica a iteração, por exemplo `questforge_iter_0050.pt`; se já existir, um sufixo numérico é acrescentado e o arquivo anterior permanece intacto. O salvamento ocorre após a atualização dos pesos e após avaliação quando há uma avaliação naquele passo. `auto_checkpoint=False` desativa gravações e mantém o fluxo sem efeito colateral de checkpoint.
- **Estados aleatórios e retomada:** Os checkpoints agora guardam estado de `random`, PyTorch CPU, CUDA quando disponível e geradores nomeados de batch e avaliação. A retomada passa `CheckpointState.rng_state` para `train_model(..., rng_state=...)`; com estado presente não há resemeadura. Checkpoints antigos sem esse campo continuam carregáveis e retomam usando a seed configurada como fallback. Os dados RNG são serializados em tipos permitidos por `weights_only=True`.
- **Memória:** `TrainingResult.memory_history` coleta, nos pontos de avaliação, memória alocada atual, pico alocado e memória reservada em bytes na CUDA. Na CPU os campos são `None`. Não são feitas leituras de memória em cada batch nem sincronização forçada.
- **Testes executados:** Ambiente isolado Python 3.14.4, PyTorch 2.14.1+cu130, CUDA 13.0, NVIDIA GTX 1650. `backend/tests/test_training.py`: 3/3 testes, código nativo 0; validou CPU/CUDA, métrica de memória, checkpoints em intervalo e no final, nomes exclusivos e não sobrescrita. `backend/tests/test_checkpoint.py`: 6/6 testes, código 0; validou restauração de RNG CPU/CUDA e gerador de batch, compatibilidade antiga, pesos/AdamW/histórico e retomada. A retomada em CPU produziu histórico e pesos idênticos aos de uma execução ininterrupta curta.
- **Integridade:** Todos os checkpoints de teste foram gravados em diretórios temporários. Nenhum arquivo definitivo em `checkpoints/` foi sobrescrito ou removido. A execução completa de 500 iterações não foi iniciada.
- **Observação:** PyTorch ainda emite aviso por NumPy ausente; não impediu os testes e nenhuma dependência foi instalada.
## Primeiro treinamento definitivo do MiniGPT

- **Data:** 24/11/2026.
- **Resultado:** Treinamento definitivo concluído em exatamente 500 iterações. O processo terminou com código de saída 0.
- **Ambiente e dispositivo:** Python 3.14.4, PyTorch 2.14.1+cu130, CUDA 13.0, NVIDIA GeForce GTX 1650 (`cuda:0`). Foi utilizada a configuração `DEFAULT_CONFIG` e o dataset atual `dataset/quests.txt` (135 missões de treino e 15 de validação).
- **Duração:** 21,342 segundos.
- **Loss inicial/final:** treino 4,2999 → 1,5481; validação 4,3017 → 1,5701.
- **Histórico de avaliações:**

| Iteração | Train loss | Val loss |
|---:|---:|---:|
| 0 | 4,2999 | 4,3017 |
| 50 | 2,6118 | 2,5877 |
| 100 | 2,2348 | 2,2255 |
| 150 | 2,0835 | 2,0805 |
| 200 | 1,9632 | 1,9851 |
| 250 | 1,8697 | 1,8690 |
| 300 | 1,7716 | 1,7707 |
| 350 | 1,7127 | 1,7221 |
| 400 | 1,6493 | 1,6509 |
| 450 | 1,6035 | 1,6160 |
| 500 | 1,5481 | 1,5701 |

- **Memória CUDA:** Pico de memória alocada registrado: 75.815.424 bytes.
- **Checkpoints:** Dez checkpoints automáticos foram gravados e carregados/validados: `questforge_iter_0050.pt`, `questforge_iter_0100.pt`, `questforge_iter_0150.pt`, `questforge_iter_0200.pt`, `questforge_iter_0250.pt`, `questforge_iter_0300.pt`, `questforge_iter_0350.pt`, `questforge_iter_0400.pt`, `questforge_iter_0450.pt` e `questforge_iter_0500.pt`. O checkpoint final foi carregado em CUDA com sucesso, incluindo os pesos do MiniGPT e o estado do AdamW.
- **Aviso observado:** NumPy não está instalado no ambiente isolado e PyTorch emitiu o aviso correspondente; não houve impacto observado no treinamento. Nenhuma dependência foi instalada durante a execução.