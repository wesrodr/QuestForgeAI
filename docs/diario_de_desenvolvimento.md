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
  - O vocabulário cobre caracteres de formatação (`
`, espaço), pontuação (`'`, `-`, `.`), marcadores de controle (`[`, `]`), letras maiúsculas e minúsculas (`A-Z`, `a-z`) e caracteres com acentuação gráfica da língua portuguesa (`à`, `á`, `â`, `ã`, `ç`, `é`, `ê`, `í`, `ó`, `ô`, `õ`, `ú`).
- **Funcionamento de stoi e itos:**
  - `stoi` (*string to integer*): Dicionário de mapeamento direto que associa cada caractere a um número inteiro no intervalo $[0, 63]$. Exemplo: `stoi['
'] = 0`, `stoi[' '] = 1`, `stoi['A'] = 5`, `stoi['['] = 26`, `stoi['ã'] = 55`.
  - `itos` (*integer to string*): Dicionário inverso que associa o índice numérico ao respectivo caractere. Exemplo: `itos[0] = '
'`, `itos[1] = ' '`, `itos[5] = 'A'`, `itos[26] = '['`.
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
  - `load_quests(file_path)`: Reutiliza `load_dataset()` de `tokenizer.py` e separa os blocos por linha em branco (`

`), retornando as 150 missões completas.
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
## Etapa 9.2 — Laboratório de testes do QuestForge

- **Data:** 24/11/2026.
- **Objetivo:** Disponibilizar uma interface de terminal interativa para experimentar prompts e parâmetros com o MiniGPT treinado, carregando o modelo uma única vez por sessão.
- **Arquivos criados:** `backend/generation/laboratory.py` e `backend/tests/test_laboratory.py`.
- **Funcionamento:** O laboratório prioriza `cuda:0` quando disponível e permite selecionar CPU. Carrega `checkpoints/questforge_iter_0500.pt` por meio de `load_generator()` uma vez ao iniciar; apresenta o caminho do checkpoint e dispositivo. No menu é possível fornecer ou alterar o prompt, alterar temperatura e limite de novos tokens, repetir uma geração com o prompt atual e encerrar. Cada resultado mostra prompt, parâmetros, dispositivo, tempo medido e texto retornado por `generate_text()`. Erros de arquivo, carregamento, prompt e geração são informados no terminal; nenhum texto é pré-programado.
- **Testes:** `backend/tests/test_laboratory.py` e `backend/tests/test_generation.py`: 14 testes aprovados, código nativo 0, no ambiente Python 3.14.4 e PyTorch 2.14.1+cu130. Os 6 testes do laboratório usaram entradas simuladas e mocks para validar carregamento único, mudança de parâmetros, repetição, prompt vazio, checkpoint ausente ou inválido, seleção CPU quando CUDA está indisponível e falha de geração. Os 8 testes do gerador também passaram, incluindo o carregamento do checkpoint real e execução em CPU e CUDA disponíveis.
- **Aviso observado:** PyTorch emitiu o aviso de NumPy ausente; os testes passaram e nenhuma dependência foi instalada.
- **Limites:** Não foi iniciado treinamento. Não foi feita sessão manual de laboratório nesta etapa, portanto nenhum exemplo de saída interativa é registrado como resultado. A tokenização permanece limitada aos caracteres presentes no vocabulário do checkpoint; prompts com caracteres desconhecidos serão informados como erro pelo gerador.

## Etapa 10.2.4 — Incorporação do Lote 001

- **Data:** 25/11/2026.
- **Incorporação:** As 25 missões aprovadas de `dataset/expansao/lote_001.txt` foram anexadas a `dataset/quests.txt`. Os 150 registros que já estavam no dataset foram preservados byte a byte. Nenhum ID ou metadado de família foi incorporado ao texto de treinamento; o arquivo lateral `dataset/expansao/lote_001_familias.md` foi mantido.
- **Validação estrutural:** O dataset contém 175 missões. Todos os registros possuem os nove campos esperados e não há campos vazios. Não foram encontradas duplicações textuais exatas.
- **Tokenização:** O vocabulário continuou com 64 caracteres. O corpus completo foi codificado em 61.480 tokens e reconstruído por encode/decode sem perda. O carregador `load_quests()` reconheceu 175 missões.
- **Distribuição por tema:** Fantasia 44; Ficção Científica 44; Medieval 40; Futurista 40; Contemporâneo 7.
- **Distribuição por tipo:** Exploração 42; Combate 41; Investigação 42; Sobrevivência 40; Diplomacia e intriga social 10.
- **Dificuldade:** Fácil 60; Média 58; Difícil 57.
- **Limite:** Nenhum treinamento foi iniciado. Tokenizador, arquitetura, configuração de treinamento e checkpoints não foram alterados.

## Etapa 10.3 — Planejamento e criação do Lote 002

- **Data:** 25/11/2026.
- **Arquivos criados:** `dataset/expansao/lote_002.txt` e `dataset/expansao/lote_002_familias.md`. O dataset principal não foi alterado e permanece com 175 missões. A incorporação futura do lote elevará o total a 200 registros.
- **Lote:** Foram criadas exatamente 25 missões com nove campos cada e sem campos vazios. O arquivo lateral associa os IDs `L002-001` a `L002-025` a 25 códigos de família únicos e repete corretamente tema, tipo e dificuldade.
- **Distribuição por tema:** Contemporâneo 10; Fantasia 4; Ficção Científica 4; Medieval 4; Futurista 3.
- **Distribuição por tipo:** Exploração 5; Combate 4; Investigação 5; Sobrevivência 5; Diplomacia e intriga social 6.
- **Dificuldade:** Fácil 2; Média 13; Difícil 10.
- **Deduplicação:** Não foram encontradas missões idênticas, objetivos repetidos no lote ou registros idênticos às 175 missões atuais. Os pares com maior semelhança textual foram revisados manualmente; as situações e sequências de resolução são distintas.
- **Tokenizador:** Nenhum caractere do lote está ausente no vocabulário atual de 64 caracteres. As 25 missões passaram por encode/decode sem perda de informação.
- **Limite:** O Lote 002 permanece separado de `dataset/quests.txt`. Nenhum treinamento foi iniciado e tokenizador, arquitetura e checkpoints não foram alterados.


## Etapa 10.3.1 — Revisão narrativa do Lote 002

- **Data:** 25/11/2026.
- **Revisões:** O objetivo de “A Cúpula do Teatro” passou a pedir a localização e o registro da viga para validação técnica. A descrição familiar de “A Piscina das Vozes” agora corresponde ao ambiente de piscina pública em transformação em centro cultural. “A Melodia de Duas Aldeias” prevê um verso de cada aldeia e anúncio de coautoria. Contexto, objetivo e obstáculo de “As Enguias Ionizadas” explicitam a ameaça ao submarino e mantêm a solução não letal. Os títulos “A Massa de Quinta-feira” e “A Quarentena do Recife” receberam a capitalização solicitada.
- **Validação estrutural:** Permanecem 25 missões, com nove campos preenchidos. Os 25 IDs e códigos de família são únicos e os metadados laterais correspondem a tema, tipo e dificuldade de cada missão. As distribuições não mudaram: temas — Contemporâneo 10, Fantasia 4, Ficção Científica 4, Medieval 4 e Futurista 3; tipos — Exploração 5, Combate 4, Investigação 5, Sobrevivência 5 e Diplomacia e intriga social 6; dificuldades — Fácil 2, Média 13 e Difícil 10.
- **Tokenizador:** O vocabulário vigente tem 64 caracteres e não contém Q maiúsculo. O encode/decode foi sem perda em 23 de 25 missões; as missões 4 e 6 falham por esse caractere nos títulos com “Quinta-feira” e “Quarentena”. A incompatibilidade foi mantida registrada porque esta revisão não alterou o tokenizador.
- **Limites:** dataset/quests.txt, lotes anteriores, modelo, tokenizador e checkpoints não foram modificados. Nenhum treinamento foi iniciado.


## Etapa 10.3.4 — Implementação do vocabulário fixo

- **Data:** 25/11/2026.
- **Motivação:** O vocabulário anterior era derivado apenas de dataset/quests.txt e tinha 64 caracteres. O Q maiúsculo presente nos títulos do Lote 002 não era codificável. A expansão precisava ainda evitar que a adição de textos alterasse silenciosamente os IDs já atribuídos.
- **Estratégia:** Substituído o vocabulário derivado do corpus por inventário explícito e ordenado, identificado como questforge-char-v1, com **157 caracteres** e IDs contíguos de 0 a 156. Inclui A–Z, a–z, vogais acentuadas em maiúsculas e minúsculas, Ç/ç, dígitos, espaços, quebras de linha, pontuação ASCII e sinais tipográficos selecionados. A codificação não normaliza Unicode: caracteres precompostos são aceitos conforme o inventário e marcas combinantes não suportadas são rejeitadas com caractere e ponto de código no erro.
- **Integração:** O tamanho do vocabulário padrão em TrainingConfig, MiniGPT e TokenEmbedding agora vem do tokenizador. A preparação de dados e o treinamento usam a mesma instância; o treinamento rejeita divergência de tamanho e salva seu snapshot versionado no checkpoint. O carregador valida mapas bijetivos/contíguos e tamanho compatível com a configuração. O gerador reconstrói o mapeamento guardado no checkpoint.
- **Arquivos alterados:** backend/training/tokenizer.py, backend/training/prepare_data.py, backend/training/config.py, backend/training/train.py, backend/training/checkpoint.py, backend/model/minigpt.py, backend/model/embeddings.py, backend/generation/generator.py, backend/training/test_tokenizer.py, backend/tests/test_tokenizer.py, backend/tests/test_training_config.py, backend/tests/test_training.py, backend/tests/test_minigpt.py, backend/tests/test_prepare_data.py, backend/tests/test_checkpoint.py e backend/tests/test_generation.py.
- **Testes executados:** No Python 3.14.4 e PyTorch 2.14.1+cu130 do ambiente isolado, o smoke test python -m backend.training.test_tokenizer passou. python -m unittest discover -s backend/tests -t . executou **45 testes, todos aprovados**. A bateria python -m backend.tests.test_prepare_data também passou seus 10 testes; incluiu validação de lotes na NVIDIA GeForce GTX 1650 via CUDA. Os testes de modelo, treinamento e checkpoint executaram em CPU e CUDA disponíveis. A verificação comprovou round-trip sem perda para o dataset principal e para lote_002.txt, além do erro explícito para marca combinante U+0301.
- **Checkpoint e compatibilidade:** Os dez checkpoints existentes não foram alterados nem sobrescritos. Snapshots sem versão passam a ser identificados em memória como questforge-char-legacy-dataset-v0, preservando os mapas antigos; o checkpoint real da iteração 500 continuou carregável pelo gerador com seu vocabulário original. Foi testado que um checkpoint legado de tamanho 64 é recusado quando se fornece um modelo do novo tamanho, sem tentativa de migração de pesos. Checkpoints novos registram versão, política de normalização e os mapas do vocabulário usado.
- **Limites:** Nenhum treinamento definitivo foi iniciado; a suíte executou ciclos automatizados curtos de 1 a 3 iterações para validar o código. Nenhum peso foi migrado e o Lote 002 continua fora do dataset principal. PyTorch emitiu o aviso já conhecido de NumPy ausente; nenhuma dependência foi instalada.

## Etapa 10.3.6 — Validação rigorosa da versão do tokenizador nos checkpoints

- **Data:** 25/11/2026.
- **Problema encontrado na auditoria:** A validação anterior confirmava que `chars`, `stoi` e `itos` eram internamente consistentes, mas permitia que mapas diferentes do vocabulário oficial fossem identificados como `questforge-char-v1`.
- **Correção implementada:** `backend/training/checkpoint.py` agora compara, para a versão `questforge-char-v1`, os caracteres, a ordem, o tamanho e ambos os mapas de IDs com `FIXED_CHARACTERS`. Divergências geram erro explícito de incompatibilidade com o inventário oficial. Snapshots legados continuam usando a identificação `questforge-char-legacy-dataset-v0` e mantêm a validação compatível anterior.
- **Testes atualizados:** `backend/tests/test_checkpoint.py` valida a aceitação do inventário atual e rejeita snapshots da versão atual com caractere alterado, IDs reordenados ou tamanho incorreto. `backend/tests/test_generation.py` compara os mapas reconstruídos pelo gerador com os mapas do checkpoint legado real.
- **Testes executados e resultados:** Em Python 3.14.4 e PyTorch 2.14.1+cu130, `python -m unittest backend.tests.test_checkpoint.TestCheckpoint.test_current_tokenizer_version_requires_exact_official_inventory backend.tests.test_checkpoint.TestCheckpoint.test_legacy_vocabulary_is_identified_and_rejected_by_new_model backend.tests.test_checkpoint.TestCheckpoint.test_save_load_and_restore_state_cpu_and_cuda -v`: **3 testes aprovados**. `python -m unittest backend.tests.test_generation -v`: **8 testes aprovados**, incluindo CPU, CUDA quando disponível e carregamento/geração com o checkpoint real. `git diff --check`: código 0; mostrou apenas avisos de conversão CRLF do Git.
- **Preservação:** Nenhum treinamento foi iniciado. Os testes usaram checkpoints temporários e apenas leram o checkpoint legado real da iteração 500; nenhum checkpoint existente, peso, texto de missão, lote ou `FIXED_CHARACTERS` foi alterado. O Lote 002 permanece fora do dataset principal e não houve migração de checkpoints.

## Etapa 10.3.8 — Incorporação do Lote 002 ao dataset principal

- **Data:** 25/11/2026.
- **Incorporação e backup:** Antes da alteração, `dataset/quests.txt` tinha 175 missões válidas e `dataset/expansao/lote_002.txt` tinha 25. Os 50 registros passaram pela verificação de oito campos nomeados não vazios e marcador `[FIM]` (nove linhas por registro). Não havia duplicações exatas entre os arquivos nem dentro do conjunto combinado. Foi criada a cópia byte a byte `dataset/quests.txt.bak-antes-lote-002`; em seguida, as 25 missões foram anexadas ao fim do arquivo principal. Os arquivos de origem e metadados foram preservados.
- **Validação final:** `load_quests()` carregou 200 missões; os primeiros 175 registros permaneceram idênticos e os 25 finais correspondem, na ordem, ao Lote 002. O conjunto contém 200 registros únicos. Todas as missões foram codificadas e decodificadas sem perda por `questforge-char-v1` (157 caracteres); total de 75.275 caracteres/tokens e nenhum caractere fora do vocabulário. `prepare_data(file_path=...)` carregou e codificou 180 missões de treino e 20 de validação; todos os tensores são 1D, não vazios, `torch.int64` e dentro do vocabulário.
- **Distribuições atualizadas:** Temas — Contemporâneo 17, Fantasia 48, Ficção Científica 48, Futurista 43, Medieval 44. Tipos — Combate 45, Diplomacia e intriga social 16, Exploração 47, Investigação 47, Sobrevivência 45. Dificuldades — Difícil 67, Fácil 62, Média 71.
- **Testes executados:** Pré-validação de contagem, estrutura, duplicações, inventário e codificação; verificação pós-incorporação de registros e backup; execução de `prepare_data()` no dataset atualizado; `python -m backend.training.test_tokenizer` concluído com código 0 e round-trip aprovado para o dataset principal e Lote 002. Hashes confirmaram que `lote_002.txt`, `lote_002_familias.md` e os dez checkpoints não mudaram. Nenhum treinamento foi iniciado.
- **Observação sobre teste antigo:** `backend/tests/test_prepare_data.py` ainda contém uma expectativa fixa de 175 missões. Não foi executado, pois essa asserção não corresponde ao dataset principal após esta incorporação; o comportamento atual de preparação foi validado diretamente com `prepare_data()`. O teste antigo não foi alterado nesta etapa.
- **Limites:** Nenhuma missão foi criada, nenhum metadado ou lote anterior foi alterado, e não houve mudança no tokenizador, arquitetura, configuração ou checkpoints. O Lote 002 foi incorporado apenas em `dataset/quests.txt`.

## Etapa 10.4 — Expansão final do dataset

- **Data:** 25/11/2026.
- **Entrega:** Criados `lote_003.txt` a `lote_008.txt`, com 50 missões cada, e os seis arquivos de famílias correspondentes. Os 300 registros permanecem fora de `dataset/quests.txt`; os 200 registros existentes foram preservados.
- **Estrutura e metadados:** Validação UTF-8 confirmou 50 registros válidos por lote, cada qual com os oito campos não vazios e `[FIM]` (nove linhas). Cada metadado tem ID ordenado, família única, tema, tipo e dificuldade correspondentes ao registro da mesma posição; total de 300 IDs e famílias novos. Os 500 títulos são únicos.
- **Distribuições:** No corpus projetado de 500, temas: Fantasia 100, Ficção científica 100, Medieval 100, Futurista 100 e Contemporâneo 100. Tipos: Exploração 100, Combate 100, Investigação 100, Sobrevivência 100 e Diplomacia e intriga social 100. Dificuldades: Fácil 178, Média 172 e Difícil 150 (novos lotes: 116, 101 e 83, respectivamente).
- **Resumo dos lotes:** Cada lote contém 50 registros. Dificuldades por lote: 003 (15/21/14), 004 (20/20/10), 005 (19/22/9), 006 (18/17/15), 007 (23/11/16) e 008 (21/10/19), na ordem Fácil/Média/Difícil. A distribuição temática e por tipo compensa as lacunas do conjunto de 200, alcançando exatamente as cotas finais.
- **Comparação narrativa:** Não foram encontradas duplicações exatas. Foram comparados 104.850 pares por Dice de bigramas de palavras nos campos contexto, objetivo, obstáculo e recompensa, após remover palavras funcionais. O maior escore foi 0,0923 entre “O pasto da espécie visitante” e “O jardim de esporos”; revisão do par confirmou conflitos e cadeias de ação diferentes. A medida é uma triagem lexical, não uma prova automática de distinção semântica; os maiores candidatos foram examinados manualmente.
- **Tokenizador:** `questforge-char-v1`, inventário de 157 caracteres; os 300 registros completaram encode/decode sem perda em 120.123 caracteres/tokens. Nenhum caractere fora do vocabulário foi encontrado.
- **Testes executados:** Auditoria Python temporária dos seis lotes (contagem, campos, IDs, unicidade das famílias e concordância dos metadados), comparação de duplicações e títulos, cálculo das distribuições, round-trip integral do tokenizador, `load_quests()` e `prepare_data()` sobre o dataset atual. Resultado: aprovações em todas as verificações; preparação principal retornou 180 amostras de treino e 20 de validação. O script temporário foi removido.
- **Integridade e limites:** `dataset/quests.txt` corresponde ao conteúdo versionado e permanece com 200 missões. Lotes 001 e 002, metadados originais, arquitetura e checkpoints não foram alterados; nenhum treinamento foi iniciado. Os lotes 003–008 não foram incorporados. A distribuição de dificuldade é equilibrada de forma aproximada, com 28 registros de diferença entre Fácil e Difícil.

## Etapa 10.5 — Consolidação do dataset (25/11/2026)

- Incorporados em ordem os lotes 003–008 ao conjunto de 200 registros, sem mudar os 200 registros prévios. Backup byte a byte em `dataset/local-backups/quests_pre_etapa_10_5.txt`, ignorado pelo Git; lotes e metadados preservados.
- Corpus: 500 registros válidos de oito campos e `[FIM]`; 500 títulos únicos, sem duplicações exatas; 100 registros por tema e tipo; dificuldades Fácil 178, Média 172, Difícil 150. `questforge-char-v1` inalterado, 157 caracteres, round-trip completo sem perda em 195.398 caracteres nos registros (196.397 no arquivo com separadores).
- Famílias: F01–F40 do planejamento para os 150 originais; metadados de lotes para os 350 restantes, com códigos qualificados por lote. `dataset/splits_manifest.json` registra Q001–Q500, famílias, categorias, splits, seed-base 20261125, hash e busca determinística de 3.000 ordenações. Divisão 400/50/50; sem sobreposição de registros/famílias. `prepare_data()` expõe treino e validação, nunca teste.
- `prepare_data.py` confirma o hash do dataset antes de usar o manifesto. Testes de preparação passaram em CPU/CUDA. A suite `python -m unittest discover -s backend/tests -v` passou 47 testes. O treino salva snapshots de novas menores losses de validação com nomes exclusivos; checkpoints existentes não são sobrescritos.
- Ambiente: Python 3.14.4 global, PyTorch 2.14.1+cu130 e GTX 1650/CUDA. O `.venv` aponta para Python 3.15.2 inacessível; não reinstalei nem recriei ambiente. Dez checkpoints presentes usam vocab_size 64 e ficaram intactos; pesos não serão migrados.
- Perfil medido (2 iterações): 4 camadas, dimensão 128, 4 cabeças, contexto 384, batch 4: 882.845 parâmetros, pico PyTorch 171,4 MiB, 4,105 s incluindo avaliação/salvamento. Contexto 256: 866.461 parâmetros, 101,44 MiB. Alternativa 3 camadas/contexto128/batch8: 651.805 parâmetros, 67,2 MiB. Missões: média 390,8 chars, mediana 381, P90 500, máximo 676. São medidas curtas, sem extrapolação de duração ou qualidade.
- Nenhum treinamento definitivo foi iniciado. Limitações: sem pytest instalado; validação lexical não prova distinção semântica; interrupção pode perder até um intervalo de checkpoint. Recomendações/comandos: `docs/CONTEXTO_QUESTFORGE.md`.


### Auditoria final (26/11/2026)

- Conferencia final: os 200 registros do backup correspondem aos 200 primeiros registros do corpus; os seis lotes 003-008 correspondem aos 300 registros finais, na ordem. Hash do manifesto, codificacao e distribuicoes permanecem consistentes.
- Suite completa repetida: 47 testes aprovados; teste de preparacao: 10 verificacoes aprovadas, inclusive CUDA. Naquele ponto, nenhum treinamento definitivo havia sido iniciado.
+

## Etapa 11.1 — Treinamento concluído e avaliação generativa preliminar

- **Data:** 26/11/2026. O treinamento foi realizado manualmente no terminal antes desta avaliação e atingiu 2.500/2.500 iterações. Nenhum novo treinamento foi executado aqui.
- **Checkpoint/configuração:** `questforge_best_val_iter_2500.pt` e `questforge_iter_2500.pt`; batch 4, contexto 384, LR 0,0003, avaliações a cada 100 com 25 batches, weight decay 0,01, grad clip 1, seed 42, dropout 0,1, dimensão 128, 4 cabeças, 4 camadas, vocab 157, FP32/AdamW/CUDA. Contagem de parâmetros: 882.845.
- **Losses:** histórico completo de 26 pontos (0–2500) recuperado do checkpoint. Inicial: train 5,2167 / validation 5,2199. Final: 1,6246 / 1,6997. Melhor validation loss: 1,6997 na iteração 2500. Os pesos do checkpoint final e do melhor são idênticos. Otimizador e estados RNG presentes. Versão/mapas do tokenizador confirmados como `questforge-char-v1` com 157 caracteres, iguais ao inventário oficial.
- **Colisões:** os checkpoints legados de 50–500 foram comparados com os blobs do Git, sem divergência; todos usam vocab 64. Nas iterações 100–500, o treino novo foi salvo com sufixo `_001`; os nomes legados foram preservados. Checkpoints 600–2500 usaram nomes livres. Não houve sobrescrita.
- **Dados ausentes:** os checkpoints não armazenam duração total nem histórico de consumo de memória; esses valores não foram inferidos. O histórico de loss, config e métricas recuperadas está em `artifacts/evaluation_preliminar_2026-11-26/`.
- **Geração pareada:** 15 prompts, três por tema, repetidos nas três configurações com seed igual por prompt (45 saídas). Limite de 800 tokens/caracteres novos, janela deslizante do modelo, parada exata em `[FIM]`. Não usei o split de teste. Raw em `generation_raw.jsonl`; prompts e métricas ficam no mesmo diretório.
- **Verificação do gerador:** `python -m unittest backend.tests.test_generation -v` passou 11 testes, incluindo top-k, encerramento em `[FIM]`, modo de avaliação e tokenizador do checkpoint novo. A suíte completa não foi repetida nesta etapa porque inclui testes que executam treinamento/backward, proibidos nesta solicitação.
- **Completude estrita (corrigida na Etapa 11.2):** campos únicos, ordenados, não vazios, sem conteúdo extra e final `[FIM]`: temperatura/top-k 0,5/10 = 10/15 (66,67%); 0,7/20 = 11/15 (73,33%); 0,9/40 = 9/15 (60%). As 45 encerraram com `[FIM]`; zero duplicações exatas/títulos repetidos.
- **Qualidade:** inspeção qualitativa encontrou pseudopalavras, texto majoritariamente ininteligível, tags quebradas, baixa coerência e objetivos não verificáveis em todas as configurações. 0,7/top-k 20 é a melhor apenas na estrutura. Dice médio de bigramas contra treino: 0,056/0,065/0,068; máximo: 0,112/0,133/0,118. Essa medida é triagem lexical, não avaliação semântica. Exemplos literais e parecer estão em `artifacts/evaluation_preliminar_2026-11-26/qualitative_review.md`.
- **Conclusão:** modelo não está pronto para integração à interface. Não recomendo outro treinamento antes de investigar a discrepância entre loss e geração; nenhuma amostra ou missão foi corrigida.

## Etapa 11.2 — Diagnóstico generativo e decisão sobre continuação (26/11/2026)

- Auditoria estática confirmou alinhamento `x=q[start:start+block]` / `y=q[start+1:start+block+1]`, deslocamento autorregressivo, máscara causal, cross-entropy, escala por temperatura, top-k e janela deslizante. O carregador põe o modelo em `eval()` e reconstrói o tokenizador a partir do checkpoint. Testes de inferência: 17 aprovados; não foi executado backward.
- **Falha fundamental na cobertura de dados:** com `block_size=384`, `get_batch()` filtra registros com menos de 385 caracteres. Isso excluiu 216/400 missões de treino (54%) e 25/50 de validação (50%). Comprimentos: treino mediana 378 (mín. 283); validação mediana 390 (mín. 290). A loss de validação usada para selecionar checkpoints também ignora metade dos registros. Por autorização explícita da Etapa 11.2, a continuação foi suspensa; iterações adicionais: zero. Corrigir o protocolo de amostragem/avaliação e reavaliar é pré-requisito para qualquer continuação.
- A avaliação teacher-forced sobre todos os registros de treino/validação, em blocos contíguos de até 384 caracteres (contexto reinicia em cada bloco), mediu loss/accuracy top-1: treino 1,6473 / 50,45%; validação 1,6737 / 49,29%. Loss média por tags estruturais: 0,4222 treino / 0,4389 validação; por campos narrativos, aproximadamente 2,14–2,44 / 2,17–2,37. Isso localiza a lacuna no texto narrativo, apesar do bom aprendizado das tags; avaliação não inclui o split de teste.
- Revisão do validador revelou que as métricas estruturais anteriormente publicadas contavam casos com linhas adicionais/tag quebrada como completos. Com validador estrito (oito linhas de campo na ordem, valores não vazios e `[FIM]` na nona linha, sem linhas adicionais nem colchetes em valores), os números corretos da Etapa 11.1 são 10/15 (66,67%) em 0,5/top-k 10; 11/15 (73,33%) em 0,7/top-k 20; 9/15 (60%) em 0,9/top-k 40. Métricas corrigidas em `artifacts/evaluation_preliminar_2026-11-26/generation_metrics.json`; isso substitui os números antigos na revisão qualitativa/contexto.
- Foram definidos quatro prompts pareados (continuação de palavra, frase em português, missão parcial e cabeçalho), sete samplers (greedy e temperaturas 0,2/0,3/0,5/0,7 com top-k variado), mesma seed por prompt e sampler, checkpoint 2500, até 500 novos caracteres, parada em `[FIM]`. As saídas brutas e diagnóstico estão em `artifacts/diagnostico_geracao_2026-11-26/`. Amostras derivadas de treino/validação apenas; teste reservado não foi aberto.
- A limitação de capacidade linguística foi corroborada por loss narrativa alta e amostras com pseudopalavras, repetições/frases sem sentido e baixa coerência. A mudança de sampler afeta forma e diversidade, mas não corrige a formação de palavras; nenhuma configuração torna o modelo apto à interface. A escolha de parâmetros é apenas exploratória, sem candidato linguisticamente aceitável.
- Nenhum dataset, mapa do tokenizador, arquitetura ou checkpoint foi alterado. Não houve treinamento adicional, instalação, commit ou push. Resultados recuperáveis e saídas brutas ficam no diretório exclusivo acima.

## Etapa 11.3 — Cobertura corrigida e novo treinamento (26/11/2026)

- **Correção:** `get_batch()` agora amostra uniformemente missões que tenham ao menos uma transição; missões curtas são completadas à direita com ID de vocabulário válido 0. O target usa `-100` apenas depois das transições reais, e a cross-entropy ignora esse ID. O ID 0 continua válido quando aparece como caractere real. Missões longas seguem amostradas por janela aleatória limitada a 384 transições. Não há mistura entre missões; a amostragem por registro reduz a dominância de missões longas.
- **Avaliação determinística:** percorre cada transição prevista exatamente uma vez em chunks contíguos de até 384, com contexto reiniciado nas fronteiras dos chunks, sem cruzar registros. A loss total é soma de losses por target válido dividida pelo número total de targets; padding não entra. Avalia todos os registros de treino e validação, incluindo registros longos, e agrega loss/top-1 por tags, delimitadores e campos.
- **Testes:** `python -m unittest discover -s backend/tests -v` — 63 aprovados, incluindo CPU/CUDA, curto/igual/maior que contexto, ID de padding real, equivalência de logits/loss, cobertura e targets, determinismo, checkpoints e geração. Foi necessário ajustar telemetria para manter equivalência da retomada determinística; contadores de amostragem ficam fora do histórico de losses.
- **Referência anterior sob protocolo novo:** checkpoint anterior 2500: loss train/val 1,6473/1,6737; 400 registros e 155.049 transições no treino; 50 e 20.037 na validação. Esse cálculo é determinístico e cobre os splits inteiros; não é comparado diretamente às losses antigas por amostragem parcial.
- **Novo treino do zero:** MiniGPT 882.845 parâmetros, vocab 157, dimensão 128, 4 camadas/cabeças, contexto 384, batch 4, LR 0,0003, dropout 0,1, weight decay 0,01, clipping 1, seed 42, AdamW, FP32, CUDA. Avaliação completa em 0/2500/5000/7500/10000; snapshots periódicos a cada 500 em `checkpoints/etapa_11_3_2026-11-26/`. Treinadas 10.000 iterações, sem carregar pesos anteriores. Loss train/val: 0: 5,2165/5,2122; 2500: 1,5497/1,6749; 5000: 1,3589/1,6295; 7500: 1,2152/1,6395; 10000: 1,1004/1,6318. Melhor val completa em 5000; o checkpoint candidato é `questforge_best_val_iter_5000.pt`.
- **Cobertura efetiva:** todos os 400 registros de treino foram observados até cada marco. Em 10.000 iterações houve 40.000 sorteios de missões e 14.234.466 targets reais processados. A avaliação determinística cobriu 400/400 missões de treino e 50/50 de validação, sem contar targets duas vezes. O teste permaneceu intocado.
- **Tempo/memória:** 342,54 s de treino (inclui avaliações e gravações; média 0,0343 s/iteração). Gerações comparativas: 474,11 s adicionais. Pico CUDA alocado observado: 185.620.992 bytes (177,02 MiB). Checkpoints incluem AdamW/RNG; 23 arquivos do diretório exclusivo foram carregados e validados. Checkpoints antigos permaneceram fora desse diretório e intactos.
- **Geração comparativa:** nos marcos 2500/5000/7500/10000, as completudes estritas agregadas de 45 saídas foram 41/45 (91,1%), 42/45 (93,3%), 44/45 (97,8%) e 43/45 (95,6%); referência antiga: 30/45 (66,7%). Todas as saídas novas terminaram em `[FIM]` e não houve duplicação exata/título repetido por configuração. Os mesmos prompts/seeds e samplers (0,5/k10, 0,7/k20, 0,9/k40), limite 800 e conjunto treino/validação foram usados.
- **Qualidade e seleção:** os textos ficaram estruturalmente melhores, com alguns fragmentos/títulos legíveis, mas contexto, objetivo, obstáculo e recompensa ainda contêm muitas pseudopalavras e não sustentam narrativa coerente ou ação verificável. Similaridade lexical por Dice de bigramas de palavras aumentou contra treino; sem duplicatas exatas, porém é sinal para monitorar possível memorização, não prova de cópia. O checkpoint de 5000 é o melhor candidato por validação, mas o modelo não está pronto para a interface.
- CSV, JSON, amostras brutas, cobertura, comparação, revisão qualitativa e gráficos estão em `artifacts/etapa_11_3_2026-11-26/`. Nenhum dataset/tokenizador/arquitetura foi alterado; sem instalação, commit ou push.

## Etapa 11.4 — BPE literário e especialização (26/11/2026)

- **Corpus:** script `backend/training/literature_corpus.py` processou recursivamente 162 TXT; detectou 81 obras únicas e 81 cópias exatas. Encoding Windows-1252 em 81 obras. Após limpeza documentada e não destrutiva: 3.805.817 palavras, 22.767.038 caracteres e 23.327.000 bytes. Split por obra completa: 69 treino/12 validação; nenhuma obra ou missão de teste foi usada. Os originais e as 50 missões de teste foram preservados.
- **Tokenizador:** criado `questforge-byte-bpe-v1`, byte fallback UTF-8, nove tokens estruturais atômicos, snapshots reconstruíveis. Benchmarks de 2.048/4.096/8.192 tokens mediram compressão; selecionado 4.096. Testes verificaram Unicode, round-trip, determinismo e reconstrução via checkpoint.
- **Modelo e treinamento:** MiniGPT próprio, 5.857.280 parâmetros, 256 dimensões, 6 camadas, 8 cabeças, contexto 256, batch 4, embeddings tied, FP32, AdamW, CUDA. Retomado de checkpoints próprios até 10.000 passos globais; melhor validação literária 4,5572 no passo 10.000; treino 4,3667. Foram 10.240.000 slots-alvo nominais. Replay determinístico encontrou 81,53% de cobertura única das transições de treino e todas as 69 obras amostradas. O checkpoint do passo 120 ainda não guardava RNG do sampler: a retomada repetiu os primeiros 122.880 alvos nominais; checkpoints posteriores conferem com o replay. O registro está em `pretraining_sampling_coverage.json`.
- **Especialização:** pesos do checkpoint de melhor validação foram preservados e continuados por 2.000 atualizações a LR 3e-5, mascarando a loss do prompt até `[TITULO]`. 400/400 missões amostradas; 83,65% dos targets narrativos únicos cobertos. Validação de missões 3,4302; validação literária subiu de 4,5572 para 5,4489. Houve uma tentativa anterior selecionada incorretamente pelo timestamp (checkpoint literário passo60), preservada em outra pasta e excluída da seleção final; seleção correta passou a usar mínimo de loss registrada.
- **Benchmark:** GTX 1650, batch2/4/8 tied FP32 = 16.031/20.256/23.221 tokens/s sintéticos; pico 232,6/375,9/662,6 MB. Untied batch4: +1.048.576 parâmetros e diferença de throughput pequena no teste curto. FP16 autocast foi mais lento (8.062 tokens/s); manteve-se FP32/batch4 por margem e estabilidade.
- **Geração pareada:** 25 prompts × 3 samplers × 2 modelos; seeds iguais, 150 saídas brutas, teto 800 e parada `[FIM]`. BPE completude estrita: 13/25, 12/25, 16/25 para (0,5/k10), (0,7/k20), (0,9/k40); modelo por caracteres: 21/25, 22/25, 19/25. O BPE terminou em `[FIM]` em 25/25 por sampler, porém repetiu títulos em 20/25, 19/25 e 17/25 e continuou com pseudopalavras, baixa coerência e objetivos pouco verificáveis. Sem cópias exatas de título/corpo do treino. Nenhum sampler aprovado qualitativamente.
- **Implementação e verificação:** checkpoint BPE carregado em `eval()` sem dataset/corpus no caminho de inferência; CLI offline em `backend/generation/bpe_cli.py`. Suite completa: 69 testes aprovados. Gráfico, históricos, configs, métricas, corpus manifest e saídas brutas em `artifacts/etapa_11_4_2026-11-26/`.
- **Conclusão:** não integrar ainda. Mais passos sem corrigir o aprendizado de formato/coerência não são recomendados. Reestruturar o protocolo de especialização e avaliar outra vez antes de considerar abrir o split de teste. Nenhuma dependência foi instalada e nenhum commit/push foi feito.


## 27/11/2026 — Etapa 12: planejador neuro-simbólico offline

- Implementados `backend/hybrid/knowledge_base.py`, `context_interpreter.py`, `neural_model.py`, `constraints.py`, `realization.py`, `validation.py`, `generator.py`, `cli.py` e `run_experiment.py`; MiniGPTs preservados.
- Interpretador com atributos combináveis, preservação de tema/tipo livres e aviso para termos não reconhecidos. Base autoral com esquemas e relações reutilizáveis, sem missões completas. Um plano alimenta contexto, objetivo, obstáculo, recompensa e validador.
- MLP 20→48→48→10, 3.850 parâmetros, cross-entropy/AdamW. Rótulos fracos extraídos do primeiro verbo do objetivo. Um treino de 240 épocas, seed 20261128, CUDA, 400 train + 50 val; menor val loss na época 8. Sem acesso ao test nem retreino.
- Acurácia de validação 62% vs 48% classe majoritária e 0% pesos aleatórios. Após identificar vazamento de rótulo no v1 (objetivo/obstáculo nas entradas), ele foi preservado como descartado. O v2 exclui esses campos: loss train 2,2226→0,6108, melhor val 1,2507 na época 8 e val final 2,6423, ainda com sobreajuste.
- Avaliação pareada de 300 solicitações por método (900 saídas): estrutura e preservação de entrada em 100%; 248/300 missões únicas e 52 duplicações exatas no neural. Verificabilidade é heurística, não avaliação semântica independente. Amostras inadequadas anteriores e as 30 de revisão preservadas.
- CLI validada no PowerShell; suíte completa: 79 testes. Duração de 2,668 s e pico CUDA de 17.457.664 bytes recuperados dos artefatos. Sem dependências, commit ou push.
- Parecer: funcional para demonstração e integração experimental opt-in; não recomendado como gerador padrão sem revisão humana por repetição e fórmulas genéricas.

## 27/11/2026 — Etapa 12.1: conhecimento contextual extensível

- Diagnóstico: o interpretador anterior reconhecia poucos termos e sete eixos genéricos; a realização usava alvos, conflitos, obstáculos e recompensas abstraídos por intenção. O corpus `dataset/external/brazilian_literature` não era consumido pela geração; a Etapa 12 usou o corpus de missões `dataset/quests.txt` para supervisionar intenções.
- Criada base JSON extensível `backend/hybrid/world_knowledge.json`, de autoria QuestForge, com 15 perfis exemplares, 316 conceitos e 301 relações tipadas em seis famílias. Perfis cobrem celebrações, esporte, educação, música/arte, cinema, agricultura/natureza, saúde, culinária/comércio, navegação, mitologia, terror/mistério, tecnologia, espaço, mundos submarinos e viagens/cotidiano. Não constituem lista fechada.
- Interpretador agora faz correspondência normalizada, ignora acentos, combina perfis e associa papéis, lugares, objetos, eventos e riscos. O gerador usa essas entidades para contextualizar alvo/conflito; o planejador v2 segue escolhendo a intenção e o checkpoint permaneceu intacto. Universos sem correspondência mantêm o fallback e não são declarados compreendidos.
- Pesquisa externa: nenhum texto de jogos foi incorporado por direitos não confirmados/copyright; Wikidata estruturado tem CC0, mas nenhum dump/subconjunto foi baixado nesta implementação. Literatura Kaggle existente permaneceu inalterada. Fontes e decisão constam no relatório da Etapa 12.1.
- Comparação offline pareada: 200 prompts × 2 versões, mesmas seeds; 100% de validação estrutural em ambas. Ativação de perfil: 0/200 antes e 190/200 depois. Missões únicas 200/200 em ambas; títulos distintos: 174 antes, 166 depois; média 0,74 ms vs 2,93 ms. A métrica de ativação não mede coerência semântica; diversidade de títulos caiu e requer trabalho.
- Testes unitários direcionados: 3 aprovados, sem treinamento/backward. Checkpoint v2, dataset principal, manifesto, teste reservado e corpus literário preservados.


## Etapa 12.2 ? refinamento causal

O alvo agora e derivado do risco pareado, sem sorteio independente. O realizador le trigger, target, obstacle e reward do plano causal; titulos derivam de evento/alvo e recompensas sao apresentadas apos a condicao de sucesso. Su?te completa: 86 testes aprovados. Avaliacao local: 100/100 atendidos e estrutural/causal formalmente validos; 51 missoes e 44 titulos distintos, portanto repeticao continua alta. Nenhum treino/checkpoint/dataset foi alterado. Artefatos em `artifacts/etapa_12_2_2026-11-27/`.

## Etapa 12.3 - representação semântica e realização textual

A realização passou a construir alvos nominais concretos, objetivos e condições de sucesso por intenção, títulos curtos e recompensas concedidas somente após a conclusão. O plano causal agora registra estado da entidade, evento, local, causa, ação, alvo da ação, finalidade e condição que libera a recompensa. A seleção de intenção tem alternativas compatíveis para os tipos Proteção e Reparo; descrições personalizadas podem fornecer a entidade-alvo quando ela é identificável.

A comparação foi repetida com 100 solicitações e os mesmos prompts/seeds da Etapa 12.2, usando checkpoints/hybrid/narrative_planner_best_v2.pt. Resultado: 100 atendidas, 0 rejeitadas; 100/100 estruturalmente completas com [FIM]; 100/100 aceitas pelo validador causal; 74 missões distintas e 52 títulos distintos, acima das 51 e 44 anteriores. A heurística de frases regressivas sinalizou 0 saídas e os 100 textos preservaram caracteres acentuados.

A avaliação humana de dez exemplos foi separada das contagens automatizadas. Os exemplos agora vinculam melhor a ação ao problema, mas ainda apresentam fórmulas reutilizadas para obstáculos e recompensas, e alguns objetivos de localização podem ser redundantes quando a entidade já é conhecida. Ver artifacts/etapa_12_3_2026-11-27/.

A suíte completa passou: 91 testes. Os testes da suíte incluem rotinas pequenas de treino sintético em diretórios temporários; nenhum treinamento definitivo foi executado e nenhum checkpoint ou dataset original foi alterado. O conjunto de teste reservado não foi utilizado.

Nota de comparabilidade da Etapa 12.3: o arquivo bruto da Etapa 12.2 registra prompts e seeds, mas nao identifica o checkpoint; a comparacao de diversidade manteve os inputs pareados, embora a identidade exata do modelo anterior nao possa ser confirmada.

## Etapa 13 — Docker para inferência

## 28/11/2026 — Etapa 13.1: correção dos imports no container

Diagnóstico: o container inicialmente não tinha `backend.generation.validation`, importado por `backend/hybrid/validation.py`. A importação do pacote executa `backend/generation/__init__.py` e importa `generation.generator`, que transitivamente carrega `backend/training/checkpoint.py`, config/tokenizer e o pacote `backend/model`. Incluídos no Dockerfile os módulos internos exatos dessa cadeia; datasets/corpus e scripts não relacionados não entram na imagem.

O aviso de NumPy veio da wheel CPU do PyTorch sem NumPy instalado. Embora o gerador não use NumPy diretamente, foi fixado NumPy 2.2.6 com wheel compatível com CPython 3.12/Linux, além de `torch==2.14.1+cpu`. `docker compose config` validou rede `none`, filesystem somente leitura, ausência de portas e serviço interativo. Build sem cache concluído; imagem `questforgeai:etapa13`, ID `sha256:55d5cbd4199005608edfcaf98d937f3cc4aa43b07082dd10c93a725019a46d34`, 309.036.937 bytes.

Teste dentro do Compose/rede isolada: Python 3.12.12, torch 2.14.1+cpu, NumPy 2.2.6, CUDA indisponível; checkpoint v2 carregado em CPU, `eval()` verdadeiro, 3.850 parâmetros e imports concluídos sem erros ou aviso de NumPy. Cinco gerações (Fantasia, Terror psicológico, Cyberpunk, Pirataria e universo submarino personalizado) encerraram com exit 0, estrutura, `[FIM]` e acentos. Saídas brutas e resumo em `artifacts/etapa_13_1_2026-11-28/`. A inspeção também confirmou problemas narrativos, sem corrigir as missões: redundância de título, conteúdo genérico, alvo desalinhado e erro de concordância. Não houve treino, alteração de checkpoint/dataset/arquitetura, instalação no Windows, commit ou push.

## Etapa 14 — API local do QuestForgeAI (28/11/2026)

Foi criada uma API HTTP local em `backend/api/`, reutilizando o gerador híbrido v2 e o checkpoint oficial já empacotado. A aplicação carrega o checkpoint e a base simbólica no início do processo, usa CPU, mantém o planejador em `eval()` e executa inferência sob `torch.inference_mode()` com sincronização para chamadas concorrentes. Endpoints: `GET /health`, `GET /api/v1/model/info`, `POST /api/v1/missions/generate` e `GET /openapi.json`. O Swagger UI foi desativado para evitar dependência de CDN; o contrato OpenAPI permanece local.

O Compose mantém o serviço CLI no perfil `cli` com rede `none`, acrescenta `questforge-api` apenas na rede Docker interna e publica o gateway em `127.0.0.1:8000`. O gateway só pode abrir conexões de saída para o backend interno e roda como UID 10001 depois de configurar o firewall. Testes de conexão externa foram bloqueados no backend e no gateway. O JSON do gateway declara UTF-8 para evitar que clientes PowerShell legados interpretem acentos pela página de código do Windows.

Validação em Docker Desktop/WSL: imagem `questforgeai:etapa13`, ID `sha256:70a78b820eba7b5d47134c8fbf8424da6b7aadd2e73534a8c6c2b444f5e5229b`, 315.772.070 bytes. Runtime: Python 3.12.12, PyTorch 2.14.1+cpu, NumPy 2.2.6, FastAPI 0.165.0, Pydantic 2.14.4, Uvicorn 0.55.0; 3.850 parâmetros, checkpoint v2 em CPU. Foram atendidos cinco pedidos HTTP (Fantasia, Festas, Terror psicológico, Cyberpunk e universo submarino personalizado); todos retornaram oito campos e passaram a validação estrutural/causal declarada pela API. Suíte local: 92 testes executados, 91 passaram e um teste da API foi ignorado por depender das bibliotecas disponíveis somente na imagem. Dentro da imagem, os seis testes da API passaram. As cinco respostas HTTP brutas estão em `artifacts/etapa_14_2026-11-28/http_requests.json`.

Os testes confirmam integração, serialização e isolamento, mas não certificam qualidade semântica. A inspeção dos exemplos ainda mostra fórmulas repetidas e casos em que o tema pedido não se reflete claramente no evento ou alvo. A API é uma interface local experimental, e as missões precisam de revisão antes de uso como conteúdo final. Nenhum treinamento definitivo foi executado, e nenhum checkpoint/dataset foi alterado. A suíte geral inclui pequenos testes sintéticos de treino em diretórios temporários; não foram usados para atualizar pesos do modelo do projeto. Nenhum commit ou push foi realizado.

## Etapa 15 — Interface local do QuestForgeAI (28/11/2026)

Foi criada uma interface responsiva em HTML, CSS e JavaScript sem framework ou dependências de frontend. A escolha evita uma cadeia de instalação/build para uma aplicação pequena e mantém os arquivos servidos localmente, sem CDN, fontes remotas ou telemetria. O gateway da Etapa 14 entrega `/` e os três arquivos estáticos permitidos, além de encaminhar `/health`, `/api/v1/model/info`, `/api/v1/missions/generate` e `/openapi.json` ao backend. Navegador e API compartilham `http://localhost:8000`.

O frontend implementa gerador com campos livres e limites da API, descrição/universo/restrições, lote de até cinco, seed de 63 bits, estado real de saúde, informações do modelo, resultados, cópia, exportação TXT/JSON, repetição com seed e nova variação, além de histórico local limitado a 50 entradas com pesquisa, filtro, reabertura e exclusão. A CSP permite somente ativos e conexões da própria origem. A imagem `questforgeai:etapa15` tem 315.930.630 bytes e mantém o checkpoint v2 SHA-256 `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`.

Validação: build/Compose concluídos; sete solicitações HTTP reais (Fantasia medieval, Cyberpunk, Terror psicológico, Futebol, organização de festivais, civilização submarina e universo personalizado) foram atendidas e retornaram os oito campos. Lote de cinco retornou cinco seeds sequenciais; repetir prompt/seed reproduziu a resposta; entrada inválida retornou HTTP 422. Suíte do projeto: 92 testes executados, 91 aprovados e um teste da API ignorado no host; os seis testes da API passaram na imagem. CLI anterior executada com sucesso no perfil `cli` e rede `none`. Os testes de saída externa foram bloqueados no backend e no gateway. Saídas e metadados estão em `artifacts/etapa_15_2026-11-28/`.

Chrome confirmou visualmente o indicador real, formulário, geração de duas missões, histórico local, filtro, reabertura e página Sobre com 3.850 parâmetros e CPU. A inspeção também confirma que a narrativa continua experimental: os validadores formais não medem qualidade; exemplos podem conter alvos ou linguagem genéricos. Nenhum treinamento definitivo, alteração de checkpoint/dataset, commit ou push ocorreu. Os testes unitários gerais incluem pequenos treinos sintéticos em diretórios temporários.

## Etapa 15.1 — interpretação contextual e diversidade narrativa (28/11/2026)

- Reproduzida a falha de Corredor na versão anterior: sem campos avançados residuais, a API preservava o contexto literal, mas gerava objetivo procedural genérico; com universo/restrições do exemplo ainda preenchidos, introduzia a navegadora submarina, cristais e habitats. O payload histórico original não estava disponível, portanto a reprodução controlada e sua limitação estão documentadas.
- Diagnóstico da repetição em Futebol: o conflito de perda de acesso a equipamento apareceu em 100/100 entradas da linha de base, apesar de tipos/intenções variadas; o gargalo observado foi o seletor/compositor simbólico e sua base de quadros, não os pesos do v2.
- Ajustados interpretador, extrator factual, plano semântico, realização, validação, perfis/quadros e estado do formulário para preservar fatos explícitos, tipos e restrições. Adicionados 57 quadros em 15 domínios. O parser cobre também objetos sem artigo, desaparecimento, perda, disputa, voz passiva e mediação livre.
- Comparação pareada, mesmo checkpoint e seeds: Futebol teve conflitos distintos de 1 para 24, esqueletos de 18 para 80 e alvos centrais de equipamento de 91 para 3. No geral, preservação da descrição em objetivo foi de 1/90 para 90/90 e aderência lexical de tipo de 29/100 para 100/100, mas repetição por esqueleto aumentou de 52% para 86%. A diversidade geral fica pendente e está apresentada como regressão nesse critério.
- Testes: 106 passaram, 1 ignorado; seis testes da API passaram em Docker. Imagem final questforgeai:etapa15, 315.872.386 bytes; API e gateway saudáveis. CLI executada; rede externa bloqueada (connect_ex 101); hash do checkpoint inalterado. Cinco respostas API coincidiram exatamente com execução local sob as mesmas entradas/seeds.
- A inspeção visual automatizada ficou bloqueada pelo host CUA indisponível; HTML/JS/CSS serviram HTTP 200 e o JavaScript passou node --check. Exportação, cópia, histórico visual, mobile e console ainda precisam de inspeção manual.
- Relatório e artefatos: docs/ETAPA_15_1_COERENCIA_E_DIVERSIDADE.md e artifacts/etapa_15_1_2026-11-28/. Sem treinamento definitivo, dataset modificado, commit ou push.
## Etapa 15.2 — experimento de condicionamento neural (28/11/2026)

- Inspecionados MiniGPT BPE, tokenizador, checkpoints e geração ativa. O MiniGPT de 5.857.280 parâmetros teve 10.000 passos de pré-treinamento e 2.000 de especialização; o dataset de missões tem 400 treino, 50 validação e 50 teste reservado. O modelo é um decoder de próximo token e não recebeu pares de solicitação livre e missão-alvo com descrição independente.
- O planejador v2 de 3.850 parâmetros foi comparado em modos neural, pesos aleatórios e uniforme em 12 solicitações. Houve 36 execuções bem-sucedidas; a intenção treinada diferiu da uniforme em 7/12 e dos pesos aleatórios em 4/12. A rede influencia a escolha da intenção, enquanto título e prosa continuam simbólicos.
- Derivados 400 pares de treino e 50 de validação com instrução de tema/tipo/dificuldade, sem fabricar descrições a partir das respostas. O piloto MiniGPT utilizou CUDA/FP32, batch 4, block 256, LR 1e-5 e seed 152027. Até 600 passos, 60,15 s, pico 400.357.888 bytes, gradientes não nulos; checkpoint experimental selecionado no passo 525.
- Na loss condicionada, validação foi de 3,6392 para 3,4235 no checkpoint selecionado. A comparação pareada de 12 prompts/seeds, temperature 0,7 e top-k 20 obteve 0/12 versus 3/12 missões estruturalmente completas; `[FIM]` apareceu em 12/12 nos dois modelos. A qualidade narrativa permaneceu insuficiente: Matemática ignorou professor/matemática, Futebol/Sabotagem não virou sabotagem coerente, e o universo submarino produziu somente título e fim. Resultados são avaliação qualitativa e contagem estrutural, não medida de criatividade.
- O modo neural experimental não foi integrado a backend, API, frontend, CLI de produção ou Docker. O gerador estável da Etapa 15.1 foi preservado. CPU carregou o checkpoint e gerou localmente; saída reproduzível por seed foi confirmada dentro do mesmo dispositivo, com diferenças CPU/CUDA.
- Evidências: docs/ETAPA_15_2_GERACAO_NEURAL_CONDICIONADA.md e artifacts/etapa_15_2_2026-11-29/. Dataset e splits, checkpoints oficiais, tokenizer, arquitetura, dependências, app e imagem Docker não foram modificados. Não houve instalação, download, commit ou push.


## Etapa 15.3 — dataset condicionado e ajuste supervisionado (28/11/2026)

- Auditoria: nenhum dos 50 registros reservados de teste foi derivado ou usado. Foram usados 400 registros de treino e 50 de validação, em 307/43 famílias. Duas formulações curtas por pedido geraram 800/100 pares, mas 400/50 respostas únicas. Descrições, universos e restrições permaneceram vazios para evitar vazamento; nenhum dataset externo ou alvo simbólico foi usado.
- Implementados codificação sem truncamento, deslocamento causal e máscara da loss para resposta/padding; quatro testes dedicados passaram. Probe em oito exemplos e 60 passos: loss 1,9008 para 1,3089, com gradientes válidos; estado descartado sem salvar.
- Comparação, na validação condicionada com o formato corrigido: piloto 15.2 3,4235; especialização v3 3,6376; pré-treino 6,1693. Piloto selecionado para ajuste. Os valores preliminares da primeira serialização com `[TITULO]` duplicado foram descartados.
- A inspeção detectou `[TITULO]` duplicado no limite prompt/alvo na primeira execução; ela foi descartada. Pares e ajuste corrigidos foram isolados em `artifacts/etapa_15_3_2026-11-29/corrected/`.
- Ajuste corrigido: MiniGPT BPE, 5.857.280 parâmetros, janela 256, CUDA/FP32, batch 4, AdamW LR 5e-6, seed 153015, 1.000 passos. Loss de validação 3,4235 para 3,4043; 388.965 tokens supervisionados; 77,77 s; pico VRAM 422.842.880 bytes. Comprimento máximo 251 tokens, sem truncamento.
- Bateria pareada de 12 pedidos/seeds: completude estrita 0/12 na especialização, 4/12 no piloto 15.2 reproduzido em CPU e 1/12 no candidato 15.3; `[FIM]` em 12/12. Sete mudanças individuais de entrada mudaram o texto, sem provar aderência semântica. Casos exatos Matemática/Corredor/Futebol: candidato 1/3 estrutural, 15.1 3/3 estrutural/causal; a missão de Matemática 15.1 ainda ficou genérica.
- Suíte: 111 testes descobertos, 110 passaram e um teste de API foi ignorado no host por exigir dependências do container. Decisão: não integrar; manter 15.1 como padrão. Nenhum dataset/tokenizer/checkpoint oficial ou da 15.2, API/frontend/Docker alterado. Sem download, instalação, commit ou push.
- Relatório: `docs/ETAPA_15_3_TREINAMENTO_SUPERVISIONADO.md`. Checkpoints redundantes intermediários removidos; mantido o candidato corrigido selecionado.


## Etapa 15.4 — geração neural sequencial e avaliação (29/11/2026)

- Auditoria encontrou 400 missões de treino e 50 de validação, mas nenhum par independente de descrição do usuário e missão-alvo. Derivados 2.000/250 exemplos de campo; modo combinado adicionou 400/50 alvos completos, sem tocar os 50 exemplos reservados de teste e sem criar histórias artificiais.
- MiniGPT BPE, 5.857.280 parâmetros, janela 256, AdamW, batch 4, LR 5e-6, seed 154041, CUDA/FP32. 500 passos em cada variante: validação 4,1411 → 3,6181 (campos; 58,28 s; pico 446.515.712 B) e 3,8467 → 3,5631 (combinado; 65,50 s; pico 470.111.744 B). Checkpoints experimentais isolados em `artifacts/etapa_15_4_2026-11-29/checkpoints/`; hashes e configs no relatério.
- Bateria pareada de 12 pedidos/seeds: 15.2 completou estruturalmente 1/12, 15.3 2/12, candidatos 15.4 0/12 em ambos; o gerador 15.1 passou a validação estrutural em 12/12 (isso não — nota automática de qualidade). Os campos sequenciais mostraram texto fragmentado, tags repetidas e erro de janela em 6/12 (10/12 no combinado). Saídas preservadas sem correção em `raw_generations.json`.
- O helper experimental foi protegido contra parada somente no marcador esperado; agora detecta o marcador estrutural completo inesperado e preserva-o no bruto. Teste dedicado passou. Esse ajuste não foi usado para substituir a bateria histórica e não promove os modelos. Gráfico: `validation_loss.png`.
- Suíte: 114 descobertos, 113 aprovados, 1 ignorado (dependências de API do container). Recomenda-se não treinar novamente com os mesmos dados; primeiro construir corpus independente de pedidos/descrições e missões alinhadas. A aplicação permanece na Etapa 15.1. Nenhum dataset/tokenizador/checkpoint oficial foi alterado, nem houve commit/push. Relatério: `docs/ETAPA_15_4_GERACAO_NEURAL_SEQUENCIAL.md`.
- Etapa 17.1.1: confirmado o resultado parcial reportado pelo usuário (25.000 examinados, 76 aceitos, 75.108 tokens, 94.596.622 bytes, 304,26 s, 0,304% de aproveitamento). `max-documents=25000` era limite do acumulado e impedia continuar repetindo a chamada; passou a limitar cada execução. 18.930 linhas haviam sido descartadas pela regra rígida de ID, sem preservar seus conteúdos. O cartão mostra IDs de 52 caracteres e exemplo Common Crawl, mas não documenta unicidade; não se pode determinar retrospectivamente quantas linhas com ID repetido tinham texto distinto. A iteração produziu exatamente 3.125 linhas em cada um dos oito shards, somando 25.000; revisão do código não detectou erro evidente. Um teste integrado agora confirma retomada por execução e retenção de conteúdos distintos com mesmo ID. IDs agora são metadados; duplicação exige URL canônica ou hash igual. Foi feito backup de `acquisition_state`, snapshot e métrica; os 76 candidatos ficaram byte a byte inalterados (SHA-256 `5044b50059579a148fc25773d9294115d14e2efad7dfffb32f579c0aa72b3f59`) e os primeiros 25 mil offsets foram marcados para replay. Detector PII comparativo: padrão antigo de telefone/CPF era amplo; o novo exige CPF válido e telefone contextual/formatado. Os 76 candidatos aceitos passaram pelos detectores antigo/novo (0 PII), mas falsos positivos nas 2.662 rejeições não podem ser contados sem o texto descartado. A próxima retomada mede ambos em paralelo; U+FFFD/NUL também são separados. Cache HTTP cresceu de 2 para 16 blocos/shard (economia de tráfego ainda não medida), progresso terminal a cada 500 registros. 16 testes específicos passaram; rede indisponível no host impediu nova aquisição. Suíte completa: 130 descobertos, 129 aprovados, 1 ignorado. Testes gerais incluem passos de treino sintético em temporários, sem uso de ClassiCC ou atualização de pesos do projeto. Licença ainda não verificada, corpus isolado em quarentena. Relatório comparativo: `artifacts/etapa_17_1_2026-11-29/audit_comparison_17_1_1.json`.


## Etapa 17.5 — preparação integrada piloto dos corpora V4 (29/11/2026)

- Criado `experiments/prepare_v4_corpora.py`: leitura PyArrow em batches e Historinhas em streaming, normalização Unicode, limpeza local de HTML/entidades/referências, heurística portuguesa, filtros conservadores de PII, deduplicação exata e SimHash LSH para narrativas. Há limites por fonte, progresso e retomada. O Aya usa o código de idioma real `por`; e-mails editoriais são redigidos pelo leitor sem modificar o corpus anterior.
- Piloto sem treino: pré-treino lógico com 294 documentos/6.973.962 tokens (6.174.418 treino / 799.544 validação). Tokens por fonte: Literatura 6.766.512; Wikipedia 107.332; Historinhas 100.118. Supervisionados separados: Aya 7.790 pares/856.523 tokens; Historinhas 199 pares com atributos originais/120.145 tokens; missões 400/50/67.623 tokens. Nenhum texto foi truncado; incompatibilidades de janela 256 são marcadas.
- SHA-256 LFS local confirmado para Historinhas, seis Parquet Wikipedia, texto alternativo Wikipedia e treino/teste Aya. O Parquet de teste Aya só teve bytes hasheados, sem carregar registros. O split autoral é 400/50/50; 50 exemplos de teste não entraram nos corpora. ClassiCC: 0 registros processados, 76 candidatos preservados (SHA-256 `5044b500...72b3f59`), licença não confirmada; permanece em quarentena.
- Execução total 48,69 s; tempos medidos: Wikipedia 0,61 s, Historinhas 5,03 s, Aya 11,14 s. Literatura/missões estão incluídas no total, sem cronômetro individual. Progresso informou 807–930 linhas/s. Splits sem sobreposição exata; SimHash não sinalizou semelhantes entre as 199 histórias do piloto.
- Testes direcionados: `test_v4_corpus_preparation` 9/9, `test_classicc_pt_pipeline` 16/16, `test_data_splits` 1/1, `test_literature_corpus` 2/2, `test_byte_bpe` 4/4 (32 aprovados). Validação dos JSONL, tokenizer, hashes, contagens e famílias passou. Suíte integral não executada porque inclui passos sintéticos de treino/backprop. Nenhum dataset bruto, tokenizador, checkpoint ou modelo foi alterado; sem instalação, download, commit ou push.
- Relatório: `docs/ETAPA_17_5_PREPARACAO_DATASETS_V4.md`; arquivos finais em `dataset/processed/v4/etapa_17_5_pilot_2026-11-29_20261129_124738/`. JSONL com conteúdo textual permanecem ignorados pelo Git até revisão deliberada.

## Etapa 18 — arquitetura neural V4 e benchmark (29/11/2026)

Implementados presets MiniGPT configuráveis com o Byte-BPE existente de 4.096 tokens; contagens fórmula/instância: V3 5.857.280, V4-A 15.970.048, V4-B 27.583.488 parâmetros. Atenção causal, Pre-LN e resíduos foram conferidos e há testes de contagem, weight tying e causalidade. Inventário revelou concentração de 97,03% dos tokens de pré-treino na literatura; 81/81 obras passam 1.024 tokens, as 199 narrativas Historinhas passam 256 e 177 passam 512. As 450 missões autorais cabem em 256; duas amostras Aya passam 1.024.

Benchmark CUDA sintético limitado, concluído em 90,28 s (GTX 1650, PyTorch 2.14.1+cu130): 31 configurações, cinco updates cronometrados cada, FP32/FP16, batch 1/2/4/8 e contexto 1.024 em batch 1 passaram sem OOM nem valores não finitos. V4-A FP32 batch 4/contexto 512: 7.499 tokens/s, 0,2731 s/update, 1,29 GiB; V4-B: 5.479 tokens/s, 0,3738 s/update, 1,55 GiB. FP16 reduziu memória mas foi mais lento. O checkpoint BPE V3 no passo 600 carregou estritamente na referência V3 e usa exatamente o snapshot BPE atual; não serve para V4-A/B. Recomendação para primeira V4: A, FP32, batch 4, contexto 512, com pré-treino/instruction tuning/especialização separados. Uma passagem de 6,17M tokens é estimada em 13,7 min de compute puro para A; três em 41,1 min antes de avaliação e overhead. Nenhum treino ou alteração de checkpoint/dataset/tokenizador ocorreu. Testes novos: 2/2. Relatório: `docs/ETAPA_18_ARQUITETURA_E_BENCHMARK.md`; medições, auditoria e compatibilidade em `artifacts/etapa_18_2026-11-29/`.


## Etapas 19–21 — preparação ampliada e pipeline neural V4 (29/11/2026)

Wikipedia PT e Historinhas foram expandidas incrementalmente para 5.000.130 e 5.000.126 tokens Byte-BPE. Os índices de pré-treino passaram a resolver 11.001 documentos/14.896.410 tokens de treino e 1.344 documentos/1.870.358 tokens de validação, distribuídos entre Literatura, Wikipedia e Historinhas em 40/30/30. A mistura anterior foi respaldada antes da atualização; textos não foram copiados. ClassiCC continua fora do treino/quarentena. O pipeline sequencial V4 com pré-treino, instruction tuning e especialização em missões foi implementado, com validação por fonte, loss somente na resposta, segmentação sem truncamento silencioso, fingerprints, retomada incluindo estado de otimizador/scheduler/RNG e promoção condicionada a budgets e métricas. O smoke test real de quatro updates em CUDA/FP32 consumiu 7.200 tokens; validação global 8,3893 → 7,7824, pico 1.385.963.520 bytes. Isso não representa avaliação de qualidade nem treinamento definitivo; nenhum checkpoint oficial foi alterado. Preparação efetiva em contexto 512: Aya 7.598/7.637 treino e 152/153 validação; Historinhas condicionadas 173/173 e 26/26; missões 400/400 e 50/50. Casos longos são explicitamente segmentados ou rejeitados. Os 50 testes de missões e teste Aya não foram abertos. V4-A, 15.970.048 parâmetros, batch 4 FP32/contexto 512 foi selecionada com base no benchmark sintético GTX 1650 de 7.499 tokens/s (~44,5 min ideais por 20M tokens, sem overhead). O treino longo permanece pendente de execução manual. Ver [relatório completo](ETAPA_19_21_TREINAMENTO_V4.md) e evidência do smoke em `artifacts/etapa_19_21_smoke_2026-11-29/`.


## Etapa 19.3 — correção de budget e retomada V4 (29/11/2026)

O limite anterior estimava updates por `batch × contexto`, supondo 2.048 tokens por update; padding/janelas finais e alvos mascarados deixaram a contagem efetiva em ~1.796, e a fase 19 parou em 9.766 updates/17.550.743 tokens, abaixo dos 20M. Corrigido: o encerramento usa tokens-alvo reais (`y != -100`) e um update safety factor configurável 2.0, com teto independente 50.000. Na retomada atual, teto calculado é 12.158 updates absolutos (2.392 adicionais); só os tokens acumulados encerram a fase aprovada. Ao restaurar, checkpoint é carregado em CPU (evita mover o RNG CPU para CUDA), optimizer/scheduler/RNG/contadores são recuperados e scheduler continua em cosseno desde a LR salva (3e-5), sem warmup repetido. Os checkpoints step/best 9.766 foram abertos e validados, com hashes registrados no relatório, tokenizer e fingerprint compatíveis; seus arquivos não foram alterados. Relatórios/config anteriores foram copiados para `artifacts/etapa_19_21_run_2026-11-29/reports/pre_19_3_backup_20261129/`. Ensaio CUDA isolado em cópia: fase19 9.766→9.767 e 17.550.743→17.550.803, seguida de 1 update sintético da fase20; não tocou a execução oficial, corpus ou testes reservados. Retenção `--keep-last-checkpoints` é configurável e nunca poda arquivos existentes antes da invocação. Os 12 testes de pipeline/arquitetura passaram e o CLI mostra as novas opções. A execução longa foi deliberadamente deixada para o comando de retomada documentado em `ETAPA_19_21_TREINAMENTO_V4.md`; não houve commit/push.
## Etapa 22 — avaliação generativa V4 (29/11/2026)

Avaliação offline dos checkpoints V4-A melhor/final, V3 neural e neuro-simbólico v2, sem treino, mudança de pesos ou acesso ao teste reservado. As quatro falhas estruturais originais foram localizadas em Q114 (contexto duplicado), Q127 (contexto duplicado), Q149 (contextos repetidos e campos ausentes) e Q156 (contexto ausente). Não houve corte por limite de tokens nem janela. O melhor checkpoint reproduziu exatamente 12/12 saídas originais; melhor e final preservaram 8/12 estruturas válidas.

A busca curta selecionou provisoriamente temperatura 0,7/top-k 40 para V4 melhor, porém em pedidos inéditos V4 obteve 2/16 estruturas e o final 0/16; V3, 0/16. V2 neuro-simbólico teve 16/16 estruturas, mas repetiu 5/16 e também apresentou falhas qualitativas de aderência. Decodificação que força somente marcadores produziu 8/8 estruturas, sem aderência aos rótulos. Conclusão: V4 não está pronto para integração; V2 é mais consistente no formato, com ressalvas semânticas. Relatório e saídas brutas em [Etapa 22](ETAPA_22_AVALIACAO_GENERATIVA_V4.md) e artifacts/etapa_22_2026-11-29/.

## Etapas 23 e 24 - especializacao e integracao final (29/11/2026)

Consolidado o gerador neuro-simbolico v2 como mecanismo de inferencia do produto, preservando checkpoint e Transformer experimental. Adicionados perfis composicionais para Fantasia, Medieval, Ficcao cientifica e Futurista; frontend/API validam as 60 combinacoes oficiais e mantem campos de descricao, universo, restricoes, quantidade e seed. Matriz pareada: 180/180 completos nos validadores; nos 120 pedidos comparaveis anteriores, textos distintos passaram de 49 para 92 e esqueletos contexto+objetivo de 7 para 47. Validacao qualitativa ainda encontrou formulas repetidas e ligacoes fracas, documentadas sem mascaramento. Docker Compose foi reconstruido e exercitado; a API passou a gerar depois do import ausente de `Annotated` ser corrigido. 154 testes executados no host, 153 aprovados e um teste de API ignorado por dependencias ausentes; 8 testes de API aprovados dentro do container. Nenhum treino, alteracao de pesos, dataset ou tokenizer ocorreu. Ver [relatorio final](ETAPA_23_24_ENTREGA_FINAL.md).

## Etapa 24.1 — interpretação de descrições personalizadas (29/11/2026)

Corrigida a extração que transformava frases como “Os mágicos são bravos” em objetos narrativos. Sujeito, ação, paciente, estado e local são tratados separadamente; a descrição é desenvolvida como premissa, preservando os acentos. Comparação pareada com o checkpoint v2: 60 pedidos, 60/60 válidos pelos verificadores e descrição inteira como alvo/título reduzida de 3 para 0. O proxy de diversidade regrediu (29→24 textos únicos; 29→36 repetições exatas), portanto repetição permanece pendente. Testes focados finais: semantic_context 15/15 e hybrid selecionados 12/12 (sem teste de treino sint?tico); realization_quality 5/5. A suíte geral não foi repetida após os últimos ajustes; testes sintéticos dela usam temporários e não alteraram o checkpoint. [Relatório](ETAPA_24_1_DESCRICOES_PERSONALIZADAS.md).

Docker Etapa 24.1: configuração validada, imagem `questforgeai:etapa24` reconstruída e os serviços API/gateway recriados e saudáveis. A API gerou o caso original no checkpoint v2 em CPU; a execução direta com `--network none` retornou o mesmo título/objetivo. ID final `sha256:819d45708bcf31a412fd8383d4845b4b8b5a0c29b42b90855e27f6fec76ec9e9`, tamanho 315.921.907 bytes.

## Etapa 28 — validação de qualidade e promoção (30/11/2026)

- Executadas 480 combinações inéditas (32 contextos × 5 tipos × 3 dificuldades), mais 60 pedidos sem contexto predefinido, com seeds a partir de 800000. Os quatro validadores passaram em todos os casos gerados; contexto preservado em 480/480.
- 15/15 pedidos repetidos com seed manual reproduziram texto/intenção; 15/15 lotes sequenciais tiveram três textos distintos. Foram observadas nove intenções e 27 rotas simbólicas.
- Na comparação de conteúdo com seed/contexto/tipo fixos, apenas 7/40 combinações mudaram objetivo/obstáculo/recompensa entre dificuldades. Revisão de 60 exemplos identificou concordância incorreta, alvos redundantes, desalinhamento entre acontecimento e missão, e recompensas formulaicas.
- Decisão: não promover o modo combinatório. A taxa de texto distinto da Etapa 27 não atesta qualidade; validadores atuais deixam passar incoerências evidentes. API, CLI e frontend continuam sem promoção; modo oficial permanece padrão e Aurora não integra a produção.
- Checkpoint oficial permaneceu idêntico (SHA-256 `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`). Sem treinamento ou alteração de pesos.
- API não pôde ser exercitada neste host (FastAPI ausente e `.venv` inacessível). Docker não estava disponível no PATH e o executável anterior do Docker Desktop retornou acesso negado; não se declara rebuild ou teste de serviço nesta etapa. CLI local executado com seed/contexto.
- Relatório e artefatos: [Etapa 28](ETAPA_28_VALIDACAO_PROMOCAO.md), `dataset/processed/etapa_28_validation/`.

## Etapa 28.1 — correção da qualidade combinatória (30/11/2026)

Objetivos agora são ligados às entidades do acontecimento e ao tipo; os obstáculos têm condições de interferência e dependências causais verificáveis; a escolha seed/contexto/intenção/dificuldade tem fluxo estável. O plano de dificuldade aumenta etapas, recursos, risco, obstáculos e consequência do fracasso nos cinco tipos. A realização removeu a frase de sucesso repetida no campo do objetivo e tenta evitar dois obstáculos da mesma classe.

Comparação pareada com a base oficial e snapshot combinatório original: 611/640 (95,47%) textos distintos e 174 estruturas causais no candidato corrigido, ante 128/640 e 64 na oficial; seeds inéditas: 480/480 textos distintos, 458 estruturas causais; contexto aleatório: 60/60; 120/120 pares controlados de dificuldade alteraram objetivo, obstáculo e plano operacional. Seeds manuais reproduziram 15/15; lotes consecutivos ficaram únicos em 14/15. Os 38 testes focados passaram. A revisão de 60 saídas ainda encontrou prosa formulaica; validadores automáticos não são gate humano.

**Decisão:** manter o combinatório opt-in e o modo oficial como padrão até decisão explícita posterior. Aurora não foi carregada. Nenhum treinamento, mudança de checkpoint, API externa, promoção, commit ou push. API e Docker não foram exercitados. [Relatório e exemplos](ETAPA_28_1_QUALIDADE_COMBINATORIA.md); avaliador em `experiments/evaluate_stage28_1_comparison.py`.
# Etapa 35 — Encerramento (30/11/2026)

O encerramento não promoveu o Transformer V4-A nem a composição combinatória. Os candidatos de fine-tuning das Etapas 32–34 produziram saídas schema-válidas com frequência crescente, mas falharam nos guards de aderência ao plano e/ou na revisão das amostras. A API continua no planejador neural V2 com realização simbólica; essa distinção agora é explicitada nos metadados e na interface.

Um ensaio direto do motor oficial com 20 seeds diferentes no mesmo contexto gerou apenas dois textos distintos. A repetição para a mesma seed confirmou reprodutibilidade. O gargalo é o espaço de escolhas narrativas disponível no modo oficial, não um RNG automático fixo. O histórico e as tentativas de deduplicação do frontend/API continuam sendo proteção contra repetição, não evidência de diversidade causal.

As cópias canônicas foram criadas apenas a partir de splits de treino/validação. Ressalva: a varredura UTF-8/NFC leu também os arquivos brutos completos, incluindo linhas destinadas a teste, apenas para codificação; não houve revisão semântica, geração, pontuação ou alteração desses exemplos. Nenhum caractere de substituição/mojibake foi encontrado e NFC não alterou os arquivos. Alertas gramaticais são heurísticos e não foram transformados em correções automáticas. Checkpoints foram preservados.

Verificações: compileall aprovado; `node --check` aprovado; 180 testes, 179 aprovados e 1 ignorado por dependências HTTP ausentes. API real, interface em navegador, Docker e instalação limpa não foram verificados: FastAPI/Pydantic e Docker não estavam disponíveis. O relatório consolidado está em [ETAPA_35_CONSOLIDACAO_FINAL.md](ETAPA_35_CONSOLIDACAO_FINAL.md).

## Etapa 36 — fine-tuning emergencial do V4-A (01/12/2026)

Foi corrigida a leitura de rótulos acentuados do prompt e alinhado o formato de treino/inferência por campos. A consolidação conservadora usou somente os splits autorais existentes de treino/validação: 274/32 exemplos aceitos, 144 em quarentena; os datasets das Etapas 33/34 e dados sintéticos não entraram como referência positiva. O teste reservado não foi usado.

O fine-tuning fieldwise final (400 atualizações) reduziu a loss de validação de 3,47774 para 3,32464, com aproximadamente 402 MB de pico VRAM na GTX 1650; esse sinal não se traduziu em aceitação narrativa. Na avaliação pareada de 32 prompts/seeds, base e candidato tiveram 32/32 schemas válidos, 0/32 aceitações pelos guards semânticos, 32/32 textos distintos e zero fallback. O candidato melhorou alguns anchors e regrediu outros; a revisão dos exemplos confirmou erros gramaticais e causais. Decisão: não promover.

Foi adicionada rota API opt-in `/api/v1/missions/generate/transformer-experimental`, explicitamente sem fallback, habilitada somente por `QUESTFORGE_V4A_EXPERIMENTAL_CHECKPOINT` e com checkpoint/tokenizador locais compatíveis. A rota padrão e os pesos oficiais não mudaram. A suíte HTTP e Docker não puderam ser executados neste ambiente (FastAPI ausente; Docker CLI indisponível). Ver [relatório Etapa 36](../reports/etapa36_recuperacao_v4a.md) e artefatos locais `artifacts/etapa36/`.

## Etapa 37 — MLflow Tracking (01/12/2026)

Implementado tracking local opcional em ambiente Python isolado (`mlflow==3.18.0`), preservando o PyTorch/CUDA do ambiente principal. SQLite e artefatos locais persistem em `mlflow_data/`; a UI local foi validada em `http://127.0.0.1:5000`. Foram importados retrospectivamente 18 runs em oito grupos (Etapa 11.4 pré-V4-A e Etapas 19–21, 30–34 e 36), com protocolos separados, fingerprints/hash, curvas e artefatos disponíveis. Reimportação reconheceu os 18 e criou zero duplicatas. Smoke HTTP recuperou métrica e artefato, e confirmou dois runs Etapa 36 comparáveis. Integrações dos pipelines 30–32 e 36 permanecem opt-in (`--mlflow`); nenhum treinamento foi iniciado. MLflow não foi adicionado às dependências obrigatórias. Ver [documentação da Etapa 37](ETAPA_37_MLFLOW.md).

## V5.6 — fine-tuning de missões (01/12/2026)

O autor declarou que as 298 missões de `dataset2.txt` foram produzidas por ele com apoio do Gemini; declarou também que o professor permite esse uso acadêmico. Procedência e autorização foram registradas como declarações do usuário, sem alegar documento comprobatório. Os 107 exemplos de treino e 11 de validação foram usados; 14 ficaram reservados para teste interno.

Carolina final foi escolhido frente aos checkpoints intermediário/final WorldPT por menor loss de validação. Fine-tuning FP32 na GTX 1650: 5 épocas/135 updates em 56,1 s. A loss de validação foi de 5,2139 para 3,3729, mas os validadores aceitaram 0/3 gerações. O candidato foi congelado antes da avaliação única dos 14 testes; 0/14 foram aceitos, sem fallback e com 14 estruturas distintas. A amostra bruta confirma texto de baixa qualidade. O V5 permanece experimental, com o gerador oficial anterior como padrão. MLflow e DVC receberam os registros/artefatos; não houve commit/push Git nem reconstrução Docker. Ver [relatório V5.6](V5.6_FINE_TUNING_MISSOES.md).


## V5 Etapa 1 \u2014 diagn\u00f3stico e corre\u00e7\u00e3o da infer\u00eancia (02/12/2026)

O diagn\u00f3stico retrospectivo das 14 gera\u00e7\u00f5es congeladas confirmou emiss\u00e3o de IDs BOS/EOS especiais e falhas de estrutura; o resultado de refer\u00eancia continua 0/14. A infer\u00eancia V5 agora imp\u00f5e ordem finita de tags, bloqueia tokens de controle na prosa, termina a miss\u00e3o em FIM e a sequ\u00eancia em EOS, verifica bytes UTF-8 e opera em eval para reprodutibilidade. A sa\u00edda neural bruta fica dispon\u00edvel no contrato experimental; nenhum campo simb\u00f3lico \u00e9 inserido.

A heur\u00edstica de concord\u00e2ncia foi limitada a g\u00eaneros explicitamente conhecidos, pois o uso de sufixos sinalizava exemplos v\u00e1lidos dos pr\u00f3prios splits de desenvolvimento. O smoke real no split de treino repetiu a mesma sa\u00edda para a mesma seed e passou no schema, mas a prosa ainda era incoerente; portanto, os validadores n\u00e3o equivalem a aprova\u00e7\u00e3o narrativa. N\u00e3o houve gera\u00e7\u00e3o ou ajuste no conjunto de teste, treinamento, altera\u00e7\u00e3o de checkpoint/tokenizador, constru\u00e7\u00e3o do dataset de destila\u00e7\u00e3o, commit ou push. 21 testes focados passaram; na su\u00edte ampliada, 86 passaram e 1 foi ignorado. Ver [diagn\u00f3stico neural V5](V5_DIAGNOSTICO_NEURAL.md) e [relat\u00f3rio JSON](../reports/v5_neural_diagnostic.json).

## V5.8 ? Etapa 2: pares do motor combinatório (02/12/2026)

Registrada a autorização acadêmica conforme declaração do usuário, sem documento comprobatório. O planejador local gerou 4.500 pares sintéticos em 19.613 tentativas, com filtros por compatibilidade entre tipo/evento/intensão, deduplicação e limite de duas realizações por plano. Foram registrados 4.396 planos, 1.955 assinaturas causais e 810.884 tokens alvo com o tokenizer congelado. Split por contexto: 3.455 treino, 525 validação, 520 teste; nenhuma família de contexto cruza splits. Há sobreposição de shingles e padrões reutilizados pelo realizador, logo o teste não é independente da linguagem do motor. DVC reproduzido e sincronizado no remote local. Treinamento não iniciado; pesos e tokenizer preservados. Relatório: [V5.8 Etapa 2](V5.8_ETAPA_2_DADOS_COMBINATORIAIS.md).


## V5.9 ? integra??o experimental e encerramento (02/12/2026)

Run02 ep. 1 foi ligado à rota V5 experimental com decodificador livre e sem fallback textual. A seed escolhe cenário exclusivamente entre combinações do treino e as respostas registram fonte, checkpoint/hash, tentativas, rejeições e latência. A seleção limita-se a oito candidatas. A opção de contexto manual permanece desativada; a interface informa o contexto selecionado e separa aceitação estrutural da qualidade narrativa. O motor oficial continua padrão.

A suíte completa passou: 221 testes, 0 falhas, 0 erros, 56 skips, dos quais 8 dependem de dados V4 arquivados. Uvicorn real, health, model info, geração por API e recuperação DVC isolada passaram. Docker não estava disponível e o helper Windows não conseguiu acionar a interface; essas verificações não são alegadas. Após a liberação da GPU, foram executadas duas épocas na Fase 5 a partir do Run02. O candidato perdeu aprovações no protocolo pareado e não foi selecionado. Consulte [V5.9_FINAL.md](V5.9_FINAL.md) e [V5.9_FASE_5.md](V5.9_FASE_5.md).
