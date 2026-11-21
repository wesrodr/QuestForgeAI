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
