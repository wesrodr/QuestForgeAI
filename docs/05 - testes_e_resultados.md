# 05 — Testes e resultados

## Situação

Etapa 3 concluída com sucesso: o módulo de tokenização por caracteres (`backend/training/tokenizer.py`) e sua bateria de 9 testes unitários (`backend/training/test_tokenizer.py`) foram implementados e validados no dataset oficial (`dataset/quests.txt`).

## Testes realizados

### Registro de testes

| Data | Teste | Procedimento | Resultado observado | Situação |
|---|---|---|---|---|
| 20/11/2026 | Validação do Dataset | Inspeção estrutural e contagem dos caracteres de `dataset/quests.txt`. | 150 missões validadas; 47.311 caracteres totais. | Aprovado |
| 20/11/2026 | Bateria do Tokenizador (9 Testes) | Execução de `backend/training/test_tokenizer.py` cobrindo carregamento, contagem, vocabulário, stoi/itos, encode, decode, reversibilidade exata e cobertura total do corpus. | 64 caracteres únicos (`vocab_size = 64`); bijeção 1:1 verificada; `decode(encode(text)) == text` confirmado para 100% dos 47.311 caracteres. | Aprovado |
| 24/11/2026 | Preparação dos Dados (10 Testes) | Execução de `backend/tests/test_prepare_data.py` cobrindo carregamento, divisão 90/10, reprodutibilidade, dtype `torch.long`, shapes `(32, 64)` e `(16, 128)`, deslocamento `x/y`, fronteiras entre missões, ausência de `NaN`/`Inf`, CPU e CUDA. | 135 missões em treino e 15 em validação sem vazamento; todos os 10 testes aprovados em CPU e CUDA (`NVIDIA GeForce GTX 1650`). | Aprovado |
| 24/11/2026 | Componentes do Transformer (8 Blocos) | Execução de `backend/tests/test_components.py` validando `TokenEmbedding`, `PositionalEmbedding`, `MultiHeadAttention` (máscara causal, 4 cabeças, dropout), `FeedForward` e `backward()` em CPU e CUDA. | 8/8 blocos aprovados (4 em CPU e 4 em CUDA `NVIDIA GeForce GTX 1650`); causalidade estrita e gradientes finitos sem `NaN`/`Inf` confirmados. | Aprovado |

## Resultados do treinamento

Registrar configuração efetivamente usada, duração, checkpoints produzidos e observações. Ainda não há treinamento registrado.

## Evolução da função de perda

Adicionar valores e gráficos somente após medições reais, identificando as condições de cada execução.

## Desempenho da GPU

Registrar medições observadas de uso, memória e duração, junto ao procedimento e às condições da execução. Ainda não há medições registradas.

## Testes de geração

Registrar as entradas utilizadas, saídas obtidas e critérios de avaliação quando houver geração implementada e executada.

## Problemas e melhorias

Registrar problemas observados, evidências, soluções tentadas e melhorias propostas. Não há problemas de execução registrados até o momento.
