# Fase 0 — Inspeção do MiniGPT V4-A

Data da inspeção: 2026-11-30. Esta fase leu código, manifests e checkpoints; não alterou arquitetura, tokenizer ou pesos e não iniciou treinamento.

## Modelo e pesos

- Definição: `backend/model/minigpt.py`, `transformer_block.py`, `attention.py`, `embeddings.py` e `architecture_presets.py`.
- V4-A: 8 blocos Pre-LN, dimensão 384, 8 cabeças, MLP 4×, contexto 512, Byte-BPE 4.096, embeddings token/saída amarrados. A fórmula do preset registra 15.970.048 parâmetros.
- Atenção: Q/K/V separados, scaled dot-product, máscara causal triangular inferior registrada como buffer, softmax e dropout. Não há máscara de padding/key-padding.
- Posições: embedding absoluto aprendível indexado simplesmente de 0 a T−1, comum ao batch inteiro; sem `position_ids` por exemplo.
- Checkpoints V4-A existentes examinados quanto a local e arquitetura: pré-treino melhor `19_pretraining_best_00011126.pt`; instruções melhor `20_instruction_best_00002800.pt`; especialização melhor `21_missions_best_00001200.pt`; final `21_missions_step_00001269.pt`. A Etapa 30 registra compatibilidade dos quatro com o preset/tokenizer. Não carreguei nem modifiquei pesos nesta fase.

## Loss e batches

- `MiniGPT.forward(idx, targets)` aplica cross-entropy causal com `ignore_index=-100`; logits da posição t supervisionam target t.
- Batches de pré-treino/especialização: `backend/training/run_bpe_pipeline.py::sample_batch` seleciona documento/janela, faz `x=doc[start:start+count]`, `y=doc[start+1:start+count+1]`, preenche à direita com token 0 em x e `-100` em y. Janelas são limitadas ao contexto; não há empacotamento entre documentos nem truncamento da missão antes do batching. Só a fase de missão tenta mascarar prefixo pré-TÍTULO.
- Batches condicionados da Etapa 31: `backend/training/conditioned.py::encode_conditioned_example` concatena prompt+alvo, rejeita acima de 512 sem truncar; `collate_conditioned` desloca x/y e mascara loss no prompt e padding. Entretanto, o alvo integral construído por `experiments/etapa31_finetune.py::make_examples` é a resposta completa, incluindo TEMA/DIFICULDADE/TIPO, embora esses rótulos também apareçam no prompt. No modo por campo, CONTEXTO (alvo atual) é explicitamente reutilizado no plano/prompt; é vazamento direto do alvo de contexto.
- Batches de `run_bpe_pipeline` também não carregam máscara de padding no modelo. O padding à direita não afeta posições válidas anteriores por causa da causalidade; padding à esquerda muda embeddings posicionais e expõe posições inválidas como tokens.

## Checkpoint e tokenizador

- Carregamento formal: `backend/training/checkpoint.py::load_checkpoint`, `torch.load(weights_only=True)`, valida formato/config, reconstrói MiniGPT e restaura state dict estrito. Carregador do modelo de geração reconstrói tokenizer a partir do snapshot do checkpoint.
- Byte-BPE: `backend/training/byte_bpe.py`, BPE sobre bytes UTF-8 com fallback de todos os 256 bytes, especiais IDs 256–264 (`[TEMA]` até `[FIM]`), merges a partir de 265. Decodificação substitui sequências UTF-8 inválidas por U+FFFD. Normalização declarada como `none`; NFC não é aplicada. Não existe UNK para texto Unicode porque cada byte é representável. A classe legada `CharacterTokenizer` continua como padrão de alguns módulos/checkpoints antigos; V4-A usa o snapshot Byte-BPE.
- A base autoral recente é `dataset/processed/v4/etapa_17_5_pilot_2026-11-29_20261129_124738/supervised/authored_missions/`: 400 treino, 50 validação, 50 teste reservado no manifesto. Nesta inspeção não abri os textos de teste.

## Treino

- Treino V4 em `backend/training/run_bpe_pipeline.py`: AdamW FP32, clipping global por norma (`config.grad_clip`), sem autocast nem GradScaler, sem scheduler de LR na função observada; LR fixa por fase. Avaliação completa periódica e checkpoints novos com recusa de sobrescrita. A documentação de pipeline aponta os checkpoints V4-A do run 19–21.
- `experiments/etapa31_finetune.py`: AdamW, target-only loss mask, clipping, scheduler cosseno local e salvamento em diretório do experimento. Não usa AMP/GradScaler. Seu formato de alvo/prompt diverge da nova instrução da Fase 2, portanto não é reutilizável sem correção.

## Inferência

- Geração pública: `backend/generation/generator.py::generate_text` amostra um exemplo por chamada, reexecuta o contexto completo (últimos 512 tokens), sem KV-cache; aceita greedy, temperature/top-k, não expõe seed/generator, top-p ou penalidade de repetição; encerra opcionalmente por sequência de tokens do `stop_marker`. Não há geração em lote.
- A geração experimental V4 (Etapas 30/31) usa um `torch.Generator` local sem estado global e seed explícita; permite top-p/repetition e restringe estrutura em modo constrained, mas não usa KV-cache. Ela é código de experimento, não substitui a API de produção.
- O gerador público suporta checkpoint Byte-BPE por `CheckpointTokenizer.from_state`, mas seu checkpoint padrão ainda é o antigo `checkpoints/questforge_iter_0500.pt`, de arquitetura/tokenizer legado. V4-A requer caminho explícito compatível.

## Inconsistências/risco confirmados para a Fase 1

1. Em `sample_batch(..., mission=True)` e `evaluate_documents(..., mission=True)`, a máscara usa `title_tag - start + 1`. Como y está deslocado, essa expressão mascara também o target `[TITULO]`; o primeiro target supervisionado é o token seguinte à tag. A expectativa desta tarefa é incluir `[TITULO]` e `[FIM]` no trecho supervisionado. T3 deve reproduzir e quantificar.
2. Não existe suporte a máscara/posições para padding à esquerda nem geração batch que escolha o último logit válido. T4 é uma lacuna da implementação, além de potencial inconsistência dos logits.
3. `generate_text` usa amostragem global do PyTorch e não recebe seed; reprodutibilidade não é controlável pela assinatura pública.
4. Não há KV-cache; T12 deve ser marcado “não aplicável” com evidência, sem criar alegação de paridade.
5. O treino de produção observado é FP32, logo a verificação de updates pulados por GradScaler não tem scaler ativo; será reportada como não aplicável ao treino existente. Checar cobertura do otimizador e gradientes continua possível.
6. Dados de missão são supervisionados com janela aleatória/contexto até 512. O loss-mask precisa ser medido por token para detectar a perda de `[FIM]` e não deve ser confundido com resposta inteira da Etapa 31.

## Ambiente

- O trabalho está na branch nova `etapa32-integridade-transformer`; alterações preexistentes do usuário continuam locais e não foram incluídas em staging.
- Não foi iniciado novo treinamento e nenhum checkpoint foi escrito nesta fase.

