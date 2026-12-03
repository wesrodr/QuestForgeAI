# 05 — Testes e resultados

## Encerramento da Etapa 35 (30/11/2026)

Na validação local: `compileall` e `node --check` passaram; a suíte unittest executou 180 testes, com 179 aprovados e um ignorado por dependências HTTP. API/Frontend no navegador e Docker não foram verificados porque faltavam FastAPI/Pydantic, servidor local e Docker Desktop. O ensaio direto de 20 seeds no mesmo contexto encontrou 2 textos distintos e 18 repetições, enquanto a mesma seed foi reproduzível. Não há promoção do Transformer ou do modo combinatório. Relatório completo: [Etapa 35](ETAPA_35_CONSOLIDACAO_FINAL.md).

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

O primeiro treinamento completo foi concluído: 500 iterações em CUDA. Os resultados detalhados e o histórico de avaliações estão na seção “Primeiro treinamento definitivo — 500 iterações”. A execução integrada anterior de 2 iterações permanece documentada como auditoria pré-treinamento.

## Evolução da função de perda

O histórico real das 11 avaliações do primeiro treinamento definitivo está registrado na seção “Primeiro treinamento definitivo — 500 iterações”.

## Desempenho da GPU

No primeiro treinamento definitivo em `cuda:0`, a duração observada foi 21,342 segundos e o pico de memória CUDA alocada foi 75.815.424 bytes.

## Testes de geração

Registrar as entradas utilizadas, saídas obtidas e critérios de avaliação quando houver geração implementada e executada.

## Problemas e melhorias

Registrar problemas observados, evidências, soluções tentadas e melhorias propostas. Não há problemas de execução registrados até o momento.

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

A auditoria manual anterior ao primeiro treinamento completo confirmou os itens abaixo. A execução integrada de duas iterações foi um teste curto do ciclo, não o treinamento completo de 500 iterações.

| Área | Resultado observado |
|---|---|
| Ambiente | Python 3.14.4; PyTorch 2.14.1+cu130; CUDA 13.0; NVIDIA GeForce GTX 1650; aproximadamente 4 GB VRAM; ambiente isolado utilizado com sucesso. |
| Dataset | 150 missões: 135 treino e 15 validação; nenhuma vazia ou duplicada; mínimo 283 e máximo 356 caracteres. |
| Tokenizador | Tokenizador por caracteres, 64 caracteres, IDs contíguos e sem caracteres ausentes; reconstrução testada nas 150 missões, zero falhas encode/decode. |
| Configuração | batch 16; contexto 64; learning rate 0.0003; 500 iterações; avaliação a cada 50, por 20 batches; weight decay 0.01; grad clip 1.0; seed 42; dropout 0.1; dimensão 128; 4 cabeças; 4 camadas; vocabulário 64; AdamW; FP32; CUDA. |
| MiniGPT | Construção aprovada; 817.984 parâmetros, todos treináveis; forward na GPU com logits `(2, 32, 64)` finitos. |
| Treinamento integrado | 2 iterações em CUDA; perda de treino 4.2980 → 4.0904; perda de validação 4.2911 → 4.0937; histórico registrado e iteração final esperada. |
| Checkpoint | Salvamento e recuperação aprovados em diretório temporário; modelo, otimizador, iteração 2, histórico e dispositivo CUDA recuperados; checkpoints definitivos não foram alterados. |

**Pendência de ambiente:** NumPy não está instalado no ambiente isolado. A ausência pode gerar o aviso do PyTorch, mas não impediu a auditoria; nenhum pacote foi instalado para esta verificação.

A auditoria não equivale ao treinamento completo. As 500 iterações ainda não foram executadas.
## Preparação do treinamento completo — validação das proteções de execução

| Processo | Resultado | Código nativo | Cobertura principal |
|---|---:|---:|---|
| `backend/tests/test_training.py` | 3/3 aprovados | 0 | Treinamento curto em CPU/CUDA, memória atual/pico/reservada, checkpoint no intervalo 2 e no final 3, nomes exclusivos e preservação de arquivo anterior. |
| `backend/tests/test_checkpoint.py` | 6/6 aprovados | 0 | RNG Python/PyTorch CPU/CUDA e gerador dedicado, formato legado sem RNG, pesos/AdamW/histórico e retomada determinística. |

A retomada curta em CPU foi comparada com treinamento ininterrupto de duas iterações: histórico e parâmetros finais coincidiram. Os testes CUDA foram executados no ambiente isolado Python 3.14.4 + PyTorch 2.14.1+cu130, na NVIDIA GeForce GTX 1650. Todos os artefatos de checkpoint dos testes ficaram em diretórios temporários; `checkpoints/` do projeto não foi alterada.

O salvamento automático está habilitado por padrão a cada 50 iterações e no final, com `checkpoint_dir` configurável e sufixos de nome quando já existe um checkpoint para aquela iteração. Pode ser desligado por `auto_checkpoint=False`. Os estados RNG são incluídos nos novos checkpoints e opcionais ao restaurar checkpoints antigos; o carregamento continua com `weights_only=True`. O monitoramento de memória ocorre nos pontos de avaliação, sem consulta a cada batch.

O aviso de NumPy ausente apareceu no stderr, mas não causou falhas. Nenhuma dependência foi instalada. **Registro histórico:** naquele momento, as 500 iterações definitivas ainda não haviam sido iniciadas; o treinamento concluído posteriormente está documentado na seção seguinte.
## Primeiro treinamento definitivo — 500 iterações

- **Modelo/dispositivo:** MiniGPT em NVIDIA GeForce GTX 1650 (`cuda:0`), usando `DEFAULT_CONFIG` e `dataset/quests.txt`.
- **Conclusão:** 500/500 iterações; duração 21,342 segundos; código nativo de saída 0.
- **Loss:** treino 4,2999 inicial e 1,5481 final; validação 4,3017 inicial e 1,5701 final.
- **Pico de memória CUDA alocada:** 75.815.424 bytes.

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

Foram gerados e validados dez checkpoints: `questforge_iter_0050.pt`, `questforge_iter_0100.pt`, `questforge_iter_0150.pt`, `questforge_iter_0200.pt`, `questforge_iter_0250.pt`, `questforge_iter_0300.pt`, `questforge_iter_0350.pt`, `questforge_iter_0400.pt`, `questforge_iter_0450.pt` e `questforge_iter_0500.pt`. O checkpoint da iteração 500 foi carregado em `cuda:0` com pesos e estado do AdamW restaurados.

O ambiente emitiu o aviso de NumPy ausente, sem impacto observado. Nenhuma dependência foi instalada. As notas anteriores que diziam que o treinamento completo ainda não havia ocorrido refletem o estado registrado na auditoria pré-treinamento.
## Etapa 10.5 — Dataset, divisão e treinamento futuro

Ambiente observado: Python 3.14.4, PyTorch 2.14.1+cu130 e GTX 1650/CUDA. O `.venv` aponta para Python 3.15.2 inacessível; nenhuma dependência foi instalada. Dez checkpoints existentes usam vocab_size 64 e permaneceram intactos.

Corpus validado: 500 registros/títulos, zero duplicações exatas; 100 por tema e tipo; dificuldades 178/172/150; 196.397 caracteres com round-trip integral no vocabulário fixo de 157. Backup: `dataset/local-backups/quests_pre_etapa_10_5.txt` (ignorado pelo Git). Manifesto com seed, hash, IDs/famílias e divisão exata 400/50/50. Não há sobreposição; treino só recebe train/validation.

- `python backend/tests/test_prepare_data.py`: 10 verificações aprovadas, CPU/CUDA.
- `python -m unittest discover -s backend/tests -v`: 47 testes aprovados, incluindo geração, checkpoints legados/novos, treino curto e snapshots de melhor validação.
- pytest não está instalado e não foi adicionado.

| Perfil CUDA | Camadas × dimensão × cabeças | Batch/contexto | Parâmetros | Pico PyTorch | Tempo de 2 iterações |
|---|---|---:|---:|---:|---:|
| Principal | 4 × 128 × 4 | 4 / 384 | 882.845 | 171,4 MiB | 4,105 s |
| Leve | 3 × 128 × 4 | 8 / 128 | 651.805 | 67,2 MiB | 0,483 s |

Contexto 256/batch4/4 camadas: 866.461 parâmetros e 101,44 MiB. Missões: média 390,8 caracteres, mediana 381, P90 500, máximo 676. Tempos incluem inicialização/avaliação/checkpoints e não devem ser extrapolados; medições não indicam qualidade.

Recomendação: 4 camadas, dimensão128, 4 cabeças, contexto384, batch4, FP32, AdamW, LR 0,0003, dropout0,1, weight decay0,01, grad clip1,0, seed42, teto inicial 2.500 iterações, avaliar a cada100 por25 batches, checkpoint a cada100. Alternativa: 3 camadas/contexto128/batch8, teto1.500. Monitorar train/validation; snapshots de menor validation loss ficam em `questforge_best_val_iter_*.pt`. Consulte `docs/CONTEXTO_QUESTFORGE.md` para o comando. Nenhum treino definitivo foi iniciado.


### Auditoria final (26/11/2026)

- Conferencia final: os 200 registros do backup correspondem aos 200 primeiros registros do corpus; os seis lotes 003-008 correspondem aos 300 registros finais, na ordem. Hash do manifesto, codificacao e distribuicoes permanecem consistentes.
- Suite completa repetida: 47 testes aprovados; teste de preparacao: 10 verificacoes aprovadas, inclusive CUDA. Naquele ponto, nenhum treinamento definitivo havia sido iniciado.

## Etapa 11.1 — Checkpoints e avaliação generativa (26/11/2026)

- Treinamento manual recuperado do checkpoint: 2.500/2.500 iterações; configuração batch 4, contexto 384, LR 0,0003, eval a cada 100/25 batches, weight decay 0,01, clipping 1, seed 42, dropout 0,1, embedding 128, 4 cabeças, 4 camadas, vocab 157, FP32, AdamW e CUDA. Parâmetros: 882.845.
- Histórico: 26 avaliações de 0 a 2500. Inicial train/val 5,2167/5,2199; final 1,6246/1,6997; melhor val 1,6997 no passo 2500. Estado AdamW e RNG presentes. Tempo total e memória histórica não foram salvos. Melhor e final checkpoint têm pesos idênticos.
- Tokenizer oficial e mapas conferem exatamente (questforge-char-v1, 157 caracteres). Os dez checkpoints antigos de vocab 64 correspondem byte a byte aos blobs do Git. Colisões de 100–500 geraram novos arquivos com sufixo _001; nenhum checkpoint legado foi substituído.
- Foram produzidas 45 saídas pareadas: 15 prompts (3 por tema) em três samplers, com prompt e seed iguais entre configurações. Teto 800 tokens, janela deslizante e stop em [FIM]. O split de teste não foi usado.
- Testes focados do gerador: 11 aprovados, incluindo amostragem top-k, parada em [FIM], modo eval e tokenizador do checkpoint 157. A suite completa não foi repetida nesta etapa porque inclui testes que fazem treinamento/backward, vedados no escopo.
- Completude estrita corrigida na Etapa 11.2 (tags únicas/em ordem, valores não vazios, sem linhas extras, [FIM] exato): 0,5/top-k10 10/15 (66,67%); 0,7/top-k20 11/15 (73,33%); 0,9/top-k40 9/15 (60%). FIM: 45/45; duplicatas exatas/títulos repetidos: 0/0. Detalhes em artifacts/evaluation_preliminar_2026-11-26/generation_metrics.json.
- Avaliação qualitativa: todas as configurações geraram texto majoritariamente ininteligível, pseudopalavras, inconsistências e objetivos sem ação verificável. 0,7/top-k20 é a melhor apenas estruturalmente; nenhuma opção é adequada à interface. Similaridade Dice de bigramas contra o treino teve médias 0,056/0,065/0,068 e máximos 0,112/0,133/0,118; métrica lexical não atesta coerência.
- Exports: configuração JSON, losses CSV, resumo, gráfico PNG, prompts e saídas brutas JSONL em artifacts/evaluation_preliminar_2026-11-26/. Exemplos sem correção em qualitative_review.md. Nenhum treinamento foi iniciado nesta etapa.
- Parecer: não integrar ainda e não iniciar treinamento adicional antes de investigar a diferença entre loss e qualidade gerativa. Preservar o conjunto de teste para avaliação final.

## Etapa 11.2 — Diagnóstico sem treinamento (26/11/2026)

- Auditoria da amostragem: com block size 384, `get_batch()` considera somente sequências de pelo menos 385 caracteres. São 184/400 registros elegíveis no treino (46%) e 25/50 na validação (50%). Excluídos: 216 registros de treino e 25 de validação. Mediana de comprimento: 378 e 390 caracteres, respectivamente. A validação que orientou a seleção do checkpoint também não cobre metade do split.
- Diagnóstico teacher-forced por caractere, em segmentos contíguos até 384, avaliando todo train/validation sem usar teste: train loss 1,6473, top-1 50,45%; validation loss 1,6737, top-1 49,29%. Loss de tags estruturais 0,4222/0,4389; conteúdo narrativo por campo ~2,14–2,44 no treino e ~2,17–2,37 na validação. Dados e método em `artifacts/diagnostico_geracao_2026-11-26/next_character_by_field.json`; gráfico em `loss_por_campo.png`.
- Correção de geração: adicionado modo greedy por argmax e validador estrito, com 17 testes de inferência aprovados. Nenhum backward ou treinamento executado.
- Experimento pareado de inferência: 4 estilos de prompt (palavra conhecida, frase portuguesa, missão parcial, cabeçalho completo), 7 configurações de decodificação (greedy; 0,2/k5; 0,3/k10; 0,5/k5, k10, k20; 0,7/k20), 28 saídas; seed de cada prompt repetida entre os sete samplers. Checkpoint 2500 em eval, vocabulário 157, janela deslizante, limite 500 caracteres novos e parada em `[FIM]`. Apenas exemplos de treino/validação. Os prompts de continuação parcial não são contados como missão estrutural completa. No único cabeçalho completo, 3/7 samplers passaram o validador estrito; amostra n=1 por sampler. Mesmo as saídas formalmente válidas são linguisticamente ininteligíveis. Raw em `generation_samples.jsonl`; resultado em `generation_summary.json`.
- **Decisão:** havia falha fundamental de cobertura; não foi retomado o treino. Iterações adicionais: zero; não foram produzidos checkpoints 5000/7500/10000. Corrigir a amostragem para cobrir registros curtos e redesenhar avaliação com cobertura completa antes de retomar. O modelo não está pronto para interface. Nenhum dataset, tokenizador, arquitetura ou checkpoint foi modificado.

## Etapa 11.3 — Correção e treino com cobertura completa (26/11/2026)

- `get_batch()` passou a tornar elegíveis todas as missões com pelo menos uma transição. Usa padding à direita com ID válido 0 e target `-100` somente em padding. `MiniGPT` ignora `-100` na cross-entropy e rejeita lote sem targets válidos. O ID de padding continua supervisionado quando ocorre como caractere real; causalidade garante que padding à direita não influencie logits anteriores. Registros longos usam janelas aleatórias de até 384 transições; registros diferentes nunca se misturam.
- Nova `evaluate_split_full()` percorre determinística e exatamente uma vez cada transição alvo dos registros. Loss agregada é ponderada pelo número de targets reais; métricas excluem padding e incluem contagem de registros, targets e categorias. Avaliação de 400 missões/155.049 targets de treino e 50/20.037 de validação. O contexto reinicia no início de cada chunk sequencial de até 384; nenhum teste foi carregado.
- Cobertura antes: treino 184/400 elegíveis (216 excluídos), validação 25/50 (25 excluídos). Depois: 400/400 e 50/50 elegíveis; cobertura observada de treinamento: 400/400 missões até todos os marcos, 40.000 sorteios totais e 14.234.466 targets reais até 10.000 iterações.
- **Testes completos:** `python -m unittest discover -s backend/tests -v` — 63 testes aprovados em Python 3.14.4, PyTorch 2.14.1+cu130 e GTX 1650/CUDA. Incluem forward/backward CPU/CUDA, contextos curto/exato/longo, padding, equivalência da loss real, reprodutibilidade, fronteiras, cobertura total, checkpoints legados/atuais e geração. Nenhuma dependência foi instalada.
- **Referência antiga com protocolo corrigido:** train loss 1,6473 e validation loss 1,6737; top-1 50,45% e 49,29%, respectivamente. Perda total ponderada por todos os targets. Os resultados antigos por amostragem parcial não são diretamente comparáveis.
- **Treino novo do zero:** arquitetura e hiperparâmetros mantidos (157 chars, 128 dimensão, 4 camadas, 4 heads, block 384, batch 4, LR 0,0003, dropout 0,1, weight decay 0,01, clipping 1, seed 42, AdamW, FP32, CUDA). Máximo de 10.000 concluído, em marcos 2500/5000/7500/10000. Loss train/val: inicial 5,2165/5,2122; 2500 1,5497/1,6749; 5000 1,3589/1,6295; 7500 1,2152/1,6395; 10000 1,1004/1,6318. Melhor validation loss 1,6295 em 5000.
- Checkpoints novos isolados em `checkpoints/etapa_11_3_2026-11-26/`, periódicos a cada 500, sem sobrescrever os anteriores. Os 23 arquivos de snapshot/melhor modelo foram carregados e validados; todos têm compatibilidade vocab 157, AdamW e RNG. Melhor candidato: `questforge_best_val_iter_5000.pt`.
- Tempo de treino 342,54 s (inclui avaliações/gravações), média 0,0343 s por iteração; geração comparativa 474,11 s; pico CUDA alocado 185.620.992 bytes (177,02 MiB).
- Geração por checkpoint comparado: 15 prompts originais, mesmas seeds, três samplers, 45 saídas; 800 caracteres novos, janela deslizante, parada `[FIM]`. Completude estrita total: modelo antigo 30/45 (66,7%); novos 2500 41/45, 5000 42/45, 7500 44/45, 10000 43/45. Sem duplicações exatas ou títulos repetidos. Apesar da melhora estrutural, inspeção de amostras brutas encontrou pseudopalavras, gramática fraca, baixa coerência entre campos e poucos objetivos verificáveis. O aumento de similaridade lexical com treino precisa ser monitorado; não prova cópia.
- Arquivos completos, gráficos de loss/fields/completude, CSV e saídas brutas estão em `artifacts/etapa_11_3_2026-11-26/`. Parecer: escolher 5000 para novos testes de desenvolvimento, não integrar ainda. Preservar teste reservado para avaliação final.


## Etapa 11.4 — Resultados do BPE autoral (26/11/2026)

- Suíte completa: 69 testes aprovados em Python 3.14.4/PyTorch 2.14.1+cu130, CUDA. Cobertura adicionada para limpeza e deduplicação do corpus, split por obra, BPE determinístico/Unicode/byte fallback, snapshot/checkpoint BPE e loader offline. Nenhuma dependência instalada.
- Corpus: 162 TXT → 81 obras únicas, 81 cópias exatas, sem duplicatas superficiais adicionais. 69 obras treino/12 validação; 3.805.817 palavras e 22.767.038 caracteres processados. Test set de missões não utilizado.
- Tokenizer BPE vocab 4.096 escolhido após benchmarks 2.048/4.096/8.192. MiniGPT 5.857.280 parâmetros, 6×256, 8 heads, contexto256, batch4, FP32, tied embeddings. Pré-treino até 10.000, loss train 4,3667/val 4,5572; 10.240.000 slots-alvo nominais; cobertura única replayada 81,53% em todas as 69 obras. Maior VRAM 422.862.848 bytes.
- Especialização final: 2.000 updates, missão val 3,4302; retenção literária 4,5572 → 5,4489. Cobertura única narrativa 83,65%, 400/400 missões amostradas.
- Microbenchmark GTX 1650: batch2/4/8 tied FP32 16.031/20.256/23.221 tokens/s sintéticos; FP16 autocast 8.062. Registros em `artifacts/etapa_11_4_2026-11-26/gpu_microbenchmark.json`.
- Comparação pareada em 25 prompts/3 samplers: completude BPE 13/25, 12/25, 16/25; antigo caracteres 21/25, 22/25, 19/25. Todas as 75 saídas BPE encerraram `[FIM]`; títulos repetidos em 20/25, 19/25 e 17/25. Revisão encontrou pseudopalavras e incoerência narrativa. Maior completude automatizada em 0,9/k40 não equivale a qualidade aprovada. Nenhum modelo está pronto para integração.
- Checkpoints melhores: pré-treino em passo10.000 e especialização em passo2.000, ambos dentro de `checkpoints/etapa_11_4_2026-11-26/`. O checkpoint inicial de passo120 não tinha RNG do sampler; esse evento e a cobertura exata estão registrados em JSON. Sem uso do teste reservado.
- Artefatos e saídas brutas em `artifacts/etapa_11_4_2026-11-26/`; revisão qualitativa em `qualitative_review.md`; gráfico `training_validation.png`. Ver também `docs/CONTEXTO_QUESTFORGE.md`.


## Etapa 12 — avaliação neuro-simbólica (27/11/2026)

- `backend.tests.test_hybrid`: 9 testes de entradas livres/desconhecidas/compostas, dificuldade inválida, reprodutibilidade, base, checkpoint temporário e compatibilidade legado.
- Integridade: v1 vazava o rótulo ao usar objetivo/obstáculo como entrada e foi marcado como superseded, preservando arquivos. O v2 ativo exclui esses campos e usa tema, tipo, dificuldade e contexto. Teste de regressão verifica a exclusão.
- Treino v2: 400 train, 50 validation, 240 épocas; 3.850 parâmetros; 62% de acurácia do rótulo fraco vs 48% maioria e 0% pesos aleatórios. Loss train 2,2226→0,6108; menor val 1,2507 na época 8; val final 2,6423. CUDA, 2,668 s, pico 17.457.664 bytes.
- Checkpoint ativo `checkpoints/hybrid/narrative_planner_best_v2.pt`; SHA-256 `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`.
- 900 gerações pareadas (300 neural, 300 pesos aleatórios, 300 uniforme) nos grupos A/B/C. Neural: 300/300 estrutura, campos e regras formais; 248 missões distintas, 52 duplicadas, 180 títulos distintos e 120 repetidos; zero cópias exatas; Jaccard de bigramas médio do maior match 0,061, máximo 0,109.
- Os 100% são verificações programáticas, não prova de coerência geral. Neural não superou as baselines em diversidade. Spot-check do agente; sem avaliador humano externo.
- Artefatos: `artifacts/etapa_12_2026-11-27/`. Teste reservado preservado. Duração e pico CUDA foram recuperados do processo/artefatos originais: 2,668 s e 17.457.664 bytes; não houve necessidade de repetir o treinamento.
- Suíte completa `python -m unittest discover -s backend/tests -v`: 79 testes aprovados. CLI executada no PowerShell com tema/tipo livres e descrição.
## Etapa 12.1 — expansão do conhecimento (27/11/2026)

- Base autoral data-driven: 15 perfis, 316 conceitos, 301 arestas, seis tipos relacionais. O Kaggle literário local foi inspecionado e não incorporado na inferência. Repositórios com texto de jogos comerciais foram excluídos por licença/direitos não verificados. Nenhum dump Wikidata baixado.
- Avaliação pareada offline, mesmos 200 prompts/seeds, checkpoint v2 e fallback sem grafo vs grafo contextual: validação estrutural 200/200 em cada; missões distintas 200/200; títulos únicos 174 vs 166; perfil detectado 0 vs 190; tempo médio 0,74 vs 2,93 ms. Perfil detectado não é métrica de coerência. Split test fechado.
- `python -m unittest backend.tests.test_world_knowledge -v`: 3 aprovados. Nenhum treinamento/backward, dependência instalada, checkpoint/dataset alterado ou commit/push. Saídas brutas e resumo em `artifacts/etapa_12_1_2026-11-27/`.


## Etapa 12.2

Su?te completa: 86 testes aprovados. Avaliacao offline 100 pedidos, mesmo checkpoint v2, sem treino/test split: 100 atendidos, 0 rejeitados; validade estrutural 100/100, causal formal 100/100; 51 missoes distintas, 44 titulos distintos, 49 repeticoes exatas de missao e 56 titulos repetidos. Temas: 25 por grupo Festas, Futebol, Musica e mundo personalizado. Duracao total 0,3734 s. A validade causal e formal e nao substitui avaliacao humana. Dados brutos e cinco amostras em `artifacts/etapa_12_2_2026-11-27/`.

## Etapa 12.3 - representação semântica e realização textual

A realização passou a construir alvos nominais concretos, objetivos e condições de sucesso por intenção, títulos curtos e recompensas concedidas somente após a conclusão. O plano causal agora registra estado da entidade, evento, local, causa, ação, alvo da ação, finalidade e condição que libera a recompensa. A seleção de intenção tem alternativas compatíveis para os tipos Proteção e Reparo; descrições personalizadas podem fornecer a entidade-alvo quando ela é identificável.

A comparação foi repetida com 100 solicitações e os mesmos prompts/seeds da Etapa 12.2, usando checkpoints/hybrid/narrative_planner_best_v2.pt. Resultado: 100 atendidas, 0 rejeitadas; 100/100 estruturalmente completas com [FIM]; 100/100 aceitas pelo validador causal; 74 missões distintas e 52 títulos distintos, acima das 51 e 44 anteriores. A heurística de frases regressivas sinalizou 0 saídas e os 100 textos preservaram caracteres acentuados.

A avaliação humana de dez exemplos foi separada das contagens automatizadas. Os exemplos agora vinculam melhor a ação ao problema, mas ainda apresentam fórmulas reutilizadas para obstáculos e recompensas, e alguns objetivos de localização podem ser redundantes quando a entidade já é conhecida. Ver artifacts/etapa_12_3_2026-11-27/.

A suíte completa passou: 91 testes. Os testes da suíte incluem rotinas pequenas de treino sintético em diretórios temporários; nenhum treinamento definitivo foi executado e nenhum checkpoint ou dataset original foi alterado. O conjunto de teste reservado não foi utilizado.

Nota de comparabilidade da Etapa 12.3: o arquivo bruto da Etapa 12.2 registra prompts e seeds, mas nao identifica o checkpoint; a comparacao de diversidade manteve os inputs pareados, embora a identidade exata do modelo anterior nao possa ser confirmada.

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

## Etapa 15.1 — avaliação pareada (28/11/2026)

Suíte final: 107 executados, 106 aprovados, 1 ignorado; os seis testes de API dentro da imagem passaram. Os casos novos cobrem Corredor, Futebol, troca de universos, perdas/desaparecimentos, objetos sem artigo, voz passiva, disputa, tipo livre de mediação, tipo Sabotagem, descrição, seed e lote. A suíte tem testes sintéticos pequenos de treinamento em diretório temporário; não houve treinamento definitivo.

Comparação com mesmo checkpoint e mesmos 200 pedidos/seeds em cada versão: os detalhes, critérios de esqueleto e avaliação lexical estão em docs/ETAPA_15_1_COERENCIA_E_DIVERSIDADE.md e artifacts/etapa_15_1_2026-11-28/comparison_metrics.json. Futebol melhora claramente; a métrica de repetição geral piora. As métricas são automáticas e limitadas, não uma aprovação humana de qualidade. Dez sondagens inéditas foram aprovadas pelos validadores, mas a revisão manual ainda encontrou limite de perfil amplo para subtemas esportivos.

Docker: configuração/build final aprovados; API/gateway saudáveis; seis testes API passaram; CLI retornou exit 0; cinco pedidos tiveram paridade local/container 5/5; checkpoint preservou SHA-256; conectividade externa bloqueada. HTML/app.js/styles.css serviram HTTP 200. O CUA/browser host estava indisponível, portanto não foi possível confirmar interação visual, mobile, exportações/cópia por clique ou console. A pendência está explicitada no relatório da etapa.

## Etapas 23 e 24

Suite host: 154 testes executados, 153 aprovados e um teste de API ignorado por falta de FastAPI/Pydantic no Python global. Docker Compose validado, imagem reconstruida, API/frontend saudaveis, checkpoint v2 em CPU, endpoints de health/model-info/home/generate verificados, tema fora do escopo retornou 422. Os oito testes de API tambem passaram dentro da imagem. Reproducao por seed confirmada e geracao real com rede desativada. A matriz oficial teve 180/180 aprovacoes estruturais/causais/semanticas dos validadores; isso nao e nota de qualidade humana. Relatorio, amostras e comparacao pareada: [Etapas 23 e 24](ETAPA_23_24_ENTREGA_FINAL.md).

## Etapa 24.1 — descrições personalizadas

No mesmo checkpoint e entradas/seeds, 60 solicitações passaram de 58/60 para 60/60 estrutural/causal/semanticamente. Descrição inteira como alvo/título: 3→0. O proxy de diversidade regrediu: textos distintos 29→24, repetições exatas 29→36. [Relatório e ressalvas](ETAPA_24_1_DESCRICOES_PERSONALIZADAS.md). Testes focados: `test_semantic_context` 15/15, `test_realization_quality` 5/5 e 12 testes h?bridos selecionados (sem o teste de treino sint?tico).

## Etapa 28 — matriz inédita e gate qualitativo (30/11/2026)

`experiments/evaluate_stage28_validation.py` gerou 480 solicitações (32 contextos × 5 tipos × 3 dificuldades) com seeds inéditas a partir de 800000: 480/480 concluídas, contexto preservado em 480/480 e validadores estrutural, causal, semântico e combinatório aprovados em 480/480. Caminho sem contexto predefinido: 60/60. Em 15 repetições de pedido/seed, texto e intenção reproduziram em 15/15; em 15 lotes sequenciais, três textos foram distintos em 15/15. A matriz observou 9 intenções e 27 rotas.

A validação qualitativa reprovou o candidato: em 33/40 comparações controladas, os campos de objetivo/obstáculo/recompensa não mudaram com a dificuldade; a amostra de 60 exemplos contém erros de concordância, redundâncias e desconexão entre evento e objetivo. Os validadores passaram falsamente esses casos; portanto, 100% de aprovação automática não é gate de promoção. API e Docker não foram exercitados nesta máquina (dependências/Executável inacessíveis); CLI local foi executado. Nenhuma alteração de checkpoint ocorreu. [Relatório, evidências e decisão](ETAPA_28_VALIDACAO_PROMOCAO.md); resumo e amostras em `dataset/processed/etapa_28_validation/`.

## Etapa 28.1 — validação comparativa do candidato corrigido

Foram executados 38 testes focados (combinatório, causal, semântico, realização e contextos predefinidos). Os testes negativos cobrem artigo/concordância, redundância, objetivo desconectado, obstáculo sem interferência, recompensa, contradição entre estrutura e texto e progressão ausente de dificuldade.

A avaliação pareada registra base oficial, snapshot combinatório da Etapa 27 e candidato corrigido. No protocolo de 640 pedidos, as taxas de textos distintos foram 20%, 100% e 95,47%; as estruturas causais foram 64, 188 e 174. Em 480 seeds inéditas, o corrigido gerou 480 textos distintos, 458 estruturas causais e 100% de aderência de contexto. Os 120 pares de dificuldade mudaram objetivo, obstáculo e plano operacional em 120/120 no candidato. 15/15 seeds manuais reproduziram a saída; 14/15 lotes consecutivos foram integralmente únicos. As métricas não certificam qualidade literária. Consulte [relatório, amostras e limitações](ETAPA_28_1_QUALIDADE_COMBINATORIA.md) e `dataset/processed/etapa_28_1_quality/comparison_summary.json`.


## V5.9 — verificação final desta etapa (02/12/2026)

`python -B -m unittest discover -s backend/tests -p 'test_*.py' -v`: 221 testes, 0 falhas, 0 erros, 56 skips. Oito skips dependem de dados/manifests V4 presentes no backup verificado, não na árvore ativa; 48 são skips históricos ou aposentados já sinalizados. Runtime V5 focado: 22 testes passaram. API real via Uvicorn retornou HTTP 200 para saúde, model info, geração V5, HTML e JavaScript. DVC pull isolado recuperou o artefato e confirmou SHA-256. `node --check frontend/assets/app.js` passou. Docker indisponível; geração interativa via browser não foi verificada por falha de geometria do helper. Ver [relatório V5.9](V5.9_FINAL.md).

## V5.9 — Fase 5: fine-tuning por deleção (02/12/2026)

O script de preparação leu 3.455 registros de treino, manteve 2.991 e excluiu 464 por limite de uma realização por plano (87) e deduplicação próxima Jaccard ≥ 0,90 (377). Não desserializou validação/teste na preparação. Duas épocas foram executadas em FP32 na GTX 1650 a partir do Run02, LR 1e-4; nenhum exemplo do split de teste foi desserializado ou usado. Na avaliação pareada fixa de 64 prompts, o candidato teve 12 aprovações automáticas frente a 15 do Run02 e não foi selecionado. Relatório e dados brutos: [V5.9_FASE_5.md](V5.9_FASE_5.md) e `artifacts/v5/mission_simplification/` (DVC).
