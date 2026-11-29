# Etapa 15.3 — dataset de instruções e ajuste supervisionado (28/11/2026)

## Decisão

O ajuste supervisionado foi executado como experimento local, mas **não foi integrado** à API, à interface ou ao Docker. O candidato corrigido completa estritamente 1 de 12 missões (8,3%), abaixo da meta de engenharia de 80% e abaixo do piloto da Etapa 15.2 reproduzido no mesmo protocolo (4/12). A Etapa 15.1 continua sendo o modo padrão. A redução de loss foi pequena e não se converteu em coerência ou aderência suficientes.

## Fontes e auditoria

Foram consultados README, contexto, diário, arquitetura, relatórios das Etapas 15.1/15.2, MiniGPT, gerador, tokenizer byte-BPE, scripts de treinamento, manifesto, checkpoints e artefatos anteriores. O arquivo externo `questforge-missoes.json` continha uma única saída neuro-simbólica genérica de Matemática; foi excluído como alvo. Nenhum serviço, modelo ou API externa foi usado.

O dataset original contém 500 registros: 400 treino, 50 validação e 50 teste. A geração dos pares selecionou apenas os 450 registros marcados como treino ou validação no manifesto; nenhum exemplo de teste foi derivado, tokenizado, treinado ou avaliado. Os alvos preservam a família e o split do registro de origem.

| Split derivado | Pares | Solicitações de origem | Respostas distintas | Famílias | Descrições preenchidas |
|---|---:|---:|---:|---:|---:|
| Treino | 800 | 400 | 400 | 307 | 0 |
| Validação | 100 | 50 | 50 | 43 | 0 |

Há duas formulações curtas (“Gere uma missão” e “Crie uma missão”) para cada mesmo alvo. São 800 pares de treino, não 800 histórias. As categorias permanecem as cinco do conjunto original: Fantasia, Ficção Científica, Medieval, Futurista e Contemporâneo; tipos Exploração, Combate, Investigação, Sobrevivência e Diplomacia e intriga social. A expansão não fornece conhecimento temático novo. Os dados não têm solicitações com pessoa, objeto, local, acontecimento, universo personalizado ou restrição. Preencher esses campos inferindo-os do texto esperado vazaria informação do alvo, então permaneceram vazios.

O conjunto de pares condicionados da 15.2 tinha 400/50 respostas únicas, sem descrições preenchidas; havia 73 serializações de pedido distintas no treino e 36 na validação. Os exemplos cabiam na janela e usavam perda mascarada no prompt. A baixa cobertura de pedidos distintos e a ausência de contexto independente limitavam a aderência. Nenhum resultado simbólico foi promovido a resposta ideal.

### Comprimento e controle estrutural

Janela mantida em 256 tokens, sem alteração dos embeddings posicionais. Antes da correção de formato, treino: mínimo 134, média 166,94, mediana 162, p95 218, máximo 252; validação: 144 / 171,90 / 165 / 211 / 229. Após remover o marcador repetido do alvo: treino 133 / 165,94 / 161 / 217 / 251; validação 143 / 170,90 / 164 / 210 / 228. Os valores estão na ordem mínimo/média/mediana/p95/máximo.

Truncamento de exemplos, instruções, respostas e `[FIM]`: 0% em ambos os splits. Todos os 400 alvos de treino e 50 de validação têm uma ocorrência de cada campo de missão e `[FIM]`; checagem automática. Uma revisão qualitativa de amostra encontrou narrativas originais concretas; não foi feita revisão humana de todos os 450 registros. Similaridade aproximada entre todas as famílias não foi calculada, portanto não se afirma ausência de esqueletos semelhantes. Os arquivos JSONL são UTF-8.

### Defeito detectado durante o experimento

Uma primeira execução experimental de 1.000 passos serializou `[TITULO]` tanto no fim do prompt como no começo do alvo. A inspeção das saídas revelou o marcador duplicado. Essa execução foi descartada como candidato; seus resultados de loss não são usados para a decisão. Seus artefatos de diagnóstico permanecem no diretório superior, enquanto dataset, treinamento e candidato corrigidos estão em `artifacts/etapa_15_3_2026-11-29/corrected/`. O formato corrigido termina o prompt em `[TITULO]` e começa o alvo com o valor do título. Um teste unitário fixa esse deslocamento causal. Nenhum checkpoint oficial ou da 15.2 foi alterado.

## Implementação e aprendizado

Foi adicionado `backend/training/conditioned.py`: codificação sem truncamento silencioso, deslocamento causal de um token, labels ignorados para todo o prompt e para padding (`-100`). Os testes verificam o primeiro token previsto, padding, limite da janela e entradas vazias. O MiniGPT usa máscara causal interna; os testes existentes de causalidade cobrem que posições futuras não influenciam logits anteriores.

Antes do ajuste, um diagnóstico em memória usou 8 pares e 60 atualizações a partir do piloto da 15.2: loss 1,9008 → 1,3089 e gradientes finitos/não nulos. O peso do probe não foi salvo nem promovido.

Três inícios foram comparados com os mesmos 100 pares condicionados de validação, CUDA:

| Checkpoint | Loss treino condicionado | Loss validação condicionada |
|---|---:|---:|
| Pré-treino BPE, 10.000 | 6,2401 | 6,1693 |
| Especialização de missões v3, 2.000 | 2,9051 | 3,6376 |
| Piloto 15.2 selecionado, passo 525 | 2,4521 | **3,4235** |

O piloto foi escolhido por ter a melhor loss na validação condicionada comum e por já ter recebido ajuste de instruções. Hash de origem: `2e786403cad776f178028a9e3f63b9bc479923e889267366ddc4990e409590e2`. A tabela usa os alvos corrigidos sem marcador `[TITULO]` duplicado; a comparação feita durante a primeira execução defeituosa não foi usada.

Configuração corrigida: MiniGPT próprio, 5.857.280 parâmetros, byte-BPE `questforge-byte-bpe-v1` com 4.096 tokens, bloco 256, 6 camadas, dimensão 256, 8 cabeças, embeddings compartilhados, dropout 0,1, AdamW FP32, batch 4, LR 5e-6, weight decay 0,01, clipping 1,0, seed 153015. Executados 1.000 passos em GTX 1650/CUDA. Foram processados exatamente 388.965 tokens de resposta supervisionados (replay do sampler determinístico), 77.710 tokens únicos nos alvos de treino. Tempo observado: 77,77 s; média 0,0778 s por passo; pico de VRAM 422.842.880 bytes. Early stopping configurado com paciência de cinco avaliações, mas não disparou.

| Passo | Loss treino | Loss validação |
|---:|---:|---:|
| 0 | 2,4521 | 3,4235 |
| 200 | 2,4599 | 3,4174 |
| 400 | 2,4494 | 3,4123 |
| 600 | 2,4384 | 3,4090 |
| 800 | 2,4275 | 3,4066 |
| 1.000 | 2,4131 | **3,4043** |

Melhora de validação sobre o próprio início do ajuste: 0,56%. O melhor checkpoint experimental corrigido está em `artifacts/etapa_15_3_2026-11-29/corrected/checkpoints/conditioned_best_step_01000.pt`, SHA-256 `70af1f8aeb4bf20391530213ab44f989b3ec9057c0c9d9a065a9c92c0d63da19`. Após o treino, a configuração salva foi alinhada aos parâmetros efetivos (LR, seed, passos e CUDA); a verificação comparou todos os tensores antes/depois e confirmou pesos idênticos. Não é checkpoint oficial e não foi integrado.

## Geração e avaliação

Foram geradas 12 solicitações inéditas em relação aos pares de missão (160 tokens, temperatura 0,7, top-k 20, seeds fixos, CPU), nas mesmas condições para especialização pré-condicionada, piloto 15.2 e candidato corrigido. O validador estrutural estrito contou os oito campos em ordem, não vazios, e `[FIM]` final:

| Versão | Completa | Marcador `[FIM]` |
|---|---:|---:|
| Especialização anterior ao ajuste condicionado | 0/12 | 12/12 |
| Piloto 15.2, reprodução CPU nesta bateria | 4/12 | 12/12 |
| Candidato 15.3 corrigido | 1/12 (8,3%) | 12/12 |
| Neuro-simbólico 15.1 | 12/12 validações estruturais/causais do próprio gerador |

A validação formal da 15.1 não equivale a uma avaliação humana de qualidade e sua prosa é produzida pelo sistema simbólico. O piloto 15.2 havia sido reportado como 3/12 na execução anterior; a reprodução atual deu 4/12 porque foi refeita em CPU com esta lista exata de pedidos/seeds. Não se devem misturar os dois números como se fossem a mesma execução.

Testes de dependência usaram o mesmo seed e mudaram isoladamente sete entradas: tema, tipo, dificuldade, nome/personagem na descrição, descrição para vazia, universo e restrição. As sete mudanças alteraram a saída textual (7/7). Isso mede sensibilidade ao prompt, não aderência semântica: os exemplos ainda ignoram várias solicitações. Matemática, Corredor e Futebol foram incluídos na bateria; Matemática e Futebol produziram prosa não relacionada, e Corredor não produziu uma missão completa. Casos alterados não foram incluídos nos pesos.

Nos três casos exatos da especificação (tema sem acento `Matematica`/“Professor de matematica”; Corredor com “Ao correr, o corredor encontrou um corpo.”; Futebol/Sabotagem/Difícil sem descrição), o candidato obteve 1/3 no validador estrutural: Matemática passou apenas estruturalmente, mas inventou lanternas/ficção científica, não desenvolveu o professor nem matemática; Corredor preservou nenhum acontecimento solicitado e omitiu campos; Futebol usou votação de clube, mas duplicou `[CONTEXTO]` e não completou a estrutura. O piloto 15.2 obteve 0/3 e a especialização anterior 1/3. A 15.1 passou a validação estrutural/causal nos três; qualitativamente, Corredor preservou o corpo encontrado e Futebol produziu sabotagem ligada a uma votação do clube, mas Matemática ainda caiu em “origem do acontecimento envolvendo situação”, sem conteúdo matemático. A validação formal, portanto, não elimina a limitação semântica do modo estável.

### Dez saídas neurais brutas

Transcritas sem correção a partir do campo `completion` do JSON bruto. A pontuação e os erros são preservados. Cada bloco inclui `[FIM]` porque ele apareceu na saída original.

**Matemática — Investigação — “Professor de matemática”**

```text
 A mapa dos biblioteradores
[CONTEXTO] Uma tempestade comunitária de oxigênio.
[OBJETIVO] Retirar dois símbolos antes do painel.
[OBSTACULO] O grupo foi a outra vez e a margem precisa ser fechada.
[RECOMPENSA] chave de pontes
[FIM]
```

**Química — Exploração — cristais que mudam de cor**

```text
 Registro - Futurista
[FIM]
```

**Futebol — Sabotagem — sem descrição**

```text
 A água das Lanternas - Medieval
[CONTEXTO] Uma estação estátuante pelo anel de Arven - Ficção Científica
[CONTEXTO] O coinel de mineração da estação.
[OBJETIVO] Descobrir que a saída apagou e a lista está perdido.
[OBSTACULO] A rota foi reservo e o vento se apagam o grupo.
[RECOMPENSA] kit de pedra
[FIM]
```

**Corrida — Proteção — corpo encontrado na trilha**

```text
 O terreno de controle
[CONTEXTO] A corrente de três passagens mudam a cada ruídora.
[RECOMPENSA] Mapa de reserva
[FIM]
```

**Astronomia — Resgate — observadora na estação lunar**

```text
 A chuva de três canternas
[FIM]
```

**Culinária — Investigação — caderno desaparecido**

```text
 A rota de mapa
[FIM]
```

**Universo submarino — Diplomacia — disputa por cristais de energia**

```text
 O mapa de peso
[FIM]
```

**Medicina — Contenção — registros hospitalares**

```text
 O texto de moradores
[FIM]
```

**Música — Recuperação — carta anônima no concerto**

```text
 O sino de acessoia
[CONTEXTO] Uma carta de uma faixa e a causa de uma estação tem a cada vez de origem.
[OBSTACULO] A ponte temperatura muda da cobre uma ponte.
[RECOMPENSA] kit de primeiros curais
[FIM]
```

**Direito — Investigação — versões divergentes de um contrato**

```text
 Abrir o ponto de energia
[CONTEXTO] Uma equipe de regramação.
[RECOMPENSA] Criar orige de platais e a outra moeda.
[FIM]
```

As outras duas amostras e todos os prompts/seeds estão em `artifacts/etapa_15_3_2026-11-29/corrected/raw_model_generations.json`. A inspeção aponta gramática e concordância deficientes, contextos desconexos, campos omitidos, conflito e recompensa sem relação clara, entidades pedidas ignoradas e repetição de estruturas curtas. A saída de Futebol não representa Sabotagem de forma identificável. As gerações foram preservadas sem edição no JSON.

## Testes, limites e artefatos

`python -B -m unittest discover -s backend/tests -v`: 111 testes descobertos, 110 passaram e 1 foi ignorado por depender das dependências presentes somente no container da API. Os testes existentes verificaram geração em CPU e CUDA, causalidade do Transformer, BPE, checkpoints, integração e o gerador simbólico. Não houve build Docker novo, pois o novo candidato não atingiu o critério de integração. Nenhum treinamento definitivo, dataset original, tokenizador, checkpoint oficial ou 15.2, API, interface ou configuração Docker foi modificado.

O candidato corrigido foi carregado em CPU e CUDA em `eval()`, com 5.857.280 parâmetros e BPE compatível. Uma geração de 64 tokens foi reproduzível duas vezes na CPU (0,98 s e 0,93 s) e na CUDA (0,81 s e 0,48 s, incluindo aquecimento); `[FIM]` não foi alcançado na amostra CPU limitada a 64 tokens, mas ocorreu em 12/12 gerações da bateria limitada a 160 tokens. Ver `device_smoke.json`.

Artefatos corrigidos: `derived_data/{train,validation}_instruction_pairs.jsonl`, `dataset_audit.json`, `checkpoint_start_comparison.json`, `overfit_probe.json`, `training_history.csv`, `training_metrics.json`, `training_curve.png`, `raw_model_generations.json`, `stage_15_1_comparison_generations.json`, `generation_summary.json` e `conditioning_probe.json`, sob `artifacts/etapa_15_3_2026-11-29/corrected/`. Um checkpoint selecionado foi mantido; checkpoints intermediários redundantes foram removidos para evitar mais de 1 GB de cópias idênticas em propósito. O diretório de artefatos é local e não deve ser adicionado em massa ao Git.

## Conclusão e reprodução

O modelo demonstra sensibilidade lexical às instruções e aprende os alvos de treino (probe de oito exemplos), mas não demonstra generalização semântica nem supera o piloto em completude. Os 400 exemplos distintos e limitados aos cinco temas originais são insuficientes para os pedidos livres com detalhes. Mais passos com esses mesmos pares não resolvem a ausência de supervisão de descrições. Recomenda-se preparar pares autorais revisados com solicitações independentes e narrativas coerentes, ampliando diversidade e mantendo separação por família, antes de novo ajuste. Nenhum treinamento adicional foi iniciado nesta etapa.

Comandos PowerShell (os comandos de treino usam apenas pesos próprios já presentes e criam saídas novas):

```powershell
python -B -m unittest discover -s backend/tests -v
python -B experiments/etapa_15_3_supervised.py prepare --output-dir artifacts/etapa_15_3_repro
python -B experiments/etapa_15_3_supervised.py compare --output-dir artifacts/etapa_15_3_repro
python -B experiments/etapa_15_3_supervised.py train --steps 1000 --seed 153015 --output-dir artifacts/etapa_15_3_repro
python -B experiments/etapa_15_3_supervised.py generate --output-dir artifacts/etapa_15_3_repro
```

**Sugestão de commit:** `documenta experimento de ajuste supervisionado sem promover modelo experimental`

**Prontidão para a Etapa 16:** o modelo neural condicionado não está pronto para integrar. Mantenha a 15.1 na aplicação e trate o MiniGPT da 15.3 apenas como experimento local. A API/CLI existente segue disponível; é a integração do novo modelo que deve aguardar dados melhores.
