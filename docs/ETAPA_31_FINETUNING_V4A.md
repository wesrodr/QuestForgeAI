# Etapa 31 — Fine-tuning emergencial do Transformer V4-A

**Decisão:** protótipo experimental concluído; não promover e não alterar o modo padrão. O fine-tuning reduziu a perda supervisionada de validação e ampliou a variedade de texto em um pequeno conjunto pareado, mas nenhuma saída neural foi aceita pelos validadores semânticos. As amostras continuam incoerentes. Não integrar este realizador à produção.

## Escopo e integridade dos dados

O inventário da Etapa 30 examinou os checkpoints de pré-treinamento, instruções, missões (melhor) e missões (final). A Etapa 31 escolheu o checkpoint de missões **best, passo 1200**, por ser o pai com melhor resultado anterior em prompts inéditos; não alterou nem sobrescreveu nenhum checkpoint. Arquitetura V4-A: 8 camadas, dimensão 384, 8 cabeças, vocabulário BPE 4.096 e contexto 512. Tokenizador original: SHA-256 `70c1b9c2c6cc73205498b1e0479f963a23ec6bbebc227a329d4a0b1b7da8ae72`.

Foram lidas apenas as divisões autorizadas da base de missões autorais: 400 exemplos de treino (307 famílias) e 50 de validação (43 famílias), sem interseção de famílias. O manifesto reserva outros 50 exemplos para teste; **nenhum registro/texto desse conjunto reservado foi aberto**. Os exemplos combinam tema, tipo e dificuldade com uma representação causal enxuta derivada do contexto; objetivo, obstáculo, recompensa e resposta completa não são inseridos no prompt integral. Na versão por campos, somente campos anteriores pertinentes são condicionados, e o campo atual/futuros permanecem fora da entrada. O loss mask supervisiona apenas os tokens alvo. Não houve truncamento silencioso: o maior exemplo ficou em 368 tokens integrais e 313 por campo, abaixo do limite de 512.

| Preparação | Exemplos de treino | Tokens de entrada | Tokens alvo | Exemplos de validação | Tokens alvo |
|---|---:|---:|---:|---:|---:|
| Integral | 400 | 99.759 | 46.374 | 50 | 6.045 |
| Por campo | 3.200 | 590.456 | 47.506 | 400 | 6.189 |

Manifesto de origem: `20dfc7d5eada0df2fe5b9c271f4a22e2b48441af2b1d176dba881000afca674f`. SHA-256 do checkpoint pai antes e depois: `876cbd65191b7cdb473e090e4e98158c1033427925fdd9bc91c8f3568970846e` (idêntico). Nenhum Aurora, modelo externo, API, dataset adicional ou serviço online foi usado.

## Preparação e fine-tuning

Foram treinados dois realizadores a partir do mesmo checkpoint pai. O modo integral converte um plano em uma missão completa. O modo por campos realiza cada campo em chamadas separadas, preservando dependências por contexto. Decodificação experimental: temperatura 0,7; top-k 40; top-p desativado; penalidade de repetição 1,0; seed local por chamada; janela 512. A saída constrained força apenas as tags e separadores, não o conteúdo nem a coerência.

| Modo | Passos | Tokens alvo processados | Perda de validação inicial → melhor | Tempo treino | Pico CUDA alocado |
|---|---:|---:|---:|---:|---:|
| Integral | 108 | 49.509 | 3,1540 → 2,8001 | 33,5 s | 929.657.344 bytes (~886 MiB) |
| Por campo | 240 | 14.748 | 4,3658 → 2,4488 | 101,3 s | 798.470.656 bytes (~761 MiB) |

Em pilotos de sobreajuste em memória, a perda diminuiu de 2,0205 para 0,5712 (integral, 8 exemplos/12 atualizações) e de 4,0254 para 1,2433 (por campo, 32 exemplos/12 atualizações); houve gradientes finitos e pesos alterados. O piloto integral não gravou checkpoint. Estes sinais confirmam capacidade de atualização, mas não demonstram generalização. O treino principal correspondeu a aproximadamente 1,07 passagem sobre os tokens alvo integrais e 0,31 por campo; a segunda estratégia atingiu o limite de 240 atualizações antes do orçamento nominal de 50 mil tokens. Uma execução combinada inicial do modo por campo encontrou string vazia no parser de geração e foi interrompida no passo 39; o parser foi corrigido para tratar saída vazia, e o treino completo foi refeito em outro diretório. A primeira execução parcial foi preservada e não foi usada na avaliação. Hardware: NVIDIA GeForce GTX 1650. O uso de RAM do processo não foi medido nesta etapa; os valores acima são somente VRAM alocada pelo PyTorch durante treino.

## Avaliação pareada de geração

Foram comparados o pai oficial, o checkpoint integral ajustado e o checkpoint por campo ajustado nos mesmos oito exemplos da validação, com os mesmos pedidos e seeds `61000–61007`, sem fallback. Total: **72 saídas neurais** (3 estados × 3 estratégias × 8 pedidos). Não é uma avaliação do conjunto reservado de teste nem uma estimativa de qualidade populacional. “Schema válido” significa apenas campos/tags na estrutura esperada. “Aceita” exige também rótulos do pedido e filtros adicionais; mesmo isso não substitui avaliação humana.

| Estado | Integral livre: schema / distintos / repetidos | Integral com tags: schema / distintos | Por campo: schema / distintos | Aceitas / 8 em cada estratégia |
|---|---:|---:|---:|---:|
| Checkpoint oficial | 0/8 · 4 · 4 | 8/8 · 8 | 8/8 · 8 | 0 |
| Ajustado integral | 6/8 · 8 · 0 | 8/8 · 8 | 0/8 · 8 | 0 |
| Ajustado por campo | 0/8 · 1 · 7 | 8/8 · 7 | 8/8 · 8 | 0 |

Todos os grupos tiveram **0/8 candidatos aceitos** e **zero acertos de âncora** (objetivo, obstáculo e recompensa). No ajuste integral livre, apenas 1/8 reconheceu os rótulos de tema/tipo/dificuldade, e no integral com tags nenhum acertou o trio. No modo por campos ajustado, os rótulos também falharam em 8/8. A diversidade de strings integral aumentou, mas as estruturas são semanticamente deficientes; o modo integral livre ajustado não deve ser interpretado como narrativa válida. O modo por campo do checkpoint integral falhou em 8/8 esquemas; o modelo por campo livre produziu apenas uma saída distinta em oito. As tags forçadas melhoraram estrutura sem corrigir conteúdo.

| Estratégia | Latência média por pedido (oficial / integral / por campo ajustado) | Mediana de posições processadas (oficial / integral / por campo ajustado) |
|---|---:|---:|
| Integral livre | 2,46 / 1,65 / 0,42 s | 31.265 / 17.419 / 998 |
| Integral com tags | 2,54 / 1,12 / 1,19 s | 38.397 / 11.130 / 7.747 |
| Por campo | 7,67 / 11,18 / 1,38 s | 103.200 / 90.192 / 11.858 |

Posições contam reprocessamento autoregressivo de contexto, não somente tokens novos. O checkpoint ajustado por campo em geração integral livre gerou vazio/repetitivo em vários pedidos; por isso, a baixa latência/contagem reflete término precoce, não eficiência útil. A geração por campos do checkpoint oficial foi a mais lenta nesta amostra; as latências variam com o comprimento de cada saída. VRAM de inferência não foi isolada/medida separadamente.

## Exemplos brutos

Transcrições literais (sem edição manual) do registro `Q013`, seed 61000, para evidenciar a diferença entre formato e qualidade:

**Checkpoint oficial, integral livre — rejeitado**

```text
Os mesmos sinais e os animais diferentes se reduzi-se a uma abelha com a uma ferramentação.
[OBJETIVO] A equipe da reda separa muda e a difere e a redequência da reação.
[OBSTACULO] A linha sem revisa a roda e a carga que o pântano se divide o vento.
[RECOMPENSA] Acesso para a sensora e os animais distintos para a divideia.
[RECOMPENSA] Acta está conhecida por válpes de uma área de uso comando.
[FIM]
```

**Checkpoint integral ajustado, tags constrained — esquema válido, semanticamente rejeitado**

```text
[TEMA] Fantasia
[DIFICULDADE] Fácil
[TIPO] Combate
[TITULO] O abrigo de três mapas
[CONTEXTO] Um coinel teadulas muda de três faixas.
[OBJETIVO] Venô secar uma equipe para o grupo.
[OBSTACULO] A corrida perde perto do câmetro de areia e o pântano não pode ser associado.
[RECOMPENSA] Vágico de filtro de limpezado.
[FIM]
```

**Checkpoint por campo ajustado, geração por campos — tags completas, campos não aderentes ao pedido**

```text
[TEMA] Combate
[DIFICULDADE] Os altequeia
[TIPO] Fantasia
[TITULO] A raça de oxigênio
[CONTEXTO] Difícil
[OBJETIVO] O sistema de uma coleta de rochas e a tapa.
[OBSTACULO] As casas de pâmpadas
[RECOMPENSA] Difas de água
[FIM]
```

Estes registros e os 72 casos estão disponíveis sem pós-processamento em `artifacts/etapa_31_finetune/evaluation_validation8/`. O checkpoint integral livre ajustado em `Q013` compôs oito campos e 0 erros de formato, mas inventou conteúdo sem sentido (“Um coinel teadulas…”, “Venô secar…”, “Vágico…”); consequentemente, não se considera melhoria de qualidade.

## Reprodutibilidade, testes e limites

Em uma repetição controlada com seed manual `77731`, parâmetros e pesos idênticos, as seis combinações (três estados × duas estratégias) produziram exatamente a mesma saída bruta em bytes. Todos os prompts usados respeitaram a janela de 512 tokens; a preparação rejeita qualquer excesso em vez de truncar.

Quatro testes focados passaram: máscara de perda somente no alvo; rejeição explícita de exemplo longo sem truncamento; rejeição de missão estruturalmente completa mas sem ligação causal/âncoras; e rejeição de rótulos de pedido divergentes. `py_compile` também passou para o experimento e os testes. Validadores automáticos são filtros e não substituem revisão qualitativa; nesta etapa, a revisão das amostras confirma falhas gramaticais e causais graves.

Limitações principais: apenas 400 exemplos autorais, grande variabilidade de estilo e baixo número de atualizações; o plano intermediário é textual/compacto e não representa relações causais supervisionadas por dados; condicionamento integral e por campo têm comportamentos distintos; a checagem causal por âncoras é fraca e pode rejeitar narrativas legítimas ou deixar passar incoerências; nenhuma saída aceita significa que não há amostra neural aprovada para comparar como missão. Não houve avaliação cega por leitores humanos nem leitura do split de teste.

## Recomendação e artefatos

Manter o gerador simbólico/combinatório atual como padrão e o Transformer V4-A somente como **experimento offline, sem fallback contabilizado como saída neural**. Não integrar ao backend/UI nem promover checkpoint candidato. Qualquer trabalho futuro de fine-tuning deve melhorar a supervisão de plano→texto com exemplos revistos por humanos e avaliação independente; esta etapa não inicia nova coleta nem treinamento adicional.

Arquivos do experimento:

- `experiments/etapa31_finetune.py` — preparação, piloto, treino e geração neural sem fallback.
- `backend/tests/test_etapa31_neural_realizer.py` — testes negativos e máscara de loss.
- `artifacts/etapa_31_finetune/` — checkpoints candidatos experimentais, logs, manifestos e saídas brutas; não são checkpoints de produção.
- Checkpoint oficial pai permanece em `artifacts/etapa_19_21_run_2026-11-29/21_missions/checkpoints/21_missions_best_00001200.pt`, inalterado.

Não foi executado commit nem push.
