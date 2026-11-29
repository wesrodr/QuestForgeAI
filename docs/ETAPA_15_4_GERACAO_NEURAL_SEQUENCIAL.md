# Etapa 15.4 — geração neural sequencial e avaliação condicionada (29/11/2026)

## Decisão

**Não integrar os candidatos 15.4.** A geração campo a campo e a combinação com missões completas produziram 0/12 missões estruturalmente válidas em cada modo. Houve tags repetidas ou trocadas, conteúdo fragmentado e prompts posteriores que excediam a janela de 256 tokens. O gerador neuro-simbólico da Etapa 15.1 continua sendo o caminho de produção. O treinamento experimental terminou sem alterar checkpoint oficial, arquitetura de produção, tokenizador ou dataset original.

## Fonte e limite dos dados

A auditoria local não encontrou pares independentes de descrição do usuário e missão-alvo. A expansão local contém missões sem pedidos alinhados, e o corpus literário não fornece pares de instrução e resposta de missão. Por isso, nenhum alvo foi inventado: foram derivados cinco pares de préximo campo de cada uma das 400 missões de treino e das 50 de validação. Descrição, universo e restrições ficaram vazios; não houve histórias inéditas supervisionadas. Essa limitação impede avaliar condicionamento a descrições livres como se tivesse sido treinado com esses exemplos.

| Uso | Pares/casos | Fontes | Famílias | Alvos distintos |
|---|---:|---:|---:|---:|
| Campos de treino | 2.000 | 400 missões | 307 | 1.738 campos |
| Campos de validação | 250 | 50 missões | 43 | 236 campos |
| Treino combinado, incluindo missão completa | 2.400 tarefas | 400 missões | — | 400 tarefas completas + 2.000 campos |
| Validação combinada | 300 tarefas | 50 missões | — | 50 tarefas completas + 250 campos |

O conjunto reservado de 50 missões de teste não foi lido para conteúdo nem derivado. Não foram baixados datasets nem utilizados modelos ou APIs externos. Os pedidos de avaliação foram escritos após os dois ajustes experimentais; portanto, embora não tenham virado alvos de treino, a bateria não foi pré-registrada antes dos ajustes. Os mesmos 12 prompts e seeds foram pareados entre os modelos.

## Configuração dos experimentos

- MiniGPT BPE autoral, **5.857.280 parâmetros**, janela de 256 tokens; tokenizer `questforge-byte-bpe-v1` (4096 entradas).
- Checkpoint inicial comum: piloto da 15.2, passo real 525, SHA-256 `2e786403cad776f178028a9e3f63b9bc479923e889267366ddc4990e409590e2`.
- Otimizador AdamW, batch 4, LR `5e-6`, weight decay `0.01`, clipping `1.0`, seed `154041`, avaliação a cada 100 passos, CUDA/FP32 na GTX 1650.
- Campos: alvo mascarado supervisionado e ordem Contexto — Objetivo — Obstáculo — Recompensa — Título; os campos posteriores condicionam-se aos anteriores disponíveis. Nenhum prompt/alvo foi truncado no preparo.
- Dois ajustes de 500 passos, sem ajuste adicional após a avaliação.

| Candidato | Loss treino inicial — final | Validação inicial — melhor | Melhor passo | Tempo | Pico CUDA | SHA-256 do checkpoint |
|---|---:|---:|---:|---:|---:|---|
| Campos sequenciais | 3,3964 — 2,8212 | 4,1411 — 3,6181 | 500 | 58,28 s | 446.515.712 B | `deaf74bc67d73d53e187aa3e5710d1a7e1fc9212eefe4857e932544411d2d18a` |
| Campos + missão completa | 3,0099 — 2,7093 | 3,8467 — 3,5631 | 500 | 65,50 s | 470.111.744 B | `c431068714aee74d415c7e0489497b7b72a345f5314973fae4c5c1c3baf8ca8b` |

A métrica combinada acompanha a média das tarefas do treino combinado; a loss de campos isolada no passo 500 foi 3,6585 e a de missão completa 3,4662. Os checkpoints experimentais foram salvos apenas em `artifacts/etapa_15_4_2026-11-29/checkpoints/`, ignorados pelo Git e separados dos pesos oficiais.

## Avaliação pareada de geração

Cada abordagem recebeu os mesmos 12 pedidos/seeds: Matemática, Corredor, Futebol, Química, Música, civilização submarina personalizada, Astronomia, Educação, Natureza, Tecnologia, Arqueologia e Medicina. A execução foi em CPU para inferência. A validação — estrutural estrita; não representa nota automática de gramática ou causalidade.

| Geração | Missões válidas (8 campos em ordem e `[FIM]`) | Todos os 8 campos aparecem exatamente uma vez | `[FIM]` exatamente uma vez | Erros de janela/geração |
|---|---:|---:|---:|---:|
| Piloto 15.2 (geração completa) | 1/12 (8,3%) | 1/12 | 12/12 | 0 |
| Candidato 15.3 (geração completa) | 2/12 (16,7%) | 2/12 | 12/12 | 0 |
| 15.4 — campos sequenciais | 0/12 (0%) | 0/12 | 6/12 | 6/12 |
| 15.4 — combinado | 0/12 (0%) | 0/12 | 2/12 | 10/12 |
| Etapa 15.1 — neuro-simbólico | 12/12 (100%) | 12/12 | 12/12 | 0 |

A linha 15.1 descreve aprovação do validador estrutural, não uma avaliação humana de qualidade semântica. O candidato 15.3 ficou acima do piloto na validade estrita nesta bateria, mas ainda muito abaixo do padrão de integração. Os erros de 15.4 surgiram em campos posteriores quando o prompt cresceu além da janela; o orquestrador rejeitou esses prompts sem truncar informação. Nos campos gerados também aparecem texto sem sentido, tags internas em lugar indevido e repetição de marcadores. A qualidade gramatical, coerência causal e aderência temática foram avaliadas qualitativamente e são insuficientes; não se atribuiu nota numérica subjetiva.

### Controle de fronteira

A versão inicial da avaliação permitia continuar um campo até o limite de tokens quando o modelo emitia um marcador estrutural inesperado. O helper experimental foi corrigido para detectar qualquer marcador completo e preservar qual marcador encerrou o campo. Isso evita contaminar a préxima etapa de uma execução futura; **não corrige a linguagem já aprendida nem altera os números/saídas históricos acima**. Um teste unitário direcionado confirma a parada em marcador inesperado e a preservação do texto bruto. A bateria completa não foi repetida após essa correção para evitar trocar a evidência já observada por uma execução posterior adaptada.

## Saídas neurais brutas (10 exemplos)

Os dez blocos abaixo são textos efetivamente armazenados no arquivo bruto da avaliação, sem revisão ou correção editorial. Foram escolhidos cinco por candidato; tags inválidas e linguagem defeituosa são preservadas deliberadamente.

### stage_15_4_sequential — math_exact (seed 154401)

Pedido: tema **Matematica**, tipo **Investigação**, dificuldade **Média**.

```text
[TEMA] Matematica
[DIFICULDADE] Média
[TIPO] Investigação
[TITULO] V
[RECOMPENSA]Urstituto
[CONTEXTO] Uminés, massaparece para orientar.
[OBJETIVO] Ana de acesso
[CONTEXTO]O carga foi tomado na rotente no alto de Evacua.
[OBSTACULO] Aodas mudam a trilha de pedra e a chuvança.
[RECOMPENSA] Toreador de cão
[FIM]Unibus de feira
[FIM] Um grupo de túpula.
[FIM]Aodo de cobre
[FIM] Um grupo de cobre o traje para o grupo.
[FIM] Um gelo comunitário de carga comumas para o cão de car
[FIM]
```

### stage_15_4_sequential — runner_exact (seed 154402)

Pedido: tema **Corredor**, tipo **Proteção**, dificuldade **Média**.

```text
[TEMA] Corredor
[DIFICULDADE] Média
[TIPO] Proteção
[TITULO] Ao dia de aceita para a próxima.
[RECOMPENSA]Aoel de Arven Kit - Futurista.
[CONTEXTO] A reservo de cobração
[CONTEXTO]Orâneo sem tocar entre o porto de uma regra.
[OBJETIVO] Vatigar as três pontes de controle e os dois grupores de uma flula de uma roda.
[OBSTACULO] A reserva mudança de uma rota que abre o gelo etifica o grupo de uso.
[RECOMPENSA] V
[FIM]Dativas de gravata
[FIM] Um módulo de corea de energia
[FIM] Uma sonda de carga comunitária e os artes de citagem de cada qual de cobre o madeira.
[FIM] Uma ponte de carga a cada área de abrigo
[FIM]
```

### stage_15_4_sequential — football_exact (seed 154403)

Pedido: tema **Futebol**, tipo **Sabotagem**, dificuldade **Difícil**.

```text
[TEMA] Futebol
[DIFICULDADE] Difícil
[TIPO] Sabotagem
[TITULO] Uma estação muda de um arquivo.
[RECOMPENSA]Lualesivindário
[CONTEXTO] Entorâneo
[CONTEXTO]A mapa de uma sala de três grupotas de uma feira de um lado de energia.
[OBJETIVO] Regociar um limite e registrar o teto.
[OBSTACULO] Aolha está longe e a ponte está atrás do lado.
[RECOMPENSA] Unstrual
[FIM]Uma rotação de cole equipe kit de tágua.
[FIM]Astra de bloque
[FIM] Uma sonda de cobre equipe
[FIM] Uma rodadada perdida no armário de uma saída.
[FIM] Uma cada de finalda por
[FIM]
```

### stage_15_4_sequential — chemistry_new (seed 154404)

Pedido: tema **Química**, tipo **Investigação**, dificuldade **Média**.

```text
[TEMA] Química
[DIFICULDADE] Média
[TIPO] Investigação
[TITULO] A voz de abrigos
[CONTEXTO]A copestade de curados de abrigo
[CONTEXTO] Destos mudam de três marcadores.
[OBJETIVO] Verturar a rota e retirar o arquivo de uma roda.
[OBSTACULO] A voz de tanga está longe
[RECOMPENSA] ada
[RECOMPENSA], sinaiss de táguais
[FIM]es de cópia
[FIM] Um pesco de reserva.
[RECOMPENSA]Unstro no clube de feira
[FIM] Um grupo de cobre o vento sem separar uma ronda.
[FIM] Uma poeira de cobre de relógiores
[FIM]
```

### stage_15_4_sequential — music_new (seed 154405)

Pedido: tema **Música**, tipo **Proteção**, dificuldade **Difícil**.

```text
[TEMA] Música
[DIFICULDADE] Difícil
[TIPO] Proteção
[CONTEXTO] Vercepta e a mesma falha de umidade de energia.
[RECOMPENSA]Aquivo
[FIM]Instruir a feira equência de energia.
[RECOMPENSA]Unstrução de umidade de módula
[FIM] Um trajeto de transmitir a cada sonda.
[FIM]Um
[OBJETIVO] Recuperar a área de moentes e a rota dos lacunares.
[FIM] Um mapado de roda para o laboratório.
[RECOMPENSA] Acesso de manualizas.
[FIM] Um sinador de madeira de cobra.
[FIM] Uma cada de finalda.
[OBSTACULO] Acorda para um epital de cobre um peso de manitenção para a flube.
[FIM] Uma áoa.
[FIM] Uma flubeda de carga com a áreal.
[FIM] Um grupo de reserva de pesado.
[FIM] kit de carrimônia de
```

### stage_15_4_combined — math_exact (seed 154401)

Pedido: tema **Matematica**, tipo **Investigação**, dificuldade **Média**.

```text
[TEMA] Matematica
[DIFICULDADE] Média
[TIPO] Investigação
[TITULO] Aoje de painel
[RECOMPENSA] kit de energia
[CONTEXTO] Uminumaça do Eco - Medieval
[CONTEXTO] O sistema de cobre uma rota de regiões de um terreno de energia.
[OBJETIVO] Definir uma cobração comunitária e localizar uma aldeia sem interromple.
[OBSTACULO] O terreno muda na a ponte de pedra e a chuva já a vizinha de uma feira.
[RECOMPENSA] Sígena
[FIM] Um acesso de módulo de manutenção para os próximos.
[FIM] Calvessar as fras e a rota dos curadores de câmara.
[FIM] Uma guilda do Ceresão de mani.
[RECOMPENSA] Um finaldo público para o cópiador
[FIM]
```

### stage_15_4_combined — runner_exact (seed 154402)

Pedido: tema **Corredor**, tipo **Proteção**, dificuldade **Média**.

```text
[TEMA] Corredor
[DIFICULDADE] Média
[TIPO] Proteção
[CONTEXTO] A reservo de cobração
[CONTEXTO]O pesquisado e uma caça de pesa.
[RECOMPENSA]eval
[FIM]Uma de uma rota comunitária
[FIM] Planores
[FIM]es de térculo monitores de três oficiais.
[RECOMPENSA] Mapa
[FIM] Um acesso de
[OBJETIVO] Moradores e manter a saída para a margem.
[FIM] Acordo e a rota de peso temperativa.
[FIM] Um sistema de cobre de poeira.
[FIM] Uma estação escolar
[FIM] Uma cobre a guilda de painel.
[FIM] Um painel de
[OBSTACULO] Apresentagem para o cão e as duas guildas.
[FIM] Acessão.
[FIM] Um e o caminho de reserva a feira e os mensaqueiaram a cada áreagem do cobre.
[FIM] Uma flula com o módulo de horário.
[FIM] Um a pâ
```

### stage_15_4_combined — football_exact (seed 154403)

Pedido: tema **Futebol**, tipo **Sabotagem**, dificuldade **Difícil**.

```text
[TEMA] Futebol
[DIFICULDADE] Difícil
[TIPO] Sabotagem
[TITULO] Uma estação de um epsclem um peso de arquipe e o calor principal é diferente.
[RECOMPENSA] Auro de peso e o peso está longe.
[CONTEXTO] Entorâneo
[CONTEXTO] Uma saída perde uma sala de um grupo por quê.
[OBJETIVO] Comparar a saída de três marcos
[CONTEXTO]Despões e apontar o grupo de uso.
[OBSTACULO] Antes mudam a rota de um lado de arquivores
[RECOMPENSA] mapa de coleta.
[RECOMPENSA] mapa corriego
[FIM] Um vento de rota
[FIM] Uma reserva cobre de rota final e a rota de feira.
[FIM] Um tanco de cobra a rota e a rota de cobre a áreagem.
[FIM] Um grupo de
[FIM]
```

### stage_15_4_combined — chemistry_new (seed 154404)

Pedido: tema **Química**, tipo **Investigação**, dificuldade **Média**.

```text
[TEMA] Química
[DIFICULDADE] Média
[TIPO] Investigação
[CONTEXTO] Togociar um mapa e uma sonda de gelo e uma rota que abre em duas paredes.
[OBSTACULO] O calor de tinta
[RECOMPENSA] kit de Pombos
[FIM] Um cobre bloque de flutura com uma saída de carga.
[RECOMPENSA] Termo de pâ
[OBJETIVO] Criar a rota da coleta de clínica, mas a rede de cobre de coores.
[FIM] Uma feira de cópial de cobre
[FIM] Um cão de cobre a cada vez ao mesmo caminho do próximo.
[FIM] Uma área do arquipe de pedra de car
[OBSTACULO] Uma guilda com um fino de piso e a cada qualoda.
[FIM] Cada por uma roda por trunica de pesquisa.
[FIM] Um gravadaltro de trepo de cobre a bateria no cobrante.
[FIM] Um peso por uma o tandro de raí
```

### stage_15_4_combined — music_new (seed 154405)

Pedido: tema **Música**, tipo **Proteção**, dificuldade **Difícil**.

```text
[TEMA] Música
[DIFICULDADE] Difícil
[TIPO] Proteção
[CONTEXTO] Ver a rota e a mesma.
[RECOMPENSA]O carga de carga
[FIM] Um cobre de cozinha.
[FIM] Acordo
[FIM] Um gelo remote de artes
[FIM] Uma feira comunitária.
[RECOMPENSA] Cientígena
[FIM] Um gelo de coleira
[FIM] Uma
[OBJETIVO] Recuperar a área de pis fumais.
[FIM] Um reservado pela guilda.
[FIM] Um suminel de fluxo de feira.
[FIM] Um a cada somite de controle de cobra.
[FIM] Um traça na estrubida.
[FIM] Aces
[OBSTACULO] Acorda para um epústica.
[FIM] Apresentador de foto para a cobreutiza.
[FIM] Achas para a cada o laboratório de carrrono.
[FIM] Um mótico sem se a fumaça.
[FIM] Segueira.
[FIM] O repada por a
```

## Aderência, qualidade e limitações

- **Estrutura automatizada:** 0/12 válidas nos dois candidatos. Os campos frequentemente contém tags repetidas, ausentes ou deslocadas; em 6 e 10 casos respectivamente, houve erro por prompt além da janela.
- **Gramática, coerência, repetição, verificabilidade e aderência a tema/tipo/dificuldade:** inspeção qualitativa das saídas brutas revela fragmentos e associações não confiáveis. As condições de sucesso e recompensas não podem ser consideradas confiáveis. Não há escore humano agregado nem avaliação de similaridade automatizada; não afirmamos resultado inexistente.
- **Controle experimental:** mesmos prompts, seeds e checkpoint inicial. A reprodutibilidade decorre de seeds locais por campo; não foi medida diversidade estatéstica fora desses 12 casos. O conjunto de avaliação foi definido após os ajustes e isso — uma limitação metodológica.
- **Capacidade do dataset:** 0 descrições independentes e 0 novas respostas completas. O experimento testa reorganização dos campos existentes, não aquisição de conhecimento geral nem treinamento de condicionamento de entrada livre.
- **Janela:** 256 tokens por chamada; não há truncamento silencioso. Campos gerados anteriormente aumentam o prompt dos campos seguintes.

## Testes e artefatos

A suíte local completa executou **114 testes: 113 passaram e 1 foi ignorado** por depender de bibliotecas disponíveis somente no container. Inclui pequenos testes sintéticos de treino em diretórios temporários; nenhum deles retoma ou altera os checkpoints deste experimento. O teste específico 15.4 cobre dependência somente de campos anteriores, montagem e interrupção diante de marcador estrutural inesperado. `git diff --check` foi executado; o Git emitiu avisos de normalização CRLF em vários arquivos do repositório, sem mudanças de conteúdo relacionadas a essa etapa.

Arquivos principais:

- `experiments/etapa_15_4_sequential.py` — preparação, treinamento experimental, inferência sequencial e resumo.
- `backend/tests/test_sequential_generation.py` — testes da estratégia sequencial.
- `artifacts/etapa_15_4_2026-11-29/fields_history.csv`, `combined_history.csv`, métricas JSON e `validation_loss.png` — evolução de loss e parâmetros medidos.
- `raw_generations.json` — saídas completas brutas pareadas; `generation_summary.json` — contagens estruturais.
- `dataset_audit.json`, `combined_data_audit.json`, `derived_data/` e `evaluation_requests.json` — proveniência, tarefas derivadas e bateria de avaliação.
- `checkpoints/` — dois pesos experimentais locais; não são pesos oficiais nem foram integrados.

## Recomendação e comandos

Não recomendo treinamento adicional usando o mesmo dataset sem aumentar primeiro dados independentes de instrução/descrição com respostas de missão alinhadas e revisão de qualidade. Para integração neural, a prioridade — um corpus autoral de pares de pedido e missão, com divisão por famílias antes do treino; perdas menores sozinhas não justificam promoção. Até então, mantenha a Etapa 15.1 como padrão e trate o MiniGPT apenas como experimento.

Para reproduzir a avaliação registrada (sem treinamento):

```powershell
python -B experiments/etapa_15_4_sequential.py summarize
```

Para executar o treino experimental novamente, somente se deliberadamente necessário (não foi reexecutado após os resultados registrados):

```powershell
python -B experiments/etapa_15_4_sequential.py train --mode fields --steps 500
```
