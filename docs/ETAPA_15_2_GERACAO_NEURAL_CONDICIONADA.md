# Etapa 15.2 — Geração neural condicionada por instruções

**Data:** 28/11/2026  
**Status:** diagnóstico e pilotos concluídos; modo neural não integrado à aplicação.

## Resumo

O experimento reaproveitou o MiniGPT BPE autoral especializado, com 5.857.280 parâmetros, tokenizador byte-BPE próprio de 4.096 IDs e janela de 256 tokens. Foram criados pares condicionados a partir somente dos 400 registros de treino e 50 de validação. Os 50 registros de teste não foram tokenizados, derivados nem avaliados; o arquivo fonte é enumerado pelo manifesto, e apenas índices de treino/validação são selecionados para formar os pares.

O piloto de 600 passos reduziu a loss de validação do formato condicionado de 3,6392 para 3,4235 no checkpoint escolhido. Isso corresponde a uma melhora de 5,93% nessa loss experimental. Na comparação pareada de 12 solicitações inéditas, com os mesmos prompts, seeds, temperatura 0,7 e top-k 20, a completude estrutural estrita subiu de 0/12 para 3/12. Todas as 12 saídas de ambos os modelos terminaram em `[FIM]`, mas a maior parte das saídas continuou gramaticalmente defeituosa, fora do tema ou sem relação com a descrição. O sinal de loss não se converteu em qualidade suficiente para uso.

O gerador da aplicação permanece na versão neuro-simbólica da Etapa 15.1. Nenhum checkpoint oficial, dataset, tokenizador, arquitetura de produção, frontend, API ou Docker foi alterado.

## Diagnóstico arquitetural

O MiniGPT anterior é um decoder Transformer autoral de seis camadas, dimensão 256, oito cabeças, embeddings amarrados e 5.857.280 parâmetros. O BPE é implementado no projeto e contém vocabulário de 4.096 IDs; o checkpoint inclui a configuração, estado do otimizador, estado RNG, histórico e snapshot do tokenizador.

O pré-treinamento teve objetivo de próximo token sobre prosa literária e sequências de missões. A especialização continuou o mesmo objetivo sobre sequências de missão: o prefixo `[TEMA]`, `[DIFICULDADE]`, `[TIPO]` e `[TITULO]` aparece antes da continuação, e a loss de alguns campos iniciais é mascarada. Isso oferece condicionamento limitado por categorias já vistas. Os dados não contêm pares independentes de solicitação livre e resposta; descrições, universos e restrições fornecidos pelo usuário não foram apresentados como instruções separadas.

O dataset próprio tem 500 registros: 400 treino, 50 validação e 50 teste reservado. O corpus literário processado tem 81 obras únicas, cerca de 3,81 milhões de palavras, divididas em 69 obras de treino e 12 de validação. A especialização v3 reduziu a loss de validação das missões para 3,4302, enquanto a loss da validação literária passou de 4,5572 no início da especialização para 5,4489 no final. Essa diferença é evidência de piora na distribuição literária durante a especialização, embora não prove perda uniforme de toda habilidade linguística.

As limitações confirmadas neste experimento são: a continuação textual não aprendeu a usar de forma confiável descrições inéditas; as narrativas em BPE omitiram campos ou repetiram tags; a forma correta dos rótulos solicitados não assegurou conteúdo compatível; e a loss de validação, isoladamente, superestimaria o avanço prático. A dimensão do modelo e a quantidade/forma dos dados são restrições plausíveis, mas este experimento não isolou causalmente cada uma delas.

O histórico do pré-treinamento BPE mostra loss de treino/validação de 8,3508/8,3493 no passo 0 e 4,3667/4,5572 no passo 10.000. No histórico da especialização v3, a loss de missão foi 6,5987/6,2251 no passo 0 e 2,5374/3,4302 no passo 2.000; o melhor checkpoint de missão registrado ficou no passo 2.000. As configurações originais foram AdamW/FP32, batch 4, block 256, 6 camadas, 8 cabeças, dimensão 256 e vocabulário BPE 4096. As curvas completas e registros por avaliação estão exportados em `checkpoint_history.json`; configuração e estado do dispositivo em `checkpoint_inventory.json` e `environment_and_scope.json`.

## Contribuição neural da versão estável

O checkpoint v2 tem 3.850 parâmetros e foi carregado em modo `eval`. A comparação incluiu 12 solicitações idênticas em `neural`, `random_weights` e `uniform`, totalizando 36 gerações válidas e zero erros de execução. A intenção selecionada pelo planejador treinado diferiu da seleção uniforme em 7/12 pedidos e dos pesos aleatórios em 4/12. Essa é uma contribuição neural observável para a escolha de intenção e para o plano simbólico subsequente.

O checkpoint v2 não produz o texto dos campos. Título, contexto, objetivo, obstáculo e recompensa são escolhidos/realizados pelos componentes simbólicos. Portanto, as missões bem formadas da versão estável não são evidência de geração neural de narrativa. O comparativo completo por pedido e probabilidades está em `artifacts/etapa_15_2_2026-11-29/hybrid_mode_comparison.json`.

## Checkpoints e tokenizador

| Checkpoint | Iteração registrada | Parâmetros | Tamanho | SHA-256 |
|---|---:|---:|---:|---|
| `checkpoints/etapa_11_4_2026-11-26/pretraining/questforge_pretraining_best_010000.pt` | 10.000 | 5.857.280 | 72.056.261 bytes | `2d65f9dffb7ec89a13a0a03852c2cf26a8ad1c71169132a2e52ae794033757cd` |
| `checkpoints/etapa_11_4_2026-11-26/specialization_from_best_v3/questforge_specialization_from_best_v3_best_002000.pt` | 2.000 | 5.857.280 | 72.054.533 bytes | `34ca237cf0dc2e9c44cb1a78c6244732dca0341145f720772d2398f81ee8f40b` |
| `checkpoints/hybrid/narrative_planner_best_v2.pt` | planejador v2 | 3.850 | 20.141 bytes | `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8` |
| Piloto experimental da Etapa 15.2, passo selecionado 525 | 525 | 5.857.280 | 72.054.341 bytes | `2e786403cad776f178028a9e3f63b9bc479923e889267366ddc4990e409590e2` |

Os dois MiniGPT BPE e os dois pilotos experimentais carregam estritamente na arquitetura MiniGPT existente, com vocab_size 4.096, block_size 256 e snapshot `questforge-byte-bpe-v1`. O hash do snapshot do tokenizador é `8e4184733057ee03895d1ba3d5967d2c53f1a199ff38d076cd43996ea6dd064b`. O loader de geração reconstruiu o tokenizador do checkpoint e colocou o modelo em `eval`. Os checksums dos pesos oficiais foram registrados antes/depois da experiência; apenas os novos arquivos do piloto foram criados sob `artifacts/etapa_15_2_2026-11-29/checkpoints/`.

Inventário completo, configurações armazenadas, estados de otimizador/RNG e compatibilidade: `artifacts/etapa_15_2_2026-11-29/checkpoint_inventory.json`; históricos completos: `checkpoint_history.json`; ambiente e escopo de dados: `environment_and_scope.json`.

## Estratégia e dados derivados

Foi escolhida a alternativa A como experimento: adaptar o MiniGPT BPE especializado já treinado pelo projeto, sem criar uma arquitetura maior. A alternativa B aumentaria a complexidade de balancear replay literário com apenas 400 missões; C e D não teriam base de dados suficiente nem tempo para demonstrar qualidade superior.

O script `experiments/etapa_15_2_probe.py` deriva uma entrada curta `[INSTRUCAO]` com tema, tipo e dificuldade; o alvo é a continuação original a partir do conteúdo posterior a `[TITULO]`. A loss é calculada somente nos tokens do alvo, com o token de `[TITULO]` na entrada. Não foram criados objetivos, descrições ou exemplos narrativos artificiais. O campo opcional de descrição/universo/restrições foi incluído vazio nos prompts de treino, pois o dataset não possui uma solicitação separada que permita derivá-lo sem vazamento da resposta.

Foram exportados 400 pares de treino e 50 pares de validação em `artifacts/etapa_15_2_2026-11-29/derived_data/`. Todos couberam em 256 tokens; a mediana de entrada mais alvo foi 162 tokens. O manifesto foi usado para excluir linhas marcadas `test` antes da tokenização e preparação dos pares. O teste reservado não participou de loss, seleção, sondagem ou geração.

## Ambiente e treinamento

- Windows 11; Python 3.14.4; PyTorch 2.14.1+cu130.
- CUDA disponível; NVIDIA GeForce GTX 1650, 4.096 MiB de VRAM.
- MiniGPT BPE: FP32, AdamW, batch 4, block 256, learning rate `1e-5`, weight decay `0.01`, clipping `1.0`, dropout `0.1`, seed 152027.
- O primeiro piloto foi de 200 passos e confirmou carregamento, gradientes não nulos e uso aproximado de 351 MB de VRAM.
- A segunda rodada teve orçamento máximo de 600 passos, avaliação a cada 25 passos e parada após oito avaliações sem melhoria superior a `1e-4`. A rodada atingiu 600 passos; o estado escolhido pela regra de melhoria mínima foi o passo 525.
- Tempo medido da rodada de 600 passos, incluindo avaliações: 60,15 s. Pico CUDA: 400.357.888 bytes. Foram processados 462.944 tokens de entrada nos updates, ou aproximadamente 7.696 tokens/s incluindo o tempo das avaliações.
- Loss do formato condicionado no passo 0: treino 2,9077; validação 3,6392. No passo 525 escolhido: treino 2,4519; validação 3,4235. No passo 600 observado: treino 2,4318; validação 3,4234. A diferença adicional de 0,000074 no passo 600 ficou abaixo do limiar de melhoria de `1e-4`; por isso o checkpoint salvo permanece no passo 525.

O checkpoint do passo 525 é usado apenas para inferência. O estado do otimizador foi restaurado para o passo selecionado antes de salvar, mas o estado RNG salvo representa o fim da execução no passo 600; não se deve retomá-lo como continuação exata de treinamento. Para geração, cada seed foi definida explicitamente e repetiu a mesma saída dentro do mesmo dispositivo.

O histórico está em `pilot_history_600.csv` e `pilot_metrics.json`; gráfico disponível em `pilot_training_curve.png`. Foram preservados dois checkpoints de 200 passos: uma primeira sonda com formato de entrada menor e a rodada comparável com placeholders opcionais. Nenhum pacote foi instalado.

## Avaliação pareada do MiniGPT

Foram avaliadas 12 solicitações inéditas: Matemática (caso “Professor de matemática”), Química, Futebol, Corrida, Astronomia, Culinária, civilização submarina personalizada, Medicina, Música, Arquitetura, Direito e Agricultura. Há exemplos sem descrição, com pessoa, objeto, acontecimento, local, universo personalizado e restrição. Cada pedido foi executado com o mesmo prompt e seed antes/depois; temperatura 0,7, top-k 20 e até 160 novos tokens, com parada em `[FIM]`. O limite de 160 foi escolhido para esta bateria diagnóstica e está abaixo do máximo suportado de 800.

| Métrica automatizada | BPE especializado, antes | Piloto de instruções, depois |
|---|---:|---:|
| Solicitações pareadas | 12 | 12 |
| `[FIM]` presente | 12/12 | 12/12 |
| Oito campos obrigatórios exatamente uma vez e na ordem | 0/12 (0%) | 3/12 (25%) |
| Saídas com campos repetidos | 0/12 | 2/12 |
| Descrições com pelo menos uma palavra de conteúdo repetida no texto gerado | 0/12 | 2/12 |
| Narrativas textuais exatamente distintas entre seeds | 12/12 | 12/12 |
| Títulos exatamente distintos | 12/12 | 12/12 |
| Dice médio/máximo de bigramas até a missão de treino mais próxima | 0,0478 / 0,1463 | 0,1074 / 0,1509 |
| Dice médio/máximo entre pares de gerações | 0,0048 / 0,2500 | 0,0685 / 0,2609 |

A medida lexical de descrição é apenas contagem de sobreposição de palavras e não mede compreensão semântica. O Dice utiliza bigramas normalizados; a referência de treino contém somente os 400 alvos de treino. Similaridade lexical baixa não prova novidade ou diversidade semântica, especialmente porque as saídas são em grande parte malformadas. As 12 strings e títulos diferentes também não provam diversidade semântica. O comparador e os resultados individuais estão em `automatic_metrics.json`; as saídas brutas estão em `baseline_bpe_generations.json` e `pilot_generations.json`.

### Revisão qualitativa

A leitura manual das 12 saídas do piloto confirma que a loss menor não tornou o resultado utilizável:

- **Matemática:** o pedido identifica um professor de matemática; o texto muda para uma praça e uma rota, sem incidente matemático nem professor.
- **Futebol/Sabotagem:** aparecem referências vagas a clube/equipe, mas o título é deformado e o objetivo vira localizar rota/reserva; o campo `[CONTEXTO]` se repete. Não é uma missão de sabotagem coerente.
- **Universo submarino:** o título “Acordo de arma de pedra” é seguido imediatamente por `[FIM]`; não há contexto, objetivo, obstáculo ou recompensa.
- **Química:** cristais que mudam de cor não aparecem na continuação; a narrativa trata de tempestade, mapa e termos sem sentido.
- **Corrida:** o texto salta do título para obstáculo e recompensa, omitindo contexto e objetivo e ignorando o corpo encontrado na trilha.

As tags e os valores dos campos da solicitação são preservados como prefixo. Isso é contexto fornecido ao modelo, não uma decisão gerada. A amostra não mostra aproveitamento confiável do conteúdo após o prefixo. Os textos não foram corrigidos para esta revisão; exemplos completos e sem edição estão anexados abaixo e no JSON bruto.

Esta revisão qualitativa foi feita por uma única leitura das 12 saídas; não é uma avaliação humana cega nem um estudo com múltiplos avaliadores.

## Amostras brutas do modelo neural

As cinco amostras integrais abaixo foram copiadas sem revisão textual do JSON bruto gerado pelo checkpoint experimental. Saídas adicionais estão em `pilot_generations.json`.


### math_entity_only

```text
[INSTRUCAO] Gere uma missão.
[TEMA] Matemática
[DIFICULDADE] Média
[TIPO] Investigação
[UNIVERSO] 
[DESCRICAO] Professor de matemática
[RESTRICOES] 
[TITULO] A praça de courora - Ficção Científica
[CONTEXTO] Uma rota comunitária instavisado em querem a rota de um atalho.
[OBJETIVO] Levar uma estação sem interromper a feira e o outro morado.
[OBSTACULO] Os córregos ficam com um grupo para cada aves dadosão.
[RECOMPENSA] Acessaro de coletas de gravidade.
[FIM]
```

### football_no_description

```text
[INSTRUCAO] Gere uma missão.
[TEMA] Futebol
[DIFICULDADE] Difícil
[TIPO] Sabotagem
[UNIVERSO] 
[DESCRICAO] 
[RESTRICOES] 
[TITULO] A rota dos bescos querem de um madeira
[CONTEXTO] Pegagens cobrem os molhos da lua
[CONTEXTO] Uma rota de clube os grupores de uma equipe sem interromper a pisca de támbolo.
[OBJETIVO] Localizar a rota e abrir a reserva comunitária.
[OBSTACULO] A estrada está transportável de cobrente e a ponte está longe está revista.
[RECOMPENSA] Acordo de anunciar a outra comunicação e abre a rota de orijo.
[FIM]
```

### custom_universe

```text
[INSTRUCAO] Gere uma missão.
[TEMA] Civilização submarina
[DIFICULDADE] Média
[TIPO] Diplomacia
[UNIVERSO] Uma civilização submarina que utiliza cristais como fonte de energia
[DESCRICAO] Duas comunidades disputam cristais usados para energia.
[RESTRICOES] 
[TITULO] Acordo de arma de pedra
[FIM]
```

### chem_short

```text
[INSTRUCAO] Gere uma missão.
[TEMA] Química
[DIFICULDADE] Fácil
[TIPO] Exploração
[UNIVERSO] 
[DESCRICAO] Uma estudante encontra cristais que mudam de cor ao amanhecer.
[RESTRICOES] 
[TITULO] A rota de carga
[CONTEXTO] Uma tempestade de gelo e um mapa revisa a cada saída.
[OBJETIVO] Descobrir sua módula para oriclo comida com o mesmo.
[OBSTACULO] O grupo não aparece a rota e a chuva não temperativa.
[RECOMPENSA] Cópia de cobôsticos.
[FIM]
```

### running_event

```text
[INSTRUCAO] Gere uma missão.
[TEMA] Corrida
[DIFICULDADE] Média
[TIPO] Proteção
[UNIVERSO] 
[DESCRICAO] Ao correr, a atleta encontra um corpo na trilha.
[RESTRICOES] 
[TITULO] O painel de um sistema de cobóticos.
[OBSTACULO] O fogo muda a cada vez e os sinais que sejam acesso.
[RECOMPENSA] kit de uma placa de gravação.
[FIM]
```
## CPU, reprodutibilidade e validação técnica

O loader executou o checkpoint experimental em CPU e GPU, ambos em modo de avaliação e com tokenizador compatível. Uma amostra limitada a 40 tokens levou 1,55 s na primeira execução CPU e 0,85 s na primeira execução CUDA; as repetições aquecidas levaram 0,81 s e 0,46 s. A mesma seed reproduziu a mesma saída duas vezes dentro de cada dispositivo. CPU e CUDA produziram amostras diferentes entre si para a mesma seed, portanto a reprodutibilidade observada é por dispositivo/ambiente.

O comando python -m py_compile experiments/etapa_15_2_probe.py passou. O carregamento estrito dos checkpoints, reconstrução do BPE, modo eval, propagação de gradientes, treino supervisionado, geração autorregressiva e serialização dos artefatos foram executados. Não foi necessária instalação. A suíte geral do produto não foi executada porque nenhum componente de produção foi modificado nem o piloto foi integrado; os testes funcionais da Etapa 15.1 continuam sendo a cobertura do gerador ativo.

A bateria local não chamou serviços nem APIs externas. A inferência experimental foi feita no processo local. A aplicação Docker/API não foi reconstruída porque o modo neural não foi integrado.

## Comparação das estratégias e decisão

A adaptação do MiniGPT BPE (A) foi a opção mais rápida para medir geração de narrativa efetivamente neural usando pesos próprios. A validação melhorou, e a completude subiu de zero para três amostras; a qualidade semântica, a gramática e o aproveitamento das descrições permaneceram inadequados. A alternativa B pode ajudar a reter linguagem geral, mas não cria pares de instrução ausentes. A alternativa C continuaria sem dados suficientes para um planejador neural que escreva narrativa. A alternativa D exigiria ainda mais dados e treinamento. Não há evidência que justifique substituir o modo simbólico atual por qualquer dessas opções neste estágio.

**Decisão:** manter o gerador neuro-simbólico da Etapa 15.1 como único modo de produção. O MiniGPT ajustado fica como candidato experimental local em artifacts/etapa_15_2_2026-11-29/checkpoints/; não foi ligado à API, interface, CLI de produção ou Docker. Não há fallback silencioso. O checkpoint experimental é evidência de pesquisa e não recomendação de implantação.

## Limitações e próximos dados necessários

O gargalo observado é supervisão: as 400 missões ensinam continuação depois de poucos rótulos, não como transformar solicitações livres, descrições e restrições em narrativas de qualidade. O piloto também está enviesado pela distribuição de temas/tipos do dataset e pela janela curta. Uma próxima etapa precisaria de pares autorais revisados de solicitação completa e missão-alvo, variados em tema, tipo, dificuldade e detalhes de entrada, com validação separada e sem reutilizar o teste reservado. A avaliação deve continuar incluindo leitura qualitativa e não selecionar modelos apenas por loss.

Não recomendo treinamento adicional imediato com os mesmos pares. A próxima rodada deve começar após preparar e revisar dados de instrução de qualidade; não há base para prometer que aumentar passos, temperatura ou parâmetros resolverá a incoerência.

## Reprodução

Execute em um ambiente local com as dependências já instaladas, sem baixar modelos. O diretório de saída deve ser novo para preservar evidências existentes:

    python experiments/etapa_15_2_probe.py baseline --output-dir artifacts/etapa_15_2_replay
    python experiments/etapa_15_2_probe.py train --steps 200 --seed 152026 --output-dir artifacts/etapa_15_2_replay

O treino sempre parte do checkpoint v3 oficial e se recusa a sobrescrever um checkpoint experimental no caminho escolhido. A geração de referência usa temperature 0,7, top-k 20 e a seed registrada para cada pedido.

Para reproduzir em outro clone, também é necessário disponibilizar localmente o checkpoint próprio v3 com SHA-256 `34ca237cf0dc2e9c44cb1a78c6244732dca0341145f720772d2398f81ee8f40b`, o snapshot BPE de `artifacts/etapa_11_4_2026-11-26/tokenizer_bpe_4096.json` e os arquivos de treino/manifesto existentes. Os três checkpoints novos têm cerca de 72 MB cada e aparecem como arquivos não rastreados; não os inclua em um commit sem decidir conscientemente sobre o tamanho e a distribuição desses pesos.

## Arquivos e estado

- Novo: experiments/etapa_15_2_probe.py.
- Novos: artifacts/etapa_15_2_2026-11-29/ com pares derivados, checkpoints experimentais isolados, saídas brutas, métricas JSON, histórico CSV, gráfico, inventário e relatório qualitativo.
- Novo: este relatório.
- Atualizados: README, contexto do projeto e diário de desenvolvimento.
- Sem alteração: dataset original, manifesto de splits, tokenizadores, checkpoints oficiais, backend de produção, frontend, API e configuração Docker. Os checkpoints experimentais são arquivos locais não rastreados no Git.
- Sem treinamento definitivo, download, instalação, commit ou push.

**Sugestão de commit:** Avalia geração neural condicionada e preserva o modo estável

**Parecer:** execução local e CPU são tecnicamente possíveis, mas a geração neural condicionada não está pronta para integração com a interface. A qualidade observada falha no requisito central de usar a solicitação do usuário; manter o modo experimental fora da produção é a decisão suportada pelos dados desta etapa.
