# Etapa 10.2.1 — Organização e planejamento da expansão do dataset

**Data da análise:** 24/11/2026  
**Fonte analisada:** `dataset/quests.txt`  
**Escopo:** classificação e plano para expansão; nenhuma missão foi criada nesta etapa.

## 1. Método e identificadores

Foram analisados os 150 registros na ordem atual do arquivo. Para facilitar a referência, este documento atribui IDs de análise `001` a `150`; esses IDs não foram inseridos no dataset. A classificação usa os valores dos campos existentes e compara título-base, contexto, objetivo e obstáculo para detectar esqueletos narrativos compartilhados.

Os IDs seguem os blocos atualmente observados:

| IDs | Tema do campo `[TEMA]` |
|---|---|
| 001–040 | Fantasia |
| 041–080 | Ficção Científica |
| 081–115 | Medieval |
| 116–150 | Futurista |

Os códigos usados nas tabelas são `FA` (Fantasia), `FC` (Ficção Científica), `ME` (Medieval), `FU` (Futurista) e `CO` (Contemporâneo/mistério urbano, ainda ausente). A família narrativa é uma classificação analítica: o dataset não possui hoje um campo explícito de família.

## 2. Taxonomia para o corpus de 500 missões

Cada missão deve ter um tema principal, um tipo e uma dificuldade. O tema descreve o enquadramento do mundo; o tipo descreve a atividade central. Todos os temas devem aceitar todos os tipos e níveis de dificuldade.

| Tema | Critério de classificação | Cenários que podem orientar futuras contribuições |
|---|---|---|
| **Fantasia** | O elemento definidor é mágico, mítico ou sobrenatural e faz parte das regras do mundo. | Reinos encantados, ruínas arcanas, regiões feéricas, cultos, criaturas e objetos mágicos. |
| **Ficção Científica** | O conflito depende de ciência especulativa, exploração espacial, vida extraterrestre ou tecnologia além do horizonte próximo. | Estações e naves, colônias, mundos extraterrestres, laboratórios e fenômenos científicos. |
| **Medieval** | O enquadramento é uma sociedade histórica ou de inspiração feudal, com instituições, recursos e tecnologia material coerentes com esse período. Magia não é requisito. | Aldeias, rotas comerciais, fortalezas, mosteiros, disputas de poder, cercos e sobrevivência rural. |
| **Futurista** | O cenário é uma sociedade de futuro próximo ou urbano-tecnológico; automação, sistemas digitais e seus efeitos sociais são centrais. Espaço ou alienígenas não são requisito. | Transporte automatizado, distritos conectados, vigilância, infraestrutura, robótica e conflitos sobre tecnologia. |
| **Contemporâneo/mistério urbano** | O mundo é reconhecível como presente ou passado recente, sem depender de premissas fantásticas ou tecnológicas especulativas. | Bairros, serviços públicos, redes de transporte, comunidades, arquivos, desaparecimentos e mistérios locais. |

**Regra para casos híbridos:** escolher o tema pela premissa que causa o conflito, não apenas pela aparência do cenário. Uma fortaleza medieval com magia indispensável pode ser Fantasia; uma disputa feudal sem magia pertence a Medieval. Uma missão em cidade futurista pertence a Futurista quando a infraestrutura/automação é central; uma nave ou hipótese científica especulativa aponta para Ficção Científica.

**Tipos atuais:** Exploração, Combate, Investigação e Sobrevivência. Para diversificar as atividades, o plano adiciona **Diplomacia e intriga social** como quinto tipo: negociação, mediação, alianças, reputação, informação social ou conflito de interesses. O tipo social não deve ser apenas investigação com diálogo; seu objetivo principal precisa depender de relações ou decisões entre pessoas/grupos.

**Dificuldades planejadas:**

- **Fácil:** objetivo direto, uma complicação principal e consequências locais.
- **Média:** duas ou mais etapas relacionadas, informação incompleta ou gestão de recursos.
- **Difícil:** várias dependências, pressão de tempo, riscos concorrentes ou consequências relevantes. Dificuldade não deve ser indicada apenas por um inimigo “mais forte”.

Esses critérios são orientações editoriais para classificar a missão, não combinações automáticas de campos.

## 3. Distribuição observada nas 150 missões

### 3.1 Tema, tipo e dificuldade

| Tema atual | Registros | Exploração | Combate | Investigação | Sobrevivência | Diplomacia/intriga |
|---|---:|---:|---:|---:|---:|---:|
| Fantasia | 40 | 10 | 10 | 10 | 10 | 0 |
| Ficção Científica | 40 | 10 | 10 | 10 | 10 | 0 |
| Medieval | 35 | 9 | 9 | 9 | 8 | 0 |
| Futurista | 35 | 9 | 9 | 9 | 8 | 0 |
| Contemporâneo/mistério urbano | 0 | 0 | 0 | 0 | 0 | 0 |
| **Total atual** | **150** | **38** | **38** | **38** | **36** | **0** |

| Dificuldade | Registros | Fantasia | Ficção Científica | Medieval | Futurista | Contemporâneo |
|---|---:|---:|---:|---:|---:|---:|
| Fácil | 52 | 14 | 14 | 12 | 12 | 0 |
| Média | 50 | 13 | 13 | 12 | 12 | 0 |
| Difícil | 48 | 13 | 13 | 11 | 11 | 0 |
| **Total** | **150** | **40** | **40** | **35** | **35** | **0** |

As quantidades de dificuldade estão próximas do equilíbrio. A limitação é estrutural: em geral, cada esqueleto aparece sempre com a mesma dificuldade, em vez de mostrar como uma situação muda de complexidade. Não há atualmente missões classificadas como diplomacia/intriga social nem tema contemporâneo.

### 3.2 Cenários e situações existentes

Os cenários observados são variados nos nomes, mas formam conjuntos pequenos e recorrentes:

- **Fantasia:** bosque, ruínas, pântano, serra, biblioteca subterrânea, vale, costa, jardins, caverna e ilha.
- **Ficção Científica:** estação, lua, laboratório orbital, deserto extraterrestre, anel de mineração, colônia, nave, porto, arquivo quântico e planície de Europa.
- **Medieval:** forte, aldeia, ponte, mosteiro, estrada, torre, porto, campo e mina.
- **Futurista:** distrito, torre de dados, bairro, zona de jardins, metrô, mercado holográfico, cúpula, docas e setor de energia.

As situações existentes concentram-se em trilhas/mapas/sinais, passagem ou câmara oculta, ataque/defesa, ninho hostil, resgate, carga roubada, ponte disputada, patrulha desaparecida, furto, comunicação interrompida, pistas/registro alterado, falha de luz, água contaminada ou escassa, fumaça/tempestade, evacuação, ração perdida, travessia de gelo, refúgio e fogo de sinalização. A lista cobre quatro tipos, mas muitos conflitos repetem o mesmo molde de objetivo e obstáculo.

### 3.3 Medidas de repetição observadas

- Há **150 títulos completos distintos**, em parte porque o sufixo de tema muda entre registros. Ao retirar esse sufixo, há **40 títulos-base/esqueletos**.
- **35 esqueletos** aparecem em quatro temas, com a mesma estrutura de contexto, objetivo e obstáculo, adaptando principalmente cenário e nomes.
- **5 esqueletos** aparecem somente em Fantasia e Ficção Científica: torre isolada, caça ao saqueador, pacote trocado, remédio raro e abrigo inundado.
- Há **40 objetivos distintos**, **54 obstáculos distintos** e **38 recompensas distintas**. Vários objetivos/obstáculos repetem-se entre temas.

Esses números distinguem variedade de nomes de variedade narrativa. Uma troca de local, criatura ou recompensa não conta como novo esqueleto se a situação e as ações principais forem as mesmas.

## 4. Classificação por família narrativa

Cada linha classifica os IDs indicados por tema, tipo, dificuldade, cenário e situação-base. O cenário concreto varia conforme o tema indicado pelo intervalo de IDs da seção 1. Assim, por exemplo, `001/041/081/116` representa a mesma família em Fantasia, Ficção Científica, Medieval e Futurista.

| Família | IDs atuais | Tipo | Dificuldade | Cenário e situação/esqueleto observado |
|---|---|---|---|---|
| F01 — Trilha oculta | 001 / 041 / 081 / 116 | Exploração | Fácil | Um caminho recém-aberto atravessa uma região; mapear a trilha até um marco, com marcas apagadas/neblina. |
| F02 — Sinal em altura | 002 / 042 / 082 / 117 | Exploração | Média | Um brilho surge em ruínas, lua, aldeia ou torre; alcançar e registrar a origem, com passagens ocupadas. |
| F03 — Curso d’água desaparecido | 003 / 043 / 083 / 118 | Exploração | Difícil | Seguir o leito para achar a nascente; descida instável por pedras soltas. |
| F04 — Marco perdido | 004 / 044 / 084 / 119 | Exploração | Fácil | Um marco foi visto pela última vez em uma região; encontrá-lo e copiar inscrições, com vegetação ocultando sinais. |
| F05 — Passagem escondida | 005 / 045 / 085 / 120 | Exploração | Média | Relatos indicam passagem em biblioteca, anel, estrada ou metrô; achar saída segura, com teto baixo instável. |
| F06 — Mapa incompleto | 006 / 046 / 086 / 121 | Exploração | Difícil | Reconstruir rota indicada por mapa rasgado; a outra parte está distante e o tempo é curto. |
| F07 — Luzes distantes | 007 / 047 / 087 / 122 | Exploração | Fácil | Luzes aparecem em costa, nave, porto ou cúpula; investigar sem perder a rota de retorno, diante de criatura/predador. |
| F08 — Câmara revelada | 008 / 048 / 088 / 123 | Exploração | Média | Uma fissura revela uma câmara; explorar e registrar acessos, com placas frágeis no piso. |
| F09 — Atalho necessário | 009 / 049 / 089 / 124 | Exploração | Difícil | Uma comunidade precisa de rota curta através de caverna, arquivo, mina ou setor; chuva elevou córregos. |
| F10 — Torre isolada | 010 / 050 | Exploração | Fácil | Uma torre isolada se destaca em ilha ou planície; chegar à estrutura e descobrir sua função, com vigias na entrada. Só há variantes Fantasia e Ficção Científica. |
| F11 — Defesa de posto | 011 / 051 / 090 / 125 | Combate | Média | Corvos, drones, bandidos ou drones de vigilância cercam um posto; afastar invasores e mantê-lo seguro com recursos limitados. |
| F12 — Duelista errante | 012 / 052 / 091 / 126 | Combate | Difícil | Combatente desafia viajantes perto de ruínas/lua/aldeia/torre; vencê-lo sem ferir moradores, em terreno estreito. |
| F13 — Ninho hostil | 013 / 053 / 092 / 127 | Combate | Fácil | Ninho de ameaça biológica/mágica ameaça rota; desativá-lo para liberar passagem, com inimigos revezando vigilância. |
| F14 — Resgate sob fogo | 014 / 054 / 093 / 128 | Combate | Média | Pessoas ficam presas em abrigo; abrir caminho e retirá-las enquanto harpias, piratas, arqueiros ou gangue reagem a ruídos. |
| F15 — Carga interceptada | 015 / 055 / 094 / 129 | Combate | Difícil | Carga tomada por raízes, torretas ou cavaleiros; recuperá-la antes que seja levada, contra inimigo que conhece atalhos. |
| F16 — Ponte disputada | 016 / 056 / 095 / 130 | Combate | Fácil | Dois grupos disputam uma passagem; proteger travessia até evacuação civil, sob flechas e pedras. |
| F17 — Guardião do portão | 017 / 057 / 096 / 131 | Combate | Média | Criatura bloqueia um portão; derrotar o guardião, mas o portão só abre por dentro. |
| F18 — Patrulha desaparecida | 018 / 058 / 097 / 132 | Combate | Difícil | Ronda desaparece após avistar gárgulas, sentinelas, guardas ou agentes; encontrar a ronda e neutralizar ameaça, com rastros divididos. |
| F19 — Linha de barricada | 019 / 059 / 098 / 133 | Combate | Fácil | Barricada protege aldeões, pesquisadores ou mineiros; segurar posição até reforço, apesar de estrutura danificada. |
| F20 — Caçada ao saqueador | 020 / 060 | Combate | Média | Saqueador se esconde em ilha ou planície; rastreá-lo e recuperar bens roubados, com armadilhas. Só há variantes Fantasia e Ficção Científica. |
| F21 — Pegadas cruzadas | 021 / 061 / 099 / 134 | Investigação | Difícil | Pegadas surgem perto de bosque, estação, forte ou distrito; descobrir quem passou e por quê antes que a chuva apague marcas. |
| F22 — Carta sem selo | 022 / 062 / 100 / 135 | Investigação | Fácil | Carta anônima menciona local e horário; verificar encontro e remetente, com testemunhas em versões opostas. |
| F23 — Luzes apagadas | 023 / 063 / 101 / 136 | Investigação | Média | Luzes de região falham repetidamente; encontrar causa antes do próximo anoitecer, com painel trancado. |
| F24 — Furto no armazém | 024 / 064 / 102 / 137 | Investigação | Difícil | Item desaparece de armazém; identificar ladrão sem acusar inocentes, embora todos tivessem acesso. |
| F25 — Voz no rádio | 025 / 065 / 103 / 138 | Investigação | Fácil | Voz interrompe transmissões; rastrear sinal até a fonte, enquanto a frequência muda. |
| F26 — Símbolo na parede | 026 / 066 / 104 / 139 | Investigação | Média | Símbolo aparece em paredes; comparar marcas, mas cópias diferem em detalhe. |
| F27 — Poços amargos | 027 / 067 / 105 / 140 | Investigação | Difícil | Água ganha gosto incomum; localizar contaminação, com amostra sensível ao calor. |
| F28 — Registro alterado | 028 / 068 / 106 / 141 | Investigação | Fácil | Registro de entradas tem lacunas; reconstruir quem entrou, com páginas removidas. |
| F29 — Sombra no muro | 029 / 069 / 107 / 142 | Investigação | Média | Sombra cruza muro sem abrir portão; observar e explicar a passagem, com turno do vigia terminando antes do amanhecer. |
| F30 — Pacote trocado | 030 / 070 | Investigação | Difícil | Pacote chega com item errado; seguir entregas e localizar a troca, mas mensageiro não lembra a última parada. Só há variantes Fantasia e Ficção Científica. |
| F31 — Noite gelada | 031 / 071 / 108 / 143 | Sobrevivência | Fácil | Tempestade surpreende grupo; montar abrigo e passar a noite, enquanto o vento apaga fogo e espalha suprimentos. |
| F32 — Água para todos | 032 / 072 / 109 / 144 | Sobrevivência | Média | Acabam os suprimentos de água; obter água potável, mas fontes podem ser salobras. |
| F33 — Rota de evacuação | 033 / 073 / 110 / 145 | Sobrevivência | Difícil | Deslizamento bloqueia saída; conduzir sobreviventes a terreno firme enquanto encosta continua cedendo. |
| F34 — Fumaça no vale | 034 / 074 / 111 / 146 | Sobrevivência | Fácil | Fumaça cobre serra, deserto, mosteiro ou zona; encontrar saída sem separar grupo, com visibilidade variável. |
| F35 — Ração perdida | 035 / 075 / 112 / 147 | Sobrevivência | Média | Mochila com comida cai/perde-se em local; recuperar mantimentos antes da viagem prosseguir, com raízes ou torretas rastreando a trilha. |
| F36 — Travessia de gelo | 036 / 076 / 113 / 148 | Sobrevivência | Difícil | Ponte congelada liga margens; conduzir grupo até margem segura, mas gelo fino pode ceder. |
| F37 — Refúgio seguro | 037 / 077 / 114 / 149 | Sobrevivência | Fácil | Barqueiros, navegadores, pescadores ou entregadores buscam abrigo de predador; encontrar e proteger refúgio cujas entradas não trancam. |
| F38 — Farol sem lenha | 038 / 078 / 115 / 150 | Sobrevivência | Média | Fogo de sinalização apagou; reacendê-lo para orientar pessoas, mas lenha está do outro lado do rio. |
| F39 — Remédio raro | 039 / 079 | Sobrevivência | Difícil | Viajante adoece durante travessia; encontrar recurso para cuidar dele, com morcegos ou nanomáquinas no caminho. Só há variantes Fantasia e Ficção Científica. |
| F40 — Abrigo inundado | 040 / 080 | Sobrevivência | Fácil | Água invade abrigo; salvar suprimentos e alcançar terreno mais alto, enquanto correnteza arrasta objetos. Só há variantes Fantasia e Ficção Científica. |

**Resultado da classificação:** os 150 IDs aparecem uma vez na tabela, com tema inferível pelos intervalos de IDs, e tipo/dificuldade explícitos na linha da família. A coluna de cenário/situação registra a estrutura comum; nomes e detalhes por tema permanecem nos registros originais.

## 5. Lacunas que devem orientar as 350 contribuições

1. **Tema contemporâneo ausente:** criar as primeiras 100 missões deste tema, mantendo conflitos plausíveis no presente e sem depender de tecnologia especulativa.
2. **Diplomacia e intriga social ausentes:** introduzir missões em que negociar, mediar, construir confiança, lidar com interesses concorrentes ou decidir entre compromissos seja a ação central.
3. **Poucas famílias independentes:** há 40 esqueletos para 150 registros; 35 foram replicados pelos quatro temas. Expandir por novas situações e causalidades, não por novas etiquetas de cenário.
4. **Cobertura incompleta em cinco famílias:** F10, F20, F30, F39 e F40 não aparecem em Medieval/Futurista. Isso é uma lacuna observada, mas não uma instrução para completar combinações copiadas. Se essas ideias forem retomadas, devem ganhar uma situação materialmente diferente.
5. **Investigação estreita:** há 38 missões de Investigação, mas concentram-se em furto, pistas, registro, mensagem e anomalia local. Faltam, por exemplo, investigação de relações, negociação de versões, análise de causa social e resolução sem um culpado único.
6. **Combate e sobrevivência repetem formas:** resgate sob fogo, defesa de posto/ponte/barricada, abrigo contra clima, escassez e travessia aparecem com a mesma sequência de objetivo e obstáculo.
7. **Dificuldade sem variação dentro do esqueleto:** cada família atual mantém a mesma dificuldade nas variações de tema. Novas missões devem demonstrar a dificuldade na quantidade de etapas, riscos e decisões, não só no rótulo.
8. **Objetivos, obstáculos e recompensas:** 40, 54 e 38 valores distintos, respectivamente. Objetivos e obstáculos repetidos reduzem a novidade; recompensas também devem passar a refletir consequências e necessidades da situação, em vez de serem permutadas entre cenários.

## 6. Distribuição planejada para 350 novas missões

### 6.1 Por tema e tipo

O alvo é chegar a 100 registros por tema. Os números abaixo são cotas de cobertura e não devem ser transformados em produto cartesiano de tema × tipo × dificuldade.

| Tema | Atual | Novas: Exploração | Novas: Combate | Novas: Investigação | Novas: Sobrevivência | Novas: Diplomacia/intriga | Novas | Total final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fantasia | 40 | 10 | 10 | 10 | 10 | 20 | 60 | 100 |
| Ficção Científica | 40 | 10 | 10 | 10 | 10 | 20 | 60 | 100 |
| Medieval | 35 | 11 | 11 | 11 | 12 | 20 | 65 | 100 |
| Futurista | 35 | 11 | 11 | 11 | 12 | 20 | 65 | 100 |
| Contemporâneo/mistério urbano | 0 | 20 | 20 | 20 | 20 | 20 | 100 | 100 |
| **Total de novas** | **150** | **62** | **62** | **62** | **64** | **100** | **350** | **500** |

O resultado final fica com 100 missões em cada tipo. Diplomacia/intriga terá 20 por tema, suficiente para existir em todos os contextos sem dominar o corpus. Os totais são metas; se uma cota só puder ser preenchida com uma missão artificial ou repetida, a qualidade prevalece e a distribuição pode ser revista.

### 6.2 Por dificuldade

| Tema | Novas: Fácil | Novas: Média | Novas: Difícil | Total de novas |
|---|---:|---:|---:|---:|
| Fantasia | 19 | 20 | 21 | 60 |
| Ficção Científica | 19 | 20 | 21 | 60 |
| Medieval | 21 | 22 | 22 | 65 |
| Futurista | 21 | 22 | 22 | 65 |
| Contemporâneo/mistério urbano | 35 | 33 | 32 | 100 |
| **Total de novas** | **115** | **117** | **118** | **350** |

Com as 150 existentes, o total ficaria em **167 Fácil, 167 Média e 166 Difícil**. O equilíbrio numérico deve ser acompanhado pela rubrica de dificuldade da seção 2.

### 6.3 Diversidade que as cotas não capturam

Para cada contribuição, planejar também conflito, cenário, agentes, objetivo, obstáculo, consequência e recompensa. Distribuir, por exemplo, conflitos por recursos, confiança, informação, responsabilidade, acesso, risco ambiental, infraestrutura, interesses de grupo e dilemas — sem repetir as mesmas frases com substantivos substituídos. Cada tema deverá conter diversos tipos e dificuldades, mas as histórias devem nascer de premissas próprias.

## 7. Critérios de diversidade e coerência dos nove campos

- O **contexto** informa situação, agentes relevantes e motivo para agir; não antecipa todos os passos do objetivo.
- O **objetivo** é ação concreta e verificável, adequada ao contexto.
- O **obstáculo** causa uma dificuldade específica para aquele objetivo; não é apenas uma ameaça genérica anexada ao final.
- A **recompensa** decorre da situação ou do resultado e tem relação plausível com a missão.
- O **tema** deve alterar as causas, recursos, instituições ou consequências do conflito, não só o nome do lugar ou do inimigo.
- O **tipo** corresponde à ação dominante. Uma conversa incidental não transforma uma missão de combate em diplomacia.
- A **dificuldade** considera etapas, dependências, incerteza, pressão e consequências.
- Revisar gramática, concordância, acentuação, capitalização e consistência dos nomes próprios.
- Preservar a estrutura de nove campos e tratar `[FIM]` de modo consistente durante a futura preparação dos dados.

## 8. Revisão e deduplicação

### 8.1 Revisão editorial

Cada missão deve passar por revisão de língua e por uma revisão narrativa independente. A revisão narrativa verifica se objetivo, obstáculo e recompensa fazem sentido juntos, se há informação suficiente sem contradições e se a missão contém detalhes específicos em vez de uma formulação intercambiável.

### 8.2 Detecção de duplicações e semelhança

1. **Duplicata exata:** normalizar espaços/quebras de linha e comparar o registro inteiro.
2. **Duplicata de campo:** comparar títulos, contextos, objetivos, obstáculos e recompensas isoladamente, normalizando caixa e espaços.
3. **Semelhança textual:** usar comparação de n-gramas ou similaridade lexical para apontar frases e registros próximos.
4. **Semelhança estrutural:** atribuir uma família narrativa a cada registro e comparar a sequência causal (problema → ação → complicação → resultado), mesmo que as palavras mudem.
5. **Decisão humana:** revisar os candidatos sinalizados. Uma pontuação automática prioriza a revisão, não decide sozinha que duas histórias são duplicadas.

O limiar de sinalização deverá ser calibrado manualmente em exemplos claramente duplicados, claramente distintos e casos intermediários. Não se fixa um número antes dessa calibração.

## 9. Agrupamento por família e divisão dos dados

### 9.1 Identificação de famílias

Criar um identificador externo e estável para cada esqueleto narrativo. Variantes que apenas trocam cenário, personagem, criatura ou recompensa permanecem na mesma família. Uma missão entra em outra família somente quando muda de forma substantiva o conflito ou a cadeia de ações.

Como meta organizacional, buscar **pelo menos 90 novas famílias narrativas** entre as 350 contribuições, chegando a aproximadamente 130 famílias contando as 40 atuais. Isso dá média próxima de quatro registros por família nova; preferir uma a três variantes e não ultrapassar quatro registros que compartilhem o mesmo esqueleto sem justificativa editorial. O número é uma meta para impedir que a expansão repita a estrutura atual, não uma fórmula de geração.

As famílias F01–F40 deste documento formam o inventário inicial. Quando novas famílias forem definidas, registrar motivo, sequência causal, registros membros e revisão de semelhança.

### 9.2 Treino, validação e teste sem vazamento

Usar como ponto de partida aproximadamente 80/10/10: 400 registros de treino, 50 de validação e 50 de teste. Primeiro atribuir cada família inteira a um único split; depois buscar equilíbrio aproximado de tema, tipo e dificuldade sem separar membros da família. Registros com frases ou estruturas quase idênticas também devem ficar no mesmo split, mesmo que tenham IDs de família diferentes inicialmente.

O conjunto de teste fica reservado para a avaliação final. As janelas de caracteres usadas pelo treinamento devem ser derivadas somente depois dessa separação. Com grupos de tamanhos diferentes, a meta 400/50/50 pode ser aproximada; não se deve quebrar uma família para acertar a contagem exata.

## 10. Próximas etapas — ainda não executadas

1. Aprovar a taxonomia, a rubrica de dificuldade e os critérios de família.
2. Inventariar as famílias existentes com seus membros e revisar eventuais famílias limítrofes.
3. Planejar as novas contribuições pelas cotas agregadas e pelas lacunas, sem gerar combinações em lote.
4. Redigir e revisar as missões em lotes pequenos, registrando família, tema, tipo e dificuldade como metadados de trabalho.
5. Deduplicar texto e estrutura; revisar manualmente os pares sinalizados.
6. Atribuir famílias a treino/validação/teste, verificar cobertura e congelar o conjunto de teste.
7. Validar o formato dos nove campos e a compatibilidade do corpus com a estratégia de tokenização prevista antes de qualquer treinamento futuro.

**Limite desta etapa:** nenhum registro novo foi escrito. `dataset/quests.txt`, `dataset/quests.original.txt`, tokenizador, modelo e configuração de treinamento não foram alterados; nenhum treinamento foi iniciado.

## 11. Etapa 10.4 — Expansão final criada e validada

A meta da etapa foi concluída em seis lotes independentes, sem incorporar as novas missões em `dataset/quests.txt`. Os registros existentes continuam sendo 200; os arquivos de expansão acrescentam 300 registros para uma composição planejada de 500. Esta seção atualiza o estado operacional descrito na seção 10, que permanece como registro histórico do planejamento anterior.

| Lote | Registros | Fácil | Média | Difícil |
|---|---:|---:|---:|---:|
| 003 | 50 | 15 | 21 | 14 |
| 004 | 50 | 20 | 20 | 10 |
| 005 | 50 | 19 | 22 | 9 |
| 006 | 50 | 18 | 17 | 15 |
| 007 | 50 | 23 | 11 | 16 |
| 008 | 50 | 21 | 10 | 19 |
| **Novas missões** | **300** | **116** | **101** | **83** |
| **Conjunto de 500** | **500** | **178** | **172** | **150** |

Distribuição final planejada e conferida: 100 missões em cada tema (Fantasia, Ficção científica, Medieval, Futurista e Contemporâneo) e 100 em cada tipo (Exploração, Combate, Investigação, Sobrevivência e Diplomacia e intriga social). A distribuição de dificuldade é próxima, sem ser idêntica: 178 Fácil, 172 Média e 150 Difícil.

Os seis arquivos `.txt` têm 50 registros cada, oito campos preenchidos mais `[FIM]` por registro. Cada arquivo `_familias.md` contém 50 IDs consecutivos do lote, códigos de família únicos e metadados de tema, tipo, dificuldade e esqueleto narrativo alinhados aos registros. Os nomes e IDs são únicos em todo o conjunto de 500.

A comparação computacional cobriu 104.850 pares relevantes (cada nova missão contra as 200 anteriores e contra as demais novas), usando Dice de bigramas de palavras nos campos narrativos após remoção de palavras funcionais. Não houve duplicação exata. O maior escore lexical foi 0,0923, entre “O pasto da espécie visitante” e “O jardim de esporos”; a primeira é uma negociação de alimentação com espécie migratória e a segunda, contenção de esporos numa estufa orbital. A checagem lexical serve para sinalizar aproximações e não prova equivalência semântica; os pares de maior pontuação foram revisados editorialmente.

Round-trip com `questforge-char-v1` (157 caracteres) aprovou os 300 registros: 120.123 caracteres/tokens codificados, decodificados sem perda e nenhum caractere desconhecido. Os lotes foram aceitos por `load_quests()` individualmente (50 cada); o dataset principal continua carregando 200. `prepare_data()` no principal gerou 180 tensores de treino e 20 de validação.

Arquivos criados: `dataset/expansao/lote_003.txt` a `lote_008.txt` e seus seis arquivos `_familias.md`. `dataset/quests.txt`, lotes 001 e 002, respectivos metadados, tokenizador, modelo, configuração e checkpoints não foram modificados. Nenhum treinamento foi iniciado.

## 12. Etapa 10.5 — Consolidação e divisão congelada

Em 25/11/2026, os lotes 003–008 foram incorporados em ordem ao arquivo principal, mantendo intactos os 200 registros anteriores e preservando fontes/metadados. O backup local está ignorado pelo Git. O corpus contém 500 registros/títulos, zero duplicações exatas, 100 por tema, 100 por tipo e dificuldades 178/172/150 (Fácil/Média/Difícil). O tokenizer fixo continua com 157 caracteres; round-trip sem perda em 195.398 caracteres nos registros (196.397 no arquivo com separadores).

### Famílias e separação

Os 150 registros originais usam as famílias F01–F40 classificadas neste plano. Q151–Q175 correspondem ao Lote 001; Q176–Q200, ao Lote 002; Q201–Q500, em ordem, aos Lotes 003–008. IDs, família, tema, tipo e dificuldade foram conferidos com os metadados por posição. Os códigos locais foram qualificados pelo lote, evitando que, por exemplo, L003-F001 e L004-F001 sejam confundidos pelo sufixo. A triagem lexical de 104.850 pares já documentada teve Dice máximo 0,0923; ela não comprova distinção semântica. Não houve fundamento documentado para fundir famílias dos lotes novos.

`dataset/splits_manifest.json` congela IDs, famílias, categorias, split, seed-base 20261125, algoritmo/3.000 candidatos e SHA-256. A alocação mantém famílias completas e resulta em 400 treino, 50 validação e 50 teste. O carregador usa somente treino/validação; teste fica reservado para avaliação final. Nenhum ID ou família se sobrepõe. Alterar o corpus invalida o hash e exige revisão de novo manifesto.

### Resultado

Preparação e teste foram executados em CPU e CUDA. Detalhes de medições, testes e limites estão em `docs/05 - testes_e_resultados.md` e `docs/CONTEXTO_QUESTFORGE.md`. Nenhum texto de missão, tokenizador ou checkpoint legado foi alterado.
