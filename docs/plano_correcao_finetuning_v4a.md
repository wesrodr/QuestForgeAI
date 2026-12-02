# Plano de correção do MiniGPT V4-A

**Estado:** revisão de dados e plano preparados; nenhum treinamento foi iniciado.  
**Objetivo:** melhorar a realização textual condicionada a um plano narrativo, sem alterar o checkpoint oficial e sem promover automaticamente um candidato.

## 1. Diagnóstico confirmado

Uma execução curta do checkpoint especializado `21_missions_best_00001200.pt` comparou três estratégias: geração integral, geração com tags estruturais e geração campo a campo. As três saídas foram rejeitadas pelos validadores (`0/3` aceitas). A geração integral observada estava praticamente ininteligível; as estratégias com campos respeitaram parcialmente o formato, mas não preservaram as informações e relações do plano. Essa amostra é diagnóstica, não uma nova avaliação de qualidade com tamanho suficiente.

O teste não modificou pesos. O SHA-256 do checkpoint oficial registrado nas etapas anteriores é `876cbd65191b7cdb473e090e4e98158c1033427925fdd9bc91c8f3568970846e`.

## 2. O que os dados disponíveis ensinam

| Fonte | Treino / validação / teste | Achados | Decisão para o próximo candidato |
|---|---:|---|---|
| Missões autorais originais | 400 / 50 / 50 | Formato estruturado e split original por família. O prompt registrado é genérico (“Gere uma missão”), sem plano causal anotado. A distribuição inclui o tema histórico Contemporâneo: 78 exemplos de treino, 10 de validação e 12 de teste, fora dos quatro temas atuais. O rótulo `Média` também difere do atual `Médio`. | Melhor ponto de partida para curadoria; filtrar o escopo atual e anotar/revisar o plano antes de usar como supervisão plan→mission. Manter o teste original fechado. |
| Candidato de 1.000 missões | 800 / 100 / 100 | Autoria/proveniência não documentada no repositório; 228 alertas heurísticos de concordância. Validação e teste têm apenas uma família de título cada. Na avaliação registrada: 18/20 saídas passaram no schema, mas 0/20 no guard de aderência ao plano. | Não usar como referência principal sem revisão de origem, gramática, semântica e famílias. |
| `dataset2.txt` | 238 / 30 / 30 | Proveniência/autoria não documentada; 12 tipos, 10 fora dos cinco tipos oficiais; 73 alertas heurísticos. Famílias de prefixo de título atravessam splits. Na avaliação: 20/20 no schema, 0/20 na aderência ao plano. | Não incluir no primeiro candidato. Só reconsiderar após revisão integral, normalização do escopo e novo split por família. |
| Pares da Etapa 32 | 4.954 / 526 | Treino: 400 exemplos autorais, 4.059 sintéticos do próprio motor e 495 replays; validação: 50 autorais e 476 sintéticos. Assim, cerca de 82% do treino e 90% da validação são exemplos sintéticos. Os planos são construídos por heurísticas e não constituem anotação causal independente. | Não usar como alvo principal. A validação sintética pode premiar a imitação do próprio gerador em vez de qualidade narrativa independente. |

Os alertas gramaticais existentes são heurísticos, não uma revisão humana. Queda de loss e schema válido não bastam para aprovar uma missão.

## 3. Plano de curadoria

### 3.1 Base de origem

1. Manter o conjunto de teste original fora de toda curadoria, inspeção semântica, geração e seleção de checkpoint.
2. Começar por treino/validação do conjunto autoral original, restringindo-se aos quatro temas, cinco tipos e três dificuldades atuais.
3. Confirmar autoria e autorização de uso antes de reutilizar qualquer candidato fornecido pelo usuário. Até essa confirmação, os dois datasets candidatos ficam fora da supervisão principal.
4. Criar uma nova versão de dataset em diretório separado, com manifesto, hash das fontes, licença/proveniência, split, IDs de família e registro de cada alteração editorial. Não sobrescrever dados originais.

**Ressalva sobre cegueira:** o relatório da Etapa 35 registra que uma varredura técnica de UTF-8/NFC leu os arquivos-fonte completos, incluindo linhas atribuídas ao teste. Não há registro de revisão semântica ou seleção do modelo com essas linhas, mas não se deve dizer que o teste nunca foi acessado. O protocolo futuro deve declarar esse histórico e manter o teste reservado fora de novas inspeções semânticas e decisões de modelo.

### 3.2 Anotação de plano

Cada missão aprovada deve ter um plano estruturado revisado por pessoa, contendo:

- tema, tipo e dificuldade canônicos;
- cenário e entidades relevantes;
- acontecimento inicial observado no texto;
- causa somente quando estiver explícita ou puder ser sustentada pelo registro; caso contrário, marcar como desconhecida;
- intenção e objetivo que respondam ao acontecimento;
- obstáculo que interfira diretamente no objetivo;
- condição verificável de sucesso e consequência do fracasso;
- recompensa obtida pela resolução, sem introduzir entidade ou recurso incompatível.

O alvo textual deve preservar o plano, os nomes e os parâmetros do pedido. Não se deve inventar uma relação causal ausente na fonte apenas para preencher um campo. As revisões de contexto, concordância, redundância, adequação de dificuldade e relação causal devem ser registradas separadamente.

### 3.3 Cobertura e separação

O espaço oficial possui 4 temas × 5 tipos × 3 dificuldades = **60 combinações de entrada**. A curadoria deve buscar cobertura das 60 combinações e de mais de uma família narrativa por combinação; essa é uma meta de cobertura, não uma garantia de qualidade ou de tamanho suficiente para treino.

Fazer a divisão por família narrativa antes de gerar prompts ou variantes. Nenhuma família, missão normalizada ou variante quase duplicada pode atravessar treino, validação e teste. A validação deve conter referências escritas/revisadas por pessoas, não apenas saídas do motor simbólico. O teste fica bloqueado até congelar modelo, parâmetros, seed e critérios.

## 4. Plano de fine-tuning candidato

1. Preservar todos os checkpoints existentes. Criar o novo candidato em uma pasta vazia e separada, sempre partindo de uma cópia do checkpoint especializado V4-A cujo hash foi registrado acima.
2. Exigir compatibilidade exata com arquitetura V4-A, tokenizer BPE de 4.096 tokens, hash do tokenizer e janela de 512 tokens. Registrar hash do checkpoint pai e do manifesto.
3. Usar uma representação estruturada de plano como entrada. O formato de prompt em treino deve ser o mesmo formato usado na inferência. Remover a construção heurística atual do acontecimento/entidade como única fonte de causalidade.
4. Supervisionar apenas os tokens de resposta, com campos obrigatórios na ordem acordada. Não inserir missão-resposta completa no prompt. Não usar o texto de saída do próprio realizador simbólico como única referência.
5. Comparar geração integral condicionada ao plano com geração campo a campo, usando o mesmo conjunto de validação, as mesmas solicitações e seeds. O modelo neural deve ser a fonte identificável da saída avaliada; fallback não conta como geração aprovada pelo Transformer.
6. Monitorar loss de treino e validação, gradientes, overflows, consumo de memória, latência, schema e exemplos amostrados ao longo do treino. Interromper se a loss de validação ou a revisão das amostras regredir. Não selecionar candidato somente pela loss.
7. Não alterar API nem modo padrão durante o experimento. Qualquer fallback posterior precisa devolver metadado de origem explícito e contabilizar aceitação neural e fallback separadamente.

**Treinamento ainda depende de autorização explícita.** Esta etapa preparou a revisão e o plano; não iniciou atualização de pesos.

## 5. Avaliação para decidir adoção

Antes de iniciar, congelar um protocolo pareado com solicitações e seeds inéditas. Comparar pelo menos o checkpoint pai e o candidato em prompts idênticos. Manter um conjunto de casos negativos estruturalmente completos, mas incoerentes, para confirmar que os validadores rejeitam erros.

Registrar resultados sem misturar métricas de etapas/protocolos diferentes:

- schema completo e preservação exata de tema, tipo e dificuldade;
- cobertura das entidades e fatos do plano;
- vínculo acontecimento→objetivo, objetivo→obstáculo e sucesso→recompensa;
- gramática, redundância, contradições, aderência e adequação de dificuldade, com rubrica humana;
- concordância entre avaliadores e exemplos de desacordo;
- diversidade textual e causal, repetições e reprodutibilidade por seed;
- percentual aceito pelo validador, rejeições e fallback, latência, tokens e memória.

O teste reservado só é aberto após escolher o candidato usando treino/validação e revisão humana. Os limites mínimos de aprovação devem ser definidos com o professor/orientador antes de olhar o resultado do teste; não foram inventados neste plano.

## 6. Critério de decisão

- **Não promover** se houver missões fluentes, porém desconectadas do plano; contradições; campos ausentes; regressão importante em gramática ou dificuldade; ou aceitação dependente de fallback simbólico.
- **Manter experimental** se os indicadores forem mistos, se a avaliação humana for pequena ou se a origem dos dados não estiver resolvida.
- **Considerar integração gradual** somente após revisão humana satisfatória, teste reservado sem regressão grave, reprodutibilidade, taxa de aceitação neural explicitada e validação separada da API/Docker.

## 7. Estado desta revisão

- Checkpoint oficial e tokenizer preservados.
- Nenhum arquivo de dados original foi modificado.
- Nenhum treino foi iniciado.
- A amostra curta do V4-A foi executada em GPU; 0/3 saídas aceitas, como diagnóstico pontual.
- A raiz do problema exige dados plan→missão confiáveis e consistência entre anotação, treino e inferência. Ajustar temperatura ou trocar palavras não corrige sozinho os pesos atuais.
