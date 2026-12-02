# V5 — Etapa 1: diagnóstico, calibração e correção do pipeline neural

**Data:** 2 de dezembro de 2026
**Escopo:** diagnóstico das 14 gerações congeladas, correções de inferência e calibração com exemplos de desenvolvimento. Nenhum treinamento, ajuste de checkpoint/tokenizador ou nova geração no conjunto de teste foi executado.

## Decisão

O V5 continua experimental e não deve ser promovido. A inferência agora controla a serialização, bloqueia tokens internos na prosa e preserva a saída neural bruta para auditoria. Isso não corrigiu a qualidade textual. Uma geração real no split de treino passou pelos validadores automáticos, mas continha palavras aparentes sem sentido e prosa desconexa. O resultado congelado original permanece **0/14 aprovações**; o teste protegido não foi repetido após as correções.

## Falhas nas 14 gerações congeladas

Fonte original: artifacts/v5/mission_evaluation/final_test_evaluation.json. A decomposição individual está em reports/v5_neural_diagnostic.json.

| Regra observável | Resultado |
|---|---:|
| Sem [TITULO] | 12 |
| Sem [CONTEXTO] | 3 |
| Sem [OBJETIVO] | 2 |
| Sem [OBSTACULO] | 3 |
| Sem [RECOMPENSA] | 3 |
| Gerações com tags de campo repetidas | 12 |
| Ordem canônica incorreta ou tags fora do contrato | 14 |
| Linhas de campo vazias | 4 |
| [FIM] ausente ou repetido | 7 |
| Gerações com ID especial [BOS] no conteúdo | 6 (7 ocorrências) |
| Gerações com ID especial [EOS] no conteúdo | 6 (7 ocorrências) |
| Gerações com ID especial [PAD] no conteúdo | 0 |
| U+FFFD nas saídas antigas | 0 |
| Aprovadas pelo validador original | **0/14** |

As falhas podem coexistir. Não há léxico confiável de português nem anotação humana para medir pseudopalavras. As saídas contêm formas aparentes como “scanhado”, “Doplorar” e “tráfimo”, mas não atribuo uma taxa sem referência confiável. Os cinco alertas de concordância do relatório original também são heurísticas, não revisão gramatical.

## Tokens e construção das sequências

O tokenizador autoral congelado, questforge-v5-byte-bpe-v1, tem 8.192 IDs e contexto de 512 tokens.

| Token | ID | Uso |
|---|---:|---|
| [PAD] | 256 | padding de lote |
| [BOS] | 257 | início/condicionamento |
| [EOS] | 258 | fim da sequência/documento |
| [TEMA] | 259 | condicionamento |
| [TIPO] | 260 | condicionamento |
| [DIFICULDADE] | 261 | condicionamento |
| [CONTEXTO_IN] | 262 | contexto de entrada |
| [TITULO] | 263 | campo narrativo |
| [CONTEXTO] | 264 | campo narrativo |
| [OBJETIVO] | 265 | campo narrativo |
| [OBSTACULO] | 266 | campo narrativo |
| [RECOMPENSA] | 267 | campo narrativo |
| [FIM] | 268 | fim da missão |

No exemplo real de treino dataset2:0001, o prompt tem 62 tokens; a resposta, incluindo o EOS terminal usado no treinamento, tem 131; total de 193. O exemplo completo, os IDs presentes e o deslocamento dos targets constam no JSON.

O fine-tuning monta seq = prompt_ids + target_ids, x = seq[:-1] e y = seq[1:]. O primeiro token da resposta é supervisionado em y[prompt_length - 1]; só as posições anteriores recebem -100. O padding usa ID 256, máscara booleana de atenção e rótulos -100. Todos os 132 exemplos cabem na janela: maior total de 254 tokens no treino, 231 na validação e 216 no teste. Não há truncamento. A serialização de inferência corresponde ao condicionamento de treino acrescido do BOS inicial.

No pré-treinamento linguístico, cada documento recebe BOS e EOS antes de ser concatenado ao fluxo de tokens. No fine-tuning de missões, cada prompt e alvo é codificado separadamente e reunido em lotes com padding.

### Causa de BOS e EOS no meio da resposta

O amostrador antigo aplicava temperatura/top-k sobre o vocabulário inteiro, sem bloquear PAD, BOS ou EOS. Também encerrava somente ao amostrar FIM, então EOS não parava a geração. O treinamento apresentava FIM seguido de EOS ao fim de cada resposta. Essa diferença deixava os IDs de controle disponíveis como continuação textual. Os marcadores nas saídas antigas eram IDs especiais do tokenizador, não sequências de tokens comuns.

A função de geração também não garantia o modo eval. A API já carregava o modelo em avaliação; chamadas diretas podiam manter dropout ativo. Antes da correção, dois usos de desenvolvimento com mesmo contexto e seed retornaram 147 e 121 tokens. O gerador agora desliga dropout durante a inferência e restaura o modo anterior.

## Calibração dos validadores

As 14 referências congeladas passam na validação estrutural quando serializadas conforme o contrato: 14/14. O conjunto de desenvolvimento tem 107/107 exemplos estruturais no treino e 11/11 na validação.

A antiga heurística de concordância inferia gênero e número por sufixo. Ela sinalizou 29/107 registros de treino (35 campos) e 2/11 da validação (4 campos) aceitos estruturalmente na Gold. A regra corrigida só sinaliza incompatibilidade quando o léxico interno contém gênero explícito. Não sinalizou esses 118 exemplos de desenvolvimento. Testes negativos continuam detectando “o equipe”, “a mapa” e “as equipe”; expressões como “os quatro cientistas”, “o sistema” e “uma moto” não são rejeitadas.

Os exemplos Gold são rótulos fracos do pipeline: as missões foram assistidas por IA e não foram avaliadas por revisores gramaticais independentes. Assim, não alego taxas de falsos positivos ou falsos negativos. A regra ficou mais conservadora e sua cobertura caiu. Uma saída pode passar no formato e ainda ser muito ruim.

A validação estrutural rejeita campos ausentes/duplicados/fora de ordem/vazios, BOS/PAD no conteúdo, EOS antes de FIM, FIM ausente/não terminal e U+FFFD. Testes do planejador combinatório cobrem desconexão causal, obstáculo irrelevante e contradições. O V5 textual não tem validador causal equivalente: sobreposição lexical é só diagnóstico.

## Correções de inferência

- Os cinco marcadores de campo são emitidos em ordem canônica pelo controle de formato; o conteúdo continua sendo amostrado pelo Transformer.
- Tokens especiais são bloqueados dentro da prosa. BOS fica no prompt; PAD não vira conteúdo.
- O amostrador só aceita continuações byte-BPE que preservem UTF-8 válido e bloqueia U+FFFD sem alterar o tokenizador. Isso não impede palavras inventadas codificadas em UTF-8 válido.
- Cada campo tem limite finito. FIM fecha a missão e EOS terminal fecha a sequência, na ordem FIM/EOS aprendida. EOS antes de FIM torna a resposta inválida.
- O parser exige as tags uma vez e na ordem correta. Campos não são completados por gerador simbólico.
- A rota V5 mantém saida_neural_bruta no contrato experimental específico. A tela apresenta os campos da missão e não usa esses marcadores de auditoria como conteúdo.
- A amostragem usa torch.Generator com a seed solicitada, modelo em eval, e restaura o estado recebido. Reprodutibilidade é esperada com prompt/pesos/tokenizador/dispositivo/versões fixos; não é garantia entre ambientes CUDA/PyTorch distintos.

### Smoke real de desenvolvimento

Uma geração com o checkpoint congelado, o contexto de treino dataset2:0001, seed 981202 e GTX 1650 foi executada duas vezes. As saídas brutas foram idênticas; o formato passou e terminou em FIM/EOS. A amostra sem edição, prompt, hash e métricas estão em [reports/v5_development_generation_smoke.json](../reports/v5_development_generation_smoke.json).

Embora o validador automático tenha aceitado essa geração, a prosa continha palavras aparentes sem sentido e incoerência. Isso demonstra um falso aceite semântico do validador, não qualidade do Transformer. O smoke não usou o teste e não serviu para ajuste.

## Espaço do motor combinatório e destilação

O planejador combinatório corrigido continua no código, separado da inferência V5. Há 32 contextos (8 por tema). A avaliação histórica da Etapa 28.1 cobriu 4 temas, 5 tipos e 3 dificuldades. Em 480 amostras: 480 textos, 458 assinaturas causais e 454 obstáculos distintos. Assinaturas causais por tema: Fantasia 112, Medieval 115, Ficção científica 115 e Futurista 116. Cada contexto teve 15/15 textos distintos e 12–15 estruturas causais. São resultados históricos, não uma execução nova desta etapa.

Por intenção, as opções de código incluem até 3 estratégias, 6 títulos, 3 bases de obstáculo e 3 recompensas: produto nominal de 162 escolhas antes dos filtros de compatibilidade. Isso não conta planos únicos nem escolhas semanticamente válidas. O planejador neural escolhe intenção; os componentes vêm de código autoral e contextos/conhecimento oficiais. Aurora não é usado.

Com até duas realizações por plano, 3.000 pares exigem ao menos 1.500 planos e 8.000 exigem 4.000. A evidência disponível é de 458 estruturas causais distintas em uma amostra de 480. A capacidade para 3.000–8.000 pares não foi demonstrada. É necessário inventariar e deduplicar planos, separar famílias e validar pares antes de iniciar o dataset principal. A destilação não foi iniciada.

## Testes e limites

- 21 testes focados de runtime, formato, concordância e causalidade passaram; na suíte focada ampliada, 86 passaram e 1 foi ignorado por depender de um corpus antigo arquivado.
- O teste de serviço valida o modelo Pydantic da rota experimental, preserva a saída bruta para auditoria e confirma que os campos públicos não contêm FIM/EOS.
- Smoke real com checkpoint e contexto de treino passou estruturalmente e reproduziu o mesmo texto em duas chamadas com seed fixa.
- O resultado congelado original continua 0/14; não foram geradas novas saídas para os prompts de teste.
- Não houve revisão humana completa. Gramática, causalidade, aderência e dificuldade ainda carecem de rótulos independentes.
- A rota V5 ainda não recebe um plano causal combinatório: escolhe um contexto predefinido e passa o acontecimento ao Transformer. O planejador combinatório é uma fonte potencial para preparação supervisionada futura, não parte da inferência V5 corrigida.

## Reprodução

    .venv-mlflow\Scripts\python.exe scripts\diagnose_v5_neural.py
    .venv-mlflow\Scripts\python.exe -m unittest backend.tests.test_v5_mission_runtime backend.tests.test_combinatorial_planner backend.tests.test_causal_planner -v

O diagnóstico lê artefatos e splits existentes. Não treina, não altera dados e não cria o conjunto principal.
