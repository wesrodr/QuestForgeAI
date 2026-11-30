# Etapa 28 — Validação e decisão sobre promoção

**Data:** 30/11/2026  
**Decisão:** não promover o planejamento combinatório para produção.

## Protocolo inédito

O candidato foi executado com o checkpoint oficial, sem Aurora, usando seeds a partir de 800000, fora do intervalo da Etapa 27. A matriz predefinida contém 32 contextos × 5 tipos × 3 dificuldades = 480 pedidos. A matriz aleatória contém 4 temas × 5 tipos × 3 dificuldades = 60 pedidos sem `context_id`. Uma amostra estratificada de 60 missões reais, cobrindo os quatro temas, cinco tipos e três níveis de dificuldade, foi guardada sem edição.

| Verificação | Resultado observado |
|---|---:|
| Gerações predefinidas | 480/480 concluídas; 480/480 preservaram o contexto |
| Validadores estruturais, causais, semânticos e combinatórios | 480/480 aprovadas |
| Gerações sem contexto predefinido | 60/60 concluídas; todos os validadores automáticos aprovados |
| Repetição do mesmo pedido e seed manual | 15/15 reproduziram texto e intenção |
| Três gerações consecutivas | 15/15 casos produziram três textos distintos |
| Intenções observadas no protocolo | 9 distintas |
| Rotas causais simbólicas observadas | 27 |
| Conteúdo de objetivo/obstáculo/recompensa distinto entre dificuldades com seed/contexto/tipo fixos | 7/40 casos |

Os 480 textos diferentes não demonstram 480 narrativas causalmente diferentes. A auditoria encontrou 27 rotas, número compatível com as combinações de estratégia observadas, e variações de entidade/realização também afetam a assinatura textual. A amostra automática não é uma nota de qualidade.

## Achados qualitativos que impedem promoção

A inspeção das 60 amostras estratificadas encontrou falhas materiais, apesar de todos os validadores retornarem sucesso:

- **Concordância:** “A verificação de que magos rivais foi contido” e “circunstâncias da origem [...] continuaria” não concordam em número/gênero.
- **Composição redundante:** um alvo já formulado como “um plano para a runa” pode virar “um plano para um plano para a runa”.
- **Ligação causal fraca:** o contexto descreve dragões, ritual e runa, mas um resultado usa “transportar a maga”; em outros casos, a missão localiza um acordo abstrato quando o acontecimento é uma ameaça física.
- **Objetivo e obstáculo genéricos:** frases de busca, proteção ou negociação são aplicadas a alvos abstratos ou atores sem explicar como resolvem o evento do contexto.
- **Recompensa formulaica:** em parte das amostras, a recompensa apenas repete a confirmação do objetivo; ela não apresenta consequência proporcional à resolução.
- **Dificuldade insuficientemente realizada:** em 33/40 comparações com seed, contexto e tipo fixos, objetivo, obstáculo e recompensa permaneceram iguais entre Fácil, Médio e Difícil. O candidato não escalona de forma consistente recursos, risco, prazo ou número de etapas.

Os exemplos literais abaixo foram extraídos da amostra, sem edição:

> **Fantasia · Combate · Difícil · conflito-magos:** “A missão termina quando a equipe interromper o risco ligado a magos rivais e verificar que ele não prossegue.” Recompensa: “a verificação de que magos rivais foi contido permite retomar as atividades protegidas.”

> **Fantasia · Diplomacia e intriga social · Médio · aldeia-dragoes:** objetivo: “Definir etapas para um plano para a runa de proteção [...] A missão termina quando os envolvidos aprovarem um plano para um plano para a runa de proteção [...]”.

> **Fantasia · Sobrevivência · Difícil · aldeia-dragoes:** o contexto apresenta dragões, uma runa e aldeias expostas; o objetivo é “Conduzir a maga por trechos verificados”.

O planejador neural continua carregado e sua intenção condiciona a família de templates; foram observadas nove intenções entre as dez do catálogo. A seleção combinatória continua sendo amplamente seedada. Este teste não fez ablação neural versus uniforme, portanto não mede a contribuição causal do MLP para qualidade ou diversidade. A participação técnica do modelo não compensa os defeitos semânticos observados.

## Integração de produção, API e Docker

Não houve promoção. A API instancia `QuestForgeHybrid(self.planner)` sem modo alternativo, e o construtor mantém `composition_mode="official"`; o CLI também usa o modo oficial. Assim, o comportamento atual da produção permanece no planejador anterior, que serve de recuperação. O frontend e os contratos públicos não foram alterados. A Aurora não foi carregada.

O checkpoint oficial existe em `checkpoints/hybrid/narrative_planner_best_v2.pt`, tem 20.141 bytes e manteve SHA-256 `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`.

Na revisão para instalação limpa, foi confirmado que o `Dockerfile` copia esse checkpoint, mas a regra global `*.pt` do Git o ocultava. Foi adicionada uma exceção de ignore apenas para o caminho do checkpoint oficial, sem modificar seus bytes. Ele precisa entrar no commit para que uma clonagem limpa consiga construir a imagem; nenhum peso/checkpoint experimental deve ser incluído. As amostras integrais de avaliação ficam ignoradas por `dataset/processed/**/*.jsonl` e não são dependências de execução.

O CLI local gerou uma missão com seed manual e contexto predefinido. A validação runtime da API não foi possível porque FastAPI não está instalado no Python acessível; o `.venv` presente aponta para um interpretador sem acesso. A validação Docker também não foi possível: `docker` não está no PATH e o executável do Docker Desktop registrado em documentação anterior retornou acesso negado. Portanto, não se declara build, atualização de serviços, saúde HTTP, nem execução Docker offline nesta etapa. O relato da Etapa 24.1 documenta uma implantação anterior, mas não substitui uma validação desta revisão.

## Histórico quantitativo de diversidade

| Fase | Protocolo | Textos distintos | Esqueletos | Estruturas causais | Decisão |
|---|---|---:|---:|---:|---|
| Oficial, Etapa 26/27 | 640 pedidos | 128 (20,0%) | 60 | 64 | Produção anterior |
| Aurora candidata, Etapa 26 | 640 pedidos | 176 (27,5%) | 88 | 0 novas relações causais validadas | Isolada, não promover |
| Combinatório com KB oficial, Etapa 27 | 640 pedidos | 640 (100%) | 550 | 188 assinaturas | Experimental |
| Validação combinatória inédita, Etapa 28 | 480 pedidos; amostra multitema/tipo/dificuldade | 480 (100%) | não recalculado neste protocolo | 27 rotas observadas | Reprovado qualitativamente |

As assinaturas causais da Etapa 27 e as rotas contadas nesta etapa são medidas diferentes; não devem ser comparadas como a mesma métrica. Unicidade textual também não equivale a originalidade narrativa.

## Execução e artefatos

```powershell
python experiments/evaluate_stage28_validation.py
python -m backend.hybrid.cli --tema Fantasia --tipo Exploração --dificuldade Médio --contexto-id floresta-criaturas --seed 812345 --formato json
```

Com Docker Desktop instalado e ativo, a sequência operacional é `docker compose build`, `docker compose up -d questforge-api questforge-local-gateway`, `docker compose ps`, seguida de `Invoke-RestMethod http://localhost:8000/health` e uma requisição JSON a `/api/v1/missions/generate`. Essa sequência não foi executada nesta etapa e não é declarada validada; a API atual continua no modo oficial.

Resumo quantitativo: `dataset/processed/etapa_28_validation/validation_summary.json`. Amostra humana estratificada: `qualitative_samples_60.jsonl`. As saídas integrais de 480+60 gerações são artefatos de avaliação, não arquivos necessários à execução do MVP. Não incluir esses logs extensos no commit.

## Conclusão

**Não promover.** O candidato melhora a diversidade lexical, mas falha em coerência gramatical, ligação evento–objetivo, relação obstáculo–objetivo, adequação da recompensa e escalonamento de dificuldade. Os validadores atuais são insuficientes, pois aprovam exemplos defeituosos. Corrigir e validar esses pontos exige outra etapa de engenharia e nova avaliação; não se deve trocar o padrão do MVP com a evidência atual.
