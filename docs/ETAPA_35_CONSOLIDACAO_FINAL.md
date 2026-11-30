# Etapa 35 — Consolidação e encerramento

**Data:** 30/11/2026  
**Decisão:** não promover nenhum Transformer V4-A nem o planejador combinatório para o motor textual de produção. O motor oficial permanece padrão.

## Resumo executivo

O projeto possui um Transformer decoder-only autoral V4-A (15.970.048 parâmetros; 8 camadas, dimensão 384, 8 cabeças, janela 512, BPE autoral de 4.096 tokens) e um planejador neural menor (3.850 parâmetros). Os testes de geração disponíveis não demonstram qualidade suficiente para que o Transformer produza missões coerentes de ponta a ponta. A API e a imagem descritas pelo Docker usam o planejador neural V2, conhecimento local e realização textual simbólica. Portanto, o requisito acadêmico de Transformer como motor principal da geração textual **não foi integralmente atingido**.

Os checkpoints originais foram preservados. Os candidatos de Etapas 32–34 continuam experimentais. Não houve novo treinamento nesta etapa, avaliação semântica de conjuntos reservados, commit ou push. **Ressalva:** a inspeção de codificação desta etapa decodificou os três arquivos brutos completos para conferir UTF-8/NFC; portanto também leu registros que pertencem aos splits reservados. Esses registros não foram alterados, usados em geração, pontuação ou seleção de modelo, nem revisados semanticamente. Ainda assim, o teste não pode ser considerado totalmente fechado/cego após essa leitura técnica.

## Motor efetivamente integrado

- **API/CLI/Docker:** `QuestForgeHybrid` em modo `official`; seleciona intenção com o planejador neural V2 e compõe os campos com conhecimento, plano causal e realização simbólica.
- **Checkpoint usado pela API/Docker:** `checkpoints/hybrid/narrative_planner_best_v2.pt` (3.850 parâmetros). O Transformer V4-A não é carregado pelo serviço da API.
- **Alternativa combinatória:** permanece no código como opção experimental; não foi promovida porque avaliações anteriores encontraram problemas de concordância, repetição e qualidade causal/textual.
- **Transformer experimental:** existem scripts offline de avaliação e checkpoints locais, sem fallback simbólico. Não existe nesta entrega um modo Transformer exposto pela API. As saídas experimentais não devem ser mostradas como missões aprovadas.
- **Aurora:** não integrada à versão oficial.

## Análise dos treinamentos

| Execução | Dados de treino/validação | Tokens supervisionados registrados | Updates | Loss de validação inicial → melhor | Observação |
|---|---:|---:|---:|---:|---|
| Etapa 32, pares plano→missão | 4.954 / 526 | 1.122.677 | 300 | 3,7414 → 2,0318 | Pares sintéticos gerados pelo próprio mecanismo predominam; risco de circularidade e validade acadêmica limitada. |
| Etapa 32, polimento autoral | 400 / 50 | 39.255 | 200 | 3,8852 → 3,4144 | Não resolve a coerência das saídas. O checkpoint pai foi preservado. |
| Etapa 33, candidato 1.000 | 800 / 100 | 176.842 | 300 | 4,1789 → 1,9410 | 18/20 saídas com schema válido; 0/20 aceitas pelo guard de âncoras do plano. |
| Etapa 34, `dataset2.txt` | 238 / 30 | 41.431 | 300 | 4,3146 → 3,3094 | 20/20 schema válidas; 0/20 aceitas pelo guard de âncoras do plano. |

As losses vêm de conjuntos e objetivos diferentes e **não** estabelecem um vencedor. Os logs amostrados não mostram overflow do GradScaler; normas de gradiente permaneceram finitas nas etapas registradas. Isso não permite concluir ausência de overfitting: foram pilotos curtos, não há curvas completas comparáveis nem teste reservado aberto. O total de tokens supervisionados explicitamente registrado nessas quatro execuções é 1.380.205. O histórico anterior informa 22.601.458 tokens acumulados no V4-A; é uma contagem de treinamento acumulada distinta dos tokens supervisionados destes pilotos.

O checkpoint pai oficial V4-A continuou íntegro nos pilotos. Os arquivos de candidatos Etapa 32–34 têm hashes e treinamentos isolados, mas nenhum é selecionado como checkpoint de produção. Qualidade generativa real, e não loss ou unicidade textual, rege a decisão.

**Melhor checkpoint para preservação como referência:** o V4-A especializado pai `artifacts/etapa_19_21_run_2026-11-29/21_missions/checkpoints/21_missions_best_00001200.pt` (SHA-256 `876cbd65191b7cdb473e090e4e98158c1033427925fdd9bc91c8f3568970846e`). Ele é o baseline original íntegro, não um checkpoint aprovado para qualidade de geração. Nenhum dos candidatos Etapas 32–34 venceu por qualidade narrativa.

## Evidência de geração e comparação

Os protocolos já registrados não são inteiramente pareados entre todos os modelos: Etapa 32 avaliou uma amostra sintética retida de famílias de contexto; Etapa 33 avaliou 20 linhas de sua validação; Etapa 34 avaliou 20 linhas de outra validação. Não se deve agregar essas amostras como se fossem uma única comparação controlada.

| Motor/configuração | Evidência disponível | Decisão |
|---|---|---|
| V4-A original | Em pareamento com Etapa 33: 0/20 schema válidas, 0/20 aceitas, 3 conjuntos distintos e 17 repetições. Em pareamento com Etapa 34: 0/20 válidas/aceitas, 8 distintos e 12 repetições. | Reprovado para geração principal. |
| V4-A Etapa 32 (piloto plano→missão) | Na validação sintética já registrada: 41/45 aceitas integralmente e 44/45 por campos, sem fallback. Revisão das amostras cruas mostra frases sem sentido e relações inválidas; a aceitação heurística não prova qualidade. | Experimental; não promover. |
| V4-A Etapa 32 (polimento autoral) | Em 20 amostras da validação autoral: 18/20 integrais e 20/20 por campos segundo schema/heurísticas. Exemplos reais no relatório incluem objetivo gramaticalmente quebrado e recompensa sem sentido. | Experimental; não promover. |
| V4-A Etapa 33 | 18/20 schema válidas, 20 textos distintos, porém 0/20 aprovadas pelo guard de aderência ao planejamento; avaliação relata saídas sem qualidade linguística. | Reprovado. |
| V4-A Etapa 34 | 20/20 schema válidas e distintas, mas 0/20 aprovadas pelo guard de aderência; diversidade de campos não compensa a incoerência. | Reprovado. |
| Simbólico oficial | Etapa 32: 45/45 estrutural, causal e semanticamente aceitas pelos validadores automáticos na amostra sintética. Repetições persistem em condições fixas. | Permanece em produção, com revisão humana recomendada. |
| Combinatório corrigido | A Etapa 28.1 registra 611/640 textos distintos, mas não atingiu os critérios qualitativos de promoção; dificuldade e fluência permanecem limitações. | Continua opt-in/experimental. |

Os validadores são heurísticos e não substituem julgamento semântico ou revisão humana. Não houve aprovação humana formal nesta etapa.

### Teste novo de diversidade por seed

Gerei 20 missões diretamente pelo motor híbrido padrão para `Fantasia / Exploração / Médio / ruinas-magicas`, com seeds consecutivas 350001–350020. Foram **2 textos distintos e 18 repetições**; os planos usaram 2 intenções. Repetir a mesma solicitação e seed 350001 produziu o mesmo texto nos dois casos. Isso confirma reprodutibilidade, mas também revela que seeds diferentes percorrem um espaço narrativo estreito nesse contexto. Este teste direto não inclui a camada HTTP nem a proteção de histórico da interface.

Trecho real, sem edição manual, retornado em ambas as primeiras seeds:

> Título: Localizar a trilha até a câmara das fontes  
> Contexto: Exploradores encontraram ruínas antigas e localizaram inscrições arcanas. Uma exploradora não retornou da câmara das fontes. Marcas recentes indicam que uma criatura fechou a passagem. A equipe perde contato com quem mapeia as ruinas.  
> Objetivo: Localizar a trilha até a câmara das fontes e confirmar o local com as pessoas responsáveis. A missão termina quando a localização da trilha até a câmara das fontes for confirmada.  
> Obstáculo: As marcas da criatura mudam com a luz e a entrada exige uma rota alternativa. Uma informação precisa ser confirmada antes de agir.  
> Recompensa: Após a condição de sucesso ser confirmada, a confirmação sobre a trilha até a câmara das fontes é transmitida às pessoas que aguardavam a informação.

O exemplo é legível, mas redundante; “ruinas” também aparece sem acento. Não é evidência de diversidade, apenas uma amostra fiel da saída.

## Diagnóstico da repetição na interface

O caminho de código atual gera seed automática com `crypto.getRandomValues`, envia a seed à API e mantém histórico local de até 50 missões. Na ausência de seed manual, tenta evitar até 20 assinaturas recentes e a intenção anterior; há limite de três tentativas no frontend. A API gera seed aleatória quando o campo não é enviado e tenta novamente quando recebe assinaturas a evitar. Não foi encontrado cache de respostas no código inspecionado.

Uma seed manual repetida deve reproduzir a missão por projeto. Portanto, repetição após usar manualmente a mesma seed é comportamento esperado. Para seeds diferentes, o teste direto encontrou forte concentração no motor oficial: o planejador neural varia intenções, mas a composição oficial e a realização textual oferecem poucas combinações para esse contexto. A proteção HTTP/da interface tenta contornar isso por seleção de alternativas; ela não aumenta por si só o espaço narrativo. Com API/Docker indisponíveis, não foi possível medir a taxa de repetição após essa proteção nem confirmar o processo que porventura já esteja aberto em outra máquina.

## Revisão dos três datasets

Os arquivos-fonte originais foram preservados. Os dados candidatos fornecidos pelo usuário não têm procedência/autoria independente documentada no repositório; por isso não são tratados como corpus acadêmico aprovado nem incorporados à produção. As cópias em `dataset/corrected_etapa35/` contêm **somente treino e validação** e foram criadas a partir dos splits existentes.

| Fonte | Registros conhecidos | Observações de qualidade |
|---|---:|---|
| Dataset autoral original | 500: 400 treino, 50 validação, 50 teste reservado | Inclui dificuldade `Média` e tema `Contemporâneo` no manifesto legado. Interface usa `Médio`; não converti rótulos de maneira indiscriminada. O conteúdo não foi reescrito. |
| Candidato `dataset_candidato_1000_missoes.txt` | 1.000: 800 treino, 100 validação, 100 teste reservado | Relatório de ingestão registra 228 alertas da heurística de concordância, 250 objetivos distintos e famílias de títulos concentradas. Alerta lexical não comprova erro gramatical. |
| `dataset2.txt` | 298: 238 treino, 30 validação, 30 teste reservado | 12 tipos foram informados; 10 estão fora dos cinco tipos oficiais. Relatório de ingestão registra 73 alertas heurísticos. As avaliações mantiveram as 30 linhas de teste fechadas. |

As três fontes passaram por decodificação estrita UTF-8, não contêm U+FFFD nem a sequência típica de mojibake `Ã` e já estão em NFC. Essa varredura cobriu o arquivo bruto completo, inclusive linhas depois atribuídas aos splits reservados; foi uma inspeção técnica de codificação, não leitura/revisão semântica, geração ou pontuação. As cópias de treino/validação têm hashes iguais às fontes de split e não exigiram normalização efetiva. Como as sinalizações de concordância não demonstram qual correção é semanticamente correta e não há procedência para reescrita, **não alterei ortografia/concordância nem removi exemplos**. Os arquivos split `test.jsonl` não foram abertos/copied pelo script desta etapa. Duplicações exatas, famílias de título e distribuição de tipos/temas estão nos relatórios de ingestão das etapas 33 e 34; duplicação semântica exige revisão humana e não pode ser declarada resolvida por similaridade lexical.

O script `scripts/prepare_etapa35_dataset_copies.py` reproduz as cópias NFC apenas de treino/validação. A cópia preserva os dados; não representa uma edição editorial dos datasets.

## API, frontend e Docker

- A resposta da API foi preparada para identificar motor, origem textual, checkpoint, modo experimental e status; respostas rejeitadas agora incluem motivo estruturado. O endpoint de informações também identifica claramente o motor oficial e informa que V4-A não foi integrado à API.
- A interface apresenta o motor informado pela resposta. O seletor de contexto continua não interativo, como já implementado anteriormente; o backend recebe contexto aleatório (`contexto_id: null`) quando nenhum contexto está definido.
- A aplicação web em `127.0.0.1:8000` não estava respondendo durante a inspeção. O Python atual não tem FastAPI nem Pydantic instalados; os testes de integração HTTP são ignorados por essa ausência.
- Docker e Docker Compose não estão instalados/disponíveis neste ambiente. Não foi possível reconstruir imagem, iniciar serviços, avaliar health check, geração real no container, operação offline, persistência ou conferir a interface em execução. **Não declare estes itens validados.**
- O Dockerfile copia o planejador neural V2 e a base oficial local; não copia nem carrega um checkpoint V4-A experimental. Seu serviço pretendido usa o motor neuro-simbólico oficial.

## Testes e validações desta etapa

| Verificação | Resultado |
|---|---|
| `python -m compileall -q backend scripts experiments` | Aprovado. |
| `node --check frontend/assets/app.js` | Aprovado. |
| `python -m unittest discover -s backend/tests -p 'test_*.py' -v` | 180 testes executados, 179 aprovados e 1 ignorado (suite da API requer dependências do container); sem falhas. |
| Reprodutibilidade do motor oficial, seed 350001 | Aprovada na execução direta: duas saídas iguais. |
| 20 seeds distintas, mesmo contexto e parâmetros | 2 textos distintos, 18 repetições; diversidade insuficiente. |
| FastAPI/API real | Não executado: dependências ausentes e serviço local sem resposta. |
| Docker/Compose | Não executado: executáveis indisponíveis. |
| Instalação limpa/offline/frontend no browser | Não verificado. |
| Conjunto reservado original/candidatos | Não foi usado em geração ou avaliação semântica; a varredura técnica dos arquivos brutos leu todo o texto, por isso a cegueira total não é reivindicada. Os exemplos não foram alterados. |

Os testes atualizados para metadados da API foram adicionados, mas não executaram aqui por causa da dependência ausente. As mudanças do frontend foram verificadas sintaticamente, não em navegador.

## Tabela de encerramento

| Problema | Diagnóstico | Correção/ação | Resultado | Status |
|---|---|---|---|---|
| Qualidade das saídas Transformer | Todos os candidatos falham em aderência/qualidade; loss melhor não prediz coerência. | Não promover nem usar fallback; preservar os checkpoints e registrar modos experimentais como não integrados. | V4-A não é motor textual da produção. | Aberto; fora do critério de encerramento do MVP atual. |
| Repetição com seeds distintas | 18/20 repetições no teste direto; espaço de composição/realização oficial limitado. | Confirmados RNG automático, reprodutibilidade manual e tentativas/guardas existentes; não promover combinatório devido às regressões qualitativas. | Problema quantificado, não eliminado. | Limitação conhecida. |
| Transparência da API | Origem e checkpoint não eram campos explícitos de metadados por missão. | Adicionados `motor`, `origem_geracao`, `checkpoint`, `modo_experimental`, `status_geracao` e `motivo_rejeicao`; informação do modelo ampliada. | Código atualizado, não validado em servidor por dependências ausentes. | Implementado, validação pendente. |
| Identificação na interface | Resultado mostrava seed, mas não motor. | Novo rótulo de motor usa metadados retornados pelo backend. | `node --check` aprovado; browser não verificado. | Implementado, validação visual pendente. |
| Datasets | Heurísticas sinalizam trechos, mas não justificam correções automáticas; procedência dos candidatos sem registro. | Criadas cópias NFC de treino/validação, sem tocar nos originais nem nos testes. Registrados limites de procedência. | Nenhum erro de codificação/normalização detectado; revisão editorial não concluída. | Parcial; requer revisão de autoria quando houver fontes confiáveis. |
| Docker | Ferramenta indisponível. | Nenhuma alteração especulativa no runtime. | Sem build/teste. | Não verificado. |

## Arquivos desta etapa e Git

Criados:

- `docs/ETAPA_35_CONSOLIDACAO_FINAL.md`
- `scripts/prepare_etapa35_dataset_copies.py`
- `dataset/corrected_etapa35/{original_500,candidate_1000,dataset2}/{train,validation}.jsonl` e `manifest.json` (artefatos locais, ignorados pelo Git)

Alterados nesta etapa, além das alterações anteriores preservadas:

- `.gitignore` — exclui fontes candidatas, cópias derivadas, artefatos das Etapas 30–34 e checkpoints experimentais.
- `backend/api/service.py`, `backend/api/schemas.py`, `backend/api/routes/missions.py` — proveniência explícita e status/motivo de rejeição.
- `frontend/assets/app.js` — apresenta o motor retornado pela API.
- `backend/tests/test_api.py` — verificações para os metadados adicionados.
- `README.md`, `docs/diario_de_desenvolvimento.md`, `docs/arquitetura_do_sistema.md` e `docs/ETAPA_14_API.md` — adendo de encerramento e estado real.

Os arquivos `dataset/dataset_candidato_1000_missoes.txt`, `dataset/dataset2.txt`, `artifacts/etapa32–34/`, `artifacts/etapa_30_neural_realizer/`, `artifacts/etapa_31_finetune/`, `checkpoints/etapa32–34/`, splits e caches não devem ser adicionados ao Git. Preserve modificações anteriores legítimas já no working tree. Revise `git diff` e `git status` antes de selecionar explicitamente os arquivos de documentação, código, testes e scripts.

## Comandos de execução

Com Docker Desktop ativo, a partir da raiz:

```powershell
docker compose up --build -d
docker compose ps
Invoke-RestMethod http://localhost:8000/health
docker compose down
```

Para rodar a suíte que não depende da API Docker, em ambiente Python com as dependências do projeto:

```powershell
python -m unittest discover -s backend/tests -p 'test_*.py' -v
node --check frontend/assets/app.js
```

Esses comandos Docker são instruções de reprodução, não uma declaração de que o container foi validado neste ambiente.

**Sugestão de commit:** `docs: consolidar etapa 35 e registrar limites de qualidade`
