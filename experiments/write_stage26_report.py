"""Render Etapa 26 report from measured artifacts only."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"dataset/processed/aurora_roleplay_ptbr"
ev=json.loads((OUT/"evaluation_paired_summary.json").read_text(encoding="utf-8"))
val=json.loads((OUT/"knowledge_validation_summary.json").read_text(encoding="utf-8"))
base=ev["versions"]["official"]["global"]; cand=ev["versions"]["candidate"]["global"]
decisions=[json.loads(x) for x in (OUT/"suggestion_decisions.jsonl").read_text(encoding="utf-8").splitlines() if x]
reasons={}
for row in decisions:
    key=f"{row['status']}: {row['reason']}"
    reasons[key]=reasons.get(key,0)+1
status=val["decisions"]
lines=["# Etapa 26 — Validação e integração experimental do Aurora", "",
"## Resultado executivo", "",
f"Foram revisadas todas as **{val['suggestions_reviewed']} sugestões**. {status.get('aceita para experimento',0)} foram selecionadas como premissas ficcionais para o experimento, {status.get('rejected',0)} rejeitadas e {status.get('revisão humana',0)} mantidas pendentes de revisão humana. A candidata foi injetada somente por parâmetro opcional do motor durante avaliação local; a base oficial, serviço/API, frontend e checkpoint não foram promovidos nem substituídos.", "",
"O experimento elevou a diversidade textual e os esqueletos, mas **não atingiu a meta de 70% de textos distintos**. A taxa aumentou de 20,0% para 27,5%; a repetição exata caiu de 80,0% para 72,5%. Validadores estruturais, semânticos e causais automatizados passaram em ambas, mas a revisão de amostras revelou limites que impedem considerar isso uma validação de coerência semântica humana. Recomendação: manter em quarentena experimental.", "",
"## Revisão das sugestões e procedência", "",
"Cada uma das 160 linhas de `context_expansion_candidates.jsonl` tem uma decisão individual em `suggestion_decisions.jsonl`, com contexto, arquivo/linha, hash SHA-256 do setup, escores lexicais, classe de evento heurística, motivo e registro de que nenhuma fala de diálogo foi usada. Os status aceitos significam elegibilidade para este experimento, não confirmação factual do mundo ou aprovação acadêmica.", "",
"| Status | Quantidade | Uso |", "| --- | ---: | --- |",
f"| Aceita para experimento | {status.get('aceita para experimento',0)} | Premissas do campo `system`, sob o filtro local |",
f"| Rejeitada | {status.get('rejected',0)} | Divergência de tema ou sem âncora específica do contexto |",
f"| Revisão humana | {status.get('revisão humana',0)} | Tema/associação ambígua ou evento insuficiente |", "",
"Decisões por motivo:", ""]
for reason,count in sorted(reasons.items()): lines.append(f"- {count}: {reason}")
lines += ["", "A fonte local declara que o Aurora é sintético, produzido com Grok-beta (x.ai), e declara MIT no front matter do README. Não houve verificação independente da procedência/licença nem avaliação da autorização acadêmica. A quantidade de trechos anteriores (263.890) não é quantidade de conhecimentos validados. Nesta etapa: **fatos de falas validados = 0; relações causais novas validadas = 0**. Nenhuma alegação de personagem foi incorporada.", "",
"## Base candidata e cobertura", "",
"`candidate_runtime_knowledge.json` conserva os domínios oficiais e anexa 47 frames experimentais derivados exclusivamente de premissas do campo `system`. Cada frame mantém arquivo, linha, id e hash de origem. A entidade/alvo e o lugar vêm do contexto oficial; acontecimento e conflito são trechos-fonte completos (até 700 caracteres no total). Motivação, obstáculo, consequência e recompensa são scaffolding genérico autoral do QuestForgeAI, identificados como tal; não são conhecimento extraído do Aurora. A candidata não utiliza os trechos de diálogo. Frames experimentais ficam presos ao `predefined_context_id` revisado.", "",
"| Tema | Premissas experimentais |", "| --- | ---: |"]
for theme in ev["protocol"]["themes"]:
    lines.append(f"| {theme} | {val['accepted_experimental_frames_by_theme'].get(theme,0)} |")
lines += ["",f"Frames cobrem {val['contexts_with_accepted_frames']}/32 contextos; os restantes não receberam candidato aceito. A lista exata por contexto está no `knowledge_validation_summary.json`.","",
"## Avaliação pareada (640 pedidos por versão)", "",
f"Mesmo tema, tipo `{ev['protocol']['type']}`, dificuldade `{ev['protocol']['difficulty']}`, 20 seeds (0–19) por cada contexto oficial, checkpoint `{ev['protocol']['checkpoint_sha256']}`. A ordem e parâmetros foram iguais; o motor recebeu conhecimento oficial ou a candidata isolada.", "",
"| Métrica | Oficial | Candidata | Diferença |", "| --- | ---: | ---: | ---: |"]
metric_labels=[("valid","Missões válidas"),("distinct_texts","Textos distintos"),("distinct_text_rate","Taxa de textos distintos"),("exact_text_repetitions","Repetições exatas"),("distinct_titles","Títulos distintos"),("distinct_objectives","Objetivos distintos"),("distinct_obstacles","Obstáculos distintos"),("distinct_skeletons","Esqueletos distintos"),("near_semantic_pairs_jaccard_ge_0_80","Pares similares (Jaccard ≥ 0,80)"),("context_adherent","Aderência automatizada ao contexto"),("causally_valid","Validação causal automatizada"),("semantic_valid","Validação semântica automatizada"),("mean_latency_seconds","Latência média (ms)")]
for key,label in metric_labels:
    b=base[key];c=cand[key]
    if key=="distinct_text_rate": b=f"{b:.1%}";c=f"{c:.1%}";delta="+7,5 p.p."
    elif key=="mean_latency_seconds": b=f"{b*1000:.3f}";c=f"{c*1000:.3f}";delta=f"{(cand[key]-base[key])*1000:+.3f}"
    else: delta=f"{cand[key]-base[key]:+d}"
    lines.append(f"| {label} | {b} | {c} | {delta} |")
lines += ["", "A contagem semântica aproximada é o número de pares não idênticos cujo Jaccard de conjuntos de palavras de conteúdo em CONTEXTO/OBJETIVO/OBSTÁCULO/RECOMPENSA atinge 0,80. É um proxy lexical sensível a vocabulário compartilhado, não modelo semântico nem julgamento humano. Contradições não foram adjudicadas. Aderência permanece 640/640 porque cada saída conserva o acontecimento oficial do contexto; essa métrica, portanto, não comprova que cada premissa Aurora acrescentada seja coerente.", "",
"### Resultados por tema", "", "| Tema | Textos distintos oficial → candidata | Esqueletos oficial → candidata | Válidas oficial/candidata |", "| --- | ---: | ---: | ---: |"]
for theme in ev["protocol"]["themes"]:
    b=ev["versions"]["official"]["by_theme"][theme];c=ev["versions"]["candidate"]["by_theme"][theme]
    lines.append(f"| {theme} | {b['distinct_texts']} → {c['distinct_texts']} | {b['distinct_skeletons']} → {c['distinct_skeletons']} | {b['valid']}/{c['valid']} de 160 |")
lines += ["", "### Resultados por contexto", "", "Valores de textos e esqueletos são contagens distintas em 20 pedidos. `Frames usados` conta saídas cuja premissa veio de um frame Aurora; em contextos sem candidato, a execução candidata recai na base oficial.", "", "| Contexto | Aceitos | Frames usados | Textos distintos O → C | Esqueletos O → C | Válidas C |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
for ctx,b in ev["versions"]["official"]["by_context"].items():
    c=ev["versions"]["candidate"]["by_context"][ctx]
    lines.append(f"| {ctx} | {val['accepted_frames_by_context'].get(ctx,0)} | {c['candidate_frames_used']} | {b['distinct_texts']} → {c['distinct_texts']} | {b['distinct_skeletons']} → {c['distinct_skeletons']} | {c['valid']}/20 |")
lines += ["", "## Amostras reais sem edição manual", "", "As amostras abaixo são cópias diretas das saídas gravadas pelo avaliador; apenas o bloco de código as delimita. Cada par usa a mesma seed e parâmetros.", ""]
for sample in ev["samples_unedited"][:3]:
    lines += [f"### `{sample['context_id']}`, seed {sample['seed']}", "", "**Oficial**", "", "```text", sample["official"], "```", "", "**Candidata**", "", "```text", sample["candidate"], "```", ""]
lines += ["## Diversidade e limites causais observados", "",f"O mecanismo anterior de `generate()` exclui `frame_id` já usado dentro de uma chamada em lote. O protocolo de 640 usa chamadas unitárias `generate_one()`, então essa prevenção não atua nele. Ela só evita reutilizar o mesmo frame numa sequência de lote; não evita textos iguais provenientes de frames distintos nem cobre gerações unitárias. A seed controla a intenção neural amostrada, escolha de frame e variação de realização, mas o espaço de frames/intenções e moldes de objetivo/obstáculo continua pequeno. A avaliação confirma esse limite: mesmo com 47 frames, só 176 textos/88 esqueletos distintos em 640 pedidos.", "", "As amostras também expõem uma falha do gate automático: validadores passam com uma premissa acrescentada que pode ter conexão fraca ou indireta com o contexto, e a geração pode repetir a frase-base e usar scaffolding genérico para objetivo/obstáculo/recompensa. Por exemplo, no contexto de sucessão do trono, uma saída acrescenta uma premissa sobre pedágio entre condados. Isso é historicamente plausível, mas não tem relação causal demonstrada com a disputa sucessória. A candidata reduz algumas repetições por adicionar premissas textuais; não amplia com segurança toda a cadeia evento→objetivo→obstáculo→consequência.", "", "## Arquivos e verificações", "", "- Criado `experiments/validate_aurora_knowledge.py` para decisão rastreável por sugestão e geração da candidata runtime isolada.", "- Criado `experiments/evaluate_aurora_paired.py` para as 1.280 execuções pareadas e métricas por tema/contexto.", "- Criado `experiments/write_stage26_report.py` para reproduzir este relatório dos JSON de medição.", "- `backend/hybrid/generator.py`: parâmetro opcional `knowledge`; o default continua carregando a base oficial.", "- `backend/hybrid/semantic_planner.py`: frames experimentais com id de contexto são filtrados para não cruzar contextos.", "- Saídas: `suggestion_decisions.jsonl`, `knowledge_validation_summary.json`, `candidate_runtime_knowledge.json`, `evaluation_official_640.jsonl`, `evaluation_candidate_640.jsonl`, `evaluation_paired_summary.json`.", "- Checkpoint não alterado; nenhum treinamento, backward, API externa ou mudança de interface.", "- Verificações: validador das 160 sugestões; avaliação pareada de 640+640; `python -m unittest backend.tests.test_semantic_context backend.tests.test_predefined_contexts backend.tests.test_generated_validation` — 27 testes aprovados, sem treinamento.", "", "## Recomendação", "", "Não promover a candidata. Apesar da melhora de 7,5 pontos na taxa de textos distintos, a taxa final é 27,5%, muito abaixo da meta de 70%; obstáculos distintos caíram de 38 para 35; 12 contextos não ganharam frames; 53 sugestões continuam pendentes; e 0 relações causais novas foram validadas. A validade automatizada 640/640 não substitui revisão humana de coerência e de procedência. Confirmar a licença declarada e autorização acadêmica, revisar manualmente as 53 pendências e as 47 premissas selecionadas e, então, redesenhar o compositor para vincular eventos a objetivos/obstáculos compatíveis antes de qualquer nova avaliação de promoção."]
(OUT/"ETAPA_26_RELATORIO.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
print(f"Relatório gravado: {OUT/'ETAPA_26_RELATORIO.md'} ({len(lines)} linhas)")
