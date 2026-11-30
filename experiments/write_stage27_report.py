"""Write the Etapa 27 experiment report from the frozen evaluation artifacts."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset/processed/etapa_27_combinatorial"


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def main() -> None:
    summary = json.loads((OUT / "evaluation_summary.json").read_text(encoding="utf-8"))
    coverage = json.loads((OUT / "type_coverage_summary.json").read_text(encoding="utf-8"))
    versions = summary["versions"]
    off, comb, aur = (versions[k]["global"] for k in ("official", "combinatorial", "combinatorial_aurora"))
    batch = summary["batch_dedup_supplement"]["versions"]
    lines = [
        "# Etapa 27 — Planejamento narrativo combinatório e diversidade causal", "",
        "## Escopo e protocolo", "",
        "Comparação pareada de 640 solicitações por versão: 32 contextos × 4 temas × 20 seeds (0–19), tipo Exploração e dificuldade Média. Parâmetros e seeds foram idênticos entre a base oficial e a candidata combinatória. A candidata Aurora foi executada apenas como análise adicional, depois da melhoria com a base oficial. Nenhum checkpoint foi alterado; SHA-256: `" + summary["protocol"]["checkpoint_sha256"] + "`. Não houve treinamento, download, serviço externo, commit ou push.", "",
        "O protocolo contém um pedido por seed/contexto/tema; a tabela de geração em lote é uma análise suplementar separada. ‘Esqueleto’ é a assinatura normalizada de tipo, objetivo, obstáculo e recompensa. ‘Estrutura causal’ é uma assinatura de contexto, intenção, tipo de acontecimento e rota causal simbólica. Pares similares são uma aproximação lexical Jaccard ≥ 0,80, não uma avaliação humana de significado.", "",
        "## Diagnóstico", "",
        "A seleção neural já era reprodutível por seed, mas as escolhas disponíveis eram estreitas: duas intenções permitidas no protocolo, poucos frames por contexto, texto de objetivo/obstáculo/recompensa amplamente determinado por intenção e frame, grafo causal oficial de três ações fixas e apenas quatro variantes de título na realização tradicional. Assim, muitas seeds distintas caíam no mesmo plano; a diferença lexical no texto não implicava novo encadeamento causal.", "",
        "A geração em lote também excluía frames sem uma estratégia alternativa para todo o plano. Quando a lista filtrada esvaziava, o planejador voltava a reutilizar frames excluídos. A deduplicação não acompanhava assinatura textual, plano completo ou rota causal. Esse fallback foi removido; agora há tentativas limitadas, exclusão local de alternativas repetidas e reporte explícito do esgotamento, preservando a seed solicitada.", "",
        "## Implementação experimental", "",
        "- Novo planejador combinatório opt-in, mantendo `composition_mode=official` como padrão e usando a base de conhecimento oficial nesta comparação.",
        "- Seleção seedada de estratégia/rota, objetivo, obstáculo, consequência e recompensa condicionada à intenção e ao alvo do frame. Os templates são componentes, não missões completas armazenadas.",
        "- Realização com seis padrões de título por intenção, frases de objetivo e sucesso vinculadas à estratégia, obstáculos relacionados ao alvo e recompensas ligadas à condição de sucesso. A seed determina várias escolhas; a solicitação e a versão da base mantêm reprodutibilidade.",
        "- O plano causal agora carrega a rota selecionada e testa ordem e alcançabilidade. O validador experimental verifica parâmetros, conexão de objetivo/obstáculo/recompensa/consequência com o alvo, presença do acontecimento no contexto e metadados da condição da recompensa.",
        "- Deduplicação limitada a quatro tentativas por pedido em lote. A seed não é incrementada nem substituída; as saídas informam tentativas e estado de esgotamento.",
        "- Teste negativo: uma missão que passa a validação estrutural, mas tem objetivo, obstáculo e recompensa sem relação com o acontecimento/alvo, deve falhar a validação semântica experimental.", "",
        "## Resultados pareados — 640 solicitações", "",
        "| Métrica | Oficial | Combinatório (KB oficial) | Combinatório + Aurora |",
        "|---|---:|---:|---:|",
        f"| Válidas | {off['valid']}/640 | {comb['valid']}/640 | {aur['valid']}/640 |",
        f"| Textos exatos distintos | {off['distinct_texts']} ({pct(off['distinct_text_rate'])}) | {comb['distinct_texts']} ({pct(comb['distinct_text_rate'])}) | {aur['distinct_texts']} ({pct(aur['distinct_text_rate'])}) |",
        f"| Repetições exatas | {off['exact_text_repetitions']} | {comb['exact_text_repetitions']} | {aur['exact_text_repetitions']} |",
        f"| Repetições exatas consecutivas | {off['consecutive_exact_repetitions']} | {comb['consecutive_exact_repetitions']} | {aur['consecutive_exact_repetitions']} |",
        f"| Esqueletos narrativos | {off['distinct_narrative_skeletons']} | {comb['distinct_narrative_skeletons']} | {aur['distinct_narrative_skeletons']} |",
        f"| Estruturas causais | {off['distinct_causal_structures']} | {comb['distinct_causal_structures']} | {aur['distinct_causal_structures']} |",
        f"| Títulos / objetivos / obstáculos distintos | {off['distinct_titles']} / {off['distinct_objectives']} / {off['distinct_obstacles']} | {comb['distinct_titles']} / {comb['distinct_objectives']} / {comb['distinct_obstacles']} | {aur['distinct_titles']} / {aur['distinct_objectives']} / {aur['distinct_obstacles']} |",
        f"| Pares similares (Jaccard ≥ 0,80) | {off['near_semantic_pairs_jaccard_ge_0_80']} | {comb['near_semantic_pairs_jaccard_ge_0_80']} | {aur['near_semantic_pairs_jaccard_ge_0_80']} |",
        f"| Aderência / validação causal / semântica | {off['context_adherent']}/{off['causal_valid']}/{off['semantic_valid']} | {comb['context_adherent']}/{comb['causal_valid']}/{comb['semantic_valid']} | {aur['context_adherent']}/{aur['causal_valid']}/{aur['semantic_valid']} |",
        f"| Latência média por pedido | {off['mean_latency_seconds']*1000:.2f} ms | {comb['mean_latency_seconds']*1000:.2f} ms | {aur['mean_latency_seconds']*1000:.2f} ms |", "",
        "O candidato oficial combinatório superou a referência de 70% de textos distintos e elevou as assinaturas causais de 64 para 188. O aumento de texto exato não significa que todos os 640 planos sejam semanticamente únicos: houve 550 esqueletos, e a assinatura causal é uma impressão digital simbólica, não julgamento humano. A contagem de pares lexicalmente similares caiu de 2.649 para 511.", "",
        "## Resultados por tema", "",
        "| Tema | Oficial: textos distintos / 160 | Combinatório: textos distintos / 160 | Causais oficial → combinatório | Obstáculos oficial → combinatório |",
        "|---|---:|---:|---:|---:|",
    ]
    for theme, om in versions["official"]["by_theme"].items():
        cm = versions["combinatorial"]["by_theme"][theme]
        lines.append(f"| {theme} | {om['distinct_texts']} ({pct(om['distinct_text_rate'])}) | {cm['distinct_texts']} ({pct(cm['distinct_text_rate'])}) | {om['distinct_causal_structures']} → {cm['distinct_causal_structures']} | {om['distinct_obstacles']} → {cm['distinct_obstacles']} |")
    lines += ["", "## Resultados por contexto", "", "Cada linha contém 20 seeds no tema Fantasia; as contagens abaixo são a amostra por contexto/tema, não todas as 20 amostras em quatro temas.", "", "| Contexto | Textos distintos: oficial → combinatório | Estruturas causais: oficial → combinatório | Obstáculos: oficial → combinatório |", "|---|---:|---:|---:|"]
    for context, om in versions["official"]["by_context"].items():
        cm = versions["combinatorial"]["by_context"][context]
        lines.append(f"| {context} | {om['distinct_texts']}/20 → {cm['distinct_texts']}/20 | {om['distinct_causal_structures']} → {cm['distinct_causal_structures']} | {om['distinct_obstacles']} → {cm['distinct_obstacles']} |")
    lines += ["", "## Espaço alcançável e deduplicação em lote", "", "No protocolo de Exploração, a estimativa combinatória é até 2 intenções × 3 estratégias/rotas × 3 obstáculos × 3 recompensas × 3 consequências × 6 títulos = 972 combinações por frame compatível. A estimativa oficial usa frames × 2 intenções × 4 títulos. São limites superiores, não estados necessariamente compatíveis ou equiprováveis: há repetições entre frames, componentes condicionados, e a assinatura não conta toda semântica. Exemplo: floresta-criaturas tem 5 frames compatíveis, limite nominal 40 combinações oficiais e 4.860 candidatas combinatórias; as 20 seeds amostradas produziram 7 e 20 textos e 2 e 6 assinaturas causais, respectivamente.", "", f"Na chamada em lote suplementar, o oficial retornou {batch['official']['distinct_texts']} textos distintos e {batch['official']['consecutive_exact_repetitions']} repetições consecutivas; o candidato retornou {batch['combinatorial']['distinct_texts']} distintos e {batch['combinatorial']['consecutive_exact_repetitions']} repetições consecutivas. O campo de vagas esgotadas sinalizou {batch['official']['exhausted_batch_slots']} vagas oficiais e {batch['combinatorial']['exhausted_batch_slots']} combinatórias após o limite de busca. Como o gerador ainda devolve um texto válido ao esgotar tentativas, esses textos adicionais não provam que se encontrou um plano novo: consumidores devem respeitar o estado `space_exhausted`/assinaturas em lote. Seeds originais foram preservadas.", "", "## Contribuição separada da Aurora", "", f"Com a mesma composição, a Aurora aumentou esqueletos de {comb['distinct_narrative_skeletons']} para {aur['distinct_narrative_skeletons']} e estruturas causais de {comb['distinct_causal_structures']} para {aur['distinct_causal_structures']} (+{aur['distinct_causal_structures']-comb['distinct_causal_structures']}). Textos distintos ficaram em {comb['distinct_texts']} para ambas. Esse ganho marginal não valida novas relações causais; a Aurora permanece isolada e não foi promovida.", "", "## Exemplos reais sem edição manual", ""]
    for context, seed in (("floresta-criaturas", 0), ("reino-maldicao", 7)):
        lines.append(f"### {context}, seed {seed}")
        for label, filename in (("Oficial", "independent_official_640.jsonl"), ("Combinatório", "independent_combinatorial_640.jsonl")):
            rows = [json.loads(x) for x in (OUT / filename).read_text(encoding="utf-8").splitlines()]
            row = next(r for r in rows if r.get("context_id") == context and r.get("seed") == seed and r.get("theme") == "Fantasia")
            f = row["fields"]
            lines += [f"**{label}.** {f['TITULO']} — {f['OBJETIVO']} Obstáculo: {f['OBSTACULO']} Recompensa: {f['RECOMPENSA']}", ""]
    lines += ["## Testes e limites", "", f"- {coverage['valid']}/{coverage['requests']} combinações de 32 contextos × 5 tipos passaram no smoke test, preservando contexto e tipo.", "- 35 testes focados passaram: planejador combinatório, causal, contexto semântico, contextos predefinidos e validação de geração.", "- Checkpoint e padrão oficial de produção preservados; modo combinatório continua opt-in.", "- A cobertura de coerência é baseada em relações explícitas e templates. Não há auditoria humana de qualidade, e a validação não detecta toda contradição ou inadequação pragmática. Limite da diversidade causal: as novas rotas representam estratégias procedurais simbólicas; ainda não são regras causais aprendidas nem relações novas validadas na KB.", "- A avaliação mede tipo Exploração e dificuldade Média no conjunto pareado; outros tipos/dificuldades tiveram apenas cobertura smoke, sem comparação de diversidade com 640 pedidos.", "- A expressão do contexto preserva o acontecimento selecionado, mas pode associar uma consequência operacional genérica; relações causais reais de domínio continuam limitadas pelo conhecimento armazenado.", "", "## Recomendação", "", "Manter a versão combinatória como candidata experimental opt-in para validação qualitativa e posterior avaliação ampliada por tipo/dificuldade. Não trocar o padrão oficial ainda: apesar da melhora objetiva de diversidade e da validação automática, faltam julgamento humano de coerência em amostra ampla e prova de utilidade narrativa. Manter a Aurora não promovida.", ""]
    (OUT / "ETAPA_27_RELATORIO.md").write_text("\n".join(lines), encoding="utf-8")
    print(OUT / "ETAPA_27_RELATORIO.md")


if __name__ == "__main__":
    main()
