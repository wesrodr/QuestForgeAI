"""Treino curto, comparação pareada e exportação dos artefatos da Etapa 12."""

from __future__ import annotations

import csv
import hashlib
import difflib
import json
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.knowledge_base import CONCEPTS, FEATURE_LEXICON, INTENTS, OBSTACLES, RELATIONS, REWARDS, TRAINING_FEATURE_LEXICON, export_knowledge
from backend.hybrid.neural_model import INTENT_LABELS, _features, _record_fields, _target, load_planner, train_planner

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "artifacts" / "etapa_12_2026-11-27"
CHECKPOINT = ROOT / "checkpoints" / "hybrid" / "narrative_planner_best_v2.pt"
MODES = ("neural", "random_weights", "uniform")


def _requests() -> list[tuple[str, MissionRequest]]:
    themes = ["Fantasia", "Ficção Científica", "Medieval", "Futurista", "Contemporâneo"]
    types = ["Exploração", "Combate", "Investigação", "Sobrevivência", "Diplomacia e intriga social"]
    difficulties = ["Fácil", "Média", "Difícil"]
    rows = []
    for theme in themes:
        for mission_type in types:
            for difficulty in difficulties:
                rows.append(("A", MissionRequest(theme, mission_type, difficulty)))
    new_themes = [
        "Terror psicológico", "Cyberpunk", "Faroeste", "Pirataria", "Mitologia grega",
        "Apocalipse zumbi", "Super-heróis", "Steampunk", "Espionagem", "Aventura marítima",
        "Pós-apocalíptico", "Terror cósmico", "Distopia", "Ficção histórica", "Mistério sobrenatural",
    ]
    extra_types = ["Resgate", "Escolta", "Sabotagem", "Fuga", "Coleta", "Infiltração", "Negociação", "Defesa", "Reconstrução", "Busca e salvamento", "Evacuação", "Contenção", "Mediação", "Rastreamento", "Missão composta"]
    for i, (theme, mission_type) in enumerate(zip(new_themes, extra_types)):
        rows.append(("B", MissionRequest(theme, mission_type, difficulties[i % 3])))
    custom = [
        MissionRequest("Cidade medieval com tecnologia alienígena", "Investigação e resgate", "Difícil", "Uma transmissão desconhecida interrompe o abastecimento de água."),
        MissionRequest("Colônia espacial assombrada", "Evacuação", "Média", "Os sensores registram vozes em setores sem energia."),
        MissionRequest("Piratas em ilhas flutuantes", "Escolta", "Fácil", "Uma navegadora conhece a rota, mas perdeu o mapa."),
        MissionRequest("Faroeste dominado por máquinas a vapor", "Sabotagem", "Difícil", "Uma locomotiva desgovernada se aproxima da estação."),
        MissionRequest("Sociedade submarina após catástrofe climática", "Negociação", "Média", "Dois bairros disputam o acesso ao último filtro de água."),
        MissionRequest("Hospital abandonado", "Investigação", "Difícil", "Os relógios param sempre à meia-noite."),
    ]
    rows.extend(("C", item) for item in custom)
    return rows


def _training_bodies() -> list[tuple[str, str]]:
    quests = [x.strip() for x in (ROOT / "dataset/quests.txt").read_text(encoding="utf-8").split("\n\n") if x.strip()]
    manifest = json.loads((ROOT / "dataset/splits_manifest.json").read_text(encoding="utf-8"))
    return [(quests[row["index"]], row.get("title", "")) for row in manifest["records"] if row["split"] == "train"]


def _similarity(text: str, training: list[tuple[str, str]]) -> float:
    words = text.casefold().split()
    bigrams = set(zip(words, words[1:])) or set(words)
    best = 0.0
    for body, _ in training:
        other_words = body.casefold().split()
        other = set(zip(other_words, other_words[1:])) or set(other_words)
        union = bigrams | other
        if union:
            best = max(best, len(bigrams & other) / len(union))
    return best


def _metrics(records: list[dict], training: list[tuple[str, str]]) -> dict:
    n = len(records)
    fields = [r["result"]["fields"] for r in records]
    texts = [r["result"]["text"] for r in records]
    valid = [r["result"]["validation"]["valid"] for r in records]
    difficulty_effect = []
    for row in records:
        f = row["result"]["fields"]
        d = row["request"]["difficulty"].casefold()
        difficulty_effect.append(("etapa intermediária" in f["OBSTACULO"].casefold()) if d == "difícil" else (("segunda fonte" in f["OBSTACULO"].casefold()) if d == "média" else "segunda fonte" not in f["OBSTACULO"].casefold()))
    sims = [_similarity(r["result"]["text"], training) for r in records]
    training_titles = {title.casefold() for _, title in training}
    normalized_training = {" ".join(body.casefold().split()) for body, _ in training}
    grouped = defaultdict(list)
    for r in records: grouped[r["group"]].append(r)
    group_metrics = {key: {"count": len(rows), "structurally_valid": sum(x["result"]["validation"]["valid"] for x in rows), "theme_preserved": sum(x["result"]["fields"].get("TEMA") == x["request"]["theme"] for x in rows), "type_preserved": sum(x["result"]["fields"].get("TIPO") == x["request"]["mission_type"] for x in rows), "difficulty_preserved": sum(x["result"]["fields"].get("DIFICULDADE") == x["request"]["difficulty"] for x in rows)} for key, rows in grouped.items()}
    return {
        "count": n,
        "served": n,
        "failed": 0,
        "rejected": sum(not x for x in valid),
        "structural_validity_rate": sum(valid) / max(1, n),
        "symbolic_constraints_rate": sum(not r["result"]["validation"]["plan_errors"] for r in records) / max(1, n),
        "theme_adherence_rate": sum(f["TEMA"] == r["request"]["theme"] for f, r in zip(fields, records)) / max(1, n),
        "type_adherence_rate": sum(f["TIPO"] == r["request"]["mission_type"] for f, r in zip(fields, records)) / max(1, n),
        "difficulty_adherence_rate": sum(f["DIFICULDADE"] == r["request"]["difficulty"] for f, r in zip(fields, records)) / max(1, n),
        "verifiable_objective_heuristic_rate": sum("concluída quando" in f["OBJETIVO"].casefold() for f in fields) / max(1, n),
        "difficulty_effect_heuristic_rate": sum(difficulty_effect) / max(1, n),
        "unique_titles": len({f["TITULO"] for f in fields}),
        "repeated_titles": n - len({f["TITULO"] for f in fields}),
        "unique_intents": len({r["result"]["plan"]["intent"] for r in records}),
        "unique_missions": len(set(texts)),
        "exact_duplicate_missions": n - len(set(texts)),
        "max_training_bigram_jaccard": max(sims, default=0.0),
        "mean_max_training_bigram_jaccard": statistics.mean(sims) if sims else 0.0,
        "exact_training_title_matches": sum(f["TITULO"].casefold() in training_titles for f in fields),
        "exact_training_mission_matches": sum(" ".join(text.casefold().split()) in normalized_training for text in texts),
        "mean_generation_seconds": statistics.mean(r["elapsed_seconds"] for r in records) if records else 0.0,
        "groups": group_metrics,
        "qualitative_review": "30 amostras brutas estratificadas; spot-check qualitativo de exemplos representativos pelo agente; sem avaliador humano externo",
    }


def main() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    export_knowledge(RUN / "knowledge_base.json")
    started = time.perf_counter()
    train_metrics_path = RUN / "training_metrics_v2.json"
    if CHECKPOINT.is_file() and train_metrics_path.is_file():
        training = json.loads(train_metrics_path.read_text(encoding="utf-8"))
    else:
        training = train_planner(ROOT / "dataset/quests.txt", ROOT / "dataset/splits_manifest.json", CHECKPOINT, train_metrics_path, epochs=240)
    (RUN / "training_config.json").write_text(json.dumps({
        "architecture": "MLP autoral para classificação condicionada de intenção narrativa",
        "input_size": 20,
        "input_components": {"categorical_theme": 5, "categorical_mission_type": 5, "difficulty": 3, "semantic_features": 7},
        "hidden_layers": [48, 48], "activation": "Tanh", "output_intents": list(INTENT_LABELS),
        "parameter_count": training["parameters"], "loss": "cross_entropy", "optimizer": "AdamW",
        "learning_rate": 0.02, "weight_decay": 0.01, "epochs": training["epochs"], "seed": training["seed"],
        "batching": "full batch das 400 missões de treino por época", "labeling": "família da ação extraída do primeiro verbo de OBJETIVO por regras; rótulo fraco",
        "input_policy": training.get("input_policy"),
        "selection": "menor cross-entropy no split validation de 50 missões",
        "device": training.get("device"), "train_records": 400, "validation_records": 50,
        "training_semantic_feature_lexicon": {name: sorted(words) for name, words in TRAINING_FEATURE_LEXICON.items()},
        "test_records_used": 0, "source": "dataset/quests.txt + dataset/splits_manifest.json (somente registros train/validation)",
        "initial_run_train_duration_seconds": training.get("elapsed_seconds"),
        "initial_run_peak_cuda_bytes": training.get("cuda_peak_bytes"),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    model = load_planner(CHECKPOINT)
    engine = QuestForgeHybrid(model)
    quests = [x.strip() for x in (ROOT / "dataset/quests.txt").read_text(encoding="utf-8").split("\n\n") if x.strip()]
    manifest = json.loads((ROOT / "dataset/splits_manifest.json").read_text(encoding="utf-8"))
    val_rows = [row for row in manifest["records"] if row["split"] == "validation"]
    val_fields = [_record_fields(quests[row["index"]]) for row in val_rows]
    val_x = torch.stack([_features(fields) for fields in val_fields])
    val_y = torch.tensor([INTENT_LABELS.index(_target(fields.get("OBJETIVO", ""))) for fields in val_fields])
    with torch.inference_mode():
        neural_pred = model(val_x).argmax(-1)
        random_pred = engine.random_planner(val_x).argmax(-1)
        neural_acc = float((neural_pred == val_y).float().mean().item())
        random_acc = float((random_pred == val_y).float().mean().item())
        majority_acc = float(torch.bincount(val_y, minlength=len(INTENT_LABELS)).max().item() / len(val_y))
    requests = _requests()
    assert len(requests) == 96, len(requests)
    # 75 A x3 + 15 B x3 + 6 C x5 = 300 pedidos pareados; cada método recebe os mesmos prompts/seeds.
    expanded = []
    for group, req in requests:
        repeats = 5 if group == "C" else 3
        for repetition in range(repeats):
            seed = 12000 + len(expanded)
            expanded.append((group, MissionRequest(req.theme, req.mission_type, req.difficulty, req.description, req.universe, req.constraints, seed)))
    assert len(expanded) == 300, len(expanded)
    all_records = {}
    raw_path = RUN / "paired_generations.jsonl"
    with raw_path.open("w", encoding="utf-8", newline="\n") as stream:
        for mode in MODES:
            mode_rows = []
            for index, (group, req) in enumerate(expanded):
                tick = time.perf_counter()
                result = engine.generate_one(req, mode=mode)
                row = {"group": group, "request_index": index, "mode": mode, "request": req.__dict__, "elapsed_seconds": time.perf_counter() - tick, "result": result}
                mode_rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            all_records[mode] = mode_rows
    train = _training_bodies()
    evaluation = {mode: _metrics(rows, train) for mode, rows in all_records.items()}
    paired_intents = {}
    for baseline in ("random_weights", "uniform"):
        agreements = sum(a["result"]["plan"]["intent"] == b["result"]["plan"]["intent"] for a, b in zip(all_records["neural"], all_records[baseline]))
        paired_intents[baseline] = {"same_primary_intent": agreements, "different_primary_intent": len(expanded) - agreements}
    # Reprodução por seed em 12 pedidos representativos.
    reproducibility = all(engine.generate_one(req, mode="neural")["text"] == engine.generate_one(req, mode="neural")["text"] for _, req in expanded[::25])
    summary = {
        "run_id": "etapa_12_2026-11-27",
        "offline": True,
        "dataset_original_modified": False,
        "test_split_used": False,
        "old_checkpoints_modified": False,
        "training": training,
        "checkpoint": {"path": str(CHECKPOINT.relative_to(ROOT)), "size_bytes": CHECKPOINT.stat().st_size, "sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(), "model_eval_mode": not model.training, "loaded_successfully": True},
        "validation_classifier_baselines": {"neural_checkpoint_accuracy": neural_acc, "random_weights_accuracy": random_acc, "majority_class_accuracy": majority_acc, "metric": "accuracy de classe de intenção extraída por regra dos objetivos no split validation; mede predição de rótulo, não coerência textual"},
        "knowledge_counts": {"abstract_concepts": len(CONCEPTS), "relation_types": len(RELATIONS), "intent_schemas": len(INTENTS), "obstacle_frames": len(OBSTACLES), "reward_frames": len(REWARDS), "semantic_feature_axes": len(FEATURE_LEXICON)},
        "evaluation_design": {"groups": {"A": "75 combinações originais x 3 seeds", "B": "15 temas adicionais x 3 seeds", "C": "6 universos personalizados x 5 seeds"}, "requests_per_method": len(expanded), "methods": list(MODES), "total_generations": len(expanded) * len(MODES), "paired_prompts_and_seeds": True},
        "metrics_by_method": evaluation,
        "paired_neural_vs_baseline_intents": paired_intents,
        "reproducibility_12_sample_check": reproducibility,
        "elapsed_seconds_this_export_process": time.perf_counter() - started,
        "training_time_seconds": training.get("elapsed_seconds"),
        "memory": {"training_peak_cuda_bytes": training.get("cuda_peak_bytes"), "note": "O pico de VRAM do primeiro processo de treino não foi persistido; recuperá-lo exigiria novo treino. CPU RSS não capturado."},
    }
    (RUN / "summary_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (RUN / "training_history.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("epoch", "train_loss", "validation_loss", "validation_accuracy")); writer.writeheader(); writer.writerows(training["history"])
    # Revisão diversificada: 10 combinações A, 14 temas B e os 6 universos C.
    review = []
    neural_rows = all_records["neural"]
    for theme_index, theme in enumerate(["Fantasia", "Ficção Científica", "Medieval", "Futurista", "Contemporâneo"]):
        for offset, difficulty in ((0, "Fácil"), (2, "Difícil")):
            mission_type = ["Exploração", "Combate", "Investigação", "Sobrevivência", "Diplomacia e intriga social"][(theme_index + offset) % 5]
            review.append(next(row for row in neural_rows if row["group"] == "A" and row["request"]["theme"] == theme and row["request"]["mission_type"] == mission_type and row["request"]["difficulty"] == difficulty))
    for group, limit in (("B", 14), ("C", 6)):
        seen = set()
        for row in neural_rows:
            if row["group"] != group:
                continue
            signature = (row["request"]["theme"], row["request"]["mission_type"], row["request"]["description"])
            if signature in seen:
                continue
            seen.add(signature); review.append(row)
            if len(seen) >= limit:
                break
    (RUN / "qualitative_review_samples.jsonl").write_text("".join(json.dumps({"group": r["group"], "request": r["request"], "raw_text": r["result"]["text"], "plan": r["result"]["plan"]}, ensure_ascii=False) + "\n" for r in review), encoding="utf-8")
    try:
        import matplotlib.pyplot as plt
        history = training["history"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot([x["epoch"] for x in history], [x["train_loss"] for x in history], label="Treino")
        axes[0].plot([x["epoch"] for x in history], [x["validation_loss"] for x in history], label="Validação")
        axes[0].set(xlabel="Época", ylabel="Cross-entropy", title="Planejador neural"); axes[0].legend(); axes[0].grid(alpha=.2)
        names = list(MODES); vals = [evaluation[x]["structural_validity_rate"] * 100 for x in names]
        axes[1].bar(names, vals); axes[1].set(ylim=(0, 105), ylabel="Saídas estruturais válidas (%)", title="Comparação pareada")
        fig.tight_layout(); fig.savefig(RUN / "training_and_evaluation.png", dpi=150); plt.close(fig)
        summary["chart"] = "training_and_evaluation.png"
        (RUN / "summary_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except ImportError:
        summary["chart"] = None
        summary["chart_note"] = "Matplotlib não instalado; nenhum pacote foi instalado."
        (RUN / "summary_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"metrics_by_method": evaluation, "training": {k: v for k, v in training.items() if k != "history"}, "artifacts": str(RUN)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
