"""Export standalone configs and plots from the recorded Etapa 11.4 runs."""
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ARTIFACTS = PROJECT_ROOT / "artifacts" / "etapa_11_4_2026-11-26"


def main():
    pre = json.loads((ARTIFACTS / "pretraining_summary.json").read_text(encoding="utf-8"))
    spe = json.loads((ARTIFACTS / "specialization_from_best_v3_summary.json").read_text(encoding="utf-8"))
    pre_coverage = json.loads((ARTIFACTS / "pretraining_sampling_coverage.json").read_text(encoding="utf-8"))
    spe_coverage = json.loads((ARTIFACTS / "specialization_sampling_coverage.json").read_text(encoding="utf-8"))
    (ARTIFACTS / "pretraining_config.json").write_text(json.dumps(pre["config"], ensure_ascii=False, indent=2), encoding="utf-8")
    (ARTIFACTS / "specialization_config.json").write_text(json.dumps(spe["config"], ensure_ascii=False, indent=2), encoding="utf-8")
    best_pre = min(pre["history"], key=lambda x: x["validation_loss"])
    best_spe = min(spe["history"], key=lambda x: x["validation_loss"])
    summary = {
        "run_id": "etapa_11_4_2026-11-26", "tokenizer": "questforge-byte-bpe-v1",
        "tokenizer_vocabulary": 4096,
        "pretraining": {"updates": pre["total_steps"], "nominal_targets": pre["total_steps"]*pre["config"]["batch_size"]*pre["config"]["block_size"],
                        "initial_train_loss": pre["history"][0]["train_loss"], "initial_validation_loss": pre["history"][0]["validation_loss"],
                        "final_train_loss": pre["history"][-1]["train_loss"], "final_validation_loss": pre["history"][-1]["validation_loss"],
                        "best_step": best_pre["step"], "best_validation_loss": best_pre["validation_loss"],
                        "unique_transition_coverage_percent": pre_coverage["unique_transition_coverage_percent"],
                        "documents_sampled_at_least_once": pre_coverage["documents_sampled_at_least_once"],
                        "checkpoint": f"checkpoints/etapa_11_4_2026-11-26/pretraining/questforge_pretraining_best_{best_pre['step']:06d}.pt",
                        "parameter_count": pre["parameter_count"], "peak_cuda_memory_bytes": pre["peak_cuda_memory_bytes"]},
        "specialization": {"updates": spe["total_steps"], "initial_mission_validation_loss": spe["history"][0]["validation_loss"],
                           "mission_validation_loss": best_spe["validation_loss"],
                           "best_step": best_spe["step"], "literature_validation_loss_before": spe["history"][0].get("literature_validation_loss"),
                           "literature_validation_loss_after": spe["history"][-1].get("literature_validation_loss"),
                           "all_training_missions_sampled": spe_coverage["mission_records_sampled_at_least_once"],
                           "narrative_transition_coverage_percent": spe_coverage["unique_narrative_transition_coverage_percent"],
                           "checkpoint": f"checkpoints/etapa_11_4_2026-11-26/specialization_from_best_v3/questforge_specialization_from_best_v3_best_{best_spe['step']:06d}.pt"},
        "training_time_seconds_across_resumed_runs": 2891.3377217,
        "final_specialization_time_seconds_across_resumed_runs": 237.4027,
        "final_lineage_compute_seconds_including_evaluation": 3128.7404217,
        "time_note": "Somatório dos tempos registrados nos processos que compõem os checkpoints finais. Inclui validações e salvamentos; exclui tokenização, benchmarks e avaliação generativa.",
        "test_split_used": False,
    }
    (ARTIFACTS / "training_metrics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib indisponível; nenhum gráfico foi gerado.")
        return summary
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot([r["step"] for r in pre["history"]], [r["train_loss"] for r in pre["history"]], label="Treino")
    axes[0].plot([r["step"] for r in pre["history"]], [r["validation_loss"] for r in pre["history"]], label="Validação por obra")
    axes[0].set(title="Pré-treinamento BPE", xlabel="Atualizações globais", ylabel="Cross-entropy")
    axes[0].grid(alpha=.25); axes[0].legend()
    axes[1].plot([r["step"] for r in spe["history"]], [r["validation_loss"] for r in spe["history"]], label="Validação de missões")
    axes[1].plot([r["step"] for r in spe["history"]], [r["literature_validation_loss"] for r in spe["history"]], label="Retenção literária")
    axes[1].set(title="Especialização", xlabel="Atualizações da especialização", ylabel="Cross-entropy")
    axes[1].grid(alpha=.25); axes[1].legend()
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "training_validation.png", dpi=150)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2))
