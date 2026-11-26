"""Audit unique literature-token coverage for a saved pretraining checkpoint."""
import json
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.training.checkpoint import load_checkpoint
from backend.training.run_bpe_pipeline import get_literature_splits, get_quest_splits, get_tokenizer, BLOCK_SIZE, ARTIFACTS


def audit(checkpoint_path):
    state = load_checkpoint(checkpoint_path, map_location="cpu", restore_optimizer=False)
    docs = get_literature_splits(get_tokenizer())["train"]
    weights = torch.tensor([max(1, len(doc)-1) for doc in docs], dtype=torch.double)
    generator = torch.Generator(device="cpu").manual_seed(43)
    covered = [bytearray(len(doc)-1) for doc in docs]
    sampled_docs = [0] * len(docs)
    samples = 0
    # The first checkpoint at step 120 was made before sampler state was
    # included. Resuming it restarted the sampler from seed 43; later resumes
    # restored and continued that stream exactly. Thus the covered stream is
    # seed-43 draws [0, iteration-120), while the first 120 draws are a subset.
    replay_draws = max(0, state.iteration - 120)
    for _ in range(replay_draws):
        selected = torch.multinomial(weights, 4, replacement=True, generator=generator).tolist()
        for doc_index in selected:
            transitions = len(docs[doc_index])-1
            count = min(BLOCK_SIZE, transitions)
            start = int(torch.randint(0, max(1, transitions-count+1), (1,), generator=generator))
            covered[doc_index][start:start+count] = b"\x01" * count
            sampled_docs[doc_index] += 1
            samples += count
    saved = state.rng_state.get("generators", {}).get("data") if state.rng_state else None
    rng_match = isinstance(saved, torch.Tensor) and torch.equal(saved.cpu(), generator.get_state())
    unique = sum(sum(bits) for bits in covered)
    total = sum(len(bits) for bits in covered)
    report = {"checkpoint_iteration": state.iteration, "batch_size": 4, "block_size": BLOCK_SIZE,
              "nominal_processed_targets": state.iteration * 4 * BLOCK_SIZE,
              "replayed_sampler_stream_targets": samples,
              "duplicate_targets_due_to_missing_step120_sampler_state": 120 * 4 * BLOCK_SIZE,
              "training_transitions": total,
              "unique_training_transitions_sampled": unique,
              "unique_transition_coverage_percent": 100*unique/max(1,total),
              "sampler_rng_replay_draws": replay_draws,
              "documents": len(docs), "documents_sampled_at_least_once": sum(n>0 for n in sampled_docs),
              "documents_never_sampled": [i for i,n in enumerate(sampled_docs) if n==0],
              "rng_replay_matches_checkpoint": rng_match,
              "audit_note": "The step-120 checkpoint predates sampler RNG persistence. Resuming it restarted the seed-43 sampler; the first 120 draws are a subset of the restarted stream. Later saved RNG states match exactly. Coverage is an exact replay of the observed stream; no test or mission-validation text was read."}
    (ARTIFACTS / "pretraining_sampling_coverage.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def audit_specialization(checkpoint_path):
    state = load_checkpoint(checkpoint_path, map_location="cpu", restore_optimizer=False)
    tokenizer = get_tokenizer()
    docs = get_quest_splits(tokenizer)["train"]
    weights = torch.tensor([max(1, len(doc)-1) for doc in docs], dtype=torch.double)
    generator = torch.Generator(device="cpu").manual_seed(44)
    coverage = [bytearray(len(doc)-1) for doc in docs]
    sampled = [0] * len(docs)
    supervised = 0
    for _ in range(state.iteration):
        selected = torch.multinomial(weights, 4, replacement=True, generator=generator).tolist()
        for doc_index in selected:
            doc = docs[doc_index]
            transitions = len(doc)-1; count = min(BLOCK_SIZE, transitions)
            start = int(torch.randint(0, max(1, transitions-count+1), (1,), generator=generator))
            title_tag = doc.tolist().index(259)
            masked = max(0, min(count, title_tag-start+1))
            supervised += count-masked
            first_target = start + 1 + masked
            last_target = start + count
            if first_target <= last_target:
                coverage[doc_index][first_target-1:last_target] = b"\x01"*(last_target-first_target+1)
            sampled[doc_index] += 1
    saved = state.rng_state.get("generators", {}).get("data") if state.rng_state else None
    result = {"checkpoint_iteration": state.iteration, "training_missions": len(docs),
              "mission_records_sampled_at_least_once": sum(n>0 for n in sampled),
              "nominal_padded_target_slots": state.iteration*4*BLOCK_SIZE,
              "supervised_narrative_targets": supervised,
              "unique_supervised_narrative_targets": sum(sum(bits) for bits in coverage),
              "trainable_narrative_transitions": sum(len(bits) for bits in coverage),
              "unique_narrative_transition_coverage_percent": 100*sum(sum(bits) for bits in coverage)/max(1,sum(len(bits) for bits in coverage)),
              "rng_replay_matches_checkpoint": isinstance(saved, torch.Tensor) and torch.equal(saved.cpu(),generator.get_state()),
              "test_split_used": False,
              "note": "Replay da amostragem de treino; a loss dos tokens do prompt até [TITULO] é mascarada. O teste não é tokenizado."}
    (ARTIFACTS / "specialization_sampling_coverage.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    path = PROJECT_ROOT / "checkpoints" / "etapa_11_4_2026-11-26" / "pretraining" / "questforge_pretraining_step_010000.pt"
    report = {"pretraining": audit(path)}
    specialization_path = PROJECT_ROOT / "checkpoints" / "etapa_11_4_2026-11-26" / "specialization_from_best_v3" / "questforge_specialization_from_best_v3_step_002000.pt"
    report["specialization"] = audit_specialization(specialization_path)
    print(json.dumps(report, indent=2))
