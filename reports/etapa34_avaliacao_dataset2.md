# Avaliação pareada do candidato — etapa34_avaliacao_dataset2

Avaliação exploratória na validação do candidato; o teste candidato e o teste autoral do projeto permaneceram fechados. O guard de âncoras é heurístico e não substitui avaliação humana.

```json
{
  "n": 20,
  "paired_seed_base": 340035,
  "decode": {
    "temperature": 0.7,
    "top_k": 40,
    "top_p": 0.9,
    "repetition": 1.08
  },
  "validation_source": "artifacts\\etapa34\\dataset2_pairs_balanced\\validation.jsonl",
  "candidate_test_split_and_project_authored_test_opened": false,
  "base_checkpoint_sha256": "876cbd65191b7cdb473e090e4e98158c1033427925fdd9bc91c8f3568970846e",
  "candidate_checkpoint_sha256": "dd29789fd63cd13410db69eabbf3c7bdbf290a4ecd1fdd1b40c977d80d9fada0",
  "tokenizer_sha256": "70c1b9c2c6cc73205498b1e0479f963a23ec6bbebc227a329d4a0b1b7da8ae72",
  "elapsed_seconds": 106.15300440002466,
  "summaries": {
    "official_parent": {
      "n": 20,
      "schema_valid": 0,
      "accepted_after_plan_anchor_guard": 0,
      "exact_distinct_fields": 8,
      "exact_repeats": 12,
      "mean_latency_seconds": 2.7737721149984282,
      "fallbacks": 0,
      "source_counts": {
        "transformer": 20
      }
    },
    "candidate": {
      "n": 20,
      "schema_valid": 20,
      "accepted_after_plan_anchor_guard": 0,
      "exact_distinct_fields": 20,
      "exact_repeats": 0,
      "mean_latency_seconds": 2.496649244998116,
      "fallbacks": 0,
      "source_counts": {
        "transformer": 20
      }
    }
  }
}
```

Amostras cruas e seeds: `reports/{a.report_stem}.json`.
