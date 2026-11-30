# Etapa 33 — Avaliação pareada do candidato

Avaliação exploratória na validação gerada do candidato; teste candidato e teste autoral do projeto permaneceram fechados. O guard de âncoras é heurístico, não substitui avaliação humana.

```json
{
  "n": 20,
  "paired_seed_base": 330033,
  "decode": {
    "temperature": 0.7,
    "top_k": 40,
    "top_p": 0.9,
    "repetition": 1.08
  },
  "source": "candidate validation split only; candidate test split and project authored test were not opened",
  "base_checkpoint_sha256": "876cbd65191b7cdb473e090e4e98158c1033427925fdd9bc91c8f3568970846e",
  "candidate_checkpoint_sha256": "12cdad5060120e551d1d13e34911730fca7ac2fef8a6a97e0764782116869604",
  "tokenizer_sha256": "70c1b9c2c6cc73205498b1e0479f963a23ec6bbebc227a329d4a0b1b7da8ae72",
  "elapsed_seconds": 146.0963572000037,
  "summaries": {
    "official_parent": {
      "n": 20,
      "schema_valid": 0,
      "accepted_after_plan_anchor_guard": 0,
      "exact_distinct_fields": 3,
      "exact_repeats": 17,
      "mean_latency_seconds": 3.20474633500271,
      "fallbacks": 0,
      "source_counts": {
        "transformer": 20
      }
    },
    "candidate": {
      "n": 20,
      "schema_valid": 18,
      "accepted_after_plan_anchor_guard": 0,
      "exact_distinct_fields": 20,
      "exact_repeats": 0,
      "mean_latency_seconds": 4.063387944994611,
      "fallbacks": 0,
      "source_counts": {
        "transformer": 20
      }
    }
  }
}
```

Amostras cruas e seeds: `reports/etapa33_avaliacao.json`.
