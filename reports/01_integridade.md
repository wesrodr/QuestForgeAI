# Fase 1 — Integridade Transformer V4-A

- Data: 2026-11-30
- T1–T7: **PASS**
- Tempo total: 9.61s

## T1–T7 — testes focados

- **PASS** `test_T1_causal_perturbation`
- **PASS** `test_T2_xy_shift_from_conditioned_batch`
- **PASS** `test_T3_mission_loss_mask_includes_title_tag_and_fim`
- **PASS** `test_T4_padding_invariance_and_batched_last_valid_logit`
- **PASS** `test_T5_memorize_eight_examples_300_steps_and_greedy_reproduce`
- **PASS** `test_T6_reference_and_generated_log_probability_are_finite`
- **PASS** `test_T7_optimizer_covers_and_updates_every_trainable_parameter`

Evidência numérica:

```json
{
  "T1": {
    "max_absolute_logit_delta": 0.0,
    "tolerance": 1e-05
  },
  "T2": {
    "x": [
      [
        80,
        65,
        66
      ]
    ],
    "y": [
      [
        65,
        66,
        67
      ]
    ],
    "target_shift_exact": true
  },
  "T3": {
    "supervised_tokens": 80,
    "decoded_prefix": "[TITULO] Rota antiga\n[CO",
    "decoded_suffix": "COMPENSA] Um mapa.\n[FIM]",
    "starts_with_titulo": true,
    "ends_with_fim": true,
    "fim_id": 264
  },
  "T4": {
    "max_valid_logit_delta_left_right": 1.564621925354004e-07,
    "batch_matches_independent_greedy": true,
    "sequences": 2
  },
  "T5": {
    "examples": 8,
    "steps": 300,
    "final_loss": 0.00560485664755106,
    "greedy_exact_reproductions": 8,
    "greedy_total": 8
  },
  "T6": {
    "reference_log_probability": -22.335927963256836,
    "generated_log_probability": -234.5802764892578,
    "generated_minus_reference": -212.24434852600098,
    "reference_more_likely": true,
    "both_finite": true,
    "generated_text": "/qq�������������"
  },
  "T7": {
    "trainable_parameters": 133,
    "optimizer_parameters": 133,
    "parameters_without_gradients": 0,
    "parameters_unchanged": 0,
    "grad_scaler": "not_applicable_fp32_production_training",
    "device": "cuda",
    "architecture_parameters": 15970048
  }
}
```

## T8

```json
{
  "status": "PARTIAL_HOLDOUT_PRESERVED",
  "train_validation_exact_8gram_overlap": 56,
  "train_validation_plan_signature_overlap": 0,
  "train_validation_normalized_hash_overlap": 0,
  "train_validation_family_overlap": 0,
  "train_records": 400,
  "validation_records": 50,
  "reserved_test_records": 50,
  "test_text_opened": false,
  "note": "Test split remains untouched until final evaluation; 8-gram/signature comparisons against test are deferred."
}
```

## T9

```json
{
  "status": "PASS",
  "round_trip_exact": true,
  "normalization": "none; exact UTF-8 byte fallback",
  "nfc_and_nfd_encode_equal": false,
  "nfc_ids": [
    315
  ],
  "nfd_ids": [
    101,
    204,
    129
  ],
  "accented_character_ids": {
    "á": [
      311
    ],
    "é": [
      315
    ],
    "í": [
      340
    ],
    "ó": [
      375
    ],
    "ú": [
      475
    ],
    "ã": [
      286
    ],
    "õ": [
      506
    ],
    "ç": [
      304
    ]
  },
  "unknown_token": false,
  "local_train_corpus_files": [
    "dataset\\processed\\v4\\etapa_17_5_pilot_2026-11-29_20261129_124738\\corpora\\wikipedia_pt\\train.jsonl",
    "dataset\\processed\\v4\\etapa_17_5_pilot_2026-11-29_20261129_124738\\corpora\\historinhas\\train.jsonl"
  ],
  "distinct_words_frequency_ge_3": 2000,
  "vocab_words_evaluated": 2000,
  "chars_per_token_mean": 2.4252895752895753,
  "tokens_per_word_mean": 2.59,
  "tokens_per_word_max": 6
}
```

## T10

```json
{
  "status": "PASS",
  "records": 450,
  "histogram_tokens": {
    "0-127": 335,
    "128-255": 115,
    "256-512": 0,
    ">512": 0
  },
  "min_tokens": 83,
  "median_tokens": 112,
  "max_tokens": 201,
  "missing_fim": 0,
  "over_context": 0,
  "test_text_opened": false
}
```

## T11

```json
{
  "pretraining": {
    "status": "PASS",
    "loss": 5.614464598663093,
    "tokens": 5160,
    "documents": 50,
    "elapsed_seconds": 0.24016330001177266,
    "checkpoint": "artifacts\\etapa_19_21_run_2026-11-29\\19_pretraining\\checkpoints\\19_pretraining_best_00011126.pt",
    "checkpoint_best_validation_loss": 3.8753271411044925
  },
  "instruction": {
    "status": "PASS",
    "loss": 5.774821909823159,
    "tokens": 5160,
    "documents": 50,
    "elapsed_seconds": 0.2269154000096023,
    "checkpoint": "artifacts\\etapa_19_21_run_2026-11-29\\20_instruction\\checkpoints\\20_instruction_best_00002800.pt",
    "checkpoint_best_validation_loss": 3.396220327796782
  },
  "specialization": {
    "status": "PASS",
    "loss": 3.4431373063908066,
    "tokens": 5160,
    "documents": 50,
    "elapsed_seconds": 0.22829930001171306,
    "checkpoint": "artifacts\\etapa_19_21_run_2026-11-29\\21_missions\\checkpoints\\21_missions_best_00001200.pt",
    "checkpoint_best_validation_loss": 2.8322405314228574
  }
}
```

## T12

```json
{
  "status": "PASS",
  "p_argmax_temperature_0_2": 0.993261992931366,
  "p_argmax_temperature_2_0": 0.3961385190486908,
  "top_p_0_8_observed_ids": [
    0,
    1
  ],
  "top_k_2_observed_ids": [
    0,
    1
  ],
  "repetition_penalty_2_top1_after_penalty": 1,
  "repetition_sign_check": {
    "positive_logit_4_to": 2.0,
    "negative_logit_minus5_to": -10.0,
    "positive_probability_decreased": true,
    "negative_probability_decreased": true
  },
  "kv_cache": "NOT_PRESENT; cache/full-pass comparison not applicable"
}
```
