# Etapa 33 ? Fine-tuning candidato de 1.000 miss?es

Treino experimental isolado. O teste reservado do candidato e o teste autoral do projeto n?o foram usados. A queda da loss de valida??o n?o implica qualidade narrativa.

```json
{
  "updates": 300,
  "baseline_validation_loss": 4.1788893866539,
  "best_validation_loss": 1.9409758591651916,
  "best_checkpoint": "checkpoints\\etapa33\\candidate_1000_run\\best.pt",
  "elapsed_seconds": 135.73776160000125,
  "parent_checkpoint": "artifacts\\etapa_19_21_run_2026-11-29\\21_missions\\checkpoints\\21_missions_best_00001200.pt",
  "parent_checkpoint_sha256": "876cbd65191b7cdb473e090e4e98158c1033427925fdd9bc91c8f3568970846e",
  "parent_checkpoint_unchanged": true,
  "tokenizer_sha256": "70c1b9c2c6cc73205498b1e0479f963a23ec6bbebc227a329d4a0b1b7da8ae72",
  "source_filter": "candidato_1000",
  "train_examples": 800,
  "validation_examples": 100,
  "train_supervised_tokens": 176842,
  "batch_size": 1,
  "gradient_accumulation": 4,
  "device": "NVIDIA GeForce GTX 1650",
  "peak_cuda_memory_bytes": 445710848,
  "optimizer": "AdamW",
  "betas": [
    0.9,
    0.95
  ],
  "weight_decay_matrix": 0.05,
  "weight_decay_other": 0.0,
  "learning_rate": 3e-05,
  "gradient_clip": 1.0,
  "autocast": "FP16 with GradScaler",
  "caveat": "Single short fine-tuning pilot on the isolated candidate dataset; validation loss is not evidence of narrative quality or production readiness.",
  "progress": [
    {
      "step": 50,
      "train_loss": 2.8624460101127625,
      "validation_loss": 2.7808820724487306,
      "learning_rate": 3e-05,
      "grad_norm": 2.1884095668792725,
      "grad_scaler_overflow": false,
      "supervised_tokens": 881,
      "elapsed_seconds": 22.778188099968247
    },
    {
      "step": 100,
      "train_loss": 2.4404234886169434,
      "validation_loss": 2.4225556302070617,
      "learning_rate": 3e-05,
      "grad_norm": 2.0420968532562256,
      "grad_scaler_overflow": false,
      "supervised_tokens": 865,
      "elapsed_seconds": 45.23012339998968
    },
    {
      "step": 150,
      "train_loss": 2.0117413997650146,
      "validation_loss": 2.2209392786026,
      "learning_rate": 3e-05,
      "grad_norm": 2.02331280708313,
      "grad_scaler_overflow": false,
      "supervised_tokens": 875,
      "elapsed_seconds": 67.94929369998863
    },
    {
      "step": 200,
      "train_loss": 1.8337584733963013,
      "validation_loss": 2.0950940811634062,
      "learning_rate": 3e-05,
      "grad_norm": 1.8336254358291626,
      "grad_scaler_overflow": false,
      "supervised_tokens": 870,
      "elapsed_seconds": 90.51812769996468
    },
    {
      "step": 250,
      "train_loss": 1.6895901262760162,
      "validation_loss": 2.0145707643032074,
      "learning_rate": 3e-05,
      "grad_norm": 2.089979410171509,
      "grad_scaler_overflow": false,
      "supervised_tokens": 888,
      "elapsed_seconds": 113.04874119994929
    },
    {
      "step": 300,
      "train_loss": 1.5471340417861938,
      "validation_loss": 1.9409758591651916,
      "learning_rate": 3e-05,
      "grad_norm": 1.929641604423523,
      "grad_scaler_overflow": false,
      "supervised_tokens": 881,
      "elapsed_seconds": 135.64214279997395
    }
  ]
}
```
