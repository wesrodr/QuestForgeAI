# Fase 3 ? Fine-tuning controlado

Dois runs isolados em novos caminhos de checkpoint. O primeiro fez 300 atualiza??es sobre o corpus combinado; o segundo fez 200 atualiza??es sobre as 400 miss?es autorais de treino, iniciado a partir do primeiro candidato. Checkpoints pais preservados. A queda de loss foi medida em valida??o, mas n?o implica qualidade de gera??o.

```json
{
  "phase": "Etapa 32 ? Fase 3",
  "volume_run": {
    "updates": 300,
    "baseline_validation_loss": 3.7413681764155626,
    "best_validation_loss": 2.0318465982563794,
    "best_checkpoint": "checkpoints\\etapa32\\plan2mission_pilot_2026-11-30\\best.pt",
    "elapsed_seconds": 133.1996591000061,
    "parent_checkpoint_sha256": "876cbd65191b7cdb473e090e4e98158c1033427925fdd9bc91c8f3568970846e",
    "parent_checkpoint_unchanged": true,
    "tokenizer_sha256": "70c1b9c2c6cc73205498b1e0479f963a23ec6bbebc227a329d4a0b1b7da8ae72",
    "train_examples": 4954,
    "validation_examples": 526,
    "train_supervised_tokens": 1122677,
    "batch_size": 1,
    "gradient_accumulation": 4,
    "device": "NVIDIA GeForce GTX 1650",
    "peak_cuda_memory_bytes": 502592512,
    "optimizer": "AdamW",
    "betas": [
      0.9,
      0.95
    ],
    "weight_decay": 0.05,
    "gradient_clip": 1.0,
    "autocast": "FP16 with GradScaler",
    "caveat": "single short pilot; synthetic engine-generated pairs dominate; not evidence for production promotion",
    "progress": [
      {
        "step": 50,
        "train_loss": 2.9166864454746246,
        "validation_loss": 2.533015752211213,
        "learning_rate": 0.0001,
        "grad_norm": 3.4850480556488037,
        "grad_scaler_overflow": false,
        "supervised_tokens": 618,
        "elapsed_seconds": 21.973665400000755
      },
      {
        "step": 100,
        "train_loss": 2.1027624160051346,
        "validation_loss": 2.3077708296477795,
        "learning_rate": 0.0001,
        "grad_norm": 2.6298601627349854,
        "grad_scaler_overflow": false,
        "supervised_tokens": 925,
        "elapsed_seconds": 44.00634419999551
      },
      {
        "step": 150,
        "train_loss": 1.1352056562900543,
        "validation_loss": 2.1921492028050125,
        "learning_rate": 0.0001,
        "grad_norm": 1.7957022190093994,
        "grad_scaler_overflow": false,
        "supervised_tokens": 999,
        "elapsed_seconds": 66.93587069999194
      },
      {
        "step": 200,
        "train_loss": 1.689373455941677,
        "validation_loss": 2.115677921101451,
        "learning_rate": 0.0001,
        "grad_norm": 2.688938856124878,
        "grad_scaler_overflow": false,
        "supervised_tokens": 805,
        "elapsed_seconds": 89.26259190001292
      },
      {
        "step": 250,
        "train_loss": 0.6883833631873131,
        "validation_loss": 2.064062860328704,
        "learning_rate": 0.0001,
        "grad_norm": 1.5888339281082153,
        "grad_scaler_overflow": false,
        "supervised_tokens": 908,
        "elapsed_seconds": 110.87218690000009
      },
      {
        "step": 300,
        "train_loss": 2.429613698273897,
        "validation_loss": 2.0318465982563794,
        "learning_rate": 0.0001,
        "grad_norm": 2.771298408508301,
        "grad_scaler_overflow": false,
        "supervised_tokens": 765,
        "elapsed_seconds": 133.10993649999727
      }
    ]
  },
  "authored_polish_run": {
    "updates": 200,
    "baseline_validation_loss": 3.885239324569702,
    "best_validation_loss": 3.414365291595459,
    "best_checkpoint": "checkpoints\\etapa32\\authored_polish_2026-11-30\\best.pt",
    "elapsed_seconds": 57.291298599971924,
    "parent_checkpoint": "checkpoints\\etapa32\\plan2mission_pilot_2026-11-30\\best.pt",
    "parent_checkpoint_sha256": "053b2c1d0f7de5c9577e654c4c3581d53176845a2ab94046ff6e11bdff38799d",
    "parent_checkpoint_unchanged": true,
    "tokenizer_sha256": "70c1b9c2c6cc73205498b1e0479f963a23ec6bbebc227a329d4a0b1b7da8ae72",
    "source_filter": "autoral",
    "train_examples": 400,
    "validation_examples": 50,
    "train_supervised_tokens": 39255,
    "batch_size": 1,
    "gradient_accumulation": 4,
    "device": "NVIDIA GeForce GTX 1650",
    "peak_cuda_memory_bytes": 410600960,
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
    "caveat": "single short pilot; synthetic engine-generated pairs dominate; not evidence for production promotion",
    "progress": [
      {
        "step": 50,
        "train_loss": 2.7559719383716583,
        "validation_loss": 3.581094903945923,
        "learning_rate": 3e-05,
        "grad_norm": 3.431499481201172,
        "grad_scaler_overflow": false,
        "supervised_tokens": 417,
        "elapsed_seconds": 14.398940699989907
      },
      {
        "step": 100,
        "train_loss": 2.7442888021469116,
        "validation_loss": 3.501412434577942,
        "learning_rate": 3e-05,
        "grad_norm": 3.4761910438537598,
        "grad_scaler_overflow": false,
        "supervised_tokens": 381,
        "elapsed_seconds": 28.6871356999618
      },
      {
        "step": 150,
        "train_loss": 2.451987534761429,
        "validation_loss": 3.4486579370498656,
        "learning_rate": 3e-05,
        "grad_norm": 3.403435707092285,
        "grad_scaler_overflow": false,
        "supervised_tokens": 363,
        "elapsed_seconds": 42.97457999998005
      },
      {
        "step": 200,
        "train_loss": 2.723357915878296,
        "validation_loss": 3.414365291595459,
        "learning_rate": 3e-05,
        "grad_norm": 3.4437623023986816,
        "grad_scaler_overflow": false,
        "supervised_tokens": 397,
        "elapsed_seconds": 57.1934551000013
      }
    ]
  },
  "parent_checkpoints_unchanged": true,
  "official_base_checkpoint_unchanged": true,
  "new_training": true,
  "backward_only_finetuning": false,
  "note": "Pilotos curtos; volume run viu 400 autorais, 4.059 sint?ticas pr?prias e 495 senten?as de replay no treino; polish viu apenas 400 autorais. Perda menor n?o foi tratada como prova de qualidade narrativa."
}
```
