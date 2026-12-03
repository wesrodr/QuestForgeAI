# Fine-tuning experimental V4-A

```json
{
  "updates": 40,
  "baseline_validation_loss": 3.439109407365322,
  "best_validation_loss": 3.1451030001044273,
  "best_checkpoint": "checkpoints\\etapa36\\pilot_v2\\best.pt",
  "elapsed_seconds": 12.920704999996815,
  "parent_checkpoint": "artifacts\\etapa_19_21_run_2026-11-29\\21_missions\\checkpoints\\21_missions_best_00001200.pt",
  "parent_checkpoint_sha256": "876cbd65191b7cdb473e090e4e98158c1033427925fdd9bc91c8f3568970846e",
  "parent_checkpoint_unchanged": true,
  "tokenizer_sha256": "70c1b9c2c6cc73205498b1e0479f963a23ec6bbebc227a329d4a0b1b7da8ae72",
  "source_filter": "etapa36_project_authored",
  "train_examples": 274,
  "validation_examples": 32,
  "train_supervised_tokens": 26069,
  "batch_size": 1,
  "gradient_accumulation": 4,
  "device": "NVIDIA GeForce GTX 1650",
  "peak_cuda_memory_bytes": 403720704,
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
  "caveat": "single short candidate-dataset pilot; validation loss is not evidence of narrative quality or production readiness",
  "progress": [
    {
      "step": 10,
      "train_loss": 2.878901183605194,
      "validation_loss": 3.189632885158062,
      "learning_rate": 3e-05,
      "grad_norm": 3.4986331462860107,
      "grad_scaler_overflow": false,
      "supervised_tokens": 449,
      "elapsed_seconds": 3.31028440000955
    },
    {
      "step": 20,
      "train_loss": 1.997563511133194,
      "validation_loss": 3.162948951125145,
      "learning_rate": 3e-05,
      "grad_norm": 3.7434921264648438,
      "grad_scaler_overflow": false,
      "supervised_tokens": 326,
      "elapsed_seconds": 6.476700600003824
    },
    {
      "step": 30,
      "train_loss": 2.740765631198883,
      "validation_loss": 3.1451030001044273,
      "learning_rate": 3e-05,
      "grad_norm": 3.873126268386841,
      "grad_scaler_overflow": false,
      "supervised_tokens": 381,
      "elapsed_seconds": 9.691871699993499
    },
    {
      "step": 40,
      "train_loss": 1.9114172160625458,
      "validation_loss": 3.147437244653702,
      "learning_rate": 3e-05,
      "grad_norm": 3.782458543777466,
      "grad_scaler_overflow": false,
      "supervised_tokens": 351,
      "elapsed_seconds": 12.920560300000943
    }
  ]
}
```
