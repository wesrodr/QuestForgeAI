# Fine-tuning experimental V4-A

```json
{
  "updates": 40,
  "baseline_validation_loss": 3.4958517904634827,
  "best_validation_loss": 3.1870403819613986,
  "best_checkpoint": "checkpoints\\etapa36\\pilot_v1\\best.pt",
  "elapsed_seconds": 12.976348099997267,
  "parent_checkpoint": "artifacts\\etapa_19_21_run_2026-11-29\\21_missions\\checkpoints\\21_missions_best_00001200.pt",
  "parent_checkpoint_sha256": "876cbd65191b7cdb473e090e4e98158c1033427925fdd9bc91c8f3568970846e",
  "parent_checkpoint_unchanged": true,
  "tokenizer_sha256": "70c1b9c2c6cc73205498b1e0479f963a23ec6bbebc227a329d4a0b1b7da8ae72",
  "source_filter": "etapa36_project_authored",
  "train_examples": 278,
  "validation_examples": 27,
  "train_supervised_tokens": 26344,
  "batch_size": 1,
  "gradient_accumulation": 4,
  "device": "NVIDIA GeForce GTX 1650",
  "peak_cuda_memory_bytes": 396956160,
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
      "train_loss": 2.7470316290855408,
      "validation_loss": 3.244346371403447,
      "learning_rate": 3e-05,
      "grad_norm": 4.328523635864258,
      "grad_scaler_overflow": false,
      "supervised_tokens": 455,
      "elapsed_seconds": 3.3452178000006825
    },
    {
      "step": 20,
      "train_loss": 2.5174131989479065,
      "validation_loss": 3.2127502582691334,
      "learning_rate": 3e-05,
      "grad_norm": 3.8940889835357666,
      "grad_scaler_overflow": false,
      "supervised_tokens": 420,
      "elapsed_seconds": 6.606359700032044
    },
    {
      "step": 30,
      "train_loss": 2.34577077627182,
      "validation_loss": 3.19179692974797,
      "learning_rate": 3e-05,
      "grad_norm": 3.9338736534118652,
      "grad_scaler_overflow": false,
      "supervised_tokens": 392,
      "elapsed_seconds": 9.794954799988773
    },
    {
      "step": 40,
      "train_loss": 1.8511671423912048,
      "validation_loss": 3.1870403819613986,
      "learning_rate": 3e-05,
      "grad_norm": 3.3175528049468994,
      "grad_scaler_overflow": false,
      "supervised_tokens": 344,
      "elapsed_seconds": 12.887180500023533
    }
  ]
}
```
