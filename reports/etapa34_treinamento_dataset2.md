# Fine-tuning experimental V4-A

```json
{
  "updates": 300,
  "baseline_validation_loss": 4.31463151772817,
  "best_validation_loss": 3.3093772411346434,
  "best_checkpoint": "checkpoints\\etapa34\\dataset2_run\\best.pt",
  "elapsed_seconds": 115.93106139998417,
  "parent_checkpoint": "artifacts\\etapa_19_21_run_2026-11-29\\21_missions\\checkpoints\\21_missions_best_00001200.pt",
  "parent_checkpoint_sha256": "876cbd65191b7cdb473e090e4e98158c1033427925fdd9bc91c8f3568970846e",
  "parent_checkpoint_unchanged": true,
  "tokenizer_sha256": "70c1b9c2c6cc73205498b1e0479f963a23ec6bbebc227a329d4a0b1b7da8ae72",
  "source_filter": "dataset2",
  "train_examples": 238,
  "validation_examples": 30,
  "train_supervised_tokens": 41431,
  "batch_size": 1,
  "gradient_accumulation": 4,
  "device": "NVIDIA GeForce GTX 1650",
  "peak_cuda_memory_bytes": 430488576,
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
      "step": 50,
      "train_loss": 3.9560803174972534,
      "validation_loss": 3.7360668818155927,
      "learning_rate": 3e-05,
      "grad_norm": 2.6603574752807617,
      "grad_scaler_overflow": false,
      "supervised_tokens": 687,
      "elapsed_seconds": 19.12700479995692
    },
    {
      "step": 100,
      "train_loss": 3.5331156253814697,
      "validation_loss": 3.578841972351074,
      "learning_rate": 3e-05,
      "grad_norm": 2.6149682998657227,
      "grad_scaler_overflow": false,
      "supervised_tokens": 653,
      "elapsed_seconds": 38.80262099998072
    },
    {
      "step": 150,
      "train_loss": 3.342712640762329,
      "validation_loss": 3.4847637097040813,
      "learning_rate": 3e-05,
      "grad_norm": 2.4713621139526367,
      "grad_scaler_overflow": false,
      "supervised_tokens": 749,
      "elapsed_seconds": 58.241316100000404
    },
    {
      "step": 200,
      "train_loss": 3.274588465690613,
      "validation_loss": 3.406843892733256,
      "learning_rate": 3e-05,
      "grad_norm": 2.634941816329956,
      "grad_scaler_overflow": false,
      "supervised_tokens": 652,
      "elapsed_seconds": 77.65392449998762
    },
    {
      "step": 250,
      "train_loss": 3.2092708349227905,
      "validation_loss": 3.3520187934239707,
      "learning_rate": 3e-05,
      "grad_norm": 2.752925157546997,
      "grad_scaler_overflow": false,
      "supervised_tokens": 615,
      "elapsed_seconds": 96.53657209995436
    },
    {
      "step": 300,
      "train_loss": 2.849502980709076,
      "validation_loss": 3.3093772411346434,
      "learning_rate": 3e-05,
      "grad_norm": 2.4098565578460693,
      "grad_scaler_overflow": false,
      "supervised_tokens": 718,
      "elapsed_seconds": 115.8470484999707
    }
  ]
}
```
