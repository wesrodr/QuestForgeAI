# Ingestão isolada do candidato de 1.000 missões

Os registros foram divididos por prefixo do título para separar famílias de template. O teste candidato permanece fora do treinador; os 50 testes autorais do projeto também não foram abertos.

```json
{
  "source": "dataset\\dataset_candidato_1000_missoes.txt",
  "source_sha256": "72b20ee485c576b8b3ef8a1c90127e4abc51fb766f0350acf1a18aebd64be7c3",
  "seed": 330032,
  "records_in_source": 1000,
  "valid_format_records": 1000,
  "counts_by_split": {
    "train": 800,
    "validation": 100,
    "test": 100
  },
  "families_by_split": {
    "train": [
      "caminho",
      "chave",
      "limite",
      "pacto",
      "rastro",
      "sinal",
      "vigília",
      "voz"
    ],
    "validation": [
      "ecos"
    ],
    "test": [
      "travessia"
    ]
  },
  "agreements_flagged_by_existing_heuristic": 228,
  "counts_by_source_and_split": {
    "train": {
      "candidato_1000": 800
    },
    "validation": {
      "candidato_1000": 100
    },
    "test": {
      "candidato_1000": 100
    }
  },
  "overlap": {
    "train_validation": {
      "plan_signatures": 0,
      "template_families": 0
    },
    "train_test": {
      "plan_signatures": 0,
      "template_families": 0
    },
    "validation_test": {
      "plan_signatures": 0,
      "template_families": 0
    }
  },
  "rejected": {},
  "reserved_candidate_test_opened": false,
  "training_uses_only_train_jsonl": true,
  "validation_is_candidate_generated_data_not_human_reference": true,
  "never_opens_authored_project_test": true,
  "output_dir": "artifacts\\etapa33\\candidate_1000_pairs",
  "warning": "The existing agreement heuristic is not a full grammar grader; flagged records are retained and reported. Human review is still needed."
}
```
