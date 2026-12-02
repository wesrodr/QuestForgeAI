# Experiments retained in the active tree

V4 training, dataset preparation, Aurora, and narrative evaluation scripts were moved to the sibling backup `../QuestForgeAI_Backup_V4/legacy_code/experiments/`. To restore a historical command, copy the needed script back to this directory and restore its declared data/checkpoints from the backup manifest. The two MLflow utilities remain here to preserve their established paths: `import_mlflow_history.py` and `mlflow_smoke.py`.
