# V5 - DVC e ambiente local

**Estado em 01/12/2026 | branch `v5-development`**

## Resultado

- DVC 3.67.1 instalado em `.venv-dvc`, com Python 3.14.4 e dependencias isoladas.
- Remote padrao `v5_local` em `../QuestForgeAI_DVC_Remote`, fora do repositorio e separado do backup V4.
- Fontes brutas preservadas em Bronze; Silver e Gold produzidos pelo pipeline descrito em [V5.2/V5.3](V5.2_V5.3_PIPELINE_DADOS.md).
- `dvc.yaml` possui estagios `silver` e `gold`; `dvc.lock` foi gerado por `dvc repro` real.
- Nenhum download, treinamento, alteracao de checkpoint, commit ou push Git foi feito.

## Pipeline DVC V5.2/V5.3

O estagio `silver` processa fontes rastreadas em `dataset/bronze`; `gold` prepara os conjuntos e relatorios de leakage. O teste final reportou 21 arquivos conferidos por SHA-256, zero divergencias, usando cache independente e remote local.

```powershell
.venv-dvc\Scripts\dvc.exe --cd . repro
.venv-dvc\Scripts\dvc.exe --cd . dag
.venv-dvc\Scripts\dvc.exe --cd . status
.venv-dvc\Scripts\dvc.exe --cd . push
.venv-dvc\Scripts\dvc.exe --cd . pull
.venv-dvc\Scripts\python.exe scripts\test_dvc_pipeline_pull.py
```

`dvc push` envia somente para o remote no disco local. Ao adicionar fontes, registre procedencia e licenca, regenere `dataset/bronze/MANIFEST.csv`, atualize o ponteiro com DVC e execute `dvc repro`; nunca edite `dvc.lock` manualmente. O site cache esta em `.dvc/site-cache` porque o cache de sistema do Windows nao era gravavel. O cache dos dados fica em `.dvc/cache`.

## Instalacao e ambiente

```powershell
powershell -ExecutionPolicy Bypass -File scripts\prepare_dvc_env.ps1 -Python "C:\Python314\python.exe"
powershell -ExecutionPolicy Bypass -File scripts\init_dvc_v5.ps1
.venv-dvc\Scripts\dvc.exe --version
.venv-dvc\Scripts\dvc.exe --cd . remote list
```

O DVC nao instala nem importa PyTorch/MLflow. O `.venv` antigo aponta para Python 3.15.2 indisponivel e foi preservado. O ambiente `.venv-mlflow` funciona com Python 3.14.4, MLflow 3.18.0, PyTorch 2.14.1+cu130, FastAPI e Uvicorn. A GTX 1650 foi detectada; nenhum desses componentes foi modificado nesta etapa.

Para iniciar a API usando o ambiente funcional:

```powershell
.venv-mlflow\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

`requirements.txt` fixa `torch==2.14.1+cpu`; nao o instale no ambiente CUDA. Separe dependencias da API antes de criar outro ambiente de aplicacao.

## Evidencias e limites

O teste de pull foi realizado em repositorio DVC temporario sem SCM e com cache independente, pois o sandbox nao permite ao pygit2 resolver o caminho de um repositorio Git temporario. Foram recuperados 21 arquivos; todos os SHA-256 coincidiram. `dvc status` informou que dados e pipelines estao atualizados e `dvc status -c` confirmou cache e remote sincronizados.

MLflow SQLite foi verificado em modo somente leitura: 10 experimentos, 21 runs totais, incluindo 18 runs retrospectivos. Os artefatos nao foram alterados. O endpoint `/health` do MLflow nao estava ativo durante a verificacao.

O remote DVC e local; nao houve publicacao externa. Consulte [o relatorio de dados](V5.2_V5.3_PIPELINE_DADOS.md) para licencas, contagens, particoes e avaliacao de leakage.
