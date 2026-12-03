# Etapa 37 — MLflow Tracking

## Resultado

O MLflow Tracking foi implementado em ambiente local e isolado. O tracking clássico usa MLflow 3.18.0, banco SQLite em `mlflow_data/mlflow.db` e artefatos em `mlflow_data/artifacts/`. A interface está disponível em <http://127.0.0.1:5000> enquanto o servidor local estiver ativo.

O ambiente `.venv-mlflow` mantém MLflow e suas dependências separados do ambiente principal. Um arquivo `.pth` permite que esse ambiente reutilize a instalação PyTorch/CUDA já existente, sem reinstalá-la. A validação local encontrou Python 3.14.4, PyTorch 2.14.1+cu130 e CUDA disponível. Nenhum treinamento foi iniciado nesta etapa.

## Arquitetura e uso

- `backend/experiment_tracking.py` oferece um wrapper reutilizável para iniciar/encerrar execuções e registrar parâmetros, métricas escalares, curvas, JSON, texto e arquivos.
- O tracking é opt-in: permanece desabilitado por padrão. Os scripts integrados aceitam `--mlflow` e `--no-mlflow`; também aceitam `QUESTFORGE_MLFLOW_ENABLED=1`.
- `QUESTFORGE_MLFLOW_TRACKING_URI` pode apontar para a UI/servidor local. Sem essa variável, o cliente usa diretamente o SQLite local.
- `experiments/import_mlflow_history.py` importa relatórios e curvas existentes, com tags `imported_retrospectively=true`, hashes de origem e fingerprint para idempotência. O protocolo e a composição de dados são registrados por execução para não misturar avaliações incompatíveis.
- `experiments/mlflow_smoke.py` valida escrita, persistência, leitura e recuperação de artefato via servidor.

Integrações opt-in: `etapa30_neural_realizer.py`, `etapa31_finetune.py`, `etapa32_train.py`, `etapa32_eval.py`, `etapa36_fieldwise_train.py` e `etapa36_eval.py`. Nenhum peso, arquitetura ou checkpoint oficial foi alterado. Nenhum script de treinamento foi executado para validar o tracking.

## Experimentos importados

Foram registrados 18 runs retrospectivos, em 8 experimentos, todos com status concluído. O primeiro grupo é rotulado como Etapa 11.4/BPE pré-V4-A porque seus relatórios indicam arquitetura de 5,8 milhões de parâmetros; ele não é apresentado como o V4-A de 15,97 milhões de parâmetros.

| Experimento | Runs | Conteúdo |
|---|---:|---|
| Etapa 11.4 BPE pré-V4-A | 2 | Pré-treino e especialização disponíveis |
| Transformer V4-A original Etapas 19–21 | 3 | Pré-treino, instruções e missões, fases separadas |
| Etapa 30 avaliação neural | 1 | 96 tentativas; 0 aceitas pelo guard e 96 fallbacks simbólicos |
| Etapa 31 fine-tuning | 2 | Treino fieldwise e avaliação validation-8 separados |
| Etapa 32 plan-to-mission | 4 | Dois treinos e duas avaliações sintéticas held-out distintas |
| Etapa 33 candidato 1000 | 2 | Treino e protocolo paired validation-20 separados |
| Etapa 34 dataset2 | 2 | Treino e protocolo paired validation-20 separados |
| Etapa 36 recuperação V4-A | 2 | Treino consolidado e avaliação authored validation-32 separados |

Quando os caminhos locais indicados nos relatórios estavam disponíveis, o arquivo do checkpoint selecionado foi copiado como artefato do run, sem modificar o original; caminhos, SHA-256 e disponibilidade também constam nos parâmetros/manifestos. Foram anexados 13 arquivos de checkpoint, totalizando 1.178.852.711 bytes (aproximadamente 1,10 GiB). As curvas foram importadas quando a fonte continha histórico. Relatórios e saídas brutas disponíveis permanecem em `source_artifacts/`. Dados reservados que não foram usados nos protocolos anteriores não foram abertos nesta etapa.

Métricas históricas exemplificativas, diretamente dos relatórios: no pipeline V4-A original, a Etapa 19 registrou 20.000.388 tokens e melhor loss de validação 3,875327; Etapa 20, 2.000.679 tokens e 3,396220; Etapa 21, 600.391 tokens e 2,832240, com gate generativo não aprovado. Na Etapa 31, a loss fieldwise registrada foi de 4,365789 para 2,448843. Na Etapa 33, a avaliação registrada passou 18/20 schemas e 0/20 verificações de aderência ao plano; na Etapa 34, 20/20 schemas e 0/20 aderências. Etapa 36 registrou 32/32 schemas, 0/32 aceitações semânticas do candidato e 32/32 textos distintos. Esses protocolos não devem ser comparados como se fossem uma única avaliação pareada.

O importador é idempotente: reexecutado depois do registro, retornou 18 runs existentes e criou zero novos runs. Os dois runs da Etapa 36 podem ser comparados no mesmo experimento e têm seus protocolos identificados por tags.

## Evidências de funcionamento

- Smoke test real via `http://127.0.0.1:5000`: run `ea2ed3f123c141b7b01cb4372998a7ce` finalizado, métrica lida de volta como `1.0`, artefato de texto recuperado com conteúdo conferido.
- O smoke confirmou que o experimento Etapa 36 contém dois runs históricos para comparação.
- `GET /health` do servidor local respondeu HTTP 200.
- O importador foi executado novamente após o registro dos arquivos de checkpoint: 18 runs reconhecidos, zero duplicados.
- Ajuda CLI dos scripts integrados conferida; não foi executado treino nem avaliação de longa duração.

O servidor registra que execução de jobs do MLflow não é suportada no Windows; esta implementação usa Tracking clássico e não depende do recurso de jobs.

## Configuração e comandos (PowerShell)

Na raiz do projeto, prepare o ambiente opcional. Use o Python base que já contém o PyTorch/CUDA desejado:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/prepare_mlflow_env.ps1 -Python "C:\caminho\para\python.exe"
```

Importe/atualize o histórico e inicie a UI:

```powershell
.venv-mlflow\Scripts\python.exe experiments\import_mlflow_history.py
powershell -ExecutionPolicy Bypass -File scripts/start_mlflow.ps1
```

Abra <http://127.0.0.1:5000>. Para manter o servidor em primeiro plano, use `-Foreground` e interrompa com Ctrl+C. O script de inicialização é idempotente quando a instância local já está saudável.

Para habilitar tracking em uma execução futura, primeiro inicie o servidor e então:

```powershell
$env:QUESTFORGE_MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
.venv-mlflow\Scripts\python.exe experiments\etapa36_eval.py --help
.venv-mlflow\Scripts\python.exe experiments\etapa36_eval.py <argumentos-da-avaliacao> --mlflow
```

O comando real de avaliação requer seus argumentos obrigatórios, exibidos por `--help`; não foi iniciado nesta etapa. Para desligar o tracking numa chamada, use `--no-mlflow`. `requirements-mlflow.txt` contém somente a dependência opcional `mlflow==3.18.0`; a aplicação padrão não precisa instalar MLflow.

Para executar novamente o smoke test:

```powershell
.venv-mlflow\Scripts\python.exe experiments\mlflow_smoke.py
```

Os dados ficam em `mlflow_data/`, ignorado pelo Git. Para backup ou limpeza desse diretório, pare primeiro o servidor e preserve a cópia desejada do banco e dos artefatos.

## Limitações

- Os valores históricos são limitados ao que estava registrado nas fontes; campos ausentes não foram estimados. Runs importados são retrospectivos, não execuções originais do MLflow.
- Artefatos locais e SQLite não são um serviço remoto ou armazenamento compartilhado entre máquinas. Para transportar os experimentos, é necessário copiar banco e árvore de artefatos mantendo sua relação.
- A integração futura é opt-in e foi verificada por CLI, não por um novo treino. Hiperparâmetros/métricas completos dependem dos campos que cada pipeline emite.
- O ambiente Python principal não foi substituído e a API/Docker não foram validados como parte desta etapa.

## Referências de compatibilidade

- [MLflow 3.18.0 no PyPI](https://pypi.org/project/mlflow/3.18.0/)
- [MLflow Tracking Server](https://mlflow.org/docs/latest/tracking/server/)
- [Backend stores e artifact stores](https://mlflow.org/docs/latest/self-hosting/)
