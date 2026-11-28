# Etapa 13 — Docker para inferência

## Configuração e correção

A imagem executa `backend.hybrid.cli` em Linux/CPU, sem Flask, frontend, corpus, datasets, APIs ou modelos externos. Usa `python:3.12.12-slim-bookworm`, PyTorch `2.14.1+cpu`, NumPy `2.2.6`, usuário UID/GID 10001, filesystem somente leitura e `network_mode: none`, sem portas publicadas. A wheel CPU do PyTorch 2.14.1 e as wheels Linux para Python 3.12 do NumPy 2.2.6 estão disponíveis nos índices oficiais ([PyTorch](https://pytorch.org/get-started/previous-versions/), [NumPy](https://pypi.org/project/numpy/2.2.6/)).

O primeiro container falhava porque o Dockerfile copiava somente `backend/hybrid/`, mas `backend/hybrid/validation.py` importa `backend.generation.validation`. Importar esse submódulo também executa `backend/generation/__init__.py`, que importa `generation.generator`; sua cadeia importa `training.checkpoint`, `training.config`, `training.tokenizer` e `backend.model` (cujo `__init__.py` carrega seus módulos de modelo). O Dockerfile passou a copiar os arquivos exatos dessa cadeia, além do pacote híbrido e da base de conhecimento. Não copia datasets, corpora ou outros scripts de treinamento.

O aviso de NumPy era da wheel PyTorch, que foi instalada sem NumPy. O código do gerador não importa NumPy diretamente, mas sua ausência emitia o aviso na inicialização de Torch. `numpy==2.2.6` foi fixado por compatibilidade com Python 3.12/Linux. O `requirements.txt` fixa `torch==2.14.1+cpu` e NumPy e usa PyPI mais o índice oficial CPU do PyTorch.

## Checkpoint

`checkpoints/hybrid/narrative_planner_best_v2.pt`: 20.141 bytes, SHA-256 `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`. O `.dockerignore` exclui checkpoints em geral e libera somente esse arquivo; o Dockerfile o incorpora. O arquivo não foi alterado. Como é ignorado pelo Git, um clone limpo deve obtê-lo do responsável pelo projeto e colocá-lo no caminho indicado; não há URL pública confirmada.

## Build e validação realizados em 28/11/2026

- Docker Engine 29.7.2, Compose 5.3.1, Linux `amd64` via Docker Desktop/WSL 2.
- `docker compose config`: aprovado; o resultado mostra `network_mode: none`, `read_only: true`, TTY/entrada interativa e nenhuma porta publicada.
- `docker compose build --no-cache questforge-ai`: concluído. A imagem `questforgeai:etapa13` ficou com ID `sha256:55d5cbd4199005608edfcaf98d937f3cc4aa43b07082dd10c93a725019a46d34`, tamanho reportado pelo Engine `309.036.937` bytes (aprox. 309 MB decimais).
- Dentro do container: Python 3.12.12, PyTorch 2.14.1+cpu, NumPy 2.2.6, CUDA indisponível, checkpoint carregado em CPU, `eval()` ativo e 3.850 parâmetros. A importação de `backend.generation`, `backend.generation.validation` e a cadeia híbrida completou sem erro nem aviso de NumPy.
- Cinco gerações de CLI no serviço Compose, cuja rede está desligada: Fantasia/Exploração/Fácil (seed 1301), Terror psicológico/Investigação/Difícil (1302), Cyberpunk/Sabotagem/Média (1303), Pirataria/Resgate/Difícil (1304) e universo submarino com cristais (1305). Todas saíram com exit code 0, oito campos, `[FIM]` e acentos preservados. As amostras brutas estão em `artifacts/etapa_13_1_2026-11-28/`; o resumo contém versões, hash e status individual.

O ensaio confirma inferência no container sem rede configurada; a etapa de build baixou a imagem base e dependências públicas. O teste não acessou datasets. A rede desativada foi confirmada na configuração Compose e aplicada aos `compose run` executados.

## Inspeção qualitativa e limites

A validação estrutural não garante qualidade narrativa. As amostras repetiram os exemplos locais observados: título redundante (“A causa da causa do problema”), formulação genérica em Fantasia, alvo “mapa náutico” pouco relacionado ao conflito de disputa de rota e concordância incorreta (“O capitã”). As saídas não foram corrigidas. A imagem está apta a demonstração/inferência no backend, mas essas limitações impedem afirmar qualidade narrativa de produção ou prontidão irrestrita para a interface.

## Comandos PowerShell

```powershell
docker compose build
docker compose run --rm questforge-ai
docker compose run --rm questforge-ai --tema "Fantasia" --tipo "Exploração" --dificuldade "Fácil" --seed 1301
docker compose run --rm questforge-ai --tema "Futebol" --tipo "Investigação" --dificuldade "Média" --seed 1306 --quantidade 5
docker compose run --rm questforge-ai --tema "Universo submarino" --tipo "Exploração" --dificuldade "Média" --descricao "Uma civilização submarina utiliza cristais como fonte de energia." --universo "Civilização submarina movida por cristais" --seed 1305
docker compose up
docker compose logs -f questforge-ai
docker compose down
```

Execute o comando de logs em outro terminal enquanto `docker compose up` mantém a CLI interativa em primeiro plano. Os comandos `docker compose run` geram no terminal e encerram ao terminar.

Não houve treinamento, backward, alteração de arquitetura, lógica narrativa, dataset ou checkpoint, nem commit/push.
