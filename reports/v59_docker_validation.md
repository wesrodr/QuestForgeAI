# V5.9 Docker validation report

## Status

The original build error matches the broad `.dockerignore` exclusions: they removed required `COPY` inputs. The ignore rules now keep `artifacts/` and `dataset/` excluded except for the selected Run02 checkpoint. The full training JSONL is replaced in the runtime by a compact train-only context index.

The automated workspace could not access Docker CLI/WSL (`E_ACCESSDENIED`) and did not run Compose or build. **On 2026-12-02, the project author manually reported** that image construction and container startup succeeded, the browser UI was accessible, mission generation worked, V5 loaded on CPU, `checkpoint_best.pt` loaded, and SHA-256 comparison returned `True` for `6d8054f2cf90a933d7e657ce2c6af8b4f501ec6b6bda8aa5c763b439262879b1`. This is a user-reported manual validation, not an automated result from this workspace. The container latency and image size were not measured/reported; the raw output and seed used in that manual Docker generation were not supplied.

## Intended image contents

- MiniGPT V5 Run02 epoch 1 checkpoint only: SHA-256 `6d8054f2cf90a933d7e657ce2c6af8b4f501ec6b6bda8aa5c763b439262879b1` (verified on host; Dockerfile also checks it during build).
- Planner V2 checkpoint required by the existing default engine: 20,141 bytes, SHA-256 `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`.
- Tokenizer embedded in the V5 checkpoint: 8,192 IDs; model context window 512 tokens.
- `configs/v5_training_context_index.json`: 195 training contexts across 60 combinations, 45,640 bytes. Exact equivalence with the existing Gold-based selector was verified.
- CPU-only PyTorch runtime; no CUDA packages are requested by the Docker requirements.

The full Gold JSONL, validation/test examples, other V5 checkpoints, MLflow history, DVC remote, caches and virtual environments are not copied by the Dockerfile. Final image size is **not available**: this workspace could not build the image and the manual confirmation did not include its size.

## Local CPU API smoke (not Docker)

Health, model info, frontend HTML and JavaScript each returned HTTP 200. Model info reported MiniGPT V5, CPU, 6,975,488 parameters and the expected checkpoint SHA. Two neural experimental requests with the same prompt and seed returned the same raw output and training context. Both returned HTTP 200, were automatically accepted in one candidate, identified `source=transformer` and `fallback=false`. The response itself warns that automatic validation is not a human quality judgment. Latencies were 6,910.30 ms and 8,268.47 ms.

Request: Fantasia / Exploracao / Medio / quantity 1 / seed `50902026`. Raw neural output, unchanged:

```text
[TITULO] Rastro das inscrições arcanas
[CONTEXTO] Exploradores encontraram ruínas antigas e localizaram inscrições arcanas. Se as referências não forem conciliadas, a posição permanece incerta.
[OBJETIVO] Comparar percursos pelo canal de comunicação, verificar um ponto de referência e registrar o local encontrado. O plano prevê 3 etapas, com referências independentes e uma rota de continuidade; o risco é moderado até a confirmação dos critérios.
[OBSTACULO] O último sinal das inscrições arcanas é incompleto e a área exige confirmação de acesso. Duas referências apontam para locais diferentes e ambas precisam ser verificadas.
[RECOMPENSA] O percurso até as inscrições arcanas fica registrado para a equipe responsável.
[FIM]
```

This smoke used the local Python API with CPU forced for loading; it is separate from the author's Docker validation. Full response bodies are in `reports/v59_docker_validation.json`.

## Tests and changed files

- Backend suite: 221 tests, 0 failures, 0 errors, 56 historical skips.
- Python compilation of the changed API/settings and context exporter passed.
- Context index export and exact-equivalence check passed.
- Changed: `.dockerignore`, `Dockerfile`, `docker-compose.v5.yaml`, `backend/api/settings.py`, `backend/api/service.py`, `configs/v5_training_context_index.json`, `scripts/export_v5_context_index.py`, `README.md`, `docs/V5.9_FINAL.md`, `docs/V5.9_DOCKER.md`, and these two reports.
- No Git commit, push, tag or merge was made. The manual Docker confirmation does not include attached logs or screenshots.

See `docs/V5.9_DOCKER.md` for the recorded manual confirmation, reproducible seed demo, and Docker/Uvicorn commands.

The interface HTML/JavaScript returned HTTP 200 through TestClient; visual browser interaction was confirmed separately by the author.
