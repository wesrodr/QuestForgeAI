FROM python:3.12.12-slim-bookworm

ENV PYTHONUTF8=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    QUESTFORGE_V5_CONTEXT_INDEX=/app/configs/v5_training_context_index.json

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

RUN apt-get update \
    && apt-get install --no-install-recommends -y iptables \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 10001 questforge \
    && useradd --uid 10001 --gid questforge --no-create-home --shell /usr/sbin/nologin questforge

COPY --chown=10001:10001 backend/__init__.py ./backend/__init__.py
COPY --chown=10001:10001 backend/product_scope.py ./backend/product_scope.py
COPY --chown=10001:10001 backend/neural_generate.py ./backend/neural_generate.py
COPY --chown=10001:10001 backend/v5_mission_runtime.py ./backend/v5_mission_runtime.py
COPY --chown=10001:10001 backend/api/ ./backend/api/
COPY --chown=10001:10001 frontend/ ./frontend/
COPY --chown=10001:10001 backend/hybrid/ ./backend/hybrid/
COPY --chown=10001:10001 backend/generation/__init__.py backend/generation/generator.py backend/generation/validation.py ./backend/generation/
COPY --chown=10001:10001 backend/model/__init__.py backend/model/attention.py backend/model/architecture_presets.py backend/model/embeddings.py backend/model/feedforward.py backend/model/minigpt.py backend/model/transformer_block.py backend/model/v5_minigpt.py ./backend/model/
COPY --chown=10001:10001 backend/training/__init__.py backend/training/byte_bpe.py backend/training/checkpoint.py backend/training/config.py backend/training/tokenizer.py backend/training/v5_tokenizer.py ./backend/training/
COPY --chown=10001:10001 scripts/v5_checkpoint.py ./scripts/v5_checkpoint.py
COPY --chown=10001:10001 checkpoints/hybrid/narrative_planner_best_v2.pt ./checkpoints/hybrid/narrative_planner_best_v2.pt
COPY --chown=10001:10001 artifacts/v5/mission_distillation/v58_distillation_lr1e4_run02/checkpoint_best.pt ./artifacts/v5/mission_distillation/v58_distillation_lr1e4_run02/checkpoint_best.pt
COPY --chown=10001:10001 configs/v5_training_context_index.json ./configs/v5_training_context_index.json

RUN python -c "import hashlib,pathlib,sys; p=pathlib.Path('/app/artifacts/v5/mission_distillation/v58_distillation_lr1e4_run02/checkpoint_best.pt'); h=hashlib.sha256(p.read_bytes()).hexdigest(); expected='6d8054f2cf90a933d7e657ce2c6af8b4f501ec6b6bda8aa5c763b439262879b1'; print('Run02 SHA-256:',h); sys.exit(0 if h==expected else 1)"

USER 10001:10001
ENTRYPOINT ["python", "-m", "backend.hybrid.cli"]
CMD ["--interativo"]
