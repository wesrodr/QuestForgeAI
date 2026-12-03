# QuestForgeAI V5

Projeto acadêmico local para geração de missões de RPG em português. O gerador oficial permanece como padrão; o MiniGPT V5 autoral está disponível em modo experimental e não usa fallback simbólico.

> **Estado de qualidade:** o teste interno congelado da V5 aprovou 0/14 gerações. A V5 permanece experimental. Aprovação por validador automático não substitui revisão narrativa humana.

## Modos

| Modo | Funcionamento | Estado |
|---|---|---|
| Oficial | Planner V2 e realização simbólica já existentes | Padrão |
| MiniGPT V5 | Transformer autoral gera a missão completa, sem completar campos por regras simbólicas | Experimental, opt-in |

O modo experimental usa o checkpoint Run02, com 6.975.488 parâmetros, tokenizer BPE autoral congelado de 8.192 IDs e até oito candidatas neurais determinísticas. A interface indica que a estrutura aprovada automaticamente não comprova qualidade narrativa.

## Instalação e execução

No PowerShell, a partir da raiz do repositório:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Para recuperar os artefatos experimentais pelo DVC antes de iniciar:

```powershell
.venv-dvc\Scripts\python.exe -m dvc pull artifacts/v5/mission_distillation.dvc
.venv-dvc\Scripts\python.exe -m dvc pull combinatorial_supervision_prepare
```

O remote configurado é local (`../QuestForgeAI_DVC_Remote`) e não é publicado pelo GitHub. Em outra máquina, configure um remote acessível e autorizado, ou transfira os artefatos por um canal permitido.

Inicie a API:

```powershell
.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

Abra <http://127.0.0.1:8000>. O gerador oficial exige os respectivos artefatos locais. O ambiente `.venv-mlflow` foi preservado para PyTorch/CUDA; não substitua suas dependências sem verificar a compatibilidade da GPU.

## API

- `GET /health` — saúde da API.
- `GET /api/v1/model/info` — modos e metadados do checkpoint carregado.
- `GET /api/v1/model/contexts` — contextos do modo oficial.
- `POST /api/v1/missions/generate` — geração oficial padrão.
- `POST /api/v1/missions/generate/transformer-v5-experimental` — geração neural experimental, sem fallback.

Exemplo de solicitação:

```json
{
  "tema": "Fantasia",
  "tipo": "Exploração",
  "dificuldade": "Médio",
  "seed": 420,
  "quantidade": 1
}
```

No modo V5, o contexto é escolhido automaticamente entre os exemplos de treino compatíveis. Contextos de validação e teste não são carregados. Solicitação e seed iguais reproduzem texto e seleção de contexto na mesma versão do código, dados e checkpoint; latências podem variar. Combinações sem suporte retornam erro explícito.

## Docker

Com Docker Desktop e artefatos DVC disponíveis:

```powershell
# Primeira execução ou após alterar arquivos da imagem:
docker compose up --build -d
docker compose ps
Invoke-RestMethod http://localhost:8000/health
# Execuções seguintes podem iniciar sem rebuild:
docker compose up -d
docker compose down
```

O Docker CLI/WSL não estava acessível ao ambiente automatizado desta revisão, portanto daqui não foi possível executar build nem inspecionar containers. **Validação manual posterior, declarada pelo autor:** imagem construída, containers iniciados, interface e geração funcionando, Transformer V5 em CPU, `checkpoint_best.pt` carregado e comparação SHA-256 igual a `6d8054f2cf90a933d7e657ce2c6af8b4f501ec6b6bda8aa5c763b439262879b1`. A latência do container não foi medida. Essa confirmação manual é separada das verificações automatizadas e está detalhada em [`docs/V5.9_DOCKER.md`](docs/V5.9_DOCKER.md).

O contexto Docker inclui somente o checkpoint Run02 selecionado, o Planner V2 e o índice de treino de 45.640 bytes; o JSONL integral fica fora da imagem. Para instalar do zero, o checkpoint precisa ser obtido por um canal DVC autorizado, pois o remote atual é local.

## Dados e procedência

O dataset `dataset2.txt` foi declarado pelo autor como produção própria assistida pelo Google Gemini, sem alegação de autoria exclusivamente humana. O usuário declarou que o professor autorizou o uso acadêmico de dados assistidos por IA; isso é registrado como declaração, sem alegar documento comprobatório. Exemplos sintéticos derivados do motor combinatório também têm autorização acadêmica declarada e não são referência humana independente.

Dados e checkpoints são rastreados pelo DVC, não versionados como conteúdo no Git. A autorização acadêmica não implica autorização para redistribuir corpus, dados brutos, tokenizer ou pesos. Confirme as licenças antes de transferir artefatos.

## Validação desta entrega

- Suíte completa: 221 testes, 0 falhas, 0 erros, 56 skips. Oito skips dependem de dados/manifests V4 preservados no backup; 48 são skips históricos/declarados.
- Testes focados do runtime V5: 22 aprovados.
- API real via Uvicorn: health, model info, geração experimental, HTML e JavaScript responderam HTTP 200.
- Smoke automatizado local forçado a CPU: duas chamadas da rota experimental reproduziram a mesma missão/contexto com seed fixa. Separadamente, o autor confirmou geração via Docker e navegação manual; a latência dentro do container não foi registrada.
- Seed repetida reproduziu a saída, o contexto e as sementes candidatas.
- DVC pull em projeto isolado recuperou os artefatos e confirmou o SHA-256 do checkpoint.
- `node --check frontend/assets/app.js` passou.
- O teste visual automatizado não foi executado; a acessibilidade da interface foi confirmada manualmente pelo autor.
- A Fase 5 treinou por duas épocas a partir do Run02 e comparou 64 prompts. O candidato não foi selecionado: as aprovações caíram de 15/64 para 12/64. Run02, tokenizer e modo oficial foram preservados; veja `docs/V5.9_FASE_5.md`.

Para repetir os testes:

```powershell
.venv-mlflow\Scripts\python.exe -B -m unittest discover -s backend/tests -p 'test_*.py' -v
node --check frontend\assets\app.js
```

## Evolução resumida

| Etapas | Síntese |
|---|---|
| 1–24.1 | Modelos autorais, API, interface e motor neuro-simbólico; histórico detalhado em `docs/` e `reports/`. |
| 25–28.1 | Aurora e planejamento combinatório experimentais; não promovidos. |
| 30–36 | Transformer V4-A avaliado; não promovido. |
| 37 | MLflow Tracking local implementado e integrado de forma opt-in. |
| V5.1.1–V5.3 | V4 legado arquivado; pipeline Bronze/Silver/Gold e DVC local preparados. |
| V5.4–V5.6 | MiniGPT V5 autoral, tokenizer congelado, pré-treino e especialização; qualidade insuficiente para promoção. |
| V5.8, Etapas 2–4.1 | Dados combinatoriais, diagnóstico e correção do decodificador. |
| V5.9 | Run02 integrado somente à rota experimental, com seleção neural limitada e sem fallback. |

## Documentação

- Relatório consolidado: [`docs/V5.9_FINAL.md`](docs/V5.9_FINAL.md)
- Fine-tuning por deleção: [`docs/V5.9_FASE_5.md`](docs/V5.9_FASE_5.md)
- Diagnóstico pós-destilação: [`docs/V5.8_ETAPA_4_DIAGNOSTICO.md`](docs/V5.8_ETAPA_4_DIAGNOSTICO.md)
- Correção do decodificador: [`docs/V5.8_ETAPA_4_1_CORRECAO_DECODIFICADOR.md`](docs/V5.8_ETAPA_4_1_CORRECAO_DECODIFICADOR.md)
- Fine-tuning V5.6: [`docs/V5.6_FINE_TUNING_MISSOES.md`](docs/V5.6_FINE_TUNING_MISSOES.md)
- Empacotamento e validação Docker V5.9: [`docs/V5.9_DOCKER.md`](docs/V5.9_DOCKER.md)
- Pipeline de dados: [`docs/V5.2_V5.3_PIPELINE_DADOS.md`](docs/V5.2_V5.3_PIPELINE_DADOS.md)
- Transformer V5: [`docs/V5.4_V5.5_TRANSFORMER_TREINAMENTO.md`](docs/V5.4_V5.5_TRANSFORMER_TREINAMENTO.md)
- DVC: [`docs/V5_DVC_SETUP.md`](docs/V5_DVC_SETUP.md)
- MLflow: [`docs/ETAPA_37_MLFLOW.md`](docs/ETAPA_37_MLFLOW.md)
