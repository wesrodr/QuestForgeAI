# QuestForgeAI v5.0.0

Projeto acadêmico local para planejar e gerar missões de RPG. A versão 5 reúne a aplicação FastAPI, uma interface web, o pipeline de dados DVC, o registro MLflow e o Transformer autoral MiniGPT V5.

> **Estado da geração:** o V5 está disponível como modo experimental, selecionado explicitamente na interface ou pela API. No teste interno congelado, **0/14** gerações passaram os validadores automáticos; por isso, ele não foi promovido. O gerador oficial anterior continua sendo o padrão. Nenhum texto neural inválido é substituído silenciosamente por texto simbólico.

## O que a versão entrega

- Interface web em português para tema, tipo, dificuldade, contexto e seed.
- API local para geração e consulta dos metadados do modelo.
- Gerador oficial anterior preservado como modo padrão.
- MiniGPT V5 autoral com 6.975.488 parâmetros e tokenizer byte-BPE de 8.192 IDs, como alternativa experimental sem fallback.
- Dados e checkpoints V5 versionados pelo DVC; métricas, curvas e artefatos de execução registrados no MLflow local.
- Funcionamento local, sem API externa de IA.

## Como funciona

| Modo | Texto gerado por | Estado |
|---|---|---|
| Padrão | Gerador neuro-simbólico oficial anterior | Disponível ao iniciar a aplicação |
| MiniGPT V5 experimental | Transformer V5, condicionado por tema, tipo, dificuldade e contexto | Exige o checkpoint congelado local; saída pode ser incompleta/incoerente e é identificada sem fallback |

O V5 foi ajustado em cinco épocas com 107 exemplos de treino e 11 de validação. Carolina final foi escolhido entre os três checkpoints comparados. A loss de validação caiu de 5,2139 para 3,3729, mas houve 0/3 saídas aprovadas na validação e 0/14 no teste interno congelado. A avaliação e exemplos brutos estão em [V5.6_FINE_TUNING_MISSOES.md](docs/V5.6_FINE_TUNING_MISSOES.md). Os 14 exemplos não foram usados para ajuste.

## Etapa V5.8 — treinamento supervisionado ampliado

Foram usados 3.455 exemplos de treino e 525 de validação. Run02 parou em cinco épocas por early stopping; Run03 completou dez. A Etapa 4.1 corrigiu o corte fixo de 160 tokens, a finalização artificial de campos e os validadores. Na amostra pareada de 64 solicitações, passaram 15/64 (Run02 livre), 16/64 (Run03 livre), 2/64 (Run02 estruturado) e 3/64 (Run03 estruturado); 0/256 saídas foram truncadas pelo limite de contexto. A alta divergência do contexto de entrada e nove cópias normalizadas de alvos de treino no Run03 livre mantêm ambos os checkpoints experimentais. O gerador oficial continua como padrão e os 520 exemplos de teste seguem reservados.

Consulte o [relatório de treinamento](docs/V5.8_ETAPA_3_TREINAMENTO.md) e o [diagnóstico pós-destilação](docs/V5.8_ETAPA_4_DIAGNOSTICO.md).

A correção do decodificador, a comparação dos checkpoints, a análise de condicionamento e os exemplos brutos estão em [Etapa 4.1](docs/V5.8_ETAPA_4_1_CORRECAO_DECODIFICADOR.md). Os validadores automáticos são sinais estruturais/lexicais, não prova de coerência narrativa.

## Requisitos

- Python 3.12 recomendado para uma instalação limpa.
- Docker Desktop com Docker Compose, se for usar containers.
- O modo V5 experimental exige o arquivo `artifacts/v5/mission_finetuning/checkpoint_frozen.pt`, obtido por DVC ou recebido separadamente. Sem ele, o restante da aplicação continua disponível e o endpoint V5 informa indisponibilidade.

## Instalação e execução local

No PowerShell, a partir da raiz do repositório:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

Abra <http://127.0.0.1:8000>. Para encerrar, pressione `Ctrl+C` no terminal do servidor.

O `requirements.txt` instala PyTorch CPU. Para ativar aceleração CUDA, use um ambiente compatível com a GPU e instale o build de PyTorch adequado à máquina antes de iniciar a API; não misture o ambiente do DVC com o ambiente PyTorch.

## API

- `GET /health` — estado do backend.
- `GET /api/v1/model/info` — modelo padrão e disponibilidade/dispositivo do V5 experimental.
- `GET /api/v1/model/contexts` — contextos disponíveis.
- `POST /api/v1/missions/generate` — geração padrão.
- `POST /api/v1/missions/generate/transformer-v5-experimental` — geração neural V5, uma missão por solicitação, sem fallback.

Exemplo para o endpoint padrão:

```json
{
  "tema": "Fantasia",
  "tipo": "Exploração",
  "dificuldade": "Médio",
  "seed": 420,
  "quantidade": 1
}
```

O mesmo pedido e a mesma seed reproduzem a mesma saída na mesma versão do código, checkpoint e dados. O V5 experimental pode retornar uma missão rejeitada por campos ausentes ou heurísticas; examine `validacao`, `avisos` e `metadados`.

## Docker

O Dockerfile cria uma imagem CPU da aplicação. O modo padrão pode ser iniciado com:

```powershell
docker compose up --build -d
docker compose ps
Invoke-RestMethod http://localhost:8000/health
```

Abra <http://localhost:8000>. Para parar:

```powershell
docker compose down
```

Para montar o checkpoint V5 no container, primeiro recupere o artefato via DVC e use o overlay opt-in:

```powershell
.venv-dvc\Scripts\dvc.exe pull artifacts/v5/mission_finetuning.dvc
docker compose -f docker-compose.yml -f docker-compose.v5.yaml up --build -d
```

O overlay monta o checkpoint como somente leitura. Docker **não estava instalado/disponível** durante a preparação desta publicação; portanto, esses comandos e o build ainda precisam ser executados em uma máquina com Docker Desktop.

## Datasets, procedência e distribuição

`dataset2.txt` foi declarado pelo autor como produção própria assistida pelo Google Gemini. O usuário declarou que o professor permite treinar o Transformer com dados assistidos por IA; essa autorização está registrada como declaração, sem documento comprobatório alegado. O conjunto preparado tem 107/11/14 exemplos por famílias narrativas. A partição de teste é interna, não é referência exclusivamente humana e não é independente do histórico V4.

Bronze, Silver, Gold, o checkpoint e os relatórios experimentais não são arquivos comuns do Git: os dados e saídas grandes estão sob DVC. O remote atual é uma pasta local fora do repositório (`../QuestForgeAI_DVC_Remote`) e **não é acessível pelo GitHub**. Antes de compartilhar, verifique as licenças e a política acadêmica de redistribuição. A autorização para treinar não comprova autorização para distribuir corpora, tokenizer ou pesos derivados. Não publique os arquivos brutos Carolina/WorldPT ou a pasta inteira do remote sem essa revisão.

Para dar acesso ao professor, há duas opções:

1. Em ambiente institucional privado, transferir o remote DVC completo e configurar o remote no computador de destino; ele poderá então executar `dvc pull`. Essa opção inclui dados e derivados e exige revisão de licença antes da transferência.
2. Compartilhar somente o código/documentação pelo Git e disponibilizar separadamente o artefato necessário à avaliação, por canal autorizado pela instituição. O checkpoint congelado ocupa aproximadamente 90 MB. Confirme a permissão para redistribuir pesos e tokenizer antes de enviá-los; o manifesto registra somente permissão de uso acadêmico para treinamento.

## DVC e MLflow

O DVC versiona as fontes e saídas do pipeline. Para reproduzir numa máquina que já tenha os dados/remote local:

```powershell
.venv-dvc\Scripts\dvc.exe repro
.venv-dvc\Scripts\dvc.exe dag
.venv-dvc\Scripts\dvc.exe status
.venv-dvc\Scripts\dvc.exe pull
```

O caminho local do remote está configurado em `.dvc/config`; ele precisa existir no computador de destino. A configuração local e o cache não devem ser enviados como credenciais. A instalação isolada e os limites estão em [V5_DVC_SETUP.md](docs/V5_DVC_SETUP.md).

O MLflow guarda runs e artefatos localmente em `mlflow_data/`. Os runs da V5.6 são `2da44c52b728459ba7793b86616d034f` (fine-tuning) e `8a7647a28a2c44b2aaa20c2dd76529b9` (teste interno congelado). Veja [Etapa 37](docs/ETAPA_37_MLFLOW.md).

## Testes e estado de valida\u00e7\u00e3o

Na V5 Etapa 1, 86 testes focados passaram e 1 foi ignorado por depender de um corpus antigo arquivado. A su\u00edte total n\u00e3o foi executada porque cont\u00e9m testes de treinamento. O teste interno congelado do V5 permanece com 0/14 aprova\u00e7\u00f5es; n\u00e3o foi regenerado ap\u00f3s a corre\u00e7\u00e3o. Um smoke com exemplo de treino e seed fixa foi reproduzido duas vezes, passou no formato e ainda produziu prosa de baixa qualidade. A aprova\u00e7\u00e3o estrutural n\u00e3o representa aprova\u00e7\u00e3o narrativa. Docker n\u00e3o foi validado porque o CLI n\u00e3o est\u00e1 dispon\u00edvel neste ambiente.

Comandos de verifica\u00e7\u00e3o:

    .venv-mlflow\Scripts\python.exe -m unittest backend.tests.test_v5_mission_runtime backend.tests.test_combinatorial_planner backend.tests.test_causal_planner -v
    .venv-mlflow\Scripts\python.exe scripts\diagnose_v5_neural.py
    node --check frontend\assets\app.js
    .venv-dvc\Scripts\python.exe scripts\test_dvc_pipeline_pull.py

## Histórico resumido

| Etapas | Resultado |
|---|---|
| 1–24.1 | MiniGPTs, API/frontend/Docker e gerador neuro-simbólico; aprimoramentos e avaliações documentados em `docs/` e `reports/`. |
| 25–28.1 | Aurora e planejamento combinatório avaliados; não promovidos. |
| 30–36 | Realizadores e fine-tuning V4-A avaliados; qualidade insuficiente para promoção. |
| 37 | MLflow Tracking local implementado, com histórico importado e integração opt-in. |
| V5.1.1–V5.3 | V4 legado arquivado externamente; pipeline Bronze/Silver/Gold e DVC local preparados. |
| V5.4–V5.5 | MiniGPT V5 autoral, tokenizer BPE congelado e pré-treinamento linguístico/especialização avaliados. |
| V5.6 | Fine-tuning de missões; qualidade generativa insuficiente, V5 fica experimental. |
| V5.8 | Preparação da versão e publicação; sem commit, push, merge ou tag automático. |
| V5 Etapa 1 | Infer\u00eancia neural diagnosticada e serializa\u00e7\u00e3o corrigida; V5 permanece experimental, 0/14 no teste original. |

## Documentação técnica

- [Fine-tuning e resultados V5.6](docs/V5.6_FINE_TUNING_MISSOES.md)
- [Diagn\u00f3stico neural V5 - Etapa 1](docs/V5_DIAGNOSTICO_NEURAL.md)
- [Relat\u00f3rio estruturado da Etapa 1](reports/v5_neural_diagnostic.json)
- [Smoke neural no split de treino](reports/v5_development_generation_smoke.json)
- [Preparação para publicação V5.8](docs/V5.8_PUBLICACAO.md)
- [Pipeline de dados V5.2–V5.3](docs/V5.2_V5.3_PIPELINE_DADOS.md)
- [Transformer V5.4–V5.5](docs/V5.4_V5.5_TRANSFORMER_TREINAMENTO.md)
- [Configuração DVC](docs/V5_DVC_SETUP.md)
- [MLflow Etapa 37](docs/ETAPA_37_MLFLOW.md)
- [Arquitetura](docs/arquitetura_do_sistema.md)
- [API](docs/ETAPA_14_API.md)
- [Diário de desenvolvimento](docs/diario_de_desenvolvimento.md)
## V5.8 ? Etapa 2: dados supervisionados combinatórios

O motor local produziu 4.500 pares sintéticos, com 4.500 alvos distintos, 4.396 planos e até duas realizações por plano. Os contextos foram separados por famílias; validação/teste somam 8 famílias reservadas. Contagem de alvos com o BPE congelado: 810.884 tokens. Os dados e relatórios estão no DVC local. Nenhum treinamento foi iniciado. As validações são heurísticas e o teste compartilha padrões lexicais do motor; não equivale a validação humana independente.

- [Relatório da Etapa 2](docs/V5.8_ETAPA_2_DADOS_COMBINATORIAIS.md)
- [Inventário de planos e distribuições](reports/v58_combinatorial_distribution_audit.json)
