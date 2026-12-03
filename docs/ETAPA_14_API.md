# Etapa 14 — API local do QuestForgeAI

## Atualização de encerramento — Etapa 35

O contrato de geração agora inclui metadados do motor, origem textual, identificador do checkpoint, modo experimental, status e motivo de rejeição. `GET /api/v1/model/info` explicita que o motor padrão usa o planejador neural V2 e realização simbólica; os checkpoints Transformer experimentais não são carregados pela API. Esta alteração de código não foi exercitada em HTTP nesta sessão porque FastAPI/Pydantic não estão instalados no Python ativo. Consulte [ETAPA_35_CONSOLIDACAO_FINAL.md](ETAPA_35_CONSOLIDACAO_FINAL.md).

Data: 28/11/2026. Execução em Docker Desktop/WSL e CPU. O endpoint retornou cinco respostas reais. Os dados brutos (solicitação e resposta em UTF-8 sem BOM) estão em `../artifacts/etapa_14_2026-11-28/http_requests.json`.

## Serviço e runtime

- Endpoints: `GET /health`, `GET /api/v1/model/info`, `POST /api/v1/missions/generate`, `GET /openapi.json`.
- Checkpoint: v2 oficial, SHA-256 `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`.
- CPU; Python 3.12.12; PyTorch 2.14.1+cpu; NumPy 2.2.6; FastAPI 0.165.0; Pydantic 2.14.4; Uvicorn 0.55.0.
- Imagem `questforgeai:etapa13`, ID `sha256:70a78b820eba7b5d47134c8fbf8424da6b7aadd2e73534a8c6c2b444f5e5229b`, tamanho 315.772.070 bytes.
- Planejador: 3.850 parâmetros; em `eval()` e sob `torch.inference_mode()`.
- O serviço `questforge-api` não publica porta e vive em rede Docker interna. O gateway expõe apenas `127.0.0.1:8000`, encaminha para o IP/porta internos fixos, filtra tráfego de saída e reduz privilégios para UID 10001. CLI continua no perfil `cli`, sem rede.

## Validação executada

- `docker compose config`: válido. Build concluído; API e gateway saudáveis.
- HTTP: cinco solicitações atendidas (Fantasia, Festas, Terror psicológico, Cyberpunk e civilização submarina personalizada); cinco respostas retornaram os oito campos e foram aceitas pela validação estrutural/causal implementada.
- UTF-8: acentos conferidos no artefato bruto. O gateway acrescenta `charset=utf-8` às respostas JSON para compatibilidade com clientes PowerShell.
- Rede: conexão externa negada no backend e expirada no gateway; a geração usa recursos locais.
- Suíte no host: 92 testes executados, 91 passaram e um teste da API foi ignorado por ausência das dependências FastAPI no Python local. Os seis testes específicos da API passaram dentro da imagem.
- `GET /docs` retorna 404 intencionalmente para não servir Swagger UI com JavaScript de CDN. `GET /openapi.json` fornece o contrato local.
- Nenhum treinamento definitivo ou atualização de pesos/checkpoint ocorreu. A suíte existente contém testes sintéticos pequenos de treino em diretórios temporários.

## Saídas e limitações

As cinco respostas integrais e sem edição estão em `../artifacts/etapa_14_2026-11-28/http_requests.json`; o resumo automatizado está em `../artifacts/etapa_14_2026-11-28/summary.json`. Os cinco pedidos foram distintos e todos retornaram status de validação verdadeiro. Isso não equivale a uma nota de qualidade semântica. A inspeção mostrou fórmulas repetidas, gramática ocasionalmente inadequada e ocorrências em que o contexto ou objetivo não aproveitam o tema/universo informado. A API expõe fielmente o comportamento atual; não corrige essas saídas. Recomenda-se revisão humana antes de integrar como conteúdo final.

## Comandos PowerShell

```powershell
$docker = 'C:\Users\wesle\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe'; & $docker compose build
$docker = 'C:\Users\wesle\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe'; & $docker compose up -d questforge-api questforge-local-gateway
$docker = 'C:\Users\wesle\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe'; & $docker compose ps
Invoke-RestMethod http://localhost:8000/health | ConvertTo-Json -Depth 5
Invoke-RestMethod http://localhost:8000/api/v1/model/info | ConvertTo-Json -Depth 5
$body = @{ tema = 'Fantasia'; tipo = 'Exploração'; dificuldade = 'Fácil'; seed = 1401 } | ConvertTo-Json -Depth 8; Invoke-RestMethod http://localhost:8000/api/v1/missions/generate -Method Post -ContentType 'application/json; charset=utf-8' -Body $body | ConvertTo-Json -Depth 12
$body = @{ tema = 'Festas'; tipo = 'Organização'; dificuldade = 'Média'; quantidade = 5; seed = 1402 } | ConvertTo-Json -Depth 8; Invoke-RestMethod http://localhost:8000/api/v1/missions/generate -Method Post -ContentType 'application/json; charset=utf-8' -Body $body | ConvertTo-Json -Depth 12
$docker = 'C:\Users\wesle\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe'; & $docker compose logs -f questforge-api questforge-local-gateway
$docker = 'C:\Users\wesle\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe'; & $docker compose down
```

OpenAPI JSON: `http://localhost:8000/openapi.json`. A CLI original pode ser chamada com `docker compose --profile cli run --rm questforge-ai --tema "Futebol" --tipo "Investigação" --dificuldade "Média" --seed 1401`.

## Limitações

A implantação foi verificada em Docker Desktop/WSL, ainda não em outro host Linux. A porta é limitada ao loopback da máquina; não há autenticação, CORS ou interface web nesta etapa. A geração usa uma instância compartilhada e serializa chamadas concorrentes. A adequação narrativa permanece experimental; respostas HTTP e validadores formais não garantem coerência qualitativa.

As validacoes de contrato e a interface foram especializadas nas Etapas 23 e 24. A lista oficial de temas/tipos/dificuldades, os limites de validacao e as metricas finais estao em [Etapas 23 e 24](ETAPA_23_24_ENTREGA_FINAL.md). O endpoint `POST /api/v1/missions/generate` foi exercitado em Docker; o import ausente de `Annotated` nos schemas foi corrigido antes do build final.

## Atualização de promoção — Etapa 28 (30/11/2026)

O gerador da API continua no modo oficial. O modo combinatório não foi promovido porque a inspeção qualitativa inédita encontrou erros de gramática, objetivos insuficientemente ligados ao evento e pouca diferenciação prática entre dificuldades. Os contratos de request/response e os campos de metadados permanecem inalterados. Nesta etapa não foi possível executar a API localmente (FastAPI ausente no interpretador disponível) nem reconstruir Docker (executável não acessível); os registros de implantação da Etapa 24.1 são históricos, não uma validação da revisão atual. Ver [relatório Etapa 28](ETAPA_28_VALIDACAO_PROMOCAO.md).

## Atualização V4-A experimental — Etapa 36 (01/12/2026)

A API mantém o modo oficial como padrão. A rota isolada `POST /api/v1/missions/generate/transformer-experimental` exige `QUESTFORGE_V4A_EXPERIMENTAL_CHECKPOINT` apontando para um checkpoint compatível, junto do tokenizador BPE autoral no caminho local previsto. Ela aceita `quantidade: 1`, usa o Planner V2 para fornecer o plano e retorna os campos e a saída bruta do Transformer, com `fallbacks: 0`; rejeições não são trocadas por texto simbólico. Checkpoint ou tokenizador ausente/incompatível resulta em status 503. `GET /api/v1/model/info` informa se o checkpoint experimental foi carregado. O candidato não foi aprovado para produção; veja [relatório Etapa 36](../reports/etapa36_recuperacao_v4a.md).

Esta revisão compilou os módulos, mas não pôde executar testes HTTP por ausência de FastAPI no Python ativo nem validar Docker porque o CLI não estava disponível. O Dockerfile inclui o módulo Byte-BPE, porém não copia o candidato nem o tokenizador experimental; para uso experimental em container, ambos devem ser montados localmente. Nenhuma validação de API/Docker é declarada para esta etapa.

## Atualização V5.6 experimental (01/12/2026)

Foi adicionada a rota `POST /api/v1/missions/generate/transformer-v5-experimental`, com checkpoint congelado local automático (ou caminho em `QUESTFORGE_V5_MISSION_CHECKPOINT`). Aceita `quantidade: 1`, devolve campos gerados pelo MiniGPT V5 e validação; saídas inválidas continuam visíveis e **não** acionam realizador simbólico. `GET /api/v1/model/info` apresenta disponibilidade do V5. O frontend permite selecionar explicitamente o modo experimental; a rota oficial segue padrão. TestClient confirmou health, model info, HTML/JS, chamada de geração e determinismo para seed fixa. As 14 amostras reservadas obtiveram 0 aprovações automáticas, portanto o candidato não foi promovido. Veja [relatório V5.6](V5.6_FINE_TUNING_MISSOES.md). Docker não foi reconstruído nesta etapa.


## Atualização V5.9 — modo experimental MiniGPT V5

A rota `POST /api/v1/missions/generate/transformer-v5-experimental` usa por padrão o candidato `artifacts/v5/mission_distillation/v58_distillation_lr1e4_run02/checkpoint_best.pt`. Ela gera o texto com decodificação autoregressiva livre e não chama o Planner V2, o realizador simbólico nem fallback para compor os campos. A resposta inclui `fonte=transformer`, texto neural bruto, status de validação, metadados do checkpoint e `selecao_candidatos`.

A seleção faz até oito tentativas com sementes derivadas deterministicamente da seed solicitada e encerra na primeira candidata aceita. O contexto é escolhido pela seed entre contextos de treino compatíveis com a tripla tema/tipo/dificuldade. A seleção consulta exclusivamente `split=train` da Gold; combinação sem suporte retorna erro 422, sem mudar parâmetros. `GET /api/v1/model/info` traz arquitetura, parâmetros, caminho e SHA-256 do checkpoint, modo de decodificação e rótulo experimental.

A aprovação automática significa apenas que os verificadores existentes aceitaram a estrutura e suas âncoras. Não significa qualidade narrativa revisada por pessoa. O V5 continua experimental; o endpoint `/api/v1/missions/generate` e o motor oficial não foram substituídos.
