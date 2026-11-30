# QuestForgeAI

Sistema acadêmico local para planejar e gerar missões de RPG a partir de tema, tipo, dificuldade e seed. O backend combina um planejador neural pequeno com conhecimento e validação simbólicos.

## Estado do projeto

**MVP encerrado por enquanto.** A versão padrão usa o planejador neural V2 (3.850 parâmetros) e realização textual simbólica. O Transformer V4-A autoral tem 15.970.048 parâmetros, mas os checkpoints avaliados não produziram missões consistentemente coerentes; ele não foi promovido e não é carregado pela API. O requisito acadêmico de Transformer como gerador textual principal permanece pendente.

O planejador combinatório e o conhecimento Aurora continuam experimentais e não são usados na produção. A qualidade e a diversidade narrativa do motor padrão ainda têm limitações; revise as missões antes de usá-las em publicação.

## Etapas resumidas

| Etapas | Resumo | Registro |
|---|---|---|
| 1–12 | Fundamentos de geração, tokenização, treinamentos iniciais, avaliação e correções do protótipo. | Histórico no [diário](docs/diario_de_desenvolvimento.md) e em `reports/`. |
| 13–17 | Docker, API, frontend e preparação de dados para experimentos. | [Docker](docs/ETAPA_13_DOCKER.md), [API](docs/ETAPA_14_API.md), [frontend](docs/ETAPA_15_FRONTEND.md), [preparação V4](docs/ETAPA_17_5_PREPARACAO_DATASETS_V4.md). |
| 18–24 | Arquiteturas Transformer V3/V4, treino sequencial, avaliações e consolidação do MVP neuro-simbólico. | [Arquitetura V4](docs/ETAPA_18_ARQUITETURA_E_BENCHMARK.md), [treinamento](docs/ETAPA_19_21_TREINAMENTO_V4.md), [avaliação V4](docs/ETAPA_22_AVALIACAO_GENERATIVA_V4.md), [entrega do MVP](docs/ETAPA_23_24_ENTREGA_FINAL.md). |
| 24.1 | Entrada contextual personalizada; melhora estrutural, com diversidade ainda limitada. | [Relatório](docs/ETAPA_24_1_DESCRICOES_PERSONALIZADAS.md). |
| 25–28.1 | Aurora experimental e planejador combinatório. A diversidade aumentou em testes, mas a qualidade narrativa impediu promoção. Aurora ficou fora da produção. | [Validação Etapa 28](docs/ETAPA_28_VALIDACAO_PROMOCAO.md), [qualidade combinatória](docs/ETAPA_28_1_QUALIDADE_COMBINATORIA.md). |
| 30–32 | Realização textual com V4-A, fine-tuning piloto e auditoria dos checkpoints. Os resultados não atenderam aos critérios de qualidade. | [Realização neural](docs/ETAPA_30_REALIZACAO_NEURAL.md), [fine-tuning](docs/ETAPA_31_FINETUNING_V4A.md), [relatório Etapa 32](reports/32_relatorio_final.md). |
| 33 | Candidato de 1.000 missões; 18/20 saídas válidas pelo schema, mas 0/20 passaram o guard de aderência ao plano. | [Ingestão](reports/etapa33_ingestao_candidato.md), [treinamento](reports/etapa33_treinamento.md), [avaliação](reports/etapa33_avaliacao.md). |
| 34 | `dataset2.txt`; 20/20 saídas válidas pelo schema, mas 0/20 passaram o guard de aderência. Nenhuma promoção. | [Ingestão](reports/etapa34_ingestao_dataset2.md), [treinamento](reports/etapa34_treinamento_dataset2.md), [avaliação](reports/etapa34_avaliacao_dataset2.md). |
| 35 | Consolidação, auditoria dos limites, metadados de origem na API e encerramento sem novo treino ou promoção. | [Relatório final](docs/ETAPA_35_CONSOLIDACAO_FINAL.md). |

## Arquitetura atual

- **Planejador neural:** Narrative Planner V2, checkpoint `checkpoints/hybrid/narrative_planner_best_v2.pt`.
- **Composição:** base de conhecimento local, planejadores semântico e causal e validadores.
- **Realização padrão:** simbólica; a API informa isso nos metadados. Não apresentar as saídas como texto produzido pelo Transformer.
- **Transformer V4-A:** ferramenta experimental offline; nenhum candidato aprovado para integração.
- **API:** FastAPI, por padrão em `POST /api/v1/missions/generate`.
- **Interface:** arquivos estáticos em `frontend/`, servidos pelo backend.
- **Dados experimentais:** datasets candidatos, splits e checkpoints de fine-tuning são locais e não necessários para rodar o MVP.

Endpoints úteis:

- `GET /health`
- `GET /api/v1/model/info`
- `GET /api/v1/model/contexts`
- `POST /api/v1/missions/generate`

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

O mesmo conjunto de parâmetros e a mesma seed reproduzem a missão. Seed automática é gerada pela interface. O usuário escolhe tema, tipo e dificuldade; o contexto é resolvido pelo sistema para evitar combinações incompatíveis.

## Executar

### Docker Compose (recomendado)

Requer Docker Desktop com Compose. A partir da raiz do repositório:

```powershell
docker compose up --build -d
docker compose ps
Invoke-RestMethod http://localhost:8000/health
```

Abra <http://localhost:8000>. Para encerrar:

```powershell
docker compose down
```

O build instala dependências locais da imagem; os serviços executam sem acesso externo à rede. A Etapa 35 não conseguiu revalidar Docker porque o executável não estava disponível naquele ambiente.

### Execução local

Com Python compatível e dependências instaladas:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

Acesse <http://127.0.0.1:8000>. Os testes de API precisam das dependências FastAPI/Pydantic instaladas.

## Testes

```powershell
python -m compileall -q backend scripts experiments
python -m unittest discover -s backend/tests -p 'test_*.py' -v
node --check frontend/assets/app.js
```

Na auditoria da Etapa 35: 180 testes executados, 179 aprovados e um ignorado por dependências HTTP ausentes; `compileall` e verificação sintática JavaScript aprovados. API real, navegador e Docker não foram validados naquela execução. Consulte o [relatório final](docs/ETAPA_35_CONSOLIDACAO_FINAL.md) para os limites completos.

## Datasets e Git

`dataset/quests.txt` é o dataset autoral histórico. Os arquivos `dataset/dataset_candidato_1000_missoes.txt` e `dataset/dataset2.txt`, seus splits e os checkpoints experimentais não devem ser adicionados ao Git sem revisão de procedência e licença. Dados de teste permanecem separados. O checkpoint pequeno oficial V2 é necessário para o build Docker e deve acompanhar uma instalação limpa. O `.gitignore` exclui experimentos locais e permite explicitamente esse arquivo.

Antes de enviar alterações, revise `git status` e `git diff`. Não inclua caches, ambientes virtuais, dados brutos, saídas de geração extensas nem checkpoints experimentais. Os 14 resultados `superseded_*` da Etapa 12 foram removidos do índice do Git; as cópias locais são mantidas como arquivo de pesquisa.

## Documentação

- [Relatório de encerramento da Etapa 35](docs/ETAPA_35_CONSOLIDACAO_FINAL.md)
- [Arquitetura](docs/arquitetura_do_sistema.md)
- [Diário de desenvolvimento](docs/diario_de_desenvolvimento.md)
- [Testes e resultados](docs/05%20-%20testes_e_resultados.md)
- [Contexto e handoff do projeto](docs/CONTEXTO_QUESTFORGE.md)
