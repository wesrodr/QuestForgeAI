# Etapas 23 e 24 — especialização neuro-simbólica e entrega local

Data: 29/11/2026

## Decisão de produção

O gerador local principal é o sistema neuro-simbólico v2. O checkpoint oficial
`checkpoints/hybrid/narrative_planner_best_v2.pt` contém o planejador MLP de
3.850 parâmetros. Ele prevê uma intenção narrativa; o tipo de missão restringe
as intenções permitidas, e os componentes simbólicos selecionam relações e
elementos, validam o plano e realizam os oito campos. A prosa não é gerada pelo
Transformer nem exclusivamente pela rede neural. V3 e V4 permanecem
experimentais; V4 não foi promovida após os resultados da Etapa 22.

O hash SHA-256 do checkpoint antes da imagem, dentro do container e no host
coincide: `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`.
Ele foi carregado em CPU, em modo de avaliação. Não houve treino, atualização
de pesos, alteração de tokenizer ou uso dos conjuntos reservados.

## Domínio e integração

Opções oficiais são Fantasia, Medieval, Ficção científica e Futurista;
Exploração, Combate, Investigação, Sobrevivência e Diplomacia e intriga social;
Fácil, Médio e Difícil. São 60 combinações. Frontend e API validam o domínio e
devolvem HTTP 422 para valores externos, em vez de convertê-los em silêncio.
Descrição, universo, restrições, quantidade e seed continuam disponíveis. A
base simbólica ganhou perfis composicionais distintos para os quatro temas;
eles são fragmentos causais combináveis, não missões completas de resposta.

Os dados de treinamento originais e históricos foram preservados. A inferência
não carrega dataset ou corpus bruto. O Byte-BPE e os Transformers autorais V3/V4
não são componentes da inferência v2.

## Avaliação automatizada

O lote primário contém as 60 combinações × 3 seeds = 180 pedidos, repetidos
antes e depois com o mesmo checkpoint e entradas. O baseline anterior não
aceitava a grafia oficial “Médio”: 60 pedidos nessa dificuldade falharam antes
da geração; os 120 pedidos Fácil/Difícil foram estruturalmente válidos. Por
isso, a comparação justa de diversidade usa somente esses mesmos 120 pedidos:

| Medida | Baseline pareado (Fácil/Difícil) | Final pareado (Fácil/Difícil) |
|---|---:|---:|
| Solicitações | 120 | 120 |
| Estruturalmente válidas | 120 | 120 |
| Textos distintos | 49 | 92 |
| Esqueletos distintos (perfil, frame, intencao) | 7 | 47 |
| Textos repetidos dentro do lote | 71 | 28 |

Na matriz final completa, o planejador treinado teve 180/180 estruturas
completas, 180/180 aprovadas pelos validadores causal e semântico automáticos,
140 textos distintos, 44 titulos distintos, 48 esqueletos distintos e 40 repetições. A distribuição
foi uniforme no tamanho dos grupos: cada tema 45/45, cada tipo 36/36 e cada
dificuldade 60/60 passou pelos validadores automáticos. Latência média medida
no processo local: 0,00275 s por missão. Esses sinalizadores não são uma nota
humana e não provam qualidade narrativa.

Comparação de participação do planejador, com os mesmos pedidos e seeds:

| Modo | Estruturas válidas | Textos distintos | Esqueletos distintos | Repetições |
|---|---:|---:|---:|---:|
| Checkpoint treinado | 180/180 | 140 | 48 | 40 |
| Mesma arquitetura com pesos aleatórios | 180/180 | 144 | 43 | 36 |
| Seleção uniforme de intenção | 180/180 | 120 | 32 | 60 |

As intenções do checkpoint coincidiram com o modo de pesos aleatórios em
155/180 casos e com o modo uniforme em 111/180. Assim, a rede influencia a
escolha de intenção (25 e 69 divergências, respectivamente), mas o fato de os
três modos passarem nos mesmos validadores mostra que a estrutura e a maior
parte do conteúdo vêm do mecanismo simbólico. Não se atribui à rede o texto
produzido pelos realizadores.

Todas as 60 combinações repetiram exatamente o texto quando a seed foi
reexecutada; para cada uma das 60 combinações, seeds distintas produziram mais
de uma saída. Quatro casos complementares com descrição, universo e restrições
personalizados foram gerados e registrados; os quatro passaram pelos
validadores. O artefato preserva entradas e respostas brutas.

## Revisão qualitativa

Cinco saídas efetivas estão no fim deste documento. Os exemplos mostram que
descrições e cenários chegam aos campos e que os perfis diferenciam a
ambientação. Também mostram defeitos reais: alguns títulos excedem o limite da
API e são truncados com reticências; a missão futurista de sobrevivência pode
centrar-se em recuperar o módulo em vez de dramatizar diretamente a evacuação;
há fórmulas repetidas de objetivo, obstáculo e recompensa. O validador
semântico atual ainda é permissivo e classifica alguns textos como válidos
mesmo quando a ligação narrativa é fraca. Não se afirma qualidade editorial
apenas com base em 180/180.

Não houve comparação humana cega nem revisão especializada de todos os 180
textos. A generalização personalizada foi sondada com quatro casos, portanto
não mede cobertura ampla de toda descrição livre. Os temas e tipos oficiais
estão cobertos por matriz; restrições complexas, gramática de entidades e
dificuldade continuam com limites.

## Docker e execução

Docker Engine 29.7.2 / Compose 5.3.1; imagem `questforgeai:etapa24`, SHA de
imagem `sha256:9c4586f38fec5bde2a344c30eecdf7c9a9a69ea62470d05d5ea2356e4948487c`,
315.881.207 bytes. A configuração Compose foi validada; imagem construída e
dois serviços iniciados como saudáveis. `GET /health`, `GET /api/v1/model/info`,
`GET /` e `POST /api/v1/missions/generate` foram exercitados. Um tema fora do
domínio recebeu HTTP 422. O checkpoint v2 foi carregado no container em CPU.

Uma geração direta foi executada com `docker run --network none`, sem dataset
ou saída de rede; retornou os oito campos e `[FIM]`. Chamadas repetidas à API
com o mesmo pedido e seed produziram os mesmos campos. A construção da imagem
usou dependências públicas disponíveis/cacheadas; inferência não fez chamadas
externas. O serviço foi deixado ativo em `http://localhost:8000` para a
verificação manual.

Na máquina host, 154 testes foram executados: 153 passaram e um teste da
API ignorado porque FastAPI/Pydantic não estão instalados no Python global. Não
foram instalados pacotes. Os oito testes de API passaram dentro da imagem. A API foi validada em execução no container após
corrigir a importação ausente de `Annotated` em `backend/api/schemas.py`.

## Artefatos e comandos

- Matriz bruta baseline/final, resumos e quatro respostas HTTP: `artifacts/etapa_23_24_2026-11-29/`.
- Construir e iniciar a aplicação (PowerShell, raiz do repositório):
  `docker compose up --build -d`
- Abrir: `http://localhost:8000`
- Logs: `docker compose logs -f`
- Encerrar: `docker compose down`
- Uma geração pela API:
  `Invoke-RestMethod -Uri http://localhost:8000/api/v1/missions/generate -Method Post -ContentType 'application/json' -Body '{"tema":"Futurista","tipo":"Investigacao","dificuldade":"Medio","seed":42,"quantidade":1}'`

## Amostras reais sem edição

### Fantasia — Investigação, Médio, seed 24001

**Título:** Investigar circunstâncias da descoberta dos símbolos novos junto à…

**Contexto:** A curandeira encontrou símbolos novos junto à fonte encantada. Cenário informado: Bosque de um reino mágico.

**Objetivo:** Investigar circunstâncias da descoberta dos símbolos novos junto à fonte encantada e registrar evidências que permitam verificar o que ocorreu. A missão termina quando as evidências sobre circunstâncias da descoberta dos símbolos novos junto à fonte encantada forem registradas e a sequência do acontecimento puder ser verificada.

**Obstáculo:** Os registros sobre os símbolos novos junto à fonte encantada estão incompletos e ainda precisam ser confrontados. Uma informação precisa ser confirmada antes de agir. Restrições: Não danificar a fonte e confirmar as marcas com duas testemunhas.

**Recompensa:** Após a condição de sucesso ser confirmada, as evidências verificadas sobre os símbolos novos junto à fonte encantada são registradas e disponibilizadas às partes envolvidas.

### Medieval — Diplomacia e intriga social, Difícil, seed 24002

**Título:** Negociar um acordo sobre duas cartas com selos diferentes sobre o…

**Contexto:** A mensageira descobriu duas cartas com selos diferentes sobre o limite da vila. Cenário informado: Condado feudal.

**Objetivo:** Negociar um acordo sobre duas cartas com selos diferentes sobre o limite da vila e obter a aceitação registrada dos representantes. A missão termina quando os representantes aceitarem e registrarem os termos de um acordo sobre duas cartas com selos diferentes sobre o limite da vila.

**Obstáculo:** As partes envolvidas discordam sobre as duas cartas com selos diferentes sobre o limite da vila e ainda não aceitaram uma proposta comum. O prazo exige concluir uma etapa intermediária antes da ação final. Restrições: Não declarar culpado sem comparar os registros da corte.

**Recompensa:** Após a condição de sucesso ser confirmada, as partes registram o acordo sobre as duas cartas com selos diferentes sobre o limite da vila e convidam o grupo a acompanhar sua execução.

### Ficção científica — Exploração, Fácil, seed 24003

**Título:** Explorar o local relacionado a uma fissura sob o gelo.

**Contexto:** A geóloga encontrou uma fissura sob o gelo e registrou as coordenadas. Cenário informado: Lua oceânica sob uma crosta de gelo.

**Objetivo:** Explorar o local relacionado a uma fissura sob o gelo, mapear o percurso e registrar os pontos verificados. A missão termina quando a equipe tiver mapeado o local relacionado a uma fissura sob o gelo e registrado os pontos de referência.

**Obstáculo:** O acesso ao local relacionado à fissura sob o gelo não foi verificado por completo. Restrições: Conservar oxigênio suficiente para retornar à sonda.

**Recompensa:** Após a condição de sucesso ser confirmada, a equipe recebe crédito pela rota documentada até uma fissura sob o gelo e pode compartilhar a descoberta.

### Futurista — Sobrevivência, Médio, seed 24004

**Título:** Sobreviver em local seguro.

**Contexto:** A técnica encontrou o módulo de energia desligado durante o bloqueio do distrito. Cenário informado: Uma megacidade cyberpunk.

**Objetivo:** Recuperar o módulo de energia e registrar que os recursos permitem manter o grupo em segurança. A missão termina quando a equipe recuperar o módulo de energia e confirmar que os recursos essenciais continuam disponíveis.

**Obstáculo:** O acesso ao módulo de energia está restrito e a retirada precisa evitar danos. Uma informação precisa ser confirmada antes de agir. Restrições: Manter a rota de evacuação aberta e não expor os dados dos moradores.

**Recompensa:** Após a condição de sucesso ser confirmada, a entrega segura do módulo de energia é registrada e o grupo recebe apoio para a próxima etapa.

### Futurista — Investigação, Médio, seed 9917 (container, rede desativada)

**Título:** Investigar circunstâncias dos termos do contrato de dados.

**Contexto:** Dois bairros recebem versões diferentes do contrato de dados. Uma cláusula automática alterou os termos sem aviso aos usuários.

**Objetivo:** Investigar circunstâncias dos termos do contrato de dados e registrar evidências que permitam verificar o que ocorreu. A missão termina quando as evidências sobre circunstâncias dos termos do contrato de dados forem registradas e a sequência do acontecimento puder ser verificada.

**Obstáculo:** A megacorporação aceita conversar apenas com representantes autenticados. Uma informação precisa ser confirmada antes de agir.

**Recompensa:** Após a condição de sucesso ser confirmada, as evidências verificadas sobre os termos do contrato de dados são registradas e disponibilizadas às partes envolvidas.

## Parecer

A integração técnica local está pronta para demonstração e continuação: frontend/API/gerador/checkpoint funcionam no Docker offline, e a matriz automatizada passa. A prontidão é de MVP controlado, não de publicação autônoma de missões sem revisão. O próximo trabalho de qualidade deve fortalecer a validação semântica e revisar os moldes para reduzir genericidade, truncamento de títulos e desalinhamento entre tipo, evento e objetivo. Treinamento adicional não é indicado para corrigir esses defeitos imediatos; a etapa usou o checkpoint existente e não treinou.

## Fechamento de validação do MVP — Etapa 28

A Etapa 28 avaliou a candidata combinatória com 480 combinações predefinidas inéditas e 60 pedidos sem contexto predefinido. Reprodutibilidade por seed e variação em lotes foram confirmadas, mas a qualidade foi reprovada: amostras apresentaram erros de concordância, ligação causal insuficiente e alvos redundantes; a dificuldade não se refletiu de modo consistente nos campos narrativos. Portanto, o modo combinatório **não foi promovido**. O gerador oficial, a API, a CLI e o frontend permanecem como antes, e Aurora continua experimental. O gate automático foi insuficiente e precisa ser fortalecido antes de qualquer promoção. API/Docker não puderam ser revalidados neste host; não se declara uma implantação nova. O checkpoint oficial foi preservado. Veja [relatório consolidado da Etapa 28](ETAPA_28_VALIDACAO_PROMOCAO.md).
