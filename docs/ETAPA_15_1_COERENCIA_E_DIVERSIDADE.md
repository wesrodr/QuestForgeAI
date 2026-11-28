# QuestForgeAI — Etapa 15.1: coerência contextual e diversidade narrativa

Data de execução: 28/11/2026. A etapa foi implementada localmente, sem chamadas a serviços externos, sem acesso ao conjunto reservado e sem alteração do checkpoint, dataset ou arquitetura neural.

## Resumo executivo

A alteração corrigiu vazamento de contexto originado tanto por campos avançados residuais preenchidos pelo botão de exemplo quanto pela seleção simbólica de perfil/risco/alvo sem vínculo suficientemente forte com a descrição. O planejador passou a compor um plano com fatos ligados, e o realizador recebe esse plano sem selecionar novos eventos ou entidades. O parser foi ampliado para descoberta com objeto sem artigo, perda de entidades, pessoa que não retornou, disputa, tentativa de pressão e voz passiva. Perfis e quadros são escolhidos a partir do tema/universo declarado; palavras da descrição não ativam um universo alheio.

O resultado é misto. A bateria de Futebol melhorou fortemente em diversidade e aderência ao tipo. A bateria geral preservou muito melhor as entidades descritas e respeitou os tipos, mas a métrica de repetição de esqueletos piorou porque pedidos repetidos com o mesmo acontecimento agora permanecem ancorados nesse acontecimento. Isso é uma limitação relevante e impede afirmar que a diversidade geral foi resolvida.

## Diagnóstico e causas-raiz

### Caso Corredor

O payload histórico integral do usuário não foi registrado, então não é possível provar qual campo originou a referência submarina observada. Foi feita uma reprodução controlada pela API antiga com dois payloads, preservados em artifacts/etapa_15_1_2026-11-28/corredor_api_baseline.json. Sem universo/restrições adicionais, a versão antiga preservava a frase no CONTEXTO, mas produzia um objetivo procedural genérico sobre interromper um serviço. Com os campos ainda preenchidos pelo botão de exemplo — universo de civilização submarina com cristais e restrições sobre cristal/habitat — a API antiga gerou navegadora subaquática, cristal e habitat na missão de Corredor. Portanto, os campos enviados explicam a reprodução contaminada; a origem histórica exata permanece desconhecida.

Causas comprovadas no fluxo antigo: o formulário mantinha campos avançados do exemplo quando o usuário alterava os campos principais; e o gerador permitia que descrição, universo, restrições e tema influenciassem seleção de perfil sem a precedência explícita do evento. O contexto então era tratado de modo superficial. Não há evidência de estado global escondido no motor: cada chamada usa RNG local e o gerador não guarda a solicitação anterior.

### Repetição em Futebol

A execução pareada antiga produziu o mesmo conflito “a equipe perdeu acesso ao equipamento” nas 100 entradas de Futebol, com 91/100 alvos centrais classificados como equipamento e apenas 1 conflito distinto. As intenções/tipos variavam, mas o componente simbólico reutilizava a mesma relação evento/risco e derivava objetivos genéricos. O checkpoint e a dimensão do planejador neural são os mesmos antes/depois; portanto, a causa principal evidenciada é a seleção/composição simbólica e a baixa variedade de quadros, não uma atualização de pesos. A máscara de intenções por tipo também não era realizada de forma fiel para Sabotagem.

O perfil sport tinha exemplos concentrados em eventos de equipe e objetos de jogo. Foram adicionados quadros causais com diferentes papéis e conflitos esportivos; isso amplia a amostragem sem criar missões finais prontas.

## Correções

- O frontend limpa valores de universo/restrições que foram preenchidos automaticamente pelo exemplo quando o usuário modifica tema, tipo, dificuldade ou descrição; valores avançados que o usuário edita são preservados. Limpar e reabrir histórico também atualizam o estado do formulário.
- O interpretador separa domínio selecionado de palavras mencionadas. O universo explícito ou tema seleciona contexto; descrição e restrições não ativam por si só um perfil de outro universo.
- backend/hybrid/semantic_planner.py extrai entidades e acontecimentos e compõe alvo, objetivo, obstáculo, sucesso, recompensa e título a partir de relações comuns. Mantém descrição bruta no contexto e um fallback neutro para temas livres.
- Os tipos conhecidos continuam usando o planejador v2 com 3.850 parâmetros. A semântica aplica o rótulo neural compatível ao tipo; Sabotagem se realiza como ação de sabotar, mantendo o rótulo interno v2. Tipos livres continuam aceitos; mediação comunitária é reconhecida como negociação.
- O realizador usa o plano aprovado, preserva os fatos, aplica variação local por seed e não escolhe outra entidade. Em pedidos em lote, quadros usados são excluídos localmente enquanto houver alternativas.
- backend/hybrid/world_knowledge.json agora contém 59 quadros causais em 15 domínios. O perfil esportivo tem quadros de arbitragem, dirigentes, torcida, contratos, lesões, disputas e outros acontecimentos, sem proibir equipamentos quando cabíveis.
- A validação semântica registra validade separada das validações estrutural e causal formal. São verificadas preservação da solicitação, descrição, entidades, tipo de ação, universo e restrições detectáveis; ela não certifica compreensão universal.
- A API rejeita saídas invalidadas pelo verificador semântico.

## Metodologia reproduzível

Versão de referência anterior: commit ecc467aaa8f88be1def0fef0ee48c435a588d9ac. Checkpoint em ambas as execuções: checkpoints/hybrid/narrative_planner_best_v2.pt, SHA-256 a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8. Cada solicitação usa uma seed declarada; as gerações malsucedidas permaneceriam no denominador. Foram executadas 100 solicitações gerais (10 cenários × 10 seeds) e 100 solicitações Futebol (10 tipos × 10 seeds, cinco sem e cinco com descrição para cada tipo), antes e depois: 400 gerações comparativas. Nenhum dataset ou split de teste foi carregado.

Os critérios foram fixados no script artifacts/etapa_15_1_2026-11-28/evaluate_paired.py:

- Entidade central: plan.target normalizado antes da realização.
- Conflito/objetivo/título distintos: quantidade de strings normalizadas exatamente distintas; isso não é juízo semântico humano.
- Esqueleto: intenção do plano + categoria do acontecimento + alvo central normalizado. Repetição = 100 × (pedidos − esqueletos distintos) / pedidos. Uma repetição idêntica de fato descrito é contada como repetição mesmo quando respeita fielmente o pedido.
- Equipamento central/incidental: busca por termos explícitos de equipamento, placar, painel, uniforme e instrumento; o marcador não mede todos os sinônimos.
- Âncora da descrição no objetivo: pelo menos um substantivo informativo do extrator aparece no objetivo; é heurística lexical.
- Aderência ao tipo: rubrica lexical fixa no script; tipos personalizados sem classe conhecida ficam fora do denominador.

Esses critérios permitem comparação consistente, mas não substituem revisão humana nem medem qualidade gramatical de forma abrangente.

## Comparação automatizada

Cada valor “válido” abaixo é contagem em 100 solicitações, exceto quando indicado. O validador semântico novo não existia na linha de base; por isso o valor anterior é “não medido”, não zero.

| Métrica | Geral antes | Geral depois | Futebol antes | Futebol depois |
|---|---:|---:|---:|---:|
| Gerações concluídas | 100 | 100 | 100 | 100 |
| Validação estrutural | 100 | 100 | 100 | 100 |
| Validação causal formal | 100 | 100 | 100 | 100 |
| Validação semântica interna | não medida | 100 | não medida | 100 |
| Descrição preservada no contexto | 90/90 | 90/90 | 50/50 | 50/50 |
| Âncora da descrição no objetivo | 1/90 | 90/90 | 0/50 | 49/50 |
| Aderência lexical ao tipo | 29/100 | 100/100 | 20/90 | 90/90 |
| Conflitos distintos | 22 | 10 | 1 | 24 |
| Objetivos distintos | 41 | 14 | 10 | 82 |
| Alvos centrais distintos | 36 | 12 | 9 | 77 |
| Títulos distintos | 74 | 14 | 31 | 80 |
| Esqueletos distintos | 48 | 14 | 18 | 80 |
| Repetição pelo critério de esqueleto | 52% | 86% | 82% | 20% |
| Alvos centrais classificados como equipamento | 14 | 10 | 91 | 3 |
| Textos com menção a equipamento | 22 | 10 | 96 | 6 |

A generalização para descrições gerais mostra o principal compromisso: a ancoragem correta melhorou de 1 para 90, mas conflitos, objetivos, alvos e esqueletos distintos caíram porque as mesmas dez narrativas descritas foram repetidas dez vezes e a implementação preserva o acontecimento informado em vez de inventar novos fatos. A repetição de 86% não deve ser ocultada nem interpretada como ganho de diversidade. Para Futebol, a queda de equipamento central (91 para 3) não resulta de uma proibição: placar e equipamento aparecem quando os quadros os justificam. A diversidade subiu em conflitos (1 para 24), objetivos (10 para 82) e esqueletos (18 para 80).

Frequências de alvos, conflitos, objetivos, títulos e quadros estão integralmente em comparison_metrics.json. Os 200 textos antigos e 200 textos novos estão em baseline_generations.jsonl e post_generations.jsonl; baseline_manifest.json registra hash de checkpoint, commit e hashes das fontes de referência.

## Generalização e revisão humana

Dez sondagens inéditas, sem usar o teste reservado, cobriram Hospital, Pirataria, Escola, fantasia medieval, transporte público, Festival, arquipélago orbital personalizado, ateliê, esportes de inverno e mediação entre comunidades. Resultado automático: 10/10 concluídas, 10/10 estruturais, 10/10 causais e 10/10 semânticas. Foram revisadas nos arquivos generalization_probes.json e generalization_review.json.

A inspeção levou a três correções extras: extrair objetos sem artigo em descobertas; preservar entidade e alvo em perda/desaparecimento; reconhecer verbos de reivindicação/disputa e voz passiva; reconhecer tipo livre de mediação. Ainda restam limites: por exemplo, “Esportes de inverno” selecionou quadro de torcida/gestão de clube do perfil amplo sport, algo apenas parcialmente específico ao subtema; e o extrator não compreende toda construção do português. “Validação semântica válida” significa que as regras implementadas passaram, não que a missão foi semanticamente perfeita.

Cinco saídas atuais, sem edição manual, estão em artifacts/etapa_15_1_2026-11-28/five_samples.txt e em container_generations.json. A comparação local/container, com o mesmo checkpoint, seeds e payloads, coincidiu em 5/5 respostas completas, registrada em local_container_parity.txt.

## Testes, Docker e interface

A suíte completa local executou 107 testes: 106 passaram e 1 foi ignorado (dependência opcional/API local). Os testes incluem rotinas sintéticas minúsculas de treinamento em diretórios temporários; não houve treinamento definitivo nem alteração do checkpoint. Os seis testes da API passaram na imagem final. Node --check frontend/assets/app.js passou.

Docker Compose validado. Imagem final questforgeai:etapa15, ID sha256:4f044bcc3b0b52e4a485a3d79095633892f3310e3f9f3d275b2efcd5ebb1e4e8, tamanho 315.872.386 bytes. Serviços da API e gateway ficaram saudáveis, em CPU. Cinco solicitações reais retornaram oito campos. O serviço CLI foi executado offline; sua saída está em cli_sample.txt. O frontend e seus arquivos app.js e styles.css retornaram HTTP 200; o script JS passou na verificação de sintaxe.

O container não conseguiu conectar a 1.1.1.1:443; connect_ex retornou 101. A imagem e containers atuais usam rede interna/egress filtrado. Checkpoint no host e container manteve SHA-256 a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8. Os logs, status, health, hashes e testes API estão no diretório de artefatos.

O navegador CUA não estava disponível nesta sessão (resposta “browser access host unavailable”). Assim, não foi possível verificar interação visual real, downloads, histórico/cópia por clique, responsividade em viewport móvel ou console DevTools. A validação HTTP dos ativos não substitui esses testes de interface.

## Comandos PowerShell

Iniciar e deixar a interface/API locais acessíveis:

    $docker='C:\Users\wesle\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe'; & $docker compose up -d questforge-api questforge-local-gateway

Gerar uma missão pela API local com seed repetível:

    $body=@{tema='Festas';tipo='Investigação';dificuldade='Média';descricao='A organização perdeu a lista de fornecedores horas antes da festa.';seed=15116;quantidade=1} | ConvertTo-Json -Depth 6; Invoke-RestMethod http://localhost:8000/api/v1/missions/generate -Method Post -ContentType 'application/json; charset=utf-8' -Body ([System.Text.Encoding]::UTF8.GetBytes($body)) | ConvertTo-Json -Depth 10

Abrir a interface: Start-Process http://localhost:8000

## Parecer

O QuestForgeAI está tecnicamente integrado à API e ao frontend existente, reproduzível por seed, CPU/offline, e teve queda grande de equipamento injustificado em Futebol. A correção de contaminação contextual e preservação de descrição também tem evidência mensurável. Porém, a diversidade geral em solicitações repetidas com descrição piorou no critério comparativo; certas categorias amplas ainda escolhem quadros excessivamente específicos e a revisão visual no navegador ficou pendente. Portanto, a Etapa 15.1 é funcional, mas não deve ser apresentada como aprovação de qualidade narrativa geral nem como conteúdo pronto para publicação. A integração técnica pode avançar para a Etapa 16 como beta com revisão de missão e mantendo essas limitações explicitadas.

Sugestão de commit: “Aprimora contexto e diversidade narrativa do QuestForgeAI”. Nenhum commit ou push foi executado.

