# QuestForgeAI — Etapa 15: frontend local integrado

Data: 28/11/2026.

## Tecnologia e arquitetura

O diretório `frontend/` contém HTML acessível, CSS responsivo e JavaScript moderno sem bibliotecas externas. O frontend existente estava vazio; foi escolhida implementação estática para manter o bundle simples e sem dependências de instalação. Não foram adicionados pacotes NPM, servidor de desenvolvimento ou arquivos de lock. Nenhuma fonte, imagem, ícone, API, analytics ou serviço remoto é consultado no runtime. A fonte usa a pilha tipográfica do sistema.

O navegador acessa `http://localhost:8000`. O gateway da Etapa 14 serve `/`, `/index.html` e uma lista fechada de ativos locais (`/assets/app.js`, `/assets/styles.css`, `/assets/questforge-mark.svg`). As demais rotas passam pelo gateway ao backend interno: `/health`, `/api/v1/model/info`, `/api/v1/missions/generate` e `/openapi.json`. O serviço API continua sem porta publicada, o gateway só publica no loopback, a API permanece em rede interna, o gateway bloqueia egress externo e o CLI mantém `network_mode: none`. Os arquivos estáticos recebem CSP com `connect-src 'self'`, `X-Content-Type-Options` e `Referrer-Policy`.

## Funcionalidades

- Navegação: Gerador, Histórico e Sobre o modelo; disponibilidade vem de `GET /health`, sem estado online fictício.
- Formulário: tema e tipo livres, sugestões que não restringem os valores, dificuldade `Fácil/Média/Difícil`, descrição de até 2.000 caracteres, universo de até 500, restrições de até 1.000, quantidade de 1 a 5 e seed inteira de 0 a 9.223.372.036.854.775.807. A seed é lida e serializada sem perder precisão além de `Number.MAX_SAFE_INTEGER`.
- Resultados: oito campos, seed, estratégia/avisos/metadados da resposta real, copiar missão ou campos, exportar TXT/JSON por missão ou lote, repetir seed e criar nova variação.
- Histórico: `localStorage` local, máximo de 50 registros, pesquisa por título/tema, filtro por dificuldade, reabertura, exportação individual, exclusão e limpeza geral com confirmação. Falha de armazenamento não interrompe a geração.
- Sobre: obtém versão, estratégia, dispositivo, parâmetros e status via endpoint real; informa limitações e necessidade de revisão humana.
- Acessibilidade: idioma `pt-BR`, labels, foco, navegação por teclado, alertas, contraste, skip link e preferência por movimento reduzido. CSS usa breakpoints em 760 e 430 px.

## Docker e execução

Imagem: `questforgeai:etapa15`, ID `sha256:b2c3fb4a1d81d088dad4dd3bea7d63eed7e290e45e42b929935cdcd3338cde50`, tamanho 315.788.630 bytes. Python 3.12.12, PyTorch CPU 2.14.1+cpu e mesmas dependências fixadas na etapa anterior. Frontend estático foi incluído por `COPY frontend/`; `.dockerignore` deixa de ignorar esse diretório e continua excluindo `dataset/`, `artifacts/`, corpus, `.git`, backups e demais artefatos. Nenhuma dependência de frontend foi adicionada.

```powershell
$docker = 'C:\Users\wesle\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe'; & $docker compose build
$docker = 'C:\Users\wesle\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe'; & $docker compose up -d questforge-api questforge-local-gateway
Start-Process http://localhost:8000
Invoke-RestMethod http://localhost:8000/health | ConvertTo-Json -Depth 5
$body = @{ tema = 'Fantasia medieval'; tipo = 'Exploração'; dificuldade = 'Fácil'; seed = 2501 } | ConvertTo-Json -Depth 8; Invoke-RestMethod http://localhost:8000/api/v1/missions/generate -Method Post -ContentType 'application/json; charset=utf-8' -Body $body | ConvertTo-Json -Depth 12
$body = @{ tema = 'Festas e festivais'; tipo = 'Organização'; dificuldade = 'Média'; quantidade = 5; seed = 2600 } | ConvertTo-Json -Depth 8; Invoke-RestMethod http://localhost:8000/api/v1/missions/generate -Method Post -ContentType 'application/json; charset=utf-8' -Body $body | ConvertTo-Json -Depth 12
$docker = 'C:\Users\wesle\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe'; & $docker compose logs -f questforge-api questforge-local-gateway
$docker = 'C:\Users\wesle\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe'; & $docker compose down
```

CLI preservada: `docker compose --profile cli run --rm questforge-ai --tema "Futebol" --tipo "Investigação" --dificuldade "Média" --seed 15021`.

## Testes e evidências

- `node --check frontend/assets/app.js`: aprovado; `docker compose config --quiet`: aprovado; build e healthcheck dos dois serviços aprovados.
- Acesso ao HTML, JS e CSS: HTTP 200 com tipos/charset corretos; endpoint de health: `ok`, CPU, checkpoint e base local carregados.
- Chrome: página real carregada na mesma origem; status real; geração de duas missões; registro no histórico local; pesquisa por título, reabertura e seção Sobre exibindo 3.850 parâmetros/CPU; formulário vazio mostra erro compreensível.
- API: sete cenários, 7/7 atendidos, 7/7 com validação estrutural e sinal causal verdadeiros; seed repetida reproduziu a resposta; lote de cinco retornou seeds sequenciais; requisição inválida retornou 422. Requisições e respostas estão em `../artifacts/etapa_15_2026-11-28/http_scenarios.json`; lote e dados de execução estão nos arquivos adjacentes.
- Suite existente no host: 92 executados, 91 aprovados, 1 ignorado (testes de API dependem das bibliotecas no container). Testes de API no container: 6 aprovados. A suite executa alguns treinos sintéticos curtos em temporários; nenhum treinamento definitivo foi iniciado.
- CLI existente: geração real com código de saída zero na rede `none`.
- Rede externa: a conexão direta do backend a `1.1.1.1:443` retornou network unreachable; tentativa do gateway expirou. Conteúdo e chamadas browser são same-origin e CSP restringe `connect-src` a `'self'`.
- Checkpoint: SHA-256 `a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8`, preservado.

## Limitações e verificações pendentes

A inspeção visual ocorreu em Chrome desktop. Breakpoints mobile/tablet foram revisados no CSS, mas não houve teste visual em dispositivo de largura móvel. Não foi feito um dump do console DevTools. Exportações TXT/JSON são implementadas com `Blob`/download UTF-8; o clique de download não foi executado porque o navegador grava na pasta Downloads fora do workspace permitido. O indicador consome `/health` real; não paramos o backend enquanto havia uma entrada manual em andamento no navegador. Também não foi guardada captura de tela: a janela do Chrome continha texto digitado manualmente e não foi apropriado gravá-lo em um artefato.

Os exemplos de missão continuam com qualidade narrativa variável. As contagens de validação refletem validadores formais, não avaliação humana de coerência. A UI não apresenta métricas inventadas e recomenda revisão humana. A porta é apenas loopback; não há autenticação nem integração remota, e uma interface servida por outra origem precisaria CORS restrito ou proxy same-origin.
