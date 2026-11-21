# 04 — Arquitetura do sistema

## Organização das pastas

| Caminho | Responsabilidade planejada |
|---|---|
| `backend/model/` | Componentes relacionados à definição do modelo. |
| `backend/training/` | Componentes relacionados à preparação e execução do treinamento. |
| `backend/generation/` | Componentes relacionados à geração de missões com o modelo. |
| `frontend/css/` | Folhas de estilo da interface web. |
| `frontend/js/` | Lógica de interação no navegador e comunicação com o backend. |
| `frontend/assets/` | Recursos estáticos da interface, como imagens. |
| `dataset/` | Local previsto para dados do projeto; ainda vazio. |
| `checkpoints/` | Local previsto para checkpoints do modelo; ainda vazio. |
| `docs/etapas/` | Materiais de apoio organizados por etapa. |
| `docs/imagens/` | Capturas de tela e imagens da documentação. |
| `docs/resultados/` | Materiais e saídas de resultados documentados. |

## Responsabilidade dos módulos

Os diretórios do backend separam modelo, treinamento e geração. O frontend concentra a apresentação e a interação com o usuário. O Flask será a camada planejada para receber solicitações do frontend e encaminhá-las à lógica de geração. Os contratos entre módulos ainda serão definidos.

## Funcionamento planejado do MiniGPT

O projeto prevê um modelo de linguagem de arquitetura MiniGPT baseada em Transformers, condicionado pelas escolhas do usuário para produzir texto de missão. Detalhes como tokenizador, dimensões, quantidade de camadas, contexto, dados e estratégia de treinamento ainda precisam ser especificados. Nenhum modelo foi implementado nesta etapa.

## Comunicação entre backend e frontend

O navegador deverá enviar as escolhas do usuário ao backend por uma interface HTTP servida pelo Flask. O backend deverá processar a solicitação e retornar o texto gerado para exibição. Rotas, formatos de requisição e resposta, validação e tratamento de erros serão documentados quando definidos e implementados.

## Fluxo planejado de geração das missões

1. O usuário informa escolhas na interface.
2. O frontend envia os dados ao backend Flask.
3. O backend prepara a entrada segundo o formato que vier a ser definido.
4. O modelo gera uma missão.
5. O backend devolve o resultado.
6. O frontend apresenta a missão ao usuário.

Este fluxo descreve a arquitetura pretendida; ainda não foi executado ou testado.
