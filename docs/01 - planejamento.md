# 01 — Planejamento

## Objetivo do QuestForge

Desenvolver um sistema acadêmico de IA generativa capaz de criar missões para jogos a partir das escolhas e orientações fornecidas pelo usuário.

## Problema que o projeto pretende resolver

A criação manual de missões exige elaborar objetivos, contexto e acontecimentos coerentes com as preferências de cada jogador. O QuestForge pretende investigar como gerar propostas de missões condicionadas por essas escolhas, apoiando a criação de conteúdo narrativo para jogos.

## Funcionamento esperado

O usuário fornecerá escolhas ou parâmetros relacionados à missão em uma interface web. O frontend encaminhará esses dados ao backend Flask. O backend deverá preparar a entrada para o modelo MiniGPT, executar a geração e devolver o texto produzido para apresentação ao usuário. Esse fluxo é planejado e ainda não foi implementado.

## Tecnologias previstas

- Python 3.15.2
- PyTorch 2.14.1 e CUDA 13.0
- GPU NVIDIA GeForce GTX 1650 com 4 GB de VRAM
- MiniGPT baseado em Transformers
- Flask
- HTML, CSS e JavaScript

Essas informações representam o contexto técnico declarado para o projeto, não uma verificação realizada nesta etapa.

## Arquitetura planejada

Aplicação web com frontend separado do backend. O backend concentrará os módulos de modelo, treinamento e geração; o Flask fará a comunicação HTTP com a interface. Dataset e checkpoints terão diretórios próprios. Os detalhes estão em [04 - arquitetura_do_sistema.md](04%20-%20arquitetura_do_sistema.md).

## Cronograma de desenvolvimento

Cronograma preliminar, sujeito a ajustes conforme o andamento e as exigências da disciplina:

1. Preparar e documentar o ambiente e o escopo.
2. Estudar e registrar a fundamentação teórica com base no material da disciplina.
3. Definir a arquitetura e os critérios do projeto.
4. Planejar e preparar o dataset.
5. Projetar e implementar o modelo e o processo de treinamento.
6. Implementar a geração de missões.
7. Desenvolver a interface e integrar frontend e backend.
8. Executar testes, analisar resultados e revisar a documentação.
9. Preparar a entrega acadêmica.

Não foram definidas datas nem estimativas de duração.

## Etapas do projeto

As seções correspondentes estão preparadas no [diário de desenvolvimento](03%20-%20diario_de_desenvolvimento.md). Uma etapa só deverá ser registrada como concluída após sua execução; testes e resultados devem refletir observações reais.
