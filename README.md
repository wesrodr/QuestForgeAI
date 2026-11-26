# QuestForge

## Descrição

QuestForge é um projeto acadêmico de Inteligência Artificial Generativa para criar missões de jogos com base nas escolhas fornecidas pelo usuário.

## Objetivo acadêmico

Organizar e desenvolver, de forma documentada, um sistema experimental que explore fundamentos de redes neurais e Transformers em uma tarefa de geração de texto para jogos.

## Ambiente observado

- Python 3.14.4
- PyTorch 2.14.1+cu130
- NVIDIA GeForce GTX 1650 com 4 GB de VRAM
- Arquitetura MiniGPT baseada em Transformers
- Flask para comunicação entre backend e frontend
- HTML, CSS e JavaScript no frontend

O Python global e CUDA foram verificados. O `.venv` existente aponta para Python 3.15.2 em um caminho inacessível; não foi recriado.

## Estrutura do projeto

```text
QuestForgeAI/
├── backend/
│   ├── model/
│   ├── training/
│   └── generation/
├── frontend/
│   ├── css/
│   ├── js/
│   └── assets/
├── dataset/
├── checkpoints/
├── docs/
│   ├── etapas/
│   ├── imagens/
│   ├── resultados/
│   ├── 01 - planejamento.md
│   ├── 02 - fundamentacao_teorica.md
│   ├── 03 - diario_de_desenvolvimento.md
│   ├── 04 - arquitetura_do_sistema.md
│   ├── 05 - testes_e_resultados.md
│   └── 06 - referencias.md
├── requirements.txt
└── README.md
```

## Situação atual

- **Dataset:** 500 missões em `dataset/quests.txt`, sem títulos repetidos, com distribuição equilibrada por tema/tipo e 157 caracteres compatíveis com o tokenizador.
- **Divisão:** manifesto agrupado por famílias em `dataset/splits_manifest.json` (400 treino, 50 validação, 50 teste). O carregador de treinamento não expõe o conjunto de teste.
- **Modelo:** MiniGPT, treinamento, geração e checkpoints implementados. Os dez checkpoints existentes usam vocabulário legado de 64 caracteres e não devem ser migrados.
- **Continuidade:** Consulte [`docs/CONTEXTO_QUESTFORGE.md`](docs/CONTEXTO_QUESTFORGE.md) para o estado técnico, resultados, configuração sugerida e comandos.
- **Testes:** `python backend/tests/test_prepare_data.py` e `python -m unittest discover -s backend/tests -v`.
- **Próxima etapa:** Revisar e, em execução futura, iniciar treinamento do zero e avaliar uma única vez no conjunto de teste.
