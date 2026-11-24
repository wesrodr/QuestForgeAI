# QuestForge

## Descrição

QuestForge é um projeto acadêmico de Inteligência Artificial Generativa para criar missões de jogos com base nas escolhas fornecidas pelo usuário.

## Objetivo acadêmico

Organizar e desenvolver, de forma documentada, um sistema experimental que explore fundamentos de redes neurais e Transformers em uma tarefa de geração de texto para jogos.

## Tecnologias previstas

- Python 3.15.2
- PyTorch 2.14.1 com CUDA 13.0
- NVIDIA GeForce GTX 1650 com 4 GB de VRAM
- Arquitetura MiniGPT baseada em Transformers
- Flask para comunicação entre backend e frontend
- HTML, CSS e JavaScript no frontend

As versões e a disponibilidade do ambiente foram informadas para o projeto; ainda não foram verificadas nesta etapa.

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

- **Dataset:** Concluído em `dataset/quests.txt` com 150 missões originais em português (47.311 caracteres), estruturadas em 9 tags canônicas.
- **Tokenizador:** Implementado e validado em `backend/training/tokenizer.py` (tokenização por caracteres do zero, `vocab_size = 64`, 9 testes unitários aprovados em `backend/training/test_tokenizer.py`).
- **Auditoria de Dados:** Concluída para fontes externas (LIGHT-Quests, Värtinen et al., Torchlight II e WoW).
- **Guia de Continuidade (Handoff):** Documentado em detalhe em [`docs/HANDOFF_PROJETO_QUESTFORGE.md`](docs/HANDOFF_PROJETO_QUESTFORGE.md).
- **Próximas etapas:** Implementação da arquitetura Transformer / MiniGPT (`backend/model/`), treinamento e geração.
