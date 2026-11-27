# Revisão qualitativa preliminar — Etapa 12

## Amostragem e escopo

Foram selecionadas 30 saídas neurais intactas em `qualitative_review_samples.jsonl`: 10 do grupo A (duas combinações para cada tema conhecido), 14 temas diferentes do grupo B e uma amostra para cada um dos seis universos personalizados do grupo C. O agente fez spot-check textual representativo dos três grupos; não houve avaliação humana externa nem notas de usuário.

## Observações

- A forma do português é legível nos exemplos inspecionados. Verbos no infinitivo, condições passivas de sucesso e concordância dos moldes são estáveis; as condições ficam explícitas.
- Contexto, objetivo, obstáculo e recompensa derivam do mesmo esquema de intenção. Em cenários com descrição, a informação literal fornecida é mantida no contexto e o conflito/objetivo retomam esse evento em termos gerais.
- Nos temas sem descrição, atributos lexicais aparecem como ambientação (por exemplo, tecnologia, fenômenos sobrenaturais, isolamento ou referências históricas). Isso fornece uma ligação temática mínima, não conhecimento detalhado do universo.
- Tipos compostos produzem duas ações distintas e duas condições de conclusão. A frase resultante pode ficar extensa; a recompensa ainda é escolhida pelo objetivo primário.
- Há repetição perceptível de conflitos, obstáculos, recompensas e títulos. A diversidade medida confirma 248 missões distintas (52 duplicatas) e 180 títulos distintos (120 repetições), em 300.
- A missão `Um hospital abandonado onde os relógios param à meia-noite` gerou investigação da causa e coleta de evidência, com registros contraditórios como obstáculo. É coerente com o pedido, mas previsível e não desenvolve personagem, pista concreta ou consequência temática única.
- No cenário de cidade medieval com tecnologia alienígena, atributos históricos e tecnológicos foram combinados no mesmo contexto. A descrição da transmissão e do abastecimento é retomada no plano, porém o cenário híbrido não produz detalhes de facção/tecnologia próprios.
- No pedido de sociedade submarina após catástrofe, a negociação é contextualizada pelo acesso disputado à água e a recompensa pelo acordo. A ligação dos campos é clara, mas o vocabulário é intercambiável com vários outros universos.

## Parecer

A realização procedimental remove as pseudopalavras e as frases corrompidas observadas no MiniGPT, e o validador assegura a estrutura. Ela não transforma o QuestForge em modelo de linguagem aberto: a coerência vem dos quadros simbólicos e tem alcance limitado. A rede melhora a classificação fraca de intenção em validação frente aos baselines simples, mas não melhorou a diversidade textual no lote pareado. Recomenda-se uso em demonstração ou modo experimental e revisão humana antes de qualquer publicação de missões.
