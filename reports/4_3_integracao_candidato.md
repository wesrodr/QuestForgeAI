# Fase 3 — Integração do candidato atual

O modo MiniGPT V5 experimental carrega Run02, época 1, em `artifacts/v5/mission_distillation/v58_distillation_lr1e4_run02/checkpoint_best.pt`. SHA-256: `6d8054f2cf90a933d7e657ce2c6af8b4f501ec6b6bda8aa5c763b439262879b1`.

A rota usa geração neural livre. Não chama Planner V2, motor combinatório nem fallback simbólico para escrever campos. O gerador oficial continua como padrão. O contexto é selecionado deterministicamente somente entre registros `train` que suportam tema, tipo e dificuldade; as 60 combinações oficiais têm cobertura. Registros são filtrados pelo split antes da desserialização. Contexto manual é recusado no modo experimental; combinação sem suporte retorna erro explícito.

O endpoint de informações expõe arquitetura, 6.975.488 parâmetros, caminho e hash do checkpoint, modo de decodificação e status experimental. A resposta traz `fonte=transformer`; a interface distingue aceitação estrutural de qualidade narrativa.

Validação: 22 testes específicos do runtime passaram na execução final. API real respondeu HTTP 200 para model info e geração. A mesma seed reproduziu texto, contexto e sementes candidatas; a duração varia. Uma aceitação automática isolada não é evidência de qualidade narrativa.

Dados: [`4_3_integracao_candidato.json`](4_3_integracao_candidato.json).
