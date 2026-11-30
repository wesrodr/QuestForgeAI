# Fase 4 ? Prot?tipo do realizador V4-A

Foi acrescentado `backend/neural_generate.py` como caminho experimental, sem integrar a API de produ??o. Ele recebe um prompt de plano, `request`, seed e estrat?gia (`integral` ou `fieldwise`), retorna `source="transformer"`, texto bruto, campos, contagem de tokens, lat?ncia e erros. N?o h? fallback simb?lico silencioso.

A decodifica??o por campo for?a os r?tulos estruturais existentes e interrompe cada valor no newline; isso garante apenas o formato. Os validadores adicionais verificam estrutura, r?tulos, padr?es gramaticais simples e ?ncoras lexicais do plano. A rela??o lexical da recompensa ? apenas diagn?stica, porque v?nculo causal n?o exige repeti??o de palavras. Esses filtros s?o heur?sticos e n?o substituem avalia??o sem?ntica ou revis?o humana.

Em avalia??o qualitativa, o formato por campo gerou valores como nomes de temas dentro de campos narrativos, embora o lint estrutural os aprovasse. O parser e o prot?tipo foram corrigidos para separar `schema_valid` de `accepted`; aprova??o estrutural n?o ? suficiente.

**Decis?o:** manter o prot?tipo fora da API. A qualidade narrativa n?o alcan?ou o crit?rio de integra??o.
