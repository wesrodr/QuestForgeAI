# Fase 4/5 ? Avalia??o comparativa

- N=32; amostragem: primeiras solicita??es sint?ticas reservadas.
- Refer?ncias: dados sint?ticos em fam?lias de contexto fora do treino; conjunto autoral de teste (50) permaneceu fechado.
- As sa?das neurais n?o usaram fallback. ?Schema lint? avalia formato e regras lexicais limitadas, n?o qualidade sem?ntica.

## Resumo

- **official:** v?lidas 32/32; causal 32/32; sem?ntica 32/32; textos distintos 32/32.
- **combinatorial:** v?lidas 32/32; causal 32/32; sem?ntica 32/32; textos distintos 32/32.
- **integral:** schema lint antes do guard 27/32; passa as tr?s ?ncoras lexicais 0/32; distintos 32/32; lat?ncia m?dia 4.936s; fallback 0.
- **fieldwise:** schema lint antes do guard 32/32; passa as tr?s ?ncoras lexicais 6/32; distintos 32/32; lat?ncia m?dia 0.919s; fallback 0.

A revis?o qualitativa encontrou incoer?ncia grave apesar da diversidade e do lint estrutural; estes n?meros n?o justificam integra??o. Sa?das cruas, seeds e estat?sticas est?o neste JSON.
