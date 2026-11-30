# Fase 4/5 ? Avalia??o comparativa

- N=45; amostragem: first row per context × type × difficulty.
- Refer?ncias: dados sint?ticos em fam?lias de contexto fora do treino; conjunto autoral de teste (50) permaneceu fechado.
- As sa?das neurais n?o usaram fallback. ?Schema lint? avalia formato e regras lexicais limitadas, n?o qualidade sem?ntica.

## Resumo

- **official:** v?lidas 45/45; causal 45/45; sem?ntica 45/45; textos distintos 45/45.
- **combinatorial:** v?lidas 45/45; causal 45/45; sem?ntica 45/45; textos distintos 45/45.
- **integral:** schema lint antes do guard 41/45; passa as tr?s ?ncoras lexicais 0/45; distintos 45/45; lat?ncia m?dia 1.358s; fallback 0.
- **fieldwise:** schema lint antes do guard 44/45; passa as tr?s ?ncoras lexicais 5/45; distintos 45/45; lat?ncia m?dia 0.436s; fallback 0.

A revis?o qualitativa encontrou incoer?ncia grave apesar da diversidade e do lint estrutural; estes n?meros n?o justificam integra??o. Sa?das cruas, seeds e estat?sticas est?o neste JSON.
