# Etapa 36 — recuperação emergencial do Transformer V4-A

**Data:** 01/12/2026  
**Decisão:** não promover o V4-A. O motor oficial e seus checkpoints permanecem como estavam. Foi integrada uma rota opt-in de pesquisa, com origem neural explícita e sem fallback simbólico.

## O que foi feito

- Comparados os checkpoints V4-A disponíveis. O checkpoint especializado original da Etapa 21 foi escolhido como pai; os candidatos das Etapas 32–34 não demonstraram aderência ao plano. Nenhum checkpoint anterior foi sobrescrito.
- Corrigido um defeito comprovado na leitura de rótulos acentuados do plano na inferência (`intenção`, `obstáculo`).
- Criado um prompt de plano canônico partilhado entre preparação de dados e inferência, sem marcador de procedência que causasse diferença de formato.
- Consolidados somente exemplos autorais de treino/validação já existentes. Os candidatos 1000/`dataset2` e pares sintéticos foram excluídos por procedência/qualidade insuficiente. O split de teste reservado não foi carregado para composição ou avaliação.
- Conjunto separado: 274 linhas de treino e 32 de validação. Quarentena: 144 linhas — 88 fora do escopo, 22 com alertas heurísticos gramaticais, 31 com âncora objetiva fraca e 4 com possível vazamento de alvo. Os alertas não foram tratados como correções automáticas.
- Treinado um realizador por campos, alinhado ao formato de inferência, em cópia isolada do checkpoint original.
- Adicionada `POST /api/v1/missions/generate/transformer-experimental`. O endpoint retorna o plano condicionante, checkpoint, saída bruta, campos, erros, estatísticas e `fallbacks: 0`. Respostas rejeitadas permanecem visíveis como experimento. O endpoint oficial não chama esta rota.
- Atualizado o Dockerfile para incluir o módulo Byte-BPE necessário ao import da API; pesos V4-A e tokenizador experimental não foram incorporados à imagem.

## Treinamento e avaliação

O piloto por campos teve 40 atualizações: loss de validação caiu de 4,1151 para 3,4777; schema 8/8, porém 0/8 aceita pelos guards semânticos. O treino consolidado teve 400 atualizações, 1.370 exemplos de campo em treino e 160 em validação. Loss de validação caiu de 3,47774 para 3,32464. Na GTX 1650, pico observado de VRAM foi aproximadamente 402 MB. A loss menor não foi usada como critério de promoção.

Avaliação pareada nos mesmos 32 prompts/seeds de validação, modo fieldwise, decodificação low-temp, sem fallback:

| Medida | V4-A original (Etapa 21) | Candidato fine-tuned |
|---|---:|---:|
| Schema válido | 32/32 | 32/32 |
| Aprovado pelos guards automáticos | 0/32 | 0/32 |
| Âncora de contexto | 0/32 | 4/32 |
| Âncora do objetivo | 1/32 | 5/32 |
| Ligação léxica obstáculo/objetivo | 16/32 | 8/32 |
| Conjuntos de campos distintos | 32/32 | 32/32 |
| Repetições exatas | 0 | 0 |
| Latência média observada | 0,84 s | 1,28 s |
| Saídas Transformer / fallback | 32 / 0 | 32 / 0 |

No perfil greedy, o candidato marcou 2/8 como aprovadas pelo guard existente, mas a revisão manual encontrou prosa incoerente nas amostras. Isso demonstrou que o guard automático é permissivo demais; a contagem não significa aprovação narrativa. O perfil moderado não produziu aprovação nas 8 amostras avaliadas. Não houve revisão de teste reservado.

### Exemplo bruto do candidato (sem edição)

Seed `3600360`, prompt de fantasia/combate/fácil:

```text
[TITULO] O clube de energia
[CONTEXTO] Uma torre de energia apaga as três marcas do arco.
[OBJETIVO] Registroizar a rota e o vento está perdido.
[OBSTACULO] Carte das marcas se mantêm-las.
[RECOMPENSA] mapa de cobre
[FIM]
```

Schema estava válido, mas contexto não estava ancorado ao plano e obstáculo/objetivo não tinham ligação reconhecida. O exemplo foi mantido exatamente como produzido pelo Transformer.

## Diagnóstico

O problema já não é apenas formato: o modelo emite os cinco campos e respeita a janela, mas não aprendeu a transformar os planos curtos em português consistente. Treinar alvos integrais enquanto a inferência era por campos também criava incompatibilidade; o treinamento fieldwise corrigiu essa incompatibilidade de tarefa, sem corrigir a qualidade linguística com o corpus autoral disponível. A diversidade superficial (32/32 textos distintos) não compensa as falhas gramaticais e semânticas.

## API, Docker e execução

As alterações de API compilam sintaticamente, mas a suíte HTTP não pôde ser executada neste ambiente porque FastAPI não está instalado no Python disponível. O `.venv` local aponta para um interpretador inacessível. O comando Docker não está disponível; portanto, imagem, serviços, saúde HTTP e geração dentro do container **não foram validados**.

Execução local com dependências instaladas:

```powershell
$env:QUESTFORGE_V4A_EXPERIMENTAL_CHECKPOINT = "checkpoints/etapa36/consolidated_fieldwise_v1/best_loss.pt"
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

Chamada experimental (só retorna V4-A; não substitui falhas):

```powershell
$body = @{ tema="Fantasia"; tipo="Combate"; dificuldade="Fácil"; seed=3600360; quantidade=1 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/missions/generate/transformer-experimental -ContentType "application/json" -Body $body
```

No Docker, o checkpoint candidato e o tokenizador precisam ser montados localmente e a variável `QUESTFORGE_V4A_EXPERIMENTAL_CHECKPOINT` apontada para o caminho dentro do container. Eles não são distribuídos na imagem padrão.

## Testes e integridade

- `test_neural_generate` + `test_plan_prompt`: 7/7 aprovados após as alterações.
- `py_compile` nos módulos de API, inferência, montagem de pares e experimentos: aprovado.
- Testes HTTP: não executados por ausência de FastAPI/Pydantic neste ambiente.
- Docker: não executado por ausência do CLI.
- Checkpoint original V4-A preservado (SHA-256 `876cbd65191b7cdb473e090e4e98158c1033427925fdd9bc91c8f3568970846e`).
- Checkpoint final experimental: `checkpoints/etapa36/consolidated_fieldwise_v1/best_loss.pt`, SHA-256 `4fb2a3c3f1e38f677837f6039689ed556f5a121a3849604e1827c92fc39a7ac3`; arquivo local/ignorado pelo Git.
- Aurora não foi carregada nem integrada. Não houve commit ou push.

## Limitações e recomendação

A rota experimental ainda depende de guards lexicais fracos e requer revisão humana; nenhum dos candidatos atende ao requisito de gerar missões com qualidade consistente. Recomenda-se manter a API oficial como padrão e usar a rota V4-A apenas para coleta de avaliação controlada. Antes de novo treino, é necessário revisar/curar exemplos autorais e incluir supervisão campo-a-campo com gramática e causalidade verificadas por revisão humana. Não promover este checkpoint.
