# QuestForgeAI - Etapa 12.3: resultados

## Método
- Carregado o planejador v2 em checkpoints/hybrid/narrative_planner_best_v2.pt; apenas inferência.
- Comparação pareada: 100 requisições com os mesmos prompts e seeds da Etapa 12.2. Nenhuma divisão de teste foi lida.
- Dez exemplos adicionais foram gerados com seeds 13001-13010, usando dez temas, incluindo um universo personalizado.
- Os textos em JSONL e os exemplos foram gravados sem correção manual.

## Contagens automatizadas
- Atendidas/rejeitadas: 100/0.
- Estruturalmente completas, com oito campos e [FIM]: 100/100.
- Aceitas pelo validador causal implementado: 100/100.
- Missões textualmente distintas: 74/100; repetições: 26.
- Títulos distintos: 52/100; repetições: 48.
- Planos causais distintos pela assinatura usada no relatório: 67.
- Textos com acentos preservados: 100/100.
- Ocorrências das frases regressivas enumeradas pela heurística: 0.
- Comparativo Etapa 12.2: 51 missões distintas e 44 títulos distintos.
- Tempo de geração medido para as 100 chamadas: 0.3831 s nesta máquina; não é métrica de qualidade.

## Revisão qualitativa separada
Na leitura dos dez exemplos, os alvos concretos e a relação entre evento e objetivo melhoraram. Os exemplos de iluminação usam equipamento de reposição; desaparecimento de partitura aponta para a partitura; falha do farol aponta para o próprio farol ou sua causa; o caso personalizado do cristal usa o cristal. As frases de transporte não repetem o destino dentro do alvo, e as recompensas aparecem depois da conclusão.

Continuam limitações: as frases de obstáculo e recompensa são reutilizadas; algumas missões repetem estrutura; temas desconhecidos sem descrição ainda recebem conflitos genéricos; a extração de entidades em descrições livres cobre padrões verbais comuns e não constitui compreensão irrestrita. A validade formal não prova qualidade narrativa.

## Testes
python -m unittest discover -s backend/tests -v - 91 testes, todos aprovados. A suíte contém testes que treinam modelos sintéticos mínimos em diretórios temporários. Isso não alterou pesos definitivos, checkpoint v2 ou dataset original.

## Comando PowerShell
python -m backend.hybrid.cli --tema "Festas" --tipo "Exploração" --dificuldade "Média" --seed 42 --formato texto


Nota de comparabilidade: os arquivos brutos da Etapa 12.2 preservam prompts e seeds, mas nao registram o caminho/identificador do checkpoint usado naquela geracao. Portanto, a comparacao de diversidade e pareada nos inputs, mas nao e possivel auditar que a mesma versao exata do planejador foi usada nas duas etapas.
