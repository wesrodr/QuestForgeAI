# V5 — seleção inicial de fontes de dados

**Status:** fontes candidatas selecionadas para avaliação documental; nenhum dado foi baixado ou incorporado. As recomendações abaixo não substituem a verificação de cada obra e arquivo antes da ingestão.

## Decisão inicial

Priorizar **MEC Livros** como primeira fonte candidata para literatura em português brasileiro: o acervo é curado institucionalmente e declara reunir cerca de 1.700 obras em domínio público. A política do acervo também admite obras com licença aberta comprovada e descreve análise curatorial. Isso é um sinal de qualidade editorial e proveniência, mas não libera a coleção inteira automaticamente para qualquer reutilização: registrar a situação jurídica e a origem de cada título antes de ingestão.

Usar **BNDigital/Fundação Biblioteca Nacional** como fonte complementar, selecionando somente itens cuja ficha e coleção confirmem domínio público e reutilização. A própria biblioteca informa que a maior parte dos materiais é de domínio público, exige atribuição e distingue coleções parceiras que podem exigir autorização prévia.

Não escolher ainda uma coleção de treinamento completa. Primeiro revisar títulos, licença, integridade textual e utilidade narrativa. Para o condicionamento do gerador, preparar separadamente exemplos de planejamento→missão com autorização explícita ou autoria própria; romances por si só não ensinam o formato de missão solicitado.

## Lista priorizada

| Prioridade | Fonte candidata | Uso provável | Condições para aceitar |
|---|---|---|---|
| 1 | [MEC Livros](https://meclivros.mec.gov.br/institucional/sobre) | Amostra de prosa literária brasileira para aprendizagem de língua e estilo narrativo | Verificar título, autor, edição, formato, status de domínio público/licença e condições de obtenção. Selecionar obras narrativas legíveis e diversas; não assumir que todo o portal é um dataset de acesso irrestrito. |
| 2 | [BNDigital](https://bndigital.bn.gov.br/orientacoes-de-uso-de-arquivos-digitais/) | Literatura e documentos históricos que complementem períodos/gêneros ausentes | Conservar URL e ficha catalográfica, atribuir a Fundação Biblioteca Nacional e excluir coleções parceiras sem autorização de reutilização. Preferir texto nativo; OCR exige revisão da qualidade. |
| 3 | [Wikisource](https://en.wikisource.org/wiki/Wikisource:REUSE) | Obras individuais de domínio público ou sob licença explicitamente compatível | Conferir licença por obra/página e a situação no Brasil; conteúdo sob CC BY-SA requer atribuição e análise das obrigações de compartilhamento. A própria plataforma alerta que a classificação pode estar errada e que a responsabilidade legal cabe a quem reutiliza. |
| 4 | [Project Gutenberg](https://www.gutenberg.org/policy/license.html) | Reserva para títulos individuais que preencham lacunas de idioma/gênero | A situação de domínio público é normalmente baseada na lei dos EUA; confirmar a legislação brasileira por título. Respeitar os termos do site e não fazer coleta automática no site principal; a página orienta uso de mirrors para obtenção em lote. |

## Dados por objetivo de treinamento

1. **Prosa em português:** textos narrativos de alta legibilidade, diversidade regional/histórica e domínio público/licença comprovada, separados por obra e autor.
2. **Geração condicionada de missões:** pares curados de solicitação/planejamento estruturado e missão-alvo escrita por autores com direitos e autorização registrados. Não tratar prosa literária como supervisão suficiente para campos TEMA, TIPO, DIFICULDADE, CONTEXTO, OBJETIVO, OBSTÁCULO e RECOMPENSA.
3. **Avaliação independente:** prompts e missões mantidos fora de treino/validação, com divisão por obra/autor ou grupo de origem para reduzir vazamento. A revisão deve medir aderência, gramática, coerência causal, variedade e repetição; o teste não deve ser reusado para selecionar checkpoints.

Os dados antigos removidos do projeto estão no backup V4 e não foram automaticamente escolhidos para V5. Reutilização futura requer uma auditoria própria de qualidade, proveniência e licença.

## Aplicação dos cinco Vs

- **Volume:** registrar arquivos, bytes, tokens e taxa de duplicação após seleção; dimensionar o conjunto pelo tempo/RAM/VRAM disponível, sem perseguir volume bruto.
- **Velocidade:** registrar data de coleta, versão/edição, origem e hash; congelar cada snapshot antes de qualquer experimento.
- **Variedade:** medir gêneros, períodos, autores, regiões e formatos, equilibrando prosa geral com exemplos condicionados de missões.
- **Veracidade:** verificar licença e autoria por item, OCR/encoding, duplicação, integridade, metadados e qualidade textual.
- **Valor:** manter somente conteúdo que ajude a gerar narrativa em português e instruções de missão; comparar por avaliação independente, não por quantidade de tokens ou queda de loss isolada.

## Portão de ingestão

Para cada obra/arquivo, registrar pelo menos: identificador, título, autor, ano/edição, idioma, gênero, fonte/URL, data de acesso, licença ou evidência jurídica, restrições da coleção, hash SHA-256, formato original, método de extração, tamanho, contagem de tokens, status de OCR, revisão de qualidade e decisão de inclusão/exclusão.

Depois da aprovação documental, a fonte original pode entrar em `dataset/bronze/`; transformações versionadas produzem `silver/`, e somente textos deduplicados, revisados e separados sem vazamento chegam a `gold/`. Nesta etapa, as três camadas continuam sem dados. Nenhuma instalação ou download foi iniciado.

## Referências primárias consultadas

- [MEC Livros — Sobre](https://meclivros.mec.gov.br/institucional/sobre) e [Política do acervo](https://meclivros.mec.gov.br/institucional/politica-do-acervo).
- [Biblioteca Nacional — orientação de uso](https://bndigital.bn.gov.br/orientacoes-de-uso-de-arquivos-digitais/) e [perguntas e respostas](https://bndigital.bn.gov.br/perguntas-e-respostas/).
- [Lei nº 9.610/1998, art. 41 — Planalto](https://www.planalto.gov.br/ccivil_03/leis/l9610.htm).
- [Wikisource — reutilização](https://en.wikisource.org/wiki/Wikisource:REUSE).
- [Project Gutenberg — licença](https://www.gutenberg.org/policy/license.html) e [termos](https://www.gutenberg.org/policy/terms_of_use).
