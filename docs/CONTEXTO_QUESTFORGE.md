# Contexto de continuidade — QuestForgeAI

## Objetivo e arquitetura
Projeto acadêmico em português para gerar missões com MiniGPT/Transformer decoder-only próprio em PyTorch. Backend em `backend/`: modelo, preparação/treino, checkpoint, avaliação e geração. Registros têm oito campos nomeados e terminam em `[FIM]`.

## Ambiente
- Python global 3.14.4; PyTorch 2.14.1+cu130; CUDA; NVIDIA GTX 1650 com 4 GB.
- O `.venv` existente aponta para Python 3.15.2 em caminho inacessível. Não foi recriado; nenhuma dependência foi instalada.
- Tokenizador `questforge-char-v1`: inventário fixo de 157 caracteres (IDs 0–156).
- Dez checkpoints em `checkpoints/`, iterações 50–500, usam vocabulário 64. São legados; preserve-os e não migre seus pesos.

## Concluído
Componentes Transformer/MiniGPT, tokenizador, preparação de dados, treino CPU/CUDA, geração, checkpoints/AdamW/RNG, compatibilidade legado e lotes 001–008. Etapa 10.5 consolida os 300 registros finais e congela os splits.

## Dataset
`dataset/quests.txt`: 500 registros, 500 títulos únicos, nenhuma duplicação exata; 100 por tema, 100 por tipo; dificuldade Fácil 178, Média 172, Difícil 150. São 195.398 caracteres nos registros (196.397 no arquivo com separadores), round-trip sem perda pelo tokenizador fixo. Backup local ignorado pelo Git em `dataset/local-backups/quests_pre_etapa_10_5.txt`; fontes/metadados continuam em `dataset/expansao/`. Não altere textos nem inventário.

## Manifesto e não vazamento
`dataset/splits_manifest.json` documenta Q001–Q500, família/categorias/split, seed-base 20261125, busca determinística de 3.000 ordenações e SHA-256. Famílias 001–150 usam F01–F40 do planejamento; as restantes vêm dos metadados com códigos qualificados por lote. Resultado 400 treino / 50 validação / 50 teste; nenhuma família/registro sobreposto. `prepare_data()` expõe apenas train e val. O teste é reservado para avaliação final; não o use para seleção.

## Treinamento recomendado
Principal: 4 camadas, dimensão128, 4 cabeças; contexto384, batch4; FP32/AdamW, LR0,0003, dropout0,1, weight decay0,01, clipping1,0, seed42; teto inicial 2.500 iterações; avaliação a cada100 por25 batches; checkpoint a cada100. Monitore train/validation e selecione menor val loss em `questforge_best_val_iter_*.pt`.

Alternativa leve: 3 camadas, dimensão128, 4 cabeças, contexto128, batch8, teto1.500 iterações.

Medições curtas na GTX1650: perfil principal 882.845 parâmetros, pico PyTorch171,4MiB, 4,105s por duas iterações; alternativa 651.805 parâmetros, 67,2MiB. Contexto256: 866.461 parâmetros, 101,44MiB. Missões mediana381, média390,8, P90 500, máxima676 caracteres. Tempos são só duas iterações com inicialização/avaliação/salvamento e não permitem projetar duração nem qualidade. Sem early stopping automático. Checkpoints periódicos guardam estado para retomada; interrupção pode perder até um intervalo. Novos snapshots são exclusivos; não sobrescrevem checkpoints.

## Comando futuro (não executar sem autorização posterior)
Na raiz do projeto:
```powershell
python -c "from dataclasses import replace; from backend.training.config import DEFAULT_CONFIG; from backend.training.train import train_model; c=replace(DEFAULT_CONFIG, batch_size=4, block_size=384, learning_rate=0.0003, max_iters=2500, eval_interval=100, eval_iters=25, weight_decay=0.01, grad_clip=1.0, seed=42, dropout=0.1, n_embd=128, n_head=4, n_layer=4); train_model(config=c, checkpoint_interval=100)"
```
O manifesto é aplicado pelo carregador e os checkpoints vão para `checkpoints/` com nomes únicos. Retomada usa `load_checkpoint(..., restore_optimizer=True)` e os argumentos de estado correspondentes de `train_model`; confirme assinatura/teste existente antes da execução.

## Comandos
```powershell
python backend/training/tokenizer.py
python backend/training/prepare_data.py
python backend/tests/test_prepare_data.py
python -m unittest discover -s backend/tests -v
```

## Próximas etapas e limites
Não instale dependências, não migre checkpoints, não mude o corpus/tokenizador e não use o conjunto de teste na seleção. A triagem lexical não prova distinção semântica absoluta. Próximo: iniciar o treinamento do zero, monitorar validação, congelar o melhor checkpoint e então avaliar uma vez no teste.
