"""
test_prepare_data.py - Testes da Preparação de Dados (Etapa 5.2)

Valida:
1. Integridade e carregamento dos 500 registros consolidados.
2. Quantidade de missões em cada divisão (treino e validação).
3. Reprodutibilidade da divisão com semente fixa.
4. Tipos dos tensores (torch.long).
5. Dimensões de x e y (batch_size, block_size) para contextos 64 e 128.
6. Deslocamento correto dos alvos (y == próximo caractere de x).
7. Respeito rigoroso às fronteiras entre missões.
8. Ausência de NaN, infinitos e valores fora do vocabulário.
9. Funcionamento em CPU.
10. Funcionamento em CUDA quando disponível.
"""

import json
from collections import Counter
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.training.prepare_data import (
    BATCH_SIZE,
    BLOCK_SIZE,
    SEED,
    TRAIN_SPLIT,
    get_batch,
    load_quests,
    prepare_data,
    split_quests,
)
from backend.training.tokenizer import CharacterTokenizer, FIXED_CHARACTERS, decode, vocab_size
from backend.training.prepare_data import SPLIT_MANIFEST_PATH


def run_tests():
    print("=" * 70)
    print("   QUESTFORGE - ETAPA 5.2: TESTES DE PREPARAÇÃO DOS DADOS")
    print("=" * 70)

    # 1. Carregamento dos registros
    print("\n[TESTE 1] Carregamento dos registros...")
    quests = load_quests()
    assert len(quests) == 500, f"Esperado 500 registros, obtido {len(quests)}."
    expected_fields = (
        "[TEMA] ", "[DIFICULDADE] ", "[TIPO] ", "[TITULO] ",
        "[CONTEXTO] ", "[OBJETIVO] ", "[OBSTACULO] ", "[RECOMPENSA] ",
    )
    for q in quests:
        lines = q.splitlines()
        assert len(lines) == 9 and lines[-1] == "[FIM]"
        assert all(line.startswith(prefix) and line[len(prefix):].strip()
                   for line, prefix in zip(lines, expected_fields))
    print(f" -> Sucesso: {len(quests)} registros completos carregados.")

    # 2. Quantidade de missões em cada divisão
    print("\n[TESTE 2] Divisao generica em fixture controlada (train_split=0.75)...")
    fixture = quests[:20]
    train_q, val_q = split_quests(fixture, train_split=0.75, seed=SEED)
    expected_train = int(len(fixture) * 0.75)
    assert len(train_q) == expected_train, f"Esperado {expected_train} missões de treino, obtido {len(train_q)}."
    assert len(val_q) == len(fixture) - expected_train, f"Quantidade de validação incorreta: {len(val_q)}."
    assert set(train_q).isdisjoint(set(val_q)), "Vazamento detectado entre treino e validação!"
    print(f" -> Sucesso: Treino={len(train_q)} missões, Validação={len(val_q)} missões (sem sobreposição).")

    # 3. Reprodutibilidade da divisão
    print("\n[TESTE 3] Reprodutibilidade da divisão com semente fixa...")
    train_q2, val_q2 = split_quests(fixture, train_split=0.75, seed=SEED)
    train_diff, val_diff = split_quests(fixture, train_split=0.75, seed=SEED + 1)
    assert train_q == train_q2 and val_q == val_q2, "Divisão não foi reprodutível com a mesma semente!"
    assert train_q != train_diff, "Divisão não variou ao alterar a semente!"
    print(" -> Sucesso: Divisão idêntica com mesma seed e distinta com seed diferente.")

    # Prepara dados codificados
    datasets = prepare_data()
    manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    split_records = {name: [r for r in manifest["records"] if r["split"] == name]
                     for name in ("train", "validation", "test")}
    train_q = [quests[r["index"]] for r in split_records["train"]]
    val_q = [quests[r["index"]] for r in split_records["validation"]]
    assert len(datasets["train"]) == 400 and len(datasets["val"]) == 50
    family_sets = {name: {r["family"] for r in rows} for name, rows in split_records.items()}
    assert family_sets["train"].isdisjoint(family_sets["validation"])
    assert family_sets["train"].isdisjoint(family_sets["test"])
    assert family_sets["validation"].isdisjoint(family_sets["test"])
    assert len({r["id"] for rows in split_records.values() for r in rows}) == 500
    assert Counter(r["theme"] for r in manifest["records"]) == Counter({
        "Fantasia": 100, "Ficção Científica": 100, "Medieval": 100,
        "Futurista": 100, "Contemporâneo": 100,
    })
    assert Counter(r["type"] for r in manifest["records"]) == Counter({
        "Exploração": 100, "Combate": 100, "Investigação": 100,
        "Sobrevivência": 100, "Diplomacia e intriga social": 100,
    })
    assert Counter(r["difficulty"] for r in manifest["records"]) == Counter({
        "Fácil": 178, "Média": 172, "Difícil": 150,
    })
    assert manifest["source_sha256"]
    assert len(CharacterTokenizer().chars) == len(FIXED_CHARACTERS) == vocab_size == 157
    raw_text = Path(__file__).resolve().parents[2].joinpath("dataset", "quests.txt").read_text(encoding="utf-8")
    tokenizer = CharacterTokenizer()
    assert tokenizer.decode(tokenizer.encode(raw_text)) == raw_text

    # 4. Tipos dos tensores
    print("\n[TESTE 4] Tipos dos tensores codificados e dos lotes...")
    for t in datasets["train"] + datasets["val"]:
        assert t.dtype == torch.long, f"Tensor codificado com dtype incorreto: {t.dtype}"
    x_cpu, y_cpu = get_batch("train", datasets=datasets, device="cpu")
    assert x_cpu.dtype == torch.long and y_cpu.dtype == torch.long, "Lote com dtype incorreto."
    print(f" -> Sucesso: Todos os tensores possuem dtype={x_cpu.dtype}.")

    # 5. Dimensões de x e y (contexto 64 e contexto 128)
    print("\n[TESTE 5] Dimensões de x e y (contextos 64 e 128)...")
    assert x_cpu.shape == (BATCH_SIZE, BLOCK_SIZE), f"Shape de x inválido: {x_cpu.shape}"
    assert y_cpu.shape == (BATCH_SIZE, BLOCK_SIZE), f"Shape de y inválido: {y_cpu.shape}"
    x_128, y_128 = get_batch("val", datasets=datasets, batch_size=16, block_size=128, device="cpu")
    assert x_128.shape == (16, 128) and y_128.shape == (16, 128), "Shape configurável para block_size=128 falhou."
    print(f" -> Sucesso: Contexto 64: {tuple(x_cpu.shape)} | Contexto 128: {tuple(x_128.shape)}.")

    # 6. Deslocamento correto dos alvos
    print("\n[TESTE 6] Deslocamento correto dos alvos (y = x deslocado em 1 caractere)...")
    assert torch.equal(y_cpu[:, :-1], x_cpu[:, 1:]), "Deslocamento y[:, :-1] != x[:, 1:] falhou!"
    # Verifica também que x + último token de y corresponde a um trecho real
    for i in range(BATCH_SIZE):
        seq_ids = x_cpu[i].tolist() + [int(y_cpu[i, -1].item())]
        decoded_seq = decode(seq_ids)
        assert any(decoded_seq in q for q in train_q), "Sequência gerada não pertence a nenhuma missão de treino!"
    print(" -> Sucesso: Deslocamento x/y 100% consistente com os próximos caracteres reais.")

    # 7. Respeito às fronteiras entre missões
    print("\n[TESTE 7] Respeito às fronteiras entre missões...")
    for split_name, split_texts in [("train", train_q), ("val", val_q)]:
        xb, yb = get_batch(split_name, datasets=datasets, batch_size=64, block_size=BLOCK_SIZE, device="cpu")
        for i in range(xb.shape[0]):
            full_window = decode(xb[i].tolist() + [int(yb[i, -1].item())])
            # Uma janela nunca pode conter o marcador [FIM] seguido de [TEMA]
            assert "[FIM]\n\n[TEMA]" not in full_window and "[FIM]\n[TEMA]" not in full_window, (
                "Janela cruzou a fronteira entre duas missões!"
            )
            assert any(full_window in q for q in split_texts), (
                f"Janela no split {split_name} não está contida em uma única missão!"
            )
    print(" -> Sucesso: Nenhuma sequência em treino ou validação ultrapassou fronteiras de missão.")

    # 8. Ausência de NaN, infinitos e valores fora do vocabulário
    print("\n[TESTE 8] Ausência de NaN, infinitos e validação do vocabulário...")
    for tensor in (x_cpu, y_cpu, x_128, y_128):
        # Em tensores inteiros, verificamos limites do vocabulário e conversão float finita
        assert torch.isfinite(tensor.float()).all(), "Valores não finitos detectados!"
        assert int(tensor.min().item()) >= 0, "Índice negativo detectado!"
        assert int(tensor.max().item()) < vocab_size, f"Índice >= vocab_size ({vocab_size}) detectado!"
    print(f" -> Sucesso: Sem NaN/Inf; todos os índices no intervalo [0, {vocab_size - 1}].")

    # 9. Funcionamento em CPU
    print("\n[TESTE 9] Funcionamento em CPU...")
    assert x_cpu.device.type == "cpu" and y_cpu.device.type == "cpu"
    print(" -> Sucesso: Lotes gerados e alocados corretamente na CPU.")

    # 10. Funcionamento em CUDA quando disponível
    print("\n[TESTE 10] Funcionamento em CUDA...")
    if torch.cuda.is_available():
        x_cuda, y_cuda = get_batch("train", datasets=datasets, device="cuda")
        assert x_cuda.device.type == "cuda" and y_cuda.device.type == "cuda"
        assert x_cuda.shape == (BATCH_SIZE, BLOCK_SIZE) and y_cuda.shape == (BATCH_SIZE, BLOCK_SIZE)
        assert torch.equal(y_cuda[:, :-1], x_cuda[:, 1:])
        gpu_name = torch.cuda.get_device_name(0)
        print(f" -> Sucesso: Lotes gerados e validados em CUDA ({gpu_name}).")
    else:
        print(" -> Aviso: CUDA indisponível neste ambiente; teste CUDA ignorado.")

    print("\n" + "=" * 70)
    print(" TODOS OS 10 TESTES DE PREPARAÇÃO DOS DADOS PASSARAM COM SUCESSO!")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()
