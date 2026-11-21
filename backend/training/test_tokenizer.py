"""
test_tokenizer.py - Bateria de Testes do Tokenizador por Caracteres

Este script executa uma série rigorosa de 9 verificações e testes unitários no
tokenizador por caracteres do QuestForge (MiniGPT), validando:
1. Carregamento do dataset quests.txt.
2. Contagem do total de caracteres.
3. Contagem de caracteres únicos.
4. Cálculo e consistência de vocab_size.
5. Integridade e consistência bidirecional de stoi e itos.
6. Funcionamento da função encode().
7. Funcionamento da função decode().
8. Reconstrução exata de texto de teste: decode(encode(text)) == text.
9. Verificação exaustiva de que todos os caracteres do dataset podem ser codificados.

Também exibe as métricas e amostras didáticas necessárias para apresentação e documentação.
"""

import sys
from pathlib import Path

# Garante que a raiz do projeto esteja no sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.training.tokenizer import (
    DATASET_PATH,
    CharacterTokenizer,
    chars,
    decode,
    encode,
    itos,
    load_dataset,
    stoi,
    vocab_size,
)


def run_tests():
    print("=" * 70)
    print("    QUESTFORGE - ETAPA 3: TESTES DO TOKENIZADOR POR CARACTERES")
    print("=" * 70)

    # -------------------------------------------------------------
    # 1. Carregamento do dataset
    # -------------------------------------------------------------
    print("\n[TESTE 1] Carregamento do dataset...")
    assert DATASET_PATH.exists(), f"Erro: Arquivo {DATASET_PATH} não existe!"
    raw_text = load_dataset(DATASET_PATH)
    assert isinstance(raw_text, str), "Erro: O conteúdo lido deve ser uma string."
    assert len(raw_text) > 0, "Erro: O dataset está vazio!"
    print(f" -> Sucesso: Dataset carregado de '{DATASET_PATH.name}'.")

    # -------------------------------------------------------------
    # 2. Quantidade total de caracteres
    # -------------------------------------------------------------
    print("\n[TESTE 2] Quantidade total de caracteres...")
    total_chars = len(raw_text)
    assert total_chars == 47311, f"Aviso: Esperado 47311 caracteres, obtido {total_chars}."
    print(f" -> Sucesso: Total de caracteres no dataset: {total_chars:,}")

    # -------------------------------------------------------------
    # 3. Quantidade de caracteres únicos
    # -------------------------------------------------------------
    print("\n[TESTE 3] Quantidade de caracteres únicos...")
    unique_chars = sorted(list(set(raw_text)))
    total_unique = len(unique_chars)
    assert total_unique == len(chars), "Erro: Inconsistência nos caracteres únicos identificados."
    print(f" -> Sucesso: Quantidade de caracteres únicos encontrados: {total_unique}")

    # -------------------------------------------------------------
    # 4. Tamanho do vocabulário
    # -------------------------------------------------------------
    print("\n[TESTE 4] Tamanho do vocabulário (vocab_size)...")
    assert vocab_size == total_unique, (
        f"Erro: vocab_size ({vocab_size}) diverge do total de caracteres únicos ({total_unique})."
    )
    print(f" -> Sucesso: vocab_size = {vocab_size}")

    # -------------------------------------------------------------
    # 5. Funcionamento e coerência de stoi e itos
    # -------------------------------------------------------------
    print("\n[TESTE 5] Funcionamento e coerência bidirecional de stoi e itos...")
    assert len(stoi) == vocab_size, "Erro: Tamanho de stoi difere de vocab_size."
    assert len(itos) == vocab_size, "Erro: Tamanho de itos difere de vocab_size."

    # Verifica bijeção: cada caractere mapeia para um índice único e vice-versa
    for ch, idx in stoi.items():
        assert itos[idx] == ch, f"Erro de mapeamento reverso: itos[{idx}] != '{ch}'"
    for idx, ch in itos.items():
        assert stoi[ch] == idx, f"Erro de mapeamento reverso: stoi['{ch}'] != {idx}"
        assert 0 <= idx < vocab_size, f"Erro: Índice {idx} fora do intervalo [0, {vocab_size - 1}]."
    print(" -> Sucesso: Mapeamentos stoi e itos são bijeções perfeitas (1 para 1).")

    # -------------------------------------------------------------
    # 6. Funcionamento de encode()
    # -------------------------------------------------------------
    print("\n[TESTE 6] Funcionamento de encode()...")
    sample_phrase = "Missão: Fantasia!"
    # Filtramos apenas caracteres que estão no vocabulário para este teste unitário
    valid_sample = "[TEMA] Fantasia"
    encoded_sample = encode(valid_sample)
    assert isinstance(encoded_sample, list), "Erro: encode() deve retornar uma lista."
    assert len(encoded_sample) == len(valid_sample), (
        "Erro: Lista codificada deve ter o mesmo comprimento da string de entrada."
    )
    assert all(isinstance(x, int) for x in encoded_sample), "Erro: Todos os elementos de encode devem ser int."
    # Conferência manual de cada posição
    expected_ids = [stoi[c] for c in valid_sample]
    assert encoded_sample == expected_ids, "Erro: encode() gerou IDs divergentes de stoi."
    print(f" -> Sucesso: encode() transformou '{valid_sample}' em {len(encoded_sample)} tokens inteiros.")

    # -------------------------------------------------------------
    # 7. Funcionamento de decode()
    # -------------------------------------------------------------
    print("\n[TESTE 7] Funcionamento de decode()...")
    decoded_sample = decode(encoded_sample)
    assert isinstance(decoded_sample, str), "Erro: decode() deve retornar uma string."
    assert decoded_sample == valid_sample, (
        f"Erro: decode() retornou '{decoded_sample}', esperado '{valid_sample}'."
    )
    print(f" -> Sucesso: decode() reconstruiu com precisão: '{decoded_sample}'")

    # -------------------------------------------------------------
    # 8. Reconstrução exata de um texto de teste: decode(encode(text)) == text
    # -------------------------------------------------------------
    print("\n[TESTE 8] Reconstrução exata de texto de teste: decode(encode(text)) == text...")
    test_texts = [
        "[TEMA] Fantasia\n[DIFICULDADE] Facil\n[TIPO] Exploracao\n[TITULO] Trilha Oculta da Bruma - Fantasia\n[FIM]",
        "Ação medieval com poção de cura e proteção subterrânea.",
        raw_text[:500],  # Primeiros 500 caracteres reais do dataset
    ]

    for i, t in enumerate(test_texts, start=1):
        reconstructed = decode(encode(t))
        assert reconstructed == t, f"Erro: Reconstrução falhou no caso de teste {i}!"
        assert decode(encode(t)) == t
    print(f" -> Sucesso: Todas as {len(test_texts)} amostras satisfizeram perfeitamente decode(encode(text)) == text.")

    # -------------------------------------------------------------
    # 9. Verificação de que todos os caracteres do dataset podem ser codificados
    # -------------------------------------------------------------
    print("\n[TESTE 9] Verificação de codificação completa do dataset...")
    # Codifica o dataset inteiro (47.311 caracteres)
    all_encoded = encode(raw_text)
    assert len(all_encoded) == len(raw_text), "Erro: Comprimento dos dados codificados difere do dataset original."
    # Decodifica o dataset inteiro e compara
    all_decoded = decode(all_encoded)
    assert all_decoded == raw_text, "Erro: O dataset decodificado diverge do dataset original!"
    print(f" -> Sucesso: Todos os {len(raw_text):,} caracteres do dataset foram codificados e decodificados sem perda.")

    # -------------------------------------------------------------
    # APRESENTAÇÃO DETALHADA DAS INFORMAÇÕES PARA ANÁLISE
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print("              INFORMAÇÕES ESTATÍSTICAS E ANÁLISE")
    print("=" * 70)
    print(f"- Total de caracteres do dataset:   {total_chars:,}")
    print(f"- Total de caracteres diferentes:   {total_unique}")
    print(f"- Tamanho do vocabulário (vocab):   {vocab_size}")
    print("-" * 70)

    print("\n--- Exemplos de Caracteres e seus Respectivos Índices (stoi) ---")
    print(f"{'Índice':<8} | {'Caractere':<15} | {'Representação':<20}")
    print("-" * 50)
    # Exibe os 15 primeiros caracteres
    for i in range(min(15, vocab_size)):
        ch = itos[i]
        repr_ch = repr(ch)
        desc = "Quebra de linha" if ch == "\n" else ("Espaço" if ch == " " else ch)
        print(f"{i:<8} | {repr_ch:<15} | {desc:<20}")

    # Exibe alguns caracteres especiais ou pontuações
    print("...")
    special_indices = [stoi.get("["), stoi.get("]"), stoi.get("ã"), stoi.get("ç"), stoi.get("é"), stoi.get("ú")]
    for idx in filter(None, special_indices):
        ch = itos[idx]
        print(f"{idx:<8} | {repr(ch):<15} | Caractere especial/acentuado")

    print("\n--- Exemplo Prático de Codificação e Reconstrução ---")
    sample_text = (
        "[TEMA] Fantasia\n"
        "[DIFICULDADE] Facil\n"
        "[TIPO] Exploracao\n"
        "[TITULO] Trilha Oculta da Bruma - Fantasia"
    )
    numerical_rep = encode(sample_text)
    reconstructed_text = decode(numerical_rep)

    print("\n[1] Texto Original:")
    print("-" * 40)
    print(sample_text)
    print("-" * 40)

    print("\n[2] Representação Numérica (Índices dos Tokens):")
    print("-" * 40)
    print(f"Quantidade de tokens: {len(numerical_rep)}")
    print(f"Lista de índices: {numerical_rep}")
    print("-" * 40)

    print("\n[3] Texto Reconstruído (decode):")
    print("-" * 40)
    print(reconstructed_text)
    print("-" * 40)

    print(f"\nVerificação de igualdade exata (decode(encode(text)) == text): {reconstructed_text == sample_text}")
    print("=" * 70)
    print(" TODOS OS 9 TESTES PASSARAM COM SUCESSO! TOKENIZADOR VALIDADO.")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()
