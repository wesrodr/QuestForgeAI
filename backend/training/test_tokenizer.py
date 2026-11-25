"""Smoke tests para o inventário fixo do tokenizador QuestForge."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.training.tokenizer import (
    DATASET_PATH,
    FIXED_CHARACTERS,
    TOKENIZER_VERSION,
    CharacterTokenizer,
    decode,
    encode,
    load_dataset,
    vocab_size,
)


def run_tests():
    tokenizer = CharacterTokenizer()
    assert DATASET_PATH.is_file()
    assert len(FIXED_CHARACTERS) == len(set(FIXED_CHARACTERS)) == vocab_size
    assert sorted(tokenizer.stoi.values()) == list(range(vocab_size))
    assert tokenizer.stoi["Q"] >= 0
    assert "À" in tokenizer.stoi and "à" in tokenizer.stoi
    assert "Ç" in tokenizer.stoi and "ç" in tokenizer.stoi
    assert all(char in tokenizer.stoi for char in "0123456789")
    assert CharacterTokenizer("abc").stoi == CharacterTokenizer("different input").stoi

    all_supported = "".join(FIXED_CHARACTERS)
    assert tokenizer.decode(tokenizer.encode(all_supported)) == all_supported
    for path in (DATASET_PATH, DATASET_PATH.parent / "expansao" / "lote_002.txt"):
        if path.is_file():
            source = load_dataset(path)
            assert tokenizer.decode(tokenizer.encode(source)) == source
    try:
        tokenizer.encode("a\u0301")
    except KeyError as exc:
        assert "U+0301" in str(exc)
    else:
        raise AssertionError("Uma marca combinante não prevista deveria ser rejeitada.")
    assert decode(encode("QuestForge — missão: ação! 2026")) == "QuestForge — missão: ação! 2026"
    print(f"Tokenizador {TOKENIZER_VERSION}: {vocab_size} caracteres, IDs contíguos, round-trip aprovado.")


if __name__ == "__main__":
    run_tests()
