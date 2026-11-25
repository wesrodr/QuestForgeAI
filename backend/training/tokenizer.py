"""Tokenizador de caracteres fixo e versionado do QuestForge.

O vocabulário não é inferido do dataset. A ordem de ``FIXED_CHARACTERS`` é
parte do formato do modelo: não a reordene dentro da mesma versão. O tokenizador
não normaliza Unicode; caracteres precompostos e sequências com marcas
combinantes são diferentes, e sequências combinantes não fazem parte do
vocabulário atual.
"""

from pathlib import Path
from typing import Dict, List, Optional, Union
import string


DATASET_PATH = Path(__file__).resolve().parent.parent.parent / "dataset" / "quests.txt"
TOKENIZER_VERSION = "questforge-char-v1"
LEGACY_TOKENIZER_VERSION = "questforge-char-legacy-dataset-v0"
UNICODE_NORMALIZATION = "none"

# Ordem explícita e estável: ASCII, vogais usadas em português, cedilha,
# dígitos, espaços e pontuação ASCII/typográfica prevista para missões.
_ACCENTED_UPPER = "ÀÁÂÃÄÈÉÊËÌÍÎÏĨÒÓÔÕÖÙÚÛÜŨ"
_ACCENTED_LOWER = "àáâãäèéêëìíîïĩòóôõöùúûüũ"
_PORTUGUESE_LETTERS = _ACCENTED_UPPER + _ACCENTED_LOWER + "Çç"
_WHITESPACE = " \n\r\t"
_TYPOGRAPHIC_PUNCTUATION = "…—–“”‘’«»"
FIXED_CHARACTERS = "".join(dict.fromkeys(
    string.ascii_uppercase
    + string.ascii_lowercase
    + _PORTUGUESE_LETTERS
    + string.digits
    + _WHITESPACE
    + string.punctuation
    + _TYPOGRAPHIC_PUNCTUATION
))


def load_dataset(file_path: Union[str, Path] = DATASET_PATH) -> str:
    """Lê um arquivo de missões UTF-8 sem alterar seu conteúdo."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo de dataset não encontrado em: {path}")
    return path.read_text(encoding="utf-8")


class CharacterTokenizer:
    """Tokenizador por caracteres com inventário e IDs fixos nesta versão.

    ``text`` é aceito para compatibilidade com a interface anterior, mas não
    influencia o vocabulário. Caracteres desconhecidos são reportados com a
    representação e o ponto de código Unicode.
    """

    version = TOKENIZER_VERSION
    normalization = UNICODE_NORMALIZATION

    def __init__(self, text: Optional[str] = None):
        if text is not None and not isinstance(text, str):
            raise TypeError("text deve ser uma string ou None.")
        self.chars: List[str] = list(FIXED_CHARACTERS)
        self.vocab_size = len(self.chars)
        self.stoi: Dict[str, int] = {char: index for index, char in enumerate(self.chars)}
        self.itos: Dict[int, str] = {index: char for index, char in enumerate(self.chars)}

    def encode(self, text: str) -> List[int]:
        if not isinstance(text, str):
            raise TypeError("text a codificar deve ser uma string.")
        result = []
        for char in text:
            try:
                result.append(self.stoi[char])
            except KeyError as exc:
                raise KeyError(
                    f"Caractere não suportado: {char!r} (U+{ord(char):04X}); "
                    f"tokenizador {self.version}, sem normalização Unicode."
                ) from exc
        return result

    def decode(self, ids: List[int]) -> str:
        try:
            return "".join(self.itos[index] for index in ids)
        except (KeyError, TypeError, ValueError) as exc:
            bad = exc.args[0] if exc.args else "?"
            raise KeyError(f"ID de token desconhecido: {bad!r}.") from exc

    def to_state(self) -> dict:
        """Retorna um snapshot serializável que identifica versão e mapas."""
        return {
            "version": self.version,
            "normalization": self.normalization,
            "chars": list(self.chars),
            "vocab_size": self.vocab_size,
            "stoi": dict(self.stoi),
            "itos": dict(self.itos),
        }


# Interface de módulo preservada. As tabelas agora são fixas e independentes
# dos textos carregados; importar o modelo/tokenizador não lê o dataset.
_default_tokenizer = CharacterTokenizer()
chars = _default_tokenizer.chars
vocab_size = _default_tokenizer.vocab_size
stoi = _default_tokenizer.stoi
itos = _default_tokenizer.itos
encode = _default_tokenizer.encode
decode = _default_tokenizer.decode


if __name__ == "__main__":
    _dataset_content = load_dataset(DATASET_PATH)
    print("=" * 60)
    print("Tokenizador fixo do QuestForge")
    print(f"Versão: {TOKENIZER_VERSION}")
    print(f"Dataset carregado: {DATASET_PATH}")
    print(f"Caracteres no dataset: {len(_dataset_content):,}")
    print(f"Tamanho do vocabulário: {vocab_size}")
    print(f"Inventário: {''.join(chars)!r}")
    print("=" * 60)
