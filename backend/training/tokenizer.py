"""
tokenizer.py - Tokenizador por Caracteres para o MiniGPT (QuestForge)

Este módulo implementa a tokenização em nível de caracteres para o projeto QuestForge,
seguindo a metodologia clássica de construção de modelos de linguagem autorregressivos
(como na aula de construção de um MiniGPT do zero).

Funcionamento:
1. Lê o arquivo de dados (dataset/quests.txt).
2. Extrai o conjunto de caracteres únicos e os ordena alfabeticamente.
3. Constrói os dicionários de mapeamento bidirecional:
   - stoi (string to integer): mapeia cada caractere para um índice numérico.
   - itos (integer to string): mapeia cada índice numérico de volta para o caractere.
4. Fornece as funções encode() e decode():
   - encode(text): converte texto em lista de inteiros.
   - decode(ids): converte lista de inteiros em texto.

Nenhuma biblioteca externa de tokenização (Hugging Face, SentencePiece, BPE) é utilizada.
"""

from pathlib import Path
from typing import Dict, List, Union

# Definição do caminho padrão para o dataset de missões
DATASET_PATH = Path(__file__).resolve().parent.parent.parent / "dataset" / "quests.txt"


def load_dataset(file_path: Union[str, Path] = DATASET_PATH) -> str:
    """
    Lê o arquivo do dataset com codificação UTF-8 e retorna seu conteúdo textual integral.
    
    Args:
        file_path: Caminho para o arquivo de texto do dataset.
        
    Returns:
        str: Texto completo contido no arquivo.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo de dataset não encontrado em: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


class CharacterTokenizer:
    """
    Tokenizador baseado em caracteres.
    
    Atributos:
        chars (List[str]): Lista ordenada de caracteres únicos no vocabulário.
        vocab_size (int): Quantidade total de caracteres no vocabulário.
        stoi (Dict[str, int]): Dicionário de caractere para índice numérico (string-to-integer).
        itos (Dict[int, str]): Dicionário de índice numérico para caractere (integer-to-string).
    """

    def __init__(self, text: str):
        """
        Inicializa o vocabulário e os dicionários de mapeamento a partir do texto fornecido.
        
        Args:
            text: Corpus de texto utilizado para extrair os caracteres do vocabulário.
        """
        # 1. Identificação de todos os caracteres únicos e ordenação alfabética
        self.chars: List[str] = sorted(list(set(text)))
        
        # 2. Cálculo do tamanho do vocabulário
        self.vocab_size: int = len(self.chars)
        
        # 3. Dicionários de mapeamento bidirecional
        self.stoi: Dict[str, int] = {ch: i for i, ch in enumerate(self.chars)}
        self.itos: Dict[int, str] = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, text: str) -> List[int]:
        """
        Transforma uma sequência de caracteres (string) em uma sequência de índices numéricos.
        
        Args:
            text: Texto a ser codificado.
            
        Returns:
            List[int]: Lista de índices correspondentes no vocabulário.
            
        Raises:
            KeyError: Se o texto contiver algum caractere ausente no vocabulário.
        """
        try:
            return [self.stoi[c] for c in text]
        except KeyError as e:
            raise KeyError(
                f"Caractere desconhecido no vocabulário: {repr(e.args[0])}"
            ) from e

    def decode(self, ids: List[int]) -> str:
        """
        Reconstrói o texto original a partir de uma lista de índices numéricos.
        
        Args:
            ids: Lista de inteiros representando os tokens.
            
        Returns:
            str: Texto reconstruído.
            
        Raises:
            KeyError: Se algum índice numérico não existir no vocabulário.
        """
        try:
            return "".join([self.itos[i] for i in ids])
        except KeyError as e:
            raise KeyError(
                f"Índice desconhecido no vocabulário: {repr(e.args[0])}"
            ) from e


# Inicialização padrão utilizando o dataset oficial do projeto
_dataset_content = load_dataset(DATASET_PATH)
_default_tokenizer = CharacterTokenizer(_dataset_content)

# Variáveis globais e funções no nível do módulo para importação direta e compatibilidade
chars: List[str] = _default_tokenizer.chars
vocab_size: int = _default_tokenizer.vocab_size
stoi: Dict[str, int] = _default_tokenizer.stoi
itos: Dict[int, str] = _default_tokenizer.itos
encode = _default_tokenizer.encode
decode = _default_tokenizer.decode


if __name__ == "__main__":
    print("=" * 60)
    print("Tokenizador por Caracteres - QuestForge (MiniGPT)")
    print("=" * 60)
    print(f"Dataset carregado: {DATASET_PATH}")
    print(f"Total de caracteres no dataset: {len(_dataset_content):,}")
    print(f"Tamanho do vocabulário (vocab_size): {vocab_size}")
    print(f"Caracteres únicos ordenados:\n{repr(''.join(chars))}")
    print("=" * 60)
