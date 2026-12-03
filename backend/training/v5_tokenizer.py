"""Versioned NFC byte-level BPE tokenizer used only by QuestForgeAI V5."""
from __future__ import annotations

from collections import Counter, defaultdict
import heapq
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

VERSION = "questforge-v5-byte-bpe-v1"
SPECIAL_TOKENS = (
    "[PAD]", "[BOS]", "[EOS]", "[TEMA]", "[TIPO]", "[DIFICULDADE]",
    "[CONTEXTO_IN]", "[TITULO]", "[CONTEXTO]", "[OBJETIVO]",
    "[OBSTACULO]", "[RECOMPENSA]", "[FIM]",
)
SPECIAL_IDS = {token: 256 + i for i, token in enumerate(SPECIAL_TOKENS)}
BASE_VOCAB_SIZE = 256 + len(SPECIAL_TOKENS)


def pretokenize(text: str) -> list[str]:
    parts, current, kind = [], [], None
    for ch in text:
        cat = unicodedata.category(ch)
        new_kind = "space" if ch.isspace() else "letter" if cat.startswith(("L", "M")) else "digit" if cat.startswith("N") else "punct"
        if kind == "space" and new_kind in ("letter", "digit"):
            current.append(ch); kind = new_kind; continue
        if new_kind != kind:
            if current: parts.append("".join(current))
            current, kind = [], new_kind
        current.append(ch)
    if current: parts.append("".join(current))
    return parts


def split_special(text: str):
    pattern = "(" + "|".join(re.escape(x) for x in sorted(SPECIAL_TOKENS, key=len, reverse=True)) + ")"
    for item in re.split(pattern, text):
        if item: yield item


def learn_merges(texts, vocab_size: int = 8192) -> list[tuple[int, int]]:
    if vocab_size != 8192:
        raise ValueError("V5 tokenizer vocabulary is frozen at 8192 IDs.")
    frequencies = Counter()
    for text in texts:
        normalized = unicodedata.normalize("NFC", text)
        for piece in split_special(normalized):
            if piece in SPECIAL_IDS: continue
            for token in pretokenize(piece):
                if token: frequencies[tuple(token.encode("utf-8"))] += 1
    sequences = {word: list(word) for word in frequencies}
    counts, words = Counter(), defaultdict(set)
    for word, ids in sequences.items():
        for pair in zip(ids, ids[1:]):
            counts[pair] += frequencies[word]; words[pair].add(word)
    heap = [(-count, pair) for pair, count in counts.items()]
    heapq.heapify(heap)
    merges = []
    for _ in range(vocab_size - BASE_VOCAB_SIZE):
        while heap:
            neg_count, pair = heapq.heappop(heap)
            if counts.get(pair, 0) == -neg_count and -neg_count > 0: break
        else: break
        affected = tuple(words.get(pair, ()))
        if not affected: continue
        merges.append(pair)
        new_id = BASE_VOCAB_SIZE + len(merges) - 1
        for word in affected:
            ids = sequences[word]
            for old in zip(ids, ids[1:]):
                counts[old] -= frequencies[word]
                words[old].discard(word)
                if counts[old] <= 0:
                    counts.pop(old, None); words.pop(old, None)
            replaced, i = [], 0
            while i < len(ids):
                if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                    replaced.append(new_id); i += 2
                else: replaced.append(ids[i]); i += 1
            sequences[word] = replaced
            for new_pair in zip(replaced, replaced[1:]):
                counts[new_pair] += frequencies[word]; words[new_pair].add(word)
                heapq.heappush(heap, (-counts[new_pair], new_pair))
    return merges


class V5ByteBPETokenizer:
    version = VERSION
    vocab_size = 8192

    def __init__(self, merges=()):
        self.merges = [tuple(map(int, pair)) for pair in merges]
        self.special_ids = dict(SPECIAL_IDS)
        self.token_bytes = {i: bytes([i]) for i in range(256)}
        self.token_bytes.update({idx: token.encode("utf-8") for token, idx in SPECIAL_IDS.items()})
        self.merge_rank = {}
        for rank, (left, right) in enumerate(self.merges):
            token_id = BASE_VOCAB_SIZE + rank
            if left not in self.token_bytes or right not in self.token_bytes:
                raise ValueError("BPE merge points to an unknown earlier token ID.")
            self.token_bytes[token_id] = self.token_bytes[left] + self.token_bytes[right]
            self.merge_rank[(left, right)] = rank
        self.actual_vocab_size = BASE_VOCAB_SIZE + len(self.merges)
        self._cache = lru_cache(maxsize=100000)(self._encode_piece)

    def _encode_piece(self, text: str) -> tuple[int, ...]:
        ids = list(text.encode("utf-8"))
        while len(ids) > 1:
            candidates = [(self.merge_rank[(a, b)], i) for i, (a, b) in enumerate(zip(ids, ids[1:])) if (a, b) in self.merge_rank]
            if not candidates: break
            pair = self.merges[min(candidates)[0]]
            merged = BASE_VOCAB_SIZE + self.merge_rank[pair]
            out, i = [], 0
            while i < len(ids):
                if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                    out.append(merged); i += 2
                else: out.append(ids[i]); i += 1
            ids = out
        return tuple(ids)

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str): raise TypeError("text must be str")
        text = unicodedata.normalize("NFC", text)
        ids = []
        for piece in split_special(text):
            if piece in SPECIAL_IDS: ids.append(SPECIAL_IDS[piece]); continue
            for token in pretokenize(piece): ids.extend(self._cache(token))
        return ids

    def decode(self, ids) -> str:
        return unicodedata.normalize("NFC", b"".join(self.token_bytes[int(i)] for i in ids).decode("utf-8", errors="replace"))

    def to_state(self) -> dict:
        return {"version": VERSION, "normalization": "NFC", "vocab_size": self.vocab_size,
                "actual_vocab_size": self.actual_vocab_size, "special_tokens": dict(SPECIAL_IDS),
                "merges": [list(p) for p in self.merges], "byte_fallback": True,
                "id_layout": {"bytes": [0, 255], "special_start": 256, "merge_start": BASE_VOCAB_SIZE}}

    @classmethod
    def from_state(cls, state):
        if state.get("version") != VERSION or state.get("normalization") != "NFC" or state.get("special_tokens") != SPECIAL_IDS or state.get("byte_fallback") is not True:
            raise ValueError("Incompatible V5 tokenizer state.")
        tokenizer = cls(state.get("merges", []))
        if tokenizer.actual_vocab_size != state.get("actual_vocab_size") or state.get("vocab_size") != 8192:
            raise ValueError("V5 tokenizer vocabulary size does not match its merge table.")
        return tokenizer

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_state(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path):
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))
