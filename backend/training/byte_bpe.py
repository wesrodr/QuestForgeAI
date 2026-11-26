"""Deterministic byte-level BPE tokenizer with exact UTF-8 round trips.

Training is performed on weighted pre-token types. Pair counts are updated only
for pre-token types containing the selected pair, avoiding full-corpus rescans.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import heapq
import re
from functools import lru_cache


TOKENIZER_VERSION = "questforge-byte-bpe-v1"
SPECIAL_TOKENS = ("[TEMA]", "[DIFICULDADE]", "[TIPO]", "[TITULO]", "[CONTEXTO]", "[OBJETIVO]", "[OBSTACULO]", "[RECOMPENSA]", "[FIM]")
SPECIAL_IDS = {token: 256 + i for i, token in enumerate(SPECIAL_TOKENS)}
BASE_VOCAB_SIZE = 256 + len(SPECIAL_TOKENS)


def pretokenize(text: str) -> list[str]:
    """Split into whitespace+word runs, digit runs and punctuation runs."""
    parts, current, kind = [], [], None
    for ch in text:
        cat = __import__("unicodedata").category(ch)
        new_kind = "space" if ch.isspace() else "letter" if cat.startswith("L") or cat.startswith("M") else "digit" if cat.startswith("N") else "punct"
        # Leading whitespace is grouped with the following word/number.
        if kind == "space" and new_kind in ("letter", "digit"):
            current.append(ch); kind = new_kind; continue
        if new_kind != kind or (new_kind in ("letter", "digit") and kind != new_kind):
            if current: parts.append("".join(current))
            current, kind = [], new_kind
        current.append(ch)
    if current: parts.append("".join(current))
    return parts


def _split_special(text: str):
    pattern = "(" + "|".join(re.escape(x) for x in SPECIAL_TOKENS) + ")"
    for item in re.split(pattern, text):
        if item:
            yield item


def learn_merges(weighted_texts, vocab_size: int) -> list[tuple[int, int]]:
    if vocab_size < BASE_VOCAB_SIZE:
        raise ValueError(f"vocab_size deve ser >= {BASE_VOCAB_SIZE}.")
    frequencies = Counter()
    for text, weight in weighted_texts:
        for piece in _split_special(text):
            if piece in SPECIAL_IDS: continue
            for token in pretokenize(piece):
                if token: frequencies[tuple(token.encode("utf-8"))] += int(weight)
    sequences = {word: list(word) for word in frequencies}
    pair_counts = Counter()
    pair_words = defaultdict(set)
    for word, ids in sequences.items():
        for pair in zip(ids, ids[1:]):
            pair_counts[pair] += frequencies[word]
            pair_words[pair].add(word)
    heap = [(-count, pair) for pair, count in pair_counts.items()]
    heapq.heapify(heap)
    merges = []
    target = vocab_size - BASE_VOCAB_SIZE
    while len(merges) < target and heap:
        neg_count, pair = heapq.heappop(heap)
        count = pair_counts.get(pair, 0)
        if count != -neg_count or count <= 0: continue
        affected = tuple(pair_words.get(pair, ()))
        if not affected: continue
        new_id = BASE_VOCAB_SIZE + len(merges)
        merges.append(pair)
        for word in affected:
            ids = sequences[word]
            old_pairs = list(zip(ids, ids[1:]))
            for old in old_pairs:
                pair_counts[old] -= frequencies[word]
                pair_words[old].discard(word)
                if pair_counts[old] <= 0:
                    pair_counts.pop(old, None)
                    pair_words.pop(old, None)
            replaced, i = [], 0
            while i < len(ids):
                if i + 1 < len(ids) and (ids[i], ids[i+1]) == pair:
                    replaced.append(new_id); i += 2
                else:
                    replaced.append(ids[i]); i += 1
            sequences[word] = replaced
            for new_pair in zip(replaced, replaced[1:]):
                before = pair_counts.get(new_pair, 0)
                pair_counts[new_pair] = before + frequencies[word]
                pair_words[new_pair].add(word)
                if before == 0:
                    heapq.heappush(heap, (-pair_counts[new_pair], new_pair))
                else:
                    heapq.heappush(heap, (-pair_counts[new_pair], new_pair))
    return merges


class ByteBPETokenizer:
    version = TOKENIZER_VERSION
    normalization = "none; exact UTF-8 byte fallback"

    def __init__(self, merges=()):
        self.merges = [tuple(map(int, pair)) for pair in merges]
        self.vocab_size = BASE_VOCAB_SIZE + len(self.merges)
        self.special_ids = dict(SPECIAL_IDS)
        self.token_bytes = {i: bytes([i]) for i in range(256)}
        self.token_bytes.update({idx: token.encode("utf-8") for token, idx in self.special_ids.items()})
        self.merge_rank = {}
        for rank, (left, right) in enumerate(self.merges):
            token_id = BASE_VOCAB_SIZE + rank
            if left not in self.token_bytes or right not in self.token_bytes:
                raise ValueError("Merge BPE referencia ID anterior inexistente.")
            self.token_bytes[token_id] = self.token_bytes[left] + self.token_bytes[right]
            self.merge_rank[(left, right)] = rank
        self._cache = lru_cache(maxsize=100000)(self._encode_piece)

    def _encode_piece(self, piece: str) -> tuple[int, ...]:
        ids = list(piece.encode("utf-8"))
        while len(ids) > 1:
            candidates = [(self.merge_rank[(a,b)], i) for i,(a,b) in enumerate(zip(ids, ids[1:])) if (a,b) in self.merge_rank]
            if not candidates: break
            rank = min(candidates)[0]
            pair = self.merges[rank]
            merged = BASE_VOCAB_SIZE + rank
            out, i = [], 0
            while i < len(ids):
                if i+1 < len(ids) and (ids[i], ids[i+1]) == pair:
                    out.append(merged); i += 2
                else: out.append(ids[i]); i += 1
            ids = out
        return tuple(ids)

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str): raise TypeError("text deve ser str")
        result = []
        for item in _split_special(text):
            if item in self.special_ids: result.append(self.special_ids[item]); continue
            for piece in pretokenize(item): result.extend(self._cache(piece))
        return result

    def decode(self, ids) -> str:
        raw = b"".join(self.token_bytes[int(token)] for token in ids)
        # A sampled sequence may contain arbitrary byte IDs that do not form
        # valid UTF-8. U+FFFD keeps that failure visible in raw generations;
        # valid input still round-trips exactly.
        return raw.decode("utf-8", errors="replace")

    def to_state(self) -> dict:
        return {"version": self.version, "normalization": self.normalization,
                "vocab_size": self.vocab_size,
                "special_tokens": dict(self.special_ids), "merges": [list(x) for x in self.merges],
                "byte_fallback": True, "id_layout": {"bytes": [0,255], "special_start": 256,
                "merge_start": BASE_VOCAB_SIZE}}

    @classmethod
    def from_state(cls, state):
        if state.get("version") != TOKENIZER_VERSION or state.get("byte_fallback") is not True:
            raise ValueError("Snapshot não é um tokenizer QuestForge byte-BPE compatível.")
        if state.get("special_tokens") != SPECIAL_IDS:
            raise ValueError("Mapa de tokens estruturais incompatível.")
        tokenizer = cls(state.get("merges", []))
        if tokenizer.vocab_size != state.get("vocab_size"):
            raise ValueError("vocab_size não corresponde às regras de merge.")
        return tokenizer
