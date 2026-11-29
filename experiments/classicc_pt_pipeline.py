"""Bounded, resumable ClassiCC-PT ingestion and QuestForge byte-BPE preparation.

No model, classifier, tokenizer, or remote code is loaded. Remote Parquet
content is read with bounded HTTP Range requests and kept quarantined until its
data-use terms have been reviewed.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict, defaultdict
from datetime import datetime, timezone
import hashlib
import html
from html.parser import HTMLParser
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "external" / "classicc_pt"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
META = DATA / "metadata"
ARTIFACTS = ROOT / "artifacts" / "etapa_17_1_2026-11-29"
TOKENIZER_PATH = ROOT / "artifacts" / "etapa_11_4_2026-11-26" / "tokenizer_bpe_4096.json"
REPO_ID = "ClassiCC-Corpus/ClassiCC-PT"
DEFAULT_MAX_DOCUMENTS = 25_000
EXPECTED_FIELDS = {"text", "id", "url", "edu_score", "stem_score", "toxic_score"}
STOP_PT = set("a ao aos aquela aquelas aquele aqueles aquilo as ate com como da das de dela delas dele deles depois do dos e ela elas ele eles em entre era essa essas esse esses esta estas este estes foi foram ha isso isto ja lhe lhes mais mas me mesmo minha minhas muito na nas nem no nos nossa nossas nosso nossos num numa o os ou para pela pelas pelo pelos por porque que quem se sem seu seus sua suas tambem te tem tinha todas todo tres um uma umas uns voce voces".split())
STOP_EN = set("a an and are as at be by for from has have he in is it of on or that the to was were with you".split())
BR_MARKERS = set("voces voce onibus celular cafe legal grana trem garota garoto time goleiro".split())
PT_MARKERS = set("equipa autocarro telemovel pequeno-almoco comboio rapariga golo ficheiro".split())
TOXIC_TERMS = (r"\bmerda\b", r"\bporra\b", r"\bcaralho\b", r"\bfoda-se\b", r"\bfodase\b")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
CPF_RE = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
PHONE_RE = re.compile(r"(?:\+?55\s*)?(?:\(?\d{2}\)?\s*)?9?\d{4}[-.\s]?\d{4}\b")
PHONE_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\+|00)?\d(?:[\s().-]?\d){7,14}(?!\d)")
PHONE_CONTEXT_RE = re.compile(r"\b(?:telefone|tel\.?|celular|whats?app|contato|contacto|ligue|fone|telemóvel|telemovel)\b", re.I)
WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
URL_RE = re.compile(r"https?://\S+", re.I)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_tokenizer():
    if not TOKENIZER_PATH.is_file():
        raise FileNotFoundError(f"Tokenizador BPE oficial nao encontrado: {TOKENIZER_PATH}")
    from backend.training.byte_bpe import ByteBPETokenizer
    state = json.loads(TOKENIZER_PATH.read_text(encoding="utf-8"))
    tok = ByteBPETokenizer.from_state(state)
    if tok.vocab_size != 4096 or tok.version != "questforge-byte-bpe-v1":
        raise ValueError("O snapshot nao corresponde ao byte-BPE oficial de 4.096 entradas.")
    return tok


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag.lower() in {"script", "style", "noscript", "svg"}:
            self.hidden += 1
        if tag.lower() in {"p", "div", "br", "li", "article", "section", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag.lower() in {"script", "style", "noscript", "svg"} and self.hidden:
            self.hidden -= 1
        if tag.lower() in {"p", "div", "li", "article", "section", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def clean_text(text: str) -> tuple[str | None, str | None]:
    if not isinstance(text, str):
        return None, "text_not_string"
    if "\ufffd" in text:
        return None, "replacement_character"
    if "\x00" in text:
        return None, "nul_byte"
    parser = _TextExtractor()
    try:
        parser.feed(text)
        parser.close()
        text = "".join(parser.parts) if "<" in text and ">" in text else text
    except Exception:
        return None, "html_parse_error"
    text = html.unescape(text)
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    paragraphs = []
    for paragraph in re.split(r"\n\s*\n+", text):
        paragraph = re.sub(r"[ \t]+", " ", paragraph).strip()
        if paragraph:
            paragraphs.append(paragraph)
    text = "\n\n".join(paragraphs)
    if len(text) < 200:
        return None, "too_short"
    if len(text) > 100_000:
        return None, "too_long"
    words = WORD_RE.findall(text)
    if len(words) < 40:
        return None, "too_few_words"
    folded = [w.casefold() for w in words]
    pt_count = sum(w in STOP_PT for w in folded)
    en_count = sum(w in STOP_EN for w in folded)
    accents = sum(ch in "áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ" for ch in text)
    if pt_count < max(3, math.ceil(len(words) * 0.018)) and accents < 2:
        return None, "portuguese_heuristic_low"
    if en_count > pt_count * 1.8 and accents < 2:
        return None, "likely_non_portuguese"
    if len(URL_RE.findall(text)) / max(1, len(words)) > 0.02:
        return None, "link_heavy"
    lines = [x.strip().casefold() for x in text.splitlines() if x.strip()]
    if len(lines) >= 8 and len(set(lines)) / len(lines) < 0.4:
        return None, "repeated_navigation_or_lines"
    if any(re.search(pat, text, re.I) for pat in TOXIC_TERMS):
        return None, "local_profanity_heuristic"
    if contains_high_confidence_pii(text):
        return None, "possible_personal_data"
    grams = list(zip(folded, folded[1:], folded[2:], folded[3:], folded[4:]))
    if grams and len(set(grams)) / len(grams) < 0.45:
        return None, "repetitive_text"
    if sum(1 for _ in re.finditer(r"R\$\s?\d|\bSKU\b|\bparcelas\b", text, re.I)) >= 8:
        return None, "commercial_listing_heuristic"
    return text, None


def _valid_cpf(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    if len(digits) != 11 or len(set(digits)) == 1:
        return False
    first = sum(int(digits[i]) * (10-i) for i in range(9))
    check1 = (first * 10) % 11
    check1 = 0 if check1 == 10 else check1
    second = sum(int(digits[i]) * (11-i) for i in range(10))
    check2 = (second * 10) % 11
    check2 = 0 if check2 == 10 else check2
    return digits[-2:] == f"{check1}{check2}"


def legacy_pii_flags(text: str) -> set[str]:
    """Reproduce the former broad detector for shadow comparison only."""
    flags = set()
    if EMAIL_RE.search(text): flags.add("email")
    if CPF_RE.search(text): flags.add("cpf_pattern")
    if PHONE_RE.search(text): flags.add("phone_pattern")
    return flags


def pii_flags(text: str) -> set[str]:
    """Conservative local PII signals; no external classifier is used."""
    flags = set()
    if EMAIL_RE.search(text): flags.add("email")
    if any(_valid_cpf(match.group()) for match in CPF_RE.finditer(text)):
        flags.add("valid_cpf")
    for match in PHONE_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        left, right = max(0, match.start()-40), min(len(text), match.end()+40)
        contextual = bool(PHONE_CONTEXT_RE.search(text[left:right]))
        explicitly_international = match.group().lstrip().startswith(("+", "00"))
        formatted = any(ch in match.group() for ch in "().-") or " " in match.group()
        if 9 <= len(digits) <= 15 and (contextual or (explicitly_international and formatted)):
            flags.add("phone_high_confidence")
            break
    return flags


def contains_high_confidence_pii(text: str) -> bool:
    return bool(pii_flags(text))


def canonical_url(value: str) -> str:
    from urllib.parse import urlsplit, urlunsplit
    try:
        parsed = urlsplit(value.strip())
        host = (parsed.hostname or "").lower()
        if host.startswith("www."):
            host = host[4:]
        path = re.sub(r"/{2,}", "/", parsed.path or "/").rstrip("/")
        return urlunsplit((parsed.scheme.lower() or "https", host, path, "", ""))
    except Exception:
        return value.strip()


def source_domain(value: str) -> str:
    from urllib.parse import urlsplit
    host = (urlsplit(value).hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    labels = host.split(".")
    compound = {"com.br", "org.br", "net.br", "gov.br", "edu.br", "com.pt", "org.pt"}
    if len(labels) >= 3 and ".".join(labels[-2:]) in compound:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:]) if len(labels) >= 2 else host


def language_variant(text: str, url: str) -> tuple[str, str]:
    folded = unicodedata.normalize("NFD", text.casefold())
    folded = "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")
    vocab = set(words(folded))
    br_count = len(vocab & BR_MARKERS)
    pt_count = len(vocab & PT_MARKERS)
    from urllib.parse import urlsplit
    host = (urlsplit(url).hostname or "").lower()
    if br_count >= 2 and pt_count == 0:
        return "pt-BR-likely", "local_lexicon"
    if pt_count >= 2 and br_count == 0:
        return "pt-PT-likely", "local_lexicon"
    if host.endswith(".br") or host.endswith(".pt"):
        return "pt-variant-uncertain", "ccTLD_only"
    return "pt-variant-unknown", "insufficient_local_evidence"


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def words(text: str) -> list[str]:
    return [w.casefold() for w in WORD_RE.findall(text)]


def simhash(text: str, bits: int = 64) -> int:
    ws = words(text)
    if not ws:
        return 0
    width = min(5, len(ws))
    shingles = {"\x1f".join(ws[i:i+width]) for i in range(max(1, len(ws)-width+1))}
    votes = [0] * bits
    for shingle in shingles:
        val = int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big")
        for bit in range(bits):
            votes[bit] += 1 if val & (1 << bit) else -1
    return sum((1 << bit) for bit, vote in enumerate(votes) if vote >= 0)


class NearDuplicateIndex:
    """Small-memory SimHash LSH; conservative threshold, deterministic."""
    def __init__(self, threshold: int = 3):
        self.threshold = threshold
        self.bands: dict[tuple[int, int], list[int]] = defaultdict(list)
        self.values: list[int] = []

    def add_or_match(self, text: str) -> bool:
        value = simhash(text)
        if self.matches_value(value):
            return True
        idx = len(self.values)
        self.values.append(value)
        for band in range(8):
            self.bands[(band, (value >> (band * 8)) & 255)].append(idx)
        return False

    def matches(self, text: str) -> bool:
        return self.matches_value(simhash(text))

    def matches_value(self, value: int) -> bool:
        candidates = set()
        for band in range(8):
            piece = (value >> (band * 8)) & 255
            candidates.update(self.bands[(band, piece)])
        return any((value ^ self.values[idx]).bit_count() <= self.threshold for idx in candidates)


def score_summary(values: list[float | None]) -> dict:
    data = sorted(float(v) for v in values if v is not None)
    if not data:
        return {"count": 0, "missing": len(values)}
    def q(p):
        return data[min(len(data)-1, int(round((len(data)-1)*p)))]
    return {"count": len(data), "missing": len(values)-len(data), "min": data[0],
            "p01": q(.01), "p10": q(.10), "p25": q(.25), "p50": q(.50),
            "p75": q(.75), "p90": q(.90), "p95": q(.95), "p99": q(.99),
            "max": data[-1], "mean": sum(data)/len(data)}


def split_for_group(group: str, seed: int = 1701, validation_percent: int = 2) -> str:
    value = int.from_bytes(hashlib.blake2b(f"{seed}:{group}".encode(), digest_size=8).digest(), "big")
    return "validation" if value % 100 < validation_percent else "train"


def candidate_duplicate_reason(url: str, normalized_hash: str, seen_urls: set[str], seen_hashes: set[str]) -> str | None:
    """ID is retained as provenance; duplicate rejection is based on URL/content."""
    if url in seen_urls:
        return "duplicate_url"
    if normalized_hash and normalized_hash in seen_hashes:
        return "exact_duplicate"
    return None


def make_windows(token_ids: list[int], block_size: int = 256) -> list[tuple[list[int], list[int]]]:
    """Return next-token windows without crossing the source document boundary."""
    if block_size < 1:
        raise ValueError("block_size deve ser positivo")
    result = []
    for start in range(0, max(0, len(token_ids)-1), block_size):
        x = token_ids[start:start+block_size]
        y = token_ids[start+1:start+block_size+1]
        if x and len(x) == len(y):
            result.append((x, y))
    return result


def collate_windows(examples: list[tuple[list[int], list[int]]], block_size: int = 256):
    import torch
    x = torch.zeros((len(examples), block_size), dtype=torch.long)
    y = torch.full((len(examples), block_size), -100, dtype=torch.long)
    for i, (ids, targets) in enumerate(examples):
        if len(ids) != len(targets) or len(ids) > block_size:
            raise ValueError("Sequencia incompatível com janela ou deslocamento causal")
        x[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        y[i, :len(targets)] = torch.tensor(targets, dtype=torch.long)
    return x, y


class ByteBudget:
    def __init__(self, maximum: int):
        self.maximum = maximum
        self.used = 0
        self.requests = 0

    def request(self, url: str, start: int, stop: int, timeout: float = 30.0) -> bytes:
        count = stop - start + 1
        if self.used + count > self.maximum:
            raise RuntimeError(f"Limite de transferência excedido: {self.used}+{count}>{self.maximum}")
        req = Request(url, headers={"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity",
                                    "User-Agent": "QuestForgeAI-ClassiCC-ingestion/1.0"})
        try:
            response = urlopen(req, timeout=timeout)
        except (HTTPError, URLError) as exc:
            raise RuntimeError(f"Falha HTTP ao ler intervalo Parquet: {exc}") from exc
        with response:
            if response.status != 206:
                raise RuntimeError(f"Servidor nao respeitou HTTP Range (status {response.status}); transferencia cancelada")
            content_range = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", content_range)
            if not match or int(match.group(1)) != start or int(match.group(2)) != stop:
                raise RuntimeError(f"Content-Range inesperado: {content_range!r}")
            body = response.read(count)
        if len(body) != count:
            raise RuntimeError(f"Intervalo parcial: esperado {count} bytes, recebido {len(body)}")
        self.used += len(body)
        self.requests += 1
        return body


class BoundedRangeReader(io.RawIOBase):
    """File-like Parquet reader. Refuses full-file HTTP responses and caps bytes."""
    def __init__(self, url: str, size: int, budget: ByteBudget, block_size: int = 262144, cache_blocks: int = 16):
        super().__init__()
        self.url, self.size, self.budget = url, int(size), budget
        self.block_size, self.cache_blocks, self.pos = block_size, cache_blocks, 0
        self.cache: OrderedDict[int, bytes] = OrderedDict()

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        target = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        if target < 0: raise ValueError("seek antes do inicio")
        self.pos = min(target, self.size)
        return self.pos

    def _block(self, number: int) -> bytes:
        if number in self.cache:
            self.cache.move_to_end(number)
            return self.cache[number]
        start = number * self.block_size
        stop = min(self.size, start + self.block_size) - 1
        data = self.budget.request(self.url, start, stop)
        self.cache[number] = data
        while len(self.cache) > self.cache_blocks:
            self.cache.popitem(last=False)
        return data

    def read(self, size=-1):
        if size is None or size < 0:
            size = self.size - self.pos
        if size == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + size)
        chunks = []
        while self.pos < end:
            number = self.pos // self.block_size
            block = self._block(number)
            offset = self.pos - number * self.block_size
            take = min(end - self.pos, len(block) - offset)
            if take <= 0: raise IOError("Bloco HTTP vazio ou incompleto")
            chunks.append(block[offset:offset+take]); self.pos += take
        return b"".join(chunks)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        size = len(data)
        buffer[:size] = data
        return size


def _hub_metadata():
    try:
        from huggingface_hub import HfApi, hf_hub_url
    except ImportError as exc:
        raise RuntimeError("Dependência opcional ausente: huggingface_hub") from exc
    info = HfApi().dataset_info(REPO_ID, files_metadata=True)
    siblings = []
    for item in info.siblings:
        name = item.rfilename
        size = getattr(item, "size", None)
        if name.lower().endswith(".parquet"):
            siblings.append({"path": name, "size_bytes": size, "url": hf_hub_url(REPO_ID, name, repo_type="dataset", revision=info.sha)})
    card = info.card_data.to_dict() if info.card_data else {}
    return {"repo_id": REPO_ID, "revision": info.sha, "license_metadata": card.get("license"),
            "parquet_files": siblings, "metadata_fetched_at": utc_now()}, card


def _check_space(max_cache_bytes: int, min_free_bytes: int):
    usage = shutil.disk_usage(DATA.parent.parent)
    if usage.free - max_cache_bytes < min_free_bytes:
        raise RuntimeError(f"Espaço livre insuficiente: {usage.free} bytes; reserva exigida {max_cache_bytes + min_free_bytes}")
    return usage


def _choose_shards(files: list[dict], count: int) -> list[dict]:
    files = sorted((x for x in files if x.get("size_bytes") is not None), key=lambda x: x["path"])
    if len(files) < count:
        count = len(files)
    if not count:
        return []
    indexes = sorted({round(i * (len(files)-1) / max(1, count-1)) for i in range(count)})
    return [files[i] for i in indexes]


def iter_record_rows(parquet, start_rows: int = 0, batch_size: int = 64):
    """Yield (row, zero-based row offset) across row groups, including resume."""
    if start_rows < 0:
        raise ValueError("start_rows deve ser não negativo")
    row_group_start = 0
    for group in range(parquet.metadata.num_row_groups):
        group_rows = parquet.metadata.row_group(group).num_rows
        group_end = row_group_start + group_rows
        if group_end <= start_rows:
            row_group_start = group_end
            continue
        row_skip = max(0, start_rows - row_group_start)
        row_position = row_group_start + row_skip
        for batch in parquet.iter_batches(batch_size=batch_size, row_groups=[group], columns=sorted(EXPECTED_FIELDS)):
            rows = batch.to_pylist()
            if row_skip:
                rows = rows[row_skip:]
                row_skip = 0
            for row in rows:
                yield row, row_position
                row_position += 1
        row_group_start = group_end


def _jsonl_rows(path: Path):
    if not path.exists(): return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip(): yield json.loads(line)


def acquire(args) -> dict:
    if args.max_documents < 1 or args.progress_every < 1 or args.batch_size < 1 or args.range_cache_blocks < 1:
        raise ValueError("max-documents, progress-every, batch-size e range-cache-blocks precisam ser positivos")
    tok = load_tokenizer()
    DATA.mkdir(parents=True, exist_ok=True); RAW.mkdir(parents=True, exist_ok=True); META.mkdir(parents=True, exist_ok=True)
    usage = _check_space(args.max_cache_bytes, args.min_free_bytes)
    snapshot, _ = _hub_metadata()
    if not snapshot["parquet_files"]:
        raise RuntimeError("O Hub nao forneceu arquivos Parquet identificáveis")
    if any(x["size_bytes"] is None for x in snapshot["parquet_files"]):
        raise RuntimeError("Metadados sem tamanho de arquivo; abortado para manter limite de transferência verificável")
    write_json(META / "source_snapshot.json", snapshot)
    shards = _choose_shards(snapshot["parquet_files"], args.shards)
    if not shards: raise RuntimeError("Nenhum shard compatível para amostragem")
    try:
        from pyarrow.parquet import ParquetFile
    except ImportError as exc:
        raise RuntimeError("Dependência opcional ausente: pyarrow") from exc
    budget = ByteBudget(args.max_transfer_bytes)
    raw_path = RAW / "candidates.jsonl"
    state_path = META / "acquisition_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    if state and state.get("revision") != snapshot.get("revision"):
        raise RuntimeError("A revisão do dataset mudou desde a aquisição anterior; retome somente após revisar os shards e reiniciar explicitamente o estado.")
    rows_by_shard = state.get("rows_by_shard", {})
    legacy_replay_limits = state.get("legacy_replay_limit_by_shard", {})
    counters = Counter(state.get("rejections", {}))
    legacy_id_rejections = int(state.get("legacy_duplicate_id_rejections", 0))
    legacy_id_rejections += counters.pop("duplicate_id", 0)
    legacy_filter_rejections = Counter(state.get("legacy_filter_rejections", {}))
    for old_reason in ("possible_personal_data", "corrupt_encoding_or_nul"):
        legacy_filter_rejections[old_reason] += counters.pop(old_reason, 0)
    acquisition_seed = int(state.get("seed", args.seed))
    selected_paths = [item["path"] for item in _choose_shards(snapshot["parquet_files"], args.shards)]
    if state:
        old_selected = state.get("selected_shards")
        if old_selected is not None and old_selected != selected_paths:
            raise RuntimeError("A seleção de shards mudou desde a aquisição anterior; mantenha --shards para retomar com segurança.")
        if old_selected is None and set(rows_by_shard) != set(selected_paths):
            raise RuntimeError("O estado antigo não identifica os shards selecionados; backup preservado, migração automática recusada.")
        if legacy_replay_limits and set(legacy_replay_limits) != set(selected_paths):
            raise RuntimeError("O mapa de replay legado não corresponde aos shards selecionados; migração recusada.")
    id_hashes: dict[str, set[str]] = defaultdict(set)
    id_collision_rows = int(state.get("id_collision_rows", 0))
    id_collision_distinct_content = int(state.get("id_collision_distinct_content", 0))
    seen_urls, seen_hashes = set(), set()
    tokens_have = 0
    for row in _jsonl_rows(raw_path):
        seen_urls.add(canonical_url(str(row.get("url", ""))))
        normalized_hash = row.get("normalized_sha256", "")
        seen_hashes.add(normalized_hash)
        id_hashes[str(row.get("id", ""))].add(normalized_hash)
        tokens_have += int(row.get("questforge_tokens", 0))
    opened = []
    for shard in shards:
        reader = BoundedRangeReader(shard["url"], shard["size_bytes"], budget,
                                    cache_blocks=args.range_cache_blocks)
        parquet = ParquetFile(reader)
        actual = set(parquet.schema.names)
        if not EXPECTED_FIELDS.issubset(actual):
            raise RuntimeError(f"Esquema Parquet incompleto em {shard['path']}: {sorted(actual)}")
        opened.append((shard, parquet))

    iterators = {shard["path"]: iter(iter_record_rows(parquet, rows_by_shard.get(shard["path"], 0), args.batch_size))
                 for shard, parquet in opened}
    start_time = time.monotonic(); examined = int(state.get("examined_total", 0)); examined_this_run = 0
    accepted = int(state.get("accepted_docs", len(list(_jsonl_rows(raw_path)))))
    new_since_sync = 0; max_file_bytes = raw_path.stat().st_size if raw_path.exists() else 0
    transfer_before = int(state.get("bytes_transferred_total", 0))
    elapsed_before = float(state.get("elapsed_seconds_total", 0.0))
    disk_limit_reached = max_file_bytes >= args.max_disk_bytes
    pii_comparison = Counter(state.get("pii_filter_comparison", {}))
    corrupt_comparison = Counter(state.get("corrupt_filter_comparison", {}))
    legacy_replayed_rows = sum(min(int(rows_by_shard.get(name, 0)), int(limit))
                               for name, limit in legacy_replay_limits.items())
    legacy_replay_total = sum(int(limit) for limit in legacy_replay_limits.values())
    accepted_before = accepted
    last_progress = 0
    mode = "a" if raw_path.exists() else "w"
    with raw_path.open(mode, encoding="utf-8", newline="\n") as out:
        active = list(iterators)
        while active and not disk_limit_reached and (tokens_have < args.target_tokens or legacy_replayed_rows < legacy_replay_total) and examined_this_run < args.max_documents:
            if time.monotonic() - start_time >= args.max_seconds: break
            progressed = False
            for shard_name in list(active):
                try: row, row_index = next(iterators[shard_name])
                except StopIteration:
                    active.remove(shard_name); continue
                progressed = True; examined += 1; examined_this_run += 1
                rows_by_shard[shard_name] = int(rows_by_shard.get(shard_name, 0)) + 1
                legacy_replayed_rows = sum(min(int(rows_by_shard.get(name, 0)), int(limit))
                                           for name, limit in legacy_replay_limits.items())
                doc_id, url, text = str(row.get("id") or ""), str(row.get("url") or ""), row.get("text")
                if isinstance(text, str):
                    old_pii, new_pii = legacy_pii_flags(text), pii_flags(text)
                    if old_pii: pii_comparison["legacy_rows_flagged"] += 1
                    if new_pii: pii_comparison["current_rows_flagged"] += 1
                    pii_comparison["legacy_only_rows"] += int(bool(old_pii) and not new_pii)
                    pii_comparison["current_only_rows"] += int(bool(new_pii) and not old_pii)
                    has_replacement, has_nul = "\ufffd" in text, "\x00" in text
                    corrupt_comparison["replacement_character_rows"] += int(has_replacement)
                    corrupt_comparison["nul_byte_rows"] += int(has_nul)
                    corrupt_comparison["legacy_corrupt_or_nul_rows"] += int(has_replacement or has_nul)
                cleaned, reason = clean_text(text)
                if not doc_id or not url: reason = reason or "missing_identity_or_url"
                normalized_url = canonical_url(url)
                normalized_hash = stable_hash(cleaned) if cleaned else ""
                if doc_id in id_hashes:
                    id_collision_rows += 1
                    if normalized_hash and normalized_hash not in id_hashes[doc_id]:
                        id_collision_distinct_content += 1
                if normalized_hash:
                    id_hashes[doc_id].add(normalized_hash)
                if reason is None:
                    reason = candidate_duplicate_reason(normalized_url, normalized_hash, seen_urls, seen_hashes)
                if reason:
                    counters[reason] += 1
                else:
                    ids = tok.encode(cleaned)
                    item = {"id": doc_id, "url": url, "text": text, "edu_score": row.get("edu_score"),
                            "stem_score": row.get("stem_score"), "toxic_score": row.get("toxic_score"),
                            "revision": snapshot["revision"], "shard": shard_name,
                            "row_index": row_index,
                            "source_record_key": f"{snapshot['revision']}:{shard_name}:{row_index}",
                            "normalized_sha256": normalized_hash, "questforge_tokens": len(ids), "acquired_at": utc_now()}
                    payload = json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n"
                    payload_bytes = len(payload.encode("utf-8"))
                    if max_file_bytes + payload_bytes > args.max_disk_bytes:
                        counters["disk_budget_reached"] += 1; disk_limit_reached = True; break
                    out.write(payload); max_file_bytes += payload_bytes; tokens_have += len(ids); accepted += 1
                    seen_urls.add(normalized_url); seen_hashes.add(normalized_hash)
                new_since_sync += 1
                if examined_this_run - last_progress >= args.progress_every:
                    elapsed = max(0.001, time.monotonic() - start_time)
                    print(f"[ClassiCC] examined_run={examined_this_run}/{args.max_documents} total={examined} accepted_run={accepted-accepted_before} tokens={tokens_have}/{args.target_tokens} transfer={budget.used}/{args.max_transfer_bytes}B rate={examined_this_run/elapsed:.1f} rows/s", flush=True)
                    last_progress = examined_this_run
                if new_since_sync >= 128:
                    out.flush(); os.fsync(out.fileno())
                    write_json(state_path, {"state_schema_version": 2, "revision": snapshot["revision"], "seed": acquisition_seed,
                                           "selected_shards": selected_paths, "rows_by_shard": rows_by_shard,
                                           "legacy_replay_limit_by_shard": legacy_replay_limits,
                                           "legacy_replayed_rows_total": legacy_replayed_rows,
                                           "examined_total": examined, "accepted_docs": accepted, "candidate_tokens": tokens_have,
                                           "rejections": dict(counters), "legacy_duplicate_id_rejections": legacy_id_rejections,
                                           "legacy_filter_rejections": dict(legacy_filter_rejections),
                                           "id_collision_rows": id_collision_rows,
                                           "id_collision_distinct_content": id_collision_distinct_content,
                                           "pii_filter_comparison": dict(pii_comparison),
                                           "corrupt_filter_comparison": dict(corrupt_comparison),
                                           "bytes_transferred_total": transfer_before + budget.used,
                                           "elapsed_seconds_total": elapsed_before + time.monotonic() - start_time,
                                           "updated_at": utc_now()})
                    new_since_sync = 0
                if ((tokens_have >= args.target_tokens and legacy_replayed_rows >= legacy_replay_total)
                        or examined_this_run >= args.max_documents): break
            if not progressed or disk_limit_reached or max_file_bytes >= args.max_disk_bytes: break
        out.flush(); os.fsync(out.fileno())
    elapsed = time.monotonic() - start_time
    legacy_replayed_rows = sum(min(int(rows_by_shard.get(name, 0)), int(limit))
                               for name, limit in legacy_replay_limits.items())
    write_json(state_path, {"state_schema_version": 2, "revision": snapshot["revision"], "seed": acquisition_seed,
                            "selected_shards": selected_paths, "rows_by_shard": rows_by_shard,
                            "legacy_replay_limit_by_shard": legacy_replay_limits,
                            "legacy_replayed_rows_total": legacy_replayed_rows,
                            "examined_total": examined, "accepted_docs": accepted, "candidate_tokens": tokens_have,
                            "rejections": dict(counters), "legacy_duplicate_id_rejections": legacy_id_rejections,
                            "legacy_filter_rejections": dict(legacy_filter_rejections),
                            "id_collision_rows": id_collision_rows,
                            "id_collision_distinct_content": id_collision_distinct_content,
                            "pii_filter_comparison": dict(pii_comparison),
                            "corrupt_filter_comparison": dict(corrupt_comparison),
                            "bytes_transferred_total": transfer_before + budget.used,
                            "elapsed_seconds_total": elapsed_before + elapsed, "updated_at": utc_now()})
    result = {"revision": snapshot["revision"], "license_metadata": snapshot["license_metadata"],
              "selected_shards": [x["path"] for x in shards], "docs_examined_total": examined,
              "candidate_docs_total": accepted, "candidate_tokens_questforge_bpe_total": tokens_have,
              "bytes_transferred_payload_this_run": budget.used,
              "bytes_transferred_payload_total": transfer_before + budget.used,
              "http_range_requests_this_run": budget.requests,
              "range_cache_blocks_per_shard": args.range_cache_blocks,
              "transfer_budget_bytes_this_run": args.max_transfer_bytes,
              "candidate_file_bytes": max_file_bytes, "max_disk_bytes": args.max_disk_bytes,
              "disk_limit_reached": disk_limit_reached,
              "documents_examined_this_run": examined_this_run,
              "legacy_rows_replayed_total": legacy_replayed_rows,
              "legacy_duplicate_id_rejections_preserved": legacy_id_rejections,
              "legacy_filter_rejections_preserved": dict(legacy_filter_rejections),
              "id_collision_rows_cumulative": id_collision_rows,
              "id_collision_distinct_content_cumulative": id_collision_distinct_content,
              "pii_filter_comparison_cumulative": dict(pii_comparison),
              "corrupt_filter_comparison_cumulative": dict(corrupt_comparison),
              "elapsed_seconds_this_run": elapsed, "rejections_cumulative": dict(counters),
              "disk_free_before_bytes": usage.free, "license_status": "missing_or_unverified" if not snapshot["license_metadata"] else "metadata_present_requires_review",
              "training_permitted": False, "quarantine_only": True}
    write_json(META / "latest_acquisition.json", result)
    with (META / "acquisition_history.jsonl").open("a", encoding="utf-8", newline="\n") as history:
        history.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
    write_json(ARTIFACTS / "latest_acquisition.json", result)
    return result


def audit() -> dict:
    tok = load_tokenizer(); raw_path = RAW / "candidates.jsonl"
    if not raw_path.is_file(): raise FileNotFoundError(f"Dados em quarentena nao encontrados: {raw_path}")
    scores = {name: [] for name in ("edu_score", "stem_score", "toxic_score")}
    chars = bytes_total = words_total = tokens = docs = 0; domains = Counter(); lengths = []; reasons = Counter(); sample_refs = []
    for row in _jsonl_rows(raw_path):
        docs += 1; text = row.get("text", "")
        cleaned, reason = clean_text(text)
        if reason: reasons[reason] += 1; continue
        chars += len(cleaned); bytes_total += len(cleaned.encode("utf-8")); words_total += len(WORD_RE.findall(cleaned))
        ids = tok.encode(cleaned); tokens += len(ids); lengths.append(len(ids))
        for name in scores:
            value = row.get(name)
            try: scores[name].append(float(value) if value is not None else None)
            except (ValueError, TypeError): scores[name].append(None)
        host = source_domain(row.get("url", ""))
        domains[host] += 1
        if len(sample_refs) < 12:
            sample_refs.append({"id": row.get("id"), "url": row.get("url"), "sha256": row.get("normalized_sha256"),
                                "characters": len(cleaned), "tokens": len(ids)})
    if not docs: raise ValueError("Quarentena vazia")
    def quantile(data, p):
        valid = sorted(float(x) for x in data if x is not None)
        return valid[min(len(valid)-1, round((len(valid)-1)*p))] if valid else None
    hist = {key: score_summary(val) for key, val in scores.items()}
    result = {"source": REPO_ID, "source_revision": json.loads((META / "source_snapshot.json").read_text(encoding="utf-8")).get("revision"),
              "candidate_documents": docs, "characters": chars, "utf8_bytes": bytes_total,
              "word_tokens_regex": words_total, "bytes_per_questforge_token": bytes_total/max(1,tokens),
              "characters_per_questforge_token": chars/max(1,tokens),
              "questforge_byte_bpe_tokens": tokens, "mean_tokens_per_document": tokens/max(1,docs),
              "length_tokens_min": min(lengths, default=0), "length_tokens_p50": quantile(lengths,.5),
              "length_tokens_p95": quantile(lengths,.95), "length_tokens_max": max(lengths, default=0),
              "score_distributions": hist, "toxic_score_p99_candidate_cutoff": hist["toxic_score"].get("p99"),
              "domain_count": len(domains), "top_domains": domains.most_common(30), "rejection_reasons": dict(reasons),
              "sample_references_only": sample_refs, "license_status": "quarantine_only", "generated_at": utc_now()}
    write_json(META / "audit_report.json", result)
    write_json(ARTIFACTS / "audit_report.json", result)
    return result


def classify_style(text: str) -> str:
    t = text.casefold()
    buckets = {
        "journalistic": ("segundo", "informou", "nesta terça", "de acordo com"),
        "educational": ("aprendizagem", "estudantes", "conceito", "professor"),
        "scientific": ("pesquisa", "estudo", "método", "resultados"),
        "sports": ("campeonato", "partida", "equipe", "atleta"),
        "commercial": ("preço", "produto", "compre", "promoção"),
        "narrative": ("disse", "pensou", "respondeu", "olhou"),
    }
    scores = {key: sum(term in t for term in terms) for key, terms in buckets.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else "informative_or_unclassified"


def prepare(args) -> dict:
    audit_path = META / "audit_report.json"
    if not audit_path.exists(): raise RuntimeError("Execute audit antes de definir filtros de score")
    audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
    snapshot = json.loads((META / "source_snapshot.json").read_text(encoding="utf-8"))
    license_reference = args.license_review_reference.strip()
    licensed = bool(license_reference)
    outdir = PROCESSED if licensed else PROCESSED / "quarantine"
    outdir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(); toxic_limit = audit_data.get("toxic_score_p99_candidate_cutoff")
    raw_path = RAW / "candidates.jsonl"
    literature_path = ROOT / "dataset" / "external" / "brazilian_literature"
    lit_index = NearDuplicateIndex()
    if literature_path.exists():
        for path in literature_path.rglob("*.txt"):
            try:
                text = path.read_text(encoding="utf-8")
                if len(text) > 200: lit_index.add_or_match(text)
            except (UnicodeError, OSError): continue
    exact, urls = set(), set(); near = NearDuplicateIndex(); domain_docs = Counter(); domain_tokens = Counter()
    counts = Counter(); split_tokens = Counter(); split_chars = Counter(); split_words = Counter(); by_variant = Counter(); by_style = Counter()
    split_paths = {"train": outdir / "train.jsonl", "validation": outdir / "validation.jsonl"}
    handles = {key: value.open("w", encoding="utf-8", newline="\n") for key, value in split_paths.items()}
    try:
        for row in _jsonl_rows(raw_path):
            counts["examined"] += 1
            cleaned, reason = clean_text(row.get("text"))
            if reason: counts[f"rejected:{reason}"] += 1; continue
            key = stable_hash(cleaned); url_key = canonical_url(str(row.get("url", "")))
            if key in exact: counts["rejected:exact_duplicate"] += 1; continue
            if url_key in urls: counts["rejected:duplicate_url"] += 1; continue
            if lit_index.matches(cleaned): counts["rejected:literature_near_duplicate"] += 1; continue
            if near.add_or_match(cleaned): counts["rejected:near_duplicate"] += 1; continue
            try: toxic = float(row.get("toxic_score"))
            except (ValueError, TypeError): counts["rejected:missing_toxic_score"] += 1; continue
            if toxic_limit is not None and toxic > toxic_limit:
                counts["rejected:toxic_score_above_p99"] += 1; continue
            host = source_domain(row.get("url", "")) or "unknown"
            if domain_docs[host] >= args.max_docs_per_domain or domain_tokens[host] >= args.max_tokens_per_domain:
                counts["rejected:domain_cap"] += 1; continue
            ids = tok.encode(cleaned)
            if not ids: counts["rejected:no_tokens"] += 1; continue
            variant, variant_evidence = language_variant(cleaned, str(row.get("url", "")))
            family = stable_hash(key + "\n" + url_key); split = split_for_group(family, args.seed, 2)
            style = classify_style(cleaned)
            output = {"id": row["id"], "url": row["url"], "revision": row["revision"], "shard": row["shard"],
                      "sha256": key, "group_id": family, "split": split, "text": cleaned,
                      "questforge_tokens": len(ids), "edu_score": row.get("edu_score"), "stem_score": row.get("stem_score"),
                      "toxic_score": toxic, "language_variant_heuristic": variant, "language_evidence": variant_evidence,
                      "style_heuristic": style, "filters": {"nfc": True, "toxic_p99_limit": toxic_limit}}
            handles[split].write(json.dumps(output, ensure_ascii=False, separators=(",", ":")) + "\n")
            exact.add(key); urls.add(url_key); domain_docs[host] += 1; domain_tokens[host] += len(ids)
            counts["accepted"] += 1; split_tokens[split] += len(ids); split_chars[split] += len(cleaned); split_words[split] += len(WORD_RE.findall(cleaned))
            by_variant[variant] += 1; by_style[style] += 1
            if sum(split_tokens.values()) >= args.target_tokens:
                break
    finally:
        for handle in handles.values(): handle.close()
    manifest = {"dataset": REPO_ID, "revision": snapshot.get("revision"), "split_seed": args.seed,
                "validation_percent": 2, "tokenizer": "questforge-byte-bpe-v1", "vocab_size": tok.vocab_size,
                "block_size_for_probe": 256, "document_boundary_policy": "sequences never cross documents; EOS token absent in official vocabulary",
                "license_status": "reviewed_by_operator" if licensed else "unresolved_quarantine_not_for_training",
                "license_review_reference": license_reference or None,
                "target_tokens_requested": args.target_tokens, "target_tokens_reached": sum(split_tokens.values()),
                "split_token_counts": dict(split_tokens),
                "split_character_counts": dict(split_chars), "split_word_counts_regex": dict(split_words),
                "counts": dict(counts), "domains": dict(domain_docs), "language_variant_heuristics": dict(by_variant),
                "style_heuristics": dict(by_style), "filters": {"min_chars": 200, "min_words": 40,
                "language": "local lexicon heuristic; no classifier", "toxic_score": "reject above candidate p99 after audit",
                "score_semantics": "regression values; distribution only, not probabilities", "max_docs_per_domain": args.max_docs_per_domain,
                "max_tokens_per_domain": args.max_tokens_per_domain, "near_duplicate": "64-bit SimHash, LSH, Hamming<=3",
                "literature_overlap": "same SimHash index against existing .txt corpus, read-only"},
                "created_at": utc_now(), "train_files": [split_paths["train"].name], "validation_files": [split_paths["validation"].name]}
    write_json(outdir / "manifest.json", manifest); write_json(META / "latest_prepare.json", manifest)
    write_json(ARTIFACTS / "latest_prepare.json", manifest)
    return manifest


def probe(args) -> dict:
    manifest_path = (PROCESSED if args.license_review_reference else PROCESSED / "quarantine") / "manifest.json"
    if not manifest_path.exists(): raise FileNotFoundError("Prepare primeiro o corpus, ainda que em quarentena")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["license_status"] != "reviewed_by_operator":
        raise RuntimeError("Sondagem de treino bloqueada: corpus segue em quarentena por licença nao esclarecida")
    if manifest.get("license_review_reference") != args.license_review_reference.strip():
        raise RuntimeError("A referencia de revisao de licença nao corresponde ao manifesto preparado")
    tok = load_tokenizer()
    from backend.generation.generator import load_generator
    checkpoint = ROOT / "checkpoints" / "etapa_11_4_2026-11-26" / "pretraining" / "questforge_pretraining_best_010000.pt"
    checkpoint_before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    model, loaded_tok = load_generator(checkpoint, "cpu")
    if loaded_tok.to_state() != tok.to_state(): raise ValueError("Tokenizador do checkpoint nao corresponde ao snapshot auditado")
    split = args.split; data_path = manifest_path.parent / f"{split}.jsonl"
    examples = []; doc_count = 0; token_count = 0
    for row in _jsonl_rows(data_path):
        ids = tok.encode(row["text"]); doc_count += 1; token_count += len(ids)
        examples.extend(make_windows(ids, model.block_size))
        if len(examples) >= args.batch_size: break
    if len(examples) < args.batch_size: raise RuntimeError("Amostra insuficiente para sondagem de batch")
    x, y = collate_windows(examples[:args.batch_size], model.block_size)
    model.eval()
    import torch
    import torch.nn.functional as F
    with torch.inference_mode():
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != checkpoint_before:
        raise RuntimeError("O checkpoint foi alterado durante a sondagem; resultado descartado")
    result = {"checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": digest,
              "device": "cpu", "model_eval": not model.training, "vocab": model.vocab_size,
              "block_size": model.block_size, "batch_shape": list(x.shape), "target_tokens": int((y != -100).sum()),
              "forward_loss_no_grad": float(loss), "doc_count_read": doc_count, "questforge_tokens_read": token_count,
              "optimizer_created": False, "backward_called": False, "weights_updated": False, "generated_at": utc_now()}
    write_json(META / "batch_probe.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("metadata", help="Consultar apenas metadados e esquema do dataset")
    ac = sub.add_parser("acquire", help="Aquisição incremental para quarentena")
    ac.add_argument("--target-tokens", type=int, default=1_000_000)
    ac.add_argument("--max-documents", type=int, default=DEFAULT_MAX_DOCUMENTS,
                    help="Máximo de linhas examinadas nesta execução; a retomada mantém o total acumulado")
    ac.add_argument("--max-transfer-bytes", type=int, default=536_870_912)
    ac.add_argument("--max-disk-bytes", type=int, default=1_073_741_824,
                    help="Limite cumulativo do arquivo candidates.jsonl (padrão: 1 GiB)")
    ac.add_argument("--max-cache-bytes", type=int, default=1_073_741_824)
    ac.add_argument("--min-free-bytes", type=int, default=21_474_836_480)
    ac.add_argument("--max-seconds", type=int, default=900)
    ac.add_argument("--shards", type=int, default=8)
    ac.add_argument("--batch-size", type=int, default=64)
    ac.add_argument("--progress-every", type=int, default=500, help="Linhas entre atualizações de progresso no terminal")
    ac.add_argument("--range-cache-blocks", type=int, default=16,
                    help="Blocos de 256 KiB mantidos em memória por shard para reduzir releituras HTTP")
    ac.add_argument("--seed", type=int, default=1701)
    sub.add_parser("audit", help="Auditar texto e distribuicoes de score da quarentena")
    prep = sub.add_parser("prepare", help="Filtrar, deduplicar e dividir; sem licenca, grava somente quarentena")
    prep.add_argument("--target-tokens", type=int, default=1_000_000)
    prep.add_argument("--seed", type=int, default=1701)
    prep.add_argument("--max-docs-per-domain", type=int, default=500)
    prep.add_argument("--max-tokens-per-domain", type=int, default=150_000)
    prep.add_argument("--license-review-reference", default="", help="URL/documento com termos de uso revisados; libera saida train/validation")
    pb = sub.add_parser("probe", help="Forward pass de leitura sem backward, somente após liberar corpus")
    pb.add_argument("--split", choices=("train", "validation"), default="train")
    pb.add_argument("--batch-size", type=int, default=4)
    pb.add_argument("--license-review-reference", default="")
    args = parser.parse_args()
    if args.command == "metadata":
        snap, _ = _hub_metadata(); write_json(META / "source_snapshot.json", snap); result = snap
    elif args.command == "acquire": result = acquire(args)
    elif args.command == "audit": result = audit()
    elif args.command == "prepare": result = prepare(args)
    else: result = probe(args)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__": main()
