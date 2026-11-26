"""Reproducible, non-destructive preparation of the local literature corpus."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = PROJECT_ROOT / "dataset" / "external" / "brazilian_literature"
DEFAULT_OUTPUT = DEFAULT_SOURCE / "processed"
_WORD = re.compile(r"\b\w+\b", re.UNICODE)
_PAGE = re.compile(r"^\s*(?:[-–—]\s*)?\d{1,4}(?:\s*[-–—])?\s*$")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_BOILERPLATE = re.compile(
    r"^(?:fonte\s*:|texto[- ](?:fonte|proveniente)|dispon[ií]vel em:|"
    r"todos os direitos reservados|copyright\b|reprodu[cç][aã]o proibida|"
    r"uso exclusivamente educacional|minist[eé]rio da educa[cç][aã]o|"
    r"biblioteca nacional\b|universidade\b.*(?:biblioteca|acervo)|"
    r"acervo digital\b|projeto gutenberg(?:\s|$))",
    re.IGNORECASE,
)


def _decode(raw: bytes) -> tuple[str, str]:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding, errors="strict"), encoding
        except UnicodeDecodeError:
            continue
    # latin-1 is total; this is defensive and should never occur.
    return raw.decode("latin-1", errors="replace"), "latin-1-replace"


def _canonical_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    # Remove controls and replacement characters, preserving tabs/newlines.
    text = "".join(ch for ch in text if ch in "\n\t" or (unicodedata.category(ch)[0] != "C" and ch != "\ufffd"))
    return text.replace("\x0c", "\n")


def clean_text(text: str) -> tuple[str, dict[str, int]]:
    """Remove only identifiable page/editorial noise; retain prose/paragraphs."""
    replacement_count = text.count("\ufffd")
    text = _canonical_text(text)
    counts = Counter()
    out = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            out.append("")
        elif _PAGE.fullmatch(stripped):
            counts["page_number_lines"] += 1
        elif _BOILERPLATE.search(stripped) or (_URL.search(stripped) and len(stripped) < 300):
            counts["editorial_lines"] += 1
        else:
            out.append(line.rstrip())
    # Collapse only runs of 3+ blank lines to a paragraph boundary (2 newlines).
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"
    counts["replacement_characters"] = replacement_count
    counts["output_chars"] = len(cleaned)
    counts["output_words"] = len(_WORD.findall(cleaned))
    return cleaned, dict(counts)


def prepare_corpus(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict:
    source, output = Path(source), Path(output)
    if not source.is_dir():
        raise FileNotFoundError(f"Corpus local não encontrado: {source}")
    files = sorted(p for p in source.rglob("*.txt") if output not in p.parents)
    exact: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        exact[hashlib.sha256(path.read_bytes()).hexdigest()].append(path)

    works = []
    normalized = defaultdict(list)
    for digest, group in sorted(exact.items()):
        # Prefer author subfolder path; root copies are normally duplicates.
        original = sorted(group, key=lambda p: (len(p.relative_to(source).parts) == 1, str(p).casefold()))[0]
        raw = original.read_bytes()
        decoded, encoding = _decode(raw)
        text, cleaning = clean_text(decoded)
        surface = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).casefold()).strip()
        normalized[hashlib.sha256(surface.encode("utf-8")).hexdigest()].append(original)
        author = original.relative_to(source).parts[0] if len(original.relative_to(source).parts) > 1 else "(raiz)"
        relative = original.relative_to(source).as_posix()
        works.append({
            "id": f"W{len(works)+1:03d}", "source_path": relative,
            "source_sha256": digest, "encoding_detected": encoding,
            "author_folder": author, "text": text, "cleaning": cleaning,
            "surface_sha256": hashlib.sha256(surface.encode("utf-8")).hexdigest(),
        })

    # Deterministic split by whole work and stratified by author where possible.
    by_author = defaultdict(list)
    for work in works:
        by_author[work["author_folder"]].append(work)
    train_ids, val_ids = set(), set()
    for author in sorted(by_author):
        author_works = sorted(by_author[author], key=lambda w: w["source_path"].casefold())
        if len(author_works) == 1:
            train_ids.add(author_works[0]["id"])
            continue
        # One validation work per author when >=4, else 1 for authors with 2+.
        n_val = max(1, round(len(author_works) * 0.15))
        val_ids.update(w["id"] for w in author_works[-n_val:])
        train_ids.update(w["id"] for w in author_works[:-n_val])

    output.mkdir(parents=True, exist_ok=True)
    total_chars = total_words = 0
    author_counts, cleaning_totals = Counter(), Counter()
    manifest_works = []
    for work in works:
        split = "validation" if work["id"] in val_ids else "train"
        target = output / split / f"{work['id']}.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(work["text"], encoding="utf-8", newline="\n")
        total_chars += work["cleaning"]["output_chars"]
        total_words += work["cleaning"]["output_words"]
        author_counts[work["author_folder"]] += 1
        cleaning_totals.update({k: v for k, v in work["cleaning"].items() if k not in ("output_chars", "output_words")})
        manifest_works.append({k: v for k, v in work.items() if k != "text"} | {"split": split, "processed_path": target.relative_to(output).as_posix()})

    # BPE corpus loader consumes this manifest; path is relative to processed/.
    report = {
        "schema_version": "questforge-literature-corpus-v1",
        "source_directory": str(source), "processed_directory": str(output),
        "provenance": "Brazilian Portuguese Literature Corpus by rtatman: https://www.kaggle.com/datasets/rtatman/brazilian-portuguese-literature-corpus . The Kaggle data card identifies 81 works and CC0/Public Domain.",
        "initial_txt_files": len(files), "unique_exact_works": len(works),
        "exact_duplicate_files": len(files) - len(works),
        "surface_duplicate_groups": sum(len(v) > 1 for v in normalized.values()),
        "surface_duplicate_extra_works": sum(max(0, len(v)-1) for v in normalized.values()),
        "unique_surface_hashes": len(normalized),
        "words": total_words, "characters": total_chars,
        "processed_bytes": sum((output / w["processed_path"]).stat().st_size for w in manifest_works),
        "encoding_counts": dict(Counter(w["encoding_detected"] for w in works)),
        "author_distribution": dict(sorted(author_counts.items())),
        "split_counts": {"train": len(train_ids), "validation": len(val_ids)},
        "cleaning_counts": dict(cleaning_totals),
        "cleaning_criteria": ["UTF-8 BOM/UTF-8 first, then strict Windows-1252, then Latin-1", "NFC normalization and newline normalization", "remove control/replacement characters, page-number-only lines, identified publisher/editorial lines and short URL lines", "retain prose, accents, punctuation and paragraph breaks; originals untouched"],
        "works": manifest_works,
    }
    (output / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = prepare_corpus()
    print(json.dumps({k: v for k, v in result.items() if k != "works"}, ensure_ascii=False, indent=2))
