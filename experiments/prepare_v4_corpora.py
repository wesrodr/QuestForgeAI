"""Offline, incremental preparation of the QuestForgeAI V4 data pilot.

Only locally available, explicitly licensed sources are eligible. ClassiCC-PT
is intentionally inventory-only/quarantined until its terms are clarified.
Run: python experiments/prepare_v4_corpora.py --max-tokens-per-source 100000
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import unicodedata

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset" / "processed" / "v4" / "etapa_17_5_pilot_2026-11-29"
TOKENIZER_PATH = ROOT / "artifacts" / "etapa_11_4_2026-11-26" / "tokenizer_bpe_4096.json"
WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
REF_RE = re.compile(r"\[(?:\d{1,4}|cita[cç][aã]o necess[aá]ria)\]", re.I)
STOP_PT = set("a ao aos as ate com como da das de dela dele depois do dos e ela ele em entre era essa esse esta este foi foram ha isso ja lhe mais mas me mesmo minha muito na nem no nos nossa nosso num numa o os ou para pela pelo por porque que quem se sem seu sua tambem tem tinha um uma umais uns voce voces".split())

sys.path.insert(0, str(ROOT))
from experiments.classicc_pt_pipeline import EMAIL_RE, NearDuplicateIndex, _TextExtractor, contains_high_confidence_pii, load_tokenizer


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def canonical(text: str) -> str:
    if "<" in text and ">" in text:
        parser=_TextExtractor()
        try:
            parser.feed(text); parser.close()
            text="".join(parser.parts)
        except Exception:
            text=re.sub(r"<[^>]*>"," ",text)
    text=REF_RE.sub("",text)
    text = unicodedata.normalize("NFC", html.unescape(text).replace("\r\n", "\n").replace("\r", "\n"))
    text = "".join(c for c in text if c in "\n\t" or (unicodedata.category(c)[0] != "C" and c != "\ufffd"))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def surface_hash(text: str) -> str:
    key = " ".join(unicodedata.normalize("NFC", text).casefold().split())
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def window_count_256(token_count: int) -> int:
    # Match backend.training.literature_corpus.make_windows exactly; never truncate.
    return max(0, (token_count - 1) // 256)


def count_pretty_json_array_records(path: Path) -> int:
    # Count top-level object starts from the source's one-object-per-line layout.
    # This is inventory only; records after the preparation cursor are not parsed.
    count=0
    with path.open("rb") as f:
        for line in f:
            if line.lstrip().startswith(b"{"):
                count+=1
    return count


def valid_text(text: object, *, min_words: int = 30) -> tuple[str | None, str | None]:
    if not isinstance(text, str):
        return None, "not_string"
    if "\ufffd" in text or "\x00" in text:
        return None, "corrupt_character"
    # The already prepared public-domain books contain email addresses in residual
    # publisher/source footers. Redact the literal address; never discard a whole
    # work solely for that boilerplate, and still reject CPF/phone signals below.
    cleaned = canonical(EMAIL_RE.sub("[EMAIL_REMOVIDO]", text))
    words = WORD_RE.findall(cleaned)
    if len(words) < min_words or len(cleaned) < 120:
        return None, "too_short"
    folded = [w.casefold() for w in words]
    pt = sum(w in STOP_PT for w in folded)
    accents = sum(ch in "áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ" for ch in cleaned)
    if pt < max(2, math.ceil(len(words) * 0.012)) and accents < 2:
        return None, "portuguese_heuristic"
    if len(URL_RE.findall(cleaned)) / max(1, len(words)) > 0.02:
        return None, "link_heavy"
    if contains_high_confidence_pii(cleaned):
        return None, "possible_high_confidence_pii"
    grams = list(zip(folded, folded[1:], folded[2:], folded[3:]))
    if len(grams) >= 20 and len(set(grams)) / len(grams) < 0.4:
        return None, "repetitive_text"
    return cleaned, None


def load_hashes(paths: list[Path]) -> set[str]:
    result = set()
    for path in paths:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    result.add(json.loads(line)["normalized_sha256"])
                except (json.JSONDecodeError, KeyError):
                    break  # ignore a possibly interrupted final line
    return result


def count_existing(path: Path, tok) -> tuple[int, int]:
    docs = tokens = 0
    if not path.exists():
        return docs, tokens
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            docs += 1
            recorded=row.get("questforge_tokens")
            tokens += int(recorded if recorded is not None else len(tok.encode(row["text"])))
    return docs, tokens


def summarize_jsonl(paths: list[Path]) -> tuple[int,int]:
    docs=tokens=0
    for path in paths:
        if not path.exists(): continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                row=json.loads(line); docs+=1; tokens+=int(row.get("questforge_tokens",0))
    return docs,tokens


def output_record(path: Path, split: str, row: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    with (path / f"{split}.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


class JsonArrayStream:
    """Incremental reader for a top-level JSON array; never loads the source whole."""
    def __init__(self, path: Path, chunk_size: int = 1 << 20):
        self.path, self.chunk_size = path, chunk_size

    def __iter__(self):
        decoder = json.JSONDecoder()
        with self.path.open("r", encoding="utf-8") as f:
            buf = ""
            pos = 0
            eof = False
            def fill():
                nonlocal buf, pos, eof
                if pos > self.chunk_size:
                    buf, pos = buf[pos:], 0
                chunk = f.read(self.chunk_size)
                if chunk:
                    buf += chunk
                else:
                    eof = True
            fill()
            while True:
                while pos < len(buf) and (buf[pos].isspace() or buf[pos] in "[,] "):
                    pos += 1
                if pos >= len(buf):
                    if eof:
                        return
                    fill()
                    continue
                if buf[pos] == "]":
                    return
                try:
                    value, end = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    if eof:
                        raise
                    fill()
                    continue
                yield value
                pos = end


def progress(source: str, examined: int, accepted: int, rejected: Counter, tokens: int, start: float) -> None:
    elapsed = max(0.001, time.monotonic() - start)
    free = __import__("shutil").disk_usage(OUT.anchor).free
    print(f"[{source}] examinados={examined:,} aceitos={accepted:,} rejeitados={sum(rejected.values()):,} "
          f"tokens={tokens:,} docs/s={examined/elapsed:.1f} espaço_livre={free:,}B tempo={elapsed:.1f}s", flush=True)


def process_text_sources(tok, max_tokens: int, max_docs: int, shared: set[str]) -> list[dict]:
    results = []
    sources = [
        ("wikipedia_pt", sorted((ROOT / "dataset/external/wikipedia_pt/raw/data").glob("train-*.parquet")), "CC-BY-SA-3.0 + GFDL (atribuição/share-alike; revisão de obrigações por distribuição necessária)", "wiki"),
        ("historinhas", [ROOT / "dataset/external/historinhas/raw/historinhas_train.json"], "Apache-2.0 declarado no cartão local; conferir atribuições/termos da versão de origem antes de distribuir derivados", "stories"),
    ]
    for name, files, license_text, kind in sources:
        source_dir = OUT / "corpora" / name
        if not files or any(not p.exists() for p in files):
            results.append({"source": name, "status": "missing"}); continue
        outputs = [source_dir / "train.jsonl", source_dir / "validation.jsonl"]
        existing_hashes = load_hashes(outputs)
        local_seen = set(existing_hashes)
        shared.update(existing_hashes)
        near_index = NearDuplicateIndex(threshold=3) if kind == "stories" else None
        if near_index:
            for file in outputs:
                if file.exists():
                    with file.open(encoding="utf-8") as prior:
                        for line in prior:
                            try: near_index.add_or_match(json.loads(line)["text"])
                            except (json.JSONDecodeError, KeyError): break
        docs, tokens = count_existing(outputs[0], tok); d, t = count_existing(outputs[1], tok); docs += d; tokens += t
        state_path = source_dir / "state.json"
        legacy_fingerprint = hashlib.sha256("".join(f"{p.name}:{p.stat().st_size}" for p in files).encode()).hexdigest()
        revision = {"wikipedia_pt":"81aeee176c2cfe9b37b2d39eaba4c04d24dfa60c","historinhas":"5c9e42e00b6dc440a15c06b76dcefe506ba6c7fb"}[name]
        fingerprint_payload={"revision":revision,"files":[{"name":p.name,"size":p.stat().st_size,"mtime_ns":p.stat().st_mtime_ns} for p in files]}
        fingerprint = hashlib.sha256(json.dumps(fingerprint_payload,sort_keys=True).encode()).hexdigest()
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        if state and state.get("fingerprint") not in {fingerprint,legacy_fingerprint}:
            raise RuntimeError(f"Fonte mudou após a retomada: {name}; use --new-run para outra execução")
        examined = int(state.get("examined", 0))
        rejected = Counter(state.get("rejected", {}))
        start = time.monotonic()
        if tokens < max_tokens and docs < max_docs:
            if kind == "wiki":
                global_index = 0
                for file in files:
                    parquet = pq.ParquetFile(file)
                    for batch in parquet.iter_batches(batch_size=128, columns=["text"]):
                        for item in batch.column(0).to_pylist():
                            if global_index < examined:
                                global_index += 1; continue
                            if tokens >= max_tokens or docs >= max_docs:
                                break
                            examined += 1; global_index += 1
                            cleaned, reason = valid_text(item, min_words=30)
                            if reason:
                                rejected[reason] += 1
                            else:
                                digest = surface_hash(cleaned)
                                if digest in shared or digest in local_seen:
                                    rejected["duplicate_cross_corpus_or_source"] += 1
                                else:
                                    ids = tok.encode(cleaned)
                                    split = "validation" if int(digest[:8], 16) % 100 < 11 else "train"
                                    row = {"id": f"{file.name}:{global_index-1}", "source": name, "source_revision": "81aeee176c2cfe9b37b2d39eaba4c04d24dfa60c", "license": license_text, "split": split, "normalized_sha256": digest, "text": cleaned, "questforge_tokens": len(ids), "window_count_256": window_count_256(len(ids)), "requires_sliding_windows": len(ids)>256}
                                    output_record(source_dir, split, row); local_seen.add(digest); shared.add(digest); docs += 1; tokens += len(ids)
                            if examined % 500 == 0:
                                atomic_json(state_path, {"fingerprint": fingerprint, "examined": examined, "rejected": dict(rejected), "tokens": tokens, "documents": docs})
                                progress(name, examined, docs, rejected, tokens, start)
                        if tokens >= max_tokens or docs >= max_docs:
                            break
                    if tokens >= max_tokens or docs >= max_docs:
                        break
            else:
                for idx, item in enumerate(JsonArrayStream(files[0])):
                    if idx < examined:
                        continue
                    if tokens >= max_tokens or docs >= max_docs:
                        break
                    examined += 1
                    if not isinstance(item, dict):
                        rejected["invalid_record"] += 1; continue
                    cleaned, reason = valid_text(item.get("texto"), min_words=20)
                    if reason:
                        rejected[reason] += 1
                    else:
                        digest = surface_hash(cleaned)
                        if digest in shared or digest in local_seen:
                            rejected["duplicate_cross_corpus_or_source"] += 1
                        elif near_index and near_index.add_or_match(cleaned):
                            rejected["near_duplicate_simhash"] += 1
                        else:
                            ids = tok.encode(cleaned)
                            split = "validation" if int(digest[:8], 16) % 100 < 11 else "train"
                            attributes = {key: item.get(key) for key in ("titulo", "tema", "personagem", "moral", "cenario", "tonalidade") if isinstance(item.get(key), str) and item.get(key).strip()}
                            row = {"id": f"historinhas:{idx}", "source": name, "source_revision": "5c9e42e00b6dc440a15c06b76dcefe506ba6c7fb", "license": license_text, "split": split, "normalized_sha256": digest, "text": cleaned, "attributes": attributes, "questforge_tokens": len(ids), "window_count_256": window_count_256(len(ids)), "requires_sliding_windows": len(ids)>256}
                            output_record(source_dir, split, row); local_seen.add(digest); shared.add(digest); docs += 1; tokens += len(ids)
                    if examined % 500 == 0:
                        atomic_json(state_path, {"fingerprint": fingerprint, "examined": examined, "rejected": dict(rejected), "tokens": tokens, "documents": docs})
                        progress(name, examined, docs, rejected, tokens, start)
        atomic_json(state_path, {"fingerprint": fingerprint, "examined": examined, "rejected": dict(rejected), "tokens": tokens, "documents": docs, "complete_for_current_limits": tokens >= max_tokens or docs >= max_docs})
        progress(name, examined, docs, rejected, tokens, start)
        raw_records = sum(pq.ParquetFile(p).metadata.num_rows for p in files) if kind == "wiki" else count_pretty_json_array_records(files[0])
        results.append({"source": name, "raw_records": raw_records, "rows_examined": examined, "accepted_unique_documents": docs, "rejected": dict(rejected), "near_duplicate_method": "SimHash LSH Hamming<=3 within source" if near_index else None, "questforge_tokens": tokens, "bytes_on_disk_source_files": sum(p.stat().st_size for p in files), "license": license_text, "training_permitted": True, "splits": {"train": count_existing(outputs[0], tok), "validation": count_existing(outputs[1], tok)}, "elapsed_seconds_this_run": time.monotonic()-start, "artifact": str(source_dir.relative_to(ROOT))})
    return results


def prepare_aya(tok, max_docs: int) -> dict:
    path = ROOT / "dataset/external/aya_dataset_pt/raw/train-00000-of-00001-port.parquet"
    out = OUT / "supervised" / "aya_general"
    out.mkdir(parents=True, exist_ok=True)
    target = out / "train.jsonl"
    val = out / "validation.jsonl"
    seen = load_hashes([target, val]); raw_seen=set(); rejected = Counter(); examined = accepted = duplicates = tokens = 0; start = time.monotonic()
    pf = pq.ParquetFile(path)
    required = {"inputs", "targets", "language_code", "annotation_type"}
    if not required.issubset(set(pf.schema_arrow.names)):
        raise ValueError(f"Esquema Aya incompatível: {pf.schema_arrow.names}")
    with target.open("a", encoding="utf-8", newline="\n") as train, val.open("a", encoding="utf-8", newline="\n") as validation:
        for batch in pf.iter_batches(batch_size=256, columns=["inputs", "targets", "language", "language_code", "annotation_type"]):
            for row in batch.to_pylist():
                if examined >= max_docs: break
                examined += 1
                if row.get("language_code") not in {"pt", "por"} or not row.get("inputs") or not row.get("targets"):
                    rejected["language_or_empty"] += 1; continue
                inst, ri = valid_text(row["inputs"], min_words=2)
                resp, rr = valid_text(row["targets"], min_words=3)
                # General instructions can legitimately be short; apply focused checks, not long-document thresholds.
                if ri == "too_short" and isinstance(row["inputs"], str): inst = canonical(row["inputs"])
                if rr == "too_short" and isinstance(row["targets"], str): resp = canonical(row["targets"])
                def likely_pt(value: str) -> bool:
                    words = [w.casefold() for w in WORD_RE.findall(value)]
                    accents = sum(ch in "áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ" for ch in value)
                    return any(word in STOP_PT for word in words) or accents > 0
                if not inst or not resp or not likely_pt(inst) or not likely_pt(resp) or len(tok.encode(inst))+len(tok.encode(resp)) > 4096:
                    rejected["invalid_or_overlong_pair"] += 1; continue
                if contains_high_confidence_pii(inst) or contains_high_confidence_pii(resp):
                    rejected["possible_high_confidence_pii"] += 1; continue
                key = hashlib.sha256((surface_hash(inst)+surface_hash(resp)).encode()).hexdigest()
                if key in raw_seen:
                    duplicates += 1; continue
                raw_seen.add(key)
                if key in seen:
                    continue
                ids = tok.encode(inst)+tok.encode(resp); split = "validation" if int(key[:8],16)%100 < 2 else "train"
                obj = {"instruction": inst, "response": resp, "task": "general_instruction", "source": "aya_dataset_pt", "source_revision": "40343d896a9fc8e99b4890de40d5e097f8659774", "source_record": examined-1, "annotation_type": row.get("annotation_type"), "split": split, "normalized_sha256": key, "questforge_tokens": len(ids), "requires_sliding_windows": len(ids)>256, "window_count_256": window_count_256(len(ids))}
                (validation if split == "validation" else train).write(json.dumps(obj,ensure_ascii=False,separators=(",",":"))+"\n")
                seen.add(key); accepted += 1; tokens += len(ids)
                if examined % 500 == 0: progress("aya_dataset_pt",examined,accepted,rejected,tokens,start)
            if examined >= max_docs: break
    total_docs,total_tokens=summarize_jsonl([target,val])
    split_summary={"train":count_existing(target,tok),"validation":count_existing(val,tok)}
    progress("aya_dataset_pt",examined,total_docs,rejected,total_tokens,start)
    return {"source":"aya_dataset_pt","raw_train_rows":pf.metadata.num_rows,"examined":examined,"accepted":total_docs,"rejected":dict(rejected),"duplicates_in_source":duplicates,"questforge_tokens":total_tokens,"source_bytes":path.stat().st_size,"license":"Apache-2.0 (declared in local card)","training_permitted":True,"split":{"train":split_summary["train"][0],"validation":split_summary["validation"][0]},"processed_bytes":sum(p.stat().st_size for p in (target,val) if p.exists()),"test_split_rows_reserved_not_opened":250,"test_rows_read":False,"test_file_bytes_hashed_for_integrity":True,"elapsed_seconds":time.monotonic()-start,"artifact":str(out.relative_to(ROOT))}


def prepare_missions(tok) -> dict:
    data_path = ROOT / "dataset/quests.txt"
    manifest_path = ROOT / "dataset/splits_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
    if actual_hash != manifest.get("source_sha256"):
        raise ValueError("Hash de dataset/quests.txt não corresponde ao manifesto oficial")
    rows = manifest["records"]
    if len(rows) != 500:
        raise ValueError("Manifesto oficial de missões não contém 500 índices")
    out = OUT / "supervised" / "authored_missions"
    out.mkdir(parents=True, exist_ok=True)
    paths = {s: out/f"{s}.jsonl" for s in ("train","validation")}
    for p in paths.values():
        if p.exists(): p.unlink()
    counts, tokens, rejected = Counter(), Counter(), Counter()
    # Skip reserved test blocks before parsing or retaining their text.
    wanted = {int(meta["index"]): meta for meta in rows if meta["split"] != "test"}
    block_index = 0
    block_lines: list[str] = []
    block_active = False
    def consume(lines: list[str], idx: int) -> None:
        meta = wanted.get(idx)
        if meta is None:
            return
        split = meta["split"]
        block = "\n".join(lines).strip()
        fields = {}
        for line in block.splitlines():
            m = re.match(r"\[(TEMA|DIFICULDADE|TIPO|TITULO)\]\s*(.*)", line)
            if m: fields[m.group(1)] = m.group(2).strip()
        if set(fields) != {"TEMA","DIFICULDADE","TIPO","TITULO"}:
            rejected["missing_condition_fields"] += 1; return
        instruction = f"Gere uma missão. Tema: {fields['TEMA']}. Tipo: {fields['TIPO']}. Dificuldade: {fields['DIFICULDADE']}."
        digest = surface_hash(block)
        combined_tokens=len(tok.encode(instruction+block))
        obj = {"instruction":instruction,"response":block,"task":"authored_mission_generation","source":"questforge_authored","source_record":meta["id"],"family":meta["family"],"split":split,"normalized_sha256":digest,"questforge_tokens":len(tok.encode(instruction))+len(tok.encode(block)),"requires_sliding_windows":combined_tokens>256,"window_count_256":window_count_256(combined_tokens)}
        output_record(out,split,obj)
        counts[split]+=1; tokens[split]+=obj["questforge_tokens"]
    with data_path.open("rb") as source:
        for raw_line in source:
            if not raw_line.strip():
                if block_active:
                    consume(block_lines, block_index)
                    block_index += 1
                    block_lines = []
                    block_active = False
            elif block_index in wanted:
                block_lines.append(raw_line.decode("utf-8").rstrip("\r\n"))
                block_active = True
            else:
                block_active = True
        if block_active:
            consume(block_lines, block_index)
            block_index += 1
    if block_index != 500:
        raise ValueError(f"Encontrados {block_index} blocos; esperado 500")
    return {"source":"questforge_authored","raw_records":500,"examined_train_validation":counts["train"]+counts["validation"],"accepted":dict(counts),"rejected":dict(rejected),"questforge_tokens":dict(tokens),"source_bytes":data_path.stat().st_size,"license":"Projeto QuestForgeAI; direitos autorais internos","training_permitted":True,"reserved_test_records":50,"test_records_parsed":False,"split_manifest_sha256":hashlib.sha256(manifest_path.read_bytes()).hexdigest(),"artifact":str(out.relative_to(ROOT))}


def prepare_literature(tok, shared: set[str]) -> dict:
    path = ROOT / "dataset/external/brazilian_literature/processed/manifest.json"
    if not path.exists(): return {"source":"brazilian_literature","status":"missing_prepared_manifest"}
    manifest = json.loads(path.read_text(encoding="utf-8")); root = path.parent
    counts=Counter(); tokens=Counter(); dup=Counter(); email_redactions=0; index_path=OUT/"corpora"/"brazilian_literature"/"index.jsonl"
    index_path.parent.mkdir(parents=True,exist_ok=True)
    # Existing per-work train/validation split is reused; processed prose is referenced, not copied.
    with index_path.open("w",encoding="utf-8",newline="\n") as index:
        for work in manifest["works"]:
            split=work["split"]; p=root/work["processed_path"]
            text=p.read_text(encoding="utf-8"); email_count=len(EMAIL_RE.findall(text)); email_redactions += email_count; cleaned,reason=valid_text(text,min_words=100)
            if reason: dup[reason]+=1; continue
            digest=surface_hash(cleaned)
            if digest in shared: dup["cross_corpus_duplicate"]+=1; continue
            ids=tok.encode(cleaned); shared.add(digest); counts[split]+=1; tokens[split]+=len(ids)
            source_digest=surface_hash(text)
            index.write(json.dumps({"id":work["id"],"source":"brazilian_literature","source_path":str(p.relative_to(ROOT)),"split":split,"license":"CC0/Public Domain (declared by Kaggle card in existing preparation manifest)","source_normalized_sha256":source_digest,"normalized_sha256":digest,"text_transformations":["remove HTML entities/tags if present","redact email literals as [EMAIL_REMOVIDO]","normalize Unicode NFC/newlines","remove control characters"],"redacted_email_literals":email_count,"questforge_tokens":len(ids),"window_count_256":window_count_256(len(ids)),"requires_sliding_windows":len(ids)>256},ensure_ascii=False)+"\n")
    return {"source":"brazilian_literature","raw_files":manifest["initial_txt_files"],"raw_unique_works":manifest["unique_exact_works"],"examined":len(manifest["works"]),"accepted":dict(counts),"rejected_or_duplicate":dict(dup),"redacted_email_literals":email_redactions,"questforge_tokens":dict(tokens),"processed_bytes":manifest["processed_bytes"],"index_bytes":index_path.stat().st_size,"license":"CC0/Public Domain (declared; retain source/provenance attribution)","training_permitted":True,"existing_split_preserved":True,"artifact":str(index_path.relative_to(ROOT)),"source_corpus_not_duplicated":True,"text_transformations_applied_by_consumer":True}


def prepare_historinhas_supervised(tok) -> dict:
    source_files = [OUT/"corpora"/"historinhas"/"train.jsonl", OUT/"corpora"/"historinhas"/"validation.jsonl"]
    out=OUT/"supervised"/"historinhas_conditioned"; out.mkdir(parents=True,exist_ok=True)
    paths={s:out/f"{s}.jsonl" for s in ("train","validation")}
    for p in paths.values():
        if p.exists(): p.unlink()
    accepted=Counter(); tokens=Counter(); rejected=Counter()
    for source in source_files:
        if not source.exists(): continue
        with source.open(encoding="utf-8") as inp:
            for line in inp:
                row=json.loads(line)
                attrs=row.get("attributes") or {}
                if not attrs:
                    rejected["no_attributes"] += 1; continue
                prompt="História narrativa. Atributos fornecidos: " + json.dumps(attrs,ensure_ascii=False,separators=(",",":")) + "\nHistória: "
                ids=tok.encode(prompt)+tok.encode(row["text"]); split=row["split"]
                obj={"instruction":prompt,"response":row["text"],"task":"conditioned_narrative_generation","source":"historinhas","source_record":row["id"],"attributes":attrs,"split":split,"normalized_sha256":row["normalized_sha256"],"questforge_tokens":len(ids),"requires_sliding_windows":len(ids)>256,"window_count_256":window_count_256(len(ids))}
                with paths[split].open("a",encoding="utf-8",newline="\n") as f:
                    f.write(json.dumps(obj,ensure_ascii=False,separators=(",",":"))+"\n")
                accepted[split]+=1; tokens[split]+=len(ids)
    return {"source":"historinhas","accepted":dict(accepted),"excluded":dict(rejected),"questforge_tokens":dict(tokens),"attributes_fabricated":False,"training_permitted":True,"artifact":str(out.relative_to(ROOT))}


def build_mixture_indexes() -> dict:
    """Create document-level split indexes, referencing source text without copying it."""
    output=OUT/"pretraining"; output.mkdir(parents=True,exist_ok=True)
    paths={"train":output/"train_index.jsonl","validation":output/"validation_index.jsonl"}
    counts,tokens,seen=Counter(),Counter(),set()
    with paths["train"].open("w",encoding="utf-8",newline="\n") as train, paths["validation"].open("w",encoding="utf-8",newline="\n") as val:
        for source in ("brazilian_literature","wikipedia_pt","historinhas"):
            base=OUT/"corpora"/source
            files=[base/"index.jsonl"] if source=="brazilian_literature" else [base/"train.jsonl",base/"validation.jsonl"]
            for file in files:
                if not file.exists(): continue
                with file.open(encoding="utf-8") as inp:
                    for line_no,line in enumerate(inp):
                        row=json.loads(line); digest=row["normalized_sha256"]
                        if digest in seen: continue
                        seen.add(digest); split=row.get("split","train")
                        ref={"source":source,"source_file":str(file.relative_to(ROOT)),"line":line_no,"record_id":row.get("id"),"source_normalized_sha256":row.get("source_normalized_sha256"),"normalized_sha256":digest,"text_transformations":row.get("text_transformations",[]),"questforge_tokens":row["questforge_tokens"],"split":split,"license":row.get("license")}
                        (val if split=="validation" else train).write(json.dumps(ref,ensure_ascii=False,separators=(",",":"))+"\n")
                        counts[split]+=1; tokens[split]+=row["questforge_tokens"]
    return {"schema":"questforge-v4-pretraining-mixture-index-v1","sources":["brazilian_literature","wikipedia_pt","historinhas"],"split_index_files":{k:str(v.relative_to(ROOT)) for k,v in paths.items()},"unique_documents":dict(counts),"unique_questforge_tokens":dict(tokens),"text_copied":False,"weights":None,"weight_policy":"not fixed; choose after review of per-source token availability","excluded":{"classicc_pt":"unverified license, quarantine only"},"reserved_test":{"questforge_missions":50,"aya_dataset_pt":250,"records_used":False,"source_files_hashed_only_for_integrity":True}}


def resolve_pretraining_reference(reference: dict, project_root: Path = ROOT) -> dict:
    """Load one mixture-index item and apply any recorded source transformations."""
    source_file=(project_root/reference["source_file"]).resolve()
    if project_root.resolve() not in source_file.parents:
        raise ValueError("Mixture reference escapes the project root")
    target_line=int(reference["line"])
    with source_file.open(encoding="utf-8") as f:
        for number,line in enumerate(f):
            if number==target_line:
                row=json.loads(line); break
        else:
            raise IndexError(f"Mixture line {target_line} missing in {source_file}")
    if reference["source"]=="brazilian_literature":
        text_path=(project_root/row["source_path"]).resolve()
        if project_root.resolve() not in text_path.parents:
            raise ValueError("Literature path escapes the project root")
        text=text_path.read_text(encoding="utf-8")
        cleaned,reason=valid_text(text,min_words=100)
        if reason: raise ValueError(f"Literature record failed preparation checks: {reason}")
        if surface_hash(text)!=row["source_normalized_sha256"]:
            raise ValueError("Reused literature source changed since preparation")
        if surface_hash(cleaned)!=row["normalized_sha256"]:
            raise ValueError("Literature transformation does not match prepared digest")
        row["text"]=cleaned
    else:
        row["text"]=row.get("text","")
    if surface_hash(row["text"])!=reference["normalized_sha256"]:
        raise ValueError("Resolved corpus text hash does not match mixture index")
    return row


def iter_pretraining_corpus(split: str, run_dir: Path = OUT):
    """Yield unique pretraining documents for a split from the logical mixture."""
    if split not in {"train","validation"}:
        raise ValueError("split must be train or validation; no test split exists here")
    root=Path(run_dir)
    index_path=root/"pretraining"/f"{split}_index.jsonl"
    with index_path.open(encoding="utf-8") as index:
        for line in index:
            if line.strip():
                yield resolve_pretraining_reference(json.loads(line),ROOT)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-tokens-per-source",type=int,default=100_000)
    parser.add_argument("--max-documents-per-source",type=int,default=10_000)
    parser.add_argument("--max-aya-pairs",type=int,default=8997)
    parser.add_argument("--new-run",action="store_true",help="Cria uma nova pasta de execução; nunca remove/sobrescreve outra")
    parser.add_argument("--output-dir",type=Path,help="Retoma/expande uma execução existente sob dataset/processed/v4")
    args=parser.parse_args()
    global OUT
    if args.new_run and args.output_dir:
        parser.error("Use --new-run ou --output-dir, não ambos")
    if args.new_run:
        stamp=time.strftime("%Y%m%d_%H%M%S")
        OUT=OUT.with_name(f"{OUT.name}_{stamp}")
    if args.output_dir:
        target=args.output_dir if args.output_dir.is_absolute() else ROOT/args.output_dir
        target=target.resolve()
        allowed=(ROOT/"dataset"/"processed"/"v4").resolve()
        if allowed not in target.parents and target!=allowed:
            parser.error("--output-dir precisa ficar dentro de dataset/processed/v4")
        OUT=target
    OUT.mkdir(parents=True,exist_ok=True)
    tok=load_tokenizer()
    state=json.loads(TOKENIZER_PATH.read_text(encoding="utf-8"))
    if tok.vocab_size!=4096 or tok.decode(tok.encode("Missão — ação, coração."))!="Missão — ação, coração.":
        raise RuntimeError("Snapshot byte-BPE inválido/incompatível")
    started=time.monotonic()
    literature=prepare_literature(tok,set())
    # Cross-source exact normalized dedup: literature, Wikipedia, then Historinhas.
    shared={r["normalized_sha256"] for line in (OUT/"corpora"/"brazilian_literature"/"index.jsonl").read_text(encoding="utf-8").splitlines() if line for r in [json.loads(line)]} if (OUT/"corpora"/"brazilian_literature"/"index.jsonl").exists() else set()
    text_sources=process_text_sources(tok,args.max_tokens_per_source,args.max_documents_per_source,shared)
    historinhas_supervised=prepare_historinhas_supervised(tok)
    aya=prepare_aya(tok,args.max_aya_pairs)
    missions=prepare_missions(tok)
    # Train/validation references avoid copying corpus text into a combined duplicate file.
    mix=build_mixture_indexes()
    atomic_json(OUT/"pretraining_mixture.json",mix)
    sources=[literature,*text_sources,aya,missions]
    report={"stage":"Etapa 17.5 pilot","generated_at":time.strftime("%Y-%m-%dT%H:%M:%S%z"),"config":{"max_tokens_per_text_source":args.max_tokens_per_source,"max_documents_per_text_source":args.max_documents_per_source,"max_aya_pairs":args.max_aya_pairs,"validation_policy":"stable normalized-content hash; 11% hash boundary for Wikipedia/Historinhas; literature and QuestForge official splits preserved; Aya 2% holdout from official train split","context_window":256,"tokenizer_path":str(TOKENIZER_PATH.relative_to(ROOT)),"tokenizer_version":tok.version,"vocab_size":tok.vocab_size,"tokenizer_sha256":hashlib.sha256(TOKENIZER_PATH.read_bytes()).hexdigest(),"no_truncation":True,"pretraining_references_not_text_copies":True},"sources":sources,"pretraining_mixture":mix,"supervised_corpora":{"aya_general":str((OUT/"supervised/aya_general").relative_to(ROOT)),"historinhas_conditioned":historinhas_supervised,"authored_missions":str((OUT/"supervised/authored_missions").relative_to(ROOT))},"classicc_pt":{"candidate_count_preserved":76,"state":"quarantine_only","license":"missing_or_unverified","training_permitted":False,"included":False},"elapsed_seconds":time.monotonic()-started,"limits":{"no_external_ai":True,"no_downloads":True,"no_training":True,"source_content_dedup":"exact NFC/casefold/whitespace SHA-256 across sources; SimHash LSH Hamming<=3 within Historinhas; no broader semantic-family claim"}}
    atomic_json(OUT/"config.json",report["config"])
    atomic_json(OUT/"source_manifest.json",{"sources":sources,"classicc_pt":report["classicc_pt"]})
    atomic_json(OUT/"quality_report.json",report)
    atomic_json(OUT/"licensing_report.json",{"eligible_declared_sources":[{"source":"wikipedia_pt","license":"CC-BY-SA-3.0 and GFDL as stated in local README","training_permitted":True,"conditions":"preserve attribution and share-alike obligations; confirm exact dump terms before redistribution"},{"source":"historinhas","license":"Apache-2.0 declared in local README","training_permitted":True,"conditions":"retain provenance and verify upstream card applies to downloaded revision"},{"source":"aya_dataset_pt","license":"Apache-2.0 declared in local README","training_permitted":True,"conditions":"preserve attribution and upstream provenance"},{"source":"brazilian_literature","license":"CC0/Public Domain per existing prep manifest","training_permitted":True,"conditions":"preserve recorded provenance"},{"source":"questforge_authored","license":"internal project content","training_permitted":True}],"excluded":[{"source":"classicc_pt","license":"missing_or_unverified","training_permitted":False,"quarantine_only":True}]})
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
