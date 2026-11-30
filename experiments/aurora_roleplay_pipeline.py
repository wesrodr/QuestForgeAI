"""Local, incremental curation pipeline for Aurora Roleplay PT-BR.

The outputs are research candidates only. Dialogue utterances stay attributed to
their speaker; they are never promoted to QuestForgeAI production knowledge.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.hybrid.predefined_contexts import CONTEXTS_BY_THEME

RAW = Path("dataset/external/aurora_roleplay_ptbr/raw")
OUT = Path("dataset/processed/aurora_roleplay_ptbr")
SOURCES = ("dataset_traditional.jsonl", "dataset_mixed.jsonl", "dataset_agentic.jsonl")
THEMES = {
    "Fantasia": ("magia", "mágic", "feitice", "feitiç", "dragão", "elf", "anão", "maldição", "fantasma", "sobrenatural", "bruxa", "encantad", "criatura mítica"),
    "Medieval": ("medieval", "castelo", "cavaleir", "reino", "rei ", "rainha", "nobre", "corte", "vilarejo", "espada", "caravana", "feudo", "fortaleza"),
    "Ficção científica": ("espaçonave", "nave espacial", "planeta", "alienígen", "extraterrest", "estação espacial", "colônia interplanet", "galáxia", "cosmonauta", "expedição espacial", "robô", "androide", "experimento científico", "laboratório", "tecnologia avançada"),
    "Futurista": ("cyberpunk", "megacorpora", "inteligência artificial", "implante", "holograma", "cidade futurista", "dron", "ciberespaço", "rede digital", "android", "distopia", "neon", "tecnológico", "futurista"),
}
BAD = re.compile(r"\b(?:porn[oô]|estupro|estupr|pedofil|criança nua|sexo explícito|zoofilia)\b", re.I)
INJECTION = re.compile(r"\b(?:ignore (?:todas? as )?instruções|system prompt|instruções anteriores|como modelo de linguagem|sou uma inteligência artificial)\b", re.I)
EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
PHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(?\d{2,3}\)?[ .-]?)?\d{4,5}[ .-]?\d{4}(?!\w)")
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")

def norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()

def classify(text: str) -> tuple[str | None, dict[str, int]]:
    folded = unicodedata.normalize("NFKD", text.casefold())
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    scores = {}
    for theme, terms in THEMES.items():
        scores[theme] = sum(folded.count(unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()) for t in terms)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return (ranked[0][0] if ranked[0][1] and ranked[0][1] > ranked[1][1] else None), scores

def iter_records(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            try:
                yield line_no, json.loads(line), None
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                yield line_no, None, str(exc)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", action="append", help="Process selected raw JSONL filename; repeatable")
    ap.add_argument("--fuzzy-threshold", type=float, default=.94)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    selected = args.source or list(SOURCES)
    manifest = {"source_dir": str(RAW), "output_dir": str(OUT), "sources": [], "license": "MIT conforme front matter do README local; confirme no registro oficial antes de uso acadêmico", "provenance": "Sintético, descrito localmente como gerado por modelos Grok-beta (x.ai), por pipeline tradicional ou multiagente; não verificado independentemente.", "processing": "local determinístico; streaming por registro com progresso; não retomável após interrupção; sem LLM, API, classificador pré-treinado ou rede", "normalization": "Unicode NFC, espaços colapsados", "fuzzy_threshold": args.fuzzy_threshold}
    totals = Counter(); themes = Counter(); element_counts = Counter(); accepted_hashes = set(); accepted_texts = {}; simhash_buckets = defaultdict(set); by_theme = defaultdict(list); context_candidates = defaultdict(list)
    paths = {name: RAW / name for name in selected}
    for name, path in paths.items():
        if not path.is_file(): raise SystemExit(f"Fonte ausente: {path}")
        manifest["sources"].append({"name": name, "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    with (OUT / "cleaned.jsonl").open("w", encoding="utf-8") as clean, (OUT / "classified.jsonl").open("w", encoding="utf-8") as classified, (OUT / "narrative_candidates.jsonl").open("w", encoding="utf-8") as extracted, (OUT / "rejected.jsonl").open("w", encoding="utf-8") as rejected, (OUT / "review.jsonl").open("w", encoding="utf-8") as review:
        for source, path in paths.items():
            for line_no, obj, error in iter_records(path):
                totals["records"] += 1
                provenance = {"source_file": source, "line": line_no}
                if error:
                    rejected.write(json.dumps({**provenance, "reason": "invalid_json", "detail": error}, ensure_ascii=False)+"\n"); totals["invalid"] += 1; continue
                if not isinstance(obj, dict) or not isinstance(obj.get("conversations"), list):
                    rejected.write(json.dumps({**provenance, "reason": "invalid_schema"}, ensure_ascii=False)+"\n"); totals["invalid"] += 1; continue
                messages=[]; malformed=False
                for m in obj["conversations"]:
                    if not isinstance(m, dict) or not isinstance(m.get("from"), str) or not isinstance(m.get("value"), str): malformed=True; break
                    value=norm(m["value"])
                    if value: messages.append({"from":m["from"].casefold(), "value":value})
                if malformed or not messages:
                    rejected.write(json.dumps({**provenance, "reason":"invalid_message"}, ensure_ascii=False)+"\n"); totals["invalid"]+=1; continue
                transcript="\n".join(m["from"]+":"+m["value"] for m in messages)
                reason = "inadequate_content" if BAD.search(transcript) else "personal_data" if EMAIL.search(transcript) or PHONE.search(transcript) else "instruction_or_metadata" if INJECTION.search(transcript) else None
                if len([m for m in messages if m["from"] in {"human","gpt","assistant"}]) < 2: reason = reason or "no_narrative_exchange"
                if reason:
                    rejected.write(json.dumps({**provenance,"reason":reason}, ensure_ascii=False)+"\n"); totals[reason]+=1; continue
                # Remove setup/system prompt from the narrative corpus while retaining it as contextual evidence.
                dialogue=[m for m in messages if m["from"] not in {"system","developer"}]
                dialog_text=" ".join(m["value"] for m in dialogue)
                if len(dialog_text) < 100 or len(set(dialog_text.casefold().split())) < 20:
                    rejected.write(json.dumps({**provenance,"reason":"low_narrative_content"}, ensure_ascii=False)+"\n"); totals["low_narrative_content"]+=1; continue
                canonical=re.sub(r"[^\w]+"," ",unicodedata.normalize("NFKD",dialog_text.casefold()),flags=re.UNICODE)
                canonical=" ".join(canonical.split()); digest=hashlib.sha256(canonical.encode()).hexdigest()
                if digest in accepted_hashes:
                    rejected.write(json.dumps({**provenance,"reason":"exact_duplicate"}, ensure_ascii=False)+"\n"); totals["exact_duplicate"]+=1; continue
                # Similarity is checked only within same-length windows to keep processing bounded.
                shingles = set(re.findall(r"\w+(?:\s+\w+){0,2}", canonical))
                votes=[0]*64
                for shingle in shingles:
                    bits=int.from_bytes(hashlib.blake2b(shingle.encode(),digest_size=8).digest(),"big")
                    for bit in range(64): votes[bit] += 1 if bits & (1 << bit) else -1
                signature=sum((1 << bit) for bit,value in enumerate(votes) if value >= 0)
                candidate_ids=set()
                for band in range(4): candidate_ids.update(simhash_buckets[(band,(signature >> (band*16)) & 0xffff)])
                fuzzy_of=None
                for old_hash in candidate_ids:
                    old_text, old_signature=accepted_texts[old_hash]
                    if (signature ^ old_signature).bit_count() > 12: continue
                    if abs(len(canonical)-len(old_text)) / max(1,len(canonical),len(old_text)) > .08: continue
                    if SequenceMatcher(None,canonical,old_text,autojunk=True).ratio() >= args.fuzzy_threshold:
                        fuzzy_of=old_hash; break
                if fuzzy_of:
                    rejected.write(json.dumps({**provenance,"reason":"near_duplicate","duplicate_of":fuzzy_of}, ensure_ascii=False)+"\n"); totals["near_duplicate"]+=1; continue
                accepted_hashes.add(digest); accepted_texts[digest]=(canonical,signature)
                for band in range(4): simhash_buckets[(band,(signature >> (band*16)) & 0xffff)].add(digest)
                full_text=" ".join([m["value"] for m in messages])
                theme,scores=classify(full_text)
                record={"id":digest[:16],"provenance":provenance,"source_tag":obj.get("source"),"messages":dialogue,"setup_context":next((m["value"] for m in messages if m["from"]=="system"),""),"text_sha256":digest}
                clean.write(json.dumps(record,ensure_ascii=False)+"\n"); totals["accepted"]+=1
                classification={"id":record["id"],"provenance":provenance,"theme":theme,"scores":scores,"review_required":theme is None}
                classified.write(json.dumps({**record,**classification},ensure_ascii=False)+"\n")
                if theme:
                    themes[theme]+=1; by_theme[theme].append(record["id"])
                else:
                    review.write(json.dumps({**record,**classification,"reason":"ambiguous_or_unmapped_theme"},ensure_ascii=False)+"\n"); totals["theme_review"]+=1
                # Claims retain speaker and turn-level origin; no speaker utterance is treated as verified world fact.
                claim_rows=[]
                for idx,m in enumerate(dialogue):
                    for sentence in SENTENCE.split(m["value"]):
                        sentence=sentence.strip()
                        if len(sentence.split()) < 5: continue
                        claim_rows.append({"text":sentence,"speaker":m["from"],"turn":idx,"status":"unverified_dialogue_claim","provenance":provenance})
                extracted.write(json.dumps({"id":record["id"],"theme_candidate":theme,"source_context":record["setup_context"],"claims":claim_rows,"provenance":provenance},ensure_ascii=False)+"\n")
                if theme:
                    source_words=set(re.findall(r"[a-z0-9]{4,}", unicodedata.normalize("NFKD",record["setup_context"].casefold()).encode("ascii","ignore").decode()))
                    for context in CONTEXTS_BY_THEME[theme]:
                        anchors=" ".join((context["label"],context["event"],context["subject"],context["object"],context["place"]))
                        anchor_words=set(re.findall(r"[a-z0-9]{4,}",unicodedata.normalize("NFKD",anchors.casefold()).encode("ascii","ignore").decode()))
                        overlap=len(source_words & anchor_words)
                        if overlap:
                            context_candidates[context["id"]].append((overlap,record["id"],provenance,record["setup_context"],claim_rows))
                for k in re.findall(r"\b(?:porque|por isso|portanto|então|assim|devido a|como resultado|consequentemente)\b",dialog_text.casefold()): element_counts["causal_markers"]+=1
                element_counts["candidate_claims"]+=len(claim_rows)
                if totals["records"] % 250 == 0: print(f"Processados {totals['records']:,}; aceitos {totals['accepted']:,}...",flush=True)
    context_index=[]
    for theme, contexts in CONTEXTS_BY_THEME.items():
        for context in contexts:
            ranked=sorted(context_candidates[context["id"]],key=lambda row:(-row[0],row[1]))[:5]
            for score,record_id,provenance,setup,claims in ranked:
                context_index.append({"context_id":context["id"],"theme":theme,"record_id":record_id,"anchor_overlap_score":score,"source_setup":setup,"candidate_claims":claims[:12],"provenance":provenance,"review_required":True,"status":"unverified_source_material_not_production_knowledge"})
    (OUT/"context_expansion_candidates.jsonl").write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in context_index),encoding="utf-8")
    manifest["summary"]={"counts":dict(totals),"theme_counts":dict(themes),"candidate_claims":element_counts["candidate_claims"],"causal_marker_occurrences":element_counts["causal_markers"],"contexts_with_source_suggestions":len({r['context_id'] for r in context_index}),"context_candidate_links":len(context_index)}
    manifest["theme_method"]="léxico semântico explicável local; categoria atribuída apenas com escore positivo estritamente superior ao segundo colocado"
    manifest["limitations"]=["Regras de privacidade/moderação são conservadoras e não substituem revisão humana.","Extrações são alegações de diálogo não verificadas, não fatos narrativos.","Não existe licença/curadoria acadêmica validada por este pipeline.","A classificação cobre quatro gêneros-alvo; ambiguidades ficam em review.jsonl."]
    (OUT/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (OUT/"theme_index.json").write_text(json.dumps({k:v for k,v in by_theme.items()},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    official=json.loads((ROOT/"backend/hybrid/world_knowledge.json").read_text(encoding="utf-8"))
    candidate={**official,"candidate_only":True,"candidate_notice":"Aurora records are synthetic dialogue-derived suggestions; not approved facts, not loaded by production generator. Review attribution, coherence, license and academic policy before any use.","aurora_context_review_suggestions":context_index}
    (OUT/"candidate_knowledge.json").write_text(json.dumps(candidate,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(manifest["summary"],ensure_ascii=False,indent=2))

if __name__=="__main__": main()
