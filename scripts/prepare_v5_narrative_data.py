"""Serialize approved WorldPT training/validation records; associations stay non-causal."""
from __future__ import annotations
import hashlib,json,struct,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from backend.training.v5_tokenizer import V5ByteBPETokenizer

def main():
    source=ROOT/"dataset/gold/processed/stage2_worldpt.jsonl"
    tokenizer=V5ByteBPETokenizer.load(ROOT/"artifacts/v5/tokenizer/tokenizer.json")
    rows={"train":[],"validation":[]}
    with source.open(encoding="utf-8") as f:
        for line in f:
            r=json.loads(line);split=r.get("split")
            if r.get("stage")!="narrative_specialization" or split not in rows:continue
            links=[f"{x['target_entity_id']} ({x['relation_type']})" for x in r.get("verified_associations",[])
                   if x.get("verification_status")=="verified_association" and x.get("is_causal") is False]
            text=f"[BOS][TITULO]{r.get('title','')}\n[CONTEXTO]{r.get('text','')}"
            if links:text+="\nAssociações documentadas entre entidades (não causais): "+"; ".join(links)
            text+="[EOS]";rows[split].append((text,r))
    out=ROOT/"artifacts/v5/narrative_data";out.mkdir(parents=True,exist_ok=True)
    meta={"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"tokenizer_sha256":hashlib.sha256((ROOT/"artifacts/v5/tokenizer/tokenizer.json").read_bytes()).hexdigest(),"causal_relations_added":0,"splits":{}}
    for split,items in rows.items():
        path=out/f"worldpt_{split}.i32";count_chars=0
        with path.open('wb') as f:
            for text,_ in items:
                ids=tokenizer.encode(text)
                for token in ids:f.write(struct.pack('<I',token))
                count_chars+=len(text)
        meta["splits"][split]={"records":len(items),"tokens":path.stat().st_size//4,"characters":count_chars,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
        print(split,meta["splits"][split],flush=True)
    (out/"metadata.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
if __name__=="__main__":main()
