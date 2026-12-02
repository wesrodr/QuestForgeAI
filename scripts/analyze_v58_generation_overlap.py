"""Validation generations versus training targets: exact and shared word n-grams."""
from __future__ import annotations
import json,re,sys,unicodedata
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from backend.experiment_tracking import MLflowRun
DATA=ROOT/"dataset/gold/combinatorial/supervised_pairs.jsonl"
GEN=ROOT/"reports/v58_decoder_fix_generations_64.jsonl"
OUT=ROOT/"reports/v58_decoder_fix_overlap.json"
def normalize(text):
    text=re.sub(r"\[[A-Z_]+\]"," ",text.casefold())
    text=unicodedata.normalize("NFD",text)
    text="".join(c for c in text if unicodedata.category(c)!="Mn")
    return re.findall(r"[a-z0-9]+",text)
def ngrams(words,n): return [tuple(words[i:i+n]) for i in range(max(0,len(words)-n+1))]
def main():
    train=[]
    with DATA.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip() or re.search(r'"split"\s*:\s*"test"',line): continue
            row=json.loads(line)
            if row.get("split")=="train": train.append(row)
    generations=[json.loads(x) for x in GEN.read_text(encoding="utf-8").splitlines() if x.strip()]
    train_norm=[normalize(r["target"]) for r in train]
    exact={" ".join(words) for words in train_norm}
    exact_sources={" ".join(normalize(r["target"])):r["example_id"] for r in train}
    known8=set(g for words in train_norm for g in ngrams(words,8))
    freq5=Counter(g for words in train_norm for g in ngrams(words,5))
    records=[]
    for gen in generations:
        words=normalize(gen["raw"]); grams=ngrams(words,8)
        matches=sum(g in known8 for g in grams)
        records.append({"example_id":gen["example_id"],"checkpoint":gen["checkpoint"],"mode":gen["mode"],
          "exact_training_target_copy": " ".join(words) in exact,
          "matching_training_example_id": exact_sources.get(" ".join(words)),
          "generated_8grams":len(grams),"shared_training_8grams":matches,
          "shared_8gram_rate":matches/max(1,len(grams)),"unique_shared_8grams":len({g for g in grams if g in known8})})
    summary={"train_targets":len(train),"generations":len(generations),"test_rows_loaded":0,
      "method":"normalized word 8-gram overlap; template overlap can raise similarity and does not prove memorization",
      "groups":{},"most_reused_training_5grams":[{"phrase":" ".join(g),"count":c} for g,c in freq5.most_common(20)],"records":records}
    for checkpoint in sorted({r["checkpoint"] for r in records}):
      for mode in ("free","structural"):
        xs=[r for r in records if r["checkpoint"]==checkpoint and r["mode"]==mode]
        summary["groups"][checkpoint+"/"+mode]={"n":len(xs),"exact_copy_count":sum(r["exact_training_target_copy"] for r in xs),
          "mean_shared_8gram_rate":sum(r["shared_8gram_rate"] for r in xs)/max(1,len(xs)),
          "generations_with_shared_8gram":sum(r["shared_training_8grams"]>0 for r in xs)}
    OUT.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    run=MLflowRun("QuestForgeAI V5.8 decoder correction","training_overlap_64",enabled=True,
      tags={"phase":"Etapa 4.1","comparison":"training_targets_vs_validation_generations","test_rows_loaded":"0"}).start({
        "training_targets":len(train),"validation_generations":len(generations),"ngram_size":8,
        "normalization":"remove tags/punctuation/diacritics"})
    try: run.log_dict(summary,"training_overlap.json")
    finally: run.end()
    print(json.dumps(summary["groups"],ensure_ascii=False,indent=2))
if __name__=="__main__": main()
